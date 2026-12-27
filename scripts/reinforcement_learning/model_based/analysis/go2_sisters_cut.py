#!/usr/bin/env python3
"""START's sisters on the laptop (orders 17.27, RULE-sisters-on-laptop.md): cut the 36 recordings to the rows a readout needs, then read models on them. CPU only.
TEST ONLY for ever: no row of this file is training data or chooses a setting.

  cut --sisters DIR [DIR] --out NEW.npz                          in the container; prints counts only, no model is loaded
  read --cut NPZ --model H24=PT --model e1_s7601=PT ... --norm NPZ --out NEW.json      on the laptop

KEPT ROWS   falls: the last 100 rows of every fall with 52 rows or more (all of a shorter one). recoveries: the pieces of go2_own_data_read.py, whole
            episodes in a fixed random order, at most 150 pieces for a sister. calm: 256 moments for a sister, drawn from those that go2_fixed_checks.py
            takes in each of its recordings. The numbers are those of the whole recordings (tested), except for the cap and the draw.
READING     kept = go2_own_data_read.py; the mean over the sisters with 10 usable falls or more, each once:
            an arm minus H24:            +0.20 or more in 3 of 3 seeds = the repair also reaches the sisters; under +0.05 in the mean = it does not;
                                         otherwise, or H24 at 0.80 or more = not decided
            e5 minus e1, e1 minus e0:    +0.10 or more in 3 of 3 seeds = more on the sisters, too; under +0.05 in the mean = not more; otherwise not decided
            Recovery error, calm test and kept 3 rows before the fall (the same start row, 15 own steps; orders 17.29): printed, no vote.
  extra --cut NPZ [--cut NPZ] --h24 PT --norm NPZ --out NEW.json      two more readings of H24 (orders 17.31 B7), numbers and direction only, never a verdict
            (a) near-falls: mean of imagined minus real tilt after 8 own steps, recovery pieces whose real tilt rises in them; under 0 = the model is too upright.
                hidden falls: share of the falls of which the model shows under half of the tilt change. Rank correlation over the walkers with 10 usable falls or more.
            (b) head spread of H24 (the penalty that PPO sees) at the start row of each walker's own falls and the highest over the 8 own steps, beside its
                calm moments; the walkers that practised with the penalty (ON) against those without (OFF).
cut --kind cousins   the same cut for START's cousins: 3 walkers, 6 recordings. Their whole recordings are training data of W6; the cut is only read.
Exit: 0 done, 1 a rule failed or an error.
"""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import go2_fixed_checks as fc  # noqa: E402
import go2_own_data_read as R  # noqa: E402
P, up, p3 = R.P, R.up, R.p3
need = P.need

SISTERS, RECORDINGS, ROWS, PIECES, CALM, SEED, MAX_BYTES = 6, 36, 100, 150, 256, 1227, 30_000_000
SEEDS, USABLE, REACH, MORE, LITTLE, FULL = ("7601", "7602", "7603"), 10, 0.20, 0.10, 0.05, 0.80
PAIRS = (("e5", "e1"), ("e1", "e0"))
LATE, STEPS = 3, 15
KINDS = dict(sisters=(SISTERS, RECORDINGS, "TEST ONLY for ever"), cousins=(3, 6, "READ ONLY, the recordings are training data of W6"))


def find(bases, kind="sisters"):
    """[(tag, walker, identity)] of all recordings, each as it was checked after its run"""
    out = {}
    for base in bases:
        listed = json.loads((Path(base) / "list.json").read_text())["walkers"]
        for f in sorted(Path(base).glob("*/summary.json")):
            tag, w, x = f.parent.name, listed[f.parent.name], P.identity(f.parent / "trace.npz")
            need(tag not in out, f"{tag} is there twice")
            need(x["sha256"] == json.loads(f.read_text())["trace_sha256"], f"{tag}: another file than at its check")
            need(x["checkpoint_sha256"] == w["checkpoint_sha256"] and x["seed"] == w["recording_seed"] and abs(x["floor"] - P.FLOOR) < 1e-6, f"{tag}: another walker, seed or floor than in the list")
            out[tag] = tag, w["walker"], x
    walkers, recordings = (SISTERS, RECORDINGS) if kind == "sisters" else KINDS[kind][:2]
    need(len(out) == recordings and len({w for _, w, _ in out.values()}) == len({x["checkpoint_sha256"] for *_, x in out.values()}) == walkers,
         f"{len(out)} recordings of {len({w for _, w, _ in out.values()})} {kind}, {recordings} of {walkers} expected")
    return [out[t] for t in sorted(out)]


def cut(a):
    out, found = Path(a.out), find(a.sisters, a.kind)
    need(not out.exists(), f"{out} exists")
    names = sorted({w for _, w, _ in found})
    falls, rec, calm = [], {w: [] for w in names}, {w: [] for w in names}
    for tag, w, x in found:
        eps, d = up.episodes(x["path"]), R.Set()
        falls += [(w, f"{tag}/{n}", np.vstack([S[-ROWS:][:1], N[-ROWS:]]), A[-ROWS:]) for n, (S, A, N, fall) in enumerate(eps) if fall and len(S) >= R.MIN_FALL]
        d.add(eps, tag, ("recovery",))
        rec[w] += d.x["recovery"]
        del eps, d
        with np.load(x["path"], allow_pickle=False) as z:
            calm[w] += list(zip(*fc.calm_moments({k: z[k] for k in ("state", "action", "done")})))
        print(f"== {tag} read", flush=True)
    keep = []
    for i, w in enumerate(names):
        g, n = np.random.default_rng([SEED, i]), 0
        by = {}
        for p in rec[w]:
            by.setdefault(p[3], []).append(p)
        for e in g.permutation(sorted(by)):
            if n + len(by[e]) <= PIECES:
                keep += [(w, *p) for p in by[e]]
                n += len(by[e])
        calm[w] = [calm[w][k] for k in sorted(g.permutation(len(calm[w]))[:CALM])]
    count = {w: dict(usable_falls=sum(f[0] == w for f in falls), recovery_pieces=sum(k[0] == w for k in keep), recovery_pieces_found=len(rec[w]), calm=len(calm[w])) for w in names}
    st, f32 = lambda v, *s: np.stack(v) if v else np.zeros((0, *s)), np.float32
    meta = dict(use=KINDS[a.kind][2], rows=ROWS, count=count, recordings={t: dict(walker=w, seed=x["seed"], sha256=x["sha256"], checkpoint_sha256=x["checkpoint_sha256"]) for t, w, x in found},
                tool_sha256=P.sha256(__file__))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part.npz")
    np.savez_compressed(tmp, meta=json.dumps(meta),
                        fall_walker=np.array([f[0] for f in falls], "U16"), fall_episode=np.array([f[1] for f in falls], "U40"), fall_rows=np.array([len(f[3]) for f in falls], int),
                        fall_Z=np.concatenate([f[2] for f in falls]).astype(f32), fall_A=np.concatenate([f[3] for f in falls]).astype(f32),
                        rec_walker=np.array([k[0] for k in keep], "U16"), rec_episode=np.array([k[4] for k in keep], "U40"),
                        rec_S=st([k[1] for k in keep], 32, 45).astype(f32), rec_A=st([k[2] for k in keep], 39, 12).astype(f32), rec_T=st([k[3] for k in keep], 45).astype(f32),
                        calm_walker=np.repeat(names, [len(calm[w]) for w in names]), calm_S=np.stack([c[0] for w in names for c in calm[w]]).astype(f32), calm_A=np.stack([c[1] for w in names for c in calm[w]]).astype(f32))
    size = tmp.stat().st_size
    need(size <= MAX_BYTES, f"the cut has {size} bytes, at most {MAX_BYTES} allowed; it stays in {tmp}")
    tmp.rename(out)
    for w, c in count.items():
        print(f"{w}: {c['usable_falls']} usable falls, {c['recovery_pieces']} of {c['recovery_pieces_found']} recovery pieces, {c['calm']} calm moments")
    print(f"{a.kind.upper()} CUT OK: {len(found)} recordings, {size / 1e6:.1f} MB, sha256 {P.sha256(out)[:12]}")


def load(path):
    """meta, {sister: packed pieces of go2_own_data_read}, {sister: (S, A) of the calm moments}, {sister: the falls 3 rows before the end}"""
    with np.load(path, allow_pickle=False) as f:
        z = {k: f[k] for k in f.files}
    meta, data, calm, late = json.loads(str(z["meta"])), {}, {}, {}
    zs, as_ = np.split(z["fall_Z"], np.cumsum(z["fall_rows"] + 1)[:-1]), np.split(z["fall_A"], np.cumsum(z["fall_rows"])[:-1])
    for w in meta["count"]:
        d, end = R.Set(), []
        for v, e, Z, A in zip(z["fall_walker"], z["fall_episode"], zs, as_):
            if v == w:
                d.add([(Z[:-1], A, Z[1:], True)], "x", ("fall",))
                d.x["fall"][-1] = (*d.x["fall"][-1][:3], str(e))
                j = len(A) - LATE - STEPS                                               # the last recorded row, as for kept
                end.append((Z[j - R.H + 1:j + 1], A[j - R.H + 1:j + STEPS], Z[len(A) - LATE]))
        m = z["rec_walker"] == w
        d.x["recovery"] = list(zip(z["rec_S"][m], z["rec_A"][m], z["rec_T"][m], z["rec_episode"][m]))
        data[w], m = d.pack(), z["calm_walker"] == w
        calm[w] = z["calm_S"][m], z["calm_A"][m]
        if end:
            late[w] = dict(zip("SAT", map(np.stack, zip(*end))), w=data[w]["fall"]["w"])
        need(len(data[w].get("fall", {}).get("S", ())) == meta["count"][w]["usable_falls"], f"{w}: other falls than counted")
    return meta, data, calm, late


def kept_late(sd, norm, x):
    """kept with the same start row, followed for 15 own steps to 3 rows before the fall [1 + resamples]"""
    before = up.tilt(x["S"][:, -1])
    t = up.tilt(up.roll(sd, norm, x["S"], x["A"], STEPS)[:, :, -1])
    return (x["w"] @ (t.mean(0) - before)) / (x["w"] @ (up.tilt(x["T"]) - before))


def reading(kept, usable):
    """kept {model: {sister: value}}, usable {sister: falls} -> lines"""
    count = [w for w, n in usable.items() if n >= USABLE]
    if not count:
        return [f"NOT DECIDED: no sister has {USABLE} usable falls"]
    mean = {n: float(np.mean([v[w] for w in count])) for n, v in kept.items()}
    arms, T = sorted({n.rsplit("_s", 1)[0] for n in kept if n != "H24"}), [f"KEPT, mean of {len(count)} sisters ({', '.join(count)}): H24 {mean['H24']:.2f}"]

    def line(name, d, bar, yes, no, open_=False):
        text = f"{name}: " + ", ".join(f"{s} {v:+.2f}" for s, v in d.items())
        if len(d) < len(SEEDS):
            return f"{text} -> no reading, {len(d)} of {len(SEEDS)} seeds"
        v = list(d.values())
        return f"{text} -> " + ("not decided, H24 is already high" if open_ else yes if min(v) >= bar - 1e-9 else no if np.mean(v) < LITTLE - 1e-9 else "not decided")
    has = lambda arm: {s: mean[f"{arm}_s{s}"] for s in SEEDS if f"{arm}_s{s}" in mean}
    for arm in arms:
        T.append(line(f"{arm} minus H24", {s: v - mean["H24"] for s, v in has(arm).items()}, REACH, "the repair also reaches the sisters", "the repair does not reach the sisters", mean["H24"] >= FULL - 1e-9))
    for hi, lo in PAIRS:
        if hi in arms and lo in arms:
            x, y = has(hi), has(lo)
            T.append(line(f"{hi} minus {lo}", {s: x[s] - y[s] for s in x if s in y}, MORE, f"{hi} shows more of the sisters' falls", f"{hi} does not show more of them"))
    return T


def read(a):
    import go2_g0_replay as rp
    import torch
    paths, out = dict(x.split("=", 1) for x in a.model), Path(a.out)
    need("H24" in paths and not out.exists(), f"H24 is needed, and {out} must be new")
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 1)))
    meta, data, calm, late = load(a.cut)
    S, C = {}, {}
    for n, path in paths.items():
        sd, hist, norm, _ = rp.load_model(path, a.norm, "cpu")
        need(hist == R.H, f"{path}: history {hist}")
        S[n] = {w: R.score(sd, norm, d) for w, d in data.items()}
        for w, x in late.items():
            S[n][w]["kept_late"] = kept_late(sd, norm, x)
        C[n] = {w: float((fc.replay(sd, norm, *c) > 45).mean()) for w, c in calm.items()}
    iv = lambda v: "{:.2f} [{:.2f}, {:.2f}]".format(v[0], *np.nanpercentile(v[1:], [2.5, 97.5]))
    usable = {w: c["usable_falls"] for w, c in meta["count"].items()}
    T = [f"START'S SISTERS, TEST ONLY, in no training data. x0.30. Cut {P.sha256(a.cut)[:12]}", "usable falls: " + ", ".join(f"{w} {n}" + ("" if n >= USABLE else " (does not count)") for w, n in usable.items()),
         "KEPT, 8 own steps up to 10 rows before the fall [95 %, whole episodes]: model | " + " | ".join(data)]
    T += [f"  {n} {P.sha256(paths[n])[:12]} | " + " | ".join(iv(x["kept"]) if "kept" in x else "none" for x in s.values()) for n, s in S.items()]
    T.append("KEPT, 3 ROWS BEFORE THE FALL, 15 own steps from the same start row (a hint, no vote)")
    T += [f"  {n} | " + " | ".join(iv(x["kept_late"]) if "kept_late" in x else "none" for x in s.values()) for n, s in S.items()]
    T.append("RECOVERY, tilt error after 8 own steps (deg)")
    T += [f"  {n} | " + " | ".join(iv(x["recovery"]) if "recovery" in x else "none" for x in s.values()) for n, s in S.items()]
    T.append("CALM TEST, share in which the model passes 45 degrees, % (simulator 0; * = more than H24 + 5 points)")
    T += [f"  {n} | " + " | ".join(f"{100 * v:.1f}" + ("*" if v > C["H24"][w] + fc.MORE + 1e-9 else "") for w, v in c.items()) for n, c in C.items()]
    lines = reading({n: {w: float(x["kept"][0]) if "kept" in x else np.nan for w, x in s.items()} for n, s in S.items()}, usable)
    print("\n".join(T + lines))
    num = lambda v: [float(v[0]), *(float(x) for x in np.nanpercentile(v[1:], [2.5, 97.5]))]
    out.write_text(json.dumps(dict(cut_sha256=P.sha256(a.cut), tool_sha256=P.sha256(__file__), models={n: P.sha256(x) for n, x in paths.items()}, usable=usable, calm=C, reading=lines,
                                   values={n: {w: {k: num(v) for k, v in x.items()} for w, x in s.items()} for n, s in S.items()}), indent=1))


def extra(a):
    import go2_g0_replay as rp
    import torch
    from go2_c0_check import ppo_spread
    out = Path(a.out)
    need(not out.exists() and P.sha256(a.h24).startswith(p3.H24_SHA), f"{out} must be new and {a.h24} must be H24")
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 1)))
    sd, hist, norm, _ = rp.load_model(a.h24, a.norm, "cpu")
    need(hist == R.H, f"history {hist}")
    mean, std = (np.asarray(norm[f"state_{k}"]) for k in ("mean", "std"))
    V = {}
    for path in a.cut:
        meta, data, calm, _ = load(path)
        for w, d in data.items():
            need(w not in V, f"{w} is in both cuts")
            v = V[w] = dict(falls=meta["count"][w]["usable_falls"])
            spread = lambda S, A: ppo_spread(torch.as_tensor((up.roll(sd, norm, S, A, R.OWN) - mean) / std).flatten(1, 2)).reshape(len(S), R.OWN).numpy()
            if "fall" in d:
                x = d["fall"]
                before, real = up.tilt(x["S"][:, -1]), up.tilt(x["T"])
                shown = (up.tilt(up.roll(sd, norm, x["S"], x["A"], R.OWN)[:, :, -1]).mean(0) - before) / np.maximum(real - before, 1e-6)
                u = spread(x["S"], x["A"])
                v.update(hidden=float((shown < 0.5).mean()), spread_start=float(np.median(u[:, 0])), spread_top=float(np.median(u.max(1))))
            if "recovery" in d:
                x = d["recovery"]
                rises = up.tilt(x["T"]) > up.tilt(x["S"][:, -1])
                if rises.any():
                    t = up.tilt(up.roll(sd, norm, x["S"][rises], x["A"][rises], R.OWN)[:, :, -1]).mean(0)
                    v.update(near=int(rises.sum()), one_sided=float((t - up.tilt(x["T"][rises])).mean()))
            S, A = calm[w]
            if len(S):
                u = spread(S, A[:, :R.H + R.OWN - 1])
                v.update(calm_start=float(np.median(u[:, 0])), calm_top=float(np.median(u.max(1))))
    f = lambda v, k: f"{v[k]:.3f}" if k in v else "none"
    T = ["H24 ON EACH WALKER (orders 17.31 B7): numbers and direction only, no verdict. walker | usable falls | hidden falls, share | near-falls, pieces | imagined minus real tilt there, deg | "
         "spread at its falls: start row, highest of 8 steps | the same at calm moments"]
    T += [f"  {w} | {v['falls']}{'' if v['falls'] >= USABLE else ' (does not count)'} | {f(v, 'hidden')} | {v.get('near', 0)} | {f(v, 'one_sided')} | {f(v, 'spread_start')}, {f(v, 'spread_top')} | "
          f"{f(v, 'calm_start')}, {f(v, 'calm_top')}" for w, v in V.items()]
    use = {w: v for w, v in V.items() if v["falls"] >= USABLE and "one_sided" in v}
    rank = lambda x: np.array([(np.sum(np.less(x, y)) + np.sum(np.less_equal(x, y)) - 1) / 2 for y in x])
    rho = float(np.corrcoef(*(rank([v[k] for v in use.values()]) for k in ("one_sided", "hidden")))[0, 1]) if len(use) >= 3 else float("nan")
    T.append(f"(a) rank correlation of the one-sided error with the share of hidden falls, {len(use)} walkers: {rho:+.2f} (under 0 = the more upright the model on near-falls, the more falls it hides)")
    groups = {g: [v for w, v in V.items() if w.startswith(g) and v["falls"] >= USABLE] for g in ("ON", "OFF")}
    for k, text in (("spread_start", "start row"), ("spread_top", "highest of 8 steps")):
        m = {g: float(np.mean([v[k] for v in x])) if x else float("nan") for g, x in groups.items()}
        T.append(f"(b) spread at the own falls, {text}: with the penalty {m['ON']:.3f} ({len(groups['ON'])} walkers), without {m['OFF']:.3f} ({len(groups['OFF'])})")
    print("\n".join(T))
    out.write_text(json.dumps(dict(cuts={str(c): P.sha256(c) for c in a.cut}, tool_sha256=P.sha256(__file__), walkers=V, rank_correlation=None if np.isnan(rho) else rho), indent=1))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    c, r, e = sub.add_parser("cut"), sub.add_parser("read"), sub.add_parser("extra")
    c.add_argument("--sisters", nargs="+", required=True)
    c.add_argument("--kind", choices=tuple(KINDS), default="sisters")
    e.add_argument("--cut", action="append", required=True)
    r.add_argument("--model", action="append", required=True)
    for s, names in ((c, ("out",)), (r, ("cut", "norm", "out")), (e, ("h24", "norm", "out"))):
        for n in names:
            s.add_argument(f"--{n}", required=True)
    a = p.parse_args(argv)
    try:
        dict(cut=cut, read=read, extra=extra)[a.mode](a)
        return 0
    except (ValueError, OSError, KeyError) as e:
        print(f"SISTERS CUT STOP: {type(e).__name__}: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
