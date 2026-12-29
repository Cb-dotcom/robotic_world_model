#!/usr/bin/env python3
"""First day, the other arms (RULE-first-day-arms.md, orders 17.82 B). CPU only.

  pack  --root DIR --norm NPZ --out NEW.npz                                  laptop: the windows before the live run's test falls and the known values of H24 and e5
  room  --fits DIR --falls NPZ --h24 PT --norm NPZ --out NEW.json            workstation: e5 minus first day (random): at least 0.08 in the mean and 0.05 in 2 of 3 pairs. No file is written without room
  read  --arms DIR --first DIR --root DIR --h24 PT --norm NPZ --tools DIR --checks JSON x3 --out NEW.json      laptop, once
        --arms    first_day_spread/ and first_day_rule/, each with fits/fd_s<seed> and pools/s<seed>;  --first  the same of the random arm
        --checks  go2_fixed_checks.py of each pair, 7601 first, with --model H24= control=<e1> random= spread= rule=  (the three first-day models)
Exit: 0 done, 1 an error, 3 no room.
"""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import go2_first_day as fd  # noqa: E402
import go2_own_data_read as O  # noqa: E402
need, sha, load = fd.need, fd.sha, fd.load
PAIRS, BAR, NONE, FALSE, ROOM = (7601, 7602, 7603), 0.05, 0.02, 0.04, 0.08
YES = "Commands chosen by uncertainty gave better first-day data than random commands and than the plain rule. The commands were chosen by e1's uncertainty, not by H24's."
MIDDLE = "Commands chosen by uncertainty gave better first-day data than random commands; it is not shown that they are better than a plain rule."


def has_room(d):
    return float(np.mean(d)) >= ROOM - 1e-9 and sum(x >= BAR - 1e-9 for x in d) >= 2


def word(diff, room, missed=(), ref_missed=(), fair=True):
    """the live run's words for one arm against one reference; room = e5 minus the reference"""
    m = float(np.mean(diff))
    w = "better" if min(diff) > 0 and m >= BAR - 1e-9 else "no gain seen" if m < NONE - 1e-9 else "not decided"
    if w != "better" and sum(x < BAR - 1e-9 for x in room) >= 2:
        return "no room left against this reference"
    if ref_missed and not (w == "better" and fair):
        return f"not decided (the reference missed a guard: {'; '.join(ref_missed)})"
    if missed and w == "better":
        return f"not decided (the numbers say better, but a guard is missed: {'; '.join(missed)})"
    return w


def last(words):
    """the line on uncertainty from the words of spread against random and against the plain rule"""
    if words == ["better", "better"]:
        return YES
    if words[0] == "better":
        return MIDDLE
    return "not decided" if any(w.startswith(("not decided", "no room")) for w in words) else "not shown on this floor in the simulator"


def kept(model, norm, x):
    import go2_g0_replay as rp
    sd, hist, nm, _ = rp.load_model(str(model), norm, "cpu")
    need(hist == O.H, f"{model}: history {hist}")
    return float(O.score(sd, nm, {"fall": dict(x, w=np.ones((1, len(x["S"]))))})["kept"][0])


def pack(a):
    out, meta = {}, {}
    for s in PAIRS:
        d = Path(a.root) / f"live_s{s}"
        p, st = load(d / "pair.json"), O.Set()
        for t in p["tests"]:
            st.add(O.up.episodes(str(d / f"rec/test_{t}.npz")), str(t), ("fall",))
        x = st.pack()["fall"]
        need(len(x["S"]) == p["usable_falls"], f"{s}: {len(x['S'])} falls, {p['usable_falls']} in pair.json")
        need(abs(kept(p["models"]["H24"]["path"], a.norm, x) - p["kept"]["H24"]) < 1e-6, f"{s}: H24 has another value than in pair.json")
        out.update({f"{k}{s}": x[k] for k in "SAT"})
        meta[s] = dict(H24=p["kept"]["H24"], e5=p["kept"]["e5"], falls=p["usable_falls"], tests=p["tests"])
    with Path(a.out).open("xb") as f:
        np.savez_compressed(f, meta=json.dumps(meta), **out)
    print(f"TEST FALLS OK {a.out} sha256 {sha(a.out)[:12]}, {Path(a.out).stat().st_size / 1e6:.1f} MB; for the room only, never for a fit")


def fitted(d):
    """a finished fit with the planned draws -> its model"""
    d = Path(d)
    need((d / "stop/reload_ok").is_file() and fd.main(["shares", "--fit", str(d)]) == 0, f"{d}: not a finished fit with the planned draws")
    need(load(d / "stop/option1.json")["model_sha256"] == sha(d / "stop/wm_stop.pt"), f"{d}: the model is not the one its stop calibration wrote")
    return d / "stop/wm_stop.pt"


def room(a):
    diff, used = [], {}
    with np.load(a.falls, allow_pickle=False) as z:
        for s, p in json.loads(str(z["meta"])).items():
            x, m = {k: z[f"{k}{s}"] for k in "SAT"}, fitted(Path(a.fits) / f"fd_s{s}")
            need(abs(kept(a.h24, a.norm, x) - p["H24"]) < 1e-3, f"{s}: H24 has another value here than on the laptop")
            v = kept(m, a.norm, x)
            diff.append(p["e5"] - v)
            used[s] = dict(model=sha(m), kept=v, e5=p["e5"])
            print(f"pair {s}: kept first day {v:.3f}, e5 {p['e5']:.3f}, room {diff[-1]:+.3f}")
    ok = len(diff) == 3 and has_room(diff)
    print(f"{'ROOM' if ok else 'NO ROOM'}: mean {np.mean(diff):+.3f} (at least {ROOM}), at least {BAR} in {sum(x >= BAR - 1e-9 for x in diff)} of 3 pairs (2 needed)" + ("" if ok else "; no fit of the other arms, the advisor decides"))
    (Path(a.out).parent / "first_day_kept.json").write_text(json.dumps(dict(pairs=used, room=diff), indent=1))      # also without room: close the loop prints it beside its result
    if not ok:
        return 3
    with Path(a.out).open("x") as f:
        json.dump(dict(pairs=used, room=diff, falls_sha256=sha(a.falls), tool_sha256=sha(__file__)), f, indent=1)


def read(a):
    live = Path(os.environ.get("LIVE", Path.home() / "wt/live-refit")) / "scripts/reinforcement_learning/model_based"
    sys.path[2:2] = [str(live), str(live / "analysis")]                          # behind this worktree, as go2_first_day_read.py
    import go2_first_day_read as F
    import go2_live_read as LR
    root, T, K = Path(a.root), [], {}
    runs = dict(random=Path(a.first), spread=Path(a.arms) / "first_day_spread", rule=Path(a.arms) / "first_day_rule")
    missed, over = {n: [] for n in runs}, {n: True for n in runs}
    for s, c in zip(PAIRS, a.checks):
        d, fam, x = root / f"live_s{s}", root / f"night6_family_s{s}/fits", load(c)
        fits = {n: r / f"fits/fd_s{s}" for n, r in runs.items()}
        models = dict(H24=Path(a.h24), e1=fam / f"e1_s{s}/stop/wm_stop.pt", **{n: fitted(f) for n, f in fits.items()}, e5=fam / f"e5_s{s}/stop/wm_stop.pt")
        need(sha(models["H24"]).startswith("7393a4f2b1d6") and sha(models["e5"]).startswith(LR.E5[s]), "H24 or e5 is another file")
        base, recs = load(fits["random"] / "wm.pt.pilot.json"), {n: d / f"rec/{n}.npz" for n in runs}
        for n, f in fits.items():
            p, plan = load(f / "wm.pt.pilot.json"), load(runs[n] / f"pools/s{s}/first_day.json")
            bad = [k for k in LR.SAME if base.get(k) != p.get(k)] + ["rows_per_update"] * (abs(base["rows_per_update"] - p["rows_per_update"]) >= 56)
            need(p["seed"] == s and not bad and p["new_segments_sha256"] == plan["files"]["fd/new.json"], f"{n} {s} differs from random in {bad or 'its seed or pool'}")
            LR.recorded(recs[n], n, fd.RUNS[s], (16, 2000))
        name = dict(e1="control")
        need(all(x["models"][name.get(n, n)]["sha256"] == sha(models[n]) for n in models if n != "e5"), f"{c} is of other models")
        tests = [(str(t), d / f"rec/test_{t}.npz") for t in LR.tests_of(d, s)]
        k, falls = LR.kept(models, a.norm, tests)
        old = [(str(r["seed"]), r["path"]) for r in load(root / "own_data_pools/pools.json")["test"] if r["checkpoint_sha256"].startswith(fd.START) and abs(r["floor"] - fd.P.FLOOR) < 1e-6]
        S, _ = LR.kept(models, a.norm, old)
        W, _ = LR.false_falls(models, a.norm, a.tools, tests)
        K[s], cost = {n: float(v[0]) for n, v in k.items()}, load(d / "arms.json")["arms"]
        T += [f"PAIR {s}: {falls} usable test falls of START; each arm 10.7 robot minutes", "model | kept [95 %] | older recordings | false falls after hard commands, % | 7104's calm moments that tip, %"]
        T += [f"{n} | {LR.iv(k[n])} | {LR.iv(S[n])} | {100 * W[n]:.2f} | " + ("{:.1f}".format(100 * x["calm"][name.get(n, n)]["7104"]) if n != "e5" else "-") for n in models]
        T.append("arm | own usable falls | own usable tilts without a fall | gain above H24 for 10 own falls | seen, new: random, spread, rule after changes of the arm's own falls")
        for n in runs:
            V, share, _ = F.seen_new(LR.O, {q: models[q] for q in runs}, a.norm, [f for _, f in tests], recs[n])
            c = cost[n]
            T.append(f"{n} | {c['usable_fall']} | {c['usable_no_fall']} | {10 * (K[s][n] - K[s]['H24']) / c['usable_fall']:+.2f} | " + "; ".join(f"{q} {v[0]:.2f}, {v[1]:.2f}" for q, v in V.items()) + f" ({100 * share:.0f} % seen)")
            bad = ["calm limit"] * any(m.startswith(f"{n}:") for m in x["calm_missed"]) + ["false falls"] * (W[n] > W["e1"] + FALSE + 1e-9)
            missed[n] += [f"{n} {s} {b}" for b in bad]
            over[n] &= not bad or K[s][n] >= K[s]["e1"]
    D = lambda x, y: [K[s][x] - K[s][y] for s in PAIRS]
    f3, words = lambda v: " ".join(f"{q:+.3f}" for q in v) + f", mean {np.mean(v):+.3f}", {}
    T.append(f"room: e5 minus random {f3(D('e5', 'random'))}, {'there is room' if has_room(D('e5', 'random')) else 'NO ROOM by the rule of the page'}; e5 minus rule {f3(D('e5', 'rule'))}")
    for x, y in (("spread", "random"), ("spread", "rule"), ("rule", "random")):
        words[x, y] = word(D(x, y), D("e5", y), missed[x], missed[y], over[y])
        T.append(f"{x} minus {y}: {f3(D(x, y))} | {words[x, y]}")
    T += ["GUARD MISSED: " + ("; ".join(m for v in missed.values() for m in v) or "none"), "UNCERTAINTY: " + last([words["spread", "random"], words["spread", "rule"]])]
    with Path(a.out).open("x") as f:
        json.dump(dict(kept=K, words={f"{x} minus {y}": w for (x, y), w in words.items()}, guard_missed=missed, text=T, tool_sha256=sha(__file__)), f, indent=1)
    print("\n".join(T))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    modes = dict(pack=(pack, ("root", "norm", "out")), room=(room, ("fits", "falls", "h24", "norm", "out")), read=(read, ("arms", "first", "root", "h24", "norm", "tools", "out")))
    for mode, (_, names) in modes.items():
        s = sub.add_parser(mode)
        for n in names:
            s.add_argument(f"--{n}", required=True)
        if mode == "read":
            s.add_argument("--checks", nargs=3, required=True)
    a = p.parse_args(argv)
    try:
        return modes[a.mode][0](a) or 0
    except (ValueError, OSError, KeyError) as e:
        print(f"FIRST DAY ARMS STOP: {type(e).__name__}: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
