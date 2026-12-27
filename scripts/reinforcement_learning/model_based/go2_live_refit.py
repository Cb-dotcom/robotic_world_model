#!/usr/bin/env python3
"""Live run, the refit (orders 17.32 C, 17.33, RULE-live-run.md): one training pool per arm = the pool of e1 plus the arm's own recording. CPU only.

HALF    of each new share (calm, recoveries, falls) half of the draws come from the arm's own data. The trainer draws every window of a kind with the same
        chance and is not touched: the side with fewer windows is REPEATED, whole episodes in a fixed random order, until both have the same number (mean over the groups 1, 4, 8, 24 steps; one
        episode holds other numbers of windows in each group, so a single group can be off).
        A repeated episode is a second name for the same file. An arm without an episode of a kind leaves that share to e1's data; this is printed.
The pools are called er, ej, et, es (random, jump, tilt, spread).
Episodes as in go2_own_data_pool.py: whole, 56 rows or more, the reset row in front. No arm is thrown out for few falls.

  make  --family DIR --out NEW ARM.npz ...       1 to 4 recordings of one seed, each with its .triggers.jsonl
  check --out DIR
  draws --out DIR --seed N --h24 PT --norm NPZ --to NEW [--iterations N]      the trainer's real draws; own share of each kind 0.45 to 0.55 over all groups
Exit: 0 done, 1 a rule failed or an error.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "analysis")]
import go2_own_data_pool as P  # noqa: E402
need, sha = P.need, P.sha256

ARMS, KINDS, H = dict(random="er", jump="ej", tilt="et", spread="es"), ("calm", "recovery", "fall"), 32
TESTS = (7441, 7442, 7446, 7447, 7451, 7452)                                   # this run's test recordings, test only for ever
LOW, HIGH, ORDER, GROUPS, SPAN = 0.45, 0.55, 17, (1, 4, 8, 24), 25               # SPAN: the trainer's --event-span; ORDER: this choice's own random stream beside P.SEED
FILES = ("segments/manifest.csv", "startup.json", "new.json", "manifest.json")


def weigh(rows):
    """(kind, [windows the trainer can draw from it, for each group of steps ahead]) of one episode: the rules of new_window_kinds, event_mask and split_falls"""
    fall, n, *_, tilted = P.counts(rows)
    kind = "fall" if fall else "recovery" if tilted else "calm"
    high = np.r_[0, np.cumsum(P.tilt_deg(rows[:, 6:9]) >= P.BINS[0][0])]
    out = []
    for f in GROUPS:
        last = np.arange(H + f, n + 1)                                         # row after the last target row of every window
        ok = np.ones(len(last), bool) if kind == "calm" else high[last] > high[last - f]
        out.append(int((ok & (last >= n - SPAN + 1)).sum() if fall else ok.sum()))
    return kind, out


def part_of(counts, total):
    """{name: weight}: its part of e1's windows, mean over the groups"""
    return {n: float(np.mean(np.array(w) / total)) for n, w in counts.items()}


def repeat(weight, want, rng):
    """{name: weight} -> names, whole rounds in a random order and a part of a round, until `want` is reached as closely as possible"""
    names, out, have = sorted(n for n, w in weight.items() if w), [], 0
    while names:
        for i in rng.permutation(len(names)):
            w = weight[names[i]]
            if len(out) >= len(names) and have + w / 2 >= want:
                return out
            out.append(names[i])
            have += w
    return out


def balance(old, own, rng):
    """names of the pool for one kind: both sides with the same weight. An empty side stays empty."""
    a, b = sum(old.values()), sum(own.values())
    if not a or not b:
        return sorted(old), sorted(own)
    return (sorted(old), repeat(own, a, rng)) if b < a else (repeat(old, b, rng), sorted(own))


def recording(path):
    """identity of an arm's recording and its arm, checked against its log"""
    import go2_live_choice as C
    header, bad = C.check(path)
    need(not bad, f"{path}: {bad}")
    x = P.identity(path)
    need(x["checkpoint_sha256"] == header["policy_sha256"] and x["seed"] == header["seed"], f"{path}: another walker or seed than in its log")
    return header["arm"], x


def named(names):
    """second, third ... use of a name: name__2, name__3"""
    seen, out = {}, []
    for n in names:
        seen[n] = seen.get(n, 0) + 1
        out.append((n if seen[n] == 1 else f"{n}__{seen[n]}", n))
    return out


def read(folder):
    return [ln.split(",") for ln in (folder / "segments/manifest.csv").read_text().split()[1:]]


def digests(out, arms):
    return {str(f.relative_to(out)): sha(f) for f in [*sorted((out / "parts").glob("*.csv")), *(out / arm / f for arm in arms for f in FILES)]}


def make(a):
    import pandas as pd
    out, e1 = Path(a.out), Path(a.family).resolve() / "e1"
    need(not out.exists(), f"{out} exists")
    train = {}
    for f in a.recordings:
        arm, x = recording(f)
        need(arm in ARMS and ARMS[arm] not in train, f"{f}: arm {arm} twice or unknown")
        train[ARMS[arm]] = x
    need(len({(x["checkpoint_sha256"], x["seed"]) for x in train.values()}) == 1, "the arms are not of one walker and seed")
    need(all(abs(x["floor"] - P.FLOOR) < 1e-6 and abs(x["step_dt"] - 0.02) < 1e-9 for x in train.values()), "another floor or step")
    new, listed = json.loads((e1 / "new.json").read_text()), {r[0]: r for r in read(e1)}
    where = {n: (e1 / "segments" / f"{n}.csv").resolve() for n in listed}
    fresh = {*new["calm"], *new["tilted"]}
    old = {k: {} for k in KINDS}
    for n in sorted(fresh):
        k, w = weigh(pd.read_csv(where[n], header=None).values.astype(np.float32))
        old[k][n] = w
    total = {k: np.sum(list(v.values()), 0) for k, v in old.items()}
    old = {k: part_of(v, total[k]) for k, v in old.items()}
    (out / "parts").mkdir(parents=True)
    source, table = json.loads((e1 / "manifest.json").read_text())["sources"], {}
    for i, arm in enumerate(ARMS.values()):
        if arm not in train:
            continue
        own, tag = {k: {} for k in KINDS}, f"{arm}s{train[arm]['seed']}"
        for n, r in P.read(train[arm]["path"]):
            n = f"{tag}_{n}"
            k, w = weigh(r)
            own[k][n] = w
            np.savetxt(out / "parts" / f"{n}.csv", r, delimiter=",", fmt="%.9g")
            listed[n], where[n] = [n, str(len(r)), str(len(r)), "1"], Path("../../parts") / f"{n}.csv"
        own = {k: part_of(v, total[k]) for k, v in own.items()}
        part = {k: [named(side) for side in balance(old[k], own[k], np.random.default_rng([P.SEED, ORDER, i, j]))] for j, k in enumerate(KINDS)}
        d = out / arm
        (d / "segments").mkdir(parents=True)
        rows = [(r[0], r[0]) for r in read(e1) if r[0] not in fresh]
        rows += [x for k in KINDS for side in part[k] for x in side]
        for n, f in rows:
            (d / "segments" / f"{n}.csv").symlink_to(where[f])
        (d / "segments/manifest.csv").write_text("\n".join(["name,steps,rows,num_envs", *(",".join([n, *listed[f][1:]]) for n, f in rows)]) + "\n")
        (d / "startup.json").write_bytes((e1 / "startup.json").read_bytes())
        names = lambda *ks: [n for k in ks for side in part[k] for n, _ in side]
        (d / "new.json").write_text(json.dumps(dict(calm=names("calm"), tilted=names("recovery", "fall"))))
        (d / "manifest.json").write_text(json.dumps(dict(sources={**source, tag: train[arm]}, split_check_ok=True, split_check="go2_live_refit.py check", old=str(e1)), indent=1))
        table[arm] = {k: dict(own=len(own[k]), own_used=len(part[k][1]), e1=len(old[k]), e1_used=len(part[k][0])) for k in KINDS}
    (out / "family.json").write_text(json.dumps(dict(train=train, e1=str(e1), e1_new=sha(e1 / "new.json"), table=table, files=digests(out, table), code_sha256=sha(__file__)), indent=1))
    (out / "live.json").write_text("{}")                                          # step_c_fits.sh sees by this file whose check it must run
    return check(a)


def check(a):
    out = Path(a.out)
    p = json.loads((out / "family.json").read_text())
    e1, bad = Path(p["e1"]), []
    need(sha(e1 / "new.json") == p["e1_new"], "the pool of e1 changed")
    need(digests(out, p["table"]) == p["files"], "a file of the pools changed")
    load = lambda f: json.loads(Path(f).read_text())
    dose = Path(load(e1.parent / "family.json")["dose"])
    tests = {x["sha256"] for x in load(Path(load(dose / "dose.json")["pools"]) / "pools.json")["test"]}
    old = {n for n, *_ in read(e1)} - {n for v in json.loads((e1 / "new.json").read_text()).values() for n in v}
    base = lambda n: n.rsplit("__", 1)[0]
    print("arm     kind      own episodes (used)   e1's (used)")
    for arm, x in p["train"].items():
        if sha(x["path"]) != x["sha256"] or x["sha256"] in tests or x["seed"] in TESTS:
            bad.append(f"{arm}: its recording changed or is a test recording")
        names, new = [r[0] for r in read(out / arm)], json.loads((out / arm / "new.json").read_text())
        files = {f.stem: f.resolve() for f in (out / arm / "segments").glob("*.csv") if f.name != "manifest.csv"}
        fresh = new["calm"] + new["tilted"]
        mine = lambda n: n.startswith(f"{arm}s{x['seed']}_")
        if sorted(files) != sorted(names) or len(set(names)) != len(names) or {*names} - {*fresh} != old or any(
                f != ((out / "parts" / f"{base(n)}.csv").resolve() if mine(n) else (e1 / "segments" / f"{base(n)}.csv").resolve()) for n, f in files.items()):
            bad.append(f"{arm}: other files than planned")
        for k, t in p["table"][arm].items():
            print(f"{arm:7s} {k:9s} {t['own']:6d} ({t['own_used']})   {t['e1']:6d} ({t['e1_used']})" + ("" if t["own"] else "   NONE OF ITS OWN: this share stays with e1's data"))
    need(not bad, "; ".join(bad))
    print(f"LIVE REFIT POOLS OK: {len(p['train'])} arms on e1's {len(old)} old files; no test recording; family {sha(out / 'family.json')[:12]}")
    return 0


def own_share(kinds, segs, seq_len, own):
    """{group: {kind: own share of its windows}}; the trainer draws all windows of a kind with the same chance"""
    mine = np.concatenate([np.full(n * envs, name.startswith(own)) for name, n, _, envs in segs if n >= seq_len])
    return lambda starts: {f: {q: (float(mine[starts[f].cpu().numpy()][k == v].mean()) if (k == v).any() else None) for q, v in (("calm", 1), ("recovery", 2), ("fall", 4))} for f, k in kinds.items()}


def draws(a):
    import go2_family_draws as fd
    p, S = json.loads((Path(a.out) / "family.json").read_text()), {}
    split, draw = fd.hp.split_falls, fd.draw

    def watched(kinds, segs, seq_len, starts, is_fall):
        k = split(kinds, segs, seq_len, starts, is_fall)
        S[watched.arm] = own_share(k, segs, seq_len, f"{watched.arm}s{p['train'][watched.arm]['seed']}_")(starts)
        return k

    def one(pool, arm, *rest):
        watched.arm = arm
        return draw(pool, arm, *rest)
    fd.fam, fd.hp.split_falls, fd.draw = sys.modules[__name__], watched, one
    rc = fd.main(["--family", a.out, "--seed", str(a.seed), "--h24", a.h24, "--norm", a.norm, "--arms", " ".join(p["train"]), "--out", a.to, "--iterations", str(a.iterations)])
    f, bad, T = Path(a.to) / "shares.json", [], {}
    if not f.exists():
        return 1
    x = json.loads(f.read_text())
    print("own share of the draws, all groups (groups of 1, 4, 8, 24 steps) | " + " | ".join(KINDS))
    for arm, s in S.items():
        drawn = {k: np.array([x["runs"][arm]["new_draws"][str(g)][v] for g in s]) for k, v in (("calm", 1), ("recovery", 2), ("fall", 4))}
        T[arm] = {k: float(np.average([s[g][k] for g in s], weights=drawn[k])) for k in KINDS}
        print(f"{arm} | " + " | ".join(f"{T[arm][k]:.3f} ({', '.join(f'{s[g][k]:.3f}' for g in s)})" for k in KINDS))
        bad += [f"{arm}, {k}: {T[arm][k]:.3f}" for k in KINDS if p["table"][arm][k]["own"] and not LOW <= T[arm][k] <= HIGH]
    f.write_text(json.dumps(dict(x, ok=x["ok"] and not bad, own_share=T, own_share_groups=S, faults=x["faults"] + bad), indent=1))
    print("HALF AND HALF " + ("OK" if not bad else "STOP: " + "; ".join(bad)))
    return int(bool(rc or bad))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    m, c, d = sub.add_parser("make"), sub.add_parser("check"), sub.add_parser("draws")
    m.add_argument("recordings", nargs="+")
    m.add_argument("--family", required=True)
    for x in (m, c, d):
        x.add_argument("--out", required=True)
    for x in ("--h24", "--norm", "--to"):
        d.add_argument(x, required=True)
    d.add_argument("--seed", type=int, required=True)
    d.add_argument("--iterations", type=int, default=300)
    a = p.parse_args(argv)
    try:
        return dict(make=make, check=check, draws=draws)[a.mode](a)
    except (ValueError, OSError, KeyError) as e:
        print(f"LIVE REFIT STOP: {type(e).__name__}: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
