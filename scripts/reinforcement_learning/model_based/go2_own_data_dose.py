#!/usr/bin/env python3
"""How much own data (orders 17.18 E, 17.19 D job 6): arm 2 with 25 % and 50 % of the walkers' own falls, filled up with s2. CPU only.

The parts are those of go2_own_data_pool.py, unchanged: no new recording is read. New are only two mixtures of its two tilted parts:
arm25 = old data + calm own + 19 of 77 falls of START and of 7101 + 116 of 154 falls of s2         arm2 = 77 + 77 + 0
arm50 = old data + calm own + 38 of 77 falls of START and of 7101 +  78 of 154 falls of s2         arm1 =  0 +  0 + 154
"25 %" holds for the whole tilted part: falls, episodes without a fall, all rows, and rows of 10-20, 20-30 and 30-45 degrees.

CHOICE  whole episodes by a fixed rule and a fixed seed, from the counts of the episodes alone; no model and no result is read. The number of
        episodes with and without a fall of each walker is fixed; inside 2 % limits an integer program takes the highest sum of random numbers.
        Nested: own of 25 % inside own of 50 %; s2 of 50 % inside s2 of 25 %.
CHECK   (also alone, the launcher runs it) the parent pools again; counted again from the files: exact falls, 5 % limits of the parent for every arm against arm 1
        and arm 2, START's share, nesting, calm and old files those of arm 2, no recording in training and test.

Usage: go2_own_data_dose.py make --pools DIR --out NEW          go2_own_data_dose.py check --out DIR
NEW/arm1 and arm2 are links to the parent, so that the draws of all sizes can be compared.   Exit: 0 done, 1 a rule failed or an error.
"""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import go2_own_data_pool as P  # noqa: E402
need = P.need

SHARE = {"arm25": 0.25, "arm50": 0.50}
AIM = 0.02                                                                      # half of the parent's: s2 and own already differ by up to 4 %
WALKERS = ("START", "7101", "s2")


def table(pools):
    """(names, walker, counts of go2_own_data_pool.counts) of every tilted episode."""
    import pandas as pd
    files = [f for part in ("tilted_own", "tilted_s2") for f in sorted((pools / "parts" / part).glob("*.csv"))]
    walker = ["s2" if f.name.startswith("s2s") else f.name.split("s", 1)[0] for f in files]
    return np.array([f.stem for f in files]), np.array(walker), np.array([P.counts(pd.read_csv(f, header=None).values.astype(np.float32)) for f in files])


def plan(walker, c):
    """{arm: (falls of each own walker, share of the own part)}: whole falls, the same number for START and 7101."""
    n = int(c[walker == "START", 0].sum())
    need(n == c[walker == "7101", 0].sum() and 2 * n == c[walker == "s2", 0].sum(), "START, 7101 and s2 do not hold 1 : 1 : 2 falls")
    return {arm: (k := int(n * s), k / n) for arm, s in SHARE.items()}


def choose(base, ws, share, walker, c, seed):
    """share of the whole episodes of the walkers ws, taken from base (mask)."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    rows, lo, hi = [], [], []
    def rule(row, a, b):
        rows.append(row.astype(float)), lo.append(a), hi.append(b)
    for w in ws:
        for fall in (0, 1):
            group = (walker == w) & (c[:, 0] == fall)
            n = round(share * int(group.sum()))
            rule(group, n, n)
    mine = np.isin(walker, ws)
    for k in (1, 2, 3, 4):                                                      # all rows and every bin
        goal = share * c[mine, k].sum()
        rule(c[:, k] * mine, (1 - AIM) * goal, (1 + AIM) * goal)
    if "START" in ws:
        t = c[:, 2:5].sum(1) * mine
        rule(t * (walker == "START") - P.HALF[0] * t, 0, np.inf)
        rule(t * (walker == "START") - P.HALF[1] * t, -np.inf, 0)
    r = milp(-np.random.default_rng([P.SEED, seed]).random(len(c)), constraints=LinearConstraint(np.array(rows), lo, hi), integrality=np.ones(len(c)),
             bounds=Bounds(0, (base & mine).astype(float)), options=dict(time_limit=300, mip_rel_gap=1e-3))
    need(r.x is not None, f"no choice of whole episodes meets the rules ({r.message})")
    return r.x > 0.5


def digests(out):
    return {f"{arm}/{f}": P.sha256(out / arm / f) for arm in SHARE for f in ("segments/manifest.csv", "startup.json", "new.json", "manifest.json")}


def make(a):
    out, pools = Path(a.out), Path(a.pools).resolve()
    need(not out.exists(), f"{out} exists")
    need(P.check(SimpleNamespace(out=pools)) == 0, "the parent pools are not as planned")
    name, walker, c = table(pools)
    share, every = {k: v[1] for k, v in plan(walker, c).items()}, np.ones(len(c), bool)
    own50 = choose(every, ("START", "7101"), share["arm50"], walker, c, 1)
    own25 = choose(own50, ("START", "7101"), share["arm25"], walker, c, 2)
    s2_25 = choose(every, ("s2",), 1 - share["arm25"], walker, c, 3)
    s2_50 = choose(s2_25, ("s2",), 1 - share["arm50"], walker, c, 4)
    read = lambda arm: [ln.split(",") for ln in (pools / arm / "segments/manifest.csv").read_text().split()[1:]]
    lines = {r[0]: ",".join(r) for arm in ("arm1", "arm2") for r in read(arm)}
    news = {arm: json.loads((pools / arm / "new.json").read_text()) for arm in ("arm1", "arm2")}
    tilted = set(news["arm2"]["tilted"])
    where = {n: (pools / arm / "segments" / f"{n}.csv").resolve() for arm in ("arm1", "arm2") for n in [r[0] for r in read(arm)]}
    src = {k: v for arm in ("arm1", "arm2") for k, v in json.loads((pools / arm / "manifest.json").read_text())["sources"].items()}
    new_src = {n.split("_env")[0] for v in news.values() for k in v.values() for n in k}
    for arm, m in (("arm25", own25 | s2_25), ("arm50", own50 | s2_50)):
        d = out / arm
        (d / "segments").mkdir(parents=True)
        new = dict(calm=news["arm2"]["calm"], tilted=name[m].tolist())
        names = [r[0] for r in read("arm2") if r[0] not in tilted] + new["tilted"]
        for n in names:
            (d / "segments" / f"{n}.csv").symlink_to(where[n])
        (d / "segments/manifest.csv").write_text("\n".join(["name,steps,rows,num_envs", *(lines[n] for n in names)]) + "\n")
        (d / "startup.json").write_bytes((pools / "arm2/startup.json").read_bytes())
        (d / "new.json").write_text(json.dumps(new))
        used = {n.split("_env")[0] for k in new.values() for n in k}
        old = json.loads((pools / "arm2/manifest.json").read_text())["old"]
        (d / "manifest.json").write_text(json.dumps(dict(sources={k: v for k, v in src.items() if k in used or k not in new_src}, split_check_ok=True,
                                                         split_check="go2_own_data_dose.py check", old=old), indent=1))
    for arm in ("arm1", "arm2"):
        (out / arm).symlink_to(pools / arm)
    (out / "dose.json").write_text(json.dumps(dict(pools=str(pools), pools_sha256=P.sha256(pools / "pools.json"), files=digests(out), code_sha256=P.sha256(__file__)), indent=1))
    return check(a)


def check(a):
    out = Path(a.out)
    p = json.loads((out / "dose.json").read_text())
    pools = Path(p["pools"])
    need(P.sha256(pools / "pools.json") == p["pools_sha256"] and P.check(SimpleNamespace(out=pools)) == 0, "the parent pools changed")      # also: no recording in both
    need(digests(out) == p["files"], "a file of the new arms changed")
    name, walker, c = table(pools)
    parent, bad, mask = json.loads((pools / "pools.json").read_text()), [], {}
    train, test = {x["sha256"] for x in sum(parent["train"].values(), [])}, {x["sha256"] for x in parent["test"]}
    old2 = json.loads((pools / "arm2/new.json").read_text())
    files2 = {f.name: f.resolve() for f in (pools / "arm2/segments").glob("*.csv") if f.stem not in set(old2["tilted"]) and f.name != "manifest.csv"}
    print("arm    walker episodes  falls    rows   10-20   20-30   30-45 deg")
    for arm in ("arm1", *SHARE, "arm2"):
        need(arm in SHARE or (out / arm).resolve() == (pools / arm).resolve(), f"{arm} is not the parent's")
        new = json.loads((out / arm / "new.json").read_text())
        m = mask[arm] = np.isin(name, new["tilted"])
        listed = [ln.split(",")[0] for ln in (out / arm / "segments/manifest.csv").read_text().split()[1:]]
        got = {f.name: f.resolve() for f in (out / arm / "segments").glob("*.csv") if f.name != "manifest.csv"}
        want = {**files2, **{f"{n}.csv": (pools / "parts" / ("tilted_s2" if w == "s2" else "tilted_own") / f"{n}.csv").resolve() for n, w in zip(name[m], walker[m])}}
        if got != want or sorted(f"{n}.csv" for n in listed) != sorted(want) or new["calm"] != old2["calm"] or m.sum() != len(new["tilted"]) \
                or (out / arm / "startup.json").read_bytes() != (pools / "arm2/startup.json").read_bytes():
            bad.append(f"{arm}: other files than planned")
        used = {x["sha256"] for x in json.loads((out / arm / "manifest.json").read_text())["sources"].values()}
        if used & test or not {x["sha256"] for t, x in json.loads((out / arm / "manifest.json").read_text())["sources"].items() if t in {n.split("_env")[0] for n in name}} <= train:
            bad.append(f"{arm}: a test recording, or one that is not in the training list")
        for w in WALKERS:
            q = m & (walker == w)
            print(f"{arm:6s} {w:6s} {q.sum():8d} {c[q, 0].sum():6d} " + " ".join(f"{v:7d}" for v in c[q, 1:5].sum(0)))
    off = lambda x, y: abs(x - y) / max(x, y, 1)
    total = {arm: c[m].sum(0) for arm, m in mask.items()}
    for arm, (k, share) in plan(walker, c).items():
        falls = [int(c[mask[arm] & (walker == w), 0].sum()) for w in WALKERS]
        n = int(total["arm2"][0])
        if falls != [k, k, n - 2 * k]:
            bad.append(f"{arm}: falls {falls}, planned {[k, k, n - 2 * k]}")
        for ref in ("arm1", "arm2"):
            bad += [f"{arm} against {ref}: {what} {total[arm][i]}, {total[ref][i]}" for i, what in ((0, "falls"), (1, "rows"), (2, "10-20"), (3, "20-30"), (4, "30-45"))
                    if off(total[arm][i], total[ref][i]) > (P.LIMIT if i else 0)]
        own = mask[arm] & (walker != "s2")
        part, half = c[own, 2:5].sum() / c[mask["arm2"], 2:5].sum(), c[own & (walker == "START"), 2:5].sum() / c[own, 2:5].sum()
        print(f"{arm}: {2 * k} own falls of {n} ({100 * share:.1f} %), own tilted rows {100 * part:.1f} %, START holds {half:.2f} of them; filled with {n - 2 * k} falls of s2")
        if off(part, share) > P.LIMIT or not P.HALF[0] - 0.01 <= half <= P.HALF[1] + 0.01:
            bad.append(f"{arm}: own share {part:.3f}, START's half {half:.2f}")
    own, s2 = walker != "s2", walker == "s2"
    if (mask["arm25"] & own & ~mask["arm50"]).any() or (mask["arm50"] & s2 & ~mask["arm25"]).any():
        bad.append("the sizes are not nested")
    need(not bad, "BALANCE: " + "; ".join(bad))
    print(f"DOSE POOLS OK: {total['arm2'][0]} falls in every arm, own of 25 % inside own of 50 %, no test recording; dose "
          f"{hashlib.sha256(json.dumps(p['files'], sort_keys=True).encode()).hexdigest()[:12]}")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    m, c = sub.add_parser("make"), sub.add_parser("check")
    m.add_argument("--pools", required=True)
    for x in (m, c):
        x.add_argument("--out", required=True)
    a = p.parse_args(argv)
    try:
        return dict(make=make, check=check)[a.mode](a)
    except (ValueError, OSError, KeyError) as e:
        print(f"DOSE POOLS STOP: {type(e).__name__}: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
