#!/usr/bin/env python3
"""Own-data test (orders 17.14 C): the three training pools. CPU only.

arm 0 = old data + calm s2  + tilted s2         old  = the pool of T23's block 1 without o1 (START): six stages of s2, two floors
arm 1 = old data + calm own + tilted s2         own  = 7101 and START, half each
arm 2 = old data + calm own + tilted own        all new rows from the x0.30 floor (START has no other recording)

WHOLE EPISODES AND TWO WALKERS IN ONE ARM: an episode is the unit and has one class. Calm = no row of 10 degrees or more. Tilted = every
other episode, falls included. So arm 1 takes whole calm episodes of one walker and whole tilted episodes of the other, arm 1 and arm 2
share the same calm files, arm 0 and arm 1 the same tilted files. The calm rows inside a tilted episode stay with it: they are the history of
its tilted rows, but the trainer (--new-segments) never draws a window whose targets are all calm from a tilted episode.
Episodes under 56 rows are left out: every fall can then be a target in every forecast group (1, 4, 8, 24).
The reset row in front of an episode is the one of the old pool (torque 0). The new episodes are not startup segments.

CHOICE  tilted: a linear program picks whole episodes with the most falls, so that falls are equal (7101 = START = half of s2's), rows of
        10-20, 20-30 and 30-45 degrees and all rows are within 4 % between s2 and own, and each own walker holds 40 to 60 % of the
        own tilted rows. The walker with the fewest falls sets the number. calm: a random order, up to the rows that all three can give.
CHECK   (also alone, the launcher runs it) counted again from the written files: equal falls, 5 % limits, calm rows within 1 %, old files
        without o1, all files unchanged; no recording is in training and test, by sha256 and by walker + seed + floor.

Usage: go2_own_data_pool.py make  --recordings DIR --s2-more NPZ --test NPZ [--test NPZ] --old POOL --out NEW
       go2_own_data_pool.py check --out DIR
DIR is the folder with list.json. Training: its START, 7101 and s2 recordings on x0.30 marked training. Test: everything marked test + --test.
Exit: 0 done, 1 a rule failed or an error.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

MB = Path(__file__).resolve().parent
sys.path[:0] = [str(MB), str(MB / "analysis")]
import go2_round0_prepare as prep  # noqa: E402
import go2_startup_prepare as sp  # noqa: E402
from go2_d2_qualify import tilt_deg  # noqa: E402
from pre_reset_transitions import sha256, validate_trace  # noqa: E402

WALKERS = {"START": "c9602925006d", "7101": "def203b9c0c8", "s2": "bb9d12414f46"}
FLOOR, SEED, MIN_ROWS, OLD_FILES, LEFT_OUT = 0.3, 1714, 56, 2660, "o1"
BINS = ((10, 20), (20, 30), (30, 45))
AIM, LIMIT, CALM_LIMIT, HALF = 0.04, 0.05, 0.01, (0.4, 0.6)
ARMS = {"arm0": ("calm_s2", "tilted_s2"), "arm1": ("calm_own", "tilted_s2"), "arm2": ("calm_own", "tilted_own")}
FIELDS = ("state", "next_state", "action", "previous_action", "contact", "termination_observation", "done", "terminated", "time_out", "episode_step")


def need(ok, why):
    if not ok:
        raise ValueError(why)


def identity(path):
    """What a recording is, whatever its file: sha256, walker, seed, floor."""
    need(not re.search(r"(?<![a-z0-9])t15(?![0-9])|holdout|sealed|anymal", str(Path(path).resolve()).lower()), f"{path}: sealed or foreign")
    with np.load(path, allow_pickle=False) as z:
        m = json.loads(str(z["metadata"]))
    return dict(path=str(Path(path).resolve()), sha256=sha256(path), checkpoint_sha256=m["checkpoint_sha256"], seed=m["seed"],
                floor=float((m.get("friction_shift") or {}).get("factor") or 1.0), step_dt=m["step_dt"])


def separate(train, test):
    key = lambda r: (r["checkpoint_sha256"], r["seed"], r["floor"])
    both = [r["path"] for r in train if r["sha256"] in {t["sha256"] for t in test} or key(r) in {key(t) for t in test}]
    need(not both, f"in training and in test: {both}")
    need(len({r["sha256"] for r in train}) == len({key(r) for r in train}) == len(train), "a training recording is listed twice")


def sources(recordings, s2_more, tests):
    """({walker: [identity]}, [identity of every test recording])"""
    root = Path(recordings)
    train, test = {w: [] for w in WALKERS}, []
    for r in json.loads((root / "list.json").read_text())["recordings"]:
        mine = r["use"] == "training" and r["walker"] in WALKERS and r["floor"] == f"x{FLOOR:.2f}"
        if not (mine or r["use"] == "test"):
            continue
        if not (root / r["name"] / "summary.json").is_file():          # cut by the time limit: it does not count
            print(f"not recorded: {r['name']}")
            continue
        x = identity(root / r["name"] / "trace.npz")
        need(x["seed"] == r["seed"] and x["checkpoint_sha256"] == r["versions"][0]["sha256"], f"{r['name']} is not the recording of the list")
        test.append(x) if r["use"] == "test" else train[r["walker"]].append(x)
    train["s2"] += [identity(p) for p in s2_more]
    test += [identity(p) for p in tests]
    for w, rs in train.items():
        need(rs, f"no training recording of {w}")
        need(all(x["checkpoint_sha256"].startswith(WALKERS[w]) and abs(x["floor"] - FLOOR) < 1e-6 and abs(x["step_dt"] - 0.02) < 1e-9 for x in rs),
             f"a recording of {w} has another walker, floor or step")
    separate(sum(train.values(), []), test)
    return train, test


def counts(rows):
    """[fall, rows, 10-20, 20-30, 30-45, all rows of 10 or more] of one segment (rows as in the segment files)."""
    t = tilt_deg(rows[:, 6:9])
    return [int(rows[-1, -1] > 0.5), len(t), *(int(((t >= a) & (t < b)).sum()) for a, b in BINS), int((t >= BINS[0][0]).sum())]


def read(path):
    with np.load(path, allow_pickle=False) as z:
        validate_trace(z)
        tr = {k: z[k] for k in FIELDS}
    for n, s, e, _ in prep.episodes(tr["done"]):
        need(not tr["termination_observation"][s:e, n].any(), f"{path}: robot {n}: a fall label before the end")
        rows = prep.rows_of(tr, n, s, e)
        if int(tr["episode_step"][s, n]) == 1:
            rows = np.concatenate([sp.reset_row(tr, n, s, "zero")[None], rows])
        if len(rows) >= MIN_ROWS:
            yield f"env{n:03d}_r{s:05d}", rows


def choose_tilted(c, walker):
    """c [episodes, 6] (counts), walker [episodes]: the chosen ones, as a mask."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    c, s2, a, b = c.astype(float), walker == "s2", walker == "START", walker == "7101"
    sign, falls = np.where(s2, 1.0, -1.0), c[:, 0]
    rows, lo, hi = [falls * a - falls * b, falls * sign], [0, 0], [0, 0]
    for k in (1, 2, 3, 4):                                                      # |s2 - own| <= AIM * own, for all rows and every bin
        own = c[:, k] * ~s2
        rows += [c[:, k] * sign - AIM * own, c[:, k] * sign + AIM * own]
        lo, hi = [*lo, -np.inf, 0], [*hi, 0, np.inf]
    tilted = c[:, 2:5].sum(1)
    rows += [tilted * a - HALF[0] * tilted * ~s2, tilted * a - HALF[1] * tilted * ~s2]
    lo, hi = [*lo, 0, -np.inf], [*hi, np.inf, 0]
    noise = np.random.default_rng(SEED).random(len(c))                          # falls first, then tilted rows, then chance
    gain = falls * 1000 + tilted / tilted.mean() + 0.1 * noise
    r = milp(-gain, constraints=LinearConstraint(np.array(rows), lo, hi), integrality=np.ones(len(c)), bounds=Bounds(0, 1),
             options=dict(time_limit=300, mip_rel_gap=1e-3))
    need(r.x is not None, f"no choice of whole episodes meets the balance rules ({r.message})")
    m = r.x > 0.5
    need(m[s2].any() and falls[m].sum() > 0, "no choice of whole episodes with a fall meets the balance rules")
    return m


def choose_calm(rows, walker):
    order, m = np.random.default_rng(SEED).permutation(len(rows)), np.zeros(len(rows), bool)
    want = min(rows[walker == "s2"].sum() // 2, rows[walker == "START"].sum(), rows[walker == "7101"].sum()) * 0.99    # of each own walker
    for w, n in (("s2", 2 * want), ("START", want), ("7101", want)):
        for i in order[walker[order] == w]:
            if rows[i] <= n:
                m[i], n = True, n - rows[i]
    return m


def make(a):
    out, old = Path(a.out), Path(a.old).resolve()
    need(not out.exists(), f"{out} exists")
    train, test = sources(a.recordings, a.s2_more, a.test)
    names = [ln.split(",") for ln in (old / "segments/manifest.csv").read_text().split()[1:]]
    kept = [n for n in names if not n[0].startswith(f"{LEFT_OUT}_")]
    m = json.loads((old / "manifest.json").read_text())
    need(m["split_check_ok"] and len(kept) == OLD_FILES < len(names), f"{old}: {len(kept)} old files, {OLD_FILES} expected")
    need(not {x["sha256"] for x in m["sources"].values()} & {x["sha256"] for x in sum(train.values(), []) + test}, "a new or test recording is in the old pool")
    table = []                                                                  # first pass: count; second pass: write the chosen ones
    for w, rs in train.items():
        for x in rs:
            table += [(w, x["path"], f"{w}s{x['seed']}_{n}", *counts(r)) for n, r in read(x["path"])]
    walker, name, c = np.array([t[0] for t in table]), np.array([t[2] for t in table]), np.array([t[3:] for t in table])
    calm = c[:, 5] == 0
    print("there are: " + "; ".join(f"{w}: {len(rs)} recordings, {c[walker == w, 0].sum()} falls of {MIN_ROWS} rows or more, tilted rows "
          f"{c[(walker == w), 2:5].sum(0).tolist()}, calm episodes with {c[(walker == w) & calm, 1].sum()} rows" for w, rs in train.items()), flush=True)
    take = np.zeros(len(c), bool)
    take[~calm] = choose_tilted(c[~calm], walker[~calm])
    take[calm] = choose_calm(c[calm, 1], walker[calm])
    part = {n: f"{'calm' if q else 'tilted'}_{'s2' if w == 's2' else 'own'}" for n, w, q, t in zip(name, walker, calm, take) if t}
    for p in sorted({p for v in ARMS.values() for p in v}):
        (out / "parts" / p).mkdir(parents=True)
    lines = {}
    for w, rs in train.items():
        for x in rs:
            for n, r in read(x["path"]):
                n = f"{w}s{x['seed']}_{n}"
                if n in part:
                    np.savetxt(out / "parts" / part[n] / f"{n}.csv", r, delimiter=",", fmt="%.9g")
                    lines[n] = f"{n},{len(r)},{len(r)},1"
    startup = json.loads((old / "startup.json").read_text())
    startup["segments"] = [n for n in startup["segments"] if not n.startswith(f"{LEFT_OUT}_")]
    for arm, parts in ARMS.items():
        d = out / arm
        (d / "segments").mkdir(parents=True)
        new = {p.split("_")[0]: [n for n in name if part.get(n) == p] for p in parts}
        for n, *_ in kept:
            (d / "segments" / f"{n}.csv").symlink_to(old / "segments" / f"{n}.csv")
        for p in parts:
            for n in new[p.split("_")[0]]:
                (d / "segments" / f"{n}.csv").symlink_to(Path("../../parts") / p / f"{n}.csv")
        (d / "segments/manifest.csv").write_text("\n".join(["name,steps,rows,num_envs", *(",".join(n) for n in kept), *(lines[n] for k in new.values() for n in k)]) + "\n")
        (d / "startup.json").write_text(json.dumps(startup))
        (d / "new.json").write_text(json.dumps(new))
        used = {n.split("_env")[0] for k in new.values() for n in k}
        src = {k: v for k, v in m["sources"].items() if k != LEFT_OUT} | {t: x for w, rs in train.items() for x in rs if (t := f"{w}s{x['seed']}") in used}
        (d / "manifest.json").write_text(json.dumps(dict(sources=src, split_check_ok=True, split_check="go2_own_data_pool.py check", old=str(old)), indent=1))
    (out / "pools.json").write_text(json.dumps(dict(train=train, test=test, old=str(old), files=digests(out), code_sha256=sha256(__file__)), indent=1))
    return check(a)


def digests(out):
    """sha256 of every new file and of the lists of every arm."""
    files = [*sorted((out / "parts").glob("*/*.csv")), *(out / arm / f for arm in ARMS for f in ("segments/manifest.csv", "startup.json", "new.json", "manifest.json"))]
    return {str(f.relative_to(out)): sha256(f) for f in files}


def check(a):
    import pandas as pd
    out = Path(a.out)
    p = json.loads((out / "pools.json").read_text())
    train = sum(p["train"].values(), [])
    separate(train, p["test"])
    for x in train + p["test"]:
        need(sha256(x["path"]) == x["sha256"], f"{x['path']} changed")
    need(digests(out) == p["files"], "a file of the pools changed")
    walkers, total = ("s2", "START", "7101"), {}
    for part in sorted({q for v in ARMS.values() for q in v}):
        for f in sorted((out / "parts" / part).glob("*.csv")):
            w = f.name.split("s", 1)[0] if not f.name.startswith("s2s") else "s2"
            k = counts(pd.read_csv(f, header=None).values.astype(np.float32))
            need((k[5] == 0) == part.startswith("calm") and k[1] >= MIN_ROWS, f"{f.name} is in the wrong part")
            total[part, w] = np.add(total.get((part, w), 0), [1, *k, k[5] * k[0]])
    zero = np.zeros(8, int)
    print(f"{'part':11s} {'walker':6s} episodes  falls    rows   10-20   20-30   30-45 deg   tilted rows in fall episodes")
    for (part, w), v in total.items():
        print(f"{part:11s} {w:6s} {v[0]:8d} {v[1]:6d} {v[2]:7d} {v[3]:7d} {v[4]:7d} {v[5]:7d}       {100 * v[7] / max(v[6], 1):3.0f} %")
    get = lambda part, *ws: sum((total.get((part, w), zero) for w in ws), zero)
    s2, own = get("tilted_s2", "s2"), get("tilted_own", "START", "7101")
    off = lambda x, y: abs(x - y) / max(x, y, 1)
    bad = []
    for part, ws in dict(calm_s2=walkers[1:], calm_own=walkers[:1], tilted_s2=walkers[1:], tilted_own=walkers[:1]).items():
        bad += [f"{w} is in {part}" for w in ws if (part, w) in total]
    if not (s2[1] == own[1] > 0 and get("tilted_own", "START")[1] == get("tilted_own", "7101")[1]):
        bad.append(f"falls: s2 {s2[1]}, START {get('tilted_own', 'START')[1]}, 7101 {get('tilted_own', '7101')[1]}")
    bad += [f"{n}: s2 {s2[k]}, own {own[k]}" for k, n in ((2, "rows of tilted episodes"), (3, "10-20"), (4, "20-30"), (5, "30-45")) if off(s2[k], own[k]) > LIMIT]
    if off(s2[3:6].sum(), own[3:6].sum()) > LIMIT:
        bad.append("all tilted rows")
    c = [get("calm_s2", "s2")[2], 2 * get("calm_own", "START")[2], 2 * get("calm_own", "7101")[2]]
    if min(c) == 0 or max(c) / min(c) > 1 + CALM_LIMIT:
        bad.append(f"calm rows: s2, 2 x START, 2 x 7101 = {c}")
    share = get("tilted_own", "START")[3:6].sum() / max(own[3:6].sum(), 1)
    if not HALF[0] - 0.01 <= share <= HALF[1] + 0.01:
        bad.append(f"START holds {share:.2f} of the own tilted rows")
    first = None
    for arm, parts in ARMS.items():                                             # the arms are the planned parts on the same old files
        rows = [ln.split(",") for ln in (out / arm / "segments/manifest.csv").read_text().split()[1:]]
        olds = [r for r in rows if (out / arm / "segments" / f"{r[0]}.csv").resolve().parent == Path(p["old"]).resolve() / "segments"]
        news = {n for k in json.loads((out / arm / "new.json").read_text()).values() for n in k}
        want = {f.stem for q in parts for f in (out / "parts" / q).glob("*.csv")}
        first = first or olds
        if len(olds) != OLD_FILES or olds != first or any(r[0].startswith(f"{LEFT_OUT}_") for r in olds) or {r[0] for r in rows} - {r[0] for r in olds} != want or news != want:
            bad.append(f"{arm}: other files than planned")
        for r in rows:
            if not (out / arm / "segments" / f"{r[0]}.csv").is_file():
                bad.append(f"{arm}: {r[0]} is missing")
    need(not bad, "BALANCE: " + "; ".join(bad))
    print(f"OWN-DATA POOLS OK: {s2[1]} falls per arm (START and 7101 {s2[1] // 2} each), calm rows {c[0]}, START holds {share:.2f} of the own tilted rows; "
          f"{len(train)} training and {len(p['test'])} test recordings, none in both; pools {hashlib.sha256(json.dumps(p['files'], sort_keys=True).encode()).hexdigest()[:12]}")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    m, c = sub.add_parser("make"), sub.add_parser("check")
    for x in ("--recordings", "--old"):
        m.add_argument(x, required=True)
    m.add_argument("--s2-more", action="append", default=[], help="another x0.30 recording of s2 that is not in the old pool")
    m.add_argument("--test", action="append", default=[], help="a test recording outside the list")
    for x in (m, c):
        x.add_argument("--out", required=True)
    a = p.parse_args(argv)
    try:
        return dict(make=make, check=check)[a.mode](a)
    except (ValueError, OSError, KeyError) as e:
        print(f"OWN-DATA POOLS STOP: {type(e).__name__}: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
