#!/usr/bin/env python3
"""Compare the old 32-robot fall test with a big one of the same policy (E3). CPU only, reads saved files.

  go2_big_test_compare.py --old A_s42/episodes.csv A_s43/episodes.csv --big big_s42/episodes.csv --out compare.json
  go2_big_test_compare.py --arms armA.csv armB.csv ...        # only checks that all arms have the same size

Each CSV comes from eval_episode_stats.py and has its *_summary.json beside it. Several files after --old or --big are
seeds of ONE policy and are pooled (falls and time are added, never rates).

Falls per 1000 s = falls / robot seconds, unfinished episodes included. The 95 % interval keeps the falls of one robot
together (one robot in one file = one cluster): the variance of the rate between robots is divided by the Poisson
variance; this factor, never below 1, shrinks the number of falls and the exact Poisson interval is taken for the
smaller number, with the t correction for the number of robots (Korn and Graubard). With 0 falls the factor cannot be
measured: only the t correction is applied.

Rows: all; first episode of each robot; later episodes; and the first second after ANY start (also in later episodes).
The last row is needed because later episodes begin with a start too: "first against later" alone cannot show that the
falls are start falls.

AGREES = the big rate lies inside the interval of the old test. shortcut: with few old falls this interval is wide and
almost any rate agrees, so read its width; use a longer old test if a real equality test is needed.

Open points: files with different conditions are refused. A different checkpoint PATH gives only a warning, because the
old files hold no hash of the policy.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
import sys

import numpy as np
from scipy import stats

SEALED = re.compile(r"(?<![a-z0-9])t15(?![0-9])|holdout|sealed|anymal", re.I)
CONDITION = ("task", "no_push", "cmd_resample_s", "step_dt", "episode_length_s")
START_S = 1.0


def read(path):
    path = Path(path)
    for text in (str(path), str(path.resolve())):
        if SEALED.search(text):
            raise ValueError(f"refused: {text} looks like a sealed set")
    meta = json.loads(path.with_name(path.stem + "_summary.json").read_text())
    if SEALED.search(f"{meta['task']} {meta['checkpoint']}"):
        raise ValueError(f"refused: {path} is a sealed or ANYmal test")
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    ep = {k: np.array([int(r[k]) for r in rows], np.int64) for k in ("env", "start", "length")}
    ep.update({k: np.array([r[k] == "True" for r in rows], bool) for k in ("fall", "censored")})
    n, steps = meta["num_envs"], meta["num_steps"]
    if (np.bincount(ep["env"], ep["length"], minlength=n) != steps).any() or (ep["fall"] & ep["censored"]).any() \
            or ep["fall"].sum() != meta["summary"]["falls"]:
        raise ValueError(f"{path}: the rows do not cover {n} robots x {steps} steps, or the falls differ from the summary")
    condition = {k: meta[k] for k in CONDITION}
    condition["friction"] = (meta.get("friction_shift") or {}).get("factor", 1.0)
    load = meta["summary"].get("side_load") or {}
    condition["side_load"] = [load.get("load_kg", 0.0), load.get("left_m", 0.0)]
    return dict(path=str(path), n=n, steps=steps, dt=meta["step_dt"], seed=meta["seed"], checkpoint=meta["checkpoint"],
                condition=condition, ep=ep, run=meta["summary"].get("run"))


def same(tests, keys):
    for key in keys:
        values = [t[key] for t in tests]
        if any(v != values[0] for v in values):
            raise ValueError(f"the tests differ in {key}: {values}")


def rate(falls, exposure_s, conf=0.95):
    """Falls per 1000 s with an interval that keeps robots together. One entry per robot."""
    k, e = np.asarray(falls, np.float64), np.asarray(exposure_s, np.float64)
    k, e = k[e > 0], e[e > 0]
    n, K, E = len(k), k.sum(), e.sum()
    if n < 2:
        raise ValueError("at least two robots are needed")
    r, a = K / E, (1 - conf) / 2
    factor = max(1.0, n / (n - 1) * float(((k - r * e) ** 2).sum()) / K) if K else 1.0
    shrink = (stats.norm.ppf(1 - a) / stats.t.ppf(1 - a, n - 1)) ** 2 / factor           # share of falls and time that counts
    K_eff, E_eff = K * shrink, E * shrink
    lo = stats.chi2.ppf(a, 2 * K_eff) / 2 / E_eff if K else 0.0
    hi = stats.chi2.ppf(1 - a, 2 * K_eff + 2) / 2 / E_eff
    return dict(falls=int(K), seconds=float(E), robots=n, per_1000s=float(1000 * r), lo=float(1000 * lo),
                hi=float(1000 * hi), cluster_factor=float(factor))


def table(tests):
    """The four rows, pooled over the seeds of one policy."""
    cells = {name: ([], []) for name in ("all", "first episode", "later episodes", "first second after any start")}
    for t in tests:
        ep, first, limit = t["ep"], t["ep"]["start"] == 0, round(START_S / t["dt"])
        for name, falls, steps in (
                ("all", ep["fall"], ep["length"]),
                ("first episode", ep["fall"] & first, ep["length"] * first),
                ("later episodes", ep["fall"] & ~first, ep["length"] * ~first),
                ("first second after any start", ep["fall"] & (ep["length"] <= limit), np.minimum(ep["length"], limit))):
            cells[name][0].append(np.bincount(ep["env"], falls, t["n"]))
            cells[name][1].append(np.bincount(ep["env"], steps, t["n"]) * t["dt"])
    out = {name: rate(np.concatenate(k), np.concatenate(e)) for name, (k, e) in cells.items()
           if np.concatenate(e).any()}
    out["fewest_completed_episodes"] = int(min(np.bincount(t["ep"]["env"][~t["ep"]["censored"]], minlength=t["n"]).min()
                                               for t in tests))
    return out


def compare(old, big):
    same(big, ("n", "steps"))
    same(old, ("n", "steps"))
    same(old + big, ("condition",))
    for group in (old, big):
        if len({t["seed"] for t in group}) != len(group):
            raise ValueError("the same seed is given twice")
    a, b = table(old), table(big)
    if b["fewest_completed_episodes"] < 2:
        raise ValueError("big test: a robot completed fewer than two episodes")
    rows = {}
    for name in a:
        if name in b and isinstance(a[name], dict):
            rows[name] = dict(old=a[name], big=b[name], agrees=bool(a[name]["lo"] <= b[name]["per_1000s"] <= a[name]["hi"]))
    return dict(rows=rows, agrees=rows["all"]["agrees"], checkpoints=sorted({t["checkpoint"] for t in old + big}),
                old=[{k: t[k] for k in ("path", "n", "steps", "seed", "run")} for t in old],
                big=[{k: t[k] for k in ("path", "n", "steps", "seed", "run")} for t in big])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--old", nargs="+")
    p.add_argument("--big", nargs="+")
    p.add_argument("--arms", nargs="+", help="only check: same robots, steps and condition in every file")
    p.add_argument("--out", type=Path, help="JSON with all numbers (must not exist)")
    a = p.parse_args(argv)
    if a.arms:
        if a.old or a.big or len(a.arms) < 2:
            p.error("--arms needs two or more files and stands alone")
        tests = [read(f) for f in a.arms]
        same(tests, ("n", "steps", "condition"))
        print(f"SAME SIZE: {len(tests)} files, {tests[0]['n']} robots x {tests[0]['steps']} steps each")
        return 0
    if not a.old or not a.big:
        p.error("give --old and --big, or --arms")
    if a.out and a.out.exists():
        p.error(f"{a.out} already exists")
    result = compare([read(f) for f in a.old], [read(f) for f in a.big])
    if len(result["checkpoints"]) > 1:
        print(f"WARNING: different policy paths, check that this is one policy: {result['checkpoints']}")
    print("falls per 1000 s [95 % interval, falls of one robot kept together]")
    for name, row in result["rows"].items():
        cells = [f"{row[k]['per_1000s']:.3f} [{row[k]['lo']:.3f}, {row[k]['hi']:.3f}] ({row[k]['falls']} falls, "
                 f"{row[k]['robots']} robots, factor {row[k]['cluster_factor']:.2f})" for k in ("old", "big")]
        print(f"  {name}: old {cells[0]} | big {cells[1]} | {'agrees' if row['agrees'] else 'DIFFERS'}")
    for t in result["big"]:
        if t["run"]:
            print(f"  {t['n']} robots x {t['steps']} steps: {t['run']['total_s']:.0f} s, "
                  f"peak {t['run']['device_used_peak_gb']:.2f} GB in use on the card")
    print(f"RESULT: the big test {'AGREES with' if result['agrees'] else 'DIFFERS from'} the old test")
    if a.out:
        a.out.write_text(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
