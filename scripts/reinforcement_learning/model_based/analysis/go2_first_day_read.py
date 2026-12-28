#!/usr/bin/env python3
"""First day, the reading (RULE-first-day.md, orders 17.67 C, 17.69 B), once, on the laptop's processor. All scores are the live run's own functions (LIVE = its worktree 231836a5cb25).

  read --fits DIR --root /mnt/UbuntuData/go2_sprint --h24 PT --norm NPZ --tools DIR --checks JSON JSON JSON --out NEW.json
       --checks: go2_fixed_checks.py of each pair, 7601 first, with --model H24=... --model control=<e1> --model first=<fd>
LINE 1  fd minus e1 of the pair, LINE 2  fd minus the random arm on top of e1: "not worse" = lower bound above -0.05 in 3 of 3 pairs and no guard missed; "worse" = upper bound under -0.05 in 3 of 3; else not decided.
GUARDS  calm limit of go2_fixed_checks.py; false falls after hard changes at most 4 points above e1 of the pair.
"repaired" only if fd is at most 0.05 under e1 on START's older test recordings, mean of the three pairs.
Exit: 0 written, 1 an input is not as planned.
"""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
BAR, FALSE = 0.05, 0.04
PAIRS = (7601, 7602, 7603)
WORDS = {1: ("10.7 robot minutes of hard walking repaired the model at least as well as the near-falls from 1,024 robot minutes together with the falls of another walker", "The model needs more than these 10.7 minutes."),
         2: ("We measured no loss from leaving out the earlier 1,024 robot minutes and the other walker's falls.", "The earlier data still help.")}


def line(k, diffs, missed, older):
    """diffs = [(point, low, high)] of the three pairs -> (result, words)"""
    if all(hi < -BAR for _, _, hi in diffs):
        return "worse", WORDS[k][1]
    if all(lo > -BAR for _, lo, _ in diffs) and not missed:
        good = WORDS[k][0]
        if k == 1:
            good += "." if older >= -BAR else ", on falls after the same hard commands."
            good = good if older >= -BAR else good.replace("repaired the model", "did for the model")
        return "not worse", good
    return "not decided", "not decided" + (f" (guard missed: {'; '.join(missed)})" if missed and all(lo > -BAR for _, lo, _ in diffs) else "")


def read(a):
    live = Path(os.environ.get("LIVE", Path.home() / "wt/live-refit")) / "scripts/reinforcement_learning/model_based"
    sys.path[:0] = [str(live), str(live / "analysis")]
    import go2_first_day as fd
    import go2_live_read as LR
    need, sha, load, root = LR.need, LR.sha, LR.load, Path(a.root)
    iv = lambda v: (float(v[0]), *(float(x) for x in np.nanpercentile(v[1:], [2.5, 97.5])))
    f3 = lambda v: "{:+.2f} [{:+.2f}, {:+.2f}]".format(*v)
    T, D, missed, older, out = [], {1: [], 2: []}, [], [], {}
    for s, c in zip(PAIRS, a.checks):
        d, e1, fit = root / f"live_s{s}", root / f"night6_family_s{s}/fits/e1_s{s}", Path(a.fits) / f"fd_s{s}"
        models = dict(H24=Path(a.h24), e1=e1 / "stop/wm_stop.pt", random=d / f"fits/er_s{s}/stop/wm_stop.pt", first=fit / "stop/wm_stop.pt", e5=root / f"night6_family_s{s}/fits/e5_s{s}/stop/wm_stop.pt")
        need((fit / "stop/reload_ok").is_file() and fd.main(["shares", "--fit", str(fit)]) == 0, f"{fit}: not a finished fit with the planned draws")
        base, p, bundle = load(e1 / "wm.pt.pilot.json"), load(fit / "wm.pt.pilot.json"), load(Path(a.fits).parent / f"pools/s{s}/first_day.json")
        bad = [k for k in LR.SAME if k != "script_sha256" and base.get(k) != p.get(k)]
        need(not bad and p["new_segments_sha256"] == bundle["files"]["fd/new.json"], f"first day {s} differs from e1 in {bad or 'its pool'}")
        x = load(c)
        need({n: x["models"][m]["sha256"] for n, m in (("H24", "H24"), ("e1", "control"), ("first", "first"))} == {n: sha(models[n]) for n in ("H24", "e1", "first")}, f"{c} is of other models")
        tests = [(str(t), d / f"rec/test_{t}.npz") for t in LR.tests_of(d, s)]
        for t, f in tests:
            LR.recorded(f, "random", int(t), LR.TEST_SIZE)
        K, falls = LR.kept(models, a.norm, tests)
        need(falls >= LR.FALLS, f"only {falls} usable falls")
        W, moments = LR.false_falls(models, a.norm, a.tools, tests)
        old = [(str(r["seed"]), r["path"]) for r in load(root / "own_data_pools/pools.json")["test"] if r["checkpoint_sha256"].startswith(fd.START) and abs(r["floor"] - fd.P.FLOOR) < 1e-6]
        S, sfalls = LR.kept(models, a.norm, old)
        parts = [(str(f), f) for f in sorted((Path(a.fits).parent / f"pools/s{s}/parts").glob("*.csv"))]
        heart, hfalls = LR.kept(dict(first=models["first"]), a.norm, parts)
        D[1].append(iv(K["first"] - K["e1"]))
        D[2].append(iv(K["first"] - K["random"]))
        older.append(float(S["first"][0] - S["e1"][0]))
        missed += [f"{s} calm limit"] * any(m.startswith("first:") for m in x["calm_missed"]) + [f"{s} false falls"] * (W["first"] > W["e1"] + FALSE + 1e-9)
        k = list(bundle["episodes"].values())
        T += [f"PAIR {s}: {falls} usable falls of START, {sfalls} in the older recordings. Cost of the first day: 10.7 robot minutes and {k.count('fall')} falls",
              "model | kept [95 %] | kept, older recordings | false falls after hard commands, %"]
        T += [f"{n} | {LR.iv(K[n])} | {LR.iv(S[n])} | {100 * W[n]:.2f}" for n in models]
        T += [f"first day minus e1 {f3(D[1][-1])}; minus random on top of e1 {f3(D[2][-1])}; kept on the {hfalls} falls it was trained on {heart['first'][0]:.2f}"]
        out[s] = dict(kept={n: iv(v) for n, v in K.items()}, older={n: iv(v) for n, v in S.items()}, false_falls=W, usable_falls=falls, moments=moments)
    res = {k: line(k, D[k], missed, float(np.mean(older))) for k in D}
    T += [f"older recordings, first day minus e1, mean of three pairs: {np.mean(older):+.3f} (not under -0.05 for the word 'repaired')", "GUARD MISSED: " + ("; ".join(missed) or "none"),
          f"LINE 1, against e1 (a low bar): {res[1][0].upper()}: {res[1][1]}", f"LINE 2, against random on top of e1: {res[2][0].upper()}: {res[2][1]}",
          f"7603 alone, the pair looked at least: line 1 {f3(D[1][2])}, line 2 {f3(D[2][2])}"]
    with Path(a.out).open("x") as f:
        json.dump(dict(pairs=out, lines={k: dict(result=v[0], words=v[1], diffs=D[k]) for k, v in res.items()}, older=older, guard_missed=missed, text=T, tool_sha256=sha(__file__)), f, indent=1)
    print("\n".join(T))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="mode", required=True).add_parser("read")
    for x in ("--fits", "--root", "--h24", "--norm", "--tools", "--out"):
        s.add_argument(x, required=True)
    s.add_argument("--checks", nargs=3, required=True)
    a = p.parse_args(argv)
    try:
        read(a)
        return 0
    except (ValueError, OSError, KeyError) as e:
        print(f"FIRST DAY READ STOP: {type(e).__name__}: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
