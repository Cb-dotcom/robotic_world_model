#!/usr/bin/env python3
"""T36: falls and time at risk after episode starts and command changes, from EXISTING evaluation cells (read-only,
CPU, stdlib only). Writes only --out (a new folder).

What the archived cells hold (eval_episode_stats.py + episode_stats.py): one CSV row per episode with its length,
fall / censored, steps_since_cmd_change (steps from the LAST xy-command change, or from the episode start if none) and
last_cmd_jump (|xy jump| of that change, NaN if none); no per-step record, no yaw / heading command, no command vector.
Why that is enough under the T28 / T32 protocol, and checked per cell: episodes are 20 s and commands resample every
10 s (summary episode_length_s, command_resampling_time_range_s). The real cells (census, 19 Dec) resample at steps
499 and 999, or 500 and 1000: one mid-episode change with exposure after it, plus one at the end. When the end one is
recorded (999) it hides the mid one, which is rebuilt at c - 500 for timeouts (LATE_STEPS). Per episode:
  change recorded (jump finite)  start phase [0, c) and change phase [0, L - c), c = L - steps_since in 490..510
                                 (outside: the cell breaks the assumption and is reported, not used)
  no change, L <= 501            start phase [0, L)
  no change, L > 501             AMBIGUOUS after step 500: a resample to the same xy command (standing -> standing) or
                                 one on the done step is invisible; its start phase [0, 500) is counted, the rest and
                                 any fall are kept apart
Per tag and friction (and pooled per friction): falls and exposure by time since the event (BINS_S), rates per 1000 s,
and the review's window claim (falls 0.7-5.1 s after a start or 0.4-3.3 s after a change) as the share of falls in
those windows against the share of exposure in them (what a constant hazard gives). The summary key
falls_within_100_steps_of_cmd_change counts start-phase falls too; it is split here.
Usage: go2_cmd_exposure.py --launch <launch folder> [--launch ...] --out <new folder>   (exit 0; 2 refused)
"""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

BINS_S = (0.0, 0.5, 1.0, 2.0, 3.3, 5.1, 10.0, 20.0)
WINDOWS = dict(start=(0.7, 5.1), change=(0.4, 3.3))          # review-2026-12-18 README, N1 (unverified claim)
CHANGE_STEPS, NO_CHANGE_MAX = (490, 510), 501
# Census of the real T28 / T32 cells (t36_cmd_census.py, 19 Dec): the timer resamples at episode steps 499 and 999 (most
# episodes) or 500 and 1000 (the done step, not recorded). A timeout whose LAST recorded change is at 990-1000 therefore
# hides its mid-episode change at c - 500; the late change leaves at most one step before the timeout and is not counted.
LATE_STEPS, EPISODE_STEPS = (990, 1000), 1000


def clip(L, a, b):
    return max(0.0, min(L, b) - a)


def new():
    return dict(falls={p: [0] * (len(BINS_S) - 1) for p in ("start", "change")}, exposure={p: [0.0] * (len(BINS_S) - 1) for p in ("start", "change")},
                window=dict(falls=0, exposure_s=0.0), episodes=0, falls_total=0, ambiguous=dict(episodes=0, falls=0, exposure_s=0.0),
                within_100_steps=dict(summary_key=0, start=0, change=0), exposure_s=0.0,
                transitions_observed=0, reconstructed_timeouts=0, start_fall_steps=[], change_fall_steps=[])


def add(acc, phase, L, fall, dt):
    """One phase segment of length L s; fall at its end."""
    # L is an integer number of simulation steps. Keep exposure continuous
    # and classify events by step so exact (a, b] edges survive e.g. 35 * .02.
    step = round(L / dt)

    def in_interval(a, b):
        return math.floor(a / dt + 1e-9) < step <= math.floor(b / dt + 1e-9)

    for j, (a, b) in enumerate(zip(BINS_S[:-1], BINS_S[1:])):
        acc["exposure"][phase][j] += clip(L, a, b)
        acc["falls"][phase][j] += bool(fall and in_interval(a, b))
    w0, w1 = WINDOWS[phase]
    acc["window"]["exposure_s"] += clip(L, w0, w1)
    acc["window"]["falls"] += bool(fall and in_interval(w0, w1))
    acc["within_100_steps"][phase] += bool(fall and step <= 100)


def cell(folder, acc, problems):
    s = json.loads((folder / "episodes_summary.json").read_text())
    dt = float(s["step_dt"])
    if float(s.get("episode_length_s", 0)) != 20.0 or [float(x) for x in s.get("command_resampling_time_range_s", [])] != [10.0, 10.0]:
        problems.append(f"{folder}: episode {s.get('episode_length_s')} s, resampling {s.get('command_resampling_time_range_s')}: not the 20 s / 10 s protocol")
        return
    with open(folder / "episodes.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    tmp, bad = new(), 0
    for r in rows:
        L, ss, fall = int(r["length"]), int(r["steps_since_cmd_change"]), r["fall"] == "True" and r["censored"] == "False"
        jump = float(r["last_cmd_jump"]) if r["last_cmd_jump"] not in ("", "nan", "NaN") else math.nan
        tmp["episodes"] += 1
        tmp["exposure_s"] += L * dt
        tmp["falls_total"] += fall
        if not math.isnan(jump):
            c = L - ss
            timeout = r["fall"] == "False" and r["censored"] == "False"
            if timeout and L == EPISODE_STEPS and LATE_STEPS[0] <= c <= LATE_STEPS[1] and CHANGE_STEPS[0] <= c - 500 <= CHANGE_STEPS[1]:
                add(tmp, "start", (c - 500) * dt, False, dt)
                add(tmp, "change", (L - c + 500) * dt, False, dt)
                tmp["reconstructed_timeouts"] += 1
                continue
            if not CHANGE_STEPS[0] <= c <= CHANGE_STEPS[1]:
                bad += 1
                continue
            add(tmp, "start", c * dt, False, dt)
            add(tmp, "change", ss * dt, fall, dt)
            tmp["transitions_observed"] += 1
            if fall:
                tmp["change_fall_steps"].append(ss)
        elif L <= NO_CHANGE_MAX:
            add(tmp, "start", L * dt, fall, dt)
            if fall:
                tmp["start_fall_steps"].append(L)
        else:
            add(tmp, "start", 500 * dt, False, dt)
            tmp["ambiguous"]["episodes"] += 1
            tmp["ambiguous"]["falls"] += fall
            tmp["ambiguous"]["exposure_s"] += (L - 500) * dt
    if bad:
        problems.append(f"{folder}: {bad} episodes change command outside steps {CHANGE_STEPS}: cell not used")
        return
    tmp["within_100_steps"]["summary_key"] = int(s["summary"].get("falls_within_100_steps_of_cmd_change", 0))
    if tmp["falls_total"] != int(s["summary"]["falls"]):
        problems.append(f"{folder}: csv falls {tmp['falls_total']} != summary {s['summary']['falls']}")
    merge(acc, tmp)


def merge(acc, x):
    for p in ("start", "change"):
        acc["falls"][p] = [a + b for a, b in zip(acc["falls"][p], x["falls"][p])]
        acc["exposure"][p] = [a + b for a, b in zip(acc["exposure"][p], x["exposure"][p])]
    for k in ("window", "ambiguous", "within_100_steps"):
        for kk in acc[k]:
            acc[k][kk] += x[k][kk]
    for k in ("episodes", "falls_total", "exposure_s", "transitions_observed", "reconstructed_timeouts", "start_fall_steps", "change_fall_steps"):
        acc[k] += x[k]


def finish(acc):
    out = dict(acc)
    out["rates_per_1000s"] = {p: [1000.0 * f / e if e > 0 else None for f, e in zip(acc["falls"][p], acc["exposure"][p])] for p in ("start", "change")}
    out["window_share"] = dict(falls=acc["window"]["falls"] / acc["falls_total"] if acc["falls_total"] else None,
                               exposure=acc["window"]["exposure_s"] / acc["exposure_s"] if acc["exposure_s"] else None)
    return out


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--launch", action="append", required=True)
    a.add_argument("--out", required=True)
    x = a.parse_args(argv)
    out = Path(x.out)
    if out.exists():
        print(f"CMD EXPOSURE: REFUSED ({out} exists)")
        return 2
    groups, pooled, problems = {}, {}, []
    for la in x.launch:
        for folder in sorted(Path(la).glob("eval/f*/*_cmd*_s*")):
            if not (folder / "episodes.csv").is_file():
                continue
            tag, f = folder.name.split("_cmd")[0], folder.parent.name
            n0, tmp = len(problems), new()
            cell(folder, tmp, problems)
            if len(problems) == n0:
                merge(groups.setdefault(f"{Path(la).name}:{tag}@{f}", new()), tmp)
                merge(pooled.setdefault(f, new()), tmp)
    res = dict(bins_s=BINS_S, windows=WINDOWS, launches=x.launch, groups={k: finish(v) for k, v in groups.items()},
               pooled={k: finish(v) for k, v in pooled.items()}, problems=problems,
               cannot=["yaw-rate / heading changes (the CSV has the xy command only)", "command direction before / after",
                       "per-step states around a change (no per-step record)", "resamples to the same xy command and "
                       "changes on the done step (the AMBIGUOUS bucket)", "pushes (off in this protocol)"])
    out.mkdir(parents=True)
    (out / "exposure.json").write_text(json.dumps(res, indent=1))
    L = [f"CMD EXPOSURE ({len(groups)} tag-friction groups; bins {BINS_S} s; windows {WINDOWS})"]
    for k, v in list(res["pooled"].items()) + list(res["groups"].items()):
        L.append(f"{k}: {v['falls_total']} falls / {v['exposure_s']:.0f} s; after start {sum(v['falls']['start'])}, after change "
                 f"{sum(v['falls']['change'])}, ambiguous {v['ambiguous']['falls']} ({v['ambiguous']['episodes']} episodes), timeouts with the 499 change rebuilt "
                 f"{v.get('reconstructed_timeouts', 0)}; in the review "
                 f"windows {v['window']['falls']} falls = {v['window_share']['falls'] if v['window_share']['falls'] is not None else float('nan'):.2f} "
                 f"of falls vs {v['window_share']['exposure'] or float('nan'):.2f} of exposure; summary key <=100 steps "
                 f"{v['within_100_steps']['summary_key']} = start {v['within_100_steps']['start']} + change {v['within_100_steps']['change']}")
    L += [f"  PROBLEM {p}" for p in problems]
    (out / "exposure.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
