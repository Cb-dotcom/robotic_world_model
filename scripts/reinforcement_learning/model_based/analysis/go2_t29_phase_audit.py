#!/usr/bin/env python3
"""T29 phase audit (22 Dec 2026, CPU, stdlib, read only; descriptive, outside every registered rule; T29's NOT CONFIRMED
verdict is unchanged). From the 52 evaluation cells of T29 (13 policies x 2 frictions x 2 seeds, eval/f*/<TAG>_cmd10_s*/
episodes.csv + episodes_summary.json) it counts, exactly, per policy, seed and friction:
  starts (CSV rows), censored episodes (still running at the end of the evaluation), starts observed through step 25 / 50
  (not censored, or censored after that step), falls (fall and not censored), first-command-phase falls in steps 1-25,
  26-50 and 51 to the change, change-phase falls, ambiguous episodes; and the first-50-step falls by simulated robot
  (env): distinct envs, the most from one env, and repeats across policies, pairs and seeds.
Phases as go2_cmd_exposure.cell (T36, 8bce7c3): a change is recorded when last_cmd_jump is finite; its step is
  c = length - steps_since_cmd_change and must lie in 490..510 (a timeout recording the step-999 change hides the 499 one,
  as T36 rebuilds); no change and length <= 501: first-command phase; no change and length > 501: AMBIGUOUS (kept apart).
  A fall's step is its episode length (steps after the reset, 0.02 s each).
With --t36-report, also reads T36's report.json for T29 as review-2026-12-22/check.py phase() does (same keys, same
  checks, problems instead of an exception) and compares its per-policy 25-step bins with the CSV counts.
Usage: go2_t29_phase_audit.py --t29 <T29 study folder> --out <new folder> [--t36-report <report.json or a glob of one>]
Exit: 0 every check passed; 1 problems (all written and printed); 2 refused (missing input, --out exists).
"""
import argparse
import csv
import glob
import json
import math
import sys
from pathlib import Path

TAGS = tuple(f"{a}290{k}" for a in ("ON", "OFF") for k in range(1, 7)) + ("START",)
FRICTIONS, SEEDS = ("f030", "f100"), (92, 93)
CHANGE_STEPS, NO_CHANGE_MAX, LATE_STEPS, EPISODE_STEPS = (490, 510), 501, (990, 1000), 1000
# T29 run log of 22 Dec (review-2026-12-22/check.py SURF): falls per policy, ON2901..ON2906, OFF2901..OFF2906, START
SURF = {"f100": ([1, 1, 3, 1, 2, 3], [1, 2, 7, 4, 2, 4], 7), "f030": ([1, 1, 0, 0, 0, 0], [0, 2, 0, 2, 0, 1], 13)}
EXPOSURE_S = 12800.0


def expected(tag, f):
    on, off, start = SURF[f]
    return start if tag == "START" else (on if tag.startswith("ON") else off)[int(tag[-1]) - 1]


def arm(tag):
    return "START" if tag == "START" else tag.rstrip("0123456789")


def truth(x):
    return str(x).strip() in ("True", "true", "1")


def read_cell(folder, problems):
    """One cell -> counts and per-fall records."""
    s = json.loads((folder / "episodes_summary.json").read_text())
    if float(s.get("episode_length_s", 0)) != 20.0 or [float(x) for x in s.get("command_resampling_time_range_s", [])] != [10.0, 10.0]:
        problems.append(f"{folder}: not the 20 s / 10 s protocol")
    with open(folder / "episodes.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    c = dict(starts=len(rows), censored=0, observed_25=0, observed_50=0, falls=0, first_1_25=0, first_26_50=0,
             first_51_change=0, change=0, ambiguous_episodes=0, ambiguous_falls=0, rebuilt_timeouts=0, exposure_s=0.0,
             first_fall_steps=[], change_fall_steps_since=[], early50=[])
    dt = float(s["step_dt"])
    has_start = bool(rows) and "start" in rows[0]
    for r in rows:
        L, cens = int(r["length"]), truth(r["censored"])
        fall = truth(r["fall"]) and not cens
        jump = float(r["last_cmd_jump"]) if r["last_cmd_jump"] not in ("", "nan", "NaN") else math.nan
        c["exposure_s"] += L * dt
        c["censored"] += cens
        c["observed_25"] += (not cens) or L >= 25
        c["observed_50"] += (not cens) or L >= 50
        c["falls"] += fall
        if not math.isnan(jump):
            ch = L - int(r["steps_since_cmd_change"])
            if not fall and not cens and L == EPISODE_STEPS and LATE_STEPS[0] <= ch <= LATE_STEPS[1]:
                c["rebuilt_timeouts"] += 1
            elif not CHANGE_STEPS[0] <= ch <= CHANGE_STEPS[1]:
                problems.append(f"{folder}: env {r['env']} length {L} changes command at step {ch}, outside {CHANGE_STEPS}")
            elif fall:
                c["change"] += 1
                c["change_fall_steps_since"].append(int(r["steps_since_cmd_change"]))
        elif L <= NO_CHANGE_MAX:
            if fall:
                c["first_fall_steps"].append(L)
                c["first_1_25" if L <= 25 else "first_26_50" if L <= 50 else "first_51_change"] += 1
                if L <= 50:
                    c["early50"].append(dict(env=int(r["env"]), start=int(r["start"]) if has_start else None, length=L))
        else:
            c["ambiguous_episodes"] += 1
            c["ambiguous_falls"] += fall
    if c["falls"] != int(s["summary"]["falls"]):
        problems.append(f"{folder}: CSV falls {c['falls']} != summary falls {s['summary']['falls']}")
    c["first_fall_steps"].sort()
    c["has_start_column"] = has_start
    return c


def pool(cells):
    out = {k: 0 for k in ("starts", "censored", "observed_25", "observed_50", "falls", "first_1_25", "first_26_50",
                          "first_51_change", "change", "ambiguous_episodes", "ambiguous_falls", "rebuilt_timeouts")}
    out["exposure_s"], out["first_fall_steps"], robots = 0.0, [], {}
    for seed, c in cells:
        for k in out:
            if k not in ("first_fall_steps",):
                out[k] += c[k]
        out["first_fall_steps"] += c["first_fall_steps"]
        for e in c["early50"]:
            robots[f"s{seed}/env{e['env']}"] = robots.get(f"s{seed}/env{e['env']}", 0) + 1
    out["first_fall_steps"].sort()
    out["early50_robots"] = dict(sorted(robots.items()))
    out["early50_distinct_robots"] = len(robots)
    out["early50_max_per_robot"] = max(robots.values(), default=0)
    return out


def repeats(cells):
    """First-50 falls of the same simulated robot (friction, seed, env) in several policies / at the same start step."""
    by_env, by_start = {}, {}
    for (f, tag, seed), c in cells.items():
        for e in c["early50"]:
            by_env.setdefault(f"{f}/s{seed}/env{e['env']}", []).append(tag)
            if e["start"] is not None:
                by_start.setdefault(f"{f}/s{seed}/env{e['env']}/start{e['start']}", []).append(tag)
    multi = lambda d: {k: sorted(v) for k, v in sorted(d.items()) if len(set(v)) > 1}
    seeds = {}
    for (f, tag, seed), c in cells.items():
        for e in c["early50"]:
            seeds.setdefault((f, tag, e["env"]), set()).add(seed)
    both = sorted(f"{f}/{tag}/env{env}" for (f, tag, env), s in seeds.items() if len(s) > 1)
    at0 = sum(e["start"] == 0 for c in cells.values() for e in c["early50"])
    n = sum(len(c["early50"]) for c in cells.values())
    return dict(first50_falls=n, at_first_episode_of_env_start0=at0 if all(c["has_start_column"] for c in cells.values()) else None,
                robots_in_several_policies=multi(by_env), same_start_in_several_policies=multi(by_start),
                same_policy_and_env_in_both_seeds=both)


def t36_check(path, audit, problems):
    """review-2026-12-22/check.py phase(), transcribed (problems instead of exceptions), plus the CSV comparison."""
    r = json.loads(Path(path).read_text())
    out, L = {}, []
    if r["problems"] or list(r["cells"].values()) != [52] or r["first_bins_steps"][:3] != [0, 25, 50]:
        problems.append(f"T36 report {path}: not one clean 52-cell T29 report with 25-step bins (cells {r['cells']}, "
                        f"{len(r['problems'])} problems)")
    for f in FRICTIONS:
        L.append(f"  {f} policy | starts | steps 1-25 | 26-50 | 51-change | change | total (log) | CSV 1-25 / 26-50 / 51-change / change")
        for a in ("ON", "OFF", "START"):
            sums = [0, 0]
            for tag in (t for t in TAGS if arm(t) == a):
                m = [v for k, v in r["groups"].items() if k.count(":") == 2 and k.endswith(f":{tag}@{f}")]
                if len(m) != 1:
                    problems.append(f"T36 report: {len(m)} groups for {tag}@{f}")
                    continue
                s, exp = m[0], expected(tag, f)
                hist, change = s["first_phase"]["fall_step_hist_25"], s["change_phase"]["falls"]
                if s["ambiguous"]["episodes"] or sum(hist) + change != exp or s["falls"] != exp or abs(s["exposure_s"] - EXPOSURE_S) > .01:
                    problems.append(f"T36 report {tag}@{f}: inconsistent (ambiguous {s['ambiguous']['episodes']}, bins + change "
                                    f"{sum(hist) + change}, falls {s['falls']}, log {exp}, exposure {s['exposure_s']})")
                csv_ = audit[f][tag]
                mine = [csv_["first_1_25"], csv_["first_26_50"], csv_["first_51_change"], csv_["change"]]
                theirs = [hist[0], hist[1], sum(hist[2:]), change]
                if mine != theirs or csv_["starts"] != s["episodes"]:
                    problems.append(f"T36 report {tag}@{f}: bins {theirs} / {s['episodes']} starts vs CSV {mine} / {csv_['starts']}")
                out[f"{tag}@{f}"] = dict(starts=s["episodes"], bins=theirs, total=s["falls"], log=exp)
                L.append(f"  {tag} | {s['episodes']} | {hist[0]} | {hist[1]} | {sum(hist[2:])} | {change} | {s['falls']} ({exp}) | "
                         + " / ".join(map(str, mine)))
                sums[0] += hist[0]
                sums[1] += hist[1]
            L.append(f"  {a} 1-25 / 26-50 / 1-50: {sums[0]} / {sums[1]} / {sum(sums)}")
    return out, L


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--t29", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--t36-report", default=None)
    x = a.parse_args(argv)
    out, t29 = Path(x.out), Path(x.t29)
    if out.exists() or not t29.is_dir():
        print(f"T29 PHASE AUDIT: REFUSED ({out} exists or no folder {t29})")
        return 2
    rep = None
    if x.t36_report:
        hits = sorted(glob.glob(x.t36_report))
        if len(hits) != 1:
            print(f"T29 PHASE AUDIT: REFUSED (--t36-report {x.t36_report} matches {len(hits)} files {hits})")
            return 2
        rep = hits[0]
    problems, cells = [], {}
    found = sorted(p.parent for p in t29.glob("eval/f*/*_cmd*_s*/episodes.csv"))
    for c in found:
        tag, seed = c.name.split("_cmd")[0], int(c.name.rsplit("_s", 1)[1])
        cells[(c.parent.name, tag, seed)] = read_cell(c, problems)
    want = {(f, t, s) for f in FRICTIONS for t in TAGS for s in SEEDS}
    problems += [f"missing cell {k}" for k in sorted(want - set(cells))] + [f"unexpected cell {k}" for k in sorted(set(cells) - want)]
    per = {f: {t: pool([(s, cells[(f, t, s)]) for s in SEEDS if (f, t, s) in cells]) for t in TAGS} for f in FRICTIONS}
    for f in FRICTIONS:
        for t in TAGS:
            if per[f][t]["falls"] != expected(t, f):
                problems.append(f"{t}@{f}: CSV falls {per[f][t]['falls']} != the run log's {expected(t, f)}")
    arms = {f: {g: pool([(s, cells[(f, t, s)]) for t in TAGS if arm(t) == g for s in SEEDS if (f, t, s) in cells])
                for g in ("ON", "OFF", "START")} for f in FRICTIONS}
    rp = repeats(cells)
    L = [f"T29 PHASE AUDIT (descriptive; T29's verdict NOT CONFIRMED is unchanged): {len(cells)} cells under {t29}"]
    cols = ("starts | censored | observed 25 / 50 | falls | first-command 1-25 / 26-50 / 51-change | change | ambiguous eps / falls "
            "| first-50 falls: robots / max per robot | first-command fall steps")
    row = lambda name, c: (f"  {name} | {c['starts']} | {c['censored']} | {c['observed_25']} / {c['observed_50']} | {c['falls']} | "
                           f"{c['first_1_25']} / {c['first_26_50']} / {c['first_51_change']} | {c['change']} | "
                           f"{c['ambiguous_episodes']} / {c['ambiguous_falls']}")
    for f in FRICTIONS:
        L.append(f"== {f} per policy (seeds {SEEDS[0]} + {SEEDS[1]}) | {cols}")
        for t in TAGS:
            c = per[f][t]
            L.append(row(t, c) + f" | {c['early50_distinct_robots']} / {c['early50_max_per_robot']} | {c['first_fall_steps']}")
            for s in SEEDS:
                if (f, t, s) in cells:
                    cs = cells[(f, t, s)]
                    L.append(row(f"  {t} s{s}", cs) + " | envs " + (",".join(str(e["env"]) for e in cs["early50"]) or "-"))
        for g, c in arms[f].items():
            L.append(row(f"{g} total", c) + f" | {c['early50_distinct_robots']} / {c['early50_max_per_robot']}")
        L.append("  pairs ON/OFF first-command 1-25, 26-50: " + "; ".join(
            f"{k}: {per[f][f'ON290{k}']['first_1_25']}/{per[f][f'OFF290{k}']['first_1_25']}, "
            f"{per[f][f'ON290{k}']['first_26_50']}/{per[f][f'OFF290{k}']['first_26_50']}" for k in range(1, 7)))
    L.append(f"== first-50-step falls: {rp['first50_falls']}; in the first episode of an env (start step 0): "
             f"{rp['at_first_episode_of_env_start0']}")
    L.append(f"  same robot (friction, seed, env) in several policies: {len(rp['robots_in_several_policies'])} "
             + "; ".join(f"{k} {v}" for k, v in rp["robots_in_several_policies"].items()))
    L.append(f"  same robot and same start step in several policies: {len(rp['same_start_in_several_policies'])} "
             + "; ".join(f"{k} {v}" for k, v in rp["same_start_in_several_policies"].items()))
    L.append(f"  same policy and env index in both seeds: {len(rp['same_policy_and_env_in_both_seeds'])} "
             + ", ".join(rp["same_policy_and_env_in_both_seeds"]))
    t36 = None
    if rep:
        t36, tl = t36_check(rep, per, problems)
        L += [f"== T36 report {rep} (check.py phase() logic; per policy, first-command 25-step bins)"] + tl
    L += [f"PROBLEM: {p}" for p in problems]
    res = dict(label="descriptive; outside every registered rule", t29=str(t29), t36_report=rep, cells=len(cells),
               per_cell={f"{f}/{t}/s{s}": c for (f, t, s), c in sorted(cells.items())}, per_policy=per, per_arm=arms,
               repeats=rp, t36=t36, problems=problems)
    out.mkdir(parents=True)
    (out / "audit.json").write_text(json.dumps(res, indent=1))
    (out / "audit.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"T29 PHASE AUDIT: {'OK' if not problems else 'PROBLEMS (' + str(len(problems)) + ')'}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
