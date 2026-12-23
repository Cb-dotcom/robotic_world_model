#!/usr/bin/env python3
"""Sprint scorers (E8). Read only, CPU, numpy only for simulate. DRAFT: the one-page rule of each job must be approved first.

  job5  model error of the four collections A none, B random, C high motion, D unsure (six blocks, one neutral test)
  job6  falls of the seven walkers A to G in six blocks on two surfaces, START beside them
  simulate  how often the falls test says "fewer" although nothing differs, when falls are few

THE TEST is T34's (go2_t34_score.paired and BAR, imported, not copied): d_k = ln((F_k + 0.5) / (U_k + 0.5)) over the six blocks,
"U better" iff t > 2.571 AND pooled U <= 0.80 x pooled F. Every pair counts, also 0 against 0. There is no minimum number of falls;
20 falls is a planning number only. For job 5 the same t on ln(error F / error U), without the + 0.5 and without the pooled ratio
(as the T34 forecast readout did).
CONTRASTS (U vs F: U should be better)
  goal 1  B vs E          repaired model against today's recipe, same data
  goal 2  B vs F, B vs G  uncertainty penalty against none and against a motion penalty; both printed, a claim needs both
  goal 3  D vs B, D vs C  unsure moments against random and high motion; a claim needs both, on model error first, then on falls
  primary = falls on the new condition; the same test on the normal floor is printed and gives the TRADE-OFF label.
RESULT of a contrast: SHOWN / SHOWN, TRADE-OFF (U falls less on the new condition, F on the normal floor) / NOT SHOWN /
  NOT SHOWN, OPPOSITE DIRECTION SHOWN / NOT INTERPRETABLE. A trade-off is not a claim. "Not shown" says nothing about equality.
GUARDS as in T34: movement, both arms, every block, both surfaces: speed_ratio >= 0.80 and track_per_step >= START - 0.030, else NOT
  INTERPRETABLE. Retention against START on the normal floor (falls <= 1.25 x START + 3 per 12,800 s, speed, tracking) is
  printed for each arm and changes no result.
FIXED TEST LENGTH: every cell must have exactly the plan's exposure_s of its surface, else refused.
REFUSED (exit 3, no verdict): a missing cell or block, unequal length, a count that is not a whole number >= 0, and arm labels that do not
  fit the training record: collection, recipe and penalty of each arm (TREAT below); B, F and G share one model, B and E one
  data set, every other model and data set differs; a cell measured on another policy file than the one trained for that label.

Input (json)
  plan    {"seeds": [6 PPO seeds], "exposure_s": {"new": s, "normal": s}}        written before the first test
  job 6   {"policies": {"START@new": cell, "START@normal": cell, "B9601@new": cell, ...}, "training": {"B9601": record, ...}}
          tag = arm letter + seed; cell = falls, exposure_s, speed_ratio, track_per_step, policy_sha256
          record = collection, recipe, penalty, data_sha256, wm_sha256, policy_sha256
  job 5   {"metric": name, "test_sha256": h, "errors": {"B9601": {error, test_sha256}}, "training": {...}} (no penalty, no policy)
Usage
  go2_sprint_score.py job5 --plan P --report R5 --out NEW.json
  go2_sprint_score.py job6 --plan P --report R6 --goals 1 2 --out NEW.json            (first part of job 6: B, E, F, G)
  go2_sprint_score.py job6 --plan P --report R6 --goals 1 2 3 --job5 R5 --out NEW.json (goal 3 needs job 5 and arm A)
  go2_sprint_score.py simulate [--sims 20000]
Open points (simplest reading taken): the 0.80 pooled bar of T34 stays for falls; the retention slack grows with the test length (as in
T29); the movement guard keeps the fixed 0.80 on the new condition, where START itself may walk slower (START is printed).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import go2_t34_score as s34  # noqa: E402
from fall_rate import falls_per_1000s  # noqa: E402

NEW, NORMAL = "new", "normal"
TREAT = dict(A=("none", "repaired", "uncertainty"), B=("random", "repaired", "uncertainty"), C=("motion", "repaired", "uncertainty"),
             D=("unsure", "repaired", "uncertainty"), E=("random", "current", "uncertainty"), F=("random", "repaired", "none"),
             G=("random", "repaired", "motion"))                       # arm -> (collection, model recipe, penalty)
GOALS = {1: [("B", "E")], 2: [("B", "F"), ("B", "G")], 3: [("D", "B"), ("D", "C")]}
ARMS = {1: "BE", 2: "BFG", 3: "ABCD"}
CLAIM = {1: "the repaired model gives a walker that falls less", 2: "the uncertainty penalty reduces falls, beyond a motion penalty",
         3: "data from unsure moments give a walker that falls less"}
ERROR_BAR = dict(paired=dict(s34.BAR["paired"], continuity=0.0, pooled_ratio_max=math.inf))
Refused = s34.BarInvalid


def need(ok, why):
    if not ok:
        raise Refused(why)


def number(x, whole=False):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x >= 0 and (not whole or x == int(x))


def check_labels(training, seeds, arms, penalty=True):
    """Each label must carry the treatment, the data and the model that the design gives it."""
    keys = ("collection", "recipe", "penalty")[:3 if penalty else 2]
    extra = [t for t in training if t[1:] not in {str(s) for s in seeds}]
    need(not extra, f"walkers outside the planned blocks (a block is never replaced): {extra}")
    wm, data = {}, {}
    for s in seeds:
        for a in arms:
            r = training.get(f"{a}{s}")
            need(r is not None, f"no training record of {a}{s}")
            need(all(r.get(k) for k in ("wm_sha256", "data_sha256")), f"{a}{s}: the training record has no model or data hash")
            got = tuple(r.get(k) for k in keys)
            need(got == TREAT[a][:len(keys)], f"{a}{s} was trained as {got}, arm {a} is {TREAT[a][:len(keys)]}: wrong label")
            for kind, group, seen in (("model", {"F": "B", "G": "B"}.get(a, a), wm), ("data set", {"E": "B", "F": "B", "G": "B"}.get(a, a), data)):
                h = r["wm_sha256" if kind == "model" else "data_sha256"]
                need(seen.setdefault((group, s), h) == h, f"{a}{s} must have the same {kind} as {group}{s}")
    for kind, seen in (("model", wm), ("data set", data)):
        need(len(set(seen.values())) == len(seen), f"one {kind} appears under arms or blocks that must differ")


def check_plan(plan):
    seeds = plan["seeds"]
    need(len(seeds) == 6 == len(set(seeds)), f"the plan needs six different seeds, not {seeds}")
    need(set(plan["exposure_s"]) == {NEW, NORMAL} and all(number(x) and x for x in plan["exposure_s"].values()), "the plan needs exposure_s of new and normal")
    return seeds


def result(x, normal=None, guard=True):
    if not guard:
        return "NOT INTERPRETABLE"
    if x["direction"] == "U BETTER":
        return "SHOWN, TRADE-OFF" if normal and normal["direction"] == "F BETTER" else "SHOWN"
    return "NOT SHOWN, OPPOSITE DIRECTION SHOWN" if x["direction"] == "F BETTER" else "NOT SHOWN"


def score_job5(plan, rep):
    seeds, arms = check_plan(plan), ARMS[3]
    for s in seeds:
        for a in arms:
            e = rep["errors"].get(f"{a}{s}")
            need(e is not None, f"no model error of {a}{s}")
            need(number(e["error"]) and e["error"] > 0, f"{a}{s}: error {e['error']}")
            need(rep["test_sha256"] and e["test_sha256"] == rep["test_sha256"], f"{a}{s} was scored on another test set")
    check_labels(rep["training"], seeds, arms, penalty=False)
    err = {a: [rep["errors"][f"{a}{s}"]["error"] for s in seeds] for a in arms}
    con = {f"{u} vs {f}": dict(x := s34.paired(err[u], err[f], ERROR_BAR), result=result(x)) for u, f in GOALS[3]}
    return dict(metric=rep["metric"], errors=err, contrasts=con, claim=all(c["result"] == "SHOWN" for c in con.values()))


def score_job6(plan, rep, goals, rep5=None):
    seeds, bar, P = check_plan(plan), copy.deepcopy(s34.BAR), rep["policies"]
    arms = sorted(set("".join(ARMS[g] for g in goals)))
    need(3 not in goals or rep5 is not None, "goal 3 is read on model error first: give --job5")
    tags = ["START"] + [f"{a}{s}" for s in seeds for a in arms]
    missing = [f"{t}@{f}" for t in tags for f in (NEW, NORMAL) if f"{t}@{f}" not in P]
    need(not missing, f"missing cells, no verdict: {', '.join(missing)}")
    check_labels(rep["training"], seeds, arms)
    policy = {}
    for t in tags:
        for f in (NEW, NORMAL):
            c = P[f"{t}@{f}"]
            need(number(c["falls"], whole=True), f"{t}@{f}: falls {c['falls']}")
            need(number(c["speed_ratio"]) and number(c["track_per_step"]), f"{t}@{f}: speed or tracking is not a number >= 0")
            need(c["exposure_s"] == plan["exposure_s"][f], f"{t}@{f}: {c['exposure_s']} s, the plan fixed {plan['exposure_s'][f]} s for everyone")
            want = policy.setdefault(t, c["policy_sha256"] if t == "START" else rep["training"][t]["policy_sha256"])
            need(want and c["policy_sha256"] == want, f"{t}@{f} was measured on another policy file than {t}'s")
    need(len(set(policy.values())) == len(policy), "one policy file appears under two labels")

    falls = lambda a, f: [P[f"{a}{s}@{f}"]["falls"] for s in seeds]
    G = bar["guard"]
    slow = {a: [f"{a}{s}@{f}" for s in seeds for f in (NEW, NORMAL)
                if P[f"{a}{s}@{f}"]["speed_ratio"] < G["speed_min"]
                or P[f"{a}{s}@{f}"]["track_per_step"] < P[f"START@{f}"]["track_per_step"] - G["track_margin_vs_START"]] for a in arms}
    out = {}
    for g in goals:
        con = {}
        for u, f in GOALS[g]:
            new, normal = (s34.paired(falls(u, x), falls(f, x), bar) for x in (NEW, NORMAL))
            con[f"{u} vs {f}"] = dict(new=new, normal=normal, guard_missed=slow[u] + slow[f], result=result(new, normal, not slow[u] + slow[f]))
        out[g] = dict(contrasts=con, falls_claim=all(c["result"] == "SHOWN" for c in con.values()))
        out[g]["claim"] = out[g]["falls_claim"]
    five = None
    if 3 in goals:
        five = score_job5(plan, rep5)
        for t in (f"{a}{s}" for s in seeds for a in ARMS[3]):
            need(all(rep5["training"][t][k] == rep["training"][t][k] for k in ("wm_sha256", "data_sha256")), f"{t}: job 5 scored another model than job 6 trained on")
        out[3]["claim"] = five["claim"] and out[3]["falls_claim"]
    # T34's own retention code (go2_t19_score) reads the surfaces as "0.3" and "1"; its slack of 3 falls is for 12,800 s
    bar["t19"]["retention"]["fall_slack"] *= plan["exposure_s"][NORMAL] / 12800
    Q = {k.replace(f"@{NEW}", "@0.3").replace(f"@{NORMAL}", "@1"): c for k, c in P.items()}
    blocks = [dict({a: f"{a}{s}" for a in arms}, seed=s) for s in seeds]
    keep = {}
    for a in arms:
        v = s34.compare(Q, blocks, a, "B" if a != "B" else next(x for x in arms if x != "B"), bar)
        keep[a] = dict(retention=v["nominal_retention"]["result"], lost=[r["seed"] for r in v["pairs"] if not r["retention_U"]["kept"]],
                       new_vs_START=v["shifted_U_vs_START"]["gm_ratio"])
    rate = {a: {f: (sum(falls(a, f)), *falls_per_1000s(sum(falls(a, f)), 6 * plan["exposure_s"][f])) for f in (NEW, NORMAL)} for a in arms}
    return dict(goals=out, job5=five, arms=keep, rates=rate, start={f: P[f"START@{f}"] for f in (NEW, NORMAL)}, falls={a: {f: falls(a, f) for f in (NEW, NORMAL)} for a in arms})


def line(name, x, what, res):
    ci = "none (all blocks have the same ratio)" if x["sd_d"] == 0 else "[{:.3f}, {:.3f}]".format(*x["gm_ci95"])
    return f"  {name}: {res}; {what} ratio {x['gm_ratio_U_F']:.3f}, 95 % interval {ci}; t {x['t']:.3f} (limit {x['t_crit']:.3f}); lower in {x['fewer_U_blocks']} blocks, higher in {x['more_U_blocks']}, equal in {x['ties']}"


def text5(v):
    L = [f"JOB 5, model error ({v['metric']}); six blocks, one neutral test"]
    L += [f"  {a} {TREAT[a][0]}: " + " ".join(f"{e:.4g}" for e in v["errors"][a]) for a in v["errors"]]
    L += [line(k, x, "error", x["result"]) for k, x in v["contrasts"].items()]
    return "\n".join(L + [f"GOAL 3, model error: {'SHOWN' if v['claim'] else 'NOT SHOWN'} (needs D vs B and D vs C)"])


def text6(v, plan):
    L = ["JOB 6: falls per block, test length per policy " + ", ".join(f"{f} {x:g} s" for f, x in plan["exposure_s"].items()) + "; every pair counts"]
    for f in (NEW, NORMAL):
        s = v["start"][f]
        L.append(f"  START {f}: {s['falls']} falls, speed {s['speed_ratio']:.3f}, tracking {s['track_per_step']:.4f}")
    for a in v["falls"]:
        c, r, k = v["falls"][a], v["rates"][a], v["arms"][a]
        L.append(f"  {a} ({', '.join(TREAT[a])}): " + "; ".join(f"{f} {c[f]} = {r[f][0]}, {r[f][1]:.2f} per 1000 s [{r[f][2]:.2f}, {r[f][3]:.2f}]" for f in (NEW, NORMAL))
                 + f"; new condition / START {k['new_vs_START']:.3f}; normal walking {k['retention']}{' ' + str(k['lost']) if k['lost'] else ''}")
    L.append("  (these intervals count falls only; they leave out the spread between trained walkers)")
    if v["job5"]:
        L.append(text5(v["job5"]))
    for g, x in v["goals"].items():
        for k, c in x["contrasts"].items():
            L.append(line(k + ", new condition", c["new"], "falls", c["result"]))
            L.append(line(k + ", normal floor", c["normal"], "falls", result(c["normal"])))
            if c["guard_missed"]:
                L.append(f"    movement guard missed: {', '.join(c['guard_missed'])}")
        if g == 3:
            L.append(f"GOAL 3, falls: {'SHOWN' if x['falls_claim'] else 'NOT SHOWN'} (needs D vs B and D vs C)")
        L.append(f"GOAL {g}: {'SHOWN' if x['claim'] else 'NOT SHOWN'}: {CLAIM[g]}")
    return "\n".join(L + ['"Not shown" is not evidence that two walkers are equal.'])


def simulate(mean, sd, sims, seed=0, uniform=False):
    """Three arms B, F, G with the SAME expected falls. Share of studies where B "wins" against F (the claim direction), either wins,
    B wins against both, and the t limit alone is passed. sd = spread of ln(rate) between trained walkers (half shared in a block)."""
    import numpy as np
    r = np.random.default_rng(seed)
    if uniform:
        n = r.integers(0, 6, (sims, 3, 6))
    else:
        z = sd * math.sqrt(0.5) * (r.standard_normal((sims, 1, 6)) + r.standard_normal((sims, 3, 6)))
        n = r.poisson(mean * np.exp(z - sd ** 2 / 2))
    win = either = both = t = 0
    for b, f, g in n.tolist():
        x, y = s34.paired(b, f, s34.BAR), s34.paired(b, g, s34.BAR)
        win += x["u_better"]
        either += x["u_better"] or x["f_better"]
        both += x["u_better"] and y["u_better"]
        t += x["t"] > x["t_crit"]
    return dict(win=win / sims, either=either / sims, both=both / sims, t_only=t / sims)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for c in ("job5", "job6"):
        q = sub.add_parser(c)
        for k in ("--plan", "--report", "--out"):
            q.add_argument(k, type=Path, required=True)
    q.add_argument("--goals", type=int, nargs="+", choices=(1, 2, 3), required=True)
    q.add_argument("--job5", type=Path)
    q = sub.add_parser("simulate")
    q.add_argument("--sims", type=int, default=20000)
    a = p.parse_args(argv)
    if a.cmd == "simulate":
        print(f"Zero difference, six blocks, {a.sims} studies each. Share where B is called better than F | either direction | B better than F and G | t limit alone")
        for label, kw in [(f"mean {m:g} falls, walker spread {s:g}", dict(mean=m, sd=s)) for s in (0, 0.41, 1.0) for m in (0.25, 0.5, 1, 2, 3, 5)] + \
                         [("each count drawn evenly from 0 to 5", dict(mean=0, sd=0, uniform=True))]:
            r = simulate(sims=a.sims, **kw)
            print(f"  {label}: " + " | ".join(f"{100 * r[k]:.2f} %" for k in ("win", "either", "both", "t_only")))
        return 0
    try:
        plan, rep = json.loads(a.plan.read_text()), json.loads(a.report.read_text())
        if a.cmd == "job5":
            v = score_job5(plan, rep)
            t = text5(v)
        else:
            v = score_job6(plan, rep, sorted(set(a.goals)), json.loads(a.job5.read_text()) if a.job5 else None)
            t = text6(v, plan)
    except (Refused, KeyError, TypeError, OSError, json.JSONDecodeError) as e:
        print(f"[sprint-score] REFUSED: {type(e).__name__}: {e}")
        return 3
    sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x") as f:
        json.dump(dict(v, plan=plan, plan_sha256=sha(a.plan), report_sha256=sha(a.report), scorer_sha256=sha(Path(__file__)),
                       job5_sha256=sha(a.job5) if getattr(a, "job5", None) else None), f, indent=1)
    a.out.with_suffix(".txt").write_text(t + "\n")
    print(t)
    return 0


if __name__ == "__main__":
    sys.exit(main())
