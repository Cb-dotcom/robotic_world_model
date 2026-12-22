#!/usr/bin/env python3
"""T37 fresh training replication of the start-transient penalty effect (#25 follow-up; PI decision 22 Dec 2026).
Read-only, CPU, stdlib only. DRAFT 22 Dec 2026, not approved. The rule text RULE and the numbers in FROZEN are hashed by
rule_sha256(); PINNED_RULE_SHA256 is that hash, frozen before any T37 training or evaluation. verdict() refuses when they
differ (an edited rule can never score). Protocol: CoGaR/t37_spawn/PROTOCOL.md (section 5 = RULE, word for word).

Input (the launch's report/report.json, written by go2_t37_launch.T37Replication.stage_report):
  spawn     {"TAG@f": dict(start_falls, starts, falls_51_100, speed_ratio, track_per_step, episode_length_s [values],
            max_length, nonfall_not_100)}: 2.0 s spawn cells, the first 100 completed episodes per env, seeds 160 + 161
  policies  {"TAG@f": dict(falls, exposure_s, speed_ratio, track_per_step)}: the standard 20 s cells, seed 162
  traces    {"TAG@f": dict(progress_ratio_50, speed_ratio_50, rows_50, starts)}: T28's recorder on the tested policies
  standard_phases (descriptive) {"TAG@f": {"1-50": n, "51-500": n, "501-1000": n}}
and the planned pairs [dict(block, seed, ON, OFF)] (launch manifest settings t29.pairs). f = "0.3" or "1".
R2 (paired log-ratio t over blocks AND pooled <= 0.80) is T29's own function (go2_t29_score.paired, unchanged).
Run: go2_t37_score.py --launch <T37 launch folder> --out <verdict.json>   |   go2_t37_score.py --rule-sha
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import go2_t29_score as s29  # noqa: E402  (R2 and T975, frozen with T29's rule 7efe0ac9...)

FS, FN = s29.FS, s29.FN
FROZEN = dict(planned_blocks=6, continuity=0.5, pooled_ratio_max=0.80, one_sided_alpha=0.025, window_steps=50,
              spawn_episode_s=2.0, spawn_episode_steps=100, episodes_per_env=100, spawn_seeds=[160, 161], envs=32,
              starts_per_policy=6400, standard_seed=162, standard_exposure_multiple=0.5, speed_min=0.80, track_margin=0.030,
              g2_speed_factor=0.80, g2_track_margin=0.030, g3_progress_factor=0.80, start_fall_factor=1.25,
              start_fall_slack=3.0, retention_fall_factor=1.25, retention_fall_slack=3.0, ppo_seeds=[3701, 3702, 3703, 3704,
              3705, 3706], runs=list(range(6701, 6713)), penalty_on=-1.0, penalty_off=0.0, ppo_updates=300,
              inventory_sha256="2459abb9af299279a72536eb950e93bf07c191a84bcafbfbfb5c35f9feb5d26a",
              t29_rule_sha256="7efe0ac9455531eb831f7fe2abd0b5ad73f2faf2937e896c0619fe83e898d26d")
T975 = dict(s29.T975)
OUTCOMES = ("REPLICATED", "TRADE-OFF", "ON FEWER START FALLS AT NOMINAL, X0.30 NOT INTERPRETABLE", "REVERSED",
            "NOT REPLICATED", "NOT INTERPRETABLE", "PARTIAL, DESCRIPTIVE ONLY", "NOT COMPARABLE")
RULE = (
    "T37 fresh training replication of the start-transient penalty effect (#25 follow-up; PI decision 22 Dec 2026), rule "
    "S1/R2. Blocks: the six Mixed models T29 used (inventory sha256 2459abb9af29); in block k, ON_k "
    "(uncertainty_penalty_weight -1.0) and OFF_k (0.0) are fresh PPO lanes from H24A with its restored Adam state and "
    "learning rate, fresh PPO seed 3700 + k shared by ON_k and OFF_k, runs 6701-6712, 300 updates, the s2 reward, T16's "
    "startup reset bank and share; START = H24A unchanged. No lane is adopted; nothing is pooled with T29 or T32. SPAWN "
    "CELLS: eval_episode_stats.py with the Hydra override env.episode_length_s=2.0 (100-step episodes), 10 s commands, 32 "
    "envs x 10,000 steps, no pushes, std 0.5, seeds 160 + 161, x0.30 and nominal; per cell and env the first 100 "
    "completed episodes by start step, so every policy has exactly 6,400 observed starts per friction. A spawn cell is "
    "invalid unless its summary episode_length_s is 2.0, every completed non-fall episode is exactly 100 steps and no "
    "episode exceeds 100 steps. STANDARD CELLS: the T29 cell (20 s episodes) on seed 162, x0.30 and nominal. TRACES: "
    "T28's recorder (64 envs x 5,000 steps, 10 s commands, 20 s episodes) on every tested policy at x0.30 and nominal, one "
    "fresh seed each. PRIMARY (nominal spawn): S_a,k = start falls (fall, not censored, length <= 50 steps) of policy a "
    "in block k over its 6,400 starts; d_k = ln((S_OFF,k + 0.5) / (S_ON,k + 0.5)); t = mean(d) / (sd(d) / sqrt(n)), sd "
    "with n - 1; sd = 0 gives t = +/-inf by the sign of mean(d), and no direction when mean(d) = 0. ON BETTER iff t > "
    "t_0.975(n - 1) AND pooled ON <= 0.80 x pooled OFF; OFF BETTER iff t < -t_0.975(n - 1) AND pooled OFF <= 0.80 x "
    "pooled ON; otherwise no decision (ties and 0 vs 0 can never win; no decision is never evidence of equivalence). "
    "SECONDARY (x0.30 spawn): the same test. GUARDS, in every block at that friction, for both arms: G1 (#19, standard "
    "cells) speed_ratio >= 0.80 and track_per_step >= START's - 0.030; G2 (start movement, spawn cells) speed_ratio >= "
    "0.80 x the other arm's and track_per_step >= the other arm's - 0.030; G3 (not delayed movement, nominal traces) the "
    "first-second progress ratio (sum over trace rows at episode steps 1-50 of the base velocity along the command "
    "direction, divided by the sum of the commanded speed on those rows) > 0 and >= 0.80 x the other arm's. OUTCOME, in "
    "order: a missing or invalid spawn cell, standard cell or nominal trace, or fewer than 6 complete blocks -> PARTIAL, "
    "DESCRIPTIVE ONLY; observed starts not 6,400 for every policy at each friction, or unequal standard exposure -> NOT "
    "COMPARABLE; a nominal G1, G2 or G3 missed by either arm in any block -> NOT INTERPRETABLE; primary ON BETTER and an "
    "x0.30 G1 or G2 missed -> ON FEWER START FALLS AT NOMINAL, X0.30 NOT INTERPRETABLE; primary ON BETTER and secondary "
    "OFF BETTER -> TRADE-OFF; primary ON BETTER otherwise -> REPLICATED; primary OFF BETTER -> REVERSED; otherwise NOT "
    "REPLICATED. Statistical evidence is the primary test only. Practical success vs START is reported separately and "
    "never changes the outcome: per arm and block, nominal start falls <= 1.25 x START's + 3, and T29's nominal retention "
    "on the standard cells (falls <= 1.25 x START + 3 x exposure multiple, speed_ratio >= 0.80, tracking >= START - "
    "0.030). T29's verdict (NOT CONFIRMED) is unchanged by any T37 outcome.")
PINNED_RULE_SHA256 = "15f5752827ac913c385e82f3dff22eeb546c48bfd42536f40d5cea017668b6c2"   # rule_sha256() at freeze (22 Dec 2026)


def rule_sha256():
    return hashlib.sha256(json.dumps(dict(rule=RULE, frozen=FROZEN, t975=T975), sort_keys=True).encode()).hexdigest()


class ScoreInvalid(ValueError):
    pass


def spawn_valid(x):
    """A pooled spawn record whose cells all had 2.0 s episodes, no episode > 100 steps, no short time-out."""
    F = FROZEN
    return x is not None and x.get("episode_length_s") == [F["spawn_episode_s"]] and \
        x.get("max_length", 1e9) <= F["spawn_episode_steps"] and x.get("nonfall_not_100") == 0


def verdict(spawn, standard, traces, pairs, phases=None, n_planned=FROZEN["planned_blocks"]):
    """The T37 readout. pairs [dict(block, seed, ON, OFF)] in planned order; the rest as in the docstring."""
    if rule_sha256() != PINNED_RULE_SHA256:
        raise ScoreInvalid(f"the rule hashes to {rule_sha256()[:12]}, not the pinned {str(PINNED_RULE_SHA256)[:12]}: "
                           "an edited rule never scores")
    F, c = FROZEN, FROZEN["continuity"]
    if len({p["seed"] for p in pairs}) != len(pairs) or len({p["block"] for p in pairs}) != len(pairs):
        raise ScoreInvalid("pairs must have distinct blocks and PPO seeds")
    for f in (FS, FN):
        if not spawn_valid(spawn.get(f"START@{f}")) or f"START@{f}" not in standard:
            raise ScoreInvalid(f"no valid START spawn and standard cells at x{f}")
    def missing(t):
        m = [f"spawn:{t}@{f}" for f in (FS, FN) if not spawn_valid(spawn.get(f"{t}@{f}"))]
        m += [f"standard:{t}@{f}" for f in (FS, FN) if f"{t}@{f}" not in standard]
        return m + ([f"trace:{t}@{FN}"] if f"{t}@{FN}" not in traces else [])
    done = [p for p in pairs if not missing(p["ON"]) + missing(p["OFF"])]
    incomplete = [dict(block=p["block"], seed=p["seed"], missing=missing(p["ON"]) + missing(p["OFF"])) for p in pairs if p not in done]
    tags = ["START"] + [p[a] for p in done for a in ("ON", "OFF")]
    starts = {f: sorted({spawn[f"{t}@{f}"]["starts"] for t in tags}) for f in (FS, FN)}
    expo = {f: sorted({round(standard[f"{t}@{f}"]["exposure_s"], 6) for t in tags}) for f in (FS, FN)}
    st = {f: standard[f"START@{f}"] for f in (FS, FN)}
    ss = {f: spawn[f"START@{f}"] for f in (FS, FN)}
    rows = []
    for p in done:
        r = dict(block=p["block"], seed=p["seed"], ON=p["ON"], OFF=p["OFF"])
        for f in (FS, FN):
            sp = {a: spawn[f"{p[a]}@{f}"] for a in ("ON", "OFF")}
            sd = {a: standard[f"{p[a]}@{f}"] for a in ("ON", "OFF")}
            other = dict(ON="OFF", OFF="ON")
            g = {a: dict(g1_speed=sd[a]["speed_ratio"] >= F["speed_min"],
                         g1_tracking=sd[a]["track_per_step"] >= st[f]["track_per_step"] - F["track_margin"],
                         g2_speed=sp[a]["speed_ratio"] >= F["g2_speed_factor"] * sp[other[a]]["speed_ratio"],
                         g2_tracking=sp[a]["track_per_step"] >= sp[other[a]]["track_per_step"] - F["g2_track_margin"])
                 for a in ("ON", "OFF")}
            if f == FN:
                pr = {a: traces[f"{p[a]}@{FN}"]["progress_ratio_50"] for a in ("ON", "OFF")}
                for a in ("ON", "OFF"):
                    g[a]["g3_not_delayed"] = pr[a] > 0 and pr[a] >= F["g3_progress_factor"] * pr[other[a]]
            for a in ("ON", "OFF"):
                g[a]["kept"] = all(g[a].values())
            r[f] = dict(ON={**{k: sp["ON"][k] for k in ("start_falls", "starts", "falls_51_100", "speed_ratio", "track_per_step")},
                            "standard_falls": sd["ON"]["falls"]},
                        OFF={**{k: sp["OFF"][k] for k in ("start_falls", "starts", "falls_51_100", "speed_ratio", "track_per_step")},
                             "standard_falls": sd["OFF"]["falls"]},
                        ratio_ON_OFF=(sp["ON"]["start_falls"] + c) / (sp["OFF"]["start_falls"] + c), guard=g)
            if f == FN:
                r[f]["progress_ratio_50"] = pr
        bar = F["start_fall_factor"] * ss[FN]["start_falls"] + F["start_fall_slack"]
        rbar = F["retention_fall_factor"] * st[FN]["falls"] + F["retention_fall_slack"] * F["standard_exposure_multiple"]
        r["practical"] = {a: dict(start_falls_vs_START=spawn[f"{p[a]}@{FN}"]["start_falls"] <= bar,
                                  retention=standard[f"{p[a]}@{FN}"]["falls"] <= rbar and
                                  standard[f"{p[a]}@{FN}"]["speed_ratio"] >= F["speed_min"] and
                                  standard[f"{p[a]}@{FN}"]["track_per_step"] >= st[FN]["track_per_step"] - F["track_margin"])
                          for a in ("ON", "OFF")}
        rows.append(r)
    series = lambda a, f: [spawn[f"{p[a]}@{f}"]["start_falls"] for p in done]
    prim = s29.paired(series("ON", FN), series("OFF", FN)) if done else None
    sec = s29.paired(series("ON", FS), series("OFF", FS)) if done else None
    kept = lambda f, keys: all(r[f]["guard"][a][k] for r in rows for a in ("ON", "OFF") for k in keys)
    g12 = ("g1_speed", "g1_tracking", "g2_speed", "g2_tracking")
    guards = {FN: kept(FN, g12 + ("g3_not_delayed",)), FS: kept(FS, g12)}
    pooled = {}
    for f in (FS, FN):
        pooled[f] = {a: dict(start_falls=sum(series(a, f)), starts=sum(spawn[f"{p[a]}@{f}"]["starts"] for p in done),
                             falls_51_100=sum(spawn[f"{p[a]}@{f}"]["falls_51_100"] for p in done),
                             standard_falls=sum(standard[f"{p[a]}@{f}"]["falls"] for p in done),
                             standard_exposure_s=sum(standard[f"{p[a]}@{f}"]["exposure_s"] for p in done)) for a in ("ON", "OFF")}
        pooled[f]["START"] = dict(start_falls=ss[f]["start_falls"], starts=ss[f]["starts"], falls_51_100=ss[f]["falls_51_100"],
                                  standard_falls=st[f]["falls"], standard_exposure_s=st[f]["exposure_s"])
        for x in pooled[f].values():
            x["start_falls_per_1000_starts"] = 1000 * x["start_falls"] / x["starts"] if x["starts"] else None
    practical = {a: dict(start_falls_vs_START_blocks=sum(r["practical"][a]["start_falls_vs_START"] for r in rows),
                         retention_blocks=sum(r["practical"][a]["retention"] for r in rows)) for a in ("ON", "OFF")}
    n = len(done)
    if n < n_planned or len(pairs) != n_planned:
        outcome, why = "PARTIAL, DESCRIPTIVE ONLY", f"{n} of {n_planned} planned blocks complete"
    elif starts[FS] != [F["starts_per_policy"]] or starts[FN] != [F["starts_per_policy"]] or len(expo[FS]) != 1 or len(expo[FN]) != 1:
        outcome, why = "NOT COMPARABLE", f"observed starts {starts}, standard exposure {expo}"
    elif not guards[FN]:
        outcome, why = "NOT INTERPRETABLE", "a nominal movement guard (G1, G2 or G3) missed"
    elif prim["on_better"] and not guards[FS]:
        outcome, why = "ON FEWER START FALLS AT NOMINAL, X0.30 NOT INTERPRETABLE", "an x0.30 movement guard missed"
    elif prim["on_better"] and sec["off_better"]:
        outcome, why = "TRADE-OFF", "ON fewer nominal start falls, OFF fewer x0.30 start falls"
    elif prim["on_better"]:
        outcome, why = "REPLICATED", "ON fewer nominal start falls in fresh trainings; no x0.30 disadvantage detected (not proof of none)"
    elif prim["off_better"]:
        outcome, why = "REVERSED", "OFF fewer nominal start falls"
    else:
        outcome, why = "NOT REPLICATED", "no decision at nominal; not evidence of equivalence"
    return dict(outcome=outcome, label=f"T37 replication: {outcome} ({why})", scientific=outcome not in (
                    "PARTIAL, DESCRIPTIVE ONLY", "NOT COMPARABLE"), rule=RULE, rule_sha256=rule_sha256(), frozen=FROZEN,
                n_blocks=n, n_planned=n_planned, incomplete=incomplete, starts=starts, standard_exposure=expo,
                start={f: dict(spawn=ss[f], standard=st[f], trace=traces.get(f"START@{f}")) for f in (FS, FN)}, blocks=rows,
                primary=prim, secondary=sec, guards=guards, pooled=pooled, practical=practical, phases=phases or {},
                traces={k: v for k, v in traces.items()}, t29_verdict="NOT CONFIRMED (unchanged by T37)",
                limitation="fresh PPO replications conditional on the six existing model fits (not six new data collections "
                           "or refits); the 1 s window was chosen after seeing T32 and T29; a simulator reset is not a "
                           "hardware start")


def text(v):
    L = [v["label"], f"rule sha256 {v['rule_sha256']}; blocks {v['n_blocks']} of {v['n_planned']}; observed starts {v['starts']}",
         f"T29: {v['t29_verdict']}"]
    for name, x in (("PRIMARY nominal start falls (steps 1-50)", v["primary"]), ("SECONDARY x0.30 start falls", v["secondary"])):
        if x:
            ci = "n/a" if not x["gm_ci95"] else f"[{x['gm_ci95'][0]:.3f}, {x['gm_ci95'][1]:.3f}]"
            L.append(f"{name}: {x['direction']}; ON {x['pooled_ON']} / OFF {x['pooled_OFF']}; gm (ON+0.5)/(OFF+0.5) "
                     f"{x['gm_ratio_ON_OFF']:.3f} 95% t interval {ci}; t {x['t']:.3f} (crit {x['t_crit']}); ON fewer in "
                     f"{x['fewer_ON_blocks']}, more in {x['more_ON_blocks']}, ties {x['ties']}")
    L.append(f"GUARDS kept: nominal (G1+G2+G3) {v['guards'][FN]}, x0.30 (G1+G2) {v['guards'][FS]}")
    for r in v["blocks"]:
        for f in (FS, FN):
            x = r[f]
            extra = f"; progress 1-50 ON {x['progress_ratio_50']['ON']:.3f} OFF {x['progress_ratio_50']['OFF']:.3f}" if f == FN else ""
            L.append(f"  block {r['block']} seed {r['seed']} x{f}: start falls ON {x['ON']['start_falls']} / OFF "
                     f"{x['OFF']['start_falls']} of {x['ON']['starts']}; 51-100 ON {x['ON']['falls_51_100']} / OFF "
                     f"{x['OFF']['falls_51_100']}; spawn speed ON {x['ON']['speed_ratio']:.3f} OFF {x['OFF']['speed_ratio']:.3f}"
                     f"{extra}; guards ON {x['guard']['ON']['kept']} OFF {x['guard']['OFF']['kept']}")
    for x in v["incomplete"]:
        L.append(f"  block {x['block']} seed {x['seed']}: INCOMPLETE (missing or invalid {', '.join(x['missing'])})")
    for f, x in v["pooled"].items():
        per = lambda y: "n/a" if y["start_falls_per_1000_starts"] is None else f"{y['start_falls_per_1000_starts']:.3f}"
        L.append(f"POOLED x{f}: " + ", ".join(f"{a} {y['start_falls']} start falls / {y['starts']} starts ({per(y)} per 1000), "
                                              f"{y['standard_falls']} standard falls" for a, y in x.items()))
    if v["practical"]:
        L.append("PRACTICAL vs START (descriptive, never the outcome): " + ", ".join(
            f"{a} start falls <= 1.25 x START + 3 in {x['start_falls_vs_START_blocks']}/{v['n_blocks']} blocks, nominal "
            f"retention in {x['retention_blocks']}/{v['n_blocks']}" for a, x in v["practical"].items()))
    L.append(f"LIMITATION: {v['limitation']}")
    return "\n".join(L) + "\n"


def launch_verdict(folder):
    """The verdict of a T37 launch folder: its report's spawn, standard and trace records and its planned pairs."""
    folder = Path(folder)
    rep = json.loads((folder / "report" / "report.json").read_text())
    pairs = json.loads((folder / "launch_manifest.json").read_text())["settings"]["t29"]["pairs"]
    v = verdict(rep["spawn"], rep["policies"], rep["traces"], [{k: p[k] for k in ("block", "seed", "ON", "OFF")} for p in pairs],
                rep.get("standard_phases"))
    v["report_sha256"] = hashlib.sha256((folder / "report" / "report.json").read_bytes()).hexdigest()
    return v


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rule-sha", action="store_true", help="print the rule's sha256; exit 3 if it is not the pinned one")
    p.add_argument("--launch", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    if a.rule_sha:
        print(f"T37 RULE sha256 {rule_sha256()}")
        if rule_sha256() != PINNED_RULE_SHA256:
            print(f"[t37-score] PIN MISMATCH: pinned {PINNED_RULE_SHA256}")
            return 3
        return 0
    if not (a.launch and a.out):
        p.error("--launch and --out are required (or --rule-sha)")
    try:
        if a.out.exists():
            raise ScoreInvalid(f"{a.out} exists: a verdict is never overwritten")
        v = launch_verdict(a.launch)
    except (ScoreInvalid, OSError, ValueError, KeyError) as e:
        print(f"[t37-score] REFUSED: {e!r}")
        return 3
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x") as f:
        json.dump(v, f, indent=1, default=float)
    a.out.with_suffix(".txt").write_text(text(v))
    print(text(v), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
