#!/usr/bin/env python3
"""T29 (#25) six-pair confirmation scorer: penalty ON (weight -1.0) vs OFF (0.0) after one Mixed refit. Read-only, CPU,
stdlib only. DRAFT 19 Dec 2026; the rule text RULE and the numbers in FROZEN are hashed by rule_sha256() and pinned
before launch (protocol CoGaR/t29_confirm/PROTOCOL.md). The endpoint never changes after results.

Input: pooled cells {"TAG@f": dict(falls, exposure_s, speed_ratio, track_per_step)} (go2_t23_launch.validated_cells via
the launch's report.json; f = "0.3" or "1"), the planned pairs [dict(block, seed, ON, OFF)] and START. A block is
complete when its ON and OFF have cells at both frictions; anything else is listed as incomplete, never imputed.
Primary (N1 / R2): nominal falls per block at equal exposure, d_k = ln((OFF_k + 0.5) / (ON_k + 0.5)).
Secondary: the same statistics at x0.30 (the "without sacrificing slippery-ground performance" part).
Descriptive: retention and movement vs START per arm and block (#19 guards), x0.30 improvement vs START (T28's rule),
pooled rates per 1000 s, per-block corrected ratios, the t interval of the geometric mean ratio.
Run: go2_t29_score.py --launch <T29 launch folder> --out <verdict.json>   |   go2_t29_score.py --rule-sha
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

FS, FN = "0.3", "1"                     # pooled-cell friction keys (f"{f:g}")
BASE_EXPOSURE_S = 12800.0               # 1x = 2 seeds x 32 envs x 10,000 steps x 0.02 s per policy and friction
FROZEN = dict(planned_blocks=6, continuity=0.5, pooled_ratio_max=0.80, one_sided_alpha=0.025, speed_min=0.80,
              track_margin=0.030, retention_fall_factor=1.25, retention_fall_slack=3.0, start_gm_max=0.80)
# Student t 0.975 quantiles by degrees of freedom (one-sided 0.025 = two-sided 0.05); n blocks -> df n - 1
T975 = {1: 12.706205, 2: 4.302653, 3: 3.182446, 4: 2.776445, 5: 2.570582, 6: 2.446912, 7: 2.364624, 8: 2.306004}
OUTCOMES = ("CONFIRMED", "TRADE-OFF", "ON BETTER AT NOMINAL, X0.30 NOT INTERPRETABLE", "REVERSED", "NOT CONFIRMED",
            "NOT INTERPRETABLE", "PARTIAL, DESCRIPTIVE ONLY", "NOT COMPARABLE")
RULE = (
    "T29 six-pair confirmation (#25), rule N1/R2. Blocks: the six planned pairs (one existing first-round Mixed model "
    "each); within a block ON (uncertainty_penalty_weight -1.0) and OFF (0.0) share the model file, H24A start, restored "
    "Adam state and learning rate, PPO seed, 300 updates and the evaluation cells; every policy has START's exposure at "
    "each friction. PRIMARY (nominal falls): d_k = ln((OFF_k + 0.5) / (ON_k + 0.5)); t = mean(d) / (sd(d) / sqrt(n)), sd "
    "with n - 1; sd = 0 gives t = +/-inf by the sign of mean(d), and no direction when mean(d) = 0. ON BETTER iff t > "
    "t_0.975(n - 1) AND pooled ON <= 0.80 x pooled OFF; OFF BETTER iff t < -t_0.975(n - 1) AND pooled OFF <= 0.80 x "
    "pooled ON; otherwise no decision (ties and 0 vs 0 can never win; no decision is never evidence of equivalence). "
    "SECONDARY (x0.30 falls): the same test. GUARDS (#19): in every block both arms speed_ratio >= 0.80 and "
    "track_per_step >= START - 0.030 at that friction. OUTCOME, in order: fewer than 6 complete blocks -> PARTIAL, "
    "DESCRIPTIVE ONLY (statistics shown, no verdict); unequal exposure -> NOT COMPARABLE; a nominal guard missed by either "
    "arm in any block -> NOT INTERPRETABLE; primary ON BETTER and an x0.30 guard missed -> ON BETTER AT NOMINAL, X0.30 NOT "
    "INTERPRETABLE; primary ON BETTER and secondary OFF BETTER -> TRADE-OFF; primary ON BETTER otherwise -> CONFIRMED; "
    "primary OFF BETTER -> REVERSED; otherwise NOT CONFIRMED. Statistical evidence is the primary test only. Practical "
    "improvement is reported separately: nominal retention vs START per arm and block (falls <= 1.25 x START + 3 x "
    "exposure multiple, speed_ratio >= 0.80, tracking >= START - 0.030), x0.30 improvement vs START per arm (fewer falls "
    "than START in every block AND geometric mean (arm + 0.5) / (START + 0.5) <= 0.80), pooled falls per 1000 s. The "
    "three T32 pilot pairs are never pooled with these blocks.")


def rule_sha256():
    return hashlib.sha256(json.dumps(dict(rule=RULE, frozen=FROZEN, t975=T975), sort_keys=True).encode()).hexdigest()


class ScoreInvalid(ValueError):
    pass


def paired(on, off, c=FROZEN["continuity"]):
    """R2 on per-block counts (lists, same order): t statistic, decision, geometric mean (ON + c) / (OFF + c) with its
    t interval, pooled counts."""
    n = len(on)
    d = [math.log((b + c) / (a + c)) for a, b in zip(on, off)]
    m = sum(d) / n if n else float("nan")
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1)) if n > 1 else float("nan")
    if n < 2:
        t = float("nan")
    elif sd > 0:
        t = m / (sd / math.sqrt(n))
    else:
        t = math.copysign(math.inf, m) if m != 0 else float("nan")
    crit = T975.get(n - 1)
    son, soff = sum(on), sum(off)
    k = FROZEN["pooled_ratio_max"]
    on_better = crit is not None and t > crit and son <= k * soff
    off_better = crit is not None and t < -crit and soff <= k * son
    half = crit * sd / math.sqrt(n) if crit is not None and sd == sd else float("nan")
    gm = math.exp(-m) if n else float("nan")
    return dict(n=n, d=d, mean_d=m, sd_d=sd, t=t, t_crit=crit, on_better=on_better, off_better=off_better,
                direction="ON BETTER" if on_better else "OFF BETTER" if off_better else "NO DECISION",
                gm_ratio_ON_OFF=gm, gm_ci95=[math.exp(-(m + half)), math.exp(-(m - half))] if half == half else None,
                pooled_ON=son, pooled_OFF=soff, pooled_ratio_ON_OFF=son / soff if soff else None,
                fewer_ON_blocks=sum(a < b for a, b in zip(on, off)), more_ON_blocks=sum(a > b for a, b in zip(on, off)),
                ties=sum(a == b for a, b in zip(on, off)))


def verdict(policies, pairs, n_planned=FROZEN["planned_blocks"]):
    """The T29 readout. pairs [dict(block, seed, ON, OFF)] in planned order; policies as in the docstring."""
    F = FROZEN
    if len({p["seed"] for p in pairs}) != len(pairs) or len({p["block"] for p in pairs}) != len(pairs):
        raise ScoreInvalid("pairs must have distinct blocks and PPO seeds")
    for f in (FS, FN):
        if f"START@{f}" not in policies:
            raise ScoreInvalid(f"no START cells at x{f}")
    have = lambda t: all(f"{t}@{f}" in policies for f in (FS, FN))
    done = [p for p in pairs if have(p["ON"]) and have(p["OFF"])]
    incomplete = [dict(block=p["block"], seed=p["seed"], missing=[f"{t}@{f}" for t in (p["ON"], p["OFF"]) for f in (FS, FN)
                                                                   if f"{t}@{f}" not in policies]) for p in pairs if p not in done]
    P = lambda t, f: policies[f"{t}@{f}"]
    expo = {f: sorted({round(P(t, f)["exposure_s"], 6) for t in ["START"] + [p[a] for p in done for a in ("ON", "OFF")]})
            for f in (FS, FN)}
    X = P("START", FN)["exposure_s"] / BASE_EXPOSURE_S
    st = {f: P("START", f) for f in (FS, FN)}
    moves = lambda x, f: dict(speed=x["speed_ratio"] >= F["speed_min"],
                              tracking=x["track_per_step"] >= st[f]["track_per_step"] - F["track_margin"])
    fall_bar = F["retention_fall_factor"] * st[FN]["falls"] + F["retention_fall_slack"] * X
    pick = lambda x: {q: x[q] for q in ("falls", "exposure_s", "speed_ratio", "track_per_step")}
    rows = []
    for p in done:
        r = dict(block=p["block"], seed=p["seed"], ON=p["ON"], OFF=p["OFF"])
        for f in (FS, FN):
            on, off = P(p["ON"], f), P(p["OFF"], f)
            r[f] = dict(ON=pick(on), OFF=pick(off), falls_ON_minus_OFF=on["falls"] - off["falls"],
                        ratio_ON_OFF=(on["falls"] + F["continuity"]) / (off["falls"] + F["continuity"]),
                        speed_ON_minus_OFF=on["speed_ratio"] - off["speed_ratio"],
                        track_ON_minus_OFF=on["track_per_step"] - off["track_per_step"],
                        guard={a: moves(x, f) for a, x in (("ON", on), ("OFF", off))})
            for a in ("ON", "OFF"):
                r[f]["guard"][a]["kept"] = all(r[f]["guard"][a].values())
        r["retention"] = {a: dict(falls=P(p[a], FN)["falls"] <= fall_bar, **{k: v for k, v in r[FN]["guard"][a].items() if k != "kept"})
                          for a in ("ON", "OFF")}
        for a in ("ON", "OFF"):
            r["retention"][a]["kept"] = all(r["retention"][a].values())
        rows.append(r)
    series = lambda a, f: [P(p[a], f)["falls"] for p in done]
    prim = paired(series("ON", FN), series("OFF", FN)) if done else None
    sec = paired(series("ON", FS), series("OFF", FS)) if done else None
    guards = {f: all(r[f]["guard"][a]["kept"] for r in rows for a in ("ON", "OFF")) for f in (FS, FN)}
    guards_on = {f: all(r[f]["guard"]["ON"]["kept"] for r in rows) for f in (FS, FN)}

    def vs_start(a):
        falls = series(a, FS)
        g = math.exp(sum(math.log((x + F["continuity"]) / (st[FS]["falls"] + F["continuity"])) for x in falls) / len(falls))
        improved = all(x < st[FS]["falls"] for x in falls) and g <= F["start_gm_max"]
        return dict(falls=falls, start=st[FS]["falls"], gm_ratio=g, result="IMPROVED" if improved else "NOT IMPROVED")

    pooled = {f: {a: dict(falls=sum(series(a, f)), exposure_s=sum(P(p[a], f)["exposure_s"] for p in done))
                  for a in ("ON", "OFF")} for f in (FS, FN)} if done else {}
    for f, x in pooled.items():
        for a in x.values():
            a["per_1000s"] = 1000 * a["falls"] / a["exposure_s"] if a["exposure_s"] else None
        x["START"] = dict(falls=st[f]["falls"], exposure_s=st[f]["exposure_s"], per_1000s=1000 * st[f]["falls"] / st[f]["exposure_s"])
    practical = dict(retention_kept_blocks={a: sum(r["retention"][a]["kept"] for r in rows) for a in ("ON", "OFF")},
                     x030_vs_START={a: vs_start(a) for a in ("ON", "OFF")} if done else {},
                     nominal_per_1000s_ON_minus_OFF=(pooled[FN]["ON"]["per_1000s"] - pooled[FN]["OFF"]["per_1000s"]) if done else None,
                     retention_fall_bar=fall_bar)
    n = len(done)
    if n < n_planned or len(pairs) != n_planned:
        outcome, why = "PARTIAL, DESCRIPTIVE ONLY", f"{n} of {n_planned} planned blocks complete"
    elif len(expo[FS]) != 1 or len(expo[FN]) != 1:
        outcome, why = "NOT COMPARABLE", f"unequal exposure {expo}"
    elif not guards[FN]:
        outcome, why = "NOT INTERPRETABLE", "a nominal movement guard missed"
    elif prim["on_better"] and not guards[FS]:
        outcome, why = "ON BETTER AT NOMINAL, X0.30 NOT INTERPRETABLE", "at least one arm missed an x0.30 movement guard"
    elif prim["on_better"] and sec["off_better"]:
        outcome, why = "TRADE-OFF", "ON fewer nominal falls, OFF fewer x0.30 falls"
    elif prim["on_better"]:
        outcome, why = "CONFIRMED", "ON fewer nominal falls; no x0.30 disadvantage detected (not proof of none)"
    elif prim["off_better"]:
        outcome, why = "REVERSED", "OFF fewer nominal falls"
    else:
        outcome, why = "NOT CONFIRMED", "no decision at nominal; not evidence of equivalence"
    return dict(outcome=outcome, label=f"T29 confirmation: {outcome} ({why})", scientific=n == n_planned == len(pairs) and
                outcome not in ("PARTIAL, DESCRIPTIVE ONLY", "NOT COMPARABLE"), rule=RULE, rule_sha256=rule_sha256(),
                frozen=FROZEN, n_blocks=n, n_planned=n_planned, incomplete=incomplete, exposure=expo, exposure_multiple=X,
                start={f: pick(st[f]) for f in (FS, FN)}, blocks=rows, primary=prim, secondary=sec, guards=guards,
                guards_ON=guards_on, pooled=pooled, practical=practical,
                limitation="fresh PPO and evaluation replications conditional on six existing model fits; not six new data "
                           "collections; the three T32 pilot pairs are kept separate")


def text(v):
    L = [v["label"], f"rule sha256 {v['rule_sha256']}; blocks {v['n_blocks']} of {v['n_planned']}; exposure {v['exposure_multiple']:g}x"]
    st = v["start"]
    L.append(f"START x0.30 {st[FS]['falls']} falls / speed {st[FS]['speed_ratio']:.3f} / track {st[FS]['track_per_step']:.4f}; "
             f"nominal {st[FN]['falls']} / {st[FN]['speed_ratio']:.3f} / {st[FN]['track_per_step']:.4f}; retention bar "
             f"{v['practical']['retention_fall_bar']:g}")
    for name, x in (("PRIMARY nominal", v["primary"]), ("SECONDARY x0.30", v["secondary"])):
        if x:
            ci = "n/a" if not x["gm_ci95"] else f"[{x['gm_ci95'][0]:.3f}, {x['gm_ci95'][1]:.3f}]"
            L.append(f"{name}: {x['direction']}; falls ON {x['pooled_ON']} / OFF {x['pooled_OFF']}; gm (ON+0.5)/(OFF+0.5) "
                     f"{x['gm_ratio_ON_OFF']:.3f} 95% t interval {ci}; t {x['t']:.3f} (crit {x['t_crit']}); ON fewer in "
                     f"{x['fewer_ON_blocks']}, more in {x['more_ON_blocks']}, ties {x['ties']}")
    for r in v["blocks"]:
        for f in (FS, FN):
            x = r[f]
            L.append(f"  block {r['block']} seed {r['seed']} x{f}: ON {x['ON']['falls']} / OFF {x['OFF']['falls']} falls, "
                     f"(ON+0.5)/(OFF+0.5) {x['ratio_ON_OFF']:.3f}, speed ON-OFF {x['speed_ON_minus_OFF']:+.3f}, track "
                     f"{x['track_ON_minus_OFF']:+.4f}; guards ON {x['guard']['ON']['kept']} OFF {x['guard']['OFF']['kept']}")
        L.append(f"  block {r['block']}: nominal retention vs START ON {r['retention']['ON']['kept']} OFF {r['retention']['OFF']['kept']}")
    for x in v["incomplete"]:
        L.append(f"  block {x['block']} seed {x['seed']}: INCOMPLETE (missing {', '.join(x['missing'])})")
    pr = v["practical"]
    if pr["x030_vs_START"]:
        L.append("PRACTICAL (descriptive): nominal retention kept in " + ", ".join(f"{a} {k}/{v['n_blocks']}" for a, k in
                 pr["retention_kept_blocks"].items()) + "; x0.30 vs START " + ", ".join(
                 f"{a} {x['result']} (gm {x['gm_ratio']:.3f})" for a, x in pr["x030_vs_START"].items()) +
                 f"; nominal falls per 1000 s ON - OFF {pr['nominal_per_1000s_ON_minus_OFF']:+.4f}")
    L.append(f"LIMITATION: {v['limitation']}")
    return "\n".join(L) + "\n"


def launch_verdict(folder):
    """The verdict of a T29 launch folder: its report's pooled cells and its manifest's planned pairs."""
    folder = Path(folder)
    rep = json.loads((folder / "report" / "report.json").read_text())
    pairs = json.loads((folder / "launch_manifest.json").read_text())["settings"]["t29"]["pairs"]
    v = verdict(rep["policies"], [{k: p[k] for k in ("block", "seed", "ON", "OFF")} for p in pairs])
    v["report_sha256"] = hashlib.sha256((folder / "report" / "report.json").read_bytes()).hexdigest()
    return v


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rule-sha", action="store_true", help="print the frozen rule's sha256 and exit")
    p.add_argument("--launch", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    if a.rule_sha:
        print(f"T29 RULE sha256 {rule_sha256()}")
        return 0
    if not (a.launch and a.out):
        p.error("--launch and --out are required (or --rule-sha)")
    try:
        if a.out.exists():
            raise ScoreInvalid(f"{a.out} exists: a verdict is never overwritten")
        v = launch_verdict(a.launch)
    except (ScoreInvalid, OSError, ValueError, KeyError) as e:
        print(f"[t29-score] REFUSED: {e!r}")
        return 3
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x") as f:
        json.dump(v, f, indent=1, default=float)
    a.out.with_suffix(".txt").write_text(text(v))
    print(text(v), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
