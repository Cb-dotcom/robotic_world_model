#!/usr/bin/env python3
"""T32 (#28) per-round readout and stop rule for repeated online adaptation. Read-only, CPU, no numpy. DRAFT 17 Dec 2026
(protocol draft "repeated-online-protocol-draft.ai.md"; not frozen, never run).

Input (go2_t32_launch.py builds it after every round): pooled cells {"TAG@f": dict(falls, exposure_s, speed_ratio,
track_per_step)} from the validated sub-launch reports (START from round 1 only), the rounds so far [dict(round, blocks=
[dict(block, seed, U, C, F)])] (round 1: C = F, the draft's C_1 = F_1), gate stops {"r<r>b<k>": note}, and T28's frozen
bar (bar["t19"]: go2_t19_score's thresholds, unchanged). Exposure multiple X = START exposure / 12,800 s (1x = 2 seeds x
32 envs x 10,000 steps); every policy must have START's exposure at each friction (checked).
Per round r and block k (draft sections 5-7):
  retention (PRIMARY, nominal)  U_r falls <= fall_factor x START + fall_slack x X, speed_ratio >= speed_min, tracking >=
                                START - track_margin (also reported for C_r and F_r)
  movement (x0.30)              U_r speed_ratio >= shifted.speed_min and tracking >= START - track_margin_vs_START
  safety (x0.30)                U_r falls <= fall_factor x START(x0.30) + fall_slack x X
  paired U_r vs C_r             falls, (U + c) / (C + c), speed and tracking differences at both frictions (descriptive;
                                the x0.30 comparison at r >= 2 can show harm or nothing, draft section 7)
Cost (optional input "costs", {sub-launch name: go2_t32_launch.launch_cost + state}): every attempted sub-launch, gate-
stopped and errored ones included, is attached to its blocks' rows (r1: every block; r<r>_b<k>_U/_F: block k) and
summed in cost_totals; a STOP-GATE row keeps its block's cost. INCOMPLETE readouts carry the costs too.
Stop rule (draft section 6), applied after round r: a block stops on STOP-GATE (a gate stop recorded for it),
STOP-RETENTION, STOP-MOVEMENT or STOP-SAFETY; round r + 1 runs only if at least ceil(2 B / 3) of the B starting blocks
continue. A missing cell of a block without a gate stop makes the round INCOMPLETE: no stop decision.
Three scientific readouts (decision 2026-12-18; reporting only, they change no stop, quorum or STOP-GATE decision; the
frozen rule texts are RULES, the R3 thresholds INCREMENT): R1 round-one replication (U_1 vs F_1 and vs START, T28's arm
rule), R2 sustained round-two performance (U_2 vs F_2 and vs START, the same rule), R3 incremental effect of the second
refit (U_2 vs C_2 paired per block). Each lists every planned block of its round with its status (complete, stopped at a
gate, failed, not run) and every failed or retried attempt with its cost; fewer than 3 blocks is named in the label, and
R1 / R2 on fewer than all planned blocks are PARTIAL, DESCRIPTIVE ONLY, never PASS. R3 checks movement on both surfaces.
The T29 penalty-OFF pilot (off_readout): ON - OFF per block, descriptive, never part of R1-R3 or any decision.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import go2_t19_score as s19  # noqa: E402

BarInvalid = s19.BarInvalid
BASE_EXPOSURE_S = 12800.0          # 2 seeds x 32 envs x 10,000 steps x 0.02 s: the draft's "1x"
STOPS = ("STOP-GATE", "STOP-RETENTION", "STOP-MOVEMENT", "STOP-SAFETY")


def quorum(n_blocks):
    """Blocks that must continue for the next round to start (draft: 2 of 3; with B blocks ceil(2B/3))."""
    return math.ceil(2 * n_blocks / 3)


def block_launches(r, k):
    """The sub-launches that ran block k in round r (round 1: one sub-launch for every block)."""
    return ["r1"] if r == 1 else [f"r{r}_b{k}_U", f"r{r}_b{k}_F"]


# a launch's "falls" are falls during its recordings, never evaluation falls (those are in the readouts' cells)
COST_PARTS = {"core collection": lambda n: n not in ("r1_off", "r1_traces"), "T29 OFF pilot": lambda n: n == "r1_off",
              "diagnostic traces": lambda n: n == "r1_traces"}


def _sum(costs):
    out = {k: sum(c.get(k) or 0 for c in costs.values()) for k in ("recordings", "refits", "lanes", "cells", "wall_s", "gpu_wall_s")}
    for k in ("env_steps", "exposure_s", "falls", "resets"):
        vals = [c.get(k) for c in costs.values()]
        out[k] = None if None in vals else sum(vals)
    out.update(launches=len(costs), stopped=sorted(n for n, c in costs.items() if c.get("state") != "done"),
               unreadable=sorted(n for n, c in costs.items() if "error" in c))
    return out


def cost_totals(costs):
    """Sums over sub-launches; env steps, exposure, falls and resets are None when any attempt's count is unknown.
    parts: the same sums for the core collection (every round sub-launch, shadow included), the T29 OFF pilot and the
    diagnostic traces, kept apart so diagnostic recording falls are never read as collection falls."""
    return dict(_sum(costs), parts={k: _sum({n: c for n, c in costs.items() if f(n)}) for k, f in COST_PARTS.items()})


def missing_cells(policies, rounds, gates, bar):
    fr = [f"{bar[k]:g}" for k in ("shifted_friction", "nominal_friction")]
    tags = ["START"] + [b[a] for r in rounds for b in r["blocks"] if f"r{r['round']}b{b['block']}" not in gates
                        for a in ("U", "C", "F")]
    return sorted({f"{t}@{f}" for f in fr for t in tags if f"{t}@{f}" not in policies})


def readout(policies, rounds, bar, gates=None, n_blocks=None, costs=None):
    """The per-round readout and stop decisions of every round in `rounds` (the last one decides the next round)."""
    bar = s19.check_bar(bar)
    gates, costs = gates or {}, costs or {}
    n_blocks = n_blocks or len(rounds[0]["blocks"])
    spent = dict(costs=costs, cost_totals=cost_totals(costs))
    cost_of = lambda r, k: {n: costs[n] for n in block_launches(r, k) if n in costs}
    miss = missing_cells(policies, rounds, gates, bar)
    if miss:
        return dict(outcome="INCOMPLETE", reasons=[f"{len(miss)} cells missing: {', '.join(miss)}"], missing=miss, **spent)
    fs, fn = (f"{bar[k]:g}" for k in ("shifted_friction", "nominal_friction"))
    P = lambda t, f: policies[f"{t}@{f}"]
    for f in (fs, fn):
        expo = {round(x["exposure_s"], 6) for k, x in policies.items() if k.endswith(f"@{f}")}
        if len(expo) != 1:
            raise BarInvalid(f"exposure differs between policies at x{f}: {sorted(expo)}")
    X = P("START", fn)["exposure_s"] / BASE_EXPOSURE_S
    R, S, c = bar["retention"], bar["shifted"], bar["continuity"]
    st_s, st_n = P("START", fs), P("START", fn)
    fall_bar = lambda st: R["fall_factor"] * st["falls"] + R["fall_slack"] * X

    def retains(x):
        r = dict(falls=x["falls"] <= fall_bar(st_n), speed=x["speed_ratio"] >= R["speed_min"],
                 tracking=x["track_per_step"] >= st_n["track_per_step"] - R["track_margin"])
        return dict(r, kept=all(r.values()))

    pick = lambda x: {q: x[q] for q in ("falls", "exposure_s", "speed_ratio", "track_per_step")}
    out, alive = [], {b["block"] for b in rounds[0]["blocks"]}
    for rd in rounds:
        rows = []
        for b in rd["blocks"]:
            key = f"r{rd['round']}b{b['block']}"
            if key in gates:
                rows.append(dict(block=b["block"], seed=b["seed"], stops=["STOP-GATE"], gate=gates[key],
                                 cost=cost_of(rd["round"], b["block"])))
                continue
            U = P(b["U"], fs)
            mv = dict(speed=U["speed_ratio"] >= S["speed_min"],
                      tracking=U["track_per_step"] >= st_s["track_per_step"] - S["track_margin_vs_START"])
            ret = {a: retains(P(b[a], fn)) for a in ("U", "C", "F")}
            safe = U["falls"] <= fall_bar(st_s)
            stops = ["STOP-RETENTION"] * (not ret["U"]["kept"]) + ["STOP-MOVEMENT"] * (not all(mv.values())) + \
                    ["STOP-SAFETY"] * (not safe)
            paired = {f: dict(U=pick(P(b["U"], f)), C=pick(P(b["C"], f)), F=pick(P(b["F"], f)),
                              falls_U_minus_C=P(b["U"], f)["falls"] - P(b["C"], f)["falls"],
                              ratio_U_C=(P(b["U"], f)["falls"] + c) / (P(b["C"], f)["falls"] + c),
                              speed_U_minus_C=P(b["U"], f)["speed_ratio"] - P(b["C"], f)["speed_ratio"],
                              track_U_minus_C=P(b["U"], f)["track_per_step"] - P(b["C"], f)["track_per_step"]) for f in (fs, fn)}
            rows.append(dict(block=b["block"], seed=b["seed"], tags={a: b[a] for a in ("U", "C", "F")}, retention=ret,
                             movement=dict(mv, kept=all(mv.values())), safety=dict(falls=U["falls"], bar=fall_bar(st_s), kept=safe),
                             paired=paired, stops=stops, cost=cost_of(rd["round"], b["block"])))
        alive -= {r["block"] for r in rows if r["stops"]}
        alive &= {r["block"] for r in rows}            # a block not run in this round has stopped before it
        out.append(dict(round=rd["round"], blocks=rows, continuing=sorted(alive),
                        retention_kept=sum(1 for r in rows if "retention" in r and r["retention"]["U"]["kept"])))
    q = quorum(n_blocks)
    last = out[-1]
    return dict(outcome="SCORED", reasons=[], rounds=out, quorum=q, continuing=last["continuing"],
                next_round=len(last["continuing"]) >= q, exposure_multiple=X,
                bars=dict(nominal_falls=fall_bar(st_n), shifted_falls=fall_bar(st_s)),
                start={f: pick(P("START", f)) for f in (fs, fn)}, bar=bar, **spent)


def cost_text(c):
    na = lambda x, f="{:.0f}": "unknown" if x is None else f.format(x)
    return (f"{c['recordings']} recordings ({na(c['env_steps'])} env steps, {na(c['falls'])} recording falls, {na(c['resets'])} resets), "
            f"{c['refits']} refits, {c['lanes']} lanes, {c['cells']} cells, {c['wall_s']:.0f} s stage wall ({c['gpu_wall_s']:.0f} s GPU)")


def text(v):
    total = v.get("cost_totals")
    cost = (f"COST of every attempted sub-launch ({total['launches']}; stopped: {', '.join(total['stopped']) or 'none'}): "
            f"{cost_text(total)}\n" + "".join(f"  {k}: {cost_text(x)}\n" for k, x in total.get("parts", {}).items() if x["launches"])
            + "  (recording falls only; evaluation falls are the cells' counts above)\n") if total else ""
    if v["outcome"] == "INCOMPLETE":                  # the decision line stays last (the launcher's status note)
        return cost + f"T32 READOUT: INCOMPLETE (no stop decision): {'; '.join(v['reasons'])}\n"
    fmt = lambda x: f"{x['falls']} / {x['speed_ratio']:.3f} / {x['track_per_step']:.4f}"
    fs, fn = list(v["start"])
    L = [f"T32 readout; falls / speed_ratio / track_per_step; exposure {v['exposure_multiple']:g}x; START x{fs} "
         f"{fmt(v['start'][fs])}, nominal {fmt(v['start'][fn])}; nominal fall bar {v['bars']['nominal_falls']:g}, "
         f"x{fs} fall bar {v['bars']['shifted_falls']:g}"]
    for rd in v["rounds"]:
        L.append(f"ROUND {rd['round']}: U nominal retention kept in {rd['retention_kept']}/{len(rd['blocks'])} blocks; "
                 f"continuing {rd['continuing']}")
        for r in rd["blocks"]:
            if "gate" in r:
                L.append(f"  block {r['block']} seed {r['seed']}: STOP-GATE ({r['gate']})")
                L += [f"    spent by {n} ({c.get('state')}): {c['error'] if 'error' in c else cost_text(c)}"
                      for n, c in (r.get("cost") or {}).items()]
                continue
            for f, p in r["paired"].items():
                L.append(f"  block {r['block']} x{f}: U {fmt(p['U'])} | C {fmt(p['C'])} | F {fmt(p['F'])}; U - C falls "
                         f"{p['falls_U_minus_C']:+d}, (U+c)/(C+c) {p['ratio_U_C']:.3f}")
            L.append(f"  block {r['block']}: retention U {r['retention']['U']['kept']} C {r['retention']['C']['kept']} "
                     f"F {r['retention']['F']['kept']}; movement {r['movement']['kept']}; safety {r['safety']['kept']}; "
                     f"stops {', '.join(r['stops']) or 'none'}")
    L += [cost.rstrip("\n")] if cost else []
    L.append(f"NEXT ROUND: {'yes' if v['next_round'] else 'no'} ({len(v['continuing'])} blocks continue, {v['quorum']} needed)")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- R1, R2, R3 and the T29 OFF pilot (reporting only)
INCREMENT = dict(continuity=0.5, helps_gm_max=0.80, hurts_gm_min=1.25, min_blocks=2, planned_blocks=3)
R3_LABELS = ("SECOND REFIT HELPS", "NO CLEAR INCREMENT", "SECOND REFIT HURTS", "NOT INTERPRETABLE")
OFF_LABEL = "T29 descriptive pilot (3 blocks; sensitivity: 2-fold effect detected ≤ 0.12)"
_T28_RULE = ("T28's arm rule unchanged (go2_t28_score.arm_verdict on go2_t19_score.verdict): x0.30 vs Frozen IMPROVED and vs "
             "START IMPROVED = U fewer falls than the reference in every block AND geometric mean over blocks of (U + 0.5) / "
             "(ref + 0.5) <= 0.80, with #19's movement guards (speed_ratio >= 0.80, tracking >= START - 0.030; vs Frozen also "
             "tracking >= F - 0.030; a miss = NOT INTERPRETABLE); nominal retention KEPT in every block = falls <= 1.25 x START "
             "+ 3, speed_ratio >= 0.80, tracking >= START - 0.030; PASS = all three. Only complete blocks enter; the label names "
             "how many of the planned blocks did. A scientific PASS needs every planned block (3 of 3) complete; with fewer "
             "the same rule is computed with min_pairs lowered to that number and labelled PARTIAL, DESCRIPTIVE ONLY (never "
             "PASS). The continuation and stop rules are unchanged.")
RULES = dict(
    R1="R1 round-one replication: U_1 (the recipe's refit M_1, penalty ON) vs F_1 (frozen H24) and vs START, per block. " + _T28_RULE,
    R2="R2 sustained round-two performance: U_2 vs F_2 (frozen chain: PPO from F_1 in H24) and vs START, per block. " + _T28_RULE,
    R3=("R3 incremental effect of the second refit: U_2 vs C_2 (U_1 continued in M_1 without the second refit; same PPO seed "
        "and restored optimizer), paired per block at x0.30 and at nominal (T28's direct()): falls, (U + 0.5) / (C + 0.5) and "
        "its geometric mean, U fewer / more falls in k of the blocks, speed_ratio and tracking differences U - C. Label per "
        "friction: first NOT INTERPRETABLE if U or C misses that surface's movement guard in any block (x0.30: speed_ratio "
        ">= 0.80 and tracking >= START(x0.30) - 0.030, #19's shifted guard; nominal: speed_ratio >= 0.80 and tracking >= "
        "START(nominal) - 0.030, #19's retention guard); then SECOND REFIT HELPS = gm <= 0.80 AND U fewer falls in >= 2 "
        "blocks; SECOND REFIT HURTS = gm >= 1.25 (= 1 / 0.80) AND U more falls in >= 2 blocks; NO CLEAR INCREMENT otherwise. "
        "Descriptive: no stop, no quorum."),
    OFF=("T29 descriptive pilot: ON = U_1,k (penalty weight -1.0, i.e. 0.02 x disagreement per step) vs OFF = OFF_1,k "
         "(penalty weight 0.0: no penalty term), same M_1,k, start, optimizer, PPO seed, updates and evaluation cells; paired per "
         "block at x0.30 and at nominal: falls ON - OFF, (ON + 0.5) / (OFF + 0.5) and its geometric mean, speed_ratio and "
         "tracking ON - OFF. No pass / fail; never part of R1-R3, the quorum, the stop rule or round 2."))


def _frictions(bar):
    return [f"{bar[k]:g}" for k in ("shifted_friction", "nominal_friction")]


def _missing(policies, tags, bar):
    return sorted({f"{t}@{f}" for t in tags for f in _frictions(bar) if f"{t}@{f}" not in policies})


def t28_rule(policies, pairs, bar, recipe="M"):
    """go2_t28_score.arm_verdict for pairs [dict(seed, F, U)] (F = the frozen-side reference); below bar min_pairs the
    bar check is bypassed for this one call so the same rule runs with min_pairs = len(pairs)."""
    import go2_t28_score as s28
    b28 = dict(s28.BAR, t19=dict(bar, min_pairs=min(bar["min_pairs"], len(pairs))))
    blocks = [{"seed": p["seed"], "F": p["F"], recipe: p["U"]} for p in pairs]
    if len(pairs) >= bar["min_pairs"]:
        return s28.arm_verdict(policies, blocks, recipe, b28)
    saved = s19.check_bar
    s19.check_bar = lambda b: b                      # shortcut: module swap, single-threaded scorer only
    try:
        return s28.arm_verdict(policies, blocks, recipe, b28)
    finally:
        s19.check_bar = saved


def _done(name, rows, n_planned):
    done = [r for r in rows if r["status"] == "complete"]
    return done, f"{name} on {len(done)} of {n_planned} blocks"


def rule_readout(name, policies, rows, ref, bar, recipe="M", n_planned=3):
    """R1 / R2: U vs ref (F) and vs START with T28's rule on the complete blocks; every planned block listed."""
    done, scope = _done(name, rows, n_planned)
    base = dict(name=name, rule=RULES[name], blocks=rows, n_blocks=len(done))
    if not done:
        return dict(base, label=f"{scope}: NOT COMPUTED (no complete block)")
    miss = _missing(policies, ["START"] + [r["tags"][a] for r in done for a in ("U", ref)], bar)
    if miss:
        return dict(base, label=f"{scope}: INCOMPLETE (missing {', '.join(miss)})")
    try:
        v = t28_rule(policies, [dict(seed=r["seed"], F=r["tags"][ref], U=r["tags"]["U"]) for r in done], bar, recipe)
    except BarInvalid as e:
        return dict(base, label=f"{scope}: NOT COMPUTED ({e})")
    full = len(done) == n_planned == len(rows)
    if full:
        lab = "PASS" if v["passes"] else f"FAIL ({'; '.join(v['reasons'])})"
    else:                                   # reviewer 2026-12-18: 1 of 3 blocks gave PASS; partial is descriptive only
        lab = (f"PARTIAL, DESCRIPTIVE ONLY (a scientific PASS needs all {n_planned} planned blocks); on these blocks the "
               f"rule's criteria were {'met' if v['passes'] else 'not met'}" + ("" if v["passes"] else f" ({'; '.join(v['reasons'])})"))
    return dict(base, label=f"{scope}: {lab}", verdict=v, scientific_pass=full and v["passes"], full=full)


def increment(policies, rows, bar, n_planned=3):
    """R3: U_2 vs C_2 paired per block (T28's direct() comparison) with the R3 labels."""
    done, scope = _done("R3", rows, n_planned)
    base = dict(name="R3", rule=RULES["R3"], thresholds=INCREMENT, blocks=rows, n_blocks=len(done))
    if not done:
        return dict(base, label=f"{scope}: NOT COMPUTED (no complete block)")
    miss = _missing(policies, ["START"] + [r["tags"][a] for r in done for a in ("U", "C")], bar)
    if miss:
        return dict(base, label=f"{scope}: INCOMPLETE (missing {', '.join(miss)})")
    I, (fs, fn) = INCREMENT, _frictions(bar)
    c = I["continuity"]
    # each surface's own START and #19 guard (reviewer 2026-12-18: nominal speed 0.10 / tracking 0.40 gave HELPS)
    guard = {fs: (bar["shifted"]["speed_min"], bar["shifted"]["track_margin_vs_START"]),
             fn: (bar["retention"]["speed_min"], bar["retention"]["track_margin"])}
    moves = lambda x, f: (x["speed_ratio"] >= guard[f][0] and
                          x["track_per_step"] >= policies[f"START@{f}"]["track_per_step"] - guard[f][1])
    pick = lambda x: {q: x[q] for q in ("falls", "exposure_s", "speed_ratio", "track_per_step")}
    out = {}
    for f in (fs, fn):
        bl = []
        for r in done:
            U, C = policies[f"{r['tags']['U']}@{f}"], policies[f"{r['tags']['C']}@{f}"]
            bl.append(dict(block=r["block"], seed=r["seed"], U=pick(U), C=pick(C), falls_U_minus_C=U["falls"] - C["falls"],
                           ratio_U_C=(U["falls"] + c) / (C["falls"] + c), speed_U_minus_C=U["speed_ratio"] - C["speed_ratio"],
                           track_U_minus_C=U["track_per_step"] - C["track_per_step"], fewer_U=U["falls"] < C["falls"],
                           more_U=U["falls"] > C["falls"], moving=dict(U=moves(U, f), C=moves(C, f))))
        g = s19.gm([x["ratio_U_C"] for x in bl])
        fewer, more = sum(x["fewer_U"] for x in bl), sum(x["more_U"] for x in bl)
        if not all(x["moving"]["U"] and x["moving"]["C"] for x in bl):
            lab = "NOT INTERPRETABLE"
        elif g <= I["helps_gm_max"] and fewer >= I["min_blocks"]:
            lab = "SECOND REFIT HELPS"
        elif g >= I["hurts_gm_min"] and more >= I["min_blocks"]:
            lab = "SECOND REFIT HURTS"
        else:
            lab = "NO CLEAR INCREMENT"
        out[f] = dict(blocks=bl, gm_ratio_U_C=g, fewer_U_blocks=fewer, more_U_blocks=more, label=lab,
                      falls_U=sum(x["U"]["falls"] for x in bl), falls_C=sum(x["C"]["falls"] for x in bl))
    return dict(base, label=f"{scope}: x{fs} {out[fs]['label']}; nominal {out[fn]['label']}", frictions=out)


def off_readout(policies, rows, bar):
    """The T29 pilot: ON (U_1,k) - OFF (OFF_1,k) per block at both frictions; descriptive, no pass / fail.
    rows [dict(block, seed, ON, OFF, status, detail, cost)]."""
    done = [r for r in rows if r["status"] == "complete"]
    label = OFF_LABEL if len(done) == 3 else (f"T29 descriptive pilot ({len(done)} of {len(rows)} blocks; the 3-block "
                                              "sensitivity, 2-fold effect detected ≤ 0.12, does not apply)")
    base = dict(name="T29 OFF pilot", rule=RULES["OFF"], blocks=rows, n_blocks=len(done))
    if not done:
        return dict(base, label=label + ": NOT COMPUTED (no complete block)")
    miss = _missing(policies, [r[a] for r in done for a in ("ON", "OFF")], bar)
    if miss:
        return dict(base, label=label + f": INCOMPLETE (missing {', '.join(miss)})")
    c, out = INCREMENT["continuity"], {}
    for f in _frictions(bar):
        bl = []
        for r in done:
            on, off = policies[f"{r['ON']}@{f}"], policies[f"{r['OFF']}@{f}"]
            bl.append(dict(block=r["block"], seed=r["seed"], ON={q: on[q] for q in ("falls", "exposure_s", "speed_ratio", "track_per_step")},
                           OFF={q: off[q] for q in ("falls", "exposure_s", "speed_ratio", "track_per_step")},
                           falls_ON_minus_OFF=on["falls"] - off["falls"], ratio_ON_OFF=(on["falls"] + c) / (off["falls"] + c),
                           speed_ON_minus_OFF=on["speed_ratio"] - off["speed_ratio"],
                           track_ON_minus_OFF=on["track_per_step"] - off["track_per_step"]))
        out[f] = dict(blocks=bl, gm_ratio_ON_OFF=s19.gm([x["ratio_ON_OFF"] for x in bl]), falls_ON=sum(x["ON"]["falls"] for x in bl),
                      falls_OFF=sum(x["OFF"]["falls"] for x in bl),
                      equal_exposure=len({round(x[a]["exposure_s"], 6) for x in bl for a in ("ON", "OFF")}) == 1)
    if not all(x["equal_exposure"] for x in out.values()):
        label += ": NOT COMPARABLE (unequal exposure)"
    return dict(base, label=label, frictions=out)


def readouts(policies, status, bar, recipe="M", n_blocks=3):
    """R1 (round 1), R2 and R3 (round 2, when the plan has one): status {round: [dict(block, seed, tags {U, C, F}, status
    in complete / stopped / failed / not run, detail, cost {launch: launch_cost})]}. Reporting only: no stop decision."""
    bar = s19.check_bar(bar)
    out = dict(R1=rule_readout("R1", policies, status[1], "F", bar, recipe, n_blocks))
    if 2 in status:
        out.update(R2=rule_readout("R2", policies, status[2], "F", bar, recipe, n_blocks),
                   R3=increment(policies, status[2], bar, n_blocks))
    return out


def _attempts(c):
    """Stage attempts that did not finish cleanly or were retried, and retried record folders."""
    if "error" in c:
        return [c["error"]]
    a = [f"{s} {x.get('state')} ({x['wall_s']:.0f} s)" if x.get("wall_s") is not None else f"{s} {x.get('state')}"
         for s, x in (c.get("stages") or {}).items() if x.get("state") != "done" or ".attempt" in s]
    return a + [f"{x['folder']}: {x['recordings']} recordings" for x in c.get("record") or [] if x["folder"] != "record"]


def readout_text(r):
    """One readout (R1, R2, R3 or the OFF pilot): label, rule, every planned block with its status and what it spent."""
    L = [r["label"], f"  rule: {r['rule']}"]
    if r.get("thresholds"):
        L.append(f"  thresholds: {json.dumps(r['thresholds'])}")
    v = r.get("verdict")
    if v:
        L.append(f"  x0.30 vs Frozen {v['vs_frozen']['result']} (gm {v['vs_frozen']['gm_ratio']:.3f}, fewer in "
                 f"{v['vs_frozen']['fewer_pairs']}/{v['vs_frozen']['pairs']}); vs START {v['vs_start']['result']} (gm "
                 f"{v['vs_start']['gm_ratio']:.3f}, fewer in {v['vs_start']['fewer_pairs']}/{v['vs_start']['pairs']}); nominal "
                 f"retention {v['retention']['result']}")
        for p in v["t19"]["pairs"]:
            L.append(f"    seed {p['seed']}: x0.30 falls U {p['shifted_falls']['U']} / ref {p['shifted_falls']['F']} / START "
                     f"{p['shifted_falls']['START']}; nominal U {p['nominal_falls']['U']} / START {p['nominal_falls']['START']}; "
                     f"movement {p['movement']['kept']}; retention {p['retention_U']['kept']}")
    for f, d in (r.get("frictions") or {}).items():
        if "gm_ratio_U_C" in d:
            L.append(f"  x{f}: {d['label']}; falls U {d['falls_U']} / C {d['falls_C']}; gm (U+0.5)/(C+0.5) {d['gm_ratio_U_C']:.3f}; "
                     f"U fewer in {d['fewer_U_blocks']}, more in {d['more_U_blocks']} of {len(d['blocks'])} blocks")
            L += [f"    seed {x['seed']}: falls U - C {x['falls_U_minus_C']:+d}, speed {x['speed_U_minus_C']:+.3f}, track "
                  f"{x['track_U_minus_C']:+.4f}" for x in d["blocks"]]
        else:
            L.append(f"  x{f}: falls ON {d['falls_ON']} / OFF {d['falls_OFF']}; gm (ON+0.5)/(OFF+0.5) {d['gm_ratio_ON_OFF']:.3f}")
            L += [f"    seed {x['seed']}: falls ON - OFF {x['falls_ON_minus_OFF']:+d}, speed {x['speed_ON_minus_OFF']:+.3f}, track "
                  f"{x['track_ON_minus_OFF']:+.4f}" for x in d["blocks"]]
    for b in r["blocks"]:
        L.append(f"  block {b['block']} seed {b['seed']}: {b['status']}" + (f" ({b['detail']})" if b.get("detail") else ""))
        for n, c in (b.get("cost") or {}).items():
            att = _attempts(c)
            L.append(f"    spent by {n} ({c.get('state')}): {c['error'] if 'error' in c else cost_text(c)}"
                     + (f"; failed / retried attempts: {', '.join(att)}" if att else ""))
    return "\n".join(L) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, required=True, help="JSON: policies, rounds, bar (T28's bar.json 't19' part), gates")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    x = json.loads(a.input.read_text())
    try:
        v = readout(x["policies"], x["rounds"], x["bar"], x.get("gates"), x.get("n_blocks"), x.get("costs"))
    except BarInvalid as e:
        print(f"[t32-score] REFUSED: {e}", flush=True)
        return 3
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x") as f:
        json.dump(v, f, indent=1)
    a.out.with_suffix(".txt").write_text(text(v))
    print(text(v), end="")
    return 4 if v["outcome"] == "INCOMPLETE" else 0


if __name__ == "__main__":
    sys.exit(main())
