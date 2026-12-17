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


def cost_totals(costs):
    """Sums over sub-launches; env steps, exposure, falls and resets are None when any attempt's count is unknown."""
    out = {k: sum(c.get(k) or 0 for c in costs.values()) for k in ("recordings", "refits", "lanes", "cells", "wall_s", "gpu_wall_s")}
    for k in ("env_steps", "exposure_s", "falls", "resets"):
        vals = [c.get(k) for c in costs.values()]
        out[k] = None if None in vals else sum(vals)
    out.update(launches=len(costs), stopped=sorted(n for n, c in costs.items() if c.get("state") != "done"),
               unreadable=sorted(n for n, c in costs.items() if "error" in c))
    return out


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
    return (f"{c['recordings']} recordings ({na(c['env_steps'])} env steps, {na(c['falls'])} falls, {na(c['resets'])} resets), "
            f"{c['refits']} refits, {c['lanes']} lanes, {c['cells']} cells, {c['wall_s']:.0f} s stage wall ({c['gpu_wall_s']:.0f} s GPU)")


def text(v):
    total = v.get("cost_totals")
    cost = (f"COST of every attempted sub-launch ({total['launches']}; stopped: {', '.join(total['stopped']) or 'none'}): "
            f"{cost_text(total)}\n") if total else ""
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
