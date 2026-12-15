#!/usr/bin/env python3
"""T28 (#23) verdict: does mixing nominal feedback into the refit keep nominal walking? Read-only, CPU, numpy only.
Draft 15 Dec 2026; the rule freezes with the launch row ("T28 launch approved") naming this bar's sha256.

Arms per block k (PPO seed k, all from unchanged H24A with its saved Adam state and learning rate restored):
F = Frozen (frozen H24); S = Shift-only (H24 refit on 64 fresh x0.30 streams: 32 shared + 32 more); M = Mixed (H24 refit
on the same 32 shared x0.30 streams + 32 fresh nominal streams). START = unchanged H24A, one set of cells for every block.
Every policy at x0.30 and nominal on the common evaluation seeds; equal exposure (checked).

1. EACH UPDATED ARM (S, M), T23's rule unchanged (go2_t19_score.verdict with F = Frozen, U = the arm, the #19 bar):
     x0.30  vs Frozen IMPROVED and vs START IMPROVED: fewer falls in every block AND geometric mean of
            (arm + 0.5) / (ref + 0.5) <= 0.80, with #19's movement guards (speed_ratio >= 0.80, tracking >= START - 0.030,
            and vs Frozen also tracking >= Frozen - 0.030; a guard miss = NOT INTERPRETABLE)
     nominal retention KEPT in every block: falls <= 1.25 x START + 3, speed_ratio >= 0.80, tracking >= START - 0.030
     PASS = all three.
2. MIXED vs SHIFT-ONLY, by block (descriptive): falls, exposure, speed_ratio, tracking at both frictions and the paired
   differences M - S (and (M + 0.5) / (S + 0.5)).
3. READOUT (fixed before data), in this order:
     INCOMPLETE        a needed cell is missing: no verdict
     REPAIR SUPPORTED  M passes and S loses nominal retention in >= 1 block
     BOTH PASS         M and S pass
     MIXED TRADE-OFF   M keeps nominal retention in every block but misses the x0.30 improvement
     OTHER             anything else
   Every failing part of both arms is named in every case.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import go2_t19_score as s19  # noqa: E402
import go2_t23_score as s23  # noqa: E402

BarInvalid = s19.BarInvalid
ARMS = dict(S="Shift-only", M="Mixed")
OUTCOMES = ("REPAIR SUPPORTED", "BOTH PASS", "MIXED TRADE-OFF", "OTHER")
BAR = dict(rule="T28 rule: draft 15 Dec 2026 (frozen by the launch row 'T28 launch approved')", t19=copy.deepcopy(s23.BAR["t19"]),
           joint=dict(vs_frozen="IMPROVED", vs_start="IMPROVED", retention="KEPT in every block"),
           readout=list(OUTCOMES))


def check_bar(bar):
    if set(bar) != set(BAR) or bar["joint"] != BAR["joint"] or bar["readout"] != BAR["readout"] or not isinstance(bar["rule"], str):
        raise BarInvalid(f"bar fields: {sorted(bar)}; joint {bar.get('joint')}; readout {bar.get('readout')}")
    s19.check_bar(bar["t19"])
    return bar


def missing_cells(policies, blocks, bar):
    fr = [f"{bar['t19'][k]:g}" for k in ("shifted_friction", "nominal_friction")]
    tags = ["START"] + [b[a] for b in blocks for a in ("F", "S", "M")]
    return [f"{t}@{f}" for f in fr for t in tags if f"{t}@{f}" not in policies]


def arm_verdict(policies, blocks, arm, bar):
    """T23's joint rule for one updated arm (go2_t23_score.verdict's POSITIVE without its 53-update parts)."""
    v = s19.verdict(policies, [dict(seed=b["seed"], F=b["F"], U=b[arm]) for b in blocks], bar["t19"])
    vf, vs, ret = v["shifted_U_vs_F"], v["shifted_U_vs_START"], v["nominal_retention"]
    name = ARMS[arm]
    shifted = [f"{name} vs Frozen at x0.30 {vf['result']}"] * (vf["result"] != bar["joint"]["vs_frozen"]) + \
              [f"{name} vs START at x0.30 {vs['result']}"] * (vs["result"] != bar["joint"]["vs_start"])
    retention = [f"{name} nominal retention {ret['result']}"] * (ret["lost_pairs"] > 0)
    return dict(passes=not (shifted + retention), shifted_ok=not shifted, retention_kept=not retention, reasons=shifted + retention,
                vs_frozen=vf, vs_start=vs, retention=ret, lost_blocks=[r["seed"] for r in v["pairs"] if not r["retention_U"]["kept"]],
                t19=v)


def direct(policies, blocks, bar):
    """Mixed vs Shift-only by block at both frictions, with paired differences M - S."""
    c = bar["t19"]["continuity"]
    out = {}
    for k in ("shifted_friction", "nominal_friction"):
        f = f"{bar['t19'][k]:g}"
        rows = []
        for b in blocks:
            S, M = policies[f"{b['S']}@{f}"], policies[f"{b['M']}@{f}"]
            pick = lambda x: {q: x[q] for q in ("falls", "exposure_s", "speed_ratio", "track_per_step")}
            rows.append(dict(seed=b["seed"], S=pick(S), M=pick(M), falls_M_minus_S=M["falls"] - S["falls"],
                             ratio_M_S=(M["falls"] + c) / (S["falls"] + c), speed_M_minus_S=M["speed_ratio"] - S["speed_ratio"],
                             track_M_minus_S=M["track_per_step"] - S["track_per_step"], fewer_M=M["falls"] < S["falls"]))
        out[f] = dict(blocks=rows, gm_ratio_M_S=s19.gm([r["ratio_M_S"] for r in rows]),
                      falls_S=sum(r["S"]["falls"] for r in rows), falls_M=sum(r["M"]["falls"] for r in rows),
                      fewer_M_blocks=sum(r["fewer_M"] for r in rows))
    return out


def verdict(policies, blocks, bar):
    """policies {"TAG@f": pooled}: START, F<seed>, S<seed>, M<seed> at both frictions; blocks [dict(seed, F, S, M)]."""
    check_bar(bar)
    miss = missing_cells(policies, blocks, bar)
    if miss:
        return dict(outcome="INCOMPLETE", reasons=[f"{len(miss)} cells missing: {', '.join(miss)}"], missing=miss, bar=bar)
    if len(blocks) < bar["t19"]["min_pairs"]:
        return dict(outcome="INCOMPLETE", reasons=[f"{len(blocks)} blocks; the rule needs {bar['t19']['min_pairs']}"], missing=[], bar=bar)
    fs = [f"{bar['t19'][k]:g}" for k in ("shifted_friction", "nominal_friction")]
    for f in fs:
        expo = {round(policies[f"{t}@{f}"]["exposure_s"], 6) for t in ["START"] + [b[a] for b in blocks for a in ("F", "S", "M")]}
        if len(expo) != 1:
            raise BarInvalid(f"exposure differs between policies at x{f}: {sorted(expo)}")
    a = {k: arm_verdict(policies, blocks, k, bar) for k in ARMS}
    S, M = a["S"], a["M"]
    if M["passes"] and not S["retention_kept"]:
        outcome = "REPAIR SUPPORTED"
    elif M["passes"] and S["passes"]:
        outcome = "BOTH PASS"
    elif M["retention_kept"] and not M["shifted_ok"]:
        outcome = "MIXED TRADE-OFF"
    else:
        outcome = "OTHER"
    return dict(outcome=outcome, reasons=M["reasons"] + S["reasons"], arms=a, mixed_vs_shift=direct(policies, blocks, bar),
                blocks=blocks, bar=bar)


def text(v, policies):
    if v["outcome"] == "INCOMPLETE":
        return f"T28 OUTCOME: INCOMPLETE (no verdict): {'; '.join(v['reasons'])}\n"
    fs, fn = (f"{v['bar']['t19'][k]:g}" for k in ("shifted_friction", "nominal_friction"))
    q = lambda t, f: policies[f"{t}@{f}"]
    fmt = lambda x: f"{x['falls']} / {x['speed_ratio']:.3f} / {x['track_per_step']:.4f}"
    L = ["T28: Frozen (F), Shift-only (S), Mixed (M) from H24A, optimizer restored; START = unchanged H24A",
         f"falls / speed_ratio / track_per_step; exposure per policy and friction {q('START', fs)['exposure_s']:.0f} s",
         f"  START  x{fs} {fmt(q('START', fs))}; nominal {fmt(q('START', fn))}"]
    for b in v["blocks"]:
        for f in (fs, fn):
            L.append(f"  seed {b['seed']} x{f}: " + " | ".join(f"{a} {fmt(q(b[a], f))}" for a in ("F", "S", "M")))
    for k, x in v["arms"].items():
        L.append(f"{ARMS[k].upper()}: x{fs} vs Frozen {x['vs_frozen']['result']} (gm {x['vs_frozen']['gm_ratio']:.3f}, fewer in "
                 f"{x['vs_frozen']['fewer_pairs']}/{x['vs_frozen']['pairs']}); vs START {x['vs_start']['result']} (gm "
                 f"{x['vs_start']['gm_ratio']:.3f}, fewer in {x['vs_start']['fewer_pairs']}/{x['vs_start']['pairs']}); nominal "
                 f"retention {x['retention']['result']}; {'PASS' if x['passes'] else 'FAIL'}")
    for f, d in v["mixed_vs_shift"].items():
        L.append(f"MIXED vs SHIFT-ONLY x{f}: falls M {d['falls_M']} / S {d['falls_S']}; gm (M+0.5)/(S+0.5) {d['gm_ratio_M_S']:.3f}; "
                 f"M fewer in {d['fewer_M_blocks']}/{len(d['blocks'])} blocks")
        for r in d["blocks"]:
            L.append(f"  seed {r['seed']}: falls M - S {r['falls_M_minus_S']:+d}, speed {r['speed_M_minus_S']:+.3f}, "
                     f"track {r['track_M_minus_S']:+.4f}")
    L.append(f"T28 OUTCOME: {v['outcome']}" + (f" ({'; '.join(v['reasons'])})" if v["reasons"] else ""))
    return "\n".join(L) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--bar", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    rep = json.loads(a.report.read_text())
    try:
        v = verdict(rep["policies"], rep["blocks"], json.loads(a.bar.read_text()))
    except BarInvalid as e:
        print(f"[t28-score] REFUSED: {e}", flush=True)
        return 3
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x") as f:
        json.dump(dict(v, report_label=rep.get("label"), report_sha256=hashlib.sha256(a.report.read_bytes()).hexdigest()), f, indent=1)
    t = text(v, rep["policies"])
    a.out.with_suffix(".txt").write_text(t)
    print(t, end="")
    return 4 if v["outcome"] == "INCOMPLETE" else 0


if __name__ == "__main__":
    sys.exit(main())
