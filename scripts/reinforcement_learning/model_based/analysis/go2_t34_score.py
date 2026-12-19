#!/usr/bin/env python3
"""T34 verdict: does fresh data add value beyond extra world-model optimization? Read-only, CPU, numpy only.
DRAFT 19 Dec 2026 (not frozen; the rule freezes with a dated "T34 launch approved" row naming this bar's sha256).

Arms per block k (PPO seed k shared, all from unchanged H24A with its saved Adam state and learning rate restored):
  A = Frozen (frozen H24); B = Old-data refit (H24 refit on T16's own pool only, recalibrated on the historical 914
  recording); C = Mixed refit (block k's existing T28 / T32 round-1 Mixed model: fresh x0.30 + nominal data and a fresh
  calibration). START = unchanged H24A on the same evaluation seeds. Every policy at x0.30 and nominal, equal exposure.

1. B and C each get T28's arm rule unchanged (go2_t28_score.arm_verdict's logic = go2_t19_score.verdict with F = A):
   x0.30 vs Frozen IMPROVED and vs START IMPROVED, nominal retention KEPT in every block (falls <= 1.25 x START + 3,
   speed_ratio >= 0.80, tracking >= START - 0.030). PASS = all three.
2. Fresh-data contrast C vs B: go2_t19_score.verdict with B in the reference slot (F := B, U := C), the #19 bar unchanged:
   x0.30 IMPROVED = gm (C + 0.5) / (B + 0.5) <= 0.80 AND C fewer in every block, both walking; NOT IMPROVED = gm >= 1.0;
   a movement miss = NOT INTERPRETABLE. Nominal C vs B by block is descriptive.
3. READOUT (fixed before data), in this order:
   INCOMPLETE             a needed cell is missing, or fewer blocks than min_pairs: no verdict
   C NOT REPLICATED       C fails T28's arm rule: the positive control failed, the fresh-data question is not answered
   FRESH DATA ADDS VALUE  C passes and C vs B at x0.30 IMPROVED
   OLD DATA SUFFICES      C passes, B passes, and C vs B at x0.30 NOT IMPROVED
   RETENTION ONLY         C passes, B passes both x0.30 parts but loses nominal retention in >= 1 block (descriptive:
                          the per-block retention rule has a known false-alarm rate, see the T34 protocol)
   UNRESOLVED             anything else
   Every failing part of B and C is named in every case.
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
import go2_t28_score as s28  # noqa: E402

BarInvalid = s19.BarInvalid
ARMS = dict(B="Old-data refit", C="Mixed refit")
OUTCOMES = ("FRESH DATA ADDS VALUE", "OLD DATA SUFFICES", "RETENTION ONLY", "C NOT REPLICATED", "UNRESOLVED")
BAR = dict(rule="T34 rule: draft 19 Dec 2026 (frozen by a dated row 'T34 launch approved')", t19=copy.deepcopy(s28.BAR["t19"]),
           joint=copy.deepcopy(s28.BAR["joint"]), contrast=dict(reference="B", updated="C", friction="shifted"),
           readout=list(OUTCOMES))


def check_bar(bar):
    if set(bar) != set(BAR) or bar["joint"] != BAR["joint"] or bar["readout"] != BAR["readout"] or \
            bar["contrast"] != BAR["contrast"] or not isinstance(bar["rule"], str):
        raise BarInvalid(f"bar fields: {sorted(bar)}; joint {bar.get('joint')}; contrast {bar.get('contrast')}")
    s19.check_bar(bar["t19"])
    return bar


def missing_cells(policies, blocks, bar):
    fr = [f"{bar['t19'][k]:g}" for k in ("shifted_friction", "nominal_friction")]
    tags = ["START"] + [b[a] for b in blocks for a in ("A", "B", "C")]
    return [f"{t}@{f}" for f in fr for t in tags if f"{t}@{f}" not in policies]


def arm_verdict(policies, blocks, arm, bar):
    """go2_t28_score.arm_verdict with A in the Frozen slot (that function names its arms S / M; the logic is the same,
    checked against it in the tests)."""
    v = s19.verdict(policies, [dict(seed=b["seed"], F=b["A"], U=b[arm]) for b in blocks], bar["t19"])
    vf, vs, ret = v["shifted_U_vs_F"], v["shifted_U_vs_START"], v["nominal_retention"]
    name = ARMS[arm]
    shifted = [f"{name} vs Frozen at x0.30 {vf['result']}"] * (vf["result"] != bar["joint"]["vs_frozen"]) + \
              [f"{name} vs START at x0.30 {vs['result']}"] * (vs["result"] != bar["joint"]["vs_start"])
    retention = [f"{name} nominal retention {ret['result']}"] * (ret["lost_pairs"] > 0)
    return dict(passes=not (shifted + retention), shifted_ok=not shifted, retention_kept=not retention, reasons=shifted + retention,
                vs_frozen=vf, vs_start=vs, retention=ret, lost_blocks=[r["seed"] for r in v["pairs"] if not r["retention_U"]["kept"]],
                t19=v)


def contrast(policies, blocks, bar):
    """C vs B: #19's comparison with B as the reference arm; nominal paired differences (descriptive)."""
    v = s19.verdict(policies, [dict(seed=b["seed"], F=b["B"], U=b["C"]) for b in blocks], bar["t19"])
    fn = f"{bar['t19']['nominal_friction']:g}"
    c = bar["t19"]["continuity"]
    nom = [dict(seed=b["seed"], B=policies[f"{b['B']}@{fn}"]["falls"], C=policies[f"{b['C']}@{fn}"]["falls"]) for b in blocks]
    for r in nom:
        r.update(C_minus_B=r["C"] - r["B"], ratio_C_B=(r["C"] + c) / (r["B"] + c))
    return dict(shifted=v["shifted_U_vs_F"], pairs=v["pairs"], nominal=dict(blocks=nom, falls_B=sum(r["B"] for r in nom),
                falls_C=sum(r["C"] for r in nom), gm_ratio_C_B=s19.gm([r["ratio_C_B"] for r in nom])))


def verdict(policies, blocks, bar):
    """policies {"TAG@f": pooled}: START, A<seed>, B<seed>, C<seed> at both frictions; blocks [dict(seed, A, B, C)]."""
    check_bar(bar)
    miss = missing_cells(policies, blocks, bar)
    if miss:
        return dict(outcome="INCOMPLETE", reasons=[f"{len(miss)} cells missing: {', '.join(miss)}"], missing=miss, bar=bar)
    if len(blocks) < bar["t19"]["min_pairs"]:
        return dict(outcome="INCOMPLETE", reasons=[f"{len(blocks)} blocks; the rule needs {bar['t19']['min_pairs']}"], missing=[], bar=bar)
    a = {k: arm_verdict(policies, blocks, k, bar) for k in ARMS}       # s19.verdict also checks equal exposure
    x = contrast(policies, blocks, bar)
    B, C, r = a["B"], a["C"], x["shifted"]["result"]
    if not C["passes"]:
        outcome = "C NOT REPLICATED"
    elif r == "IMPROVED":
        outcome = "FRESH DATA ADDS VALUE"
    elif B["passes"] and r == "NOT IMPROVED":
        outcome = "OLD DATA SUFFICES"
    elif B["shifted_ok"] and not B["retention_kept"]:
        outcome = "RETENTION ONLY"
    else:
        outcome = "UNRESOLVED"
    return dict(outcome=outcome, reasons=C["reasons"] + B["reasons"] + [f"C vs B at x0.30 {r}"], arms=a, fresh_vs_old=x,
                blocks=blocks, bar=bar)


def text(v, policies):
    if v["outcome"] == "INCOMPLETE":
        return f"T34 OUTCOME: INCOMPLETE (no verdict): {'; '.join(v['reasons'])}\n"
    fs, fn = (f"{v['bar']['t19'][k]:g}" for k in ("shifted_friction", "nominal_friction"))
    q = lambda t, f: policies[f"{t}@{f}"]
    fmt = lambda x: f"{x['falls']} / {x['speed_ratio']:.3f} / {x['track_per_step']:.4f}"
    L = ["T34: Frozen (A), Old-data refit (B), Mixed refit (C) from H24A, optimizer restored; START = unchanged H24A",
         f"falls / speed_ratio / track_per_step; exposure per policy and friction {q('START', fs)['exposure_s']:.0f} s",
         f"  START  x{fs} {fmt(q('START', fs))}; nominal {fmt(q('START', fn))}"]
    for b in v["blocks"]:
        for f in (fs, fn):
            L.append(f"  seed {b['seed']} x{f}: " + " | ".join(f"{a} {fmt(q(b[a], f))}" for a in ("A", "B", "C")))
    for k, x in v["arms"].items():
        L.append(f"{ARMS[k].upper()}: x{fs} vs Frozen {x['vs_frozen']['result']} (gm {x['vs_frozen']['gm_ratio']:.3f}); vs START "
                 f"{x['vs_start']['result']} (gm {x['vs_start']['gm_ratio']:.3f}); nominal retention {x['retention']['result']}; "
                 f"{'PASS' if x['passes'] else 'FAIL'}")
    s, n = v["fresh_vs_old"]["shifted"], v["fresh_vs_old"]["nominal"]
    L.append(f"C vs B x{fs}: {s['result']} (gm (C+0.5)/(B+0.5) {s['gm_ratio']:.3f}; C fewer in {s['fewer_pairs']}/{s['pairs']})")
    L.append(f"C vs B nominal (descriptive): falls C {n['falls_C']} / B {n['falls_B']}; gm {n['gm_ratio_C_B']:.3f}")
    L.append(f"T34 OUTCOME: {v['outcome']} ({'; '.join(v['reasons'])})")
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
        print(f"[t34-score] REFUSED: {e}", flush=True)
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
