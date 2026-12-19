#!/usr/bin/env python3
"""T34 verdict: does fresh data add value beyond extra world-model optimization? Read-only, CPU, numpy only.
DRAFT 19 Dec 2026, rule v2 (not frozen; it freezes with a dated "T34 launch approved" row naming rule_sha256()).
The rule text RULE and the numbers in BAR are hashed by rule_sha256(); `go2_t34_score.py --rule-sha` prints it and the
launcher refuses a verdict under any other rule.

Arms per block k (PPO seed k shared, all from unchanged H24A with its saved Adam state and learning rate restored):
  A = Frozen (frozen H24); B = Old-data refit (H24 refit on T16's own pool only, recalibrated on the historical 914
  recording); C = Mixed refit (block k's existing T28 / T32 round-1 Mixed model: fresh x0.30 + nominal data and a fresh
  calibration). START = unchanged H24A on the same evaluation seeds. Every policy at x0.30 and nominal, equal exposure.

STATISTICAL VERDICT (within-block paired comparisons of trained arms only; START enters only through the #19 movement
guard, never as a bar to beat): every comparison is go2_t19_score.verdict's "shifted U vs F" at x0.30 with the #19 bar
unchanged (IMPROVED = gm (U + 0.5) / (F + 0.5) <= 0.80 AND U fewer in every block, both arms walking; NOT IMPROVED =
gm >= 1.0; a movement miss = NOT INTERPRETABLE; else UNCLEAR):
  control   C vs A     (U := C, F := A)  the fresh-data refit gain replicates on the new seeds
  old       B vs A     (U := B, F := A)  the old-data refit alone gives the gain
  contrast  C vs B     (U := C, F := B)  fresh data adds value beyond the matched fitting and recalibration
Readout, in this order:
  INCOMPLETE             a needed cell is missing, or fewer blocks than min_pairs: no verdict
  C NOT REPLICATED       control not IMPROVED: the positive control failed, the fresh-data question is not answered
  FRESH DATA ADDS VALUE  control IMPROVED and contrast IMPROVED
  OLD DATA SUFFICES      control IMPROVED, old IMPROVED and contrast NOT IMPROVED
  UNRESOLVED             anything else (intermediate effects, UNCLEAR, NOT INTERPRETABLE)
PRACTICAL SUCCESS vs START (reported separately; it never changes the statistical verdict): per arm A, B, C the #19
"U vs START" at x0.30 and the nominal retention vs START in every block (falls <= 1.25 x START + 3, speed >= 0.80,
tracking >= START - 0.030); for B and C T28's arm rule unchanged (vs Frozen AND vs START AND retention kept; checked
against go2_t28_score.arm_verdict in the tests); the flag "B RETENTION ONLY" (B passes both x0.30 parts of T28's rule but
loses nominal retention in >= 1 block; descriptive). Nominal C vs B per block is descriptive.
Change from the 19 Dec draft (protocol sha 366963b6a6cb section 6): there C NOT REPLICATED / OLD DATA SUFFICES used T28's
whole arm rule (START and nominal retention inside the verdict) and RETENTION ONLY was a readout label; v2 moves every
START-relative part to the practical report.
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
NAMES = dict(A="Frozen", **ARMS)
OUTCOMES = ("FRESH DATA ADDS VALUE", "OLD DATA SUFFICES", "C NOT REPLICATED", "UNRESOLVED")
COMPARISONS = dict(control=("C", "A"), old=("B", "A"), contrast=("C", "B"))     # name -> (U, F)
BAR = dict(rule="T34 rule v2: draft 19 Dec 2026 (frozen by a dated row 'T34 launch approved' naming rule_sha256)",
           t19=copy.deepcopy(s28.BAR["t19"]), joint=copy.deepcopy(s28.BAR["joint"]),
           contrast=dict(reference="B", updated="C", friction="shifted"),
           comparisons={k: list(v) for k, v in COMPARISONS.items()}, readout=list(OUTCOMES))
RULE = (
    "T34 rule v2 (fresh data vs matched old-data refit). Blocks: the planned archived first-round Mixed refits; in a block "
    "A (frozen H24), B (H24 refit on T16's pool only, option-1 stop recalibration on 914) and C (the block's Mixed model) "
    "share the H24A start with restored Adam state and learning rate, the PPO seed, 300 updates, penalty -1.0 and the "
    "evaluation cells; every policy has START's exposure at each friction. STATISTICAL VERDICT from within-block paired "
    "comparisons of trained arms at x0.30 only, each the #19 'shifted U vs F' test with the bar in BAR.t19: control C vs "
    "A, old B vs A, contrast C vs B. Order: a missing cell or fewer than min_pairs blocks -> INCOMPLETE; control not "
    "IMPROVED -> C NOT REPLICATED; contrast IMPROVED -> FRESH DATA ADDS VALUE; old IMPROVED and contrast NOT IMPROVED -> "
    "OLD DATA SUFFICES; otherwise UNRESOLVED. START enters the verdict only through the #19 movement guard. PRACTICAL "
    "SUCCESS vs START is reported separately and never changes the verdict: per arm x0.30 vs START (#19), nominal "
    "retention vs START in every block (#19 retention bar), T28's arm rule for B and C, the B RETENTION ONLY flag, nominal "
    "C vs B descriptive.")


def rule_sha256():
    return hashlib.sha256(json.dumps(dict(rule=RULE, bar=BAR), sort_keys=True).encode()).hexdigest()


def check_bar(bar):
    if set(bar) != set(BAR) or any(bar[k] != BAR[k] for k in ("joint", "readout", "contrast", "comparisons")) or \
            not isinstance(bar["rule"], str):
        raise BarInvalid(f"bar fields: {sorted(bar)}; joint {bar.get('joint')}; contrast {bar.get('contrast')}; "
                         f"comparisons {bar.get('comparisons')}")
    s19.check_bar(bar["t19"])
    return bar


def missing_cells(policies, blocks, bar):
    fr = [f"{bar['t19'][k]:g}" for k in ("shifted_friction", "nominal_friction")]
    tags = ["START"] + [b[a] for b in blocks for a in ("A", "B", "C")]
    return [f"{t}@{f}" for f in fr for t in tags if f"{t}@{f}" not in policies]


def compare(policies, blocks, u, f, bar):
    """#19's verdict with arm u in the U slot and arm f in the F slot (s19.verdict also checks equal exposure)."""
    return s19.verdict(policies, [dict(seed=b["seed"], F=b[f], U=b[u]) for b in blocks], bar["t19"])


def arm_verdict(policies, blocks, arm, bar):
    """Practical: go2_t28_score.arm_verdict with A in the Frozen slot (that function names its arms S / M; the logic is the
    same, checked against it in the tests)."""
    v = compare(policies, blocks, arm, "A", bar)
    vf, vs, ret = v["shifted_U_vs_F"], v["shifted_U_vs_START"], v["nominal_retention"]
    name = ARMS[arm]
    shifted = [f"{name} vs Frozen at x0.30 {vf['result']}"] * (vf["result"] != bar["joint"]["vs_frozen"]) + \
              [f"{name} vs START at x0.30 {vs['result']}"] * (vs["result"] != bar["joint"]["vs_start"])
    retention = [f"{name} nominal retention {ret['result']}"] * (ret["lost_pairs"] > 0)
    return dict(passes=not (shifted + retention), shifted_ok=not shifted, retention_kept=not retention, reasons=shifted + retention,
                vs_frozen=vf, vs_start=vs, retention=ret, lost_blocks=[r["seed"] for r in v["pairs"] if not r["retention_U"]["kept"]],
                t19=v)


def practical(policies, blocks, bar):
    """Success vs START per arm (never part of the statistical verdict)."""
    out = {}
    for arm in ("A", "B", "C"):
        v = compare(policies, blocks, arm, "C" if arm == "A" else "A", bar)     # only the U-side parts are read
        out[arm] = dict(x030_vs_START=v["shifted_U_vs_START"], nominal_retention=v["nominal_retention"],
                        lost_blocks=[r["seed"] for r in v["pairs"] if not r["retention_U"]["kept"]])
    rules = {k: arm_verdict(policies, blocks, k, bar) for k in ARMS}
    for k, r in rules.items():
        out[k]["t28_arm_rule"] = dict(passes=r["passes"], reasons=r["reasons"])
    out["B_retention_only"] = rules["B"]["shifted_ok"] and not rules["B"]["retention_kept"]
    fn, c = f"{bar['t19']['nominal_friction']:g}", bar["t19"]["continuity"]
    nom = [dict(seed=b["seed"], B=policies[f"{b['B']}@{fn}"]["falls"], C=policies[f"{b['C']}@{fn}"]["falls"]) for b in blocks]
    for r in nom:
        r.update(C_minus_B=r["C"] - r["B"], ratio_C_B=(r["C"] + c) / (r["B"] + c))
    out["nominal_C_vs_B"] = dict(blocks=nom, falls_B=sum(r["B"] for r in nom), falls_C=sum(r["C"] for r in nom),
                                 gm_ratio_C_B=s19.gm([r["ratio_C_B"] for r in nom]))
    return out, rules


def verdict(policies, blocks, bar):
    """policies {"TAG@f": pooled}: START, A<seed>, B<seed>, C<seed> at both frictions; blocks [dict(seed, A, B, C)]."""
    check_bar(bar)
    base = dict(bar=bar, rule_sha256=rule_sha256())
    miss = missing_cells(policies, blocks, bar)
    if miss:
        return dict(base, outcome="INCOMPLETE", reasons=[f"{len(miss)} cells missing: {', '.join(miss)}"], missing=miss)
    if len(blocks) < bar["t19"]["min_pairs"]:
        return dict(base, outcome="INCOMPLETE", reasons=[f"{len(blocks)} blocks; the rule needs {bar['t19']['min_pairs']}"], missing=[])
    st = {k: compare(policies, blocks, u, f, bar) for k, (u, f) in COMPARISONS.items()}
    res = {k: v["shifted_U_vs_F"]["result"] for k, v in st.items()}
    if res["control"] != "IMPROVED":
        outcome = "C NOT REPLICATED"
    elif res["contrast"] == "IMPROVED":
        outcome = "FRESH DATA ADDS VALUE"
    elif res["old"] == "IMPROVED" and res["contrast"] == "NOT IMPROVED":
        outcome = "OLD DATA SUFFICES"
    else:
        outcome = "UNRESOLVED"
    reasons = [f"{k} {NAMES[u]} vs {NAMES[f]} at x0.30 {res[k]}" for k, (u, f) in COMPARISONS.items()]
    prac, rules = practical(policies, blocks, bar)
    return dict(base, outcome=outcome, reasons=reasons, statistical={k: dict(U=u, F=f, shifted=st[k]["shifted_U_vs_F"],
                pairs=st[k]["pairs"]) for k, (u, f) in COMPARISONS.items()}, practical=prac, arms=rules,
                fresh_vs_old=dict(shifted=st["contrast"]["shifted_U_vs_F"], pairs=st["contrast"]["pairs"],
                                  nominal=prac["nominal_C_vs_B"]), blocks=blocks)


def text(v, policies):
    if v["outcome"] == "INCOMPLETE":
        return f"T34 OUTCOME: INCOMPLETE (no verdict): {'; '.join(v['reasons'])}\nrule sha256 {v['rule_sha256']}\n"
    fs, fn = (f"{v['bar']['t19'][k]:g}" for k in ("shifted_friction", "nominal_friction"))
    q = lambda t, f: policies[f"{t}@{f}"]
    fmt = lambda x: f"{x['falls']} / {x['speed_ratio']:.3f} / {x['track_per_step']:.4f}"
    L = ["T34: Frozen (A), Old-data refit (B), Mixed refit (C) from H24A, optimizer restored; START = unchanged H24A",
         f"rule sha256 {v['rule_sha256']}",
         f"falls / speed_ratio / track_per_step; exposure per policy and friction {q('START', fs)['exposure_s']:.0f} s",
         f"  START  x{fs} {fmt(q('START', fs))}; nominal {fmt(q('START', fn))}"]
    for b in v["blocks"]:
        for f in (fs, fn):
            L.append(f"  seed {b['seed']} x{f}: " + " | ".join(f"{a} {fmt(q(b[a], f))}" for a in ("A", "B", "C")))
    L.append(f"STATISTICAL (paired, x{fs}, #19 bar):")
    for k, x in v["statistical"].items():
        s = x["shifted"]
        L.append(f"  {k}: {NAMES[x['U']]} vs {NAMES[x['F']]} {s['result']} (gm (U+0.5)/(F+0.5) {s['gm_ratio']:.3f}; "
                 f"U fewer in {s['fewer_pairs']}/{s['pairs']})")
    L.append(f"T34 OUTCOME: {v['outcome']} ({'; '.join(v['reasons'])})")
    P = v["practical"]
    L.append("PRACTICAL vs START (separate; does not change the outcome):")
    for a in ("A", "B", "C"):
        x = P[a]
        rule = f"; T28 arm rule {'PASS' if x['t28_arm_rule']['passes'] else 'FAIL: ' + '; '.join(x['t28_arm_rule']['reasons'])}" \
            if "t28_arm_rule" in x else ""
        L.append(f"  {NAMES[a]}: x{fs} vs START {x['x030_vs_START']['result']} (gm {x['x030_vs_START']['gm_ratio']:.3f}); "
                 f"nominal retention {x['nominal_retention']['result']}{rule}")
    n = P["nominal_C_vs_B"]
    L.append(f"  B RETENTION ONLY: {P['B_retention_only']}; C vs B nominal (descriptive): falls C {n['falls_C']} / B "
             f"{n['falls_B']}; gm {n['gm_ratio_C_B']:.3f}")
    return "\n".join(L) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rule-sha", action="store_true", help="print the rule's sha256 and exit")
    p.add_argument("--report", type=Path)
    p.add_argument("--bar", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    if a.rule_sha:
        print(f"T34 RULE sha256 {rule_sha256()}")
        return 0
    if not (a.report and a.bar and a.out):
        p.error("--report, --bar and --out are required (or --rule-sha)")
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
