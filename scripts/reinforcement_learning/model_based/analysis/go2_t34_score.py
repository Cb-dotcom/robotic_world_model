#!/usr/bin/env python3
"""T34 verdict: does fresh data add value beyond additional world-model optimization? Read-only, CPU, stdlib only.
DRAFT 22 Dec 2026, rule v3 (not frozen; it freezes with a dated "T34 launch approved" row naming RULE_SHA256). The rule
text RULE and every number in BAR (thresholds, t quantiles, planned blocks) are hashed together by rule_sha256(bar); the
verdict refuses any bar whose hash is not RULE_SHA256 exactly, so a changed threshold can never score under this rule.

Arms per block k (one of the six planned blocks; PPO seed k shared; all from unchanged H24A with its saved Adam state and
learning rate restored, penalty -1.0): A = Frozen (frozen H24); B = Old-data refit (H24 refit on T16's own pool only,
recalibrated on the historical 914 recording); C = Mixed refit (block k's archived first-round Mixed model: fresh x0.30 +
nominal data and a fresh calibration). B vs C differs in fit data, sampling mix and calibration data, not only in
"fresh data". START = unchanged H24A on the same evaluation seeds. Every policy at x0.30 and nominal, equal exposure.

STATISTICAL VERDICT: one prospectively chosen paired test (T29's rule R2) per contrast, U vs F, on per-block falls at equal
exposure: d_k = ln((F_k + 0.5) / (U_k + 0.5)); t = mean(d) / (sd(d) / sqrt(n)) (sd with n - 1; sd = 0 gives +/-inf by
the sign of mean(d)); U BETTER iff t > t_0.975(n - 1) AND pooled U <= 0.80 x pooled F; F BETTER symmetrically; else NO
DECISION (never evidence of equivalence). Endpoint x0.30 falls; the same test at nominal is the secondary.
  primary    C vs B  fresh data vs the matched old-data refit (the T34 question)
  benchmark  C vs A  the Mixed gain over frozen replicates on the new seeds (required)
  old        B vs A  old-data refit vs frozen (reported; never changes the outcome)
GUARD (#19) per contrast: in every block both arms speed_ratio >= 0.80 and track_per_step >= START - 0.030 at x0.30 and at
nominal; a miss by either arm makes that contrast NOT INTERPRETABLE.
OUTCOME, in order:
  PARTIAL, DESCRIPTIVE ONLY  fewer than the six planned blocks complete (statistics shown, no verdict, no replacement)
  NOT COMPARABLE             unequal exposure among START and the arms at a friction
  NOT INTERPRETABLE          the primary or the benchmark contrast missed a guard
  BENCHMARK NOT REPLICATED   benchmark not C BETTER at x0.30: the fresh-data question is not answered
  TRADE-OFF                  primary C BETTER at x0.30 and B BETTER at nominal
  FRESH DATA ADDS VALUE      primary C BETTER at x0.30
  OLD DATA BETTER            primary B BETTER at x0.30
  NOT DEMONSTRATED           otherwise: fresh data is not shown to add value (not evidence that old data suffices)
PRACTICAL SUCCESS vs START (reported separately; never changes the outcome): per arm the #19 x0.30 vs START and nominal
retention vs START in every block (falls <= 1.25 x START + 3, speed >= 0.80, tracking >= START - 0.030); T28's arm rule
for B and C; the B RETENTION ONLY flag; nominal C vs B per block.
HISTORICAL (never the verdict): the rule v2 draft (#19 "shifted U vs F", every pair fewer AND gm <= 0.80) per contrast
and its v2 readout, for comparison with the 19 Dec draft only.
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
import go2_t19_score as s19  # noqa: E402
import go2_t28_score as s28  # noqa: E402

BarInvalid = s19.BarInvalid
ARMS = dict(B="Old-data refit", C="Mixed refit")
NAMES = dict(A="Frozen", **ARMS)
OUTCOMES = ("FRESH DATA ADDS VALUE", "TRADE-OFF", "OLD DATA BETTER", "NOT DEMONSTRATED", "BENCHMARK NOT REPLICATED",
            "NOT INTERPRETABLE", "NOT COMPARABLE", "PARTIAL, DESCRIPTIVE ONLY")
CONTRASTS = dict(primary=("C", "B"), benchmark=("C", "A"), old=("B", "A"))      # name -> (U, F)
V2_COMPARISONS = dict(control=("C", "A"), old=("B", "A"), contrast=("C", "B"))
# Student t 0.975 quantiles by degrees of freedom (as go2_t29_score.T975; string keys survive bar.json unchanged)
T975 = {"1": 12.706205, "2": 4.302653, "3": 3.182446, "4": 2.776445, "5": 2.570582}
BAR = dict(rule="T34 rule v3: draft 22 Dec 2026 (frozen by a dated row 'T34 launch approved' naming the rule sha256)",
           planned_seeds=[9401, 9402, 9403, 9404, 9405, 9406], shifted="0.3", nominal="1",
           paired=dict(continuity=0.5, pooled_ratio_max=0.80, t975=T975),
           guard=dict(speed_min=0.80, track_margin_vs_START=0.030),
           contrasts={k: list(v) for k, v in CONTRASTS.items()}, readout=list(OUTCOMES),
           t19=copy.deepcopy(s28.BAR["t19"]), joint=copy.deepcopy(s28.BAR["joint"]))      # t19 / joint: practical + v2 only
RULE = (
    "T34 rule v3 (fresh data vs matched old-data refit). Blocks: the six planned PPO seeds in BAR.planned_seeds, each with "
    "A (frozen H24), B (H24 refit on T16's pool only, option-1 stop recalibration on 914) and C (the block's archived Mixed "
    "model); in a block the arms share the H24A start with restored Adam state and learning rate, the PPO seed, 300 "
    "updates, penalty -1.0 and the evaluation cells; every policy has START's exposure at each friction. B and C also "
    "differ in calibration data and sampling mix. STATISTICAL VERDICT: per contrast U vs F the paired test on per-block "
    "falls d_k = ln((F_k + 0.5) / (U_k + 0.5)), t = mean(d) / (sd(d) / sqrt(n)), sd with n - 1, sd = 0 gives +/-inf by the "
    "sign of mean(d); U BETTER iff t > t_0.975(n - 1) AND pooled U <= 0.80 x pooled F; F BETTER symmetrically; otherwise "
    "NO DECISION, never evidence of equivalence. Endpoint x0.30 falls; nominal falls secondary. Contrasts: primary C vs B, "
    "benchmark C vs A (required), old B vs A (reported only). GUARD (#19): in every block both arms of a contrast "
    "speed_ratio >= 0.80 and track_per_step >= START - 0.030 at x0.30 and nominal, else that contrast is NOT "
    "INTERPRETABLE. OUTCOME, in order: fewer than six complete planned blocks -> PARTIAL, DESCRIPTIVE ONLY (no verdict, no "
    "replacement block); unequal exposure -> NOT COMPARABLE; primary or benchmark NOT INTERPRETABLE -> NOT INTERPRETABLE; "
    "benchmark not C BETTER at x0.30 -> BENCHMARK NOT REPLICATED; primary C BETTER at x0.30 and B BETTER at nominal -> "
    "TRADE-OFF; primary C BETTER at x0.30 -> FRESH DATA ADDS VALUE; primary B BETTER at x0.30 -> OLD DATA BETTER; "
    "otherwise NOT DEMONSTRATED. PRACTICAL SUCCESS vs START is reported separately and never changes the outcome: per arm "
    "x0.30 vs START (#19), nominal retention vs START in every block (#19 retention bar), T28's arm rule for B and C, the B "
    "RETENTION ONLY flag, nominal C vs B per block. The rule v2 draft (every pair fewer and gm <= 0.80) is reported as "
    "HISTORICAL only.")
# pinned: any change to RULE or BAR changes rule_sha256() and every verdict refuses until this line is changed on purpose
RULE_SHA256 = "a25b269c633a3c05ef5987a6e741bd62d778f992c8ddca72833e05ccfe5bb893"


def rule_sha256(bar=None):
    """sha256 of the rule text together with the bar actually used (thresholds, quantiles, planned blocks)."""
    return hashlib.sha256(json.dumps(dict(rule=RULE, bar=BAR if bar is None else bar), sort_keys=True).encode()).hexdigest()


def check_bar(bar):
    got = rule_sha256(bar)
    if got != RULE_SHA256:
        raise BarInvalid(f"rule sha256 {got} of this bar is not the pinned {RULE_SHA256}: a changed threshold, quantile, "
                         f"block list or rule text never scores under T34 rule v3")
    return bar


def paired(u, f, bar):
    """T29's R2 (go2_t29_score.paired, ON := U, OFF := F) with the constants of the hashed bar."""
    c, k, crit_t = bar["paired"]["continuity"], bar["paired"]["pooled_ratio_max"], bar["paired"]["t975"]
    n = len(u)
    d = [math.log((b + c) / (a + c)) for a, b in zip(u, f)]
    m = sum(d) / n if n else float("nan")
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1)) if n > 1 else float("nan")
    if n < 2:
        t = float("nan")
    elif sd > 0:
        t = m / (sd / math.sqrt(n))
    else:
        t = math.copysign(math.inf, m) if m != 0 else float("nan")
    crit = crit_t.get(str(n - 1))
    su, sf = sum(u), sum(f)
    u_better = crit is not None and t > crit and su <= k * sf
    f_better = crit is not None and t < -crit and sf <= k * su
    half = crit * sd / math.sqrt(n) if crit is not None and sd == sd else float("nan")
    return dict(n=n, U=list(u), F=list(f), d=d, mean_d=m, sd_d=sd, t=t, t_crit=crit, u_better=u_better, f_better=f_better,
                direction="U BETTER" if u_better else "F BETTER" if f_better else "NO DECISION",
                gm_ratio_U_F=math.exp(-m) if n else float("nan"),
                gm_ci95=[math.exp(-(m + half)), math.exp(-(m - half))] if half == half else None,
                pooled_U=su, pooled_F=sf, pooled_ratio_U_F=su / sf if sf else None,
                fewer_U_blocks=sum(a < b for a, b in zip(u, f)), more_U_blocks=sum(a > b for a, b in zip(u, f)),
                ties=sum(a == b for a, b in zip(u, f)))


# ---------------------------------------------------------------- practical and historical (rule v2 parts, unchanged)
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
    return out


def historical_v2(policies, blocks, bar):
    """The 19 Dec rule v2 readout (#19 'shifted U vs F': every pair fewer AND gm <= 0.80). Comparison only."""
    res = {k: compare(policies, blocks, u, f, bar)["shifted_U_vs_F"] for k, (u, f) in V2_COMPARISONS.items()}
    r = {k: v["result"] for k, v in res.items()}
    if r["control"] != "IMPROVED":
        outcome = "C NOT REPLICATED"
    elif r["contrast"] == "IMPROVED":
        outcome = "FRESH DATA ADDS VALUE"
    elif r["old"] == "IMPROVED" and r["contrast"] == "NOT IMPROVED":
        outcome = "OLD DATA SUFFICES"
    else:
        outcome = "UNRESOLVED"
    return dict(note="historical rule v2 draft (19 Dec); never the T34 verdict", outcome=outcome,
                comparisons={k: dict(U=u, F=f, result=res[k]["result"], gm_ratio=res[k]["gm_ratio"],
                                     fewer_pairs=res[k]["fewer_pairs"], pairs=res[k]["pairs"]) for k, (u, f) in V2_COMPARISONS.items()})


# ---------------------------------------------------------------- the verdict
def verdict(policies, blocks, bar):
    """policies {"TAG@f": dict(falls, exposure_s, speed_ratio, track_per_step)}: START, A<seed>, B<seed>, C<seed>;
    blocks [dict(seed, A, B, C)] = exactly the six planned blocks in order (else BarInvalid: no verdict)."""
    check_bar(bar)
    seeds = [b.get("seed") for b in blocks]
    if seeds != bar["planned_seeds"] or any(b.get(a) != f"{a}{b['seed']}" for b in blocks for a in NAMES):
        raise BarInvalid(f"blocks {seeds} are not the six distinct planned blocks {bar['planned_seeds']} in order, each "
                         f"tagged A / B / C<seed> (a missing or duplicated block is never replaced)")
    fs, fn = bar["shifted"], bar["nominal"]
    for f in (fs, fn):
        if f"START@{f}" not in policies:
            raise BarInvalid(f"no START cells at x{f}")
    P = lambda t, f: policies[f"{t}@{f}"]
    have = lambda t: all(f"{t}@{f}" in policies for f in (fs, fn))
    done = [b for b in blocks if all(have(b[a]) for a in NAMES)]
    incomplete = [dict(seed=b["seed"], missing=[f"{b[a]}@{f}" for a in NAMES for f in (fs, fn) if f"{b[a]}@{f}" not in policies])
                  for b in blocks if b not in done]
    expo = {f: sorted({round(P(t, f)["exposure_s"], 6) for t in ["START"] + [b[a] for b in done for a in NAMES]}) for f in (fs, fn)}
    G, st = bar["guard"], {f: P("START", f) for f in (fs, fn)}
    moves = lambda t, f: dict(speed=P(t, f)["speed_ratio"] >= G["speed_min"],
                              tracking=P(t, f)["track_per_step"] >= st[f]["track_per_step"] - G["track_margin_vs_START"])
    guard = {b["seed"]: {a: {f: moves(b[a], f) for f in (fs, fn)} for a in NAMES} for b in done}
    kept = lambda a: all(all(guard[s][a][f].values()) for s in guard for f in (fs, fn))
    falls = lambda a, f: [P(b[a], f)["falls"] for b in done]
    stat = {}
    for k, (u, f) in CONTRASTS.items():
        g = dict(U=kept(u), F=kept(f))
        x = dict(U=u, F=f, guard=g, shifted=paired(falls(u, fs), falls(f, fs), bar), nominal=paired(falls(u, fn), falls(f, fn), bar))
        x["result"] = "NOT INTERPRETABLE" if not all(g.values()) else \
            {"U BETTER": f"{u} BETTER", "F BETTER": f"{f} BETTER"}.get(x["shifted"]["direction"], "NO DECISION")
        x["nominal_result"] = {"U BETTER": f"{u} BETTER", "F BETTER": f"{f} BETTER"}.get(x["nominal"]["direction"], "NO DECISION")
        stat[k] = x
    pr, bm = stat["primary"], stat["benchmark"]
    n = len(done)
    if n < len(bar["planned_seeds"]):
        outcome, why = "PARTIAL, DESCRIPTIVE ONLY", f"{n} of {len(bar['planned_seeds'])} planned blocks complete"
    elif len(expo[fs]) != 1 or len(expo[fn]) != 1:
        outcome, why = "NOT COMPARABLE", f"unequal exposure {expo}"
    elif "NOT INTERPRETABLE" in (pr["result"], bm["result"]):
        outcome, why = "NOT INTERPRETABLE", "a movement guard missed in the " + \
            " and ".join(k for k in ("primary", "benchmark") if stat[k]["result"] == "NOT INTERPRETABLE") + " contrast"
    elif bm["result"] != "C BETTER":
        outcome, why = "BENCHMARK NOT REPLICATED", f"benchmark Mixed vs Frozen at x0.30 {bm['result']}"
    elif pr["result"] == "C BETTER" and pr["nominal_result"] == "B BETTER":
        outcome, why = "TRADE-OFF", "Mixed fewer x0.30 falls than Old-data, Old-data fewer nominal falls"
    elif pr["result"] == "C BETTER":
        outcome, why = "FRESH DATA ADDS VALUE", "Mixed fewer x0.30 falls than Old-data and than Frozen"
    elif pr["result"] == "B BETTER":
        outcome, why = "OLD DATA BETTER", "Old-data fewer x0.30 falls than Mixed"
    else:
        outcome, why = "NOT DEMONSTRATED", "primary no decision: not evidence that old data suffices"
    scored = n == len(bar["planned_seeds"]) and outcome != "NOT COMPARABLE"
    return dict(bar=bar, rule_sha256=rule_sha256(bar), outcome=outcome, reasons=[why] + [
                f"{k} {NAMES[x['U']]} vs {NAMES[x['F']]}: x0.30 {x['result']}, nominal {x['nominal_result']}" for k, x in stat.items()],
                n_blocks=n, incomplete=incomplete, exposure=expo, start={f: dict(st[f]) for f in (fs, fn)}, guard=guard,
                statistical=stat, practical=practical(policies, blocks, bar) if scored else None,
                historical_v2=historical_v2(policies, blocks, bar) if scored else None, blocks=blocks)


def text(v, policies):
    b0 = v["bar"]
    fs, fn = b0["shifted"], b0["nominal"]
    q = lambda t, f: policies[f"{t}@{f}"]
    fmt = lambda x: f"{x['falls']} / {x['speed_ratio']:.3f} / {x['track_per_step']:.4f}"
    st = v["start"]
    L = ["T34: Frozen (A), Old-data refit (B), Mixed refit (C) from H24A, optimizer restored; START = unchanged H24A",
         f"rule sha256 {v['rule_sha256']}; blocks {v['n_blocks']} of {len(b0['planned_seeds'])} complete",
         f"falls / speed_ratio / track_per_step; exposure per policy and friction {st[fs]['exposure_s']:.0f} s",
         f"  START  x{fs} {fmt(st[fs])}; nominal {fmt(st[fn])}"]
    for b in v["blocks"]:
        if str(b["seed"]) in map(str, v["guard"]):
            for f in (fs, fn):
                L.append(f"  seed {b['seed']} x{f}: " + " | ".join(f"{a} {fmt(q(b[a], f))}" for a in NAMES))
    for x in v["incomplete"]:
        L.append(f"  seed {x['seed']}: INCOMPLETE (missing {', '.join(x['missing'])}); not replaced")
    L.append(f"STATISTICAL (paired t over blocks AND pooled <= {b0['paired']['pooled_ratio_max']:g} x pooled; x{fs} endpoint):")
    for k, x in v["statistical"].items():
        for name, s in ((f"x{fs}", x["shifted"]), ("nominal", x["nominal"])):
            ci = "n/a" if not s["gm_ci95"] else f"[{s['gm_ci95'][0]:.3f}, {s['gm_ci95'][1]:.3f}]"
            d = {"U BETTER": f"{x['U']} BETTER", "F BETTER": f"{x['F']} BETTER"}.get(s["direction"], s["direction"])
            L.append(f"  {k} {NAMES[x['U']]} vs {NAMES[x['F']]} {name}: {d}; falls {s['pooled_U']} vs {s['pooled_F']}; gm "
                     f"({x['U']}+0.5)/({x['F']}+0.5) {s['gm_ratio_U_F']:.3f} 95% t interval {ci}; t {s['t']:.3f} (crit "
                     f"{s['t_crit']}); fewer {s['fewer_U_blocks']}, more {s['more_U_blocks']}, ties {s['ties']}")
        L.append(f"  {k} guards (both frictions, every block): {NAMES[x['U']]} {x['guard']['U']}, {NAMES[x['F']]} "
                 f"{x['guard']['F']} -> {x['result']}")
    L.append(f"T34 OUTCOME: {v['outcome']} ({v['reasons'][0]})")
    P = v["practical"]
    if P:
        L.append("PRACTICAL vs START (separate; does not change the outcome):")
        for a in NAMES:
            x = P[a]
            rule = f"; T28 arm rule {'PASS' if x['t28_arm_rule']['passes'] else 'FAIL: ' + '; '.join(x['t28_arm_rule']['reasons'])}" \
                if "t28_arm_rule" in x else ""
            L.append(f"  {NAMES[a]}: x{fs} vs START {x['x030_vs_START']['result']} (gm {x['x030_vs_START']['gm_ratio']:.3f}); "
                     f"nominal retention {x['nominal_retention']['result']} (lost in {x['lost_blocks'] or 'none'}){rule}")
        n = P["nominal_C_vs_B"]
        L.append(f"  B RETENTION ONLY: {P['B_retention_only']}; C vs B nominal (descriptive): falls C {n['falls_C']} / B "
                 f"{n['falls_B']}; gm {n['gm_ratio_C_B']:.3f}")
        h = v["historical_v2"]
        L.append(f"HISTORICAL rule v2 draft (never the verdict): {h['outcome']} (" + "; ".join(
            f"{k} {x['result']} gm {x['gm_ratio']:.3f} fewer {x['fewer_pairs']}/{x['pairs']}" for k, x in h["comparisons"].items()) + ")")
    return "\n".join(L) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rule-sha", action="store_true", help="print the rule's sha256 and exit (3 if it is not the pinned one)")
    p.add_argument("--report", type=Path)
    p.add_argument("--bar", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    if a.rule_sha:
        print(f"T34 RULE sha256 {rule_sha256()}")
        return 0 if rule_sha256() == RULE_SHA256 else 3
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
        json.dump(dict(v, report_label=rep.get("label"), report_sha256=hashlib.sha256(a.report.read_bytes()).hexdigest()), f,
                  indent=1, default=float)
    t = text(v, rep["policies"])
    a.out.with_suffix(".txt").write_text(t)
    print(t, end="")
    return 4 if v["outcome"] == "PARTIAL, DESCRIPTIVE ONLY" else 0


if __name__ == "__main__":
    sys.exit(main())
