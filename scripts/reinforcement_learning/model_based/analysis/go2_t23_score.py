#!/usr/bin/env python3
"""T23 (#23) verdict: the #19 comparison on fresh seeds with H24A's optimizer restored. Read-only, CPU, numpy only.
Draft 9 Dec 2026 after Charbel's review; the rule freezes with the launch row ("T23 launch approved").

Arms per block k (PPO seed k, all from unchanged H24A): FR = frozen H24, UR = H24 refit on block k's fresh collection then
recalibrated, both with H24A's saved Adam state and learning rate restored together; FN = frozen H24 with a new optimizer.
START = unchanged H24A. 300 updates: START, FR, UR at x0.30 and nominal. 53 updates: FR, UR, FN at nominal only.

1. #19 READOUT, unchanged: go2_t19_score.verdict on (F = FR, U = UR) with the #19 bar; reported as it is.
2. T23 OVERALL (300 updates):
     POSITIVE      UR vs FR at x0.30 IMPROVED and UR vs START at x0.30 IMPROVED (the #19 falls and movement rules for each
                   comparison) and UR nominal retention KEPT in every block
     NEGATIVE      UR vs FR at x0.30 NOT IMPROVED (as #19)
     INCONCLUSIVE  otherwise, the failing parts named
   The two x0.30 comparisons are reported separately, with falls, speed and tracking.
3. EARLY DIAGNOSTIC (53 updates, nominal, descriptive): falls, speed, tracking and retention vs START for FR, UR and FN.
4. T22 CONFIRMATION (53 updates, nominal): FR vs FN, read in this order
     EARLY LOSS NOT REPRODUCED      FN keeps retention in more than (blocks - min_fn_lost) blocks: nothing to confirm
     EARLY LOSS MOSTLY GONE         FR fewer falls than FN in every block and FR keeps retention in >= min_kept blocks
     EARLY LOSS REDUCED, NOT GONE   FR fewer in every block and FR total <= effect_factor x FN total
     NO CLEAR REDUCTION             otherwise
   The two positive readings need every FR to walk: speed_ratio >= speed_min and tracking >= its FN's - track_margin_vs_FN.
Retention everywhere = #19's: falls <= 1.25 x START + 3, speed_ratio >= 0.80, tracking >= START - 0.030 (nominal START).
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

BarInvalid = s19.BarInvalid
BAR = dict(rule="T23 rule: draft 9 Dec 2026 after Charbel's review (frozen by the launch row)", t19=copy.deepcopy(s19.BAR),
           overall=dict(require_vs_START="IMPROVED"), early_updates=53, final_updates=300,
           confirm=dict(min_kept=2, min_fn_lost=2, effect_factor=0.80, speed_min=0.80, track_margin_vs_FN=0.030))


def check_bar(bar):
    if set(bar) != set(BAR) or set(bar["confirm"]) != set(BAR["confirm"]) or bar["overall"] != BAR["overall"]:
        raise BarInvalid(f"bar fields: {sorted(bar)} / confirm {sorted(bar.get('confirm', {}))} / overall {bar.get('overall')}")
    s19.check_bar(bar["t19"])
    c = bar["confirm"]
    if not (bar["early_updates"] == 53 and bar["final_updates"] == 300):
        raise BarInvalid("early 53 and final 300 updates")
    if not (1 <= c["min_kept"] <= bar["t19"]["min_pairs"] and 1 <= c["min_fn_lost"] <= bar["t19"]["min_pairs"]
            and 0 < c["effect_factor"] < 1 and c["speed_min"] > 0 and c["track_margin_vs_FN"] >= 0):
        raise BarInvalid("confirm: 1 <= min_kept, min_fn_lost <= min_pairs; 0 < effect_factor < 1; speed_min > 0; margin >= 0")
    return bar


def retains(x, start, R):
    r = dict(falls=x["falls"] <= R["fall_factor"] * start["falls"] + R["fall_slack"], speed=x["speed_ratio"] >= R["speed_min"],
             tracking=x["track_per_step"] >= start["track_per_step"] - R["track_margin"])
    return dict(r, kept=all(r.values()))


def verdict(policies, blocks, bar):
    """policies {"TAG@f": pooled}: START, FR<seed>, UR<seed> at both frictions; FR<seed>i53, UR<seed>i53, FN<seed>i53 at
    nominal. blocks [dict(seed, FR, UR, FN)]."""
    check_bar(bar)
    t19 = s19.verdict(policies, [dict(seed=b["seed"], F=b["FR"], U=b["UR"]) for b in blocks], bar["t19"])
    vf, vs, ret = t19["shifted_U_vs_F"], t19["shifted_U_vs_START"], t19["nominal_retention"]
    fail = [f"UR vs FR at x0.30 {vf['result']}"] * (vf["result"] != "IMPROVED") + \
           [f"UR vs H24A at x0.30 {vs['result']}"] * (vs["result"] != bar["overall"]["require_vs_START"]) + \
           [f"UR nominal retention {ret['result']}"] * (ret["lost_pairs"] > 0)
    overall = "POSITIVE" if not fail else "NEGATIVE" if vf["result"] == "NOT IMPROVED" else "INCONCLUSIVE"
    fn_ = f"{bar['t19']['nominal_friction']:g}"
    start, R, C, e = policies[f"START@{fn_}"], bar["t19"]["retention"], bar["confirm"], bar["early_updates"]
    P = lambda tag: policies[f"{tag}i{e}@{fn_}"]
    expo = {round(P(b[a])["exposure_s"], 6) for b in blocks for a in ("FR", "UR", "FN")} | {round(start["exposure_s"], 6)}
    if len(expo) != 1:
        raise BarInvalid(f"exposure differs at {e} updates: {sorted(expo)}")
    early = []
    for b in blocks:
        row = dict(seed=b["seed"])
        for a in ("FR", "UR", "FN"):
            x = P(b[a])
            row[a] = dict(falls=x["falls"], speed_ratio=x["speed_ratio"], track_per_step=x["track_per_step"], retention=retains(x, start, R))
        fr, fn = P(b["FR"]), P(b["FN"])
        row["fewer_FR_than_FN"] = fr["falls"] < fn["falls"]
        row["FR_walks"] = fr["speed_ratio"] >= C["speed_min"] and fr["track_per_step"] >= fn["track_per_step"] - C["track_margin_vs_FN"]
        early.append(row)
    n = len(blocks)
    fn_lost = sum(not r["FN"]["retention"]["kept"] for r in early)
    fr_kept = sum(r["FR"]["retention"]["kept"] for r in early)
    tot_fr, tot_fn = sum(r["FR"]["falls"] for r in early), sum(r["FN"]["falls"] for r in early)
    fewer = all(r["fewer_FR_than_FN"] and r["FR_walks"] for r in early)
    if fn_lost < C["min_fn_lost"]:
        confirm = f"EARLY LOSS NOT REPRODUCED: FN lost nominal retention in {fn_lost} of {n} blocks (needed {C['min_fn_lost']}); T22 is not tested"
    elif fewer and fr_kept >= C["min_kept"]:
        confirm = "EARLY LOSS MOSTLY GONE (T22 confirmed)"
    elif fewer and tot_fr <= C["effect_factor"] * tot_fn:
        confirm = "EARLY LOSS REDUCED, NOT GONE"
    else:
        confirm = "NO CLEAR REDUCTION"
    return dict(outcome=overall, reasons=fail, t19_readout=t19, shifted_UR_vs_FR=vf, shifted_UR_vs_START=vs, nominal_retention_UR=ret,
                early=early, t22_confirmation=dict(result=confirm, fn_lost=fn_lost, fr_kept=fr_kept, falls_FR=tot_fr, falls_FN=tot_fn,
                                                    blocks=n), bar=bar)


def text(v, policies):
    t19 = v["t19_readout"]
    fs, fn = (f"{v['bar']['t19'][k]:g}" for k in ("shifted_friction", "nominal_friction"))
    L = ["T23: the #19 comparison on fresh seeds; FR / UR restore H24A's Adam state and learning rate together; FN = new optimizer",
         f"300 updates, x{fs} (falls / speed_ratio / track_per_step) and nominal; START = unchanged H24A"]
    q = lambda t, f: policies[f"{t}@{f}"]
    fmt = lambda x: f"{x['falls']} / {x['speed_ratio']:.3f} / {x['track_per_step']:.4f}"
    L.append(f"  START  x{fs} {fmt(q('START', fs))}; nominal {fmt(q('START', fn))}")
    for r in t19["pairs"]:
        L.append(f"  seed {r['seed']}: x{fs} FR {fmt(q(r['F'], fs))} | UR {fmt(q(r['U'], fs))}; UR/FR {r['ratio_U_F']:.3f}, UR/START "
                 f"{r['ratio_U_START']:.3f}; nominal FR {fmt(q(r['F'], fn))} | UR {fmt(q(r['U'], fn))}; UR retention "
                 f"{'kept' if r['retention_U']['kept'] else 'MISSED'}, FR retention {'kept' if r['retention_F']['kept'] else 'MISSED'}")
    for name, k in (("UR vs FR (frozen-model PPO, restored optimizer)", "shifted_UR_vs_FR"), ("UR vs START (unchanged H24A)", "shifted_UR_vs_START")):
        x = v[k]
        L.append(f"SHIFTED x{fs} {name}: {x['result']} (geometric mean falls ratio {x['gm_ratio']:.3f}; fewer in {x['fewer_pairs']}/{x['pairs']} blocks)")
    L.append(f"NOMINAL retention of UR vs START: {v['nominal_retention_UR']['result']}")
    L.append(f"#19 READOUT (unchanged rule): {t19['outcome']}" + (f" ({'; '.join(t19['reasons'])})" if t19["reasons"] else ""))
    L.append(f"T23 OUTCOME: {v['outcome']}" + (f" ({'; '.join(v['reasons'])})" if v["reasons"] else ""))
    e = v["bar"]["early_updates"]
    L.append(f"EARLY DIAGNOSTIC, {e} updates, nominal (falls / speed / track; retention vs START):")
    for r in v["early"]:
        L.append(f"  seed {r['seed']}: " + "; ".join(f"{a} {r[a]['falls']} / {r[a]['speed_ratio']:.3f} / {r[a]['track_per_step']:.4f} "
                                                      f"{'kept' if r[a]['retention']['kept'] else 'MISSED'}" for a in ("FR", "UR", "FN")))
    c = v["t22_confirmation"]
    L.append(f"T22 CONFIRMATION (FR vs FN at {e} updates): {c['result']}; falls FR {c['falls_FR']} / FN {c['falls_FN']}; "
             f"FR kept {c['fr_kept']} of {c['blocks']}, FN lost {c['fn_lost']} of {c['blocks']}")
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
        print(f"[t23-score] REFUSED: {e}", flush=True)
        return 3
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x") as f:
        json.dump(dict(v, report_label=rep.get("label"), report_sha256=hashlib.sha256(a.report.read_bytes()).hexdigest()), f, indent=1)
    t = text(v, rep["policies"])
    a.out.with_suffix(".txt").write_text(t)
    print(t, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
