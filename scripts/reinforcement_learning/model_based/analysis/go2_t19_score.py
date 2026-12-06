#!/usr/bin/env python3
"""T19 (#19) verdict: updated-model PPO (U) vs frozen-model PPO (F) across paired PPO seeds, with a nominal retention
margin against the unchanged start (START = H24A). Read-only, CPU, numpy only. Draft 6 Dec 2026, revised after
Charbel's freeze review (decisions-log 6 Dec 11:05); the rule freezes with the launch row.

Input: the T19 report (go2_t19_launch.py report stage: every cell validated; per policy and friction the pooled falls,
exposure, speed_ratio and track_per_step over the evaluation seeds; the pairs) and the frozen bar (bar.json, written
and hashed at init; check_bar refuses a missing, extra or out-of-range field).
Per pair k (F_k and U_k share PPO seed k; one START for all pairs), f = falls at equal exposure (checked):
  shifted (x0.30)  movement_k: BOTH arms keep walking: each arm speed_ratio >= speed_min and track >= START track -
                   track_margin_vs_START, and U track >= F track - track_margin_vs_F. Falls are compared walking to
                   walking only: a pair without movement makes the comparison NOT INTERPRETABLE (never a win).
                   ratio_k = (f_U + c) / (f_F + c), c = continuity; fewer_k = f_U < f_F
  nominal          retention_k = U falls <= fall_factor x START falls + fall_slack and U speed_ratio >= speed_min
                   and U track >= START track - track_margin   (the same is reported for F)
Separate parts, each reported explicitly:
  shifted U vs F      NOT INTERPRETABLE (movement lost in a pair) / IMPROVED (gm ratio <= gm_falls_ratio_max and, if
                      every_pair_fewer_falls, fewer in every pair) / NOT IMPROVED (gm >= negative.gm_falls_ratio_min) /
                      UNCLEAR
  shifted U vs START  the same test against the unchanged deployed start (U movement against START), so a win over
                      frozen PPO cannot read as an improvement over the start; reported, not part of the outcome
  nominal retention   KEPT in every pair / LOST in n pairs
Outcome (fixed before data):
  POSITIVE      shifted U vs F IMPROVED and nominal retention KEPT
  NEGATIVE      shifted U vs F NOT IMPROVED (interpretable: both arms walking)
  INCONCLUSIVE  otherwise, the failing part named (e.g. "shifted IMPROVED, nominal retention LOST in 3 pairs")
Rates appear with exposure.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

BAR = dict(
    rule="T19 joint rule: proposal 6 Dec 2026, freeze review 6 Dec 11:05 (frozen by the launch row)",
    shifted_friction=0.3, nominal_friction=1.0, min_pairs=3, continuity=0.5,
    shifted=dict(gm_falls_ratio_max=0.80, every_pair_fewer_falls=True, speed_min=0.80, track_margin_vs_F=0.030,
                 track_margin_vs_START=0.030),
    retention=dict(reference="START", fall_factor=1.25, fall_slack=3.0, speed_min=0.80, track_margin=0.030),
    negative=dict(gm_falls_ratio_min=1.0))


class BarInvalid(ValueError):
    pass


def check_bar(bar):
    """The bar must have exactly BAR's fields (numbers may be int or float) and sane values."""
    def same(a, b, path=""):
        if set(a) != set(b):
            raise BarInvalid(f"bar fields at '{path or '.'}': missing {sorted(set(b) - set(a))}, extra {sorted(set(a) - set(b))}")
        for k in b:
            if isinstance(b[k], dict):
                if not isinstance(a[k], dict):
                    raise BarInvalid(f"bar field {path}{k} must be an object")
                same(a[k], b[k], f"{path}{k}.")
            elif isinstance(b[k], bool) != isinstance(a[k], bool) or \
                    (isinstance(b[k], (int, float)) and not isinstance(a[k], (int, float))) or \
                    (isinstance(b[k], str) and not isinstance(a[k], str)):
                raise BarInvalid(f"bar field {path}{k} has type {type(a[k]).__name__}")
    same(bar, BAR)
    s, r, n = bar["shifted"], bar["retention"], bar["negative"]
    if not (bar["min_pairs"] >= 3 and int(bar["min_pairs"]) == bar["min_pairs"]):
        raise BarInvalid("min_pairs must be an integer >= 3 (decision 6 Dec 09:36)")
    if not 0 < s["gm_falls_ratio_max"] < n["gm_falls_ratio_min"] or bar["continuity"] <= 0:
        raise BarInvalid("need 0 < gm_falls_ratio_max < negative.gm_falls_ratio_min and continuity > 0")
    if r["reference"] != "START" or r["fall_factor"] < 1 or r["fall_slack"] < 0 or min(s["track_margin_vs_F"], s["track_margin_vs_START"], r["track_margin"]) < 0:
        raise BarInvalid("retention: reference START, fall_factor >= 1, slack and margins >= 0")
    if bar["shifted_friction"] >= bar["nominal_friction"] or bar["nominal_friction"] != 1.0:
        raise BarInvalid("frictions: shifted < nominal = 1.0")
    return bar


def gm(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def verdict(policies, pairs, bar):
    """policies {"TAG@f": dict(falls, exposure_s, speed_ratio, track_per_step)}; pairs [dict(seed, F, U)]."""
    check_bar(bar)
    fs, fn = f"{bar['shifted_friction']:g}", f"{bar['nominal_friction']:g}"
    if len(pairs) < bar["min_pairs"] or len({p["seed"] for p in pairs}) != len(pairs):
        raise BarInvalid(f"{len(pairs)} pairs with distinct seeds; the bar needs >= {bar['min_pairs']}")
    tags = ["START"] + [p[a] for p in pairs for a in ("F", "U")]
    for f in (fs, fn):
        missing = [t for t in tags if f"{t}@{f}" not in policies]
        if missing:
            raise BarInvalid(f"no pooled cells for {missing} at x{f}")
        expo = {round(policies[f"{t}@{f}"]["exposure_s"], 6) for t in tags}
        if len(expo) != 1:
            raise BarInvalid(f"exposure differs between policies at x{f}: {sorted(expo)}")
    c, S, R = bar["continuity"], bar["shifted"], bar["retention"]
    P = lambda t, f: policies[f"{t}@{f}"]
    st_s, st_n = P("START", fs), P("START", fn)

    def moves(x, ref=None):
        """Movement of one arm at x0.30: speed, tracking against START and (U only) tracking against its F."""
        m = dict(speed=x["speed_ratio"] >= S["speed_min"],
                 tracking=x["track_per_step"] >= st_s["track_per_step"] - S["track_margin_vs_START"])
        if ref is not None:
            m["tracking_vs_F"] = x["track_per_step"] >= ref["track_per_step"] - S["track_margin_vs_F"]
        return dict(m, kept=all(m.values()))

    def retains(x):
        r = dict(falls=x["falls"] <= R["fall_factor"] * st_n["falls"] + R["fall_slack"],
                 speed=x["speed_ratio"] >= R["speed_min"],
                 tracking=x["track_per_step"] >= st_n["track_per_step"] - R["track_margin"])
        return dict(r, kept=all(r.values()))

    def compare(ratios, fewer, interpretable):
        g = gm(ratios)
        if not interpretable:
            label = "NOT INTERPRETABLE"
        elif g <= S["gm_falls_ratio_max"] and (all(fewer) or not S["every_pair_fewer_falls"]):
            label = "IMPROVED"
        elif g >= bar["negative"]["gm_falls_ratio_min"]:
            label = "NOT IMPROVED"
        else:
            label = "UNCLEAR"
        return dict(result=label, gm_ratio=g, fewer_pairs=sum(fewer), pairs=len(fewer))
    rows = []
    for p in pairs:
        F, U = P(p["F"], fs), P(p["U"], fs)
        mv = dict(F=moves(F), U=moves(U, ref=F))
        rows.append(dict(
            seed=p["seed"], F=p["F"], U=p["U"], shifted_falls=dict(F=F["falls"], U=U["falls"], START=st_s["falls"]),
            nominal_falls=dict(F=P(p["F"], fn)["falls"], U=P(p["U"], fn)["falls"], START=st_n["falls"]),
            ratio_U_F=(U["falls"] + c) / (F["falls"] + c), fewer=U["falls"] < F["falls"],
            ratio_U_START=(U["falls"] + c) / (st_s["falls"] + c), ratio_F_START=(F["falls"] + c) / (st_s["falls"] + c),
            fewer_than_START=U["falls"] < st_s["falls"],
            movement=dict(mv, kept=mv["F"]["kept"] and mv["U"]["kept"]),
            retention_U=retains(P(p["U"], fn)), retention_F=retains(P(p["F"], fn))))
    lost_mv = [f"{r[a]} ({', '.join(k for k, v in r['movement'][a].items() if k != 'kept' and not v)})"
               for r in rows for a in ("F", "U") if not r["movement"][a]["kept"]]
    vs_F = compare([r["ratio_U_F"] for r in rows], [r["fewer"] for r in rows], not lost_mv)
    vs_START = compare([r["ratio_U_START"] for r in rows], [r["fewer_than_START"] for r in rows],
                       all(r["movement"]["U"]["speed"] and r["movement"]["U"]["tracking"] for r in rows))
    lost_ret = sum(not r["retention_U"]["kept"] for r in rows)
    nominal = dict(result="KEPT" if not lost_ret else f"LOST in {lost_ret} pairs", lost_pairs=lost_ret, pairs=len(rows))
    parts = f"shifted U vs F {vs_F['result']}; nominal retention {nominal['result']}"
    if vs_F["result"] == "IMPROVED" and not lost_ret:
        outcome, why = "POSITIVE", []
    elif vs_F["result"] == "NOT IMPROVED":
        outcome, why = "NEGATIVE", [f"geometric mean falls ratio U/F {vs_F['gm_ratio']:.3f} >= "
                                    f"{bar['negative']['gm_falls_ratio_min']} with both arms walking"]
    else:
        outcome = "INCONCLUSIVE"
        why = [parts] + ([f"fall comparison not interpretable: movement lost by {'; '.join(lost_mv)}"] if lost_mv else [])
    return dict(outcome=outcome, reasons=why, shifted_U_vs_F=vs_F, shifted_U_vs_START=vs_START, nominal_retention=nominal,
                gm_ratio_U_F=vs_F["gm_ratio"], gm_ratio_U_START=vs_START["gm_ratio"],
                gm_ratio_F_START=gm([r["ratio_F_START"] for r in rows]), movement=not lost_mv, retention=not lost_ret,
                pairs=rows, exposure_s={f: policies[f"START@{f}"]["exposure_s"] for f in (fs, fn)}, bar=bar)


def text(v):
    e = list(v["exposure_s"].values())
    L = ["T19 replicated Go2 online comparison: U (updated model) vs F (frozen model), START = unchanged H24A",
         f"exposure per policy: x0.30 {e[0]:.0f} s, nominal {e[1]:.0f} s"]
    for r in v["pairs"]:
        mv = {a: "kept" if r["movement"][a]["kept"] else "LOST" for a in ("F", "U")}
        L.append(f"  seed {r['seed']}: x0.30 falls F {r['shifted_falls']['F']} / U {r['shifted_falls']['U']} / START "
                 f"{r['shifted_falls']['START']} (U/F {r['ratio_U_F']:.3f}, U/START {r['ratio_U_START']:.3f}); movement F "
                 f"{mv['F']}, U {mv['U']}; nominal falls F {r['nominal_falls']['F']} / U {r['nominal_falls']['U']} / START "
                 f"{r['nominal_falls']['START']}; U retention {r['retention_U']['kept']}, F retention {r['retention_F']['kept']}")
    for name, k in (("U vs F (frozen-model PPO)", "shifted_U_vs_F"), ("U vs START (unchanged deployed H24A)", "shifted_U_vs_START")):
        x = v[k]
        L.append(f"SHIFTED x0.30 {name}: {x['result']} (geometric mean falls ratio {x['gm_ratio']:.3f}; fewer in "
                 f"{x['fewer_pairs']}/{x['pairs']} pairs)")
    L.append(f"NOMINAL retention vs START: {v['nominal_retention']['result']}")
    L.append(f"  F/START at x0.30: geometric mean falls ratio {v['gm_ratio_F_START']:.3f}")
    L.append(f"OUTCOME: {v['outcome']}" + (f" ({'; '.join(v['reasons'])})" if v["reasons"] else ""))
    return "\n".join(L) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--report", type=Path, required=True, help="the launcher's report/report.json")
    p.add_argument("--bar", type=Path, required=True, help="the frozen bar.json")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    rep = json.loads(a.report.read_text())
    try:
        v = verdict(rep["policies"], rep["pairs"], json.loads(a.bar.read_text()))
    except BarInvalid as e:
        print(f"[t19-score] REFUSED: {e}", flush=True)
        return 3
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x") as f:
        json.dump(dict(v, report_label=rep.get("label"), report_sha256=hashlib.sha256(a.report.read_bytes()).hexdigest()), f, indent=1)
    t = text(v)
    a.out.with_suffix(".txt").write_text(t)
    print(t, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
