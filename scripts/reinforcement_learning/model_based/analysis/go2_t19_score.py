#!/usr/bin/env python3
"""T19 (#19) verdict: updated-model PPO (U) vs frozen-model PPO (F) across paired PPO seeds, with a nominal retention
margin against the unchanged start (START = H24A). Read-only, CPU, numpy only. Draft 6 Dec 2026 (rule to freeze 11 Dec).

Input: the T19 report (go2_t19_launch.py report stage: every cell validated; per policy and friction the pooled falls,
exposure, speed_ratio and track_per_step over the evaluation seeds; the pairs) and the frozen bar (bar.json, written
and hashed at init; check_bar refuses a missing, extra or out-of-range field).
Per pair k (F_k and U_k share PPO seed k; one START for all pairs), f = falls at equal exposure (checked):
  shifted (x0.30)  ratio_k = (f_U + c) / (f_F + c), c = continuity; fewer_k = f_U < f_F;
                   movement_k = U speed_ratio >= speed_min and U track >= F track - track_margin_vs_F
  nominal          retention_k = U falls <= fall_factor x START falls + fall_slack and U speed_ratio >= speed_min
                   and U track >= START track - track_margin   (the same is reported for F)
  improvement = geometric mean of ratio_k <= gm_falls_ratio_max and (fewer_k in every pair if every_pair_fewer_falls)
Outcome (fixed before data):
  POSITIVE      improvement, movement_k in every pair and retention_k in every pair
  NEGATIVE      geometric mean ratio >= negative.gm_falls_ratio_min (updating does not reduce shifted falls)
  INCONCLUSIVE  otherwise, with the failing parts named (e.g. a shifted gain without nominal retention)
Reported only: U and F against START at x0.30 (geometric mean ratios), per-pair rows. Rates appear with exposure.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

BAR = dict(
    rule="T19 joint rule: proposal 6 Dec 2026 (frozen by the 11 Dec launch row)",
    shifted_friction=0.3, nominal_friction=1.0, min_pairs=3, continuity=0.5,
    shifted=dict(gm_falls_ratio_max=0.80, every_pair_fewer_falls=True, speed_min=0.80, track_margin_vs_F=0.030),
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
    if r["reference"] != "START" or r["fall_factor"] < 1 or r["fall_slack"] < 0 or min(s["track_margin_vs_F"], r["track_margin"]) < 0:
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

    def retains(x):
        return dict(falls=x["falls"] <= R["fall_factor"] * st_n["falls"] + R["fall_slack"],
                    speed=x["speed_ratio"] >= R["speed_min"],
                    tracking=x["track_per_step"] >= st_n["track_per_step"] - R["track_margin"])
    rows = []
    for p in pairs:
        F, U = P(p["F"], fs), P(p["U"], fs)
        ru, rf = retains(P(p["U"], fn)), retains(P(p["F"], fn))
        rows.append(dict(
            seed=p["seed"], F=p["F"], U=p["U"], shifted_falls=dict(F=F["falls"], U=U["falls"], START=st_s["falls"]),
            nominal_falls=dict(F=P(p["F"], fn)["falls"], U=P(p["U"], fn)["falls"], START=st_n["falls"]),
            ratio_U_F=(U["falls"] + c) / (F["falls"] + c), fewer=U["falls"] < F["falls"],
            ratio_U_START=(U["falls"] + c) / (st_s["falls"] + c), ratio_F_START=(F["falls"] + c) / (st_s["falls"] + c),
            movement=dict(speed=U["speed_ratio"] >= S["speed_min"],
                          tracking=U["track_per_step"] >= F["track_per_step"] - S["track_margin_vs_F"]),
            retention_U=dict(ru, kept=all(ru.values())), retention_F=dict(rf, kept=all(rf.values()))))
        rows[-1]["movement"]["kept"] = all(rows[-1]["movement"].values())
    g = gm([r["ratio_U_F"] for r in rows])
    improvement = g <= S["gm_falls_ratio_max"] and (all(r["fewer"] for r in rows) or not S["every_pair_fewer_falls"])
    movement = all(r["movement"]["kept"] for r in rows)
    retention = all(r["retention_U"]["kept"] for r in rows)
    if improvement and movement and retention:
        outcome, why = "POSITIVE", []
    elif g >= bar["negative"]["gm_falls_ratio_min"]:
        outcome, why = "NEGATIVE", [f"geometric mean falls ratio U/F {g:.3f} >= {bar['negative']['gm_falls_ratio_min']}"]
    else:
        outcome = "INCONCLUSIVE"
        why = ([] if improvement else [f"shifted improvement not met (gm {g:.3f}, fewer in {sum(r['fewer'] for r in rows)}"
                                       f"/{len(rows)} pairs)"]) + \
              ([] if movement else [f"movement not kept in {sum(not r['movement']['kept'] for r in rows)} pairs"]) + \
              ([] if retention else [f"nominal retention vs START lost in {sum(not r['retention_U']['kept'] for r in rows)} pairs"])
    return dict(outcome=outcome, reasons=why, gm_ratio_U_F=g, gm_ratio_U_START=gm([r["ratio_U_START"] for r in rows]),
                gm_ratio_F_START=gm([r["ratio_F_START"] for r in rows]), improvement=improvement, movement=movement,
                retention=retention, pairs=rows, exposure_s={f: policies[f"START@{f}"]["exposure_s"] for f in (fs, fn)},
                bar=bar)


def text(v):
    e = list(v["exposure_s"].values())
    L = ["T19 replicated Go2 online comparison: U (updated model) vs F (frozen model), START = unchanged H24A",
         f"exposure per policy: x0.30 {e[0]:.0f} s, nominal {e[1]:.0f} s"]
    for r in v["pairs"]:
        L.append(f"  seed {r['seed']}: x0.30 falls F {r['shifted_falls']['F']} / U {r['shifted_falls']['U']} / START "
                 f"{r['shifted_falls']['START']} (U/F {r['ratio_U_F']:.3f}); movement {r['movement']}; nominal falls F "
                 f"{r['nominal_falls']['F']} / U {r['nominal_falls']['U']} / START {r['nominal_falls']['START']}; "
                 f"U retention {r['retention_U']['kept']}, F retention {r['retention_F']['kept']}")
    L.append(f"  geometric mean falls ratio U/F {v['gm_ratio_U_F']:.3f}; U/START {v['gm_ratio_U_START']:.3f}; "
             f"F/START {v['gm_ratio_F_START']:.3f}")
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
        json.dump(dict(v, report_label=rep.get("label")), f, indent=1)
    t = text(v)
    a.out.with_suffix(".txt").write_text(t)
    print(t, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
