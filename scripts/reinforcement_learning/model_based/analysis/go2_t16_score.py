#!/usr/bin/env python3
"""T16 (#16) scorer (draft 30 Nov 2026): lane a (T16A, from s2) and lane b (T16B, from scratch) against the saved s2
and D7 cells, with the D3 / D7 gate unchanged. Read-only, CPU.

Cells: <dir>/<TAG>_cmd<C>_s<seed>/{episodes_summary.json, episodes.csv}; T16A / T16B in the T16 eval folder, D7 and S2
in their saved evaluation (a4_d7_1123b/eval). Every cell is validated by go2_d8_score.validate_cell (protocol, no
pushes, verified friction, complete episodes, exposure, falls) and pooled by go2_d8_score.policy; that file is not
changed. Gate per lane (go2_d3_gate's bars): speed_ratio >= 0.80, track_per_step >= s2's - 0.030, falls <= 1.25 x s2
falls + 3 at matched exposure. Falls relative to D7 and the startup readouts (first 40 rows, first second) are reported.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import go2_d8_score as sc  # noqa: E402
from pre_reset_transitions import sha256  # noqa: E402

LANES, REFS = ("T16A", "T16B"), ("D7", "S2")


def score(new_dir, ref_dir, friction, cmd=10, envs=sc.ENVS, steps=sc.STEPS, lanes=LANES):
    lanes = tuple(lanes)
    if not lanes or set(lanes) & set(REFS):
        raise ValueError(f"lanes must be new tags, not {REFS}: {lanes}")
    where = dict({t: new_dir for t in lanes}, **{t: ref_dir for t in REFS})
    p = {t: sc.policy([sc.validate_cell(Path(where[t]) / f"{t}_cmd{cmd}_s{s}", cmd, s, friction, envs, steps)
                       for s in sc.SEEDS]) for t in lanes + REFS}
    if len({round(x["exposure_s"], 6) for x in p.values()}) != 1:
        raise sc.CellInvalid("exposure differs between policies")
    s2 = p["S2"]
    bars = dict(speed_min=sc.SPEED_MIN, tracking_bar=s2["track_per_step"] - sc.TRACK_MARGIN,
                fall_bar=sc.FALL_FACTOR * s2["falls"] + sc.FALL_SLACK)
    gate = {}
    for t in lanes:
        g = dict(speed=p[t]["speed_ratio"] >= bars["speed_min"], tracking=p[t]["track_per_step"] >= bars["tracking_bar"],
                 falls=p[t]["falls"] <= bars["fall_bar"])
        gate[t] = dict(g, met=all(g.values()), falls_over_d7=p[t]["falls"] / p["D7"]["falls"] if p["D7"]["falls"] else None)
    return p, bars, gate


def text(p, bars, gate, cmd):
    lanes = tuple(gate)
    L = [f"T16 (development evidence; one PPO seed per lane): {cmd} s commands, seeds 42 + 43, "
         f"{p['S2']['exposure_s']:.0f} s per policy"]
    for t in lanes + REFS:
        x, st = p[t], p[t]["startup"]
        L.append(f"  {t}: falls {x['falls']} ({x['rate_per_1000s']:.2f} per 1000 s [{x['ci95'][0]:.2f}, {x['ci95'][1]:.2f}]); "
                 f"speed_ratio {x['speed_ratio']:.3f}; track_per_step {x['track_per_step']:.4f}; within 40 rows "
                 f"{st['within_40_rows']['falls']}; first second {st['first_second']['falls']}")
    L.append(f"  D3/D7 gate bars: speed >= {bars['speed_min']}, track >= {bars['tracking_bar']:.4f}, falls <= {bars['fall_bar']:.2f}")
    for t in lanes:
        g = gate[t]
        r = f"{g['falls_over_d7']:.3f}" if g["falls_over_d7"] is not None else "n/a"
        L.append(f"GATE {t}: {'MET' if g['met'] else 'NOT MET'} (speed {g['speed']}, tracking {g['tracking']}, "
                 f"falls {g['falls']}); falls / D7 {r}")
    return "\n".join(L) + "\n"


def main(argv=None):
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument("--new", type=Path, required=True, help="the T16 eval folder (T16A_*, T16B_*)")
    pa.add_argument("--ref", type=Path, required=True, help="folder with the saved D7_* and S2_* cells")
    pa.add_argument("--friction", type=float, required=True)
    pa.add_argument("--cmd", type=int, default=10)
    pa.add_argument("--envs", type=int, default=sc.ENVS)
    pa.add_argument("--steps", type=int, default=sc.STEPS)
    pa.add_argument("--out", type=Path, required=True)
    pa.add_argument("--lanes", nargs="+", default=list(LANES), help="new-policy tags (default T16A T16B)")
    a = pa.parse_args(argv)
    try:
        p, bars, gate = score(a.new, a.ref, a.friction, a.cmd, a.envs, a.steps, a.lanes)
    except sc.CellInvalid as e:
        print(f"[t16-score] INVALID CELL: {e}", flush=True)
        return 3
    with a.out.open("x") as f:
        json.dump(dict(protocol="T16 scorer (draft 30 Nov 2026)", cmd=a.cmd, friction=a.friction, envs=a.envs,
                       steps=a.steps, policies=p, bars=bars, gate=gate, analysis_sha256=sha256(__file__),
                       d8_scorer_sha256=sha256(sc.__file__)), f, indent=1, default=float)
    t = text(p, bars, gate, a.cmd)
    a.out.with_suffix(".txt").write_text(t)
    print(t, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
