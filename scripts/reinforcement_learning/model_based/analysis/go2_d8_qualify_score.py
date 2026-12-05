#!/usr/bin/env python3
"""D8 qualification scorer (draft 2 Dec 2026): held-out conditions for the existing U8 controller, no retraining.
DEVELOPMENT EVIDENCE only; it does not change the frozen D8 verdict. Read-only, CPU. The D8 scorer is not changed.

One condition per call (friction factor, command schedule, evaluation seeds). No pooling across conditions.
Cells: <cells>/<TAG>_cmd<C>_s<seed>/{episodes_summary.json, episodes.csv, eval.log}, as go2_d8_qualify_cells.py writes
them. Policies: U8, D7, S2 required; F8 reported only if its cells exist (then all of its seeds are required).

Validation (any failure stops the scorer; exit 3):
  seeds      the evaluation seeds must be disjoint from D8's (42, 43);
  cell       go2_d8_score.validate_cell (task, envs, steps, seed, std, schedule, no pushes, complete, exposure, falls);
  friction   factor != 1: a verified shift at that factor in the summary and the read-back line in eval.log;
             factor == 1 (no shift): eval_episode_stats.py writes "friction_shift": null and prints no "[friction]"
             line; both are required (a missing key or any shift record is refused);
  policy     the file at the summary's checkpoint path hashes to the expected sha256 (--expect-ckpt TAG=SHA, from the
             archive manifest); one file per policy across its seeds; different policies are different files.

Reading rule (written before data): per policy falls per 1000 s (Poisson 95 % CI), speed_ratio, track_per_step, falls
within 40 steps of a reset. Movement kept = speed_ratio >= 0.80 and track_per_step >= s2's - 0.030.
U8 HOLDS = movement kept and U8 falls <= 1.25 x s2 falls + 3 (the D8 B2 bar). U8 vs D7 is reported (falls ratio,
U8 <= 0.80 x D7, D7 movement).

Candidate mode (decision 4 Dec 09:56: the online-Go2 starting policy must walk at nominal friction): --candidates TAG ...
scores those cells (e.g. T16 lanes) against S2 cells read from --ref-cells (the saved Stage 2 nominal s2 cells), same
condition, seeds and validation. A candidate PASSES = movement kept (s2 bars) and falls <= 1.25 x s2 falls + 3.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import go2_d8_score as sc  # noqa: E402
from go2_d8_score import CellInvalid  # noqa: E402
from pre_reset_transitions import sha256  # noqa: E402

REQUIRED = ("U8", "D7", "S2")
OPTIONAL = ("F8",)
LABEL = "D8 qualification: DEVELOPMENT EVIDENCE (not a scored result; the frozen D8 verdict is unchanged)"


def check_seeds(seeds):
    seeds = [int(s) for s in seeds]
    if not seeds or len(set(seeds)) != len(seeds):
        raise CellInvalid(f"evaluation seeds {seeds}: need one or more distinct seeds")
    if set(seeds) & set(sc.SEEDS):
        raise CellInvalid(f"evaluation seeds {seeds} overlap D8's {list(sc.SEEDS)}: not held out")
    return seeds


def _nominal_summary(read):
    # validate_cell is frozen and only knows verified shifts; the no-shift record is checked by the caller first
    def wrapped(folder):
        summ, ep = read(folder)
        return dict(summ, friction_shift=dict(factor=1.0, verified=True)), ep
    return wrapped


def validate(folder, cmd, seed, friction, envs=sc.ENVS, steps=sc.STEPS):
    folder = Path(folder)
    for name in ("episodes_summary.json", "episodes.csv", "eval.log"):
        if not (folder / name).is_file():
            raise CellInvalid(f"{folder}: missing {name}")
    log = (folder / "eval.log").read_text(errors="replace")
    if friction == 1.0:
        summ = json.loads((folder / "episodes_summary.json").read_text())
        if "friction_shift" not in summ or summ["friction_shift"] is not None:
            raise CellInvalid(f"{folder}: friction record {summ.get('friction_shift', '(missing)')!r}, expected null "
                              "(no shift)")
        if "[friction]" in log:
            raise CellInvalid(f"{folder}: eval.log reports a friction shift; the condition is nominal friction")
        read = sc.read_cell
        sc.read_cell = _nominal_summary(read)
        try:
            c = sc.validate_cell(folder, cmd, seed, 1.0, envs, steps)
        finally:
            sc.read_cell = read
        c["friction_record"] = None
    else:
        if "[friction] verified in the simulator" not in log:
            raise CellInvalid(f"{folder}: no friction read-back in eval.log")
        c = sc.validate_cell(folder, cmd, seed, friction, envs, steps)
        c["friction_record"] = "verified"
    summ = json.loads((folder / "episodes_summary.json").read_text())
    ck = Path(summ.get("checkpoint") or "")
    if not ck.is_file():
        raise CellInvalid(f"{folder}: checkpoint {ck} not found")
    c.update(checkpoint=str(ck), checkpoint_sha256=sha256(ck), eval_log_sha256=sha256(folder / "eval.log"))
    return c


def score(cells_dir, friction, cmd, seeds, expect, envs=sc.ENVS, steps=sc.STEPS, candidates=None, ref_cells=None):
    """expect: {tag: sha256 or prefix (>= 8 hex)}. Returns {tag: go2_d8_score.policy(...)} with checkpoint hashes.
    candidates: score these tags from cells_dir and S2 from ref_cells (default cells_dir) instead of U8 / D7 / S2."""
    seeds = check_seeds(seeds)
    if not 0.0 < friction <= 1.0:
        raise CellInvalid(f"friction factor {friction} not in (0, 1]")
    d = Path(cells_dir)
    if candidates:
        if len(set(candidates)) != len(candidates) or set(candidates) & set(REQUIRED + OPTIONAL):
            raise CellInvalid(f"candidates {candidates}: distinct tags, not {REQUIRED + OPTIONAL}")
        tags = list(candidates) + ["S2"]
        where = dict({t: d for t in candidates}, S2=Path(ref_cells) if ref_cells else d)
    else:
        tags = list(REQUIRED) + [t for t in OPTIONAL if any((d / f"{t}_cmd{cmd}_s{s}").exists() for s in seeds)]
        where = {t: d for t in tags}
    for t in tags:
        if not re.fullmatch(r"[0-9a-f]{8,64}", expect.get(t, "")):
            raise CellInvalid(f"no expected policy sha256 for {t} (need --expect-ckpt {t}=<hex, >= 8 chars>)")
    cells = {}
    for t in tags:
        rows = [validate(where[t] / f"{t}_cmd{cmd}_s{s}", cmd, s, friction, envs, steps) for s in seeds]
        for c in rows:
            if not c["checkpoint_sha256"].startswith(expect[t]):
                raise CellInvalid(f"{c['folder']}: {t} checkpoint sha256 {c['checkpoint_sha256'][:12]} != expected "
                                  f"{expect[t][:12]}")
        cells[t] = rows
    ck = {t: rows[0]["checkpoint_sha256"] for t, rows in cells.items()}
    if len(set(ck.values())) != len(ck):
        raise CellInvalid(f"two policies are the same file: {ck}")
    p = {t: dict(sc.policy(v), checkpoint_sha256=ck[t]) for t, v in cells.items()}
    if len({round(x["exposure_s"], 6) for x in p.values()}) != 1:
        raise CellInvalid("exposure differs between policies")
    return p


def readout(p):
    s2 = p["S2"]
    track_bar = s2["track_per_step"] - sc.TRACK_MARGIN
    move = {}
    for t in p:
        if t != "S2":
            sp, tr = p[t]["speed_ratio"] >= sc.SPEED_MIN, p[t]["track_per_step"] >= track_bar
            move[t] = dict(speed=sp, tracking=tr, kept=sp and tr)
    fall_bar = sc.FALL_FACTOR * s2["falls"] + sc.FALL_SLACK
    u, d7 = p["U8"]["falls"], p["D7"]["falls"]
    falls_ok = u <= fall_bar
    holds = move["U8"]["kept"] and falls_ok
    why = [] if holds else (["movement not kept"] if not move["U8"]["kept"] else []) + \
        ([f"falls {u} > {fall_bar:g}"] if not falls_ok else [])
    return dict(bars=dict(speed_min=sc.SPEED_MIN, tracking_bar=track_bar, fall_bar=fall_bar), movement=move,
                u8_falls_within_bar=falls_ok, u8_holds=holds,
                u8_result="U8 HOLDS" if holds else f"U8 DOES NOT HOLD ({'; '.join(why)})",
                u8_vs_d7=dict(falls_ratio=u / d7 if d7 else float("nan"), u8_le_080_d7=u <= sc.B1_FACTOR * d7,
                              d7_movement_kept=move["D7"]["kept"]))


def readout_candidates(p, candidates):
    s2 = p["S2"]
    bars = dict(speed_min=sc.SPEED_MIN, tracking_bar=s2["track_per_step"] - sc.TRACK_MARGIN,
                fall_bar=sc.FALL_FACTOR * s2["falls"] + sc.FALL_SLACK)
    res = {}
    for t in candidates:
        sp, tr = p[t]["speed_ratio"] >= bars["speed_min"], p[t]["track_per_step"] >= bars["tracking_bar"]
        fo = p[t]["falls"] <= bars["fall_bar"]
        why = (["movement not kept"] if not (sp and tr) else []) + ([f"falls {p[t]['falls']} > {bars['fall_bar']:g}"]
                                                                    if not fo else [])
        res[t] = dict(speed=sp, tracking=tr, kept=sp and tr, falls_within_bar=fo, passes=sp and tr and fo,
                      result=f"{t} PASSES" if not why else f"{t} DOES NOT PASS ({'; '.join(why)})")
    return dict(bars=bars, candidates=res)


def text_candidates(p, r, cond, label):
    L = [label, f"condition: {cond}; {p['S2']['exposure_s']:.0f} s per policy; S2 = saved reference cells"]
    for t in list(r["candidates"]) + ["S2"]:
        x, st = p[t], p[t]["startup"]["within_40_rows"]
        mv = "" if t == "S2" else f"; movement {'kept' if r['candidates'][t]['kept'] else 'NOT kept'}"
        L.append(f"  {t} ({x['checkpoint_sha256'][:8]}): falls {x['falls']} ({x['rate_per_1000s']:.2f} per 1000 s "
                 f"[{x['ci95'][0]:.2f}, {x['ci95'][1]:.2f}]); speed_ratio {x['speed_ratio']:.3f}; track_per_step "
                 f"{x['track_per_step']:.4f}; within 40 steps of a reset {st['falls']}{mv}")
    b = r["bars"]
    L.append(f"  bars: speed >= {b['speed_min']}, track >= {b['tracking_bar']:.4f}, falls <= {b['fall_bar']:g}")
    L += [f"RESULT ({cond}): {v['result']}" for v in r["candidates"].values()]
    return "\n".join(L) + "\n"


def condition_name(friction, cmd, seeds):
    fr = "nominal friction (no shift)" if friction == 1.0 else f"friction x{friction:g}"
    return f"{fr}, {cmd} s commands, seeds {' + '.join(str(s) for s in seeds)}"


def text(p, r, cond):
    L = [LABEL, f"condition: {cond}; {p['S2']['exposure_s']:.0f} s per policy"]
    for t in [t for t in ("U8", "D7", "S2", "F8") if t in p]:
        x, st = p[t], p[t]["startup"]["within_40_rows"]
        mv = "" if t == "S2" else f"; movement {'kept' if r['movement'][t]['kept'] else 'NOT kept'}"
        L.append(f"  {t} ({x['checkpoint_sha256'][:8]}): falls {x['falls']} ({x['rate_per_1000s']:.2f} per 1000 s "
                 f"[{x['ci95'][0]:.2f}, {x['ci95'][1]:.2f}]); speed_ratio {x['speed_ratio']:.3f}; track_per_step "
                 f"{x['track_per_step']:.4f}; within 40 steps of a reset {st['falls']}{mv}")
    b, v = r["bars"], r["u8_vs_d7"]
    L.append(f"  bars: speed >= {b['speed_min']}, track >= {b['tracking_bar']:.4f}, U8 falls <= {b['fall_bar']:g}")
    L.append(f"  U8 vs D7: falls ratio {v['falls_ratio']:.3f}; U8 <= 0.80 x D7 {v['u8_le_080_d7']}; "
             f"D7 movement {'kept' if v['d7_movement_kept'] else 'NOT kept'}")
    L.append(f"RESULT ({cond}): {r['u8_result']}")
    return "\n".join(L) + "\n"


def main(argv=None):
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument("--cells", type=Path, required=True, help="the condition's cell folder (<out>/eval)")
    pa.add_argument("--friction", type=float, required=True, help="1.0 = no shift")
    pa.add_argument("--cmd", type=int, required=True, help="command resampling time (s)")
    pa.add_argument("--seeds", type=int, nargs="+", required=True, help="fresh evaluation seeds (not 42, 43)")
    pa.add_argument("--expect-ckpt", action="append", default=[], metavar="TAG=SHA256",
                    help="U8, D7, S2 required; F8 if its cells exist")
    pa.add_argument("--envs", type=int, default=sc.ENVS)
    pa.add_argument("--steps", type=int, default=sc.STEPS)
    pa.add_argument("--out", type=Path, required=True)
    pa.add_argument("--candidates", nargs="+", default=None, help="candidate mode: score these tags against S2")
    pa.add_argument("--ref-cells", type=Path, default=None, help="candidate mode: folder holding the S2 cells")
    pa.add_argument("--label", default="T16 nominal-friction check: DEVELOPMENT EVIDENCE (decision 4 Dec 09:56)",
                    help="candidate mode: first line of the readout")
    a = pa.parse_args(argv)
    expect = dict(s.split("=", 1) for s in a.expect_ckpt)
    try:
        p = score(a.cells, a.friction, a.cmd, a.seeds, expect, a.envs, a.steps, a.candidates, a.ref_cells)
    except CellInvalid as e:
        print(f"[d8-qualify] REFUSED: {e}", flush=True)
        return 3
    cond = condition_name(a.friction, a.cmd, a.seeds)
    if a.candidates:
        r = readout_candidates(p, a.candidates)
        out = dict(label=a.label, protocol="candidate check vs saved s2 cells (decision 4 Dec 09:56)", condition=cond,
                   friction=a.friction, cmd=a.cmd, seeds=a.seeds, envs=a.envs, steps=a.steps, expect_ckpt=expect,
                   ref_cells=str(a.ref_cells), policies=p, readout=r, analysis_sha256=sha256(__file__),
                   d8_scorer_sha256=sha256(sc.__file__))
        with a.out.open("x") as f:
            json.dump(out, f, indent=1, default=float)
        t = text_candidates(p, r, cond, a.label)
        a.out.with_suffix(".txt").write_text(t)
        print(t, end="")
        return 0
    r = readout(p)
    out = dict(label=LABEL, protocol="D8 qualification scorer (draft 2 Dec 2026)", condition=cond, friction=a.friction,
               cmd=a.cmd, seeds=a.seeds, envs=a.envs, steps=a.steps, expect_ckpt=expect, policies=p, readout=r,
               analysis_sha256=sha256(__file__), d8_scorer_sha256=sha256(sc.__file__))
    with a.out.open("x") as f:
        json.dump(out, f, indent=1, default=float)
    t = text(p, r, cond)
    a.out.with_suffix(".txt").write_text(t)
    print(t, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
