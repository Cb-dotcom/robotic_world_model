#!/usr/bin/env python3
"""T32 (#28) repeated online adaptation: collect -> world-model update -> PPO -> evaluate, R rounds (default 2), each
updated lane with a matched one-round control. DRAFT 17 Dec 2026, written on CPU, never run. Design source: the vault's
"10 Research Direction/repeated-online-protocol-draft.ai.md" (not frozen; gate in its section 1: T28 verified first).

Chains per block k, both from unchanged H24A (START) with its saved Adam state and learning rate:
  U chain  U_0 = H24A. Round r: U_{r-1} collects (x0.30 probe, x0.30 fitting batch, nominal batch, x0.30 calibration,
           64 x 5,000 each, T28's sizes), the model is updated M_{r-1} -> M_r with T28's selected recipe (Shift-only S or
           Mixed M: go2_t28_split's shared + other-half slices), recalibrated (#18 stop layer) and gated (Q1 + Q3), and
           U_r = PPO from U_{r-1} in M_r. M_0 = H24.
  C_r      one-round control (r >= 2): PPO from U_{r-1} in M_{r-1}, same PPO seed, same restored optimizer; U_r and C_r
           differ only in the world model (go2_d8_match). In round 1, M_0 = H24 and U_0 = F_0, so C_1 = F_1 (not rerun).
  F chain  frozen control: F_r = PPO from F_{r-1} in frozen H24, same seed s_{k,r}; for r >= 2 F_{r-1} repeats the U
           chain's recordings on the same seeds (shadow: counted, never fitted or calibrated on).
Every lane restores the saved Adam state and learning rate of the policy it starts from (--init-policy-optimizer; T28's
log and Adam-step checks, expected steps 6,000 + 20 per update accumulated along the chain). START is evaluated once
(round 1); every new policy at x0.30 and nominal on the same evaluation seeds in every round.
Execution reuses T28's launcher by import (go2_t28_launch.T28Launch: stages, gates, status files, retries, checks):
  r1             one sub-launch, every block: T28 with the selected recipe only (arms F = F_1 = C_1 and U_1)
  r<r>_b<k>_U    r >= 2, per block: T28 with start_policy = U_{r-1,k} and h24_model = M_{r-1,k}, so T28's refit
                 initialization is M_{r-1} (warm start, draft option (a)), its frozen arm is C_r and its updated arm U_r
  r<r>_b<k>_F    r >= 2, per block: shadow recordings with F_{r-1,k}, PPO F_r in H24, evaluation, report
After every round the readout and stop rule (analysis/go2_t32_score.py, T28's frozen bar thresholds) decide which blocks
continue; round r + 1 starts only with ceil(2B/3) blocks left. Primary readout: nominal retention (falls at nominal
friction vs START); x0.30 falls and movement reported as T28 does.

Modes (no GPU code is imported or called at import time or in a dry run):
  --dry-run  binds every round, block, lane, recording, refit, evaluation cell, run ID, seed, input and output path and
             the GPU-h estimate; writes plan.json + plan.txt to a fresh folder (--out, or a new temp folder); returns 0.
  real       refuses (exit 2, naming what is missing, nothing written) unless BOTH the T28 record AND a non-empty
             --approval with no '<' and no 'PLACEHOLDER' are given. The T28 record: --t28-verified is the T28 verifier's
             verify.json (approvals/t28_verify.py, sha256 T28_VERIFIER_SHA256) with sha256 = --t28-sha256, saying ok,
             complete, no problems and the pinned tool_sha256; the launch folder it names (a relative "run" resolves against
             --t28-root, default /workspace/wt/t28, where the verifier runs) has completion.json complete, a
             verdict/verdict.json whose report_sha256 is report/report.json's, and arms.<--recipe>.passes true. The
             hashes of verify.json and of T28's launch_manifest.json, completion.json, verdict.json and report.json, the
             outcome and the recipe's pass flag go into the lock (t32_manifest.json and every sub-launch manifest) and are
             re-checked before every GPU stage and on --resume.
             Refuses an existing --out (unless --resume of the same plan and lock). Writes t32_manifest.json,
             status/<step>.json per protocol step, the sub-launches' own status files, score/r<r>.json and completion.json
             (both with the cost of every attempted sub-launch: recordings, env steps, falls, resets, refits, lanes, stage
             wall seconds; sub-launches stopped by a gate or an error included). Exit 0 complete, 3 complete but stopped
             early (gate or stop rule), 1 not complete (resume), 2 refused.

UNRESOLVED (draft section 10 and the gate; each a flag with the default below, to be fixed in a dated decision):
  --recipe S            Shift-only; T28's verified score decides (only one of arms.S/M passes: that one; both: S)
  --rounds 2            R = 2 (R = 3 priced in the draft)
  --blocks 3            from the re-run t29_sensitivity.py with T28's counts
  --update-rule warm    option (a), warm start from M_{r-1} on round-r data only; option (b) cumulative refit from H24
                        on all U-chain data is NOT implemented (refused)
  --shadow / --no-shadow  F-chain shadow collection (default yes)
  --cal-degenerate stop   rounds >= 2, a U-chain x0.30 calibration with 0 complete falls (CALIBRATION_DEGENERATE):
                        'stop' (the draft's rule: STOP-GATE for the block) or 'reuse-previous' (M_r = the round-r refit:
                        its dynamics heads, and the stop branch the refit kept frozen from M_{r-1}'s recalibrated model,
                        checked by digest; recorded as "calibration: reused from round r-1" with the fall count in the
                        status and score files). A calibration with no survivor always stops. Round 1: T28's gate.
  --ppo-seeds           9101.. (round 1), 9201.. (round 2): 9000 + 100 r + k, shared by U, C and F of a block-round
  --eval-seeds 90,91    one pair = 1x exposure (two pairs = 2x); fresh, outside 42-51, 60-63, 70-71, 80-81
  --eval-envs 32 --eval-steps 10000   evaluation exposure per seed (12,800 s per policy and friction at 1x)
  --ppo-iterations 300  PPO updates per lane and round
  --friction 0.30       shifted friction (nominal 1.0 always)
  --probe/batch/nominal/calibration-seeds  3000 + 100 r + 10 i + k (i = 0..3); --refit-seeds 300 + 10 r + k
  --run-base 6201       run IDs in order round, block, lane (U, C, F)
  --out                 dry run: a new temp folder; real: logs/p2/t32_repeated_<UTC MMDD_HHMM>
  not offered: the data-matched control (draft 10.4, not costed) and the start-gate re-check of a chained start.
Choices where the draft is open or silent (see the T32 hand-off):
  - Shift-only still records the nominal batch: go2_t28_split (reused unchanged) needs it; +1 recording per collection.
  - A gate failure stops the block (STOP-GATE); in round 1 one sub-launch holds every block, so it stops the protocol.
  - Round r >= 2 holds out every earlier round's probe and calibration recordings (U chain and shadow).
  - Rounds >= 2 check each lane's saved optimizer on the checkpoints training actually writes (every
    Go2FlatConfig save_interval = 50 iterations and the last): the first scheduled save after the start and the final
    one (round 2: policy_4600.pt at 4 updates, policy_4896.pt at 300). T28's check reads policy_<start + 2>.pt, a
    scheduled save only for H24A's start at 4298; round 1 keeps T28's check unchanged.
  - A chained start's expected optimizer is fixed before its launch from round r-1's training log (last logged
    iteration; restored Adam steps + 20 per logged update; the last Loss/policy_learning_rate of the wandb offline run
    the log names in its "wandb sync" line) and written into the round-r manifest; the train stage compares it with the
    start checkpoint's optimizer state (T28's %.6e equality). A log naming no unique wandb run, or a run without one
    learning rate per logged update, stops the protocol: there is no fallback to the checkpoint.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time

MB = Path(__file__).resolve().parent
for p in (str(MB), str(MB / "analysis")):
    if p not in sys.path:
        sys.path.insert(0, p)

import go2_t28_launch as t28  # noqa: E402  (imports T19 / T18 / D8 launchers: stdlib only at import, no torch)
from go2_t28_launch import t18, t19, t23  # noqa: E402
from go2_d8_launch import AN_REL, MB_REL, StageError, now, sha256  # noqa: E402
import go2_t32_score as score  # noqa: E402

CODE = t28.CODE + [f"{MB_REL}/go2_t32_launch.py", f"{AN_REL}/go2_t32_score.py"]
TESTS = [f"{AN_REL}/tests/{t}" for t in ("test_go2_t32_launch.py", "test_go2_t32_score.py")] + t28.TESTS
APPROVES = "T32 launch approved"
KINDS = t28.KINDS
REC_KINDS = dict(probe="probe_seeds", batch="batch_seeds", nominal="nominal_seeds", calibration="calibration_seeds")
# T28's launcher reserves what came before it; T32 adds T28's own seeds and runs (5801-5809)
_T28 = t28.SETTINGS
RESERVED_SEEDS = t28.RESERVED_SEEDS | {x for k in REC_KINDS.values() for x in _T28[k]}
RESERVED_PPO_SEEDS = t28.RESERVED_PPO_SEEDS | set(_T28["ppo_seeds"])
RESERVED_REFIT_SEEDS = t28.RESERVED_REFIT_SEEDS | set(_T28["refit_seeds"])
RESERVED_RUNS = t28.RESERVED_RUNS | set(range(_T28["run_base"], _T28["run_base"] + 9))
EVAL_USED = t28.EVAL_USED | set(_T28["eval_seeds"])
H24A_IT, H24A_STEPS = t28.START_OPTIMIZER[0], min(t28.START_OPTIMIZER[1])
SEED_KEYS = ("ppo_seeds",) + tuple(REC_KINDS.values()) + ("refit_seeds",)


def default_seeds(key, rounds, blocks):
    """The proposed seed of every block-round (UNRESOLVED; see the docstring)."""
    base = dict(ppo_seeds=9000, refit_seeds=None, **{k: 3000 + 10 * i for i, k in enumerate(REC_KINDS.values())})[key]
    if key == "refit_seeds":
        return [[300 + 10 * r + k for k in range(1, blocks + 1)] for r in range(1, rounds + 1)]
    return [[base + 100 * r + k for k in range(1, blocks + 1)] for r in range(1, rounds + 1)]


DEFAULTS = dict(recipe="S", rounds=2, blocks=3, update_rule="warm", shadow=True, cal_degenerate="stop", ppo_iterations=300,
                eval_seeds=[90, 91], eval_envs=32, eval_steps=10000, friction=0.30, run_base=6201)
CAL_MODES = ("stop", "reuse-previous")


def config(**given):
    """Settings with every unset value at its default; cfg['defaulted'] names the keys left at the default."""
    cfg = {k: v for k, v in given.items() if v is not None}
    defaulted = [k for k in DEFAULTS if k not in cfg] + [k for k in SEED_KEYS if k not in cfg]
    cfg = dict(DEFAULTS, **cfg)
    for k in SEED_KEYS:
        cfg.setdefault(k, default_seeds(k, cfg["rounds"], cfg["blocks"]))
    cfg["defaulted"] = sorted(defaulted)
    return cfg


# ---------------------------------------------------------------- the plan (pure: no file is read or written)
def start_optimizer(r, n):
    """(iteration, Adam steps) of a round-r start: H24A's, then + (n - 1) iterations and + 20 n steps per earlier round
    (after k updates policy_<it0 + k - 1>.pt, when saved, holds it0 + k - 1 and steps + 20 k)."""
    return H24A_IT + (n - 1) * (r - 1), H24A_STEPS + t23.STEPS_PER_UPDATE * n * (r - 1)


def check_config(cfg):
    R, B = cfg["rounds"], cfg["blocks"]
    if cfg["recipe"] not in ("S", "M"):
        raise StageError(f"--recipe must be S (Shift-only) or M (Mixed), not {cfg['recipe']!r}")
    if cfg["update_rule"] != "warm":
        raise StageError(f"--update-rule {cfg['update_rule']}: only 'warm' (draft option (a)) is implemented; the cumulative "
                         "refit from H24 (option (b)) needs a pooled-data prepare that T28's stages do not have")
    if cfg["cal_degenerate"] not in CAL_MODES:
        raise StageError(f"--cal-degenerate must be one of {CAL_MODES}, not {cfg['cal_degenerate']!r}")
    if R not in (2, 3) or not 1 <= B <= 9:
        raise StageError(f"rounds must be 2 or 3 (draft R) and blocks 1-9: rounds {R}, blocks {B}")
    if not 0 < cfg["friction"] < 1 or cfg["ppo_iterations"] < 3 or cfg["eval_envs"] < 1 or cfg["eval_steps"] < 1:
        raise StageError("friction in (0, 1), at least 3 PPO updates (the Adam check reads update 3), eval envs and steps >= 1")
    for k in SEED_KEYS:
        if len(cfg[k]) != R or any(len(x) != B for x in cfg[k]):
            raise StageError(f"{k}: {R} rounds x {B} blocks needed, got {cfg[k]}")
    flat = lambda k: [x for row in cfg[k] for x in row]
    ppo = flat("ppo_seeds")
    if len(set(ppo)) != len(ppo) or set(ppo) & RESERVED_PPO_SEEDS:
        raise StageError(f"PPO seeds must be distinct across rounds and new (not {sorted(RESERVED_PPO_SEEDS)}): {ppo}")
    rec = [x for k in REC_KINDS.values() for x in flat(k)]
    if len(set(rec)) != len(rec) or set(rec) & RESERVED_SEEDS:
        raise StageError(f"recording seeds must be distinct and new: {rec} (reserved {sorted(set(rec) & RESERVED_SEEDS)})")
    ref = flat("refit_seeds")
    if len(set(ref)) != len(ref) or set(ref) & RESERVED_REFIT_SEEDS:
        raise StageError(f"refit seeds must be distinct and new (not {sorted(RESERVED_REFIT_SEEDS)}): {ref}")
    ev = cfg["eval_seeds"]
    if len(ev) < 2 or len(ev) % 2 or len(set(ev)) != len(ev) or set(ev) & (RESERVED_SEEDS | EVAL_USED | set(rec)):
        raise StageError(f"evaluation seeds: pairs of distinct new seeds (42-51, 60-63, 70, 71, 80, 81 are used): {ev}")


def plan(cfg):
    """Every round, block, lane, recording, refit and evaluation cell bound to its seeds, run IDs, inputs and outputs
    (paths under cfg['out']; a later round's inputs name the earlier round's output files). Raises StageError."""
    check_config(cfg)
    out, rc, n, R, B = Path(cfg["out"]), cfg["recipe"], cfg["ppo_iterations"], cfg["rounds"], cfg["blocks"]
    fr = [cfg["friction"], 1.0]
    cell = lambda folder, tag: [str(Path(folder) / "eval" / f"f{round(f * 100):03d}" / f"{tag}_cmd10_s{s}") for f in fr
                                for s in cfg["eval_seeds"]]
    folder = lambda r, k, chain: out / "r1" if r == 1 else out / f"r{r}_b{k}_{chain}"
    run = iter(range(cfg["run_base"], cfg["run_base"] + 10_000))
    rounds, prev, runs = [], {}, {}
    for r in range(1, R + 1):
        blocks = []
        for k in range(1, B + 1):
            seed = cfg["ppo_seeds"][r - 1][k - 1]
            fu, ff = folder(r, k, "U"), folder(r, k, "F")
            tags = dict(U=f"U{seed}", C=f"C{seed}" if r > 1 else f"F{seed}", F=f"F{seed}")
            start = prev.get(k) or dict(U="H24A (input start_policy)", F="H24A (input start_policy)",
                                        M="H24 (input h24_model)")
            m_after = str(fu / "retrain" / f"r{k}{rc}" / "run" / "t19u_wm.pt")
            lane = lambda arm, frm, model, where: dict(
                arm=arm, tag=tags[arm], run=runs.setdefault(tags[arm], next(run)), ppo_seed=seed, start=frm,
                optimizer=f"Adam state + learning rate restored from {frm}", model=model, updates=n, launch=str(where),
                record=str(Path(where) / "train" / f"{tags[arm]}.json"))
            lanes = [lane("U", start["U"], f"M_{r},{k} = {m_after}", fu)]
            if r > 1:
                lanes.append(lane("C", start["U"], f"M_{r - 1},{k} = {start['M']}", fu))
            lanes.append(lane("F", start["F"], "H24 (input h24_model, frozen)" + (" ; = C_1" if r == 1 else ""), ff))
            recs = [dict(chain="U", kind=kd, seed=cfg[key][r - 1][k - 1], policy=start["U"],
                         friction=1.0 if kd == "nominal" else cfg["friction"], out=str(fu / "record" / f"r{k}" / f"{kd}.npz"))
                    for kd, key in REC_KINDS.items()]
            if r > 1 and cfg["shadow"]:
                recs += [dict(x, chain="F shadow (counted, never fitted)", policy=start["F"],
                              out=str(ff / "record" / f"r{k}" / f"{x['kind']}.npz")) for x in recs]
            refit = dict(init=start["M"], seed=cfg["refit_seeds"][r - 1][k - 1], recipe=rc,
                         data=str(fu / "prepare" / f"r{k}{rc}" / "data"), split=str(fu / "split" / f"r{k}"),
                         out=str(fu / "refit" / f"r{k}{rc}" / "wm.pt"), calibration=str(fu / "record" / f"r{k}" / "calibration.npz"),
                         recalibrated=m_after)
            blocks.append(dict(block=k, seed=seed, tags=tags, launch=dict(U=str(fu), F=str(ff)), recordings=recs, refit=refit,
                               lanes=lanes, cells={x["tag"]: cell(x["launch"], x["tag"]) for x in lanes},
                               pair=dict(F=tags["C"], U=tags["U"])))
            prev[k] = dict(U=f"U_{r},{k} final policy ({Path(fu) / 'train' / (tags['U'] + '.json')})",
                           F=f"F_{r},{k} final policy ({Path(ff) / 'train' / (tags['F'] + '.json')})", M=m_after)
        it, steps = start_optimizer(r, n)
        launches = [dict(name="r1", folder=str(out / "r1"), cls="T32Round", stages=[s for s, _ in T32Round.STAGES])] if r == 1 else \
            [dict(name=f"r{r}_b{k}_{c}", folder=str(folder(r, k, c)), cls=cls.__name__, stages=[s for s, _ in cls.STAGES])
             for k in range(1, B + 1) for c, cls in (("U", T32Chain), ("F", T32Shadow))]
        rounds.append(dict(round=r, blocks=blocks, launches=launches, start_optimizer=dict(iteration=it, adam_steps=steps),
                           score=str(out / "score" / f"r{r}.json")))
    ids = list(runs.values())
    if set(ids) & RESERVED_RUNS:
        raise StageError(f"run IDs {sorted(ids)} reuse {sorted(set(ids) & RESERVED_RUNS)}")
    P = dict(protocol="T32 repeated online adaptation (#28), draft 17 Dec 2026", out=str(out), settings=cfg, runs=runs,
             start_cells=cell(out / "r1", "START"), rounds=rounds, quorum=score.quorum(B))
    P["budget"] = budget(P)
    return P


def budget(P):
    """GPU seconds at the measured ter-ws-3 rates (go2_t23_launch.RATE), every block running every round."""
    cfg = P["settings"]
    n = dict(record=sum(len(b["recordings"]) for r in P["rounds"] for b in r["blocks"]),
             refit=sum(len(r["blocks"]) for r in P["rounds"]), lane=sum(len(b["lanes"]) for r in P["rounds"] for b in r["blocks"]),
             cell=len(P["start_cells"]) + sum(len(c) for r in P["rounds"] for b in r["blocks"] for c in b["cells"].values()))
    n["retrain"] = n["refit"]
    rate = t23.RATE
    lo, hi = (sum(n[k] * (rate[k] if isinstance(rate[k], int) else rate[k][i]) for k in n) for i in (0, 1))
    return dict(counts=n, low_h=lo / 3600, high_h=hi / 3600, exposure_multiple=len(cfg["eval_seeds"]) / 2 * cfg["eval_envs"] *
                cfg["eval_steps"] / (32 * 10000), note="queue time, shared-GPU slowdown and CPU stages not included")


def plan_text(P):
    cfg = P["settings"]
    mark = lambda k: "[default, UNRESOLVED]" if k in cfg["defaulted"] else "[set]"
    L = [f"T32 plan ({P['protocol']}); out {P['out']}", "settings:"]
    L += [f"  {k} = {json.dumps(cfg[k])} {mark(k)}" for k in list(DEFAULTS) + list(SEED_KEYS)]
    L.append(f"START (unchanged H24A, round 1 only): cells {', '.join(P['start_cells'])}")
    for rd in P["rounds"]:
        so = rd["start_optimizer"]
        L.append(f"ROUND {rd['round']}: starts at iteration {so['iteration']}, Adam steps {so['adam_steps']}" + (
            f", learning rate {t28.START_OPTIMIZER[2]} (T28's registered H24A optimizer)" if rd["round"] == 1 else
            "; expected iteration, Adam steps and learning rate read before launch from round "
            f"{rd['round'] - 1}'s training logs (no fallback to the checkpoint); CALIBRATION_DEGENERATE: "
            f"{cfg['cal_degenerate']}"))
        for la in rd["launches"]:
            L.append(f"  sub-launch {la['name']} ({la['cls']}) {la['folder']}: stages {' -> '.join(la['stages'])}")
        for b in rd["blocks"]:
            L.append(f"  block {b['block']} PPO seed {b['seed']}; pair {b['pair']['F']} vs {b['pair']['U']} (only the model differs)")
            L += [f"    record {x['chain']} {x['kind']} seed {x['seed']} x{x['friction']:g} by {x['policy']} -> {x['out']}"
                  for x in b["recordings"]]
            f = b["refit"]
            L.append(f"    refit ({f['recipe']}) init {f['init']}, data {f['data']}, seed {f['seed']} -> {f['out']}; recalibrated on "
                     f"{f['calibration']} -> {f['recalibrated']}")
            for x in b["lanes"]:
                L.append(f"    lane {x['tag']} run {x['run']} seed {x['ppo_seed']}, {x['updates']} updates: start {x['start']}; "
                         f"{x['optimizer']}; model {x['model']} -> {x['record']}")
                L.append(f"      eval seeds {','.join(map(str, cfg['eval_seeds']))}: {', '.join(b['cells'][x['tag']])}")
        L.append(f"  readout + stop rule -> {rd['score']} (next round needs {P['quorum']} of {cfg['blocks']} blocks)")
    g = P["budget"]
    L.append(f"GPU estimate {g['low_h']:.1f}-{g['high_h']:.1f} h at {g['exposure_multiple']:g}x exposure ({g['counts']['record']} "
             f"recordings, {g['counts']['refit']} refits, {g['counts']['lane']} lanes, {g['counts']['cell']} cells; {g['note']})")
    return "\n".join(L)


# ---------------------------------------------------------------- a chained start's expected optimizer
RESTORE_LINE = re.compile(r"^\[t22\] optimizer continued from (\S+): learning rate (\S+), Adam steps \[(\d+)\]$", re.M)
ANSI = re.compile(r"\x1b\[[0-9;]*m")
WANDB_SYNC = re.compile(r"wandb sync (\S*offline-run-\S+)")


def wandb_lrs(run_dir):
    """Loss/policy_learning_rate per logged update, read from a wandb offline run with wandb's own reader (workstation
    only: wandb 0.26.1 in the container; the printed values go to wandb only, policy_training.py:157-186)."""
    files = sorted(Path(run_dir).glob("run-*.wandb"))
    if len(files) != 1:
        raise StageError(f"{run_dir}: {len(files)} run-*.wandb files, expected 1")
    from wandb.proto import wandb_internal_pb2 as pb
    from wandb.sdk.internal import datastore
    ds, lrs = datastore.DataStore(), []
    ds.open_for_scan(str(files[0]))
    while (d := ds.scan_data()) is not None:
        r = pb.Record()
        r.ParseFromString(d)
        if r.WhichOneof("record_type") == "history":
            lrs += [float(json.loads(i.value_json)) for i in r.history.item
                    if (i.key or "/".join(i.nested_key)) == "Loss/policy_learning_rate"]
    return lrs


def recorded_optimizer(log):
    """[iteration, Adam steps, learning rate] at the end of a lane, from its training log and the wandb offline run that
    log names: the last logged iteration, the restored Adam steps + 20 per logged update, and the run's last learning
    rate (one per logged update required)."""
    text = ANSI.sub("", Path(log).read_text(errors="replace")) if Path(log).is_file() else ""
    start = RESTORE_LINE.findall(text)
    its = [int(i) for i in re.findall(r"Learning iteration (\d+)/\d+", text)]
    if len(start) != 1 or not its:
        raise StageError(f"{log}: no unique restored-optimizer line or no logged iteration")
    runs = sorted(set(WANDB_SYNC.findall(text)))
    if len(runs) != 1:
        raise StageError(f"{log}: names {len(runs)} wandb offline runs ('wandb sync' lines), expected 1; the next round's "
                         f"check does not fall back to the checkpoint")
    lrs = wandb_lrs(runs[0])
    if len(lrs) != len(its):
        raise StageError(f"{runs[0]}: {len(lrs)} learning rates for {len(its)} logged iterations in {log}; the next "
                         f"round's check does not fall back to the checkpoint")
    return [its[-1], int(start[0][2]) + t23.STEPS_PER_UPDATE * len(its), f"{lrs[-1]:.6e}"]


def save_interval():
    """Go2FlatConfig's policy save interval: policy_training.py saves policy_<it>.pt when it % interval == 0, and the last."""
    import configs.go2_flat_cfg as cfg
    if Path(cfg.__file__).resolve() != MB / "configs" / "go2_flat_cfg.py":
        raise StageError(f"configs.go2_flat_cfg resolved to {cfg.__file__}, not {MB / 'configs'}")
    return int(cfg.Go2FlatConfig().policy_training_config.save_interval)


def stop_branch_digest(ckpt):
    """go2_t16_horizon_pilot.aux_digest of a world-model checkpoint (a path, or the loaded checkpoint dict; torch,
    workstation only). A checkpoint without stop-branch tensors is refused: its digest would be the empty hash."""
    import go2_t16_horizon_pilot as hp
    if not isinstance(ckpt, dict):
        import torch
        ckpt = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = ckpt["system_dynamics_state_dict"]
    if not any(k.startswith(hp.AUX_PREFIXES) for k in sd):
        raise StageError(f"no stop-branch tensors ({', '.join(hp.AUX_PREFIXES)}) in the world model's state dict")
    return hp.aux_digest(sd)


def stop_branch_kept(prev, refit, pilot_aux):
    """reuse-previous's check: (kept, digest of prev): the refit's stop branch and its fit record's aux_sha256 are prev's."""
    want = stop_branch_digest(prev)
    return pilot_aux == want and stop_branch_digest(refit) == want, want


def reuse_text(r, counts):
    return (f"calibration: reused from round {r - 1} ({counts['falls']} complete falls, {counts['surviving']} surviving "
            f"episodes in {counts['file']})")


def calibration_note(folder):
    """Per sub-launch: whether its model kept round r-1's stop calibration (never silent)."""
    j = Path(folder) / "retrain" / "calibration_reuse.json"
    if j.is_file():
        return json.loads(j.read_text())["calibration"]
    return "fresh: recalibrated on this round's calibration" if (Path(folder) / "retrain").is_dir() else "none: no refit"


# ---------------------------------------------------------------- the lock
T28_VERIFIER_SHA256 = "940ac81cd9c4a038164f7a21ae683aafc3c491aaee7f543a29a4ebfb029b5d17"   # approvals/t28_verify.py
T28_ROOT = "/workspace/wt/t28"            # the verifier runs there: verify.json's relative "run" resolves against it
T28_FILES = dict(launch_manifest="launch_manifest.json", completion="completion.json", verdict="verdict/verdict.json",
                 report="report/report.json")


def t28_evidence(verified, root, recipe):
    """(problems, record): the T28 verifier's verify.json says ok, complete, no problems, written by the pinned verifier;
    the launch folder it names is complete, its verdict was computed on its report and arms.<recipe>.passes is true.
    The record holds the files' sha256, the outcome and the recipe's pass flag (None when a file is missing)."""
    try:
        v = json.loads(Path(verified).read_text())
        run = Path(v["run"])
    except (OSError, ValueError, KeyError, TypeError) as e:
        return [f"--t28-verified {verified} is not a T28 verify.json ({e!r})"], None
    p = [f"verify.json: {k} is {v.get(k)!r}, not {w!r}" for k, w, bad in (
        ("ok", True, v.get("ok") is not True), ("complete", True, v.get("complete") is not True),
        ("problems", [], v.get("problems") != []), ("tool_sha256", T28_VERIFIER_SHA256, v.get("tool_sha256") != T28_VERIFIER_SHA256)) if bad]
    folder = run if run.is_absolute() else Path(root) / run
    missing = [rel for rel in T28_FILES.values() if not (folder / rel).is_file()]
    if missing:
        return p + [f"T28 launch folder {folder} (verify.json run {str(run)!r}, --t28-root {root}): no {', '.join(missing)}"], None
    try:
        comp, vd = (json.loads((folder / T28_FILES[k]).read_text()) for k in ("completion", "verdict"))
        passes, complete = vd["arms"][recipe]["passes"], comp.get("complete")
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        return p + [f"T28 completion.json / verdict.json in {folder} unreadable or without arms.{recipe} ({e!r})"], None
    if complete is not True:
        p.append(f"{folder / T28_FILES['completion']} does not record a complete T28 launch")
    rep = sha256(folder / T28_FILES["report"])
    if vd.get("report_sha256") != rep:
        p.append(f"T28 verdict report_sha256 {str(vd.get('report_sha256'))[:12]} is not report.json's {rep[:12]}")
    if passes is not True:
        p.append(f"T28 verdict: arms.{recipe}.passes is {passes!r} (outcome {vd.get('outcome')}): recipe {recipe} did not pass")
    rec = dict(verify_sha256=sha256(verified), run=str(folder), outcome=vd.get("outcome"), recipe=recipe, recipe_passes=passes,
               **{f"{k}_sha256": sha256(folder / rel) for k, rel in T28_FILES.items()})
    return p, rec


def lock_problems(lock):
    """[] only with the verified T28 record (t28_evidence; lock t28_verified, t28_sha256 = verify.json's sha256, t28_root,
    recipe) and a real approval string. A lock that carries the launch-time record ("t28") must still match it."""
    p, v, want, approval = [], lock.get("t28_verified"), lock.get("t28_sha256"), lock.get("approval")
    if not v:
        p.append("--t28-verified <path to the T28 verifier's verify.json> is missing")
    elif not Path(v).is_file():
        p.append(f"--t28-verified {v}: no such file")
    if not want:
        p.append("--t28-sha256 is missing")
    elif v and Path(v).is_file():
        got = sha256(v)
        if got != want.strip().lower():
            p.append(f"--t28-verified sha256 {got} != --t28-sha256 {want}")
        else:
            q, rec = t28_evidence(v, lock.get("t28_root") or T28_ROOT, lock.get("recipe"))
            p += q
            if not q and "t28" in lock and lock["t28"] != rec:
                p.append("the T28 record changed since the launch: " + ", ".join(
                    k for k in sorted(set(rec) | set(lock["t28"] or {})) if rec.get(k) != (lock["t28"] or {}).get(k)))
    if not (approval or "").strip():
        p.append("--approval is missing or empty")
    elif "<" in approval or "PLACEHOLDER" in approval.upper():
        p.append(f"--approval {approval!r} is a placeholder (contains '<' or PLACEHOLDER)")
    return p


def launch_lock_problems(lock, recipe):
    """A sub-launch's lock: lock_problems, the launch-time T28 record present, and the recipe this launch runs."""
    p = lock_problems(lock)
    if "t28" not in lock:
        p.append("the lock carries no T28 record (main records it at launch)")
    if lock.get("recipe") != recipe:
        p.append(f"the lock was checked for recipe {lock.get('recipe')}, this launch runs {recipe}")
    return p


# ---------------------------------------------------------------- sub-launches: T28's launcher, chained
@contextlib.contextmanager
def swapped(mod, **values):
    """Module globals replaced for one call (the pattern of go2_t23_launch.main / go2_t28_launch.main)."""
    saved = {k: getattr(mod, k) for k in values}
    try:
        for k, v in values.items():
            setattr(mod, k, v)
        yield
    finally:
        for k, v in saved.items():
            setattr(mod, k, v)


def check_round(s, root="."):
    """Per sub-launch: the plan (check_config) already checked seeds and runs; here T28's fixed recipe parts and runs not
    yet on disk."""
    try:
        t28.score.check_bar(s["bar"])
    except t28.score.BarInvalid as e:
        raise StageError(f"bar: {e}") from e
    if s["design"] != "per_pair" or s["calibration"] != "fresh" or s["recipe"] not in ("S", "M") or s["start_bank"] != "t16":
        raise StageError("T32 sub-launches are per_pair, fresh calibration, recipe S or M, start bank t16")
    if s["envs_record"] * s["batch_steps"] != t28.FRESH_PER_ARM or s["nominal_steps"] != s["batch_steps"] or \
            2 * s["split_envs"] != s["envs_record"]:
        raise StageError(f"fresh data: each refit needs {t28.FRESH_PER_ARM} transitions (T28's sizes)")
    for path, digest in s["prior_held_out"].items():
        if sha256(path) != digest:
            raise StageError(f"held-out recording {path} changed")
    busy = sorted(str(d) for r in s["runs"].values() for d in (Path(root) / "logs" / "offline" / "go2_flat").glob(f"*_{r}"))
    if busy:
        raise StageError(f"run IDs already used: {busy}")


class T32Round(t28.T28Launch):
    """Round 1: T28 with the selected recipe only (arms F = F_1 = C_1 and U_1 per block, START evaluated)."""
    STAGES = tuple(x for x in t28.STAGES if x[0] != "verdict")      # the readout runs across rounds (go2_t32_score)
    TAG = "t32"
    PROTOCOL = "T32 repeated online adaptation (#28): one round, T28's launcher with one recipe"
    FREE = ()                    # inputs chained from an earlier round: hashed, but not T28's registered prefix
    WITH_START, REFIT = True, True

    @classmethod
    def tables(cls):
        inputs = {k: (v[0], None if k in cls.FREE else v[1]) for k, v in t28.INPUTS.items()}
        return dict(inputs=inputs, code=CODE, settings=dict(t28.SETTINGS, bar=t28.score.BAR), check=check_round,
                    approves=APPROVES)

    @classmethod
    def init(cls, out, lock, paths, settings, root=".", rsl_root=None):
        """T18's init (fresh folder, clean tree, inputs hashed, code pinned) without a decisions-log row; GPU stages are
        allowed only with the T32 lock, re-checked before every GPU stage (check_approval)."""
        p = launch_lock_problems(lock, settings["recipe"]) if lock is not None else []
        if p:
            raise StageError("T32 lock: " + "; ".join(p))
        man = super().init(out, None, paths, settings, root=root, rsl_root=rsl_root)
        man.update(approval=lock, gpu_allowed=lock is not None)
        (Path(out) / "launch_manifest.json").write_text(json.dumps(man, indent=1))
        return man

    def check_approval(self):
        p = launch_lock_problems(self.manifest["approval"] or {}, self.S("recipe"))
        if p:
            raise StageError("T32 lock: " + "; ".join(p))

    def guard(self):
        super().guard()
        for path, digest in self.S("prior_held_out").items():
            if sha256(path) != digest:
                raise StageError(f"held-out recording {path} changed since init")

    # ------------------------------------------------------------ blocks, arms, models
    def blocks(self):
        out = []
        for x in self.S("lanes"):
            b = dict(seed=x["seed"], F=x["F"], S=None, M=None, round=x["block"])
            b[self.S("recipe")] = x["U"]
            out.append(b)
        return out

    def rounds(self):
        return [f"{b['round']}{self.S('recipe')}" for b in self.blocks()] if self.REFIT else []

    def lanes(self):
        rc = self.S("recipe")
        return [(i, b["seed"], b["F"], b[rc], f"{b['round']}{rc}") for i, b in enumerate(self.blocks())] if self.REFIT else []

    def arms(self):
        return tuple(t for b in self.blocks() for t in (b["F"], b[self.S("recipe")]) if t)

    def models(self):
        """The frozen-side arm (F_1, C_r, F_r) trains in h24_model (H24, or M_{r-1} in a chained U launch)."""
        rc = self.S("recipe")
        m = {b["F"]: self.inp("h24_model") for b in self.blocks()}
        m.update({b[rc]: str(self.round_model(f"{b['round']}{rc}")) for b in self.blocks() if b[rc]})
        return m

    def lane_q(self, arm):
        return self._q()                                  # start bank t16 (checked): T16's share for every lane

    def held_out(self):
        return list(dict.fromkeys(super().held_out() + list(self.S("prior_held_out"))))

    def policies(self):
        p = super().policies()
        if not self.WITH_START:
            p.pop("START")
        return p

    def frictions_of(self, tag):
        return self.S("eval_frictions")

    # ------------------------------------------------------------ commands: T28's, one recipe
    def commands(self):
        with swapped(t28, ARMS=("F", self.S("recipe")) if self.REFIT else ("F",)):
            cmds = super().commands()
        cmds["preflight"] = [[self.py(), "-m", "pytest", "-q", "-p", "no:cacheprovider", *TESTS]]
        cmds.pop("verdict", None)
        if not self.WITH_START:
            skip = {str(self.cell("START", f, s) / "episodes.csv") for f in self.S("eval_frictions") for s in self.S("eval_seeds")}
            cmds["eval"] = [c for c in cmds["eval"] if c[c.index("--out_csv") + 1] not in skip]
        return cmds

    # ------------------------------------------------------------ stages that compare T28's two recipes, with one
    def stage_prepare(self):
        n = {r: t28.fresh_count(self.fresh(r)) for r in self.rounds()}
        if set(n.values()) != {t28.FRESH_PER_ARM}:
            raise StageError(f"fresh recorded transitions per refit must all be {t28.FRESH_PER_ARM}: {n}")
        outs, note = t19.T19Launch.stage_prepare(self)
        start = self.manifest["inputs"]["start_policy"]["sha256"]
        bad = []
        for r in self.rounds():
            m = json.loads((self.data(r) / "manifest.json").read_text())
            bad += [f"r{r} {t}" for t, p in zip(("o1", "o2"), self.fresh(r))
                    if m["sources"][t]["checkpoint_sha256"] != start or m["sources"][t]["sha256"] != sha256(p)]
        if bad:
            raise StageError(f"{', '.join(bad)}: not this round's recordings by the collecting policy")
        return outs, note + f"; {t28.FRESH_PER_ARM} fresh transitions per refit, recorded by the collecting policy"

    def stage_refit(self):
        outs, note = t19.T19Launch.stage_refit(self)        # init = h24_model (H24 or M_{r-1}), norm, compute, seed
        w = {r: json.loads((self.out / "refit" / f"r{r}" / "wm.pt.pilot.json").read_text()).get("event_weight") for r in self.rounds()}
        if any(v is not None for v in w.values()):
            raise StageError(f"a refit used a weighted draw: {w}")
        return outs, note + "; uniform draw"

    def stage_train(self):
        r = self.S("t32")["round"]
        if r == 1:
            return super().stage_train()                  # T28's registered H24A optimizer
        it, steps, lr = self.S("start_optimizer")          # round r-1's training log, fixed before this launch
        got_it, got_steps, got_lr = t23.adam_steps(self.inp("start_policy"))    # torch, workstation only
        if (got_it, got_steps, f"{got_lr:.6e}") != (it, {steps}, lr):
            raise StageError(f"start optimizer: checkpoint iteration {got_it}, Adam steps {sorted(got_steps)}, lr {got_lr:.6e}; "
                             f"round {r - 1}'s training log recorded iteration {it}, Adam steps {steps}, lr {lr}")
        outs, note = t18.T18Launch.stage_train(self)       # as T28's stage_train, with the checks on the save schedule
        return outs, note + self.check_saved_optimizer(it, steps, lr)

    def check_saved_optimizer(self, it0, base, lr):
        """T28's per-lane checks (restore line, '; saved optimizer', Adam steps) on the checkpoints policy_training.py
        actually writes: the first scheduled save (iteration % save_interval == 0) and the final one, each holding
        base + 20 per update so far. T28 reads policy_<it0 + 2>.pt, a scheduled save only when it0 = 4298 (round 1)."""
        n, every = self.S("ppo_iterations"), save_interval()
        final = it0 + n - 1
        first = min(it0 + (-it0) % every, final)
        start = str(Path(self.inp("start_policy")).resolve())
        for arm in self.arms():
            p = self.out / "train" / f"{arm}.json"
            rec = json.loads(p.read_text())
            text = (self.out / "train" / f"{arm}.log").read_text(errors="replace")
            line = RESTORE_LINE.findall(text)
            if [(str(Path(x).resolve()), y, int(z)) for x, y, z in line] != [(start, lr, base)] or \
                    not re.search(r"; saved optimizer$", text, re.M):
                raise StageError(f"{arm}: the log does not show the restored optimizer ({line})")
            for i in sorted({first, final}):
                f, want = Path(rec["run_dir"]) / f"policy_{i}.pt", base + t23.STEPS_PER_UPDATE * (i - it0 + 1)
                if not f.is_file():
                    raise StageError(f"{arm}: {f} is missing (saved every {every} iterations and at the last, from {it0})")
                got, st, _ = t23.adam_steps(f)
                if got != i or st != {want}:
                    raise StageError(f"{arm}: {f.name} has iteration {got} and Adam steps {sorted(st)}, expected {i} and {want}")
            rec.update(optimizer="restored")
            p.write_text(json.dumps(rec, indent=1))
        return (f"; restored optimizer and Adam steps checked at {first - it0 + 1} and {n} updates (policy_{first}.pt, "
                f"policy_{final}.pt; save interval {every})")

    # ------------------------------------------------------------ CALIBRATION_DEGENERATE in rounds >= 2
    def reuse_mode(self):
        return self.S("t32")["round"] >= 2 and self.S("cal_degenerate") == "reuse-previous"

    def stage_record(self):
        if not self.reuse_mode():
            return super().stage_record()                 # round 1 and 'stop': T28's gate unchanged
        gate, seen = t19.calibration_gate, []

        def keep_going(counts, r):                        # 0 falls with survivors: reuse; anything else: T28's gate
            if counts["falls"] == 0 and counts["surviving"] > 0:
                seen.append(counts)
            else:
                gate(counts, r)
        with swapped(t19, calibration_gate=keep_going):
            outs, note = super().stage_record()
        return outs, note + "".join(f"; {reuse_text(self.S('t32')['round'], c)}" for c in seen)

    def stage_retrain(self):
        counts = json.loads((self.out / "record" / "calibration_counts.json").read_text()) if self.reuse_mode() else {}
        reuse = [r for r in self.rounds() if counts.get(f"r{t28.blk(r)}", {}).get("falls") == 0]
        if not reuse:
            return super().stage_retrain()
        if len(self.rounds()) != 1:
            raise StageError("calibration reuse is for one-block chained launches only")
        r, c = reuse[0], counts[f"r{t28.blk(reuse[0])}"]
        wm, pj = self.out / "refit" / f"r{r}" / "wm.pt", self.out / "refit" / f"r{r}" / "wm.pt.pilot.json"
        kept, want = stop_branch_kept(self.inp("h24_model"), wm, json.loads(pj.read_text()).get("aux_sha256"))
        if not kept:
            raise StageError(f"r{r}: the refit's stop branch is not M_r-1's recalibrated one ({self.inp('h24_model')})")
        dst = self.round_model(r)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(wm, dst)
        text = reuse_text(self.S("t32")["round"], c)
        rec = dict(calibration=text, counts=c, dynamics_from=str(wm), dynamics_sha256=sha256(wm),
                   stop_branch_from=self.inp("h24_model"), stop_branch_digest=want, model=str(dst), model_sha256=sha256(dst))
        j = self.out / "retrain" / "calibration_reuse.json"
        j.write_text(json.dumps(rec, indent=1))
        p = self.out / "retrain" / "stop_settings.json"
        p.write_text(json.dumps(dict(chosen_w={f"r{r}": None}, calibration={f"r{r}": text}), indent=1))
        return [dst, j, p], f"r{r}: {text}; M_r = the refit (stop branch frozen from M_r-1)"

    def pipeline_checks(self):
        c = super().pipeline_checks()
        c.pop("shared_split_identical")
        return c


class T32Chain(T32Round):
    """Round r >= 2, block k: start_policy = U_{r-1,k}, h24_model = M_{r-1,k}; arms C_r (frozen side) and U_r."""
    FREE = ("start_policy", "h24_model")
    WITH_START = False


class T32Shadow(T32Round):
    """Round r >= 2, block k: shadow recordings by F_{r-1,k} (counted only), F_r in frozen H24, evaluation, report."""
    STAGES = tuple(x for x in t28.STAGES if x[0] in ("import_check", "preflight", "record", "train", "eval", "report"))
    FREE = ("start_policy",)
    WITH_START, REFIT = False, False

    def stage_record(self):
        if not self.S("shadow"):
            return [], "no shadow collection (--no-shadow)"
        with swapped(t19, calibration_gate=lambda counts, r: None):    # never calibrated on: no CALIBRATION_DEGENERATE
            return t28.T28Launch.stage_record(self)

    def pipeline_checks(self):
        return {}

    def stage_report(self):
        want = {t: h for t, (_, h) in self.policies().items()}
        pooled, cells = t23.validated_cells(self, want)
        cp = self.out / "record" / "collection_log.json"
        coll = json.loads(cp.read_text()) if cp.is_file() else dict(entries=[], per_kind={})
        for e in coll["entries"]:
            if sha256(e["file"]) != e["sha256"]:
                raise StageError(f"recording changed since the record stage: {e['file']}")
        trains = {a: json.loads((self.out / "train" / f"{a}.json").read_text()) for a in self.arms()}
        rep = dict(label="T32 F chain (frozen H24) round with shadow collection", policies=pooled, validated_cells=cells,
                   blocks=[{k: b[k] for k in ("seed", "F", "round")} for b in self.blocks()], collection=coll,
                   train={a: dict(policy_sha256=t["policy_sha256"], optimizer=t.get("optimizer"), wall_s=t["wall_s"],
                                  realized_startup_share=t["realized_startup_share"]) for a, t in trains.items()},
                   eval_cell_wall_s=json.loads((self.out / "eval" / "cells.json").read_text())["wall_s"], verdicts=t18.verdicts(self))
        p = self.out / "report" / "report.json"
        p.write_text(json.dumps(rep, indent=1, default=float))
        p.with_suffix(".txt").write_text(t19.report_text(rep) + "\n")
        return [p, p.with_suffix(".txt")], f"pipeline {rep['verdicts']['pipeline']}"


def launch_cost(folder):
    """What one sub-launch spent, read from its folder whatever state it stopped in (done, gate, error, running): every
    stage attempt's state and wall seconds (status/<stage>[.attemptN].json); every recording on disk per record attempt
    (record/ and retried record.attemptN/), with env steps, exposure, falls and resets from that attempt's collection
    log, or env steps from each file's metadata when the stage stopped before writing the log; refits, lanes and
    evaluation cells on disk."""
    f, kinds = Path(folder), dict(t28.STAGES)
    stages = {}
    for p in sorted((f / "status").glob("*.json")):
        x = json.loads(p.read_text())
        stages[p.stem] = dict(state=x.get("state"), kind=kinds.get(p.stem.split(".")[0]), wall_s=x.get("wall_s"))
    record = []
    for d in sorted(x for x in f.glob("record*") if x.is_dir()):
        files, cp = sorted(d.glob("r*/*.npz")), d / "collection_log.json"
        if cp.is_file():
            c = json.loads(cp.read_text())
            record.append(dict(folder=d.name, recordings=len(files), logged=len(c["entries"]), env_steps=c["total_env_steps"],
                               exposure_s=c["total_exposure_s"], falls=sum(k["falls"] for k in c["per_kind"].values()),
                               resets=sum(k["resets"] for k in c["per_kind"].values()), per_kind=c["per_kind"]))
            continue
        steps = {}
        for x in files:
            try:
                steps[str(x.relative_to(f))] = t28.fresh_count([x])
            except Exception:                   # a recording cut off mid-write: counted, its size unknown
                steps[str(x.relative_to(f))] = None
        record.append(dict(folder=d.name, recordings=len(files), logged=0, files=steps,
                           env_steps=None if None in steps.values() else sum(steps.values()), exposure_s=None, falls=None,
                           resets=None, note="no collection log (the record stage stopped before writing it): env steps "
                                             "from each file's metadata; falls and resets not counted"))
    wall = [x["wall_s"] for x in stages.values() if x["wall_s"] is not None]
    known = {k: None if None in [x[k] for x in record] else sum(x[k] for x in record) for k in ("env_steps", "exposure_s", "falls", "resets")}
    return dict(stages=stages, record=record, recordings=sum(x["recordings"] for x in record), **known,
                refits=len(list(f.glob("refit*/r*/wm.pt"))), lanes=len(list(f.glob("train*/*.json"))),
                cells=len(list(f.glob("eval*/f*/*/episodes.csv"))), wall_s=sum(wall),
                gpu_wall_s=sum(x["wall_s"] for x in stages.values() if x["wall_s"] is not None and x["kind"] == "gpu"))


def round_completion(L):
    """A sub-launch is complete when every stage is done with unchanged outputs and its report validated every cell."""
    problems = [f"stage {n} is {(L.status(n) or {}).get('state', 'not run')}" for n, _ in L.STAGES
                if (L.status(n) or {}).get("state") != "done"]
    problems += [f"stage {n}: outputs changed since it finished" for n, _ in L.STAGES
                 if (L.status(n) or {}).get("state") == "done" and not L.outputs_ok(L.status(n))]
    want = (L.WITH_START + len(L.arms())) * len(L.S("eval_frictions")) * len(L.S("eval_seeds"))
    try:
        got = len(json.loads((L.out / "report" / "report.json").read_text())["validated_cells"])
        if got != want:
            problems.append(f"report validated {got} cells, not {want}")
    except (OSError, ValueError, KeyError) as e:
        problems.append(f"no readable validated report ({e!r})")
    (L.out / "completion.json").write_text(json.dumps(dict(complete=not problems, problems=problems), indent=1))
    return problems


def launch_settings(P, r, blocks, chain, prior_held_out, start_opt=None):
    """A sub-launch's settings: T28's fixed parts + this round's seeds, lanes and runs from the plan; start_opt
    [iteration, Adam steps, lr] (rounds >= 2: from round r-1's training log; round 1: T28's registered H24A)."""
    if r == 1:
        start_opt = [t28.START_OPTIMIZER[0], min(t28.START_OPTIMIZER[1]), t28.START_OPTIMIZER[2]]
    elif start_opt is None:
        raise StageError(f"round {r}: the expected start optimizer must come from round {r - 1}'s training log")
    cfg, rd = P["settings"], P["rounds"][r - 1]
    bs = [b for b in rd["blocks"] if b["block"] in blocks]
    lanes = [dict(block=b["block"], seed=b["seed"], F=b["tags"]["F"] if chain == "F" else b["tags"]["C"],
                  U=None if chain == "F" else b["tags"]["U"]) for b in bs]
    tags = {t for x in lanes for t in (x["F"], x["U"]) if t}
    bar = json.loads(json.dumps(t28.score.BAR))
    bar["t19"]["shifted_friction"] = cfg["friction"]
    return dict(t32=dict(round=r, chain=chain), recipe=cfg["recipe"], lanes=lanes, runs={t: P["runs"][t] for t in tags},
                ppo_seeds=cfg["ppo_seeds"][r - 1], **{k: cfg[k][r - 1] for k in SEED_KEYS[1:]}, eval_seeds=cfg["eval_seeds"],
                eval_frictions=[cfg["friction"], 1.0], friction=cfg["friction"], eval_envs=cfg["eval_envs"],
                eval_steps=cfg["eval_steps"], ppo_iterations=cfg["ppo_iterations"], shadow=cfg["shadow"],
                start_optimizer=list(start_opt), cal_degenerate=cfg["cal_degenerate"],
                prior_held_out=prior_held_out, bar=bar)


# ---------------------------------------------------------------- the protocol (real mode)
class Protocol:
    def __init__(self, P, lock, root=".", paths=None, rsl_root=None, retry=None):
        self.P, self.lock, self.root, self.paths, self.rsl_root, self.retry = P, lock, Path(root), paths or {}, rsl_root, retry
        self.out, self.ran, self.reports = Path(P["out"]), {}, set()

    def status(self, step):
        p = self.out / "status" / f"{step}.json"
        return json.loads(p.read_text()) if p.is_file() else None

    def write_status(self, step, **rec):
        (self.out / "status" / f"{step}.json").write_text(json.dumps(dict(step=step, utc=now(), **rec), indent=1))
        with (self.out / "queue.log").open("a") as f:
            f.write(f"{now()} [t32 {step}] {rec.get('state')}: {rec.get('note') or ''}\n")

    def held_out_now(self):
        """Every probe and calibration recorded so far by any sub-launch (U chain and shadow), with its sha256."""
        return {str(p): sha256(p) for k in ("probe", "calibration") for p in sorted(self.out.glob(f"r*/record/r*/{k}.npz"))}

    def sub(self, name, cls, settings, paths, expect=None):
        """Init (once) and run one sub-launch; returns (state, note): done, gate_failed or error. expect {input: sha256}:
        the chained inputs, checked in its manifest before anything runs."""
        folder = self.out / name
        if (self.status(name) or {}).get("state") == "done":
            problems = round_completion(cls(folder, root=self.root))
            return ("done", "kept") if not problems else ("error", "; ".join(problems))
        if not (folder / "launch_manifest.json").is_file():
            cls.init(folder, self.lock, paths, settings, root=self.root, rsl_root=self.rsl_root)
        L = cls(folder, root=self.root)
        bad = {k: v for k, v in (expect or {}).items() if L.manifest["inputs"][k]["sha256"] != v}
        if bad:
            raise StageError(f"{name}: chained inputs {sorted(bad)} are not the earlier round's outputs")
        self.write_status(name, state="running", folder=str(folder))
        res = L.run(retry=self.retry)
        if res == "complete":
            problems = round_completion(L)
            state, note = ("done", "complete") if not problems else ("error", "; ".join(problems))
        elif res.startswith("gate_failed:"):
            state, note = "gate_failed", f"{res}: {(L.status(res.split(':', 1)[1]) or {}).get('note')}"
        else:
            state, note = "error", res + (f": {(L.status(res.split(':', 1)[1].split(' ')[0]) or {}).get('note')}" if ":" in res else "")
        self.write_status(name, state=state, folder=str(folder), note=note, calibration=calibration_note(folder))
        return state, note

    def chain_inputs(self, r, k):
        """U_{r-1,k}, F_{r-1,k} (re-derived from their training logs and re-hashed) and M_{r-1,k} (the retrain stage's
        recorded output), from complete earlier sub-launches."""
        b = self.P["rounds"][r - 2]["blocks"][k - 1]
        cu, cf = (T32Round, T32Round) if r == 2 else (T32Chain, T32Shadow)
        LU, LF = cu(Path(b["launch"]["U"]), root=self.root), cf(Path(b["launch"]["F"]), root=self.root)
        for L in {LU.out: LU, LF.out: LF}.values():
            if round_completion(L):
                raise StageError(f"{L.out} is not complete: {round_completion(L)}")
        pol = lambda L, tag: (json.loads((L.out / "train" / f"{tag}.json").read_text())["policy"], t18.trained_policy(L, tag))
        m = Path(b["refit"]["recalibrated"])
        rec = (LU.status("retrain") or {}).get("outputs", {}).get(os.path.relpath(m.resolve(), LU.out.resolve()))
        if rec is None or rec != sha256(m):
            raise StageError(f"M_{r - 1},{k} {m} is not the retrain stage's recorded output")
        so = self.P["rounds"][r - 1]["start_optimizer"]
        opt = {c: recorded_optimizer(L.out / "train" / f"{b['tags'][c]}.log") for c, L in (("U", LU), ("F", LF))}
        for c, o in opt.items():
            if o[:2] != [so["iteration"], so["adam_steps"]]:
                raise StageError(f"{b['tags'][c]}: round {r - 1}'s log ends at iteration {o[0]} with {o[1]} Adam steps; the plan "
                                 f"expects {so['iteration']} / {so['adam_steps']}")
        return dict(U=pol(LU, b["tags"]["U"]), F=pol(LF, b["tags"]["F"]), M=(str(m), rec), opt=opt)

    def costs(self):
        """Every sub-launch attempted so far, in any state (gate-stopped and errored ones included), with its cost."""
        out = {}
        for rd in self.P["rounds"]:
            for la in rd["launches"]:
                if not Path(la["folder"]).is_dir():
                    continue
                st = self.status(la["name"]) or {}
                try:
                    c = launch_cost(la["folder"])
                except Exception as e:                  # the cost record must not stop the protocol's own record
                    c = dict(error=f"cost not readable: {e!r}")
                out[la["name"]] = dict(round=rd["round"], state=st.get("state", "not run by the protocol"), note=st.get("note"), **c)
        return out

    def score(self, r, gates):
        rounds = [dict(round=rd["round"], blocks=[dict(block=b["block"], seed=b["seed"], **b["tags"]) for b in rd["blocks"]
                                                  if b["block"] in self.ran[rd["round"]]]) for rd in self.P["rounds"][:r]]
        pol, coll = {}, {}
        for name in sorted(self.reports):
            rep = json.loads((self.out / name / "report" / "report.json").read_text())
            pol.update(rep["policies"])
            coll[name] = rep["collection"].get("per_kind")
        bar = json.loads((self.out / "r1" / "bar.json").read_text())["t19"]
        v = score.readout(pol, rounds, bar, gates, self.P["settings"]["blocks"], costs=self.costs())
        p = self.out / "score" / f"r{r}.json"
        p.parent.mkdir(exist_ok=True)
        cal = {f"r{rd['round']}b{b['block']}": calibration_note(b["launch"]["U"]) for rd in self.P["rounds"][:r]
               for b in rd["blocks"] if b["block"] in self.ran[rd["round"]]}
        p.write_text(json.dumps(dict(v, collection=coll, gates=gates, calibration=cal), indent=1, default=float))
        p.with_suffix(".txt").write_text(score.text(v))
        self.write_status(f"score_r{r}", state="done" if v["outcome"] == "SCORED" else "error", note=score.text(v).splitlines()[-1])
        return v

    def run(self):
        gates, alive, self.ran, self.reports, stop = {}, [b["block"] for b in self.P["rounds"][0]["blocks"]], {}, set(), None
        for rd in self.P["rounds"]:
            r = rd["round"]
            self.ran[r] = list(alive)
            if r == 1:
                state, note = self.sub("r1", T32Round, launch_settings(self.P, 1, alive, "U", {}), self.paths)
                if state == "gate_failed":
                    stop = f"STOP-GATE in round 1 (every block): {note}"
                    break
                if state != "done":
                    return self.finish(error=f"r1: {note}")
                self.reports.add("r1")
            else:
                for k in alive:
                    try:
                        ch = self.chain_inputs(r, k)
                    except StageError as e:
                        return self.finish(error=f"round {r} block {k}: {e}")
                    held = self.held_out_now()
                    nu, nf = f"r{r}_b{k}_U", f"r{r}_b{k}_F"
                    state, note = self.sub(nu, T32Chain, launch_settings(self.P, r, [k], "U", held, ch["opt"]["U"]),
                                           dict(self.paths, start_policy=ch["U"][0], h24_model=ch["M"][0]),
                                           expect=dict(start_policy=ch["U"][1], h24_model=ch["M"][1]))
                    if state == "gate_failed":
                        gates[f"r{r}b{k}"] = note             # both chains stop to keep budgets equal: no F_r
                        continue
                    if state != "done":
                        return self.finish(error=f"{nu}: {note}")
                    state, note = self.sub(nf, T32Shadow, launch_settings(self.P, r, [k], "F", held, ch["opt"]["F"]),
                                           dict(self.paths, start_policy=ch["F"][0]), expect=dict(start_policy=ch["F"][1]))
                    if state != "done":
                        return self.finish(error=f"{nf}: {note}")
                    self.reports |= {nu, nf}
            v = self.score(r, gates)
            if v["outcome"] != "SCORED":
                return self.finish(error=f"round {r} readout {v['outcome']}: {'; '.join(v['reasons'])}")
            alive = v["continuing"]
            if not v["next_round"] and r < len(self.P["rounds"]):
                stop = f"stop rule after round {r}: {len(alive)} blocks continue, {v['quorum']} needed"
                break
        return self.finish(stop=stop)

    def finish(self, error=None, stop=None):
        done = error is None
        costs = self.costs()
        rec = dict(complete=done, stopped_early=stop, problems=[error] if error else [], scored=sorted(self.ran),
                   final_round=max(self.ran) if done else None, utc=now(), cost_totals=score.cost_totals(costs),
                   stopped={k: c for k, c in costs.items() if c["state"] != "done"}, costs=costs)
        (self.out / "completion.json").write_text(json.dumps(rec, indent=1))
        print(f"[t32] {'COMPLETE' if done else 'NOT COMPLETE: ' + error}" + (f" (stopped early: {stop})" if stop else ""))
        return 1 if error else (3 if stop else 0)


def start_real(P, lock, root=".", paths=None, rsl_root=None, resume=False, retry=None):
    out = Path(P["out"])
    mp = out / "t32_manifest.json"
    if resume:
        if not mp.is_file():
            raise StageError(f"--resume: {out} has no t32_manifest.json")
        man = json.loads(mp.read_text())
        if json.dumps(man["plan"], sort_keys=True) != json.dumps(P, sort_keys=True) or \
                any(man["lock"].get(k) != lock.get(k) for k in ("t28_sha256", "t28_root", "recipe", "t28")):
            raise StageError("--resume: the settings or the T28 record (verify.json, T28's manifest, completion, verdict, "
                             "report, recipe pass flag) differ from the launch's")
    else:
        if out.exists():
            raise StageError(f"{out} exists: T32 always starts in a fresh folder (or --resume the same plan)")
        (out / "status").mkdir(parents=True)
        mp.write_text(json.dumps(dict(protocol=P["protocol"], created_utc=now(), lock=lock, plan=P), indent=1))
        (out / "plan.txt").write_text(plan_text(P) + "\n")
    pr = Protocol(P, lock, root, paths, rsl_root, retry)
    try:
        return pr.run()
    except StageError as e:                             # completion.json still records what every attempt spent
        return pr.finish(error=f"protocol stopped: {e}")


# ---------------------------------------------------------------- command line
def main(argv=None):
    rounds_list = lambda x: [[int(v) for v in row.split(",") if v] for row in x.split(";")]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true", help="bind and print the plan; run nothing")
    p.add_argument("--out", type=Path, default=None, help="fresh folder (dry run default: a new temp folder; real default "
                                                          "logs/p2/t32_repeated_<UTC MMDD_HHMM>)")
    p.add_argument("--t28-verified", default=None, help="the T28 verifier's verify.json (approvals/t28_verify.py; real mode)")
    p.add_argument("--t28-sha256", default=None, help="sha256 of that verify.json")
    p.add_argument("--t28-root", default=T28_ROOT, help=f"where verify.json's relative run folder resolves [{T28_ROOT}]")
    p.add_argument("--approval", default=None, help="the approval record text (real mode)")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--retry", default=None, help="retry this stage of the first sub-launch that stopped on it")
    p.add_argument("--recipe", choices=("S", "M"), default=None, help="[S] UNRESOLVED: T28's score decides")
    p.add_argument("--rounds", type=int, default=None, help="[2]")
    p.add_argument("--blocks", type=int, default=None, help="[3]")
    p.add_argument("--update-rule", default=None, help="[warm] (cumulative: not implemented)")
    p.add_argument("--shadow", action=argparse.BooleanOptionalAction, default=None, help="[yes]")
    p.add_argument("--cal-degenerate", choices=CAL_MODES, default=None, help="[stop] UNRESOLVED: rounds >= 2 only")
    p.add_argument("--ppo-iterations", type=int, default=None, help="[300]")
    p.add_argument("--eval-seeds", type=lambda x: [int(v) for v in x.split(",")], default=None, help="[90,91]")
    p.add_argument("--eval-envs", type=int, default=None, help="[32]")
    p.add_argument("--eval-steps", type=int, default=None, help="[10000]")
    p.add_argument("--friction", type=float, default=None, help="[0.30] shifted friction")
    p.add_argument("--run-base", type=int, default=None, help="[6201]")
    for k in SEED_KEYS:
        p.add_argument(f"--{k.replace('_', '-')}", type=rounds_list, default=None, help="rounds separated by ';' (see docstring)")
    a = p.parse_args(argv)
    try:
        if not a.dry_run:                                   # the lock, before anything is written
            lock = dict(t28_verified=a.t28_verified and str(Path(a.t28_verified).resolve()), t28_sha256=a.t28_sha256,
                        t28_root=str(Path(a.t28_root).resolve()), recipe=config(out="-", recipe=a.recipe)["recipe"],
                        approval=a.approval)
            problems = lock_problems(lock)
            if problems:
                print("[t32] REFUSED (real mode is locked): " + "; ".join(problems))
                return 2
            lock.update(t28_sha256=a.t28_sha256.strip().lower(), t28=t28_evidence(lock["t28_verified"], lock["t28_root"], lock["recipe"])[1])
        out = a.out
        if a.dry_run and out is None:
            out = Path(tempfile.mkdtemp(prefix="t32_dry_")) / "plan"
        elif out is None:
            out = Path("logs/p2") / time.strftime("t32_repeated_%m%d_%H%M", time.gmtime())
        cfg = config(out=str(out), **{k: getattr(a, k) for k in list(DEFAULTS) + list(SEED_KEYS) if k != "out"})
        P = plan(cfg)
        if a.dry_run:
            if out.exists():
                raise StageError(f"{out} exists: the dry run writes only to a fresh folder")
            out.mkdir(parents=True)
            (out / "plan.json").write_text(json.dumps(P, indent=1))
            text = plan_text(P)
            (out / "plan.txt").write_text(text + "\n")
            print("[t32] DRY RUN: nothing runs; no GPU code is imported or called\n" + text + f"\n[t32] plan written to {out}")
            return 0
        return start_real(P, lock, resume=a.resume, retry=a.retry)
    except StageError as e:
        print(f"[t32] ERROR: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
