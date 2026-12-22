#!/usr/bin/env python3
"""T34 online-adaptation causal control: does fresh data add value beyond extra world-model optimization? DRAFT 22 Dec
2026 (rule v3), standalone; no "T34 launch approved" row exists, so every GPU stage refuses (go2_t18_launch.run).

Blocks k = the six existing first-round Mixed refits (T28 blocks 1-3, T32 round-1 blocks 1-3; T29 uses the same six).
Per block, three PPO lanes from unchanged H24A with its saved Adam state and learning rate restored, one fresh PPO seed
s_k shared by the three, 300 updates, penalty -1.0, T16 start bank, the T28 train command:
  A_k  Frozen          frozen H24 (7393a4f2b1d6)
  B_k  Old-data refit  H24 refit on T16's own pool only (go2_t34_pool.py: zero fresh rows, by hash), the fit command,
                       iterations, mini-batches, lr, forecasts, t16_norm and refit SEED of block k's Mixed refit; then the
                       #18 stop recalibration (option 1, same w grid and false-stop bar) on the historical 914 recording
                       and B's own segments (the calibration H24's stop branch came from: T16 retrain); Q1 + Q3 gate on 913
  C_k  Mixed refit     block k's existing Mixed model (bytes bound at init, provenance checked in prepare)
START = unchanged H24A. Evaluation: START and every lane at x0.30 and nominal, 10 s commands, fresh shared seeds.
Verdict: analysis/go2_t34_score.py rule v3 (paired T29-style test per contrast: primary C vs B, benchmark C vs A; the
pinned rule sha256 covers the rule text and the bar; exactly the six planned blocks). B and C differ in fit data, sampling
mix and calibration data. A stopped block (gate, error) is never replaced.
Stages: import_check, preflight, prepare (CPU: B pool + audit; the checkpoint inventory, bound by sha256 to the archived
launches' recorded outputs, must equal the digest pinned at init), refit, draws (CPU: B's draws replayed, T16 sources
only), retrain (914), e3_after (CPU: Q1 + Q3 gate on 913 / round 0 only), train, match (A vs B, C vs B from run_args.json:
only the world model and the run identity differ; every lane's realized penalty -1.0 from its wandb log), eval, report (CPU: validated cells, inventory, pool audit, old-data
reads, gates, match), verdict (the scorer's rule sha256 must be the pinned one). No recording stage: T34 collects nothing.
Old-data separation (B): before B's refit, recalibration, draw replay and gate run, every file argument of those commands
must be T16's pool (audited), H24, t16_norm, 914, 913, round 0, its withheld list, T16's stage probes or B's own outputs;
none may be a fresh recording (by path or sha256) or lie in an archived Mixed launch; after the recalibration,
option1.json must name 914's sha256 and B's own refit (old_data_problems, recalibration_problems).
T34 is never combined with T29's launch (own seeds, runs, evaluation seeds, folder and wrapper).

Subcommands:
  validate [--out DIR] [--<input> PATH ...]   the checkpoint inventory (workstation files): prints it and
                        "T34 INVENTORY sha256 <hex>"; exit 0 ok, 2 refused (no substitute: a missing or unbound file refuses)
  dry-run [--out DIR]   pure plan (no file read): blocks, lanes, run IDs, seeds, refits, cells, counts and GPU estimate at
                        the measured T28 / T32 rates; writes plan.json + plan.txt; exit 0
  init OUT --approval-log none|LOG [--approval-date D --approval-time T --rule-record R --start-gate-record G
           --start-gate-evidence DIR --inventory-sha256 HEX] [--<input> PATH ...]   (T19's init: inputs hashed, clean
                        tree, run IDs free; with an approval the inventory computed now must equal --inventory-sha256)
  plan / status OUT;  run OUT [--until STAGE] [--retry STAGE|oom]   (exit 0 complete, 1 error, 2 refused, 3 gate, 4 stopped)
Without an approval only CPU stages run: `run OUT --until prepare` is the CPU check of the pool and the six bindings.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

MB = Path(__file__).resolve().parent
for p in (str(MB), str(MB / "analysis")):
    if p not in sys.path:
        sys.path.insert(0, p)

import go2_t32_launch as t32  # noqa: E402  (stdlib only at import, no torch)
from go2_t32_launch import t18, t19, t23, t28  # noqa: E402
from go2_d8_launch import AN_REL, MB_REL, StageError, StageGate, sha256  # noqa: E402
import go2_t34_score as score  # noqa: E402

APPROVES = "T34 launch approved"
STAGES = (("import_check", "cpu"), ("preflight", "cpu"), ("prepare", "cpu"), ("refit", "gpu"), ("draws", "cpu"),
          ("retrain", "gpu"), ("e3_after", "cpu"), ("train", "gpu"), ("match", "cpu"), ("eval", "gpu"), ("report", "cpu"),
          ("verdict", "cpu"))
CODE = t32.CODE + [f"{MB_REL}/go2_t34_launch.py", f"{MB_REL}/go2_t34_pool.py", f"{AN_REL}/go2_t34_score.py"]
TESTS = [f"{AN_REL}/tests/{t}" for t in ("test_go2_t34_launch.py", "test_go2_t34_pool.py", "test_go2_t34_score.py")] + t28.TESTS
ARMS = ("A", "B", "C")
KINDS = t28.KINDS                                         # probe, batch, nominal, calibration: all fresh for B
# the archived Mixed refits (workstation paths; UNVERIFIED on the laptop) and the refit seed each used (T28 55-57; T32 r1
# 300 + 10 r + k). B_k reuses it on purpose: the same seed handling as C_k's refit. Their inputs carry no sha256 prefix:
# the inventory (validate) binds each to its launch's recorded outputs and the launch pins the inventory digest.
T28_RUN = "/workspace/wt/t28/logs/p2/t28_retention_1215_1733"
T32_TOP = "/workspace/wt/t32/logs/p2/t32_repeated_1218_1531"
T32_R1 = f"{T32_TOP}/r1"
T28_VERIFY = "/workspace/wt/t28/logs/p2/t28_verify_1218_084208/verify.json"           # T28's verifier record (T29 pins it too)
T28_VERIFY_SHA = "c99230c202ad58f501c05e6197d0ec893d362381989261be0fc8e13ceea355d8"
C_BLOCKS = [dict(block=k, source=f"T28 block {k} (PPO {8000 + k})", launch=T28_RUN, top=None, round=k, refit_seed=54 + k) for k in (1, 2, 3)] + \
           [dict(block=3 + k, source=f"T32 round 1 block {k} (PPO {9100 + k})", launch=T32_R1, top=T32_TOP, round=k, refit_seed=310 + k)
            for k in (1, 2, 3)]
INPUTS = dict(t28.INPUTS)
for b in C_BLOCKS:
    INPUTS[f"c{b['block']}_model"] = (f"{b['launch']}/retrain/r{b['round']}M/run/t19u_wm.pt", None)
    INPUTS[f"c{b['block']}_pilot"] = (f"{b['launch']}/refit/r{b['round']}M/wm.pt.pilot.json", None)
    for kind in KINDS:
        INPUTS[f"c{b['block']}_{kind}"] = (f"{b['launch']}/record/r{b['round']}/{kind}.npz", None)
KEEP = ("friction", "envs_record", "refit_forecast", "refit_eligible_forecast", "refit_startup_forecast", "refit_iterations",
        "refit_lr", "ppo_gate", "start_bank", "ppo_iterations", "penalty_weight", "eval_frictions", "eval_envs", "eval_steps",
        "startup_share_tolerance")
SETTINGS = {k: t28.SETTINGS[k] for k in KEEP}
SETTINGS.update(blocks=[{k: b[k] for k in ("block", "source", "refit_seed")} for b in C_BLOCKS],
                ppo_seeds=[9400 + b["block"] for b in C_BLOCKS], eval_seeds=[94, 95], run_base=6501,          # 6501-6518; 6401-6412 are T29's
                inventory_sha256=None, rule_sha256=score.rule_sha256())
ARCHIVED_REFIT_SEEDS = {b["block"]: b["refit_seed"] for b in C_BLOCKS}
# everything T32 registered on top of T28's reserved sets (its decided defaults: 2 rounds x 3 blocks, traces, OFF lanes)
_T32 = t32.config()
_flat = lambda k: {x for row in _T32[k] for x in row}
RESERVED_PPO_SEEDS = t32.RESERVED_PPO_SEEDS | _flat("ppo_seeds")
RESERVED_SEEDS = t32.RESERVED_SEEDS | {x for k in t32.REC_KINDS.values() for x in _flat(k)} | _flat("trace_seeds")
EVAL_USED = t32.EVAL_USED | set(_T32["eval_seeds"])
# T29 (#25, t29-confirm 0a3f861, not merged here): PPO seeds 2901-2906, runs 6401-6412, eval seeds 92 + 93
T29 = dict(ppo=set(range(2901, 2907)), runs=set(range(6401, 6413)), eval={92, 93})
RESERVED_PPO_SEEDS |= T29["ppo"]
EVAL_USED |= T29["eval"]
RESERVED_RUNS = t32.RESERVED_RUNS | set(range(6201, 6216)) | set(range(6301, 6304)) | T29["runs"]
FIT_KEYS = ("eligible_forecast", "startup_forecast", "num_mini_batches", "mini_batch_size", "max_grad_norm", "script_sha256",
            "event_weight", "init_sha256", "norm_sha256", "forecast", "iterations", "lr", "seed")    # T28's + the seed
# measured stage rates (s per unit): T28 on a lightly loaded GPU (low) and T32 on the shared GPU (high), coordinator 19 Dec
RATE = dict(record=(78, 78), refit=(866, 1260), retrain=(72, 88), lane=(286, 495), cell=(111, 200))
NOT_IN_T34 = ("record", "split", "e3_before")
# what every T34 lane starts from: T34's file must be byte-identical to what each archived Mixed launch recorded as its input
SHARED = ("start_policy", "h24_model", "t16_norm", "t16_prepare_manifest", "t16_reset_states", "t16_start_data_json", "round0",
          "r0_withheld", "calibration_914", "probe_913", "e16_asset")
OLD_INPUTS = ("h24_model", "t16_norm", "calibration_914", "probe_913", "round0", "r0_withheld")   # the only files B may read
B_STAGES = ("refit", "draws", "retrain", "e3_after")
HEX64 = set("0123456789abcdef")
STEP_DT = 0.02                                      # Go2 imagination step (T32: weight -1.0 = 0.02 x u per step)
U_KEY, PEN_KEY = "Imagination/epistemic_uncertainty", "Imagination/uncertainty"


# ---------------------------------------------------------------- realized penalty (wandb), from T29
# wandb_rows and realized_penalty are copied verbatim from t29-confirm a819043 go2_t29_launch.py (T34 may only add T34
# files, so it cannot import T29's launcher). T29's first_rollout_problems is not used: T34's arms differ in the world
# model by design, so their imagined rollouts before the first update differ. Rows without u (wandb's first history record
# can be a lone Data/num_terminations row) are not counted; u_first is the first record carrying u.
def wandb_rows(run_dir):
    """Every history record of a wandb offline run as {key: value} (wandb's own reader, as go2_t32_launch.wandb_lrs;
    workstation only)."""
    files = sorted(Path(run_dir).glob("run-*.wandb"))
    if len(files) != 1:
        raise StageError(f"{run_dir}: {len(files)} run-*.wandb files, expected 1")
    from wandb.proto import wandb_internal_pb2 as pb
    from wandb.sdk.internal import datastore
    ds, rows = datastore.DataStore(), []
    ds.open_for_scan(str(files[0]))
    while (d := ds.scan_data()) is not None:
        r = pb.Record()
        r.ParseFromString(d)
        if r.WhichOneof("record_type") == "history":
            rows.append({(i.key or "/".join(i.nested_key)): json.loads(i.value_json) for i in r.history.item})
    return rows


def realized_penalty(rows, weight, updates, step_dt=STEP_DT):
    """(problems, record): the penalty each lane actually paid, from its per-update log."""
    num = lambda key: [float(r[key]) for r in rows if isinstance(r.get(key), (int, float)) and not isinstance(r.get(key), bool)]
    u, pen = num(U_KEY), num(PEN_KEY)                  # a non-scalar value is not counted: the update count check names it
    p = [] if len(u) == updates else [f"{len(u)} logged {U_KEY} values for {updates} updates"]
    if len(pen) != updates:
        p.append(f"{len(pen)} logged {PEN_KEY} values for {updates} updates")
    # Ignore unrelated history entries. Each training update logs both scalars together.
    if sum(U_KEY in row or PEN_KEY in row for row in rows) != updates:
        p.append("expected one paired disagreement and penalty record per update")
    if not all(math.isfinite(x) for x in u + pen):
        p.append("non-finite disagreement or penalty")
    if not u or min(u) <= 0:
        p.append("disagreement u is not positive")
    if not pen:
        p.append(f"no logged {PEN_KEY} (episode penalty)")
    elif weight == 0 and any(x != 0 for x in pen):
        p.append(f"penalty OFF but a logged episode penalty is non-zero (max |x| {max(map(abs, pen))!r})")
    elif weight < 0 and not (all(x <= 0 for x in pen) and sum(pen) < 0):
        # an update before any imagined episode ended logs 0 (extras["log"] still holds the start reset)
        p.append("penalty ON but the logged episode penalty is positive somewhere or never negative")
    mean = lambda x: sum(x) / len(x) if x else None
    return p, dict(weight=weight, step_dt=step_dt, updates=len(u), u_mean=mean(u), u_first=u[0] if u else None,
                   u_last=u[-1] if u else None, penalty_per_step_mean=weight * mean(u) * step_dt if u else None,
                   logged_episode_penalty_mean=mean(pen), logged_episode_penalty_n=len(pen))


# ---------------------------------------------------------------- topology (pure)
def blocks_of(s):
    return [dict(block=b["block"], source=b["source"], refit_seed=b["refit_seed"], seed=seed, round=f"{b['block']}B",
                 A=f"A{seed}", B=f"B{seed}", C=f"C{seed}") for b, seed in zip(s["blocks"], s["ppo_seeds"])]


def runs_of(s):
    return {b[a]: s["run_base"] + 3 * i + j for i, b in enumerate(blocks_of(s)) for j, a in enumerate(ARMS)}


def cells_of(s):
    return (1 + len(ARMS) * len(s["blocks"])) * len(s["eval_frictions"]) * len(s["eval_seeds"])


def check_settings(s, root="."):
    try:
        score.check_bar(s["bar"])
    except score.BarInvalid as e:
        raise StageError(f"bar: {e}") from e
    if s["friction"] != s["bar"]["t19"]["shifted_friction"] or sorted(s["eval_frictions"]) != sorted([s["friction"], 1.0]):
        raise StageError(f"friction x{s['friction']} (the bar's x{s['bar']['t19']['shifted_friction']}); every policy at it and "
                         f"nominal: {s['eval_frictions']}")
    bl, ppo = s["blocks"], s["ppo_seeds"]
    nums = [b["block"] for b in bl]
    if nums != sorted(ARCHIVED_REFIT_SEEDS):                       # the final design: all six blocks at 1x, standalone
        raise StageError(f"blocks: exactly the six archived Mixed blocks {sorted(ARCHIVED_REFIT_SEEDS)} in order: {nums}")
    bad = {b["block"]: b["refit_seed"] for b in bl if b["refit_seed"] != ARCHIVED_REFIT_SEEDS[b["block"]]}
    if bad:
        raise StageError(f"refit seeds must be the paired Mixed refit's ({ARCHIVED_REFIT_SEEDS}): {bad}")
    if len(ppo) != len(bl) or len(set(ppo)) != len(ppo) or set(ppo) & RESERVED_PPO_SEEDS:
        raise StageError(f"PPO seeds: one distinct new seed per block, not {sorted(RESERVED_PPO_SEEDS)}: {ppo}")
    if list(ppo) != s["bar"]["planned_seeds"]:
        raise StageError(f"PPO seeds {ppo} are not the rule's planned blocks {s['bar']['planned_seeds']}")
    ev = s["eval_seeds"]
    if len(ev) < 2 or len(ev) % 2 or len(set(ev)) != len(ev) or set(ev) & (RESERVED_SEEDS | EVAL_USED):
        raise StageError(f"evaluation seeds: pairs of distinct new seeds (not {sorted(EVAL_USED)} or a recording seed): {ev}")
    if s["rule_sha256"] != score.rule_sha256() or s["rule_sha256"] != score.RULE_SHA256:
        raise StageError(f"rule sha256 {s['rule_sha256']} is not the scorer's {score.rule_sha256()}")
    inv = s["inventory_sha256"]
    if inv is not None and not (isinstance(inv, str) and len(inv) == 64 and set(inv) <= HEX64):
        raise StageError(f"inventory_sha256 must be None or 64 lower-case hex digits: {inv!r}")
    if s["ppo_iterations"] != 300 or s["start_bank"] != "t16" or not set(s["ppo_gate"]) <= set(t18.t16.GATES):
        raise StageError("300 PPO updates, start bank t16 (the H24A recipe) and a PPO gate from Q1-Q4")
    runs = runs_of(s)
    if set(runs.values()) & RESERVED_RUNS:
        raise StageError(f"run IDs {sorted(runs.values())} reuse {sorted(set(runs.values()) & RESERVED_RUNS)}")
    busy = sorted(str(d) for r in runs.values() for d in (Path(root) / "logs" / "offline" / "go2_flat").glob(f"*_{r}"))
    if busy:
        raise StageError(f"run IDs already used: {busy}")
    s["runs"] = runs


def counts(s):
    """Units per GPU stage. T34 runs alone: it is never combined with T29's launch, so no lane or cell is shared with T29
    (the protocol's joint-launch and factorial variants are withdrawn)."""
    n, fe = len(s["blocks"]), len(s["eval_frictions"]) * len(s["eval_seeds"])
    return dict(alone=dict(record=0, refit=n, retrain=n, lane=3 * n, cell=(1 + 3 * n) * fe))


def hours(n):
    return tuple(sum(n[k] * RATE[k][i] for k in n) / 3600 for i in (0, 1))


def plan(settings, out):
    """Every block, lane, refit and evaluation cell bound to its seeds, run IDs, inputs and outputs. No file is read."""
    s = dict(SETTINGS, bar=score.BAR, **(settings or {}))
    check_settings(s, root=tempfile.gettempdir())
    out, fr = Path(out), s["eval_frictions"]
    cell = lambda tag: [str(out / "eval" / f"f{round(f * 100):03d}" / f"{tag}_cmd10_s{e}") for f in fr for e in s["eval_seeds"]]
    blocks = []
    for b in blocks_of(s):
        c = f"c{b['block']}"
        refit = dict(init="H24 (input h24_model)", data=str(out / "prepare" / "pool" / "data"), seed=b["refit_seed"],
                     paired_with=INPUTS[f"{c}_pilot"][0], out=str(out / "refit" / f"r{b['round']}" / "wm.pt"),
                     calibration="914 (input calibration_914)", recalibrated=str(out / "retrain" / f"r{b['round']}" / "run" / "t19u_wm.pt"))
        model = dict(A="H24 (input h24_model, frozen)", B=refit["recalibrated"], C=f"{INPUTS[c + '_model'][0]} (input {c}_model)")
        lanes = [dict(arm=a, tag=b[a], run=s["runs"][b[a]], ppo_seed=b["seed"], updates=s["ppo_iterations"], model=model[a],
                      start="H24A (input start_policy), Adam state + learning rate restored", cells=cell(b[a])) for a in ARMS]
        blocks.append(dict(block=b["block"], source=b["source"], seed=b["seed"], refit=refit, lanes=lanes,
                           fresh_checked_absent=[INPUTS[f"{c}_{k}"][0] for k in KINDS],
                           pairs=[(b["A"], b["B"]), (b["C"], b["B"])]))
    n = counts(s)
    budget = {k: dict(counts=v, low_h=hours(v)[0], high_h=hours(v)[1]) for k, v in n.items()}
    return dict(protocol="T34 old-data control, standalone, 6 blocks 1x, rule v3 (draft 22 Dec 2026, not approved)", out=str(out), settings=s, runs=s["runs"],
                start_cells=cell("START"), blocks=blocks, pool=str(out / "prepare" / "pool"), budget=budget,
                cells=cells_of(s), not_in_t34=list(NOT_IN_T34), rule_sha256=s["rule_sha256"])


def plan_text(P):
    s = P["settings"]
    L = [f"T34 plan ({P['protocol']}); out {P['out']}", f"rule sha256 {P['rule_sha256']} (go2_t34_score.py --rule-sha)",
         "T34 runs alone: never combined with T29's launch", "settings:"]
    L += [f"  {k} = {json.dumps(v)}" for k, v in s.items() if k not in ("bar", "runs")]
    L.append(f"pool (arm B, all blocks): T16's sources only -> {P['pool']}; audit: zero rows of "
             f"{sum(len(b['fresh_checked_absent']) for b in P['blocks'])} fresh recordings, byte-identical to T16's prepare")
    L.append(f"START (unchanged H24A): {', '.join(P['start_cells'])}")
    for b in P["blocks"]:
        f = b["refit"]
        L.append(f"block {b['block']} ({b['source']}), PPO seed {b['seed']}; pairs {b['pairs']} (only the model differs)")
        L.append(f"  refit B: init {f['init']}, data {f['data']}, seed {f['seed']} (= {f['paired_with']}) -> {f['out']}; "
                 f"recalibrated on {f['calibration']} -> {f['recalibrated']}")
        for x in b["lanes"]:
            L.append(f"  lane {x['tag']} run {x['run']} seed {x['ppo_seed']}, {x['updates']} updates; {x['start']}; model {x['model']}")
            L.append(f"    cells: {', '.join(x['cells'])}")
        L.append(f"  fresh recordings checked absent from the pool: {', '.join(b['fresh_checked_absent'])}")
    for k, g in P["budget"].items():
        c = g["counts"]
        L.append(f"GPU {k}: {g['low_h']:.1f}-{g['high_h']:.1f} h ({c['record']} recordings, {c['refit']} refits, {c['retrain']} "
                 f"retrains, {c['lane']} lanes, {c['cell']} cells)")
    L.append("  rates (s per unit, low = T28 measured, high = T32 shared GPU): " + ", ".join(f"{k} {a}-{b}" for k, (a, b) in RATE.items())
             + "; GPU stages only; queue time and CPU stages not included")
    return "\n".join(L)


# ---------------------------------------------------------------- the checkpoint inventory (workstation files)
def _json(p):
    return json.loads(Path(p).read_text())


def input_paths(paths=None):
    """name -> path for every T34 input: the given ones, else the registered defaults."""
    return {k: str((paths or {}).get(k) or v[0]) for k, v in INPUTS.items()}


def c_record(b, paths):
    """(problems, record) for block b's Mixed model C_k and its four fresh recordings, each bound by sha256 to a recorded
    output of the archived launch b["launch"] (registered, never taken from the input path): stages record, refit,
    retrain and e3_after done (e3_after done = the Q1 + Q3 PPO gate passed), the launch (and T32's protocol folder)
    complete with no problems, refit from H24 on t16_norm by the registered seed with a uniform draw, a stop weight
    chosen, and every shared input byte-identical to the one that launch recorded."""
    f, r, k = Path(b["launch"]), f"{b['round']}M", b["block"]
    rel = dict(model=f"retrain/r{r}/run/t19u_wm.pt", option1=f"retrain/r{r}/run/option1.json", pilot=f"refit/r{r}/wm.pt.pilot.json")
    rec = dict(block=k, source=b["source"], launch=str(f), refit=r)
    try:
        man, comp = _json(f / "launch_manifest.json"), _json(f / "completion.json")
        st = {x: _json(f / "status" / f"{x}.json") for x in ("record", "refit", "retrain", "e3_after")}
        pilot, opt1 = _json(f / rel["pilot"]), _json(f / rel["option1"])
        log = {e["sha256"] for e in _json(f / "record" / "collection_log.json")["entries"]}
        top = _json(Path(b["top"]) / "completion.json") if b.get("top") else None
        got = {n: sha256(paths[n]) for n in [f"c{k}_model", f"c{k}_pilot"] + [f"c{k}_{x}" for x in KINDS] + list(SHARED)}
        arch = {x: sha256(f / v) for x, v in rel.items()}
    except (OSError, ValueError, KeyError, TypeError) as e:
        return [f"block {k} ({b['source']}): {e!r}"], rec
    p, inp = [], man.get("inputs", {})
    p += [f"stage {x} is {v.get('state')}" for x, v in st.items() if v.get("state") != "done"]
    outs = {x: v.get("outputs") or {} for x, v in st.items()}
    for x, stage in (("model", "retrain"), ("option1", "retrain"), ("pilot", "refit")):
        if outs[stage].get(rel[x]) != arch[x]:
            p.append(f"{rel[x]} ({arch[x][:12]}) is not the {stage} stage's recorded output")
    if got[f"c{k}_model"] != arch["model"] or got[f"c{k}_pilot"] != arch["pilot"]:
        p.append(f"input c{k}_model / c{k}_pilot are not the bytes of {f / rel['model']} / {f / rel['pilot']}")
    for x in KINDS:
        rr = f"record/r{b['round']}/{x}.npz"
        try:
            arch_x = sha256(f / rr)
        except OSError as e:
            p.append(f"{rr}: {e!r}")
            continue
        if got[f"c{k}_{x}"] != arch_x or arch_x not in log or outs["record"].get(rr) != arch_x:
            p.append(f"input c{k}_{x} is not {rr} as the record stage and collection_log.json recorded it")
    for c, what in ((comp, f / "completion.json"), (top, Path(b.get("top") or ".") / "completion.json")):
        if c is not None and not (c.get("complete") is True and c.get("problems") == []):
            p.append(f"{what} does not record a complete launch")
    for n in SHARED:
        if (inp.get(n) or {}).get("sha256") != got[n]:
            p.append(f"input {n} {got[n][:12]} is not the {str((inp.get(n) or {}).get('sha256'))[:12]} this launch recorded")
    want = dict(init_sha256=got["h24_model"], norm_sha256=got["t16_norm"], seed=b["refit_seed"], event_weight=None)
    p += [f"refit record {x} = {pilot.get(x)!r}, expected {w!r}" for x, w in want.items() if pilot.get(x) != w]
    seeds = (man.get("settings") or {}).get("refit_seeds")
    if seeds is not None and (len(seeds) < b["round"] or seeds[b["round"] - 1] != b["refit_seed"]):
        p.append(f"the launch's refit_seeds {seeds} do not give round {b['round']} seed {b['refit_seed']}")
    w = opt1.get("chosen_w")
    if not isinstance(w, (int, float)) or isinstance(w, bool):
        p.append(f"no stop weight chosen ({w!r}): the model was not recalibrated")
    rec.update(model_sha256=arch["model"], pilot_sha256=arch["pilot"], option1_sha256=arch["option1"], chosen_w=w,
               refit_seed=pilot.get("seed"), draws_sha256=pilot.get("draws_sha256"), fit={x: pilot.get(x) for x in FIT_KEYS},
               fresh={x: got[f"c{k}_{x}"] for x in KINDS}, launch_manifest_sha256=sha256(f / "launch_manifest.json"),
               status_sha256={x: sha256(f / "status" / f"{x}.json") for x in st})
    return [f"block {k} ({b['source']}): {x}" for x in p], rec


def t28_bound(blocks, verified=T28_VERIFY, want_sha=T28_VERIFY_SHA, root=None):
    """(problems, record): the T28 blocks' launch is the one T28's pinned verify.json verified (go2_t32_launch.t28_evidence:
    complete, verdict on its report, recipe M passed)."""
    runs = {str(Path(b["launch"]).resolve()) for b in blocks if b["source"].startswith("T28")}
    if not runs:
        return [], None
    if not Path(verified).is_file() or sha256(verified) != want_sha:
        return [f"T28 verify.json {verified} is missing or not {want_sha[:12]}"], None
    q, rec = t32.t28_evidence(verified, root or t32.T28_ROOT, "M")
    q = [f"T28 record: {x}" for x in q]
    if rec and runs != {str(Path(rec["run"]).resolve())}:
        q.append(f"T28 blocks' launch {sorted(runs)} is not the verified launch {rec['run']}")
    return q, rec


T16_FILES = dict(t16_prepare_manifest="prepare/data/manifest.json", t16_reset_states="prepare/data/reset_states.npz",
                 t16_start_data_json="prepare/data/start_data/start_data.json", t16_norm="prepare/data/go2_norm.npz")


def t16_record(paths):
    """(problems, record): T16's pool files and t16_norm are the T16 launch's recorded prepare outputs (status/prepare.json
    done; go2_t16_launch records manifest, reset bank, start data and, with a fresh normalizer, go2_norm.npz)."""
    f = Path(paths["t16_prepare_manifest"]).parents[2]
    try:
        st = _json(f / "status" / "prepare.json")
        got = {n: sha256(paths[n]) for n in T16_FILES}
    except (OSError, ValueError) as e:
        return [f"T16 launch {f}: {e!r}"], None
    p = [] if st.get("state") == "done" else [f"T16 launch {f}: stage prepare is {st.get('state')}"]
    outs = st.get("outputs") or {}
    p += [f"T16 launch {f}: input {n} ({got[n][:12]}) is not the recorded prepare output {rel}" for n, rel in T16_FILES.items()
          if outs.get(rel) != got[n] or os.path.abspath(paths[n]) != os.path.abspath(f / rel)]
    return p, dict(launch=str(f), prepare_status_sha256=sha256(f / "status" / "prepare.json"), files=got)


def inventory(paths=None, blocks=None, **t28kw):
    """(problems, records, digest) of everything T34 starts from: the six C models with their fresh recordings (c_record),
    the shared inputs (H24A, H24, t16_norm, T16's pool files, 913, 914, round 0, the asset trace) byte-identical to what
    every archived launch recorded, T16's pool files and t16_norm the T16 launch's recorded prepare outputs (t16_record),
    the T28 launch bound to its verifier record; six separate refits. H24 (a horizon-pilot output, no launcher record) and
    H24A (a PPO run) are bound by those launches' records and, for H24A, by T18's start-gate evidence at init. digest =
    sha256 of the records, shared hashes, T16 and T28 records; None when there is a problem."""
    paths = input_paths(paths)
    blocks = blocks or C_BLOCKS
    p, recs = [], []
    for b in blocks:
        q, r = c_record(b, paths)
        p += q
        recs.append(r)
    q, t28rec = t28_bound(blocks, **t28kw)
    p += q
    q, t16rec = t16_record(paths)
    p += q
    for key in ("model_sha256", "draws_sha256", "pilot_sha256"):
        vals = [r.get(key) for r in recs if r.get(key) is not None]
        if len(set(vals)) != len(vals):
            p.append(f"not separate refits: two blocks share {key}")
    fresh = [h for r in recs for h in (r.get("fresh") or {}).values()]
    if len(set(fresh)) != len(fresh):
        p.append("two fresh recordings are the same file")
    if len({(r["launch"], r.get("refit_seed")) for r in recs}) != len(recs):
        p.append("not separate refits: two blocks share a launch and refit seed")
    try:
        shared = {n: sha256(paths[n]) for n in SHARED}
    except OSError as e:
        return p + [f"shared input: {e!r}"], recs, None
    digest = hashlib.sha256(json.dumps(dict(records=recs, shared=shared, t28=t28rec, t16=t16rec), sort_keys=True).encode()).hexdigest()
    return p, recs, (None if p else digest)


# ---------------------------------------------------------------- the launcher
class T34Launch(t28.T28Launch):
    STAGES = STAGES
    TAG = "t34"
    PROTOCOL = "T34 old-data control: Frozen vs Old-data refit vs Mixed refit, H24A's optimizer restored (draft; not approved)"

    @staticmethod
    def tables():
        return dict(inputs=INPUTS, code=CODE, settings=dict(SETTINGS, bar=score.BAR), check=check_settings, approves=APPROVES)

    def blocks(self):
        return blocks_of(self.manifest["settings"])

    def rounds(self):
        return [b["round"] for b in self.blocks()]

    def block_of(self, r):
        return next(b for b in self.blocks() if r in (b["round"], b["A"], b["B"], b["C"]))

    def lanes(self):
        return [(i, b["seed"], b[x], b["B"], b["round"]) for i, b in enumerate(self.blocks()) for x in ("A", "C")]

    def arms(self):
        return tuple(b[a] for b in self.blocks() for a in ARMS)

    def seed(self, key, r):
        return self.block_of(r)["refit_seed"]

    def data(self, r=None):
        return self.out / "prepare" / "pool" / "data"

    def calibration(self, r):
        return Path(self.inp("calibration_914"))

    def models(self):
        m = {}
        for b in self.blocks():
            m.update({b["A"]: self.inp("h24_model"), b["B"]: str(self.round_model(b["round"])), b["C"]: self.inp(f"c{b['block']}_model")})
        return m

    def lane_q(self, arm):
        return self._q()

    def held_out(self):
        """Historical held-out recordings (T16's probes, 913, 914, round 0, T23's probes and calibrations, T24's traces)."""
        hp = [p["path"] for p in self.t16_manifest()["probes"]] + [self.inp(k) for k in ("probe_913", "calibration_914", "round0")]
        return list(dict.fromkeys(str(p) for p in hp + [self.inp(k) for k in t28.EXTRA_HELD]))

    def fresh(self, r=None):
        """Every recording of the six Mixed blocks (fitted by C or not): none may be in B's pool."""
        return [self.inp(f"c{b['block']}_{k}") for b in self.blocks() for k in KINDS]

    def e3(self, wm, out, rec=None, data=None):
        """T18's E3 suite without its fresh-probe parts (qnew, the batch's withheld episodes, start_new): B sees no fresh data."""
        PY, norm = self.py(), self.inp("t16_norm")
        q = [PY, f"{AN_REL}/go2_d2_qualify.py", "--wm", wm, "--norm", norm, "--round0", self.inp("round0"),
             "--r0-withheld", self.inp("r0_withheld")]
        stage = [x for i, p in enumerate(self.t16_manifest()["probes"]) for x in ("--descriptive", f"t16p{i}={p['path']}")]
        return [q + ["--probe", self.inp("probe_913"), "--out", out / "q913"],
                [PY, f"{AN_REL}/go2_d6_startup_check.py", "--wm", wm, "--norm", norm, "--probe", f"s2_913={self.inp('probe_913')}",
                 "--withheld", f"r0_withheld={self.inp('round0')}:{self.inp('r0_withheld')}", *stage, "--out", out / "startup",
                 "--reset-torque", "zero"],
                [PY, f"{AN_REL}/go2_t16_pilot_read.py", "--wm", f"E3={wm}", "--norm", norm, "--round0", self.inp("round0"),
                 "--r0-withheld", self.inp("r0_withheld"), "--out", out / "read"]]

    def commands(self):
        PY, S, o = self.py(), self.S, self.out
        start, sd, rs = self.inp("start_policy"), *self.bank()
        models = self.models()

        def refit(b):         # go2_t19_launch's refit command, B's pool and output
            r = b["round"]
            return [PY, f"{MB_REL}/go2_t16_horizon_pilot.py", "--data", self.data() / "segments", "--startup-segments",
                    self.data() / "startup.json", "--norm", self.inp("t16_norm"), "--init", self.inp("h24_model"),
                    "--output", o / "refit" / f"r{r}" / "wm.pt", "--forecast", S("refit_forecast"), "--eligible-forecast",
                    S("refit_eligible_forecast"), "--startup-forecast", S("refit_startup_forecast"), "--iterations",
                    S("refit_iterations"), "--num-mini-batches", "20", "--mini-batch-size", "2048", "--lr", S("refit_lr"),
                    "--seed", b["refit_seed"], "--device", "cuda:0"]

        def train(seed, arm):  # go2_t28_launch's train command
            return [PY, f"{MB_REL}/e1_train.py", "--wm-checkpoint", models[arm], "--penalty-weight", S("penalty_weight"),
                    "--reward-contract", "s2", "--asset-trace", self.inp("e16_asset"), "--start-data", sd,
                    "--init-policy-checkpoint", start, "--init-policy-optimizer", "--max-iterations", S("ppo_iterations"),
                    "--startup-resets", rs, "--startup-share", "{q}", "paper_warm", S("runs")[arm], "go2_flat", "--seed", seed]
        bl = self.blocks()
        cmds = {
            "import_check": [[PY, "-c", t18.t16.IMPORT_CHECK]],
            "preflight": [[PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", *TESTS]],
            "prepare": [[PY, f"{MB_REL}/go2_t34_pool.py", "--t16-manifest", self.inp("t16_prepare_manifest"),
                         *[x for p in self.held_out() for x in ("--held-out", p)], *[x for p in self.fresh() for x in ("--fresh", p)],
                         "--out", o / "prepare" / "pool"]],
            "refit": [refit(b) for b in bl],
            "draws": [[PY, f"{AN_REL}/go2_t28_draws.py", "--pool", self.data(), "--pilot", o / "refit" / f"r{b['round']}" / "wm.pt.pilot.json",
                       "--out", o / "draws" / f"r{b['round']}"] for b in bl],
            "retrain": [[PY, f"{AN_REL}/go2_stop_retrain.py", "--wm", o / "refit" / f"r{b['round']}" / "wm.pt", "--norm",
                         self.inp("t16_norm"), "--segments", self.data() / "segments", "--calibration", self.calibration(b["round"]),
                         "--out", o / "retrain" / f"r{b['round']}" / "run", "--device", "cuda:0", "--model-name", "t19u_wm.pt"]
                        for b in bl],
            "e3_after": [c for b in bl for c in self.e3(self.round_model(b["round"]), o / "e3_after" / f"r{b['round']}")],
            "train": [train(b["seed"], b[a]) for b in bl for a in ARMS],
            "match": [[PY, f"{AN_REL}/go2_d8_match.py", "--f8", f"{{{F}_run_args}}", "--u8", f"{{{U}_run_args}}",
                       "--expect", o / "match" / f"expect_{F}_{U}.json"] for _, _, F, U, _ in self.lanes()],
            "eval": [t18.d8.eval_cmd(PY, start if t == "START" else f"{{{t}_policy}}", e, 10, f, self.cell(t, f, e) / "episodes.csv",
                                     S("eval_envs"), S("eval_steps"))
                     for f in S("eval_frictions") for t in ("START",) + self.arms() for e in S("eval_seeds")],
            "report": [["(in-process)", "validate every cell, pool audit, bindings", o / "eval", "->", o / "report" / "report.json"]],
            "verdict": [[PY, f"{AN_REL}/go2_t34_score.py", "--report", o / "report" / "report.json", "--bar", o / "bar.json",
                         "--out", o / "verdict" / "verdict.json"]]}
        return {k: [[str(x) for x in c] for c in v] for k, v in cmds.items()}

    def budget(self):
        return {k: dict(counts=v, low_h=hours(v)[0], high_h=hours(v)[1]) for k, v in counts(self.manifest["settings"]).items()}

    def plan_text(self):
        a = self.manifest["approval"]
        L = [f"T34 {self.out}; HEAD {self.manifest['head'][:12]}; GPU stages "
             f"{'allowed (' + a['date'] + ' ' + a['time'] + ')' if a else 'NOT allowed (no T34 approval row)'}; bar.json "
             f"{self.manifest['bar_sha256'][:12]}"]
        for stage, cmds in self.commands().items():
            L.append(f"[{stage}] {dict(STAGES)[stage].upper()}")
            L += [f"  {' '.join(c)}" for c in cmds]
        L += [f"GPU {k}: {g['low_h']:.1f}-{g['high_h']:.1f} h {g['counts']}" for k, g in self.budget().items()]
        return "\n".join(L)

    # ------------------------------------------------------------ init: the inventory pinned with the approval
    @classmethod
    def init(cls, out, approval, paths, settings=None, *args, **kw):
        """T18's init; a GPU launch (approval given) also needs --inventory-sha256 equal to the inventory computed now."""
        s = dict(settings or {})
        if approval is not None:
            q, _, digest = inventory(paths)
            if q or digest is None or digest != s.get("inventory_sha256"):
                raise StageError("checkpoint inventory: " + ("; ".join(q) or f"digest {digest} is not --inventory-sha256 "
                                                              f"{s.get('inventory_sha256')}"))
        return super().init(out, approval, paths, s, *args, **kw)

    # ------------------------------------------------------------ old-data separation (B)
    def old_data_allowed(self):
        """(files, folders) B's refit, draw replay, recalibration and gate may read: T16's audited pool, B's own outputs,
        H24, t16_norm, 914, 913, round 0 and its withheld list, T16's stage probes. Nothing else."""
        files = {os.path.abspath(self.inp(k)) for k in OLD_INPUTS} | {os.path.abspath(x["path"]) for x in self.t16_manifest()["probes"]}
        dirs = [os.path.abspath(d) for d in (self.data(), *(self.out / s for s in B_STAGES))]
        return files, dirs

    def old_data_problems(self, stages=B_STAGES):
        """Every file argument of B's commands in `stages` against old_data_allowed; a fresh recording (by path or by
        sha256) or anything inside an archived Mixed launch folder is named. [] = B reads old data only."""
        files, dirs = self.old_data_allowed()
        fresh = {os.path.abspath(x) for x in self.fresh()}
        fresh_sha = {self.manifest["inputs"][f"c{b['block']}_{k}"]["sha256"] for b in self.blocks() for k in KINDS}
        launches = sorted({os.path.abspath(x) for b in C_BLOCKS for x in (b["launch"], b.get("top")) if x} |
                          {os.path.abspath(Path(self.inp(f"c{b['block']}_model")).parents[3]) for b in self.blocks()})
        inside = lambda x, d: x == d or x.startswith(d.rstrip(os.sep) + os.sep)
        p, cmds = [], self.commands()
        for st in stages:
            for cmd in cmds[st]:
                for tok in cmd[2:]:                      # cmd[0] = python, cmd[1] = the script
                    for x in (part for part in tok.split("=", 1)[-1].split(":") if os.sep in part):
                        x = os.path.abspath(x)
                        if x in fresh or any(inside(x, d) for d in launches):
                            p.append(f"{st}: {x} is fresh data or inside an archived Mixed launch")
                        elif x not in files and not any(inside(x, d) for d in dirs):
                            p.append(f"{st}: {x} is not an old-data input of arm B")
                        elif os.path.isfile(x) and x in files and sha256(x) in fresh_sha:
                            p.append(f"{st}: {x} has the bytes of a fresh recording")
        return sorted(set(p))

    def check_old_data(self, stage):
        p = self.old_data_problems((stage,))
        if p:
            raise StageError("arm B would read data other than old data: " + "; ".join(p))

    def recalibration_problems(self):
        """After the recalibration: each B option1.json names 914's bytes as its calibration and B's own refit as its
        model; no fresh calibration (sha256) anywhere in it."""
        cal, p = self.manifest["inputs"]["calibration_914"]["sha256"], []
        fresh = {self.manifest["inputs"][f"c{b['block']}_calibration"]["sha256"] for b in self.blocks()}
        for b in self.blocks():
            r = b["round"]
            o = json.loads((self.out / "retrain" / f"r{r}" / "run" / "option1.json").read_text())
            if o.get("calibration_sha256") != cal or o.get("calibration_sha256") in fresh:
                p.append(f"r{r}: recalibrated on {str(o.get('calibration_sha256'))[:12]}, not 914 ({cal[:12]})")
            if o.get("wm_sha256") != sha256(self.out / "refit" / f"r{r}" / "wm.pt"):
                p.append(f"r{r}: the recalibrated model is not B's own refit")
        return p

    # ------------------------------------------------------------ stages
    def stage_prepare(self):
        tm = self.t16_manifest()
        for tag, src in tm["sources"].items():
            if sha256(src["path"]) != src["sha256"]:
                raise StageError(f"T16 source {tag} changed: {src['path']}")
        q, recs, digest = inventory({k: v["path"] for k, v in self.manifest["inputs"].items()})
        pin, problems = self.S("inventory_sha256"), list(q)
        if pin is not None and digest != pin:
            problems.append(f"inventory digest {digest} is not the pinned {pin}")
        if pin is None and self.manifest["gpu_allowed"]:
            problems.append("a GPU launch without a pinned inventory digest")
        changed = [f"c{r['block']}_model" for r in recs if r.get("model_sha256") != self.manifest["inputs"][f"c{r['block']}_model"]["sha256"]]
        if changed:
            problems.append(f"{changed} changed since init")
        (self.out / "prepare" / "pool").parent.mkdir(parents=True, exist_ok=True)
        code, log = self.call("prepare", "pool", self.commands()["prepare"][0])
        aj = self.out / "prepare" / "pool" / "pool_audit.json"
        if not aj.is_file():
            raise StageError(f"the pool builder refused or wrote nothing (exit {code}; {log})")
        a = json.loads(aj.read_text())
        if not a["ok"] or a["fresh_rows_found"] or a["fresh_recordings"] != len(self.fresh()):
            problems.append(f"pool audit: ok {a['ok']}, fresh rows {a['fresh_rows_found']} in {a['fresh_recordings']} recordings "
                            f"({len(self.fresh())} expected): {a['problems']}")
        problems += t18.reproduction_problems(self.t16_data(), self.data())
        if (self.data() / "go2_norm.npz").exists():
            problems.append("the pool wrote a normalizer; T34 keeps T16's")
        problems += self.old_data_problems()
        bj = self.out / "prepare" / "bind.json"
        bj.write_text(json.dumps(dict(ok=not problems, problems=problems, inventory_sha256=digest, pinned=pin, records=recs,
                                      blocks={f"block{r['block']}": dict(source=r["source"], launch=r["launch"],
                                                                        model_sha256=r.get("model_sha256"), fit=r.get("fit"))
                                              for r in recs}), indent=1))
        if problems:
            raise StageError("; ".join(problems))
        return [aj, bj, self.data() / "manifest.json", self.data() / "split_check.json", log], \
            (f"B pool = T16's {len(tm['sources'])} sources, 0 rows of {len(self.fresh())} fresh recordings; {len(recs)} C models "
             f"bound (inventory {digest[:12]}); B's commands read old data only")

    def stage_refit(self):
        self.check_old_data("refit")
        outs, note = t19.T19Launch.stage_refit(self)
        bound = json.loads((self.out / "prepare" / "bind.json").read_text())["blocks"]
        for b in self.blocks():
            p = json.loads((self.out / "refit" / f"r{b['round']}" / "wm.pt.pilot.json").read_text())
            mine, theirs = {k: p.get(k) for k in FIT_KEYS}, bound[f"block{b['block']}"]["fit"]
            if mine != theirs:
                raise StageError(f"block {b['block']}: B's fit {mine} differs from C's {theirs}")
            if p.get("startup_segments_sha256") != sha256(self.data() / "startup.json"):
                raise StageError(f"block {b['block']}: B's fit did not read the audited pool's startup.json")
        return outs, note + "; every B fit equals its C fit in compute, code, init, normalizer and seed"

    def stage_draws(self):
        self.check_old_data("draws")
        outs, note = t28.T28Launch.stage_draws(self)
        tags = set(self.t16_manifest()["sources"])
        for r, d in json.loads((self.out / "draws" / "summary.json").read_text())["fits"].items():
            if set(d["by_source"]) != tags:
                raise StageError(f"{r}: draws from {sorted(d['by_source'])}, not T16's sources only")
        return outs, note + "; every draw from T16's sources"

    def stage_retrain(self):
        self.check_old_data("retrain")
        outs, note = t28.T28Launch.stage_retrain(self)
        p = self.recalibration_problems()
        if p:
            raise StageError("; ".join(p))
        return outs, note + "; every B recalibrated on 914 (sha256 in option1.json), from its own refit"

    def stage_e3_after(self):
        """Q1 + Q3 (the PPO gate) on 913 and round 0 for each B model; no fresh probe part; no e3_before (A is H24, whose
        E3 is T16's)."""
        self.check_old_data("e3_after")
        cmds, outs, got = self.commands()["e3_after"], [], {}
        names = ("q913", "startup", "read")
        for i, b in enumerate(self.blocks()):
            r, base = b["round"], self.out / "e3_after" / f"r{b['round']}"
            for j, name in enumerate(names):
                self.call("e3_after", f"r{r}_{name}", cmds[len(names) * i + j])
            files = [base / f for f in ("q913/d2_qualify.json", "startup/startup_check.json", "read/pilot_read.json")]
            missing = [str(x) for x in files if not x.is_file()]
            if missing:
                raise StageError(f"E3 wrote no {missing}")
            q = json.loads(files[0].read_text())["results"]["rules"]
            g = {k: bool(q[k]["pass"]) for k in ("Q1", "Q1b", "Q2", "Q3")}
            g["Q4"] = bool(json.loads(files[1].read_text())["q4_pass"])
            wm = self.round_model(r)
            (base / "e3.json").write_text(json.dumps(dict(wm=str(wm), wm_sha256=sha256(wm), probe_913=g), indent=1))
            outs += files + [base / "e3.json"]
            got[f"r{r}"] = g
        gate = self.S("ppo_gate")
        p = self.out / "e3_after" / "gate.json"
        bad = {r: {k: g[k] for k in gate} for r, g in got.items() if not all(g[k] for k in gate)}
        p.write_text(json.dumps(dict(ok=not bad, gate=gate, after=got), indent=1))
        if bad:
            raise StageGate(f"an old-data model fails the PPO gate in rounds {bad} (reported {got}): T34 stops (no retuning)")
        return outs + [p], f"gate {'+'.join(gate)} passed for every B model ({len(got)})"

    def stage_match(self):
        """Per lane pair (A vs B, C vs B) from run_args.json (go2_d8_match): same clean HEAD and rsl_rl_rwm revision, the
        same seed, task, mode, start policy, reset bank and share, updates and penalty weight; every other key equal
        except the run identity and the world model; each world model the expected bytes."""
        outs, models = [], self.models()
        want = {a: self.manifest["inputs"]["h24_model"]["sha256"] for b in self.blocks() for a in (b["A"],)}
        want.update({b["C"]: self.manifest["inputs"][f"c{b['block']}_model"]["sha256"] for b in self.blocks()})
        bad = [f"{t}: {models[t]} is not the bound model {h[:12]}" for t, h in want.items() if sha256(models[t]) != h]
        if bad:
            raise StageError("; ".join(bad))
        for cmd, (_, seed, F, U, r) in zip(self.commands()["match"], self.lanes()):
            tr = {a: json.loads((self.out / "train" / f"{a}.json").read_text()) for a in (F, U)}
            expect = dict(head=self.manifest["head"], seed=seed, task="go2_flat", mode="paper_warm",
                          init_policy_sha256=self.manifest["inputs"]["start_policy"]["sha256"],
                          startup_resets_sha256=sha256(self.bank()[1]), startup_reset_share=self._q(),
                          max_iterations=self.S("ppo_iterations"), penalty_weight=self.S("penalty_weight"),
                          wm_f8_sha256=want[F], wm_u8_sha256=sha256(self.round_model(r)),
                          rsl_rl_commit=self.manifest["rsl_rl_rwm"]["head"])
            ej = self.out / "match" / f"expect_{F}_{U}.json"
            ej.write_text(json.dumps(expect, indent=1))
            ra = {f"{{{a}_run_args}}": str(Path(tr[a]["run_dir"]) / "run_args.json") for a in (F, U)}
            self.call("match", f"pair_{F}_{U}", [ra.get(x, x) for x in cmd])
            log = self.out / "match" / f"pair_{F}_{U}.log"
            if "MATCH: True" not in log.read_text():
                raise StageError(f"{F} vs {U}: the lanes differ beyond the world model and the run identity ({log})")
            outs += [ej, log]
        pen, bad = {}, []
        for a in self.arms():                    # every lane trains with weight -1.0: it must have paid the penalty
            q, pen[a] = realized_penalty(self.history(a), self.S("penalty_weight"), self.S("ppo_iterations"))
            bad += [f"{a}: {x}" for x in q]
        j = self.out / "match" / "penalty.json"
        j.write_text(json.dumps(dict(ok=not bad, problems=bad, weight=self.S("penalty_weight"), realized_penalty=pen), indent=1))
        if bad:
            raise StageError("realized penalty: " + "; ".join(bad))
        return outs + [j], (f"{len(outs) // 2} pairs (A vs B, C vs B) differ only in the world model and the run identity; "
                            f"all {len(pen)} lanes paid penalty {self.S('penalty_weight'):g}")

    def history(self, arm):
        """The lane's wandb history rows (the offline run its training log names; go2_t29_launch.T29Confirm.history)."""
        text = t32.ANSI.sub("", (self.out / "train" / f"{arm}.log").read_text(errors="replace"))
        runs = sorted(set(t32.WANDB_SYNC.findall(text)))
        if len(runs) != 1:
            raise StageError(f"{arm}: the log names {len(runs)} wandb offline runs, expected 1")
        return wandb_rows(runs[0] if Path(runs[0]).is_absolute() else self.root / runs[0])

    def _old_data_ok(self):
        try:
            return not self.old_data_problems() and not self.recalibration_problems()
        except (OSError, ValueError, KeyError):
            return False

    def pipeline_checks(self):
        ok = lambda p, k="ok": t18._file_ok(p, lambda x: json.loads(x)[k])
        o = self.out
        return dict(pool_audit=ok(o / "prepare" / "pool" / "pool_audit.json"), bind=ok(o / "prepare" / "bind.json"),
                    inventory_pinned=self.S("inventory_sha256") is not None and t18._file_ok(
                        o / "prepare" / "bind.json", lambda x: json.loads(x)["inventory_sha256"] == self.S("inventory_sha256")),
                    draws_t16_only=ok(o / "draws" / "summary.json"), e3_gate=ok(o / "e3_after" / "gate.json"),
                    old_data_only=self._old_data_ok(),
                    realized_penalty=ok(o / "match" / "penalty.json"),
                    run_args_match=all(t18._file_ok(o / "match" / f"pair_{F}_{U}.log", lambda x: "MATCH: True" in x)
                                       for _, _, F, U, _ in self.lanes()))

    def stage_report(self):
        t0 = time.time()
        if sha256(self.inp("start_policy")) != self.manifest["inputs"]["start_policy"]["sha256"]:
            raise StageError("the start policy changed since init")
        want = {t: h for t, (_, h) in self.policies().items()}
        pooled, cells = t23.validated_cells(self, want)
        if len(cells) != cells_of(self.manifest["settings"]):
            raise StageError(f"{len(cells)} validated cells, {cells_of(self.manifest['settings'])} planned")
        trains = {a: json.loads((self.out / "train" / f"{a}.json").read_text()) for a in self.arms()}
        bind = json.loads((self.out / "prepare" / "bind.json").read_text())
        rep = dict(label="T34 old-data control: Frozen vs Old-data refit vs Mixed refit", policies=pooled, validated_cells=cells,
                   validation_s=time.time() - t0, blocks=[{k: b[k] for k in ("block", "seed", "A", "B", "C", "round")} for b in self.blocks()],
                   inventory_sha256=bind["inventory_sha256"], bound=bind["blocks"],
                   pool_audit={k: v for k, v in json.loads((self.out / "prepare" / "pool" / "pool_audit.json").read_text()).items()
                               if k != "groups"},
                   old_data_problems=self.old_data_problems(), recalibration_problems=self.recalibration_problems(),
                   draws=json.loads((self.out / "draws" / "summary.json").read_text())["fits"],
                   stop_settings=json.loads((self.out / "retrain" / "stop_settings.json").read_text()),
                   e3_after=json.loads((self.out / "e3_after" / "gate.json").read_text()),
                   realized_penalty=json.loads((self.out / "match" / "penalty.json").read_text()),
                   train={a: dict(policy_sha256=t["policy_sha256"], optimizer=t.get("optimizer"), wall_s=t["wall_s"],
                                  realized_startup_share=t["realized_startup_share"], world_model=t["world_model"]) for a, t in trains.items()},
                   eval_cell_wall_s=json.loads((self.out / "eval" / "cells.json").read_text())["wall_s"],
                   rule_sha256=self.S("rule_sha256"), verdicts=t18.verdicts(self))
        p = self.out / "report" / "report.json"
        p.write_text(json.dumps(rep, indent=1, default=float))
        v = rep["verdicts"]
        p.with_suffix(".txt").write_text(f"{rep['label']}\nPIPELINE: {v['pipeline']}\nSTART GATE: {v['start_gate']} "
                                         f"({v['start_gate_detail']})\ninventory {rep['inventory_sha256']}; {len(cells)} validated cells\n")
        if v["pipeline"] != "PASS":
            raise StageError(f"pipeline {v['pipeline']}: no verdict on this report")
        return [p, p.with_suffix(".txt")], f"pipeline {v['pipeline']}; start gate {v['start_gate']}; {len(cells)} cells"

    def stage_verdict(self):
        if score.rule_sha256() != self.S("rule_sha256"):
            raise StageError(f"the scorer's rule {score.rule_sha256()[:12]} is not the launch's {self.S('rule_sha256')[:12]}")
        outs, note = t28.T28Launch.stage_verdict(self)
        if note == "OUTCOME: PARTIAL, DESCRIPTIVE ONLY":
            raise StageError("the scorer found incomplete blocks: PARTIAL, DESCRIPTIVE ONLY, no verdict (no replacement)")
        return outs, note


def completion_problems(L):
    """Every stage done with unchanged outputs, the validated report (pipeline PASS, every planned cell), a verdict on that
    report under the pinned bar and rule. Writes completion.json; [] = complete."""
    problems = [f"stage {n} is {(L.status(n) or {}).get('state', 'not run')}" for n, _ in L.STAGES
                if (L.status(n) or {}).get("state") != "done"]
    problems += [f"stage {n}: outputs changed since it finished" for n, _ in L.STAGES
                 if (L.status(n) or {}).get("state") == "done" and not L.outputs_ok(L.status(n))]
    out = None
    try:
        rep = json.loads((L.out / "report" / "report.json").read_text())
        v = json.loads((L.out / "verdict" / "verdict.json").read_text())
        out = v["outcome"]
        if rep["verdicts"]["pipeline"] != "PASS" or len(rep["validated_cells"]) != cells_of(L.manifest["settings"]):
            problems.append(f"report: pipeline {rep['verdicts']['pipeline']}, {len(rep['validated_cells'])} cells")
        if out not in score.OUTCOMES or v.get("rule_sha256") != L.S("rule_sha256") or \
                v.get("report_sha256") != sha256(L.out / "report" / "report.json"):
            problems.append(f"verdict {out}: not a T34 outcome under the pinned rule on this report")
    except (OSError, ValueError, KeyError, TypeError) as e:
        problems.append(f"no readable report or verdict ({e!r})")
    (L.out / "completion.json").write_text(json.dumps(dict(complete=not problems, problems=problems, outcome=out), indent=1))
    return problems


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dry-run")
    d.add_argument("--out", type=Path, default=None)
    v = sub.add_parser("validate")
    v.add_argument("--out", type=Path, default=None)
    for name in INPUTS:
        v.add_argument(f"--{name.replace('_', '-')}", default=None)
    i = sub.add_parser("init")
    i.add_argument("out", type=Path)
    i.add_argument("--approval-log", required=True, help=f"copy of decisions-log.ai.md with one '{APPROVES}' row, or 'none'")
    for k in ("approval_date", "approval_time", "rule_record", "start_gate_record", "start_gate_evidence", "rsl_root",
              "inventory_sha256"):
        i.add_argument(f"--{k.replace('_', '-')}", default=None)
    for name in INPUTS:
        i.add_argument(f"--{name.replace('_', '-')}", default=None)
    for name in ("plan", "status"):
        sub.add_parser(name).add_argument("out", type=Path)
    r = sub.add_parser("run")
    r.add_argument("out", type=Path)
    r.add_argument("--until", default=None, choices=[s for s, _ in STAGES])
    r.add_argument("--retry", default=None, choices=[s for s, _ in STAGES] + ["oom"])
    a = p.parse_args(argv)
    try:
        if a.cmd == "dry-run":
            out = a.out or Path(tempfile.mkdtemp(prefix="t34_dry_"))
            P = plan(None, out)
            out.mkdir(parents=True, exist_ok=True)
            for name in ("plan.json", "plan.txt"):
                if (out / name).exists():
                    raise StageError(f"{out / name} exists")
            (out / "plan.json").write_text(json.dumps(P, indent=1))
            (out / "plan.txt").write_text(plan_text(P) + "\n")
            print(plan_text(P))
            return 0
        if a.cmd == "validate":
            if a.out and a.out.exists():
                raise StageError(f"{a.out} exists")
            q, recs, digest = inventory({k: getattr(a, k) for k in INPUTS})
            print(json.dumps(recs, indent=1))
            if a.out:
                a.out.mkdir(parents=True)
                (a.out / "inventory.json").write_text(json.dumps(dict(ok=not q, problems=q, records=recs, digest=digest), indent=1))
            print("".join(f"[t34] PROBLEM {x}\n" for x in q) + (f"T34 INVENTORY sha256 {digest}" if not q else "[t34] INVENTORY REFUSED"))
            return 0 if not q else 2
        if a.cmd == "init":
            appr = None if a.approval_log == "none" else dict(log=a.approval_log, date=a.approval_date, time=a.approval_time)
            man = T34Launch.init(a.out, appr, {k: getattr(a, k) for k in INPUTS}, dict(inventory_sha256=a.inventory_sha256),
                                 a.rule_record, a.start_gate_record, rsl_root=a.rsl_root, start_gate_evidence_dir=a.start_gate_evidence)
            print(f"[t34] launch folder {a.out}; HEAD {man['head']}; GPU stages {'allowed' if man['gpu_allowed'] else 'NOT allowed'}; "
                  f"bar {man['bar_sha256'][:12]}")
            return 0
        L = T34Launch(a.out)
        if L.manifest is None:
            raise StageError(f"{a.out} has no launch_manifest.json (run init first)")
        if a.cmd in ("plan", "status"):
            print(L.plan_text() if a.cmd == "plan" else L.table())
            return 0
        res = L.run(until=a.until, retry=L.oom_stage() if a.retry == "oom" else a.retry)
        print(L.table())
        problems = completion_problems(L)
        print(f"[t34] {res}; " + ("COMPLETE" if not problems else "NOT COMPLETE: " + "; ".join(problems)))
        return 0 if res == "complete" else 3 if res.startswith("gate_failed:") else 4 if res == "stopped" else 1
    except (StageError, score.BarInvalid) as e:
        print(f"[t34] ERROR: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
