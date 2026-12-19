#!/usr/bin/env python3
"""T34 online-adaptation causal control: does fresh data add value beyond extra world-model optimization? DRAFT 19 Dec
2026, design under review; no "T34 launch approved" row exists, so every GPU stage refuses (go2_t18_launch.run).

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
Verdict: analysis/go2_t34_score.py (T28's arm rule for B and C; C vs B with B as the #19 reference).
Stages: import_check, preflight, prepare (CPU: B pool + audit, bind the six C models and their refit records), refit,
draws (CPU: B's draws replayed, T16 sources only), retrain (914), e3_after (gate), train, match (A vs B, C vs B: only the
model differs), eval, report, verdict. No recording stage: T34 collects nothing.

Subcommands:
  dry-run [--out DIR]   pure plan (no file read): blocks, lanes, run IDs, seeds, refits, cells, counts and GPU estimate at
                        the measured T28 / T32 rates; writes plan.json + plan.txt; exit 0
  init OUT --approval-log none|LOG [--approval-date D --approval-time T --rule-record R --start-gate-record G
           --start-gate-evidence DIR] [--<input> PATH ...]       (T19's init: inputs hashed, clean tree, run IDs free)
  plan / status OUT;  run OUT [--until STAGE] [--retry STAGE|oom]   (exit 0 complete, 1 error, 2 refused, 3 gate, 4 stopped)
Without an approval only CPU stages run: `run OUT --until prepare` is the CPU check of the pool and the six bindings.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile

MB = Path(__file__).resolve().parent
for p in (str(MB), str(MB / "analysis")):
    if p not in sys.path:
        sys.path.insert(0, p)

import go2_t32_launch as t32  # noqa: E402  (stdlib only at import, no torch)
from go2_t32_launch import t18, t19, t28  # noqa: E402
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
# 300 + 10 r + k). B_k reuses it on purpose: the same seed handling as C_k's refit.
T28_RUN = "/workspace/wt/t28/logs/p2/t28_retention_1215_1733"
T32_R1 = "/workspace/wt/t32/logs/p2/t32_repeated_1218_1531/r1"
C_BLOCKS = [dict(block=k, source=f"T28 block {k} (PPO {8000 + k})", launch=T28_RUN, round=k, refit_seed=54 + k) for k in (1, 2, 3)] + \
           [dict(block=3 + k, source=f"T32 round 1 block {k} (PPO {9100 + k})", launch=T32_R1, round=k, refit_seed=310 + k) for k in (1, 2, 3)]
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
                ppo_seeds=[9400 + b["block"] for b in C_BLOCKS], eval_seeds=[94, 95], run_base=6501)          # 6501-6518; 6401-6412 are T29's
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
    if len(bl) < s["bar"]["t19"]["min_pairs"] or len(set(nums)) != len(nums) or not set(nums) <= set(ARCHIVED_REFIT_SEEDS):
        raise StageError(f"blocks: at least {s['bar']['t19']['min_pairs']} distinct archived Mixed blocks from "
                         f"{sorted(ARCHIVED_REFIT_SEEDS)}: {nums}")
    bad = {b["block"]: b["refit_seed"] for b in bl if b["refit_seed"] != ARCHIVED_REFIT_SEEDS[b["block"]]}
    if bad:
        raise StageError(f"refit seeds must be the paired Mixed refit's ({ARCHIVED_REFIT_SEEDS}): {bad}")
    if len(ppo) != len(bl) or len(set(ppo)) != len(ppo) or set(ppo) & RESERVED_PPO_SEEDS:
        raise StageError(f"PPO seeds: one distinct new seed per block, not {sorted(RESERVED_PPO_SEEDS)}: {ppo}")
    ev = s["eval_seeds"]
    if len(ev) < 2 or len(ev) % 2 or len(set(ev)) != len(ev) or set(ev) & (RESERVED_SEEDS | EVAL_USED):
        raise StageError(f"evaluation seeds: pairs of distinct new seeds (not {sorted(EVAL_USED)} or a recording seed): {ev}")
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
    """Units per GPU stage: T34 alone, and the variants that share lanes and cells with T29 (same six models, seeds s_k
    and evaluation seeds, one launch and HEAD) or add the frozen penalty-OFF factorial cell."""
    n, fe = len(s["blocks"]), len(s["eval_frictions"]) * len(s["eval_seeds"])
    alone = dict(record=0, refit=n, retrain=n, lane=3 * n, cell=(1 + 3 * n) * fe)
    shared = dict(alone, lane=2 * n, cell=2 * n * fe)          # C_k = T29's ON_k, START = T29's START cells
    factorial = dict(record=0, refit=0, retrain=0, lane=n, cell=n * fe)   # + frozen OFF_k (A_k is frozen ON)
    return dict(alone=alone, shared_with_t29=shared, factorial_add_on=factorial)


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
    return dict(protocol="T34 old-data control (draft 19 Dec 2026, under review)", out=str(out), settings=s, runs=s["runs"],
                start_cells=cell("START"), blocks=blocks, pool=str(out / "prepare" / "pool"), budget=budget,
                cells=cells_of(s), not_in_t34=list(NOT_IN_T34))


def plan_text(P):
    s = P["settings"]
    L = [f"T34 plan ({P['protocol']}); out {P['out']}", "settings:"]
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

    # ------------------------------------------------------------ CPU stages implemented; the rest refuse until review
    def bind_problems(self):
        """Each C model: its refit record says T28's recipe from H24 with t16_norm, the settings' fit compute and the
        block's refit seed, uniform draw; the archived launch recorded these model bytes and completed; every fresh input
        is a recording that launch logged."""
        h24, norm = (self.manifest["inputs"][k]["sha256"] for k in ("h24_model", "t16_norm"))
        want = dict(init_sha256=h24, norm_sha256=norm, forecast=self.S("refit_forecast"), iterations=self.S("refit_iterations"),
                    lr=self.S("refit_lr"), event_weight=None)
        out, problems = {}, []
        for b in self.blocks():
            c = f"c{b['block']}"
            pilot, model = json.loads(Path(self.inp(f"{c}_pilot")).read_text()), Path(self.inp(f"{c}_model"))
            got = {k: pilot.get(k) for k in want}
            if got != want or pilot.get("seed") != b["refit_seed"]:
                problems.append(f"block {b['block']}: refit record {got}, seed {pilot.get('seed')} != {want}, seed {b['refit_seed']}")
            launch = model.parents[3]
            rel = str(model.relative_to(launch))
            st = json.loads((launch / "status" / "retrain.json").read_text())
            comp = json.loads((launch / "completion.json").read_text())
            if st.get("state") != "done" or st["outputs"].get(rel) != self.manifest["inputs"][f"{c}_model"]["sha256"]:
                problems.append(f"block {b['block']}: {launch} did not record these model bytes at {rel}")
            if not comp.get("complete"):
                problems.append(f"block {b['block']}: {launch} is not complete")
            logged = {e["sha256"] for e in json.loads((launch / "record" / "collection_log.json").read_text())["entries"]}
            missing = [k for k in KINDS if self.manifest["inputs"][f"{c}_{k}"]["sha256"] not in logged]
            if missing:
                problems.append(f"block {b['block']}: {missing} are not recordings {launch} logged")
            out[f"block{b['block']}"] = dict(source=b["source"], launch=str(launch), model_sha256=self.manifest["inputs"][f"{c}_model"]["sha256"],
                                            fit={k: pilot.get(k) for k in FIT_KEYS})
        return out, problems

    def stage_prepare(self):
        tm = self.t16_manifest()
        for tag, src in tm["sources"].items():
            if sha256(src["path"]) != src["sha256"]:
                raise StageError(f"T16 source {tag} changed: {src['path']}")
        bound, problems = self.bind_problems()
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
        bj = self.out / "prepare" / "bind.json"
        bj.write_text(json.dumps(dict(ok=not problems, problems=problems, blocks=bound), indent=1))
        if problems:
            raise StageError("; ".join(problems))
        return [aj, bj, self.data() / "manifest.json", self.data() / "split_check.json", log], \
            f"B pool = T16's {len(tm['sources'])} sources, 0 rows of {len(self.fresh())} fresh recordings; {len(bound)} C models bound"

    def stage_refit(self):
        outs, note = t19.T19Launch.stage_refit(self)
        bound = json.loads((self.out / "prepare" / "bind.json").read_text())["blocks"]
        for b in self.blocks():
            p = json.loads((self.out / "refit" / f"r{b['round']}" / "wm.pt.pilot.json").read_text())
            mine, theirs = {k: p.get(k) for k in FIT_KEYS}, bound[f"block{b['block']}"]["fit"]
            if mine != theirs:
                raise StageError(f"block {b['block']}: B's fit {mine} differs from C's {theirs}")
        return outs, note + "; every B fit equals its C fit in compute, code, init, normalizer and seed"

    def stage_draws(self):
        outs, note = t28.T28Launch.stage_draws(self)
        tags = set(self.t16_manifest()["sources"])
        for r, d in json.loads((self.out / "draws" / "summary.json").read_text())["fits"].items():
            if set(d["by_source"]) != tags:
                raise StageError(f"{r}: draws from {sorted(d['by_source'])}, not T16's sources only")
        return outs, note + "; every draw from T16's sources"

    def _not_ready(self, stage):
        raise StageError(f"T34 {stage}: not implemented before the design review (no T34 launch approved row)")

    def stage_e3_after(self):
        self._not_ready("e3_after")

    def stage_match(self):
        self._not_ready("match")

    def stage_report(self):
        self._not_ready("report")

    def pipeline_checks(self):
        ok = lambda p, k="ok": t18._file_ok(p, lambda x: json.loads(x)[k])
        return dict(pool_audit=ok(self.out / "prepare" / "pool" / "pool_audit.json"), bind=ok(self.out / "prepare" / "bind.json"),
                    run_args_match=all(t18._file_ok(self.out / "match" / f"pair_{F}_{U}.log", lambda x: "MATCH: True" in x)
                                       for _, _, F, U, _ in self.lanes()))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dry-run")
    d.add_argument("--out", type=Path, default=None)
    i = sub.add_parser("init")
    i.add_argument("out", type=Path)
    i.add_argument("--approval-log", required=True, help=f"copy of decisions-log.ai.md with one '{APPROVES}' row, or 'none'")
    for k in ("approval_date", "approval_time", "rule_record", "start_gate_record", "start_gate_evidence", "rsl_root"):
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
        if a.cmd == "init":
            appr = None if a.approval_log == "none" else dict(log=a.approval_log, date=a.approval_date, time=a.approval_time)
            man = T34Launch.init(a.out, appr, {k: getattr(a, k) for k in INPUTS}, None, a.rule_record, a.start_gate_record,
                                 rsl_root=a.rsl_root, start_gate_evidence_dir=a.start_gate_evidence)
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
        print(f"[t34] {res}")
        return 0 if res == "complete" else 3 if res.startswith("gate_failed:") else 4 if res == "stopped" else 1
    except (StageError, score.BarInvalid) as e:
        print(f"[t34] ERROR: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
