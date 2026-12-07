#!/usr/bin/env python3
"""T19 (#19) staged launcher: the replicated Go2 online comparison. Draft 6 Dec 2026; nothing has run.

From the unchanged start H24A (START, c9602925006d): F = PPO in the frozen H24 model; U = PPO in H24 refit on a fresh
H24A x0.30 collection, then the option-1 stop-layer recalibration (the #18 recipe). At least 3 new paired PPO seeds:
F_k and U_k share PPO seed k; START is evaluated once on the same evaluation seeds. Every arm at x0.30 and nominal.
The verdict follows the frozen bar (bar.json, analysis/go2_t19_score.py), written and hashed at init.
go2_t18_launch.T18Launch (and through it the D8 / T16 machinery) with T19's rounds and pairs; T18's stages are reused
where a round or a pair is the only difference. Subcommands as go2_t18_launch.py (init / plan / run / status / verdict).
Design (C): "per_pair" = each pair k has its own round k (collection, refit, recalibration; independent replicates of
the whole update); "shared" = one round, every U_k uses the same updated model (cheaper; replicates PPO only).
Per round r: probe (never fitted), fitting batch and calibration (stop-layer recalibration only; never fitted, never a
probe), all recorded with the start policy at x0.30 on new seeds. Every probe and calibration of every round (and
T16's probes, 913, 914 and round 0) is checked absent from every round's training data.
Stages: import_check, preflight, record (+ collection log), prepare (per round; split + leak coverage; T16 part
reproduced), e3_before, refit, retrain, e3_after (Q1 + Q3 gate per round), train (per pair F then U), match (per pair),
eval (START + every arm x frictions x seeds), report (every cell validated: go2_t18_launch.validated_cells), verdict
(go2_t19_score.py on the report and the frozen bar).
GPU memory: 20 GiB free before the refit, the stop retraining and PPO (t18.DATASET_MB), 8 GiB before recordings and
evaluation cells. A CUDA out-of-memory is a stage error that says so; `run --retry oom` (the launch script's default)
retries a stage that stopped on one, and only that: any other error, or a stage left running, needs --retry <stage>.
A retried stage restarts from its beginning, except PPO: finished lanes are kept, a run folder without a checkpoint is
renamed .partial, and one with a saved policy stops the stage.
Named gated stops (StageGate; exit 3): CALIBRATION_DEGENERATE (a calibration recording with no complete fall or no
complete surviving episode: option 1's selection is undefined; checked at record and again before the stop retraining),
NO_STOP_WEIGHT (no stop-layer weight meets false stops <= 0.10), the PPO gate after the update.
Final completion (exit 0) needs every stage done, the validated report (PIPELINE PASS, START GATE MET, every cell), the
scorer's outputs on that report and the frozen bar, and the start-gate evidence unchanged (hashes = the registered
confirmation files): completion_problems, written to completion.json. Otherwise run exits non-zero (1 error or not
complete, 3 gated stop, 4 stopped by --until).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

MB = Path(__file__).resolve().parent
for p in (str(MB), str(MB / "analysis")):
    if p not in sys.path:
        sys.path.insert(0, p)

import go2_t18_launch as t18  # noqa: E402
from go2_d8_launch import AN_REL, DATED, MB_REL, RSL_REL, TASK, StageError, StageGate, sha256  # noqa: E402
import go2_t19_score as score  # noqa: E402

STAGES = t18.STAGES + (("verdict", "cpu"),)
CODE = t18.CODE + [f"{MB_REL}/go2_t19_launch.py", f"{AN_REL}/go2_t19_score.py"]
TESTS = [f"{AN_REL}/tests/{t}" for t in ("test_go2_t19_launch.py", "test_go2_t19_score.py")] + t18.TESTS
INPUTS = t18.INPUTS
APPROVES = "T19 replication approved"
SETTINGS = {k: v for k, v in t18.SETTINGS.items() if k not in ("probe_seed", "batch_seed", "refit_seed", "runs", "ppo_seed")}
SETTINGS.update(
    design="per_pair", ppo_seeds=[1001, 1002, 1003], run_base=5031, probe_seeds=[918, 919, 920],
    batch_seeds=[106, 107, 108], calibration_seeds=[921, 922, 923], probe_steps=5000, batch_steps=5000,
    calibration_steps=5000, calibration="fresh", refit_seeds=[2, 3, 4], eval_seeds=[50, 51])
CHOICE = {"design", "ppo_seeds", "probe_seeds", "batch_seeds", "calibration_seeds", "probe_steps", "batch_steps",
          "calibration_steps", "calibration", "refit_seeds", "refit_iterations", "refit_lr", "ppo_gate", "start_bank",
          "ppo_iterations", "eval_seeds", "eval_frictions", "run_base"}
RESERVED_SEEDS = t18.RESERVED_SEEDS | {48, 49, 917, 105}       # T18's evaluation and recording seeds
RESERVED_PPO_SEEDS = {1000}                                     # every Go2 PPO run so far (pilot included)
RESERVED_RUNS = t18.RESERVED_RUNS | {5021, 5022}
KINDS = ("probe", "batch", "calibration")
# shortcut: measured #18 rates on the shared GPU (6 Dec night): record 681 s per 640 k env steps, refit 1,733 s, PPO
# 2,200 s per lane, eval 559 s per cell; retrain assumed <= 5 min. Not rescaled when a (C) value changes.
RATE = dict(record_per_env_step=681 / 640_000, refit=1733, retrain=300, lane=2200, cell=559)


def rounds_of(s):
    return 1 if s["design"] == "shared" else len(s["ppo_seeds"])


def lanes(s):
    """[(pair index, PPO seed, F tag, U tag, round)]: pair k trains F_k and U_k with seed k; U_k uses round k's model
    (per_pair) or round 1's (shared)."""
    return [(i, seed, f"F{seed}", f"U{seed}", 1 if s["design"] == "shared" else i + 1) for i, seed in enumerate(s["ppo_seeds"])]


def runs_of(s):
    return {tag: s["run_base"] + 2 * i + j for i, _, F, U, _ in lanes(s) for j, tag in enumerate((F, U))}


def check_settings(s, root="."):
    try:
        score.check_bar(s["bar"])
    except score.BarInvalid as e:
        raise StageError(f"bar: {e}") from e
    if s["design"] not in ("per_pair", "shared"):
        raise StageError("design must be per_pair or shared")
    ppo = s["ppo_seeds"]
    if len(ppo) < 3 or len(set(ppo)) != len(ppo) or set(ppo) & RESERVED_PPO_SEEDS:
        raise StageError(f"PPO seeds: at least 3 distinct new seeds, not {sorted(RESERVED_PPO_SEEDS)}: {ppo}")
    R = rounds_of(s)
    rec = []
    for k in ("probe_seeds", "batch_seeds", "calibration_seeds", "refit_seeds"):
        if len(s[k]) < R:
            raise StageError(f"{k}: {R} needed, {len(s[k])} given")
    for k in ("probe_seeds", "batch_seeds") + (("calibration_seeds",) if s["calibration"] == "fresh" else ()):
        rec += s[k][:R]
    if s["calibration"] not in ("fresh", "914"):
        raise StageError("calibration must be fresh (a new recording per round) or 914")
    if len(set(rec)) != len(rec) or set(rec) & RESERVED_SEEDS:
        raise StageError(f"recording seeds must be distinct and new: {rec} (registered {sorted(RESERVED_SEEDS)})")
    ev = s["eval_seeds"]
    if len(ev) < 2 or len(set(ev)) != len(ev) or set(ev) & (RESERVED_SEEDS | set(rec)) or set(ev) & set(range(42, 50)):
        raise StageError(f"evaluation seeds must be distinct and new (42-49 are used): {ev}")
    if sorted(s["eval_frictions"]) != sorted([s["friction"], 1.0]):
        raise StageError(f"every arm is evaluated at x{s['friction']} and nominal: eval frictions {s['eval_frictions']}")
    if s["start_bank"] not in ("t16", "pooled"):
        raise StageError("start bank must be t16 (the H24A recipe) or pooled")
    if not set(s["ppo_gate"]) <= set(t18.t16.GATES):
        raise StageError(f"PPO gate must be a subset of {t18.t16.GATES}")
    runs = runs_of(s)
    if set(runs.values()) & RESERVED_RUNS:
        raise StageError(f"run IDs {sorted(runs.values())} reuse {sorted(set(runs.values()) & RESERVED_RUNS)}")
    busy = sorted(str(d) for r in runs.values() for d in (Path(root) / "logs" / "offline" / "go2_flat").glob(f"*_{r}"))
    if busy:
        raise StageError(f"run IDs already used: {busy}")
    if len(ppo) < s["bar"]["min_pairs"]:
        raise StageError(f"{len(ppo)} pairs; the bar needs {s['bar']['min_pairs']}")
    s["runs"] = runs                                            # derived, recorded with the settings


def collection_entry(npz, kind, round_):
    """Interaction during one recording: deployed policy, falls (terminated, not a time-out), time-outs, resets
    (every done row), exposure = envs x steps x step_dt, with the protocol it was recorded under."""
    import numpy as np
    with np.load(npz, allow_pickle=False) as z:
        meta = json.loads(str(z["metadata"]))
        term, tout, done = (z[k].astype(bool) for k in ("terminated", "time_out", "done"))
    envs, steps, dt = int(meta["num_envs"]), int(meta["num_steps"]), float(meta["step_dt"])
    if term.shape != (steps, envs) or tout.shape != term.shape or done.shape != term.shape:
        raise StageError(f"{npz}: arrays {term.shape} do not match {steps} steps x {envs} envs")
    fs = meta.get("friction_shift") or {}
    falls, expo = int((term & ~tout).sum()), envs * steps * dt
    cmd = (meta.get("command_resampling_s") or [None])[0]
    return dict(round=round_, kind=kind, file=str(npz), sha256=sha256(npz), deployed_policy_sha256=meta.get("checkpoint_sha256"),
                seed=meta.get("seed"), friction=fs.get("factor"), friction_verified=bool(fs.get("verified")),
                envs=envs, steps=steps, step_dt=dt, env_steps=envs * steps, exposure_s=expo, falls=falls,
                time_outs=int(tout.sum()), resets=int(done.sum()), falls_per_1000s=1000.0 * falls / expo,
                protocol=f"x{fs.get('factor')} friction (verified {bool(fs.get('verified'))}), {cmd} s commands, "
                         f"{envs} envs x {steps} steps, seed {meta.get('seed')}, policy {str(meta.get('checkpoint_sha256'))[:12]}")


def collection_log(entries):
    """Entries in recording order with the cumulative interaction (env steps, seconds) and totals per kind; the
    fitting batch, the probe and the calibration recording are never pooled."""
    cum_steps, cum_s = 0, 0.0
    for e in entries:
        cum_steps += e["env_steps"]
        cum_s += e["exposure_s"]
        e.update(cumulative_env_steps=cum_steps, cumulative_exposure_s=cum_s)
    kinds = {}
    for e in entries:
        k = kinds.setdefault(e["kind"], dict(recordings=0, falls=0, exposure_s=0.0, resets=0, env_steps=0))
        k["recordings"] += 1
        for f in ("falls", "exposure_s", "resets", "env_steps"):
            k[f] += e[f]
    return dict(entries=entries, per_kind=kinds, total_env_steps=cum_steps, total_exposure_s=cum_s,
                note="rates are per 1000 s of exposure under each entry's protocol; kinds are never pooled")


def calibration_counts(npz):
    """Complete episodes of a calibration recording as option 1 scores them (go2_stop_retrain.score via
    go2_d2_qualify.probe_episodes: finished episodes of >= 2 rows; a fall = terminated and not a time-out, every other
    finished episode survives)."""
    import numpy as np
    import go2_round0_prepare as prep
    with np.load(npz, allow_pickle=False) as z:
        term, tout, done = (z[k].astype(bool) for k in ("terminated", "time_out", "done"))
    falls = surviving = 0
    for n, a, e, finished in prep.episodes(done):
        if finished and e - a + 1 >= 2:
            if term[e, n] and not tout[e, n]:
                falls += 1
            else:
                surviving += 1
    return dict(file=str(npz), sha256=sha256(npz), falls=falls, surviving=surviving)


def calibration_gate(counts, r):
    """CALIBRATION_DEGENERATE: detection needs falls and false stops need survivors; either missing is a named result."""
    if counts["falls"] == 0 or counts["surviving"] == 0:
        raise StageGate(f"CALIBRATION_DEGENERATE: round {r} calibration {counts['file']} has {counts['falls']} complete falls "
                        f"and {counts['surviving']} complete surviving episodes; option 1's stop-weight selection is "
                        "undefined: T19 stops (no retuning, no other calibration)")


def leak_coverage_problems(split_check, held_out_paths):
    """Every held-out recording must be one of the split check's groups (checked against all rows) with no row found."""
    groups = {str(Path(g["path"]).resolve()): g for g in split_check["groups"].values() if g.get("path")}
    problems = [f"{p} not covered by the split check" for p in held_out_paths if str(Path(p).resolve()) not in groups]
    problems += [f"{g['path']}: {g['found_in_outputs']} rows in the outputs" for g in groups.values() if g["found_in_outputs"]]
    return problems


class T19Launch(t18.T18Launch):
    STAGES = STAGES
    TAG = "t19"
    PROTOCOL = "T19 replicated Go2 online comparison (#19; scored under the frozen bar)"

    @staticmethod
    def tables():
        return dict(inputs=INPUTS, code=CODE, settings=dict(SETTINGS, bar=score.BAR), check=check_settings,
                    approves=APPROVES)

    @staticmethod
    def check_before_folder(settings, approval, evidence, start_gate_record):
        if approval is not None and not (evidence.get("ok") and start_gate_record and DATED.match(start_gate_record)):
            raise StageError("a scored T19 launch needs the start gate MET: the start's confirmation files "
                             f"({'; '.join(evidence.get('problems') or []) or 'ok'}) and a dated --start-gate-record")

    @staticmethod
    def extra_manifest(out, settings):
        (out / "bar.json").write_text(json.dumps(settings["bar"], indent=1))
        return dict(bar_sha256=sha256(out / "bar.json"))

    def guard(self):
        super().guard()
        if sha256(self.out / "bar.json") != self.manifest["bar_sha256"]:
            raise StageError("bar.json changed since init")

    def oom_stage(self):
        """The stage that stopped on a CUDA out-of-memory, or None."""
        st = {n: self.status(n) or {} for n, _ in self.STAGES}
        return next((n for n, r in st.items() if r.get("state") == "error" and (r.get("note") or "").startswith(t18.OOM_NOTE)), None)

    # ------------------------------------------------------------ rounds, lanes, paths
    def rounds(self):
        return range(1, rounds_of(self.manifest["settings"]) + 1)

    def lanes(self):
        return lanes(self.manifest["settings"])

    def arms(self):
        return tuple(t for _, _, F, U, _ in self.lanes() for t in (F, U))

    def rec(self, r):
        return self.out / "record" / f"r{r}"

    def data(self, r):
        return self.out / "prepare" / f"r{r}" / "data"

    def seed(self, key, r):
        return self.S(key)[r - 1]

    def calibration(self, r):
        return self.rec(r) / "calibration.npz" if self.S("calibration") == "fresh" else Path(self.inp("calibration_914"))

    def round_model(self, r):
        return self.out / "retrain" / f"r{r}" / "run" / "t19u_wm.pt"

    def models(self):
        return {t: (self.inp("h24_model") if t == F else str(self.round_model(r)))
                for _, _, F, U, r in self.lanes() for t in (F, U)}

    def lane_round(self, arm):
        return next(r for _, _, F, U, r in self.lanes() if arm in (F, U))

    def bank(self, r=1):
        if self.S("start_bank") == "t16":
            return Path(self.inp("t16_start_data_json")).parent, Path(self.inp("t16_reset_states"))
        return self.data(r) / "start_data", self.data(r) / "reset_states.npz"

    def _q(self, r=1):
        m = self.t16_manifest() if self.S("start_bank") == "t16" else json.loads((self.data(r) / "manifest.json").read_text())
        return m["startup_reset_share"]

    def lane_q(self, arm):
        return self._q(self.lane_round(arm))

    def held_out(self):
        """Every recording that must never enter training data: T16's probes, 913, 914, round 0, and every round's
        probe and calibration (all rounds, so no round trains on another round's held-out data)."""
        hp = [p["path"] for p in self.t16_manifest()["probes"]] + [self.inp(k) for k in ("probe_913", "calibration_914", "round0")]
        for r in self.rounds():
            hp.append(str(self.rec(r) / "probe.npz"))
            if self.S("calibration") == "fresh":
                hp.append(str(self.rec(r) / "calibration.npz"))
        return list(dict.fromkeys(str(p) for p in hp))

    # ------------------------------------------------------------ commands
    def commands(self):
        o, PY, S = self.out, self.py(), self.S
        tm = self.t16_manifest()
        kinds = KINDS if S("calibration") == "fresh" else KINDS[:2]

        def record(r, kind):
            return [PY, f"{RSL_REL}/record_pre_reset_transitions.py", "--task", TASK, "--checkpoint", self.inp("start_policy"),
                    "--num_envs", S("envs_record"), "--num_steps", S(f"{kind}_steps"), "--seed", self.seed(f"{kind}_seeds", r),
                    "--cmd_resample_s", "10", "--friction-scale", S("friction"), "--headless", "--out", self.rec(r) / f"{kind}.npz"]
        t16_sources = [(x["tag"], x["sub"], tm["sources"][x["tag"]]["path"]) for x in tm["source_order"]]

        def prepare(r):
            src = t16_sources + [("o1", "o1", self.rec(r) / "batch.npz")]
            return [PY, f"{MB_REL}/go2_multistage_prepare.py", *[x for t, sub, p in src for x in ("--source", f"{t}:{sub}:{p}")],
                    *[x for p in self.held_out() for x in ("--probe", p)], "--reset-torque", "zero", "--normalizer", "none",
                    "--out", self.data(r)]

        def refit(r):
            return [PY, f"{MB_REL}/go2_t16_horizon_pilot.py", "--data", self.data(r) / "segments", "--startup-segments",
                    self.data(r) / "startup.json", "--norm", self.inp("t16_norm"), "--init", self.inp("h24_model"),
                    "--output", o / "refit" / f"r{r}" / "wm.pt", "--forecast", S("refit_forecast"), "--eligible-forecast",
                    S("refit_eligible_forecast"), "--startup-forecast", S("refit_startup_forecast"), "--iterations",
                    S("refit_iterations"), "--num-mini-batches", "20", "--mini-batch-size", "2048", "--lr", S("refit_lr"),
                    "--seed", self.seed("refit_seeds", r), "--device", "cuda:0"]

        def train(seed, arm, r):
            sd, rs = self.bank(r)
            return [PY, f"{MB_REL}/e1_train.py", "--wm-checkpoint", self.models()[arm], "--penalty-weight", S("penalty_weight"),
                    "--reward-contract", "s2", "--asset-trace", self.inp("e16_asset"), "--start-data", sd,
                    "--init-policy-checkpoint", self.inp("start_policy"), "--max-iterations", S("ppo_iterations"),
                    "--startup-resets", rs, "--startup-share", "{q}", "paper_warm", S("runs")[arm], "go2_flat", "--seed", seed]
        cmds = {
            "import_check": [[PY, "-c", t18.t16.IMPORT_CHECK]],
            "preflight": [[PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", *TESTS]],
            "record": [record(r, k) for r in self.rounds() for k in kinds],
            "prepare": [prepare(r) for r in self.rounds()],
            "e3_before": [c for r in self.rounds() for c in self.e3(self.inp("h24_model"), o / "e3_before" / f"r{r}", self.rec(r), self.data(r))],
            "refit": [refit(r) for r in self.rounds()],
            "retrain": [[PY, f"{AN_REL}/go2_stop_retrain.py", "--wm", o / "refit" / f"r{r}" / "wm.pt", "--norm", self.inp("t16_norm"),
                         "--segments", self.data(r) / "segments", "--calibration", self.calibration(r),
                         "--out", o / "retrain" / f"r{r}" / "run", "--device", "cuda:0", "--model-name", "t19u_wm.pt"]
                        for r in self.rounds()],
            "e3_after": [c for r in self.rounds() for c in self.e3(self.round_model(r), o / "e3_after" / f"r{r}", self.rec(r), self.data(r))],
            # within a pair the two commands differ only in the world model and the run ID (tested)
            "train": [train(seed, arm, r) for _, seed, F, U, r in self.lanes() for arm in (F, U)],
            "match": [[PY, f"{AN_REL}/go2_d8_match.py", "--f8", f"{{{F}_run_args}}", "--u8", f"{{{U}_run_args}}",
                       "--expect", o / "match" / f"expect_{seed}.json"] for _, seed, F, U, _ in self.lanes()],
            "eval": [t18.d8.eval_cmd(PY, self.inp("start_policy") if tag == "START" else f"{{{tag}_policy}}", s, 10, f,
                                     self.cell(tag, f, s) / "episodes.csv", S("eval_envs"), S("eval_steps"))
                     for f in S("eval_frictions") for tag in ("START",) + self.arms() for s in S("eval_seeds")],
            "report": [["(in-process)", "validate every cell, collection log", o / "eval", "->", o / "report" / "report.json"]],
            "verdict": [[PY, f"{AN_REL}/go2_t19_score.py", "--report", o / "report" / "report.json", "--bar", o / "bar.json",
                         "--out", o / "verdict" / "verdict.json"]],
        }
        return {k: [[str(x) for x in c] for c in v] for k, v in cmds.items()}

    def budget(self):
        """GPU seconds at the measured #18 rates for this launch and for the other design (same seeds otherwise)."""
        def gpu(s):
            R, n = rounds_of(s), len(s["ppo_seeds"])
            steps = s["envs_record"] * (s["probe_steps"] + s["batch_steps"] + (s["calibration_steps"] if s["calibration"] == "fresh" else 0))
            cells = (1 + 2 * n) * len(s["eval_frictions"]) * len(s["eval_seeds"])
            return dict(rounds=R, lanes=2 * n, cells=cells, record_s=R * steps * RATE["record_per_env_step"],
                        refit_s=R * RATE["refit"], retrain_s=R * RATE["retrain"], train_s=2 * n * RATE["lane"],
                        eval_s=cells * RATE["cell"])
        s = self.manifest["settings"]
        out = {}
        for d in ("per_pair", "shared"):
            g = gpu(dict(s, design=d))
            g["total_h"] = sum(v for k, v in g.items() if k.endswith("_s")) / 3600
            out[d] = g
        return out

    def plan_text(self):
        s, a = self.manifest["settings"], self.manifest["approval"]
        L = [f"T19 replication {self.out}; HEAD {self.manifest['head'][:12]}; GPU stages "
             f"{'allowed (' + a['date'] + ' ' + a['time'] + ')' if a else 'NOT allowed (no T19 approval row)'}; "
             f"rule record {self.manifest['rule_record']}; bar.json {self.manifest['bar_sha256'][:12]}",
             f"start gate evidence: {'ok' if (self.manifest['start_gate_evidence'] or {}).get('ok') else 'NOT ok'}; "
             f"record {self.manifest['start_gate_record']}",
             "pairs: " + ", ".join(f"seed {seed}: {F} (run {s['runs'][F]}) / {U} (run {s['runs'][U]}, round {r})"
                                   for _, seed, F, U, r in self.lanes()),
             "settings ((C) = to freeze in the decisions-log row):"]
        L += [f"  {'(C) ' if k in CHOICE else '    '}{k} = {json.dumps(v)}" for k, v in s.items() if k != "bar"]
        for stage, cmds in self.commands().items():
            L.append(f"[{stage}] {dict(STAGES)[stage].upper()}")
            L += [f"  {' '.join(c)}" for c in cmds]
        for d, g in self.budget().items():
            L.append(f"GPU budget at the #18 night rates, design {d}: {g['total_h']:.1f} h "
                     f"({g['rounds']} rounds, {g['lanes']} lanes, {g['cells']} cells)")
        return "\n".join(L)

    # ------------------------------------------------------------ stages
    def stage_record(self):
        want = self.manifest["inputs"]["start_policy"]["sha256"]
        kinds = KINDS if self.S("calibration") == "fresh" else KINDS[:2]
        outs, entries = [], []
        for cmd, (r, kind) in zip(self.commands()["record"], [(r, k) for r in self.rounds() for k in kinds]):
            npz = self.rec(r) / f"{kind}.npz"
            npz.parent.mkdir(parents=True, exist_ok=True)
            code, log = self.call("record", f"r{r}_{kind}", cmd, gpu=True, need_mb=8192)
            if not npz.is_file():
                raise StageError(f"the recorder wrote no {npz} (exit {code}; {log})")
            if "[friction] verified in the simulator" not in log.read_text(errors="replace"):
                raise StageError(f"no friction read-back in {log}")
            e = collection_entry(npz, kind, r)
            if e["deployed_policy_sha256"] != want:
                raise StageError(f"{npz}: recorded policy {str(e['deployed_policy_sha256'])[:12]} != start {want[:12]}")
            os.chmod(npz, 0o444)
            entries.append(e)
            outs += [npz, log]
        if len({e["sha256"] for e in entries}) != len(entries):
            raise StageError("two recordings are the same file")
        p = self.out / "record" / "collection_log.json"
        log = collection_log(entries)
        p.write_text(json.dumps(log, indent=1))
        note = "; ".join(f"{k}: {v['falls']} falls in {v['exposure_s']:.0f} s" for k, v in log["per_kind"].items())
        if self.S("calibration") == "fresh":
            counts = {f"r{r}": calibration_counts(self.calibration(r)) for r in self.rounds()}
            (self.out / "record" / "calibration_counts.json").write_text(json.dumps(counts, indent=1))
            for r in self.rounds():
                calibration_gate(counts[f"r{r}"], r)
            outs.append(self.out / "record" / "calibration_counts.json")
        return outs + [p], note

    def stage_prepare(self):
        tm = self.t16_manifest()
        for tag, src in tm["sources"].items():
            if sha256(src["path"]) != src["sha256"]:
                raise StageError(f"T16 source {tag} changed: {src['path']}")
        outs, cov = [], {}
        for cmd, r in zip(self.commands()["prepare"], self.rounds()):
            d = self.data(r)
            d.parent.mkdir(parents=True, exist_ok=True)
            self.call("prepare", f"r{r}", cmd)
            if not (d / "manifest.json").is_file() or not (d / "split_check.json").is_file():
                raise StageError(f"round {r}: prepare wrote no manifest or split check")
            m = json.loads((d / "manifest.json").read_text())
            check = json.loads((d / "split_check.json").read_text())
            if not m["split_check_ok"]:
                raise StageError(f"round {r}: held-out rows in the outputs: {check['groups']}")
            if m["sources"]["o1"]["checkpoint_sha256"] != self.manifest["inputs"]["start_policy"]["sha256"]:
                raise StageError(f"round {r}: the batch was not recorded with the start policy")
            if (d / "go2_norm.npz").exists():
                raise StageError(f"round {r}: prepare wrote a normalizer; T19 keeps T16's")
            cov[f"r{r}"] = leak_coverage_problems(check, self.held_out())
            problems = t18.reproduction_problems(self.t16_data(), d)
            rp = d.parent / "reproduction.json"
            rp.write_text(json.dumps(dict(ok=not problems, problems=problems, t16=str(self.t16_data())), indent=1))
            if problems:
                raise StageError(f"round {r}: T16's data are not reproduced: {problems[:3]}")
            outs += [d / "manifest.json", d / "split_check.json", d / "segments" / "manifest.csv", d / "o1" / "withheld.json", rp]
        p = self.out / "prepare" / "leak_coverage.json"
        p.write_text(json.dumps(dict(ok=not any(cov.values()), held_out=self.held_out(), problems=cov), indent=1))
        if any(cov.values()):
            raise StageError(f"leak check does not cover every held-out recording: {cov}")
        return outs + [p], f"{len(list(self.rounds()))} rounds; split and leak checks ok for {len(self.held_out())} held-out recordings"

    def _e3_rounds(self, stage, wm_of):
        cmds, outs, got = self.commands()[stage], [], {}
        for i, r in enumerate(self.rounds()):
            base = self.out / stage / f"r{r}"
            for j, name in enumerate(("q913", "qnew", "startup", "read")):
                self.call(stage, f"r{r}_{name}", cmds[4 * i + j])
            files = [base / f for f in t18.E3_FILES]
            missing = [str(p) for p in files if not p.is_file()]
            if missing:
                raise StageError(f"E3 wrote no {missing}")
            q = json.loads(files[0].read_text())["results"]["rules"]
            g = {k: bool(q[k]["pass"]) for k in ("Q1", "Q1b", "Q2", "Q3")}
            g["Q4"] = json.loads(files[2].read_text())["q4_pass"]
            qn = json.loads(files[1].read_text())["results"]["rules"]
            wm = wm_of(r)
            (base / "e3.json").write_text(json.dumps(dict(wm=str(wm), wm_sha256=sha256(wm), probe_913=g,
                                                          new_probe={k: bool(qn[k]["pass"]) for k in ("Q2", "Q3")}), indent=1))
            outs += files + [base / "e3.json"]
            got[r] = g
        return outs, got

    def stage_e3_before(self):
        outs, got = self._e3_rounds("e3_before", lambda r: self.inp("h24_model"))
        return outs, "H24 before any update (descriptive): " + "; ".join(f"r{r} {g}" for r, g in got.items())

    def stage_refit(self):
        outs, notes = [], []
        for cmd, r in zip(self.commands()["refit"], self.rounds()):
            wm = self.out / "refit" / f"r{r}" / "wm.pt"
            code, log = self.call("refit", f"r{r}", cmd, gpu=True, need_mb=t18.DATASET_MB)
            pj = Path(str(wm) + ".pilot.json")
            if not wm.is_file() or not pj.is_file():
                raise StageError(f"round {r}: the refit wrote no model (exit {code}; {log})")
            p = json.loads(pj.read_text())
            want = dict(init_sha256=self.manifest["inputs"]["h24_model"]["sha256"],
                        norm_sha256=self.manifest["inputs"]["t16_norm"]["sha256"], forecast=self.S("refit_forecast"),
                        iterations=self.S("refit_iterations"), lr=self.S("refit_lr"), seed=self.seed("refit_seeds", r))
            got = {k: p.get(k) for k in want}
            if got != want:
                raise StageError(f"round {r}: refit record {got} != {want}")
            outs += [wm, pj, log]
            notes.append(f"r{r} {p['s_per_it']:.2f} s/it")
        return outs, "; ".join(notes)

    def stage_retrain(self):
        outs, notes = [], []
        for cmd, r in zip(self.commands()["retrain"], self.rounds()):
            calibration_gate(calibration_counts(self.calibration(r)), r)   # before option 1 divides by zero
            self.call("retrain", f"r{r}", cmd, gpu=True, need_mb=t18.DATASET_MB)
            rec = self.out / "retrain" / f"r{r}" / "run" / "option1.json"
            if not rec.is_file():
                raise StageError(f"round {r}: stop retraining wrote no result")
            w = json.loads(rec.read_text()).get("chosen_w")
            if w is None:
                raise StageGate(f"NO_STOP_WEIGHT: round {r}: no stop-layer weight meets false stops <= 0.10 on calibration "
                                f"{self.calibration(r)}: T19 stops (no retuning)")
            outs += [rec, self.round_model(r)]
            notes.append(f"r{r} w = {w:g}")
        return outs, "; ".join(notes)

    def stage_e3_after(self):
        outs, got = self._e3_rounds("e3_after", self.round_model)
        cmp_ = {}
        for r in self.rounds():
            b, a = (json.loads((self.out / s / f"r{r}" / "e3.json").read_text()) for s in ("e3_before", "e3_after"))
            cmp_[f"r{r}"] = {f"{g}.{k}": [b[g][k], a[g][k]] for g in ("probe_913", "new_probe") for k in b[g]}
        p = self.out / "e3_after" / "compare.json"
        gate = self.S("ppo_gate")
        p.write_text(json.dumps(dict(before_after=cmp_, gate=gate), indent=1))
        bad = {r: {k: g[k] for k in gate} for r, g in got.items() if not all(g[k] for k in gate)}
        if bad:
            raise StageGate(f"updated model fails the PPO gate in rounds {bad} (reported {got})")
        return outs + [p], f"gate {'+'.join(gate) or 'none'} passed in every round"

    def stage_match(self):
        outs = []
        for cmd, (_, seed, F, U, r) in zip(self.commands()["match"], self.lanes()):
            tr = {a: json.loads((self.out / "train" / f"{a}.json").read_text()) for a in (F, U)}
            expect = dict(head=self.manifest["head"], seed=seed, task="go2_flat", mode="paper_warm",
                          init_policy_sha256=self.manifest["inputs"]["start_policy"]["sha256"],
                          startup_resets_sha256=sha256(self.bank(r)[1]), startup_reset_share=self._q(r),
                          max_iterations=self.S("ppo_iterations"), penalty_weight=self.S("penalty_weight"),
                          wm_f8_sha256=self.manifest["inputs"]["h24_model"]["sha256"], wm_u8_sha256=sha256(self.round_model(r)),
                          rsl_rl_commit=self.manifest["rsl_rl_rwm"]["head"])
            ej = self.out / "match" / f"expect_{seed}.json"
            ej.write_text(json.dumps(expect, indent=1))
            ra = {f"{{{a}_run_args}}": str(Path(tr[a]["run_dir"]) / "run_args.json") for a in (F, U)}
            self.call("match", f"pair_{seed}", [ra.get(x, x) for x in cmd])
            log = self.out / "match" / f"pair_{seed}.log"
            if "MATCH: True" not in log.read_text():
                raise StageError(f"pair {seed}: the arms differ beyond the world model ({log})")
            outs += [ej, log]
        return outs, f"{len(outs) // 2} pairs match (same clean HEAD)"

    def pipeline_checks(self):
        o, R = self.out, list(self.rounds())
        return dict(split_and_leak=all(t18._file_ok(self.data(r) / "manifest.json", lambda x: json.loads(x)["split_check_ok"]) for r in R)
                    and t18._file_ok(o / "prepare" / "leak_coverage.json", lambda x: json.loads(x)["ok"]),
                    t16_reproduced=all(t18._file_ok(self.data(r).parent / "reproduction.json", lambda x: json.loads(x)["ok"]) for r in R),
                    run_args_match=all(t18._file_ok(o / "match" / f"pair_{seed}.log", lambda x: "MATCH: True" in x)
                                       for _, seed, *_ in self.lanes()))

    def stage_report(self):
        import time
        t0 = time.time()
        if sha256(self.inp("start_policy")) != self.manifest["inputs"]["start_policy"]["sha256"]:
            raise StageError("the start policy changed since init")
        want = dict(START=self.manifest["inputs"]["start_policy"]["sha256"], **{a: t18.trained_policy(self, a) for a in self.arms()})
        pooled, cells = t18.validated_cells(self, want)
        coll = json.loads((self.out / "record" / "collection_log.json").read_text())
        for e in coll["entries"]:                                 # the collection log is re-read against the files
            if sha256(e["file"]) != e["sha256"]:
                raise StageError(f"recording changed since the record stage: {e['file']}")
        trains = {a: json.loads((self.out / "train" / f"{a}.json").read_text()) for a in self.arms()}
        rep = dict(label="T19 replicated Go2 online comparison (#19)", policies=pooled, validated_cells=cells,
                   validation_s=time.time() - t0,
                   pairs=[dict(seed=seed, F=F, U=U, round=r) for _, seed, F, U, r in self.lanes()],
                   collection=coll, e3_before_after=json.loads((self.out / "e3_after" / "compare.json").read_text())["before_after"],
                   train={a: dict(policy_sha256=want[a], wall_s=t["wall_s"], realized_startup_share=t["realized_startup_share"])
                          for a, t in trains.items()},
                   eval_cell_wall_s=json.loads((self.out / "eval" / "cells.json").read_text())["wall_s"],
                   verdicts=t18.verdicts(self))
        p = self.out / "report" / "report.json"
        p.write_text(json.dumps(rep, indent=1, default=float))
        p.with_suffix(".txt").write_text(report_text(rep) + "\n")
        return [p, p.with_suffix(".txt")], f"pipeline {rep['verdicts']['pipeline']}; start gate {rep['verdicts']['start_gate']}"

    def stage_verdict(self):
        code, log = self.call("verdict", "verdict", self.commands()["verdict"][0])
        p = self.out / "verdict" / "verdict.json"
        if not p.is_file():
            raise StageError(f"the scorer wrote no verdict (exit {code}; {log})")
        v = json.loads(p.read_text())
        if v["bar"] != json.loads((self.out / "bar.json").read_text()):
            raise StageError("the verdict did not use the frozen bar")
        if v.get("report_sha256") != sha256(self.out / "report" / "report.json"):
            raise StageError("the verdict was not computed on this report")
        return [p, p.with_suffix(".txt"), log], f"OUTCOME: {v['outcome']}"


def completion_problems(L):
    """Final completion: every stage done with unchanged outputs; the validated report (PIPELINE PASS, START GATE MET,
    every expected cell); the scorer's outputs computed on that report with the frozen bar; the start-gate evidence
    unchanged and its hashes the registered confirmation files. Writes completion.json; [] = complete."""
    problems = []
    for n, _ in L.STAGES:
        r = L.status(n) or {}
        if r.get("state") != "done":
            problems.append(f"stage {n} is {r.get('state', 'not run')}")
        elif not L.outputs_ok(r):
            problems.append(f"stage {n}: outputs changed since it finished")
    rp, vp = L.out / "report" / "report.json", L.out / "verdict" / "verdict.json"
    try:
        rep = json.loads(rp.read_text())
        s = L.manifest["settings"]
        n_cells = (1 + 2 * len(s["ppo_seeds"])) * len(s["eval_frictions"]) * len(s["eval_seeds"])
        if rep["verdicts"]["pipeline"] != "PASS" or rep["verdicts"]["start_gate"] != "MET":
            problems.append(f"report: pipeline {rep['verdicts']['pipeline']}, start gate {rep['verdicts']['start_gate']}")
        if len(rep["validated_cells"]) != n_cells:
            problems.append(f"report validated {len(rep['validated_cells'])} cells, not {n_cells}")
    except (OSError, ValueError, KeyError, TypeError) as e:
        problems.append(f"no readable validated report ({e!r})")
    try:
        v = json.loads(vp.read_text())
        if not vp.with_suffix(".txt").is_file():
            problems.append("the scorer wrote no verdict.txt")
        if v.get("report_sha256") != sha256(rp):
            problems.append("the verdict was not computed on this report")
        if v["bar"] != json.loads((L.out / "bar.json").read_text()) or sha256(L.out / "bar.json") != L.manifest["bar_sha256"]:
            problems.append("the verdict did not use the frozen bar")
        if v["outcome"] not in ("POSITIVE", "NEGATIVE", "INCONCLUSIVE"):
            problems.append(f"unknown outcome {v['outcome']}")
    except (OSError, ValueError, KeyError, TypeError) as e:
        problems.append(f"no readable scorer output ({e!r})")
    ev = L.manifest.get("start_gate_evidence") or {}
    if not t18.evidence_unchanged(ev):
        problems.append(f"start-gate evidence changed or not passed at init ({ev.get('dir')})")
    else:
        q = next((x for k, x in t18.QUALIFIED_STARTS.items() if L.manifest["inputs"]["start_policy"]["sha256"].startswith(k)), None)
        got = {sha256(Path(ev["dir"]) / n)[:12] for n in ev["files"]}
        if q is None or got != q["sha256_prefixes"]:
            problems.append(f"start-gate evidence hashes {sorted(got)} are not the registered confirmation files")
    (L.out / "completion.json").write_text(json.dumps(dict(complete=not problems, problems=problems), indent=1))
    return problems


def report_text(rep):
    v = rep["verdicts"]
    L = [rep["label"], f"PIPELINE: {v['pipeline']}", f"START GATE: {v['start_gate']} ({v['start_gate_detail']})",
         "wall time per stage: " + ", ".join(f"{n} {w:.0f} s" if w is not None else f"{n} -" for n, w in v["wall_s"].items()),
         "collection (start policy, kinds never pooled):"]
    for e in rep["collection"]["entries"]:
        L.append(f"  r{e['round']} {e['kind']}: {e['falls']} falls, {e['resets']} resets, {e['exposure_s']:.0f} s "
                 f"(cumulative {e['cumulative_exposure_s']:.0f} s); {e['protocol']}")
    L.append("evaluation (validated cells):")
    for k, x in rep["policies"].items():
        L.append(f"  {k}: falls {x['falls']} in {x['exposure_s']:.0f} s ({x['rate_per_1000s']:.2f} per 1000 s); speed_ratio "
                 f"{x['speed_ratio']:.3f}; track_per_step {x['track_per_step']:.4f}; {x['protocol']}")
    return "\n".join(L)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("init")
    i.add_argument("out", type=Path)
    i.add_argument("--approval-log", required=True, help=f"copy of decisions-log.ai.md with one '{APPROVES}' row, or 'none'")
    i.add_argument("--approval-date", default=None)
    i.add_argument("--approval-time", default=None)
    i.add_argument("--rule-record", default=None, help="'YYYY-MM-DD HH:MM ...': the dated record that froze settings and bar")
    i.add_argument("--start-gate-record", default=None, help="'YYYY-MM-DD HH:MM ...': the record citing the confirmation")
    i.add_argument("--start-gate-evidence", default=None, help="folder of the start's confirmation score files")
    i.add_argument("--bar", type=Path, default=None, help="the frozen bar.json (default: go2_t19_score.BAR)")
    i.add_argument("--rsl-root", default=None)
    for name in INPUTS:
        i.add_argument(f"--{name.replace('_', '-')}", default=None)
    S = SETTINGS
    ints = t18.t16._ints
    i.add_argument("--design", default=S["design"], choices=("per_pair", "shared"), help="(C)")
    for k in ("ppo_seeds", "probe_seeds", "batch_seeds", "calibration_seeds", "refit_seeds", "eval_seeds"):
        i.add_argument(f"--{k.replace('_', '-')}", type=ints, default=S[k], help="(C)")
    for k in ("probe_steps", "batch_steps", "calibration_steps", "refit_iterations", "ppo_iterations", "run_base"):
        i.add_argument(f"--{k.replace('_', '-')}", type=int, default=S[k], help="(C)")
    i.add_argument("--refit-lr", type=float, default=S["refit_lr"], help="(C)")
    i.add_argument("--calibration", default=S["calibration"], choices=("fresh", "914"), help="(C)")
    i.add_argument("--ppo-gate", type=lambda x: [v for v in x.split(",") if v], default=S["ppo_gate"], help="(C)")
    i.add_argument("--start-bank", default=S["start_bank"], choices=("t16", "pooled"), help="(C)")
    i.add_argument("--eval-frictions", type=t18.t16._floats, default=S["eval_frictions"], help="(C)")
    for name in ("plan", "status", "verdict"):
        sub.add_parser(name).add_argument("out", type=Path)
    r = sub.add_parser("run")
    r.add_argument("out", type=Path)
    r.add_argument("--until", default=None, choices=[s for s, _ in STAGES])
    r.add_argument("--retry", default=None, choices=[s for s, _ in STAGES] + ["oom"],
                   help="a stage in error or left running; oom = the stage that stopped on a CUDA out-of-memory, if any")
    a = p.parse_args(argv)
    try:
        if a.cmd == "init":
            paths = {k: getattr(a, k) for k in INPUTS}
            settings = {k: getattr(a, k) for k in SETTINGS if hasattr(a, k)}
            if a.bar:
                settings["bar"] = json.loads(a.bar.read_text())
            appr = None if a.approval_log == "none" else dict(log=a.approval_log, date=a.approval_date, time=a.approval_time)
            man = T19Launch.init(a.out, appr, paths, settings, a.rule_record, a.start_gate_record, rsl_root=a.rsl_root,
                                 start_gate_evidence_dir=a.start_gate_evidence)
            print(f"[t19] launch folder {a.out}; HEAD {man['head']}; GPU stages "
                  f"{'allowed' if man['gpu_allowed'] else 'NOT allowed (no T19 approval row)'}; bar {man['bar_sha256'][:12]}")
            return 0
        L = T19Launch(a.out)
        if L.manifest is None:
            raise StageError(f"{a.out} has no launch_manifest.json (run init first)")
        if a.cmd == "plan":
            print(L.plan_text())
            return 0
        if a.cmd == "status":
            print(L.table())
            return 0
        if a.cmd == "verdict":
            v = t18.verdicts(L)
            vj = L.out / "verdict" / "verdict.json"
            out = json.loads(vj.read_text())["outcome"] if vj.is_file() else "not scored yet"
            print(f"PIPELINE: {v['pipeline']}\nSTART GATE: {v['start_gate']} ({v['start_gate_detail']})\nOUTCOME: {out}\n{L.table()}")
            return 0
        res = L.run(until=a.until, retry=L.oom_stage() if a.retry == "oom" else a.retry)
        print(L.table())
        if res == "complete":
            problems = completion_problems(L)
            print(f"[t19] {'COMPLETE' if not problems else 'NOT COMPLETE: ' + '; '.join(problems)}")
            return 0 if not problems else 1
        if res.startswith("gate_failed:"):
            stage = res.split(":", 1)[1]
            print(f"[t19] STOPPED AT A GATE ({stage}): {(L.status(stage) or {}).get('note')}")
            return 3
        note = (L.status(res.split(":", 1)[1]) or {}).get("note") if res.startswith("error:") else None
        print(f"[t19] {res}" + (f": {note}" if note else ""))
        return 4 if res == "stopped" else 1
    except (StageError, score.BarInvalid) as e:
        print(f"[t19] ERROR: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
