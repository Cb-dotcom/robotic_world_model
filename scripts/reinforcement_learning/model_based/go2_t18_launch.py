#!/usr/bin/env python3
"""T18 (#18) staged launcher: one matched online Go2 dry run in simulation. Draft 5 Dec 2026; nothing has run.

One online round from the start policy H24A (run 5011, sha256 c9602925006d), updated vs frozen world model; NOT
scored. Two verdicts (decision 4 Dec 11:27): pipeline PASS / FAIL (every stage completes, run_args match outside the
world model, split and leak checks pass, wall time of every stage measured) and start gate MET / NOT MET (the start
policy is a checkpoint that passed both frictions).
The D8 launcher's machinery (go2_d8_launch.Launch via go2_t16_launch.T16Launch: clean-tree and same-commit guards, input
hashes checked when consumed, status / resume / retry, gate results vs errors, the recorded PYTHONPATH and import
check). Both files are imported, not changed. Run from the robotic_world_model root inside the container, from a
worktree. Subcommands:
  init    OUT --approval-log LOG --approval-date D --approval-time T --rule-record "YYYY-MM-DD HH:MM ..."
          --start-gate-record "YYYY-MM-DD HH:MM ..." [settings]   (or --approval-log none: CPU stages only)
          LOG must hold ONE row "| D decision | ... T18 dry run approved ... (Charbel, T Rome ...". No other row approves.
  plan    OUT   settings ((C) = Charbel freezes it), every stage's commands and the wall-time estimates
  run     OUT [--until STAGE] [--retry STAGE]
  status  OUT   stage table with wall time
  verdict OUT   the two verdicts at any time (FAIL names the first stage that is not done)
Stages (CPU / GPU), all world-model inputs from H24 (T16 data, T16 normalizer, frozen stop branch):
  import_check CPU  rsl_rl resolves to the recorded rsl_rl_rwm (T16's stage)
  preflight    CPU  T18 and reused tests; none may fail or be skipped (torch tests run here, in the container)
  record       GPU  start policy at x0.30, 10 s commands: probe (C: seed 917, 64 x 2000, never fitted) and batch
                    (C: seed 105, 64 x 5000); friction read-back; recorded checkpoint sha256 = the start policy; counts
  prepare      CPU  go2_multistage_prepare: T16's 12 sources in T16's order + the batch (source o1), E22 split per
                    source, T16 normalizer (none written); split check against every source's withheld episodes, T16's
                    stage probes, probe 913, round 0 and the new probe; T16's part must be reproduced byte for byte
  e3_before    CPU  test first (E3) with H24, before any update: qualifier (Q1-Q3) on probe 913 and on the new probe,
                    startup check (Q4 sources s2_913, r0_withheld, o1_withheld; T16 stage probes and the new probe
                    descriptive), drift read (go2_t16_pilot_read) on round-0 withheld starts
  refit        GPU  updated arm: H24's recipe on the pooled data (go2_t16_horizon_pilot: init H24, forecast 24,
                    stop branch frozen, T16 normalizer, Adam; C: 300 it, lr 1e-4, seed 2)
  retrain      GPU  option 1 on calibration 914 on the pooled segments (w in 1, 10, 30, 100); no candidate = gate result
  e3_after     CPU  the same E3 suite on the updated model, same probes (the issue's last step; it needs only the refit
                    model, so it runs here); C: Q1 + Q3 on probe 913 gate PPO, as D8 / T16
  train        GPU  F18 (frozen: H24) then U18 (updated); both from the start policy, same commands except the model
                    and the run ID: lambda 1, s2 reward, E16 asset, C: T16 start bank + T16 resets at T16's q (the
                    H24A recipe), 300 it, PPO seed 1000
  match        CPU  go2_d8_match on both run_args.json (same clean HEAD; they differ only in the world model)
  eval         GPU  START (H24A), F18, U18 at x0.30 and nominal friction, 10 s commands, 32 x 10,000, C: seeds 48 + 49
  report       CPU  refuses unless every cell is valid (validated_cells: exactly the expected cells; D8 validate_cell
                    settings; friction record; checkpoint = the start or the arm's policy from its own completion record;
                    files = the eval stage's record; equal exposure across policies); pooled per policy and friction;
                    E3 before / after; wall times; the two verdicts. Descriptive: no bar, no readout
Start gate (6 Dec fix): MET only if the start's registered confirmation score files (QUALIFIED_STARTS: the fresh-seed
confirmation logs/p2/h24_confirm_1205_2241) are read at init with the registered hashes, each shows the start passing,
they are unchanged at the verdict, and a dated start-gate record was given.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import sys
import time

MB = Path(__file__).resolve().parent
if str(MB) not in sys.path:
    sys.path.insert(0, str(MB))

import go2_d8_launch as d8  # noqa: E402
import go2_t16_launch as t16  # noqa: E402
from go2_d8_launch import AN_REL, DATED, MB_REL, RSL_REL, TASK, StageError, StageGate, now, sha256  # noqa: E402

# free GPU memory before a command that builds a training set on the GPU (refit, stop retraining, e1_train): train.py's
# SystemDynamicsDataset needs 11.03 GiB in one torch.cat, and 12 GiB free was not enough (T20 smoke, 6 Dec 11:35 UTC)
DATASET_MB = 20480
OOM_NOTE = "CUDA OUT OF MEMORY"                                 # starts the stage note; go2_t19_launch --retry oom reads it
OOM_LOG = re.compile(r"^.*(?:CUDA (?:error: )?out of memory|OutOfMemoryError|CUDA_ERROR_OUT_OF_MEMORY).*$", re.M)

STAGES = (("import_check", "cpu"), ("preflight", "cpu"), ("record", "gpu"), ("prepare", "cpu"), ("e3_before", "cpu"),
          ("refit", "gpu"), ("retrain", "gpu"), ("e3_after", "cpu"), ("train", "gpu"), ("match", "cpu"), ("eval", "gpu"),
          ("report", "cpu"))
CODE = [f"{MB_REL}/{f}" for f in ("go2_t18_launch.py", "go2_t16_launch.py", "go2_d8_launch.py", "go2_multistage_prepare.py",
                                    "go2_startup_prepare.py", "go2_d8_prepare.py", "go2_round0_prepare.py",
                                    "fit_world_model_go2_pilot_segments.py", "go2_t16_horizon_pilot.py", "e1_train.py",
                                    "policy_training.py", "train.py", "p15_train.py", "go2_study.py", "run_provenance.py",
                                    "envs/base.py", "envs/go2_flat.py")] + \
       [f"{AN_REL}/{f}" for f in ("go2_d8_match.py", "go2_stop_retrain.py", "go2_d2_qualify.py", "go2_d6_startup_check.py",
                                    "go2_t16_pilot_read.py", "go2_t16_late_stops.py", "go2_g0_replay.py",
                                    "go2_d8_qualify_score.py", "go2_d8_score.py", "episode_stats.py", "pre_reset_transitions.py")] + \
       [f"{RSL_REL}/{f}" for f in ("eval_episode_stats.py", "record_pre_reset_transitions.py", "friction_shift.py")]
TESTS = [f"{AN_REL}/tests/{t}" for t in ("test_go2_t18_launch.py", "test_go2_t16_launch.py", "test_go2_multistage_prepare.py",
                                           "test_go2_startup_prepare.py", "test_go2_d8_prepare.py", "test_go2_t16_horizon_pilot.py",
                                           "test_go2_stop_retrain.py", "test_go2_d2_qualify.py", "test_go2_d6_startup_check.py",
                                           "test_go2_d8_match.py", "test_go2_d8_qualify_score.py", "test_go2_d8_score.py",
                                           "test_warm_resets.py", "test_policy_training_log.py")]
T16_DIR = "logs/p2/t16_1203"
# inputs: name -> (default path, expected sha256 prefix; run-log 5 Dec). The start policy is hashed but not prefix-checked:
# a different start (e.g. s2 for a pipeline-only run) is allowed and gives start gate NOT MET.
INPUTS = {
    "start_policy": ("logs/offline/go2_flat/2026-12-05_21-09-17_5011/policy_4298.pt", None),
    "h24_model": ("logs/p2/t16_horizon_1205_1533/h24/wm.pt", "7393a4f2b1d6"),
    "t16_norm": (f"{T16_DIR}/prepare/data/go2_norm.npz", "379d11fc"),
    "t16_prepare_manifest": (f"{T16_DIR}/prepare/data/manifest.json", None),
    "t16_reset_states": (f"{T16_DIR}/prepare/data/reset_states.npz", None),
    "t16_start_data_json": (f"{T16_DIR}/prepare/data/start_data/start_data.json", None),
    "round0": ("logs/p2/go2_round0_1118/round0_s2_seed101.npz", "3e7ce462"),
    "r0_withheld": ("logs/p2/a4_d6b_1123/data/r0/withheld.json", None),
    "calibration_914": ("logs/p2/a4_d1_cal3/probe.npz", "62e20429"),
    "probe_913": ("logs/p2/a4_d1_probe3/probe.npz", "0acfd1b1"),
    "e16_asset": ("logs/p2/v6w2_rest_1118/e16_s2_check.npz", None),
}
# starts that passed both frictions (decisions 4 Dec 09:56 / 10:51), with the score files that show it: sha256 prefix ->
# the fresh-seed confirmation (decision 5 Dec 23:37; go2_d8_qualify_score candidate mode, one file per friction).
# The start gate is MET only if these files exist with these hashes and each says the start passes (start_gate_evidence).
QUALIFIED_STARTS = {"c9602925006d": dict(
    name="H24A (run 5011)", evidence="logs/p2/h24_confirm_1205_2241", frictions=(0.3, 1.0),
    files={"score_f0.30.json": None, "score_f1.0.json": None}, sha256_prefixes={"b08fd5a47d9e", "6403dddbf430"},
    text="H24A CONFIRMED on fresh seeds 46 + 47 (decision 2026-12-05 23:37): x0.30 22 vs s2 225 falls; nominal 3 vs s2 5")}
SETTINGS = dict(
    friction=0.30, envs_record=64, probe_seed=917, probe_steps=2000, batch_seed=105, batch_steps=5000,
    refit_forecast=24, refit_eligible_forecast=24, refit_startup_forecast=8, refit_iterations=300, refit_lr=1e-4,
    refit_seed=2, ppo_gate=["Q1", "Q3"], start_bank="t16", runs=dict(F18=5021, U18=5022), ppo_iterations=300,
    ppo_seed=1000, penalty_weight=-1.0, eval_seeds=[48, 49], eval_frictions=[0.30, 1.0], eval_envs=32, eval_steps=10000,
    startup_share_tolerance=0.05)
CHOICE = {"probe_seed", "probe_steps", "batch_seed", "batch_steps", "refit_iterations", "refit_lr", "refit_seed",
          "ppo_gate", "start_bank", "runs", "ppo_iterations", "ppo_seed", "eval_seeds", "eval_frictions"}
ARMS = ("F18", "U18")
EVAL_TAGS = ("START",) + ARMS
EVAL_SEEDS_USED = set(range(42, 48))          # D8, H24 gate, D8Q / H24 nominal, H24A confirmation
RESERVED_SEEDS = t16.RESERVED_SEEDS | EVAL_SEEDS_USED | {500 + k for k in range(1, 7)} | {600 + k for k in range(1, 7)} | \
    {702, 704, 999}                           # + T16's recordings, stage probes and smoke
RESERVED_RUNS = t16.RESERVED_RUNS | {5001, 5002, 5011}
APPROVES = "T18 dry run approved"
E3_FILES = ("q913/d2_qualify.json", "qnew/d2_qualify.json", "startup/startup_check.json", "read/pilot_read.json")
# shortcut: estimates from the 5 Dec runs on the shared GPU (refit 2.89 s/it uncontended on T16's 1.60 M windows; PPO run
# 5011 2,237 s; x0.30 cells ~10 min each), not rescaled when a (C) value changes
ESTIMATE = dict(import_check="~10 s CPU", preflight="~3-5 min CPU", record="~6-10 min GPU (64 x 2000 + 64 x 5000)",
                prepare="~15-25 min CPU (13 sources, ~2.2 M rows)", e3_before="~15-30 min CPU",
                refit="~17 min GPU uncontended (~3.4 s/it x 300), up to ~1 h shared", retrain="~5 min GPU",
                e3_after="~15-30 min CPU", train="~75 min GPU shared (2 x ~37 min, as run 5011)", match="~10 s CPU",
                eval="~2 h GPU shared (12 cells x ~10 min; ~25 min uncontended)", report="~1 min CPU")
TOTAL = "total ~3.5-4.5 h GPU on the shared card + ~1-1.5 h CPU (one overnight slot)"


def approval_row(log, date, time_, what=APPROVES):
    """The one dated decisions-log row holding `what` (the row text this launcher accepts) and Charbel's time."""
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date or "") or not re.fullmatch(r"\d{2}:\d{2}", time_ or ""):
        raise StageError("approval date / time must be YYYY-MM-DD and HH:MM")
    rows = [l for l in Path(log).read_text().splitlines()
            if l.startswith(f"| {date} decision |") and what in l and f"(Charbel, {time_} Rome" in l]
    if len(rows) != 1:
        raise StageError(f"{log}: expected one row '| {date} decision | ... {what} ... (Charbel, {time_} Rome ...', "
                         f"found {len(rows)}")
    return rows[0]


def start_gate_evidence(start_sha, evidence_dir=None):
    """Reads the confirmation score files of a qualified start. Returns dict(ok, problems, name, dir, files {file:
    sha256, friction, seeds, candidate, passes}). ok needs: a qualified start; every file present; the set of file
    hashes = the registered prefixes; one file per registered friction; in each, the start's checkpoint sha256 belongs
    to a candidate whose readout passes."""
    q = next((v for k, v in QUALIFIED_STARTS.items() if start_sha.startswith(k)), None)
    if q is None:
        return dict(ok=False, problems=[f"start policy {start_sha[:12]} is not a qualified start"], files={})
    d = Path(evidence_dir or q["evidence"])
    problems, files = [], {}
    for name in q["files"]:
        p = d / name
        if not p.is_file():
            problems.append(f"missing {p}")
            continue
        try:
            r = json.loads(p.read_text())
            tags = [t for t, x in r["policies"].items() if x.get("checkpoint_sha256") == start_sha]
            passes = len(tags) == 1 and bool(r["readout"]["candidates"][tags[0]]["passes"])
            files[name] = dict(sha256=sha256(p), friction=float(r["friction"]), seeds=r["seeds"],
                               candidate=tags[0] if len(tags) == 1 else None, passes=passes)
        except (ValueError, KeyError, TypeError) as e:
            problems.append(f"{p}: unreadable score file ({e!r})")
            continue
        if not passes:
            problems.append(f"{p}: the start ({start_sha[:12]}) is not one passing candidate")
    got = {v["sha256"][:12] for v in files.values()}
    if len(files) == len(q["files"]) and got != q["sha256_prefixes"]:
        problems.append(f"score file hashes {sorted(got)} != registered {sorted(q['sha256_prefixes'])}")
    if len(files) == len(q["files"]) and sorted(v["friction"] for v in files.values()) != sorted(q["frictions"]):
        problems.append(f"frictions {sorted(v['friction'] for v in files.values())} != {sorted(q['frictions'])}")
    return dict(ok=not problems, problems=problems, name=q["name"], text=q["text"], dir=str(d), files=files)


def check_settings(s, root="."):
    rec = [s["probe_seed"], s["batch_seed"]]
    if len(set(rec)) != 2 or set(rec) & RESERVED_SEEDS:
        raise StageError(f"recording seeds must be distinct and new: {rec} (registered {sorted(RESERVED_SEEDS)})")
    ev = s["eval_seeds"]
    if not ev or len(set(ev)) != len(ev) or set(ev) & (RESERVED_SEEDS | set(rec)):
        raise StageError(f"evaluation seeds must be distinct and new (42-47 are used): {ev}")
    if not s["eval_frictions"] or len(set(s["eval_frictions"])) != len(s["eval_frictions"]) or \
            not all(0 < f <= 1 for f in s["eval_frictions"]) or s["friction"] not in s["eval_frictions"]:
        raise StageError(f"evaluation frictions: distinct values in (0, 1] including the target {s['friction']}")
    if s["start_bank"] not in ("t16", "pooled"):
        raise StageError("start bank must be t16 (the H24A recipe) or pooled")
    if not set(s["ppo_gate"]) <= set(t16.GATES):
        raise StageError(f"PPO gate must be a subset of {t16.GATES}")
    runs = s["runs"]
    if set(runs) != set(ARMS) or len(set(runs.values())) != 2 or set(runs.values()) & RESERVED_RUNS:
        raise StageError(f"arm runs must be two distinct new IDs (not {sorted(RESERVED_RUNS)}): {runs}")
    busy = sorted(str(d) for r in runs.values() for d in (Path(root) / "logs" / "offline" / "go2_flat").glob(f"*_{r}"))
    if busy:
        raise StageError(f"run IDs already used: {busy}")


def reproduction_problems(t16_data, new_data):
    """T16's part of the pooled folder must be T16's own data: same source order and withheld episodes, and every T16
    training segment byte-identical (prepare_source is deterministic). Returns a list of problems (empty = reproduced)."""
    t16_data, new_data = Path(t16_data), Path(new_data)
    tm, nm = (json.loads((d / "manifest.json").read_text()) for d in (t16_data, new_data))
    k = len(tm["source_order"])
    problems = []
    if [(x["tag"], x["sub"]) for x in nm["source_order"][:k]] != [(x["tag"], x["sub"]) for x in tm["source_order"]]:
        problems.append("source order differs from T16's")
    for x in tm["source_order"]:
        key = f"{x['sub']}_withheld_sha256"
        if nm["outputs"].get(key) != tm["outputs"][key]:
            problems.append(f"{x['sub']}: withheld episodes differ from T16's")
        if nm["sources"].get(x["tag"], {}).get("sha256") != tm["sources"][x["tag"]]["sha256"]:
            problems.append(f"{x['tag']}: source recording differs from T16's")
    names = [ln.split(",")[0] for ln in (t16_data / "segments" / "manifest.csv").read_text().splitlines()[1:] if ln]
    bad = [n for n in names if not (new_data / "segments" / f"{n}.csv").is_file() or
           sha256(new_data / "segments" / f"{n}.csv") != sha256(t16_data / "segments" / f"{n}.csv")]
    if bad:
        problems.append(f"{len(bad)} of {len(names)} T16 segments differ or are missing (first {bad[:3]})")
    t16_startup = json.loads((t16_data / "startup.json").read_text())["segments"]
    if json.loads((new_data / "startup.json").read_text())["segments"][:len(t16_startup)] != t16_startup:
        problems.append("T16's startup segments are not the first entries of the pooled startup.json")
    return problems


class T18Launch(t16.T16Launch):
    STAGES = STAGES
    TAG = "t18"
    PROTOCOL = "T18 matched online Go2 dry run (#18; not scored)"

    # module tables read at call time (tests replace them); a subclass returns its own
    @staticmethod
    def tables():
        return dict(inputs=INPUTS, code=CODE, settings=SETTINGS, check=check_settings, approves=APPROVES)

    # ------------------------------------------------------------ init
    @classmethod
    def init(cls, out, approval, paths, settings=None, rule_record=None, start_gate_record=None, root=".", rsl_root=None,
             start_gate_evidence_dir=None):
        """approval: None (CPU stages only) or dict(log=path, date=YYYY-MM-DD, time=HH:MM). The start-gate evidence
        (the qualified start's confirmation score files) is read and recorded here; verdicts() re-checks it."""
        T = cls.tables()
        out, root = Path(out), Path(root)
        rsl_root = Path(rsl_root) if rsl_root else (root / ".." / "rsl_rl_rwm")
        if out.exists():
            raise StageError(f"{out} exists: a {cls.TAG.upper()} launch always starts in a fresh folder")
        head, tracked, untracked = d8.tree_state(root)
        if tracked or untracked:
            raise StageError(f"the tree is not clean (tracked {tracked[:3]}, untracked code {untracked[:3]})")
        rsl = d8.rsl_state(rsl_root)
        s = dict(T["settings"], **(settings or {}))
        T["check"](s, root)
        if start_gate_record is not None and not DATED.match(start_gate_record):
            raise StageError("--start-gate-record must start 'YYYY-MM-DD HH:MM'")
        approved = None
        if approval is not None:
            row = approval_row(approval["log"], approval["date"], approval["time"], T["approves"])
            approved = dict(log=str(approval["log"]), log_sha256=sha256(approval["log"]), row=row, date=approval["date"],
                            time=approval["time"], scope="launch", approves=T["approves"])
            if not (rule_record and DATED.match(rule_record)):
                raise StageError(f"a GPU launch needs the frozen {cls.TAG.upper()} settings: a dated --rule-record "
                                 "'YYYY-MM-DD HH:MM ...'")
        inputs = {}
        for name, (default, prefix) in T["inputs"].items():
            p = Path(paths.get(name) or default)
            if not p.is_file():
                raise StageError(f"input {name}: {p} not found")
            digest = sha256(p)
            if prefix and not digest.startswith(prefix):
                raise StageError(f"input {name}: sha256 {digest[:12]} does not start with {prefix}")
            inputs[name] = dict(path=str(p), sha256=digest)
        evidence = start_gate_evidence(inputs["start_policy"]["sha256"], start_gate_evidence_dir)
        cls.check_before_folder(s, approved, evidence, start_gate_record)
        code = {}
        for rel in T["code"]:
            if not (root / rel).is_file():
                raise StageError(f"code file missing: {rel}")
            code[rel] = sha256(root / rel)
        out.mkdir(parents=True)
        (out / "status").mkdir()
        (out / "inputs.sha256").write_text("".join(f"{v}  {k}\n" for k, v in code.items()))
        man = dict(protocol=cls.PROTOCOL, created_utc=now(), head=head,
                   approval=approved, gpu_allowed=approved is not None, rule_record=rule_record,
                   start_gate_record=start_gate_record, start_gate_evidence=evidence, rsl_rl_rwm=dict(path=str(rsl_root.resolve()), head=rsl),
                   inputs=inputs, pythonpath=os.environ.get("D8_PYTHONPATH", f"{t16.OMNI}:{rsl_root.resolve()}"),
                   code_sha256=code, settings=s)
        man.update(cls.extra_manifest(out, s))
        (out / "launch_manifest.json").write_text(json.dumps(man, indent=1))
        return man

    @staticmethod
    def check_before_folder(settings, approval, evidence, start_gate_record):
        """Hook: a subclass refuses a launch here, before anything is written (T18: nothing)."""

    @staticmethod
    def extra_manifest(out, settings):
        """Hook: extra manifest entries written at init (T18: none)."""
        return {}

    # ------------------------------------------------------------ guards, status, running (T16's, with T18's stages)
    def check_approval(self):
        a = self.manifest["approval"]
        if a is None:
            raise StageError("no approval record")
        if approval_row(a["log"], a["date"], a["time"], a.get("approves", APPROVES)) != a["row"]:
            raise StageError("the approval row changed since launch")

    def _write_status(self, stage, rec):
        self.status_path(stage).write_text(json.dumps(rec, indent=1))
        with (self.out / "queue.log").open("a") as f:
            wall = f" ({rec['wall_s']:.0f} s)" if rec.get("wall_s") is not None else ""
            note = f": {rec['note']}" if rec.get("note") else ""
            f.write(f"{now()} [{self.TAG} {stage}] {rec['state']}{note}{wall}\n")

    def call(self, stage, tag, cmd, gpu=False, need_mb=8192):
        """A CUDA out-of-memory in a GPU command's log is a stage error that says so, whatever the exit code."""
        code, log = super().call(stage, tag, cmd, gpu=gpu, need_mb=need_mb)
        oom = OOM_LOG.search(log.read_text(errors="replace")) if gpu and log.is_file() else None
        if oom:
            raise StageError(f"{OOM_NOTE} in {stage}/{tag} (exit {code}; waited for {need_mb} MiB free; {log}): "
                             f"{oom.group(0).strip()[:300]}")
        return code, log

    def finished_lane(self, arm):
        """A PPO lane that an earlier attempt of the train stage finished and checked (its json is written last): its
        record and log are copied into this attempt and re-verified against the policy file. False if there is none."""
        for d in sorted(self.out.glob("train.attempt*"), key=lambda p: int(p.name.rpartition("attempt")[2]), reverse=True):
            if (d / f"{arm}.json").is_file():
                for ext in ("log", "json"):
                    shutil.copyfile(d / f"{arm}.{ext}", self.out / "train" / f"{arm}.{ext}")
                trained_policy(self, arm)
                return True
        return False

    def clear_partial_run(self, arm):
        """Before a lane trains: a run folder left under its run ID is renamed <folder>.partial (never deleted) if it
        holds no checkpoint; with a saved policy the stage stops, because someone must decide what that policy is."""
        left = sorted((self.root / "logs" / "offline" / "go2_flat").glob(f"*_{self.S('runs')[arm]}"))
        saved = [str(p) for d in left for p in sorted(d.rglob("*.pt"))]
        if saved:
            raise StageError(f"{arm}: an unfinished earlier run saved a policy, nothing moved or retrained: {saved}")
        return [str(d.rename(d.with_name(d.name + ".partial"))) for d in left]

    def gpu_wait(self, need_mb, what):
        while self.gpu_free_mb() < need_mb:
            with (self.out / "queue.log").open("a") as f:
                f.write(f"{now()} [{self.TAG}] waiting for {need_mb // 1024} GiB GPU before {what}\n")
            self.sleep(300)

    def run(self, until=None, retry=None, stages=None):
        # T16Launch.run with T18's stage list (T16's reads its module's STAGES and its smoke scope)
        table = stages or {name: getattr(self, f"stage_{name}") for name, _ in self.STAGES}
        for name, kind in self.STAGES:
            if name not in table:
                continue
            rec = self.status(name)
            if rec and rec["state"] == "done":
                if not self.outputs_ok(rec):
                    raise StageError(f"{name}: recorded outputs changed since the stage finished")
                if name == until:
                    return "stopped"
                continue
            if rec and rec["state"] == "gate_failed":
                return f"gate_failed:{name}"
            if rec and rec["state"] in ("error", "running"):
                if retry != name:
                    return f"blocked:{name} (state {rec['state']}; rerun with --retry {name})"
                self._archive(name)
            if kind == "gpu" and not self.manifest["gpu_allowed"]:
                return f"needs_approval:{name}"
            if kind == "gpu" and (self.status("import_check") or {}).get("state") != "done":
                return f"needs_import_check:{name}"
            self.guard()
            if kind == "gpu":
                self.check_approval()
            (self.out / name).mkdir(exist_ok=True)
            t0 = time.time()
            self._write_status(name, dict(stage=name, state="running", started_utc=now(), head=self.manifest["head"]))
            try:
                outputs, note = table[name]()
                state = "done"
            except StageGate as e:
                outputs, note, state = {}, str(e), "gate_failed"
            except StageError as e:
                outputs, note, state = {}, str(e), "error"
            rels = {}
            for p in outputs or []:
                rel = os.path.relpath(Path(p).resolve(), self.out.resolve())
                rels[rel] = sha256(self.out / rel)
            self._write_status(name, dict(stage=name, state=state, started_utc=self.status(name)["started_utc"],
                                          ended_utc=now(), wall_s=time.time() - t0, head=self.manifest["head"],
                                          outputs=rels, note=note))
            if state != "done":
                return f"{state}:{name}"
            if name == until:
                return "stopped"
        return "complete"

    def table(self):
        rows = []
        for name, kind in self.STAGES:
            r = self.status(name) or {}
            rows.append(f"{name:12s} {kind:3s} {r.get('state', '-'):12s} "
                        f"{(str(round(r['wall_s'])) + ' s') if r.get('wall_s') is not None else '':>9s}  {r.get('note') or ''}")
        return "\n".join(rows)

    # ------------------------------------------------------------ paths
    def t16_manifest(self):
        return json.loads(Path(self.inp("t16_prepare_manifest")).read_text())

    def t16_data(self):
        return Path(self.inp("t16_prepare_manifest")).parent

    def bank(self):
        """(start data folder, reset states file) of the PPO start bank, the same for both arms."""
        if self.S("start_bank") == "t16":
            return Path(self.inp("t16_start_data_json")).parent, Path(self.inp("t16_reset_states"))
        d = self.out / "prepare" / "data"
        return d / "start_data", d / "reset_states.npz"

    def _q(self):
        m = self.t16_manifest() if self.S("start_bank") == "t16" else \
            json.loads((self.out / "prepare" / "data" / "manifest.json").read_text())
        return m["startup_reset_share"]

    def arms(self):
        """The PPO arms in training order (the eval stage's {TAG_policy} placeholders)."""
        return ARMS

    def lane_q(self, arm):
        return self._q()

    def models(self):
        return dict(F18=self.inp("h24_model"), U18=str(self.out / "retrain" / "run" / "t18u_wm.pt"))

    def cell(self, tag, friction, seed):
        return self.out / "eval" / f"f{round(friction * 100):03d}" / f"{tag}_cmd10_s{seed}"

    # ------------------------------------------------------------ commands
    def e3(self, wm, out, rec=None, data=None):
        """The E3 (test first) suite: identical commands for H24 before the update and for the updated model after.
        rec / data: the round's record and prepare/data folders (T18: one round)."""
        PY, norm = self.py(), self.inp("t16_norm")
        rec, data = Path(rec or self.out / "record"), Path(data or self.out / "prepare" / "data")
        held = data / "o1" / "withheld.json"
        q = [PY, f"{AN_REL}/go2_d2_qualify.py", "--wm", wm, "--norm", norm, "--round0", self.inp("round0"),
             "--r0-withheld", self.inp("r0_withheld")]
        stage_probes = [x for i, p in enumerate(self.t16_manifest()["probes"]) for x in ("--descriptive", f"t16p{i}={p['path']}")]
        return [q + ["--probe", self.inp("probe_913"), "--out", out / "q913"],
                q + ["--probe", rec / "probe.npz", "--out", out / "qnew"],
                [PY, f"{AN_REL}/go2_d6_startup_check.py", "--wm", wm, "--norm", norm, "--probe", f"s2_913={self.inp('probe_913')}",
                 "--withheld", f"r0_withheld={self.inp('round0')}:{self.inp('r0_withheld')}",
                 "--withheld", f"o1_withheld={rec / 'batch.npz'}:{held}", *stage_probes,
                 "--descriptive", f"start_new={rec / 'probe.npz'}", "--out", out / "startup", "--reset-torque", "zero"],
                [PY, f"{AN_REL}/go2_t16_pilot_read.py", "--wm", f"E3={wm}", "--norm", norm, "--round0", self.inp("round0"),
                 "--r0-withheld", self.inp("r0_withheld"), "--out", out / "read"]]

    def commands(self):
        o, PY, S = self.out, self.py(), self.S
        rec, data = o / "record", o / "prepare" / "data"
        refit, models = o / "refit" / "wm.pt", self.models()
        tm = self.t16_manifest()
        start_data, resets = self.bank()

        def record(name, seed, steps):
            return [PY, f"{RSL_REL}/record_pre_reset_transitions.py", "--task", TASK, "--checkpoint", self.inp("start_policy"),
                    "--num_envs", S("envs_record"), "--num_steps", steps, "--seed", seed, "--cmd_resample_s", "10",
                    "--friction-scale", S("friction"), "--headless", "--out", rec / f"{name}.npz"]
        sources = [(x["tag"], x["sub"], tm["sources"][x["tag"]]["path"]) for x in tm["source_order"]] + \
                  [("o1", "o1", rec / "batch.npz")]
        probes = [p["path"] for p in tm["probes"]] + [self.inp("probe_913"), self.inp("round0"), rec / "probe.npz"]
        cmds = {
            "import_check": [[PY, "-c", t16.IMPORT_CHECK]],
            "preflight": [[PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", *TESTS]],
            "record": [record("probe", S("probe_seed"), S("probe_steps")), record("batch", S("batch_seed"), S("batch_steps"))] +
                      [[PY, f"{MB_REL}/go2_d8_prepare.py", "probe-counts", "--probe", rec / f"{n}.npz",
                        "--out", rec / f"{n}_counts.json"] for n in ("probe", "batch")],
            "prepare": [[PY, f"{MB_REL}/go2_multistage_prepare.py", *[x for t, sub, p in sources for x in ("--source", f"{t}:{sub}:{p}")],
                         *[x for p in probes for x in ("--probe", p)], "--reset-torque", "zero", "--normalizer", "none",
                         "--out", data]],
            "e3_before": self.e3(self.inp("h24_model"), o / "e3_before"),
            "refit": [[PY, f"{MB_REL}/go2_t16_horizon_pilot.py", "--data", data / "segments", "--startup-segments",
                       data / "startup.json", "--norm", self.inp("t16_norm"), "--init", self.inp("h24_model"), "--output", refit,
                       "--forecast", S("refit_forecast"), "--eligible-forecast", S("refit_eligible_forecast"),
                       "--startup-forecast", S("refit_startup_forecast"), "--iterations", S("refit_iterations"),
                       "--num-mini-batches", "20", "--mini-batch-size", "2048", "--lr", S("refit_lr"), "--seed", S("refit_seed"),
                       "--device", "cuda:0"]],
            "retrain": [[PY, f"{AN_REL}/go2_stop_retrain.py", "--wm", refit, "--norm", self.inp("t16_norm"), "--segments",
                         data / "segments", "--calibration", self.inp("calibration_914"), "--out", o / "retrain" / "run",
                         "--device", "cuda:0", "--model-name", "t18u_wm.pt"]],
            "e3_after": self.e3(models["U18"], o / "e3_after"),
            # the two arms' commands differ only in the world model and the run ID (tested)
            "train": [[PY, f"{MB_REL}/e1_train.py", "--wm-checkpoint", models[arm], "--penalty-weight", S("penalty_weight"),
                       "--reward-contract", "s2", "--asset-trace", self.inp("e16_asset"), "--start-data", start_data,
                       "--init-policy-checkpoint", self.inp("start_policy"), "--max-iterations", S("ppo_iterations"),
                       "--startup-resets", resets, "--startup-share", "{q}", "paper_warm", S("runs")[arm], "go2_flat",
                       "--seed", S("ppo_seed")] for arm in ARMS],
            "match": [[PY, f"{AN_REL}/go2_d8_match.py", "--f8", "{F18_run_args}", "--u8", "{U18_run_args}",
                       "--expect", o / "match" / "expect.json"]],
            "eval": [d8.eval_cmd(PY, self.inp("start_policy") if tag == "START" else f"{{{tag}_policy}}", s, 10, f,
                                 self.cell(tag, f, s) / "episodes.csv", S("eval_envs"), S("eval_steps"))
                     for f in S("eval_frictions") for tag in EVAL_TAGS for s in S("eval_seeds")],
            "report": [["(in-process)", "validate and pool", o / "eval", "->", o / "report" / "report.json"]],
        }
        return {k: [[str(x) for x in c] for c in v] for k, v in cmds.items()}

    def plan_text(self):
        s, a = self.manifest["settings"], self.manifest["approval"]
        L = [f"T18 dry run {self.out}; HEAD {self.manifest['head'][:12]}; GPU stages "
             f"{'allowed (' + a['date'] + ' ' + a['time'] + ')' if a else 'NOT allowed (no T18 approval row)'}; "
             f"rule record {self.manifest['rule_record']}; start gate record {self.manifest['start_gate_record']}",
             f"start policy {self.inp('start_policy')} ({self.manifest['inputs']['start_policy']['sha256'][:12]}); "
             f"world model H24 {self.manifest['inputs']['h24_model']['sha256'][:12]}",
             "settings ((C) = to freeze in the decisions-log row):"]
        L += [f"  {'(C) ' if k in CHOICE else '    '}{k} = {json.dumps(v)}" for k, v in s.items()]
        for stage, cmds in self.commands().items():
            L.append(f"[{stage}] {dict(STAGES)[stage].upper()}; estimate {ESTIMATE[stage]}")
            L += [f"  {shlex.join(c)}" for c in cmds]
        L.append(TOTAL)
        return "\n".join(L)

    # ------------------------------------------------------------ stages (outcomes read from files)
    def stage_preflight(self):
        code, log = self.call("preflight", "tests", self.commands()["preflight"][0])
        text = log.read_text(errors="replace")
        if code != 0 or re.search(r"\d+ (failed|error)", text) or not re.search(r"\d+ passed", text):
            raise StageError(f"tests failed ({log})")
        if re.search(r"\d+ skipped", text):
            raise StageError(f"tests were skipped ({log}): the torch tests must run in the container")
        return [log], re.findall(r"\d+ passed[^\n]*", text)[-1]

    def stage_record(self):
        import numpy as np
        want = self.manifest["inputs"]["start_policy"]["sha256"]
        c, outs, notes = self.commands()["record"], [], []
        for name, cmd, counts in zip(("probe", "batch"), c[:2], c[2:]):
            npz = self.out / "record" / f"{name}.npz"
            code, log = self.call("record", name, cmd, gpu=True, need_mb=8192)
            if not npz.is_file():
                raise StageError(f"the recorder wrote no {npz} (exit {code}; {log})")
            if "[friction] verified in the simulator" not in log.read_text(errors="replace"):
                raise StageError(f"no friction read-back in {log}")
            with np.load(npz, allow_pickle=False) as z:
                got = json.loads(str(z["metadata"])).get("checkpoint_sha256")
            if got != want:
                raise StageError(f"{name}: recorded checkpoint sha256 {str(got)[:12]} != start policy {want[:12]}")
            os.chmod(npz, 0o444)
            self.call("record", f"{name}_counts", counts)            # descriptive: no minimum in a dry run
            cj = self.out / "record" / f"{name}_counts.json"
            if not cj.is_file():
                raise StageError(f"no counts for {name}")
            k = json.loads(cj.read_text())["counts"]
            notes.append(f"{name}: {k['startup_falls']} startup falls, {k['later_falls']} later falls, {k['time_outs']} time-outs")
            outs += [npz, log, cj]
        return outs, "; ".join(notes)

    def stage_prepare(self):
        tm = self.t16_manifest()
        for tag, src in tm["sources"].items():                       # T16's recordings, checked when consumed
            if sha256(src["path"]) != src["sha256"]:
                raise StageError(f"T16 source {tag} changed: {src['path']}")
        for p in tm["probes"]:
            if sha256(p["path"]) != p["sha256"]:
                raise StageError(f"T16 probe changed: {p['path']}")
        self.call("prepare", "prepare", self.commands()["prepare"][0])
        d = self.out / "prepare" / "data"
        if not (d / "manifest.json").is_file() or not (d / "split_check.json").is_file():
            raise StageError("prepare wrote no manifest or split check")
        m = json.loads((d / "manifest.json").read_text())
        if not m["split_check_ok"]:
            raise StageError(f"held-out rows in the outputs: {json.loads((d / 'split_check.json').read_text())['groups']}")
        if m["sources"]["o1"]["checkpoint_sha256"] != self.manifest["inputs"]["start_policy"]["sha256"]:
            raise StageError("the batch was not recorded with the start policy")
        if (d / "go2_norm.npz").exists():
            raise StageError("prepare wrote a normalizer; T18 keeps T16's")
        problems = reproduction_problems(self.t16_data(), d)
        rp = self.out / "prepare" / "reproduction.json"
        rp.write_text(json.dumps(dict(ok=not problems, problems=problems, t16=str(self.t16_data())), indent=1))
        if problems:
            raise StageError(f"T16's data are not reproduced: {problems[:3]}")
        c = m["sources"]["o1"]["counts"]
        return [d / "manifest.json", d / "split_check.json", d / "segments" / "manifest.csv", d / "startup.json",
                d / "o1" / "withheld.json", rp], \
            (f"{m['segments']} segments; batch {c['training']} training episodes ({c['training_falls']} falls), "
             f"{c['withheld']} withheld; split check ok; T16 part reproduced")

    def _e3(self, stage, wm):
        for i, cmd in enumerate(self.commands()[stage]):
            self.call(stage, ("q913", "qnew", "startup", "read")[i], cmd)
        outs = [self.out / stage / f for f in E3_FILES]
        missing = [str(p) for p in outs if not p.is_file()]
        if missing:
            raise StageError(f"E3 wrote no {missing}")
        q = json.loads(outs[0].read_text())["results"]["rules"]
        got = {k: bool(q[k]["pass"]) for k in ("Q1", "Q1b", "Q2", "Q3")}
        got["Q4"] = json.loads(outs[2].read_text())["q4_pass"]
        qn = json.loads(outs[1].read_text())["results"]["rules"]
        summary = dict(wm=str(wm), wm_sha256=sha256(wm), probe_913=got, new_probe={k: bool(qn[k]["pass"]) for k in ("Q2", "Q3")})
        (self.out / stage / "e3.json").write_text(json.dumps(summary, indent=1))
        return outs + [self.out / stage / "e3.json"], got

    def stage_e3_before(self):
        outs, got = self._e3("e3_before", self.inp("h24_model"))
        return outs, f"H24 before any update (descriptive): probe 913 {got}"

    def stage_refit(self):
        wm = self.out / "refit" / "wm.pt"
        code, log = self.call("refit", "refit", self.commands()["refit"][0], gpu=True, need_mb=DATASET_MB)
        pj = Path(str(wm) + ".pilot.json")
        if not wm.is_file() or not pj.is_file():
            raise StageError(f"the refit wrote no model (exit {code}; {log})")
        p = json.loads(pj.read_text())
        want = dict(init_sha256=self.manifest["inputs"]["h24_model"]["sha256"],
                    norm_sha256=self.manifest["inputs"]["t16_norm"]["sha256"], forecast=self.S("refit_forecast"),
                    iterations=self.S("refit_iterations"), lr=self.S("refit_lr"), seed=self.S("refit_seed"))
        got = {k: p.get(k) for k in want}
        if got != want:
            raise StageError(f"refit record {got} != {want}")
        return [wm, pj, log], f"{p['iterations']} it from H24, forecast {p['forecast']}, {p['s_per_it']:.2f} s/it, " \
                              f"{p['standard_windows']} windows; stop branch unchanged"

    def stage_retrain(self):
        self.call("retrain", "retrain", self.commands()["retrain"][0], gpu=True, need_mb=DATASET_MB)
        rec = self.out / "retrain" / "run" / "option1.json"
        if not rec.is_file():
            raise StageError("stop retraining wrote no result")
        r = json.loads(rec.read_text())
        if r.get("chosen_w") is None:
            raise StageGate("no stop-layer weight meets false stops <= 0.10 on calibration 914: T18 stops (no retuning)")
        return [rec, Path(self.models()["U18"])], f"w = {r['chosen_w']:g}"

    def stage_e3_after(self):
        outs, got = self._e3("e3_after", self.models()["U18"])
        before = json.loads((self.out / "e3_before" / "e3.json").read_text())
        after = json.loads((self.out / "e3_after" / "e3.json").read_text())
        cmp_ = {f"{grp}.{k}": [before[grp][k], after[grp][k]] for grp in ("probe_913", "new_probe") for k in before[grp]}
        p = self.out / "e3_after" / "compare.json"
        p.write_text(json.dumps(dict(before_after=cmp_, gate=self.S("ppo_gate")), indent=1))
        gate = self.S("ppo_gate")
        if not all(got[k] for k in gate):
            raise StageGate(f"{ {k: got[k] for k in gate} }: the updated model fails the PPO gate (reported {got})")
        return outs + [p], f"updated model: probe 913 {got}; gate {'+'.join(gate) or 'none'} passed"

    def stage_train(self):
        outs, notes = [], []
        for cmd, arm in zip(self.commands()["train"], self.arms()):
            if self.finished_lane(arm):
                outs += [self.out / "train" / f"{arm}.json", self.out / "train" / f"{arm}.log"]
                notes.append(f"{arm} kept from an earlier attempt")
                continue
            partial = self.clear_partial_run(arm)
            q = self.lane_q(arm)
            cmd = [x.replace("{q}", repr(q)) for x in cmd]
            run, n = str(self.S("runs")[arm]), self.S("ppo_iterations")
            t0 = time.time()
            self.call("train", arm, cmd, gpu=True, need_mb=DATASET_MB)
            wall = time.time() - t0
            text = (self.out / "train" / f"{arm}.log").read_text(errors="replace")
            done = re.findall(r"^Training completed\. Policy saved to (logs/offline/go2_flat/[^/]+)\.$", text, re.M)
            if len(done) != 1 or not done[0].endswith(f"_{run}"):
                raise StageError(f"{arm}: no unique completion record for run {run}")
            its = [int(i) for i in re.findall(r"Learning iteration (\d+)/\d+", text)]
            if len(its) != n or its != list(range(its[0], its[0] + len(its))):
                raise StageError(f"{arm}: expected {n} consecutive PPO iterations")
            for pat in (r"\[go2\] reward contract s2: 16 terms", rf"\[d6\] startup resets: share {re.escape(repr(q))}",
                        r"warm_start_resets= True"):
                if not re.search(pat, text):
                    raise StageError(f"{arm}: train log lacks '{pat}'")
            frac = [float(x) for x in re.findall(r"Mean episode startup_reset_fraction:\s*([-+0-9.eE]+)", text)]
            mean = sum(frac) / len(frac) if frac else float("nan")
            if len(frac) < n / 2 or not abs(mean - q) <= self.S("startup_share_tolerance"):
                raise StageError(f"{arm}: realized startup-reset share {mean:.4f} over {len(frac)} iterations is not "
                                 f"within {self.S('startup_share_tolerance')} of q = {q}")
            pol = self.root / done[0] / f"policy_{its[-1]}.pt"
            if not pol.is_file():
                raise StageError(f"{arm}: final policy {pol} missing")
            (self.out / "train" / f"{arm}.json").write_text(json.dumps(dict(
                arm=arm, run_dir=str(self.root / done[0]), policy=str(pol), policy_sha256=sha256(pol), wall_s=wall,
                world_model=self.models()[arm], realized_startup_share=mean, logged_iterations=len(frac), q=q), indent=1))
            outs += [self.out / "train" / f"{arm}.json", self.out / "train" / f"{arm}.log"]
            notes.append(f"{arm} {wall:.0f} s" + (f" (moved aside {partial})" if partial else ""))
        return outs, "; ".join(notes)

    def stage_match(self):
        tr = {a: json.loads((self.out / "train" / f"{a}.json").read_text()) for a in ARMS}
        expect = dict(head=self.manifest["head"], seed=self.S("ppo_seed"), task="go2_flat", mode="paper_warm",
                      init_policy_sha256=self.manifest["inputs"]["start_policy"]["sha256"],
                      startup_resets_sha256=sha256(self.bank()[1]), startup_reset_share=self._q(),
                      max_iterations=self.S("ppo_iterations"), penalty_weight=self.S("penalty_weight"),
                      wm_f8_sha256=self.manifest["inputs"]["h24_model"]["sha256"], wm_u8_sha256=sha256(self.models()["U18"]),
                      rsl_rl_commit=self.manifest["rsl_rl_rwm"]["head"])
        (self.out / "match" / "expect.json").write_text(json.dumps(expect, indent=1))
        cmd = [x.replace("{F18_run_args}", str(Path(tr["F18"]["run_dir"]) / "run_args.json"))
                .replace("{U18_run_args}", str(Path(tr["U18"]["run_dir"]) / "run_args.json")) for x in self.commands()["match"][0]]
        self.call("match", "match", cmd)
        if "MATCH: True" not in (self.out / "match" / "match.log").read_text():
            raise StageError(f"the arms differ beyond the world model ({self.out / 'match' / 'match.log'})")
        return [self.out / "match" / "expect.json", self.out / "match" / "match.log"], "arms match (same clean HEAD)"

    def stage_eval(self):
        pol = {f"{{{a}_policy}}": json.loads((self.out / "train" / f"{a}.json").read_text())["policy"] for a in self.arms()}
        outs, walls = [], {}
        for cmd in self.commands()["eval"]:
            cmd = [pol.get(x, x) for x in cmd]
            cell = Path(cmd[cmd.index("--out_csv") + 1]).parent
            cell.mkdir(parents=True, exist_ok=False)
            t0 = time.time()
            code, log = self.call("eval", f"{cell.parent.name}_{cell.name}", cmd, gpu=True, need_mb=8192)
            walls[f"{cell.parent.name}/{cell.name}"] = time.time() - t0
            shutil.copyfile(log, cell / "eval.log")
            shifted = float(cmd[cmd.index("--friction-scale") + 1]) != 1.0
            if shifted != ("[friction] verified in the simulator" in log.read_text(errors="replace")):
                raise StageError(f"friction record in {log} does not match the condition (shifted {shifted})")
            if not (cell / "episodes_summary.json").is_file():
                raise StageError(f"no summary for {cell} (exit {code})")
            outs += [cell / "episodes_summary.json", cell / "episodes.csv"]
        p = self.out / "eval" / "cells.json"
        p.write_text(json.dumps(dict(wall_s=walls), indent=1))
        return outs + [p], f"{len(walls)} cells, {sum(walls.values()) / max(len(walls), 1):.0f} s per cell"

    def pipeline_checks(self):
        o = self.out
        return dict(split_and_leak=_file_ok(o / "prepare" / "data" / "manifest.json", lambda x: json.loads(x)["split_check_ok"]),
                    t16_reproduced=_file_ok(o / "prepare" / "reproduction.json", lambda x: json.loads(x)["ok"]),
                    run_args_match=_file_ok(o / "match" / "match.log", lambda x: "MATCH: True" in x))

    def stage_report(self):
        rep = report(self)
        p = self.out / "report" / "report.json"
        p.write_text(json.dumps(rep, indent=1, default=float))
        p.with_suffix(".txt").write_text(report_text(rep) + "\n")
        return [p, p.with_suffix(".txt")], f"pipeline {rep['verdicts']['pipeline']}; start gate {rep['verdicts']['start_gate']}"


# ---------------------------------------------------------------- verdicts and report
def _file_ok(path, test):
    try:
        return bool(test(Path(path).read_text()))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def evidence_unchanged(ev):
    """The start-gate evidence recorded at init passed and its files still have the recorded hashes."""
    if not ev or not ev.get("ok"):
        return False
    return all((Path(ev["dir"]) / n).is_file() and sha256(Path(ev["dir"]) / n) == f["sha256"] for n, f in ev["files"].items())


def verdicts(L):
    """Pipeline PASS = every stage before the report done (each one checks its outputs), the launcher's recorded checks
    passed (L.pipeline_checks: split / leak, T16 reproduction, arm match), every done stage with a wall time.
    Start gate MET = a qualified start whose confirmation score files were read at init (start_gate_evidence: hashes,
    frictions, the start passing in each) and still have those hashes, and a dated start-gate record."""
    names = [n for n, _ in L.STAGES]
    pre = [(n, L.status(n) or {}) for n in names[:names.index("report")]]
    first = next(((n, r) for n, r in pre if r.get("state") != "done"), None)
    checks = dict(stages_done=first is None, **L.pipeline_checks(),
                  wall_times=all(r.get("wall_s") is not None for _, r in pre if r.get("state") == "done"))
    passed = all(checks.values())
    why = "" if passed else (f" at {first[0]} ({first[1].get('state', 'not run')}: {first[1].get('note') or ''})" if first
                             else f" ({', '.join(k for k, v in checks.items() if not v)})")
    sha = L.manifest["inputs"]["start_policy"]["sha256"]
    ev, rec = L.manifest.get("start_gate_evidence"), L.manifest.get("start_gate_record")
    unchanged = evidence_unchanged(ev)
    met = bool(unchanged and rec)
    if met:
        files = ", ".join(f"{n} {f['sha256'][:12]}" for n, f in ev["files"].items())
        detail = f"{ev['name']}: {ev['text']} ({ev['dir']}: {files}); record '{rec}'"
    elif not ev or not ev.get("ok"):
        detail = "start-gate evidence not passed at init: " + "; ".join((ev or {}).get("problems") or ["none recorded"])
    elif not unchanged:
        detail = f"start-gate evidence files changed since init ({ev['dir']})"
    else:
        detail = "no dated start-gate record at init"
    return dict(pipeline="PASS" if passed else "FAIL" + why, start_gate=("MET" if met else "NOT MET"),
                start_gate_detail=f"{sha[:12]}: {detail}", checks=checks, wall_s={n: r.get("wall_s") for n, r in pre})


def trained_policy(L, tag):
    """sha256 of an arm's final policy, re-derived from its own training log (the unique completion record for its run
    ID and the last logged iteration), re-hashed, and required equal to the train stage's record."""
    log = L.out / "train" / f"{tag}.log"
    text = log.read_text(errors="replace") if log.is_file() else ""
    run = str(L.S("runs")[tag])
    done = re.findall(r"^Training completed\. Policy saved to (logs/offline/go2_flat/[^/]+)\.$", text, re.M)
    if len(done) != 1 or not done[0].endswith(f"_{run}"):
        raise StageError(f"{tag}: no unique completion record for run {run} in {log}")
    its = re.findall(r"Learning iteration (\d+)/\d+", text)
    pol = L.root / done[0] / f"policy_{its[-1] if its else 'none'}.pt"
    if not pol.is_file():
        raise StageError(f"{tag}: the completion record's final policy {pol} is missing")
    sha = sha256(pol)
    rec = json.loads((L.out / "train" / f"{tag}.json").read_text())
    if rec.get("policy_sha256") != sha or Path(rec.get("policy", "")).resolve() != pol.resolve():
        raise StageError(f"{tag}: train record ({str(rec.get('policy_sha256'))[:12]}) differs from the completion record "
                         f"({sha[:12]}, {pol})")
    return sha


def validated_cells(L, want):
    """want {tag: policy sha256}. Refuses (StageError) unless: exactly the expected cells exist (each tag at each
    evaluation friction and seed; no other cell folder); every cell passes go2_d8_qualify_score.validate (the D8
    validate_cell settings: task, envs, steps, seed, std, command schedule, no pushes, complete episodes, exposure,
    falls; the friction record: a verified shift with the read-back at x<1, null and no read-back at nominal); its
    checkpoint sha256 = want[tag]; its summary and episodes files = the hashes the eval stage recorded; exposure equal
    across policies at each friction and seed. Returns ({"TAG@f": pooled}, [one record per cell])."""
    an = str(MB / "analysis")
    if an not in sys.path:
        sys.path.insert(0, an)
    import go2_d8_qualify_score as qs
    import go2_d8_score as sc
    S = L.S
    fr, seeds = S("eval_frictions"), S("eval_seeds")
    expected = {L.cell(t, f, s).resolve() for t in want for f in fr for s in seeds}
    on_disk = {p.resolve() for p in (L.out / "eval").glob("*/*") if p.is_dir()}
    if expected - on_disk or on_disk - expected:
        raise StageError(f"evaluation cells: missing {sorted(map(str, expected - on_disk))[:3]}, "
                         f"unexpected {sorted(map(str, on_disk - expected))[:3]}")
    recorded = (L.status("eval") or {}).get("outputs") or {}
    pooled, cells = {}, []
    for f in fr:
        expo = {}
        for t, sha in want.items():
            rows = []
            for s in seeds:
                folder = L.cell(t, f, s)
                try:
                    c = qs.validate(folder, 10, s, f, S("eval_envs"), S("eval_steps"))
                except sc.CellInvalid as e:
                    raise StageError(f"invalid cell: {e}") from e
                if c["checkpoint_sha256"] != sha:
                    raise StageError(f"{folder}: evaluated {c['checkpoint_sha256'][:12]}, not {t}'s policy {sha[:12]}")
                for name, key in (("episodes_summary.json", "episodes_summary_sha256"), ("episodes.csv", "episodes_csv_sha256")):
                    rel = os.path.relpath((folder / name).resolve(), L.out.resolve())
                    if recorded.get(rel) != c[key]:
                        raise StageError(f"{folder / name} is not the file the eval stage recorded")
                expo.setdefault(s, set()).add(round(c["exposure_s"], 6))
                rows.append(c)
                cells.append(dict(tag=t, friction=f, seed=s, folder=str(folder), checkpoint_sha256=c["checkpoint_sha256"],
                                  episodes_summary_sha256=c["episodes_summary_sha256"],
                                  episodes_csv_sha256=c["episodes_csv_sha256"], eval_log_sha256=c["eval_log_sha256"],
                                  friction_record=c["friction_record"], falls=c["falls"], exposure_s=c["exposure_s"]))
            x = sc.policy(rows)
            pooled[f"{t}@{f:g}"] = dict(falls=x["falls"], rate_per_1000s=x["rate_per_1000s"], ci95=x["ci95"],
                                         speed_ratio=x["speed_ratio"], track_per_step=x["track_per_step"],
                                         exposure_s=x["exposure_s"], resets=x["resets"],
                                         falls_within_40_rows=x["startup"]["within_40_rows"]["falls"],
                                         protocol=f"x{f:g} friction, 10 s commands, {S('eval_envs')} envs x "
                                                  f"{S('eval_steps')} steps, seeds {'+'.join(map(str, seeds))}, std 0.5")
        bad = {s: sorted(v) for s, v in expo.items() if len(v) != 1}
        if bad:
            raise StageError(f"exposure differs between policies at x{f:g}: {bad}")
    return pooled, cells


def report(L):
    t0 = time.time()
    start = L.inp("start_policy")
    if sha256(start) != L.manifest["inputs"]["start_policy"]["sha256"]:
        raise StageError("the start policy changed since init")
    want = dict(START=L.manifest["inputs"]["start_policy"]["sha256"], **{a: trained_policy(L, a) for a in ARMS})
    pooled, cells = validated_cells(L, want)
    trains = {a: json.loads((L.out / "train" / f"{a}.json").read_text()) for a in ARMS}
    e3 = json.loads((L.out / "e3_after" / "compare.json").read_text())
    return dict(label="T18 dry run: NOT SCORED (pipeline check; development evidence)", policies=pooled,
                validated_cells=cells, validation_s=time.time() - t0,
                e3_before_after=e3["before_after"], train={a: dict(policy_sha256=want[a], wall_s=t["wall_s"],
                                                                   realized_startup_share=t["realized_startup_share"])
                                                           for a, t in trains.items()},
                eval_cell_wall_s=json.loads((L.out / "eval" / "cells.json").read_text())["wall_s"], verdicts=verdicts(L))


def report_text(rep):
    v = rep["verdicts"]
    L = [rep["label"], f"PIPELINE: {v['pipeline']}", f"START GATE: {v['start_gate']} ({v['start_gate_detail']})",
         "wall time per stage: " + ", ".join(f"{n} {w:.0f} s" if w is not None else f"{n} -" for n, w in v["wall_s"].items())]
    for k, x in rep["policies"].items():
        L.append(f"  {k}: falls {x['falls']} in {x['exposure_s']:.0f} s ({x['rate_per_1000s']:.2f} per 1000 s); speed_ratio {x['speed_ratio']:.3f}; "
                 f"track_per_step {x['track_per_step']:.4f}; within 40 rows {x['falls_within_40_rows']}")
    L.append("  E3 before -> after (pass): " + ", ".join(f"{k} {a}->{b}" for k, (a, b) in rep["e3_before_after"].items()))
    return "\n".join(L)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("init")
    i.add_argument("out", type=Path)
    i.add_argument("--approval-log", required=True, help=f"copy of decisions-log.ai.md with one '{APPROVES}' row, or 'none'")
    i.add_argument("--approval-date", default=None)
    i.add_argument("--approval-time", default=None)
    i.add_argument("--rule-record", default=None, help="'YYYY-MM-DD HH:MM ...': the dated record that froze the settings")
    i.add_argument("--start-gate-record", default=None, help="'YYYY-MM-DD HH:MM ...': the record that the start passed both frictions")
    i.add_argument("--start-gate-evidence", default=None, help="folder of the start's confirmation score files "
                   "(default: the registered folder of the qualified start)")
    i.add_argument("--rsl-root", default=None)
    for name in INPUTS:
        i.add_argument(f"--{name.replace('_', '-')}", default=None)
    S = SETTINGS
    for k in ("probe_seed", "probe_steps", "batch_seed", "batch_steps", "refit_iterations", "refit_seed", "ppo_iterations", "ppo_seed"):
        i.add_argument(f"--{k.replace('_', '-')}", type=int, default=S[k], help="(C)")
    i.add_argument("--refit-lr", type=float, default=S["refit_lr"], help="(C)")
    i.add_argument("--ppo-gate", type=lambda x: [v for v in x.split(",") if v], default=S["ppo_gate"], help="(C) '' = none")
    i.add_argument("--start-bank", default=S["start_bank"], choices=("t16", "pooled"), help="(C)")
    i.add_argument("--run-f", type=int, default=S["runs"]["F18"], help="(C) frozen arm run ID")
    i.add_argument("--run-u", type=int, default=S["runs"]["U18"], help="(C) updated arm run ID")
    i.add_argument("--eval-seeds", type=t16._ints, default=S["eval_seeds"], help="(C)")
    i.add_argument("--eval-frictions", type=t16._floats, default=S["eval_frictions"], help="(C)")
    for name in ("plan", "status", "verdict"):
        sub.add_parser(name).add_argument("out", type=Path)
    r = sub.add_parser("run")
    r.add_argument("out", type=Path)
    r.add_argument("--until", default=None, choices=[s for s, _ in STAGES])
    r.add_argument("--retry", default=None, choices=[s for s, _ in STAGES])
    a = p.parse_args(argv)
    try:
        if a.cmd == "init":
            paths = {k: getattr(a, k) for k in INPUTS}
            settings = {k: getattr(a, k) for k in SETTINGS if hasattr(a, k)}
            settings["runs"] = dict(F18=a.run_f, U18=a.run_u)
            appr = None if a.approval_log == "none" else dict(log=a.approval_log, date=a.approval_date, time=a.approval_time)
            man = T18Launch.init(a.out, appr, paths, settings, a.rule_record, a.start_gate_record, rsl_root=a.rsl_root,
                                 start_gate_evidence_dir=a.start_gate_evidence)
            print(f"[t18] launch folder {a.out}; HEAD {man['head']}; GPU stages "
                  f"{'allowed' if man['gpu_allowed'] else 'NOT allowed (no T18 approval row)'}; PYTHONPATH {man['pythonpath']}")
            return 0
        L = T18Launch(a.out)
        if L.manifest is None:
            raise StageError(f"{a.out} has no launch_manifest.json (run init first)")
        if a.cmd == "plan":
            print(L.plan_text())
            return 0
        if a.cmd == "status":
            print(L.table())
            return 0
        if a.cmd == "verdict":
            v = verdicts(L)
            print(f"PIPELINE: {v['pipeline']}\nSTART GATE: {v['start_gate']} ({v['start_gate_detail']})\n{L.table()}")
            return 0
        res = L.run(until=a.until, retry=a.retry)
        print(L.table())
        print(f"[t18] {res}")
        return 0 if res in ("complete", "stopped") else 1
    except StageError as e:
        print(f"[t18] ERROR: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
