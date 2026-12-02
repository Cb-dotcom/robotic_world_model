#!/usr/bin/env python3
"""T16 (#16, experiment 5c) staged launcher: multi-stage Go2 dataset baseline. Draft 30 Nov 2026; nothing has run.

The D8 launcher's machinery (go2_d8_launch.Launch: clean-tree and same-commit guards, input hashes checked when
consumed, status / resume / retry, gate results vs errors) with T16's stages. go2_d8_launch.py is imported, not
changed. Run from the robotic_world_model root inside the container, from a worktree (never the D8 checkout).
Subcommands:
  init   OUT --approval-log LOG --approval-date D --approval-time T --rule-record "YYYY-MM-DD HH:MM ..." [settings]
         (or --approval-log none: CPU stages only). LOG is a copy of the vault's decisions-log.ai.md; it must hold ONE
         row "| D decision | ... T16 launch approved ... (Charbel, T Rome ...". A D8 row does not approve T16. The row,
         the file's sha256 and the dated frozen-rules record are stored; the row is re-checked before each GPU stage.
         init also records both HEADs, code hashes, every input's sha256 against its expected prefix, that the lane
         run IDs are free (and not D8's 4003 / 4004), and that no recording seed reuses a registered seed.
         --approval-scope smoke: the row must say "T16 record smoke approved" instead; it allows record_smoke only (no
         rule record needed). The PYTHONPATH of every stage subprocess is recorded here: omni.client.lib + --rsl-root
         (default ../rsl_rl_rwm), or D8_PYTHONPATH if set at init; a different D8_PYTHONPATH at run time is refused.
  plan   OUT   prints the settings (C = Charbel freezes it), every stage's commands and the plan §6 wall times
  run    OUT [--until STAGE] [--retry STAGE]
  status OUT
Stages (CPU / GPU):
  import_check      CPU  `import rsl_rl` through the stage wrapper and interpreter must resolve to the recorded
                         rsl_rl_rwm/rsl_rl/__init__.py (file, interpreter and rsl HEAD written); GPU stages need it done
  preflight         CPU  T16 and reused tests (none may be skipped); saved s2 / D7 10 s cells checked
  list_checkpoints  CPU  s2's training checkpoints; stage rule (C): by iteration (50, 250, 500, 1000, 2000, 3999) or
                         by logged return; stages.json (iteration, path, sha256, logged return) written before recording
  record_smoke      GPU  the record stage's recorder on stage 1 (iteration 50), 4 x 200, x0.30, into record_smoke/ (never
                         read by a later stage); trace validated, checkpoint path + sha256 in the metadata
  record            GPU  per stage k: one recording per friction (C: x1.0 seed 500 + k, x0.30 seed 600 + k), 64 x 2500,
                         Go2-Start-v0, 10 s commands; stage probes (C: stages 2 and 4, x0.30, seed 700 + k, 64 x 2000);
                         read-back for every shifted recording; checkpoint sha256 in the metadata; probe counts
  prepare           CPU  go2_multistage_prepare (E22 split per recording, reset rows at 0 N m, startup windows, split
                         check against withheld episodes and probes; normalizer (C): fresh pooled or D2's)
  fit               GPU  D6b's recipe from scratch: per-head reset, 2000 it x 20 x 2048, lr 1e-3, fit seed 2, startup windows
  retrain           GPU  option 1 on calibration 914 (w in 1, 10, 30, 100; false stops <= 0.10); no candidate = gate result
  qualify           CPU  Q1 (round-0 withheld) and Q3 (probe 913) gate PPO (C: the D8 decision 6 rule); Q1b, Q2, Q4 reported
  train             GPU  lane a (run 5001) from s2, 300 it; lane b (run 5002) from scratch, 2500 it; lambda 1, PPO seed
                         1000, s2 reward, warm + startup resets at share q, T16 start bank
  eval              GPU  T16A and T16B at x0.30, 10 s commands, seeds 42 + 43, 32 x 10,000
  score             CPU  analysis/go2_t16_score.py: D3 / D7 gate per lane against the saved s2 (219) and D7 (306) cells
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time

MB = Path(__file__).resolve().parent
if str(MB) not in sys.path:
    sys.path.insert(0, str(MB))

import go2_d8_launch as d8  # noqa: E402
from go2_d8_launch import AN_REL, DATED, MB_REL, RSL_REL, TASK, StageError, StageGate, now, sha256  # noqa: E402

STAGES = (("import_check", "cpu"), ("preflight", "cpu"), ("list_checkpoints", "cpu"), ("record_smoke", "gpu"),
          ("record", "gpu"), ("prepare", "cpu"), ("fit", "gpu"), ("retrain", "gpu"), ("qualify", "cpu"), ("train", "gpu"), ("eval", "gpu"), ("score", "cpu"))
CODE = [f"{MB_REL}/{f}" for f in ("go2_t16_launch.py", "go2_d8_launch.py", "go2_multistage_prepare.py",
                                    "go2_startup_prepare.py", "go2_d8_prepare.py", "go2_round0_prepare.py",
                                    "fit_world_model_go2_pilot_segments.py", "refit/fit_reset_per_head.py", "e1_train.py",
                                    "policy_training.py", "train.py", "p15_train.py", "go2_study.py", "run_provenance.py",
                                    "envs/base.py", "envs/go2_flat.py")] + \
       [f"{AN_REL}/{f}" for f in ("go2_t16_score.py", "go2_d8_score.py", "go2_d8_references.py", "go2_stop_retrain.py",
                                    "go2_d2_qualify.py", "go2_d6_startup_check.py", "go2_startup_hazard.py",
                                    "go2_d3_fall_timing.py", "fall_rate.py", "episode_stats.py", "pre_reset_transitions.py")] + \
       [f"{RSL_REL}/{f}" for f in ("eval_episode_stats.py", "record_pre_reset_transitions.py", "friction_shift.py")]
TESTS = [f"{AN_REL}/tests/{t}" for t in ("test_go2_t16_launch.py", "test_go2_multistage_prepare.py", "test_go2_t16_score.py",
                                           "test_go2_startup_prepare.py", "test_go2_d8_prepare.py", "test_go2_d8_score.py",
                                           "test_go2_d8_references.py", "test_go2_stop_retrain.py",
                                           "test_go2_startup_resets.py", "test_go2_startup_fit.py", "test_go2_d2_qualify.py",
                                           "test_go2_d6_startup_check.py", "test_warm_resets.py",
                                           "test_policy_training_log.py")]
S2_RUN = "logs/rsl_rl/unitree_go2_flat/2026-11-15_23-53-53_start_unitree_s2"
# inputs: name -> (default path, expected sha256 prefix; run-log)
INPUTS = {
    "s2_policy": (f"{S2_RUN}/model_3999.pt", "bb9d1241"),
    "round0": ("logs/p2/go2_round0_1118/round0_s2_seed101.npz", "3e7ce462"),
    "r0_withheld": ("logs/p2/a4_d6b_1123/data/r0/withheld.json", None),     # Q1's round-0 withheld episodes (D2 = D6b)
    "d2_norm": ("logs/p2/a4_d2_1121/data/go2_norm.npz", "a3a5c954"),
    "calibration_914": ("logs/p2/a4_d1_cal3/probe.npz", "62e20429"),
    "probe_913": ("logs/p2/a4_d1_probe3/probe.npz", "0acfd1b1"),
    "e16_asset": ("logs/p2/v6w2_rest_1118/e16_s2_check.npz", None),
}
REF_PREFIX = dict(D7="38e4805e", S2="bb9d1241")       # the saved cells' checkpoints (go2_d8_references --expect-ckpt)
# (C) = a proposal of t16_plan_1130.md that Charbel freezes in the decisions-log row; every one is an init option
SETTINGS = dict(
    s2_run=S2_RUN, stage_rule="iteration", stage_iterations=[50, 250, 500, 1000, 2000, 3999],
    return_fractions=[0.10, 0.25, 0.50, 0.75, 0.90], return_tag="Train/mean_reward",
    record_frictions=[1.0, 0.30], record_seed_bases=[500, 600], envs_record=64, record_steps=2500,
    probe_stages=[2, 4], probe_seed_base=700, probe_steps=2000, leave_out_stage=None,
    normalizer="fresh", fit_seed=2, fit_iterations=2000, fit_lr=1e-3, ppo_gate=["Q1", "Q3"],
    runs=dict(a=5001, b=5002), lane_iterations=dict(a=300, b=2500), ppo_seed=1000, penalty_weight=-1.0,
    friction=0.30, eval_seeds=[42, 43], eval_envs=32, eval_steps=10000,
    # fixed (not (C)): references and the realized startup-share tolerance (D8's)
    s2_falls_10s=219, d7_falls_10s=306, startup_share_tolerance=0.05)
CHOICE = {"stage_rule", "stage_iterations", "return_fractions", "record_frictions", "record_seed_bases", "envs_record",
          "record_steps", "probe_stages", "probe_seed_base", "probe_steps", "leave_out_stage", "normalizer", "fit_seed",
          "fit_iterations", "fit_lr", "ppo_gate", "runs", "lane_iterations", "ppo_seed", "penalty_weight", "friction",
          "eval_seeds"}
RESERVED_RUNS = {4003, 4004}                          # D8's F8 / U8, reserved even if D8 stops before training
RESERVED_SEEDS = {42, 43, 101, 102, 103, 104, 202, 900, 911, 912, 913, 914, 915, 916}
GATES = ("Q1", "Q1b", "Q2", "Q3", "Q4")
LANE_TAG = dict(a="T16A", b="T16B")
APPROVES = dict(launch="T16 launch approved", smoke="T16 record smoke approved")
OMNI = "/isaac-sim/kit/extscore/omni.client.lib"
IMPORT_CHECK = "import rsl_rl, sys; print('rsl_rl_file=' + rsl_rl.__file__); print('python=' + sys.executable)"
SMOKE = dict(envs=4, steps=200, seed=999)             # seed outside every recording and registered seed; data never used
SMOKE_ARRAYS = ("state", "next_state", "action", "done", "terminated", "time_out", "contact", "command", "reward_terms",
                "metadata")
# shortcut: the plan §6 wall times for the default settings, not rescaled when a (C) value changes
ESTIMATE = dict(import_check="~10 s CPU", record_smoke="~2-4 min GPU (one simulator start-up, 4 x 200 steps)",
                preflight="~2-5 min CPU (tests, reference check; not in plan §6)", list_checkpoints="~1 min CPU",
                record="~25-35 min GPU (12 recordings 64 x 2500 + 2 stage probes 64 x 2000)", prepare="~10-20 min CPU",
                fit="~1.5-2.8 h GPU (D6 89 min ... G0 166 min)", retrain="~5 min GPU", qualify="~10 min CPU",
                train="~2.4-2.5 h GPU (lane a 6-9 min; lane b ~2.3 h)", eval="~10-40 min GPU (4 cells)",
                score="~1 min CPU")
TOTAL = "total ~5-6.5 h GPU (one overnight queue) + ~0.5 h CPU; +~77 min if s2's checkpoints are missing (plan §1)"


def approval_row(log, date, time_, scope="launch"):
    """The decisions-log row that approves the T16 launch (scope launch) or only the recorder smoke (scope smoke)."""
    what = APPROVES[scope]
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date or "") or not re.fullmatch(r"\d{2}:\d{2}", time_ or ""):
        raise StageError("approval date / time must be YYYY-MM-DD and HH:MM")
    rows = [l for l in Path(log).read_text().splitlines()
            if l.startswith(f"| {date} decision |") and what in l and f"(Charbel, {time_} Rome" in l]
    if len(rows) != 1:
        raise StageError(f"{log}: expected one row '| {date} decision | ... {what} ... (Charbel, {time_} "
                         f"Rome ...', found {len(rows)}")
    return rows[0]


def n_stages(s):
    return len(s["stage_iterations"]) if s["stage_rule"] == "iteration" else len(s["return_fractions"]) + 1


def rec_tag(friction, k):
    return f"f{round(friction * 100):03d}k{k}"


def recordings(s):
    """[(tag, stage k, friction, seed, steps, kind)] in recording order: per stage every friction, then the probes."""
    out = [(rec_tag(f, k), k, f, base + k, s["record_steps"], "fit")
           for k in range(1, n_stages(s) + 1) for f, base in zip(s["record_frictions"], s["record_seed_bases"])]
    out += [(f"p{k}", k, s["friction"], s["probe_seed_base"] + k, s["probe_steps"], "probe") for k in s["probe_stages"]]
    return out


def check_settings(s, root="."):
    """Refuses settings that would collide with D8 or registered data, before anything is written."""
    if s["stage_rule"] not in ("iteration", "return"):
        raise StageError("stage rule must be iteration or return")
    K = n_stages(s)
    if s["stage_rule"] == "iteration" and s["stage_iterations"] != sorted(set(s["stage_iterations"])):
        raise StageError("stage iterations must be distinct and increasing")
    fr = s["record_frictions"]
    if len(fr) != len(s["record_seed_bases"]) or len(set(rec_tag(f, 1) for f in fr)) != len(fr) or \
            not all(0 < f <= 1 for f in fr):
        raise StageError("record frictions: distinct values in (0, 1], one seed base each")
    if not set(s["probe_stages"]) <= set(range(1, K + 1)) or \
            (s["leave_out_stage"] is not None and s["leave_out_stage"] not in range(1, K + 1)):
        raise StageError(f"probe stages / left-out stage must be in 1..{K}")
    seeds = [r[3] for r in recordings(s)]
    if len(set(seeds)) != len(seeds) or set(seeds) & RESERVED_SEEDS:
        raise StageError(f"recording seeds must be distinct and new: {sorted(seeds)} (registered {sorted(RESERVED_SEEDS)})")
    if s["normalizer"] not in ("fresh", "d2"):
        raise StageError("normalizer must be fresh or d2")
    if not s["ppo_gate"] or not set(s["ppo_gate"]) <= set(GATES):
        raise StageError(f"PPO gate must be a non-empty subset of {GATES}")
    runs = s["runs"]
    if set(runs) != {"a", "b"} or runs["a"] == runs["b"] or set(runs.values()) & RESERVED_RUNS:
        raise StageError(f"lane runs must be two distinct IDs, not D8's {sorted(RESERVED_RUNS)}: {runs}")
    busy = sorted(str(d) for r in runs.values() for d in (Path(root) / "logs" / "offline" / "go2_flat").glob(f"*_{r}"))
    if busy:
        raise StageError(f"run IDs already used: {busy}")


def select_stages(available, rule, iterations=(), fractions=(), returns=None):
    """Checkpoint iterations for the stages. iteration: the listed ones (all must exist). return: for each fraction f
    the first saved checkpoint whose logged return (the value at its iteration or the last logged before) reaches
    f x the value at the last checkpoint, then the last checkpoint."""
    available = sorted(set(available))
    if not available:
        raise StageError("no checkpoints (plan §1 fallback: one s2-recipe training run; Charbel decides)")
    if rule == "iteration":
        missing = [i for i in iterations if i not in available]
        if missing:
            raise StageError(f"no checkpoint for iterations {missing}")
        return list(iterations)
    if rule != "return":
        raise StageError(f"unknown stage rule {rule}")
    if not returns:
        raise StageError("the return rule needs the logged returns")
    steps = sorted(returns)

    def at(i):
        prior = [t for t in steps if t <= i]
        return returns[prior[-1]] if prior else None
    final = at(available[-1])
    if final is None or not final > 0:
        raise StageError(f"final logged return {final} is not positive: the fractions are undefined")
    picks = []
    for f in fractions:
        it = next((i for i in available if at(i) is not None and at(i) >= f * final), None)
        if it is None:
            raise StageError(f"no checkpoint reaches {f} x the final return")
        picks.append(it)
    picks.append(available[-1])
    if picks != sorted(set(picks)):
        raise StageError(f"the return rule gives repeated or unordered checkpoints {picks}")
    return picks


def read_returns(run_dir, tag):
    """{step: value} of a scalar in the run's tensorboard file, or None when it cannot be read."""
    files = sorted(Path(run_dir).glob("events.out.tfevents*"))
    if not files:
        return None
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        return None
    vals = {}
    for f in files:
        e = EventAccumulator(str(f), size_guidance={"scalars": 0})
        e.Reload()
        if tag in e.Tags().get("scalars", []):
            vals.update({int(s.step): float(s.value) for s in e.Scalars(tag)})
    return vals or None


class T16Launch(d8.Launch):
    # ------------------------------------------------------------ init
    @staticmethod
    def init(out, approval, paths, settings=None, rule_record=None, root=".", rsl_root=None):
        """approval: None (CPU stages only) or dict(log=path, date=YYYY-MM-DD, time=HH:MM[, scope=launch|smoke])."""
        out, root = Path(out), Path(root)
        rsl_root = Path(rsl_root) if rsl_root else (root / ".." / "rsl_rl_rwm")
        if out.exists():
            raise StageError(f"{out} exists: a T16 launch always starts in a fresh folder")
        head, tracked, untracked = d8.tree_state(root)
        if tracked or untracked:
            raise StageError(f"the tree is not clean (tracked {tracked[:3]}, untracked code {untracked[:3]})")
        rsl = d8.rsl_state(rsl_root)
        s = dict(SETTINGS, **(settings or {}))
        check_settings(s, root)
        approved = None
        if approval is not None:
            scope = approval.get("scope", "launch")
            row = approval_row(approval["log"], approval["date"], approval["time"], scope)
            approved = dict(log=str(approval["log"]), log_sha256=sha256(approval["log"]), row=row,
                            date=approval["date"], time=approval["time"], scope=scope)
            if scope == "launch" and not (rule_record and DATED.match(rule_record)):
                raise StageError("a GPU launch needs the frozen T16 rules: a dated --rule-record 'YYYY-MM-DD HH:MM ...'")
        inputs = {}
        for name, (default, prefix) in INPUTS.items():
            dflt = f"{s['s2_run']}/model_3999.pt" if name == "s2_policy" else default
            p = Path(paths.get(name) or dflt or "")
            if not p.is_file():
                raise StageError(f"input {name}: {p} not found")
            digest = sha256(p)
            if prefix and not digest.startswith(prefix):
                raise StageError(f"input {name}: sha256 {digest[:12]} does not start with {prefix}")
            inputs[name] = dict(path=str(p), sha256=digest)
        refs = Path(paths.get("d7_eval") or "logs/p2/a4_d7_1123b/eval")
        if not refs.is_dir():
            raise StageError(f"saved D7 / s2 evaluations not found: {refs}")
        code = {}
        for rel in CODE:
            if not (root / rel).is_file():
                raise StageError(f"code file missing: {rel}")
            code[rel] = sha256(root / rel)
        out.mkdir(parents=True)
        (out / "status").mkdir()
        (out / "inputs.sha256").write_text("".join(f"{v}  {k}\n" for k, v in code.items()))
        man = dict(protocol="T16 multi-stage Go2 dataset baseline (experiment 5c; plan of 30 Nov 2026)", created_utc=now(),
                   head=head, approval=approved, gpu_allowed=approved is not None, rule_record=rule_record,
                   rsl_rl_rwm=dict(path=str(rsl_root.resolve()), head=rsl), inputs=inputs, d7_eval=str(refs),
                   pythonpath=os.environ.get("D8_PYTHONPATH", f"{OMNI}:{rsl_root.resolve()}"),
                   code_sha256=code, settings=s)
        (out / "launch_manifest.json").write_text(json.dumps(man, indent=1))
        return man

    # ------------------------------------------------------------ guards, status, running (D8's, with T16's stages)
    def check_approval(self):
        a = self.manifest["approval"]
        if a is None:
            raise StageError("no approval record")
        if approval_row(a["log"], a["date"], a["time"], a["scope"]) != a["row"]:
            raise StageError("the approval row changed since launch")

    def _write_status(self, stage, rec):
        self.status_path(stage).write_text(json.dumps(rec, indent=1))
        with (self.out / "queue.log").open("a") as f:
            wall = f" ({rec['wall_s']:.0f} s)" if rec.get("wall_s") is not None else ""
            note = f": {rec['note']}" if rec.get("note") else ""
            f.write(f"{now()} [t16 {stage}] {rec['state']}{note}{wall}\n")

    def gpu_wait(self, need_mb, what):
        while self.gpu_free_mb() < need_mb:
            with (self.out / "queue.log").open("a") as f:
                f.write(f"{now()} [t16] waiting for {need_mb // 1024} GiB GPU before {what}\n")
            self.sleep(300)

    def run(self, until=None, retry=None, stages=None):
        table = stages or {name: getattr(self, f"stage_{name}") for name, _ in STAGES}
        kinds = dict(STAGES)
        for name, kind in STAGES:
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
            if kinds[name] == "gpu" and not (self.manifest["gpu_allowed"] and
                                             (self.manifest["approval"]["scope"] == "launch" or name == "record_smoke")):
                return f"needs_approval:{name}"
            if kinds[name] == "gpu" and (self.status("import_check") or {}).get("state") != "done":
                return f"needs_import_check:{name}"
            self.guard()
            if kinds[name] == "gpu":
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
        for name, kind in STAGES:
            r = self.status(name) or {}
            rows.append(f"{name:17s} {kind:3s} {r.get('state', '-'):12s} "
                        f"{(str(round(r['wall_s'])) + ' s') if r.get('wall_s') is not None else '':>9s}  {r.get('note') or ''}")
        return "\n".join(rows)

    def pythonpath(self):
        """The PYTHONPATH recorded at init; D8_PYTHONPATH may only repeat it."""
        pp, env = self.manifest["pythonpath"], os.environ.get("D8_PYTHONPATH")
        if env is not None and env != pp:
            raise StageError(f"D8_PYTHONPATH={env} is not the launch's recorded PYTHONPATH {pp}")
        return pp

    def _run_cmd(self, cmd, log, gpu):
        # D8's wrapper with the recorded PYTHONPATH (D8's root/../rsl_rl_rwm ignores --rsl-root in a worktree)
        env = dict(os.environ, PYTHONUNBUFFERED="1", CUDA_VISIBLE_DEVICES="0" if gpu else "", PYTHONPATH=self.pythonpath())
        with open(log, "w") as f:
            return subprocess.run(cmd, cwd=self.root, stdout=f, stderr=subprocess.STDOUT, env=env).returncode

    # ------------------------------------------------------------ commands
    def stage_checkpoints(self):
        """{k: path}: from stages.json once list_checkpoints ran; before that the iteration rule's paths or placeholders."""
        p = self.out / "list_checkpoints" / "stages.json"
        if p.is_file():
            return {r["k"]: r["path"] for r in json.loads(p.read_text())["stages"]}
        if self.S("stage_rule") == "iteration":
            return {k: f"{self.S('s2_run')}/model_{it}.pt" for k, it in enumerate(self.S("stage_iterations"), 1)}
        return {k: f"{{stage_{k}_checkpoint}}" for k in range(1, n_stages(self.manifest["settings"]) + 1)}

    def norm(self):
        return str(self.out / "prepare" / "data" / "go2_norm.npz") if self.S("normalizer") == "fresh" else self.inp("d2_norm")

    def commands(self):
        o, PY, S = self.out, self.py(), self.S
        data, rec = o / "prepare" / "data", o / "record"
        wm, wms = o / "fit" / "t16_wm_seed2.pt", o / "retrain" / "run" / "t16s_wm_seed2.pt"
        ck = self.stage_checkpoints()
        recs = recordings(self.manifest["settings"])
        out_k = S("leave_out_stage")
        fit_recs = [r for r in recs if r[5] == "fit" and r[1] != out_k]
        held_recs = [r for r in recs if r[5] == "probe" or r[1] == out_k]
        probes = [r for r in recs if r[5] == "probe"]

        def record(ck_path, friction, seed, envs, steps, out):          # the one recorder command (record_smoke = record)
            return [PY, f"{RSL_REL}/record_pre_reset_transitions.py", "--task", TASK, "--checkpoint", ck_path,
                    "--num_envs", envs, "--num_steps", steps, "--seed", seed, "--cmd_resample_s", "10",
                    "--friction-scale", friction, "--headless", "--out", out]

        def train(lane):
            init = ["--init-policy-checkpoint", self.inp("s2_policy")] if lane == "a" else []
            return [PY, f"{MB_REL}/e1_train.py", "--wm-checkpoint", wms, "--penalty-weight", S("penalty_weight"),
                    "--reward-contract", "s2", "--asset-trace", self.inp("e16_asset"), "--start-data", data / "start_data",
                    *init, "--max-iterations", S("lane_iterations")[lane], "--startup-resets", data / "reset_states.npz",
                    "--startup-share", "{q}", "paper_warm", S("runs")[lane], "go2_flat", "--seed", S("ppo_seed")]
        cmds = {
            "import_check": [[PY, "-c", IMPORT_CHECK]],
            "preflight": [[PY, "-m", "pytest", "-q", *TESTS],
                          [PY, f"{AN_REL}/go2_d8_references.py", "--ref", self.manifest["d7_eval"], "--friction", S("friction"),
                           "--cmd", "10", "--expect-ckpt", f"D7={REF_PREFIX['D7']}", "--expect-ckpt", f"S2={REF_PREFIX['S2']}",
                           "--expect-falls", f"D7:10={S('d7_falls_10s')}", "--expect-falls", f"S2:10={S('s2_falls_10s')}",
                           "--out", o / "preflight" / "references.json"]],
            "list_checkpoints": [["(in-process)", "list", f"{S('s2_run')}/model_*.pt", "rule", S("stage_rule"),
                                  "->", o / "list_checkpoints" / "stages.json"]],
            "record_smoke": [record(ck[1], S("friction"), SMOKE["seed"], SMOKE["envs"], SMOKE["steps"],
                                    o / "record_smoke" / "smoke.npz")],
            "record": [record(ck[k], f, seed, S("envs_record"), steps, rec / f"{tag}.npz")
                       for tag, k, f, seed, steps, _ in recs] +
                      [[PY, f"{MB_REL}/go2_d8_prepare.py", "probe-counts", "--probe", rec / f"{tag}.npz",
                        "--out", rec / f"{tag}_counts.json"] for tag, *_ in recs],
            "prepare": [[PY, f"{MB_REL}/go2_multistage_prepare.py",
                         *[x for r in fit_recs for x in ("--source", f"{r[0]}:{r[0]}:{rec / (r[0] + '.npz')}")],
                         *[x for r in held_recs for x in ("--probe", rec / f"{r[0]}.npz")],
                         "--reset-torque", "zero", "--normalizer", "fresh" if S("normalizer") == "fresh" else "none",
                         "--out", data]],
            "fit": [[PY, f"{MB_REL}/refit/fit_reset_per_head.py", "--config", "go2_flat", "--data", data / "segments",
                     "--output", wm, "--norm_stats", self.norm(), "--seed", S("fit_seed"), "--iterations", S("fit_iterations"),
                     "--num_mini_batches", "20", "--mini_batch_size", "2048", "--lr", S("fit_lr"), "--weight_decay", "0",
                     "--max_grad_norm", "1", "--termination_loss_weight", "1", "--termination_pos_weight", "1",
                     "--lazy_windows", "--save_interval", "500", "--skip_short_segments",
                     "--startup_segments", data / "startup.json", "--device", "cuda:0"]],
            "retrain": [[PY, f"{AN_REL}/go2_stop_retrain.py", "--wm", wm, "--norm", self.norm(), "--segments", data / "segments",
                         "--calibration", self.inp("calibration_914"), "--out", o / "retrain" / "run", "--device", "cuda:0",
                         "--model-name", "t16s_wm_seed2.pt"]],
            "qualify": [[PY, f"{AN_REL}/go2_d2_qualify.py", "--wm", wms, "--norm", self.norm(), "--round0", self.inp("round0"),
                         "--r0-withheld", self.inp("r0_withheld"), "--probe", self.inp("probe_913"), "--out", o / "qualify" / "q"],
                        [PY, f"{AN_REL}/go2_d6_startup_check.py", "--wm", wms, "--norm", self.norm(),
                         "--probe", f"s2_913={self.inp('probe_913')}",
                         "--withheld", f"r0_withheld={self.inp('round0')}:{self.inp('r0_withheld')}",
                         *[x for t, *_ in probes for x in ("--descriptive", f"{t}={rec / (t + '.npz')}")],
                         "--out", o / "qualify" / "startup", "--reset-torque", "zero"]],
            "train": [train("a"), train("b")],
            "eval": [[PY, f"{RSL_REL}/eval_episode_stats.py", "--task", TASK, "--checkpoint", f"{{{LANE_TAG[lane]}_policy}}",
                      "--num_envs", S("eval_envs"), "--num_steps", S("eval_steps"), "--seed", s, "--std", ".5",
                      "--cmd_resample_s", "10", "--friction-scale", S("friction"), "--headless",
                      "--out_csv", o / "eval" / f"{LANE_TAG[lane]}_cmd10_s{s}" / "episodes.csv"]
                     for lane in ("a", "b") for s in S("eval_seeds")],
            "score": [[PY, f"{AN_REL}/go2_t16_score.py", "--new", o / "eval", "--ref", self.manifest["d7_eval"],
                       "--friction", S("friction"), "--cmd", "10", "--envs", S("eval_envs"), "--steps", S("eval_steps"),
                       "--out", o / "score" / "t16_score.json"]],
        }
        return {k: [[str(x) for x in c] for c in v] for k, v in cmds.items()}

    def plan_text(self):
        s = self.manifest["settings"]
        a = self.manifest["approval"]
        L = [f"T16 launch {self.out}; HEAD {self.manifest['head'][:12]}; GPU stages "
             f"{'allowed (' + a['date'] + ' ' + a['time'] + (', record_smoke only' if a['scope'] == 'smoke' else '') + ')' if self.manifest['gpu_allowed'] else 'NOT allowed (no T16 approval row)'}; "
             f"rule record {self.manifest.get('rule_record')}", "settings (C = to freeze in the decisions-log row):"]
        L += [f"  {'(C) ' if k in CHOICE else '    '}{k} = {json.dumps(v)}" for k, v in s.items()]
        L.append(f"  recordings: {len(recordings(s))} ({', '.join(f'{t}@{seed}' for t, _, _, seed, _, _ in recordings(s))})")
        for stage, cmds in self.commands().items():
            L.append(f"[{stage}] {dict(STAGES)[stage].upper()}; estimate {ESTIMATE[stage]}")
            L += [f"  {shlex.join(c)}" for c in cmds]
        L.append(TOTAL)
        return "\n".join(L)

    # ------------------------------------------------------------ stages (outcomes read from files)
    def stage_import_check(self):
        code, log = self.call("import_check", "import", self.commands()["import_check"][0])
        text = log.read_text(errors="replace")
        got, py = re.findall(r"^rsl_rl_file=(.+)$", text, re.M), re.findall(r"^python=(.+)$", text, re.M)
        want = Path(self.manifest["rsl_rl_rwm"]["path"]) / "rsl_rl" / "__init__.py"
        if len(got) != 1 or Path(got[0]).resolve() != want.resolve():
            raise StageError(f"rsl_rl imported from {got or 'nowhere'}, not the recorded {want} (exit {code}; {log})")
        p = self.out / "import_check" / "import_check.json"
        p.write_text(json.dumps(dict(rsl_rl_file=got[0], python=py[0] if py else None, interpreter=self.py(),
                                     pythonpath=self.pythonpath(), rsl_rl_rwm=self.manifest["rsl_rl_rwm"]), indent=1))
        return [p, log], f"rsl_rl from {got[0]} (rsl_rl_rwm {self.manifest['rsl_rl_rwm']['head'][:12]})"

    def stage_record_smoke(self):
        st = json.loads((self.out / "list_checkpoints" / "stages.json").read_text())["stages"][0]
        ck = self.root / st["path"]
        if sha256(ck) != st["sha256"]:
            raise StageError(f"stage 1 checkpoint {st['path']} changed since list_checkpoints")
        npz = self.out / "record_smoke" / "smoke.npz"
        code, log = self.call("record_smoke", "smoke", self.commands()["record_smoke"][0], gpu=True, need_mb=8192)
        if not npz.is_file():
            raise StageError(f"the recorder wrote no {npz} (exit {code}; {log})")
        if "[friction] verified in the simulator" not in log.read_text(errors="replace"):
            raise StageError(f"no friction read-back in {log}")
        import numpy as np
        if str(MB / "analysis") not in sys.path:
            sys.path.insert(0, str(MB / "analysis"))
        from pre_reset_transitions import validate_trace
        with np.load(npz, allow_pickle=False) as z:
            missing = [k for k in SMOKE_ARRAYS if k not in z.files]
            if missing:
                raise StageError(f"smoke trace lacks {missing}")
            try:
                meta = validate_trace(z)
            except ValueError as e:
                raise StageError(f"smoke trace invalid: {e}") from e
            shape = list(z["state"].shape)
        want = dict(task=TASK, num_envs=SMOKE["envs"], num_steps=SMOKE["steps"], checkpoint=str(ck.resolve()),
                    checkpoint_sha256=st["sha256"])
        got = {k: meta.get(k) for k in want}
        if got != want or shape != [SMOKE["steps"], SMOKE["envs"], 45]:
            raise StageError(f"smoke metadata {got} / state shape {shape} != {want}")
        p = self.out / "record_smoke" / "smoke.json"
        p.write_text(json.dumps(dict(got, iteration=st["iteration"], state_shape=shape,
                                     friction_shift=meta.get("friction_shift"), git_commit=meta.get("git_commit")), indent=1))
        return [npz, log, p], f"stage 1 (iteration {st['iteration']}) recorded {SMOKE['envs']} x {SMOKE['steps']}; trace valid"

    def stage_preflight(self):
        c = self.commands()["preflight"]
        code, log = self.call("preflight", "tests", c[0])
        text = log.read_text()
        if code != 0 or re.search(r"\d+ (failed|error)", text):
            raise StageError(f"tests failed ({log})")
        if re.search(r"\d+ skipped", text):
            raise StageError(f"tests were skipped ({log})")
        self.call("preflight", "references", c[1])
        refs = self.out / "preflight" / "references.json"
        if not refs.is_file():
            raise StageError("the reference check wrote nothing")
        r = json.loads(refs.read_text())
        if not r["ok"] or r["schedules"].get("10", {}).get("status") != "OK":
            raise StageError(f"saved references invalid: {r['problems'][:3]}")
        return [refs, log], "tests passed; saved s2 / D7 10 s cells OK"

    def stage_list_checkpoints(self):
        run_dir = Path(self.S("s2_run"))
        if not run_dir.is_absolute():
            run_dir = self.root / run_dir
        found = {int(m.group(1)): p for p in run_dir.glob("model_*.pt") if (m := re.fullmatch(r"model_(\d+)\.pt", p.name))}
        returns = read_returns(run_dir, self.S("return_tag"))
        picks = select_stages(found, self.S("stage_rule"), self.S("stage_iterations"), self.S("return_fractions"), returns)
        stages = []
        for k, it in enumerate(picks, 1):
            p = found[it]
            at = [returns[t] for t in sorted(returns) if t <= it] if returns else []
            stages.append(dict(k=k, iteration=it, path=str(p.relative_to(self.root) if p.is_relative_to(self.root) else p),
                               sha256=sha256(p), logged_return=at[-1] if at else None))
        if stages[-1]["sha256"] != self.manifest["inputs"]["s2_policy"]["sha256"]:
            raise StageError(f"the last stage {stages[-1]['path']} is not s2 ({self.manifest['inputs']['s2_policy']['sha256'][:12]})")
        res = dict(rule=self.S("stage_rule"), run_dir=str(run_dir), count=len(found), iterations=sorted(found),
                   returns_read=returns is not None, return_tag=self.S("return_tag"), stages=stages)
        p = self.out / "list_checkpoints" / "stages.json"
        p.write_text(json.dumps(res, indent=1))
        return [p], f"{len(found)} checkpoints; stages at iterations {picks}"

    def stage_record(self):
        sha = {r["k"]: r["sha256"] for r in json.loads((self.out / "list_checkpoints" / "stages.json").read_text())["stages"]}
        ck = self.stage_checkpoints()
        for k, path in ck.items():                     # checked when consumed
            if sha256(self.root / path) != sha[k]:
                raise StageError(f"stage {k} checkpoint {path} changed since list_checkpoints")
        import numpy as np
        recs, c = recordings(self.manifest["settings"]), self.commands()["record"]
        outs = []
        for (tag, k, f, *_), cmd, counts in zip(recs, c[:len(recs)], c[len(recs):]):
            npz = self.out / "record" / f"{tag}.npz"
            code, log = self.call("record", tag, cmd, gpu=True, need_mb=8192)
            if not npz.is_file():
                raise StageError(f"the recorder wrote no {npz} (exit {code}; {log})")
            if f != 1.0 and "[friction] verified in the simulator" not in log.read_text(errors="replace"):
                raise StageError(f"no friction read-back in {log}")
            with np.load(npz, allow_pickle=False) as z:
                got = json.loads(str(z["metadata"])).get("checkpoint_sha256")
            if got != sha[k]:
                raise StageError(f"{tag}: recorded checkpoint sha256 {str(got)[:12]} != stage {k} {sha[k][:12]}")
            os.chmod(npz, 0o444)
            self.call("record", f"{tag}_counts", counts)    # descriptive (plan §2: no gate on counts)
            if not (self.out / "record" / f"{tag}_counts.json").is_file():
                raise StageError(f"no probe counts for {tag}")
            outs += [npz, log, self.out / "record" / f"{tag}_counts.json"]
        return outs, f"{len(recs)} recordings ({', '.join(r[0] for r in recs)})"

    def stage_prepare(self):
        self.call("prepare", "prepare", self.commands()["prepare"][0])
        d = self.out / "prepare" / "data"
        if not (d / "manifest.json").is_file() or not (d / "split_check.json").is_file():
            raise StageError("prepare wrote no manifest or split check")
        m = json.loads((d / "manifest.json").read_text())
        if not m["split_check_ok"]:
            raise StageError(f"held-out rows in the outputs: {json.loads((d / 'split_check.json').read_text())['groups']}")
        outs = [d / "manifest.json", d / "split_check.json", d / "reset_states.npz", d / "startup.json",
                d / "start_data" / "start_data.json", d / "segments" / "manifest.csv"]
        if self.S("normalizer") == "fresh":
            if m["outputs"].get("go2_norm_sha256") != sha256(d / "go2_norm.npz"):
                raise StageError("the fresh normalizer is missing or differs from the manifest")
            outs.append(d / "go2_norm.npz")
        return outs, f"{m['segments']} segments; q {m['startup_reset_share']:.4f}; normalizer {self.S('normalizer')}"

    def stage_fit(self):
        wm = self.out / "fit" / "t16_wm_seed2.pt"
        code, log = self.call("fit", "fit", self.commands()["fit"][0], gpu=True, need_mb=12288)
        if not wm.is_file():
            raise StageError(f"the fit wrote no model (exit {code}; {log})")
        if not re.search(r"normalizer loaded from .*" + sha256(self.norm()), log.read_text(errors="replace")):
            raise StageError("the fit did not log the chosen normalizer's hash")
        prov = self.fit_provenance(wm)
        want = dict(iter=self.S("fit_iterations"), b3_reset_per_head=True, init_mode="scratch", normalized=True,
                    seed=self.S("fit_seed"), startup_windows_positive=True)
        if prov != want:
            raise StageError(f"fit checkpoint provenance {prov} != {want}")
        return [wm, log], f"from scratch, {prov['iter']} it, lr {self.S('fit_lr')}, per-head reset, startup windows"

    def stage_retrain(self):
        self.call("retrain", "retrain", self.commands()["retrain"][0], gpu=True, need_mb=4096)
        rec = self.out / "retrain" / "run" / "option1.json"
        if not rec.is_file():
            raise StageError("stop retraining wrote no result")
        r = json.loads(rec.read_text())
        if r.get("chosen_w") is None:
            raise StageGate("no stop-layer weight meets false stops <= 0.10 on calibration 914: T16 stops (no retuning)")
        return [rec, self.out / "retrain" / "run" / "t16s_wm_seed2.pt"], f"w = {r['chosen_w']:g}"

    def stage_qualify(self):
        c = self.commands()["qualify"]
        self.call("qualify", "q1_q3", c[0])
        self.call("qualify", "startup", c[1])
        q = self.out / "qualify" / "q" / "d2_qualify.json"
        s = self.out / "qualify" / "startup" / "startup_check.json"
        if not q.is_file():
            raise StageError("the qualifier wrote nothing")
        res = json.loads(q.read_text())["results"]["rules"]
        got = {k: bool(res[k]["pass"]) for k in ("Q1", "Q1b", "Q2", "Q3")}
        got["Q4"] = json.loads(s.read_text())["q4_pass"] if s.is_file() else None
        gate = self.S("ppo_gate")
        if "Q4" in gate and got["Q4"] is None:
            raise StageError("Q4 gates PPO but the startup check wrote nothing")
        (self.out / "qualify" / "gate.json").write_text(json.dumps(dict(gate=gate, results=got), indent=1))
        if not all(got[k] for k in gate):
            raise StageGate(f"{ {k: got[k] for k in gate} }: T16 stops before PPO (reported {got})")
        return [q, self.out / "qualify" / "gate.json"], f"{'+'.join(gate)} pass; reported {got}"

    def _q(self):
        return json.loads((self.out / "prepare" / "data" / "manifest.json").read_text())["startup_reset_share"]

    def stage_train(self):
        q, outs = self._q(), []
        for cmd, lane in zip(self.commands()["train"], ("a", "b")):
            cmd = [x.replace("{q}", repr(q)) for x in cmd]
            tag, run, n = LANE_TAG[lane], str(self.S("runs")[lane]), self.S("lane_iterations")[lane]
            self.call("train", tag, cmd, gpu=True, need_mb=12288)
            text = (self.out / "train" / f"{tag}.log").read_text(errors="replace")
            done = re.findall(r"^Training completed\. Policy saved to (logs/offline/go2_flat/[^/]+)\.$", text, re.M)
            if len(done) != 1 or not done[0].endswith(f"_{run}"):
                raise StageError(f"{tag}: no unique completion record for run {run}")
            its = [int(i) for i in re.findall(r"Learning iteration (\d+)/\d+", text)]
            if len(its) != n or its != list(range(its[0], its[0] + len(its))):
                raise StageError(f"{tag}: expected {n} consecutive PPO iterations")
            for pat in (r"\[go2\] reward contract s2: 16 terms", rf"\[d6\] startup resets: share {re.escape(repr(q))}",
                        r"warm_start_resets= True"):
                if not re.search(pat, text):
                    raise StageError(f"{tag}: train log lacks '{pat}'")
            frac = [float(x) for x in re.findall(r"Mean episode startup_reset_fraction:\s*([-+0-9.eE]+)", text)]
            mean = sum(frac) / len(frac) if frac else float("nan")
            if len(frac) < n / 2 or not abs(mean - q) <= self.S("startup_share_tolerance"):
                raise StageError(f"{tag}: realized startup-reset share {mean:.4f} over {len(frac)} iterations is not "
                                 f"within {self.S('startup_share_tolerance')} of q = {q}")
            pol = self.root / done[0] / f"policy_{its[-1]}.pt"
            if not pol.is_file():
                raise StageError(f"{tag}: final policy {pol} missing")
            (self.out / "train" / f"{tag}.json").write_text(json.dumps(dict(
                lane=lane, run_dir=str(self.root / done[0]), policy=str(pol), policy_sha256=sha256(pol),
                realized_startup_share=mean, logged_iterations=len(frac), q=q), indent=1))
            outs += [self.out / "train" / f"{tag}.json", self.out / "train" / f"{tag}.log"]
        return outs, "lane a then lane b trained"

    def stage_eval(self):
        pol = {t: json.loads((self.out / "train" / f"{t}.json").read_text())["policy"] for t in LANE_TAG.values()}
        outs = []
        for cmd in self.commands()["eval"]:
            cmd = [x.replace("{T16A_policy}", pol["T16A"]).replace("{T16B_policy}", pol["T16B"]) for x in cmd]
            cell = Path(cmd[cmd.index("--out_csv") + 1]).parent
            cell.mkdir(parents=True, exist_ok=False)
            code, log = self.call("eval", cell.name, cmd, gpu=True, need_mb=8192)
            shutil.copyfile(log, cell / "eval.log")
            if "[friction] verified in the simulator" not in log.read_text(errors="replace"):
                raise StageError(f"no friction read-back in {log}")
            if not (cell / "episodes_summary.json").is_file():
                raise StageError(f"no summary for {cell.name} (exit {code})")
            outs += [cell / "episodes_summary.json", cell / "episodes.csv"]
        return outs, f"{len(outs) // 2} cells"

    def stage_score(self):
        refs = json.loads((self.out / "preflight" / "references.json").read_text())
        for t, pol in refs["schedules"]["10"]["policies"].items():
            for row in pol["per_seed"]:
                cell = Path(self.manifest["d7_eval"]) / f"{t}_cmd10_s{row['seed']}"
                if sha256(cell / "episodes_summary.json") != row["episodes_summary_sha256"] or \
                        sha256(cell / "episodes.csv") != row["episodes_csv_sha256"]:
                    raise StageError(f"saved reference cell changed since preflight: {cell}")
        self.call("score", "score", self.commands()["score"][0])
        p = self.out / "score" / "t16_score.json"
        if not p.is_file():
            raise StageError(f"the scorer wrote nothing (invalid cell? {self.out / 'score' / 'score.log'})")
        return [p, p.with_suffix(".txt")], " | ".join(l for l in p.with_suffix(".txt").read_text().splitlines()
                                                      if l.startswith("GATE"))


def _ints(x):
    return [int(v) for v in x.split(",") if v.strip()]


def _floats(x):
    return [float(v) for v in x.split(",") if v.strip()]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("init")
    i.add_argument("out", type=Path)
    i.add_argument("--approval-log", required=True,
                   help="copy of the vault's decisions-log.ai.md holding the dated 'T16 launch approved' row, or 'none'")
    i.add_argument("--approval-date", default=None, help="YYYY-MM-DD of that row")
    i.add_argument("--approval-time", default=None, help="HH:MM (Rome) of that row")
    i.add_argument("--approval-scope", default="launch", choices=tuple(APPROVES),
                   help="launch: 'T16 launch approved' (all GPU stages); smoke: 'T16 record smoke approved' (record_smoke only)")
    i.add_argument("--rule-record", default=None, help="'YYYY-MM-DD HH:MM ...': the dated record that froze T16's rules")
    i.add_argument("--rsl-root", default=None, help="the rsl_rl_rwm checkout (default ../rsl_rl_rwm)")
    for name in list(INPUTS) + ["d7_eval"]:
        i.add_argument(f"--{name.replace('_', '-')}", default=None)
    S = SETTINGS
    i.add_argument("--s2-run", default=S["s2_run"], help="s2's training folder (checkpoints, tensorboard file)")
    i.add_argument("--stage-rule", default=S["stage_rule"], choices=("iteration", "return"), help="(C)")
    i.add_argument("--stage-iterations", type=_ints, default=S["stage_iterations"], help="(C) iteration rule")
    i.add_argument("--return-fractions", type=_floats, default=S["return_fractions"], help="(C) return rule")
    i.add_argument("--record-frictions", type=_floats, default=S["record_frictions"], help="(C)")
    i.add_argument("--record-seed-bases", type=_ints, default=S["record_seed_bases"], help="(C) seed = base + stage k")
    i.add_argument("--envs-record", type=int, default=S["envs_record"], help="(C)")
    i.add_argument("--record-steps", type=int, default=S["record_steps"], help="(C)")
    i.add_argument("--probe-stages", type=_ints, default=S["probe_stages"], help="(C) '' for none")
    i.add_argument("--probe-seed-base", type=int, default=S["probe_seed_base"], help="(C)")
    i.add_argument("--probe-steps", type=int, default=S["probe_steps"], help="(C)")
    i.add_argument("--leave-out-stage", type=int, default=S["leave_out_stage"], help="(C) a whole stage never fitted")
    i.add_argument("--normalizer", default=S["normalizer"], choices=("fresh", "d2"), help="(C)")
    i.add_argument("--fit-seed", type=int, default=S["fit_seed"], help="(C)")
    i.add_argument("--fit-iterations", type=int, default=S["fit_iterations"], help="(C)")
    i.add_argument("--fit-lr", type=float, default=S["fit_lr"], help="(C)")
    i.add_argument("--ppo-gate", type=lambda x: [v for v in x.split(",") if v], default=S["ppo_gate"], help="(C)")
    i.add_argument("--run-a", type=int, default=S["runs"]["a"], help="(C) lane a run ID")
    i.add_argument("--run-b", type=int, default=S["runs"]["b"], help="(C) lane b run ID")
    i.add_argument("--iterations-a", type=int, default=S["lane_iterations"]["a"], help="(C) lane a, from s2")
    i.add_argument("--iterations-b", type=int, default=S["lane_iterations"]["b"], help="(C) lane b, from scratch")
    i.add_argument("--ppo-seed", type=int, default=S["ppo_seed"], help="(C)")
    i.add_argument("--penalty-weight", type=float, default=S["penalty_weight"], help="(C) -1.0 = lambda 1")
    i.add_argument("--friction", type=float, default=S["friction"], help="(C) scoring friction and stage probes")
    i.add_argument("--eval-seeds", type=_ints, default=S["eval_seeds"], help="(C)")
    for name in ("plan", "status"):
        sub.add_parser(name).add_argument("out", type=Path)
    r = sub.add_parser("run")
    r.add_argument("out", type=Path)
    r.add_argument("--until", default=None, choices=[s for s, _ in STAGES])
    r.add_argument("--retry", default=None, choices=[s for s, _ in STAGES])
    a = p.parse_args(argv)
    try:
        if a.cmd == "init":
            paths = {k: getattr(a, k) for k in list(INPUTS) + ["d7_eval"]}
            settings = {k: getattr(a, k) for k in SETTINGS if hasattr(a, k)}
            settings.update(runs=dict(a=a.run_a, b=a.run_b), lane_iterations=dict(a=a.iterations_a, b=a.iterations_b))
            appr = None if a.approval_log == "none" else dict(log=a.approval_log, date=a.approval_date, time=a.approval_time,
                                                              scope=a.approval_scope)
            man = T16Launch.init(a.out, appr, paths, settings, a.rule_record, rsl_root=a.rsl_root)
            print(f"[t16] launch folder {a.out}; HEAD {man['head']}; GPU stages "
                  f"{'NOT allowed (no T16 approval row)' if not man['gpu_allowed'] else 'allowed (record_smoke only)' if appr['scope'] == 'smoke' else 'allowed'}"
                  f"; PYTHONPATH {man['pythonpath']}")
            return 0
        L = T16Launch(a.out)
        if L.manifest is None:
            raise StageError(f"{a.out} has no launch_manifest.json (run init first)")
        if a.cmd == "plan":
            print(L.plan_text())
            return 0
        if a.cmd == "status":
            print(L.table())
            return 0
        res = L.run(until=a.until, retry=a.retry)
        print(L.table())
        print(f"[t16] {res}")
        return 0 if res in ("complete", "stopped") else 1
    except StageError as e:
        print(f"[t16] ERROR: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
