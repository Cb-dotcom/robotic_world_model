#!/usr/bin/env python3
"""T17 (#17) staged launcher: Go2 data selection, 3 arms x 3 paired fit seeds from D6b on the checked T16 pool.
Draft 5 Dec 2026; nothing has run. go2_d8_launch.Launch's machinery (clean tree, same HEAD, code and input hashes
checked before every stage, status / resume / retry) with T17's stages. Run from the robotic_world_model root of a
clean worktree inside the container. Subcommands:
  init  OUT [--approval-log LOG --approval-date D --approval-time T --protocol-date PD --protocol-time PT] [settings]
        Without --approval-log: CPU stages only. With it, LOG (a copy of the vault decisions-log) must hold ONE row
        "| PD decision | ... T17 protocol frozen ... (Charbel, PT Rome" and ONE row "| D decision | ... T17 fits
        approved ... (Charbel, T Rome" that names the protocol row ("PD PT") and the settings digest printed by `plan`
        ("settings <12 hex>"). Both rows are re-checked before every GPU stage. Every input's sha256 is recorded.
  plan  OUT   settings (C = frozen by the protocol row), settings digest, every stage's commands, time estimates
  run   OUT [--until STAGE] [--retry STAGE]
  status OUT
Stages (CPU / GPU):
  import_check  CPU  rsl_rl resolves to the recorded rsl_rl_rwm (T16's check); GPU stages need it done
  preflight     CPU  the T17 tests (none may be skipped)
  candidates    CPU  go2_t17_select candidates: pool check PASS required; blocks of B rows from the E22 training episodes
  disagreement  CPU  D6b's disagreement per block (torch on CPU): stock, or the #10 fixed perturbation (setting)
  select        CPU  one fit-data folder per (seed, arm): D6b's segments (symlinks) + K selected blocks; compare.json
  fit           GPU  9 fits, seed-major (s1: uniform, curriculum, uncertainty; s2: ...), one at a time, each after every
                     other project GPU job ended: U8's update recipe (warm start from D6b, D2 normalizer, per-head
                     reset, 20 x 2048, lr, iterations); a finished fit is kept on retry (models/<arm>_s<seed>.json)
  score         CPU  go2_t17_score on D6b and the 9 models (scoring episodes, nominal and x0.30 separately)
  verdict       CPU  paired differences and the verdict against the frozen bar
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

MB = Path(__file__).resolve().parent
if str(MB) not in sys.path:
    sys.path.insert(0, str(MB))

import go2_d8_launch as d8  # noqa: E402
import go2_t16_launch as t16  # noqa: E402
from go2_d8_launch import AN_REL, MB_REL, StageError, StageGate, now, sha256  # noqa: E402

STAGES = (("import_check", "cpu"), ("preflight", "cpu"), ("candidates", "cpu"), ("disagreement", "cpu"),
          ("select", "cpu"), ("fit", "gpu"), ("score", "cpu"), ("verdict", "cpu"))
ARMS = ("uniform", "curriculum", "uncertainty")
CODE = [f"{MB_REL}/{f}" for f in ("go2_t17_launch.py", "go2_t16_launch.py", "go2_d8_launch.py", "go2_d8_prepare.py",
                                    "go2_startup_prepare.py", "go2_round0_prepare.py", "refit/fit_reset_per_head.py",
                                    "fit_world_model_go2_pilot_segments.py")] + \
       [f"{AN_REL}/{f}" for f in ("go2_t17_pool_check.py", "go2_t17_select.py", "go2_t17_score.py", "go2_g0_replay.py",
                                    "go2_t10_perturb_check.py",
                                    "replay_wm_events.py", "pre_reset_transitions.py")]
TESTS = [f"{AN_REL}/tests/{t}" for t in ("test_go2_t17_pool_check.py", "test_go2_t17_select.py",
                                           "test_go2_t17_score.py", "test_go2_t10_perturb_check.py",
                                           "test_go2_t17_launch.py")]
D6B = "logs/p2/a4_d6b_1123"
INPUTS = {                                              # name -> (default path, expected sha256 prefix)
    "d6b_model": (f"{D6B}/option1/run/d6s_wm_seed2.pt", "54208372"),
    "d6b_manifest": (f"{D6B}/data/manifest.json", "73ed93f5"),
    "d6b_segments_manifest": (f"{D6B}/data/segments/manifest.csv", None),
    "d6b_startup": (f"{D6B}/data/startup.json", None),
    "d2_norm": ("logs/p2/a4_d2_1121/data/go2_norm.npz", "a3a5c954"),
    "round0": ("logs/p2/go2_round0_1118/round0_s2_seed101.npz", "3e7ce462"),
    "r0_withheld": (f"{D6B}/data/r0/withheld.json", None),
    "pool_check": ("logs/p2/t17_pool_check_1205/pool_check.json", None),     # prefix: --pool-check-sha at init
    "t16_manifest": ("logs/p2/t16_1203/launch_manifest.json", None),
}
# (C) = proposals of the 5 Dec protocol draft (#17); the protocol row freezes them, the approval row names their digest
SETTINGS = dict(t16_out="logs/p2/t16_1203", block=80, k_blocks=4000, fit_seeds=[21, 22, 23], arms=list(ARMS),
                uncertainty_score="stock",          # or "perturbed:<s>": the #10 fixed perturbation (Charbel decides)
                fit_iterations=500, fit_lr=1e-4, num_mini_batches=20, mini_batch_size=2048,
                bar=dict(metric="vxy_rmse_25", condition="shifted", gain=0.10, guard_mean=1.05, guard_each=1.10,
                         separability=0.5))
APPROVES, PROTOCOL = "T17 fits approved", "T17 protocol frozen"
OTHER_GPU = ("[g]o2_t16_launch.py run", "[g]o2_d8_launch.py run", "[r]ecord_pre_reset_transitions", "[e]1_train.py",
             "[e]val_episode_stats", "[f]it_reset_per_head", "[e]s_pilot.py", "[g]o2_d8_qualify_cells.py")
ESTIMATE = dict(import_check="~10 s", preflight="~1-3 min", candidates="~5-15 min (12 recordings)",
                disagreement="~10-40 min CPU (~20 k blocks x 79 steps)", select="~10-20 min (9 folders, ~250 MB each)",
                fit="~15-16 h GPU (9 x 500 it; T16 measured 12.5 s/it on the shared GPU)",
                score="~1-3 h CPU (10 models x 2 conditions)", verdict="~1 s")


def settings_digest(s):
    return hashlib.sha256(json.dumps(s, sort_keys=True).encode()).hexdigest()[:12]


def row(log, date, time_, what):
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date or "") or not re.fullmatch(r"\d{2}:\d{2}", time_ or ""):
        raise StageError("dates / times must be YYYY-MM-DD and HH:MM")
    rows = [l for l in Path(log).read_text().splitlines()
            if l.startswith(f"| {date} decision |") and what in l and f"(Charbel, {time_} Rome" in l]
    if len(rows) != 1:
        raise StageError(f"{log}: expected one row '| {date} decision | ... {what} ... (Charbel, {time_} Rome', found {len(rows)}")
    return rows[0]


def approval_rows(a, digest):
    """(protocol row, approval row); the approval row must name the protocol row's date-time and the settings digest."""
    proto = row(a["log"], a["protocol_date"], a["protocol_time"], PROTOCOL)
    appr = row(a["log"], a["date"], a["time"], APPROVES)
    for need in (f"{a['protocol_date']} {a['protocol_time']}", f"settings {digest}"):
        if need not in appr:
            raise StageError(f"the approval row does not name '{need}'")
    return proto, appr


def perturb_scale(setting):
    """'stock' -> None; 'perturbed:<s>' -> s (> 0)."""
    if setting == "stock":
        return None
    m = re.fullmatch(r"perturbed:([0-9.]+(?:e-?[0-9]+)?)", str(setting))
    if not m or not float(m.group(1)) > 0:
        raise StageError(f"uncertainty_score must be 'stock' or 'perturbed:<s>', not {setting!r}")
    return float(m.group(1))


def fit_order(s):
    return [(seed, arm) for seed in s["fit_seeds"] for arm in s["arms"]]


class T17Launch(d8.Launch):
    @staticmethod
    def init(out, approval, paths, settings=None, root=".", rsl_root=None, pool_check_sha=None):
        out, root = Path(out), Path(root)
        rsl_root = Path(rsl_root) if rsl_root else (root / ".." / "rsl_rl_rwm")
        if out.exists():
            raise StageError(f"{out} exists: a T17 launch always starts in a fresh folder")
        head, tracked, untracked = d8.tree_state(root)
        if tracked or untracked:
            raise StageError(f"the tree is not clean (tracked {tracked[:3]}, untracked code {untracked[:3]})")
        rsl = d8.rsl_state(rsl_root)
        s = dict(SETTINGS, **(settings or {}))
        if sorted(s["arms"]) != sorted(ARMS) or len(set(s["fit_seeds"])) != len(s["fit_seeds"]) or s["k_blocks"] < 1:
            raise StageError("three arms, distinct fit seeds and K >= 1 are required")
        perturb_scale(s["uncertainty_score"])
        digest = settings_digest(s)
        approved = None
        if approval is not None:
            proto, appr = approval_rows(approval, digest)
            approved = dict(approval, log_sha256=sha256(approval["log"]), protocol_row=proto, row=appr)
        inputs = {}
        for name, (default, prefix) in INPUTS.items():
            p = Path(paths.get(name) or default)
            p = p if p.is_absolute() else root / p
            if not p.is_file():
                raise StageError(f"input {name}: {p} not found")
            digest_ = sha256(p)
            want = pool_check_sha if name == "pool_check" else prefix
            if want and not digest_.startswith(want):
                raise StageError(f"input {name}: sha256 {digest_[:12]} does not start with {want}")
            inputs[name] = dict(path=str(p), sha256=digest_)
        pc = json.loads(Path(inputs["pool_check"]["path"]).read_text())
        if not pc.get("ok"):
            raise StageError("the pool check did not pass")
        if approval is not None and not pool_check_sha:
            raise StageError("a GPU launch needs --pool-check-sha (the checked pool named in the protocol row)")
        code = {}
        for rel in CODE:
            if not (root / rel).is_file():
                raise StageError(f"code file missing: {rel}")
            code[rel] = sha256(root / rel)
        out.mkdir(parents=True)
        (out / "status").mkdir()
        (out / "bar.json").write_text(json.dumps(s["bar"], indent=1))
        (out / "inputs.sha256").write_text("".join(f"{v}  {k}\n" for k, v in code.items()))
        man = dict(protocol="T17 (#17) Go2 data selection, 3 arms x 3 paired fit seeds (draft 5 Dec 2026)",
                   created_utc=now(), head=head, approval=approved, gpu_allowed=approved is not None,
                   rsl_rl_rwm=dict(path=str(rsl_root.resolve()), head=rsl), inputs=inputs,
                   pythonpath=os.environ.get("D8_PYTHONPATH", f"{t16.OMNI}:{rsl_root.resolve()}"),
                   code_sha256=code, settings=s, settings_digest=digest, bar_sha256=sha256(out / "bar.json"))
        (out / "launch_manifest.json").write_text(json.dumps(man, indent=1))
        return man

    # ------------------------------------------------------------ guards, status, running
    def check_approval(self):
        a = self.manifest["approval"]
        if a is None:
            raise StageError("no approval record")
        if approval_rows(a, self.manifest["settings_digest"]) != (a["protocol_row"], a["row"]):
            raise StageError("the protocol or approval row changed since launch")
        if sha256(self.out / "bar.json") != self.manifest["bar_sha256"]:
            raise StageError("bar.json changed since launch")

    pythonpath = t16.T16Launch.pythonpath
    stage_import_check = t16.T16Launch.stage_import_check

    def _run_cmd(self, cmd, log, gpu):
        env = dict(os.environ, PYTHONUNBUFFERED="1", WANDB_MODE="offline", CUDA_VISIBLE_DEVICES="0" if gpu else "",
                   PYTHONPATH=self.pythonpath())
        with open(log, "w") as f:
            return subprocess.run(cmd, cwd=self.root, stdout=f, stderr=subprocess.STDOUT, env=env).returncode

    def _write_status(self, stage, rec):
        self.status_path(stage).write_text(json.dumps(rec, indent=1))
        with (self.out / "queue.log").open("a") as f:
            wall = f" ({rec['wall_s']:.0f} s)" if rec.get("wall_s") is not None else ""
            f.write(f"{now()} [t17 {stage}] {rec['state']}{': ' + rec['note'] if rec.get('note') else ''}{wall}\n")

    def other_gpu_jobs(self):
        return [p for p in OTHER_GPU if subprocess.run(["pgrep", "-f", p], capture_output=True).returncode == 0]

    def gpu_wait(self, need_mb, what):
        """One project GPU job at a time: wait while another project GPU job runs, then for free memory."""
        while self.other_gpu_jobs() or self.gpu_free_mb() < need_mb:
            with (self.out / "queue.log").open("a") as f:
                f.write(f"{now()} [t17] waiting before {what}: other jobs {self.other_gpu_jobs()}, need {need_mb // 1024} GiB\n")
            self.sleep(300)

    def run(self, until=None, retry=None, stages=None):
        table = stages or {name: getattr(self, f"stage_{name}") for name, _ in STAGES}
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
            rels = {os.path.relpath(Path(p).resolve(), self.out.resolve()): sha256(p) for p in outputs or []}
            self._write_status(name, dict(stage=name, state=state, started_utc=self.status(name)["started_utc"],
                                          ended_utc=now(), wall_s=time.time() - t0, head=self.manifest["head"],
                                          outputs=rels, note=note))
            if state != "done":
                return f"{state}:{name}"
            if name == until:
                return "stopped"
        return "complete"

    def table(self):
        return "\n".join(f"{n:13s} {k:3s} {(self.status(n) or {}).get('state', '-'):12s} "
                         f"{(self.status(n) or {}).get('note') or ''}" for n, k in STAGES)

    # ------------------------------------------------------------ commands
    def sel_dir(self, arm, seed):
        return self.out / "select" / f"{arm}_s{seed}"

    def commands(self):
        o, PY, S = self.out, self.py(), self.S
        sel, sco = f"{AN_REL}/go2_t17_select.py", f"{AN_REL}/go2_t17_score.py"
        cands, unc = o / "candidates" / "c", o / "disagreement" / "disagreement.npz"
        d6b_data = Path(self.inp("d6b_manifest")).parent
        order = fit_order(self.manifest["settings"])
        model = lambda arm, seed: o / "models" / f"{arm}_s{seed}.pt"                # noqa: E731
        fit = lambda seed, arm: [                                                     # noqa: E731
            PY, f"{MB_REL}/refit/fit_reset_per_head.py", "--config", "go2_flat", "--data", self.sel_dir(arm, seed) / "segments",
            "--output", model(arm, seed), "--norm_stats", self.inp("d2_norm"), "--seed", seed,
            "--iterations", S("fit_iterations"), "--num_mini_batches", S("num_mini_batches"),
            "--mini_batch_size", S("mini_batch_size"), "--lr", S("fit_lr"), "--weight_decay", "0", "--max_grad_norm", "1",
            "--termination_loss_weight", "1", "--termination_pos_weight", "1", "--lazy_windows",
            "--save_interval", S("fit_iterations"), "--skip_short_segments",
            "--startup_segments", self.sel_dir(arm, seed) / "startup.json", "--warm_start",
            "--reference_wm", self.inp("d6b_model"), "--device", "cuda:0"]
        score = lambda tag, wm: [PY, sco, "score", "--wm", wm, "--norm", self.inp("d2_norm"), "--t16-out", S("t16_out"),  # noqa: E731
                                 "--pool-check", self.inp("pool_check"), "--out", o / "score" / "scores" / tag]
        cmds = {
            "import_check": [[PY, "-c", t16.IMPORT_CHECK]],
            "preflight": [[PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", *TESTS]],
            "candidates": [[PY, sel, "candidates", "--t16-out", S("t16_out"), "--pool-check", self.inp("pool_check"),
                            "--block", S("block"), "--out", cands]],
            "disagreement": [[PY, sel, "disagreement", "--candidates", cands, "--wm", self.inp("d6b_model"),
                              "--norm", self.inp("d2_norm"), "--out", unc] +
                             ([] if perturb_scale(S("uncertainty_score")) is None else
                              ["--perturb-scale", perturb_scale(S("uncertainty_score"))])],
            "select": [[PY, sel, "select", "--candidates", cands, "--arm", arm, "--k", S("k_blocks"), "--seed", seed,
                        "--disagreement", unc, "--base-data", d6b_data, "--round0", self.inp("round0"),
                        "--r0-withheld", self.inp("r0_withheld"), "--out", self.sel_dir(arm, seed)] for seed, arm in order] +
                      [[PY, sel, "compare", *[self.sel_dir(a, s_) for s_, a in order], "--candidates", cands,
                        "--disagreement", unc, "--out", o / "select" / "compare.json"]],
            "fit": [fit(seed, arm) for seed, arm in order],
            "score": [score("d6b", self.inp("d6b_model"))] + [score(f"{a}_s{s_}", model(a, s_)) for s_, a in order],
            "verdict": [[PY, sco, "verdict", "--scores", o / "score" / "scores", "--bar", o / "bar.json",
                         "--compare", o / "select" / "compare.json", "--out", o / "verdict" / "v"]],
        }
        return {k: [[str(x) for x in c] for c in v] for k, v in cmds.items()}

    def plan_text(self):
        a = self.manifest["approval"]
        L = [f"T17 launch {self.out}; HEAD {self.manifest['head'][:12]}; GPU stages "
             f"{'allowed (' + a['date'] + ' ' + a['time'] + ')' if a else 'NOT allowed (no T17 approval row)'}",
             f"settings digest: settings {self.manifest['settings_digest']}  (the approval row must name this)",
             "settings (C = frozen by the protocol row):"]
        L += [f"  {'    ' if k == 't16_out' else '(C) '}{k} = {json.dumps(v)}" for k, v in self.manifest["settings"].items()]
        L.append(f"  fits (seed-major): {', '.join(f'{arm}_s{seed}' for seed, arm in fit_order(self.manifest['settings']))}")
        for stage, cmds in self.commands().items():
            L.append(f"[{stage}] {dict(STAGES)[stage].upper()}; estimate {ESTIMATE[stage]}")
            L += [f"  {shlex.join(c)}" for c in cmds]
        return "\n".join(L)

    # ------------------------------------------------------------ stages
    def _tests_ok(self, code, log):
        text = log.read_text(errors="replace")
        if code != 0 or re.search(r"\d+ (failed|error)", text):
            raise StageError(f"tests failed ({log})")
        if re.search(r"\d+ skipped", text):
            raise StageError(f"tests were skipped ({log})")

    def stage_preflight(self):
        code, log = self.call("preflight", "tests", self.commands()["preflight"][0])
        self._tests_ok(code, log)
        return [log], "T17 tests passed, none skipped"

    def stage_candidates(self):
        code, log = self.call("candidates", "candidates", self.commands()["candidates"][0])
        c = self.out / "candidates" / "c"
        if not (c / "candidates.json").is_file():
            raise StageError(f"no candidates (exit {code}; {log})")
        m = json.loads((c / "candidates.json").read_text())
        if m["block"] != self.S("block") or m["count"] < self.S("k_blocks"):
            raise StageError(f"{m['count']} candidates of {m['block']} rows; K = {self.S('k_blocks')}")
        return [c / "candidates.npz", c / "candidates.json", log], f"{m['count']} candidate blocks"

    def stage_disagreement(self):
        code, log = self.call("disagreement", "disagreement", self.commands()["disagreement"][0])
        f = self.out / "disagreement" / "disagreement.npz"
        if not f.is_file():
            raise StageError(f"no disagreement (exit {code}; {log})")
        import numpy as np
        with np.load(f) as z:
            info = json.loads(str(z["info"]))
        if info["wm_sha256"] != self.manifest["inputs"]["d6b_model"]["sha256"]:
            raise StageError("the disagreement was not computed with D6b")
        want = perturb_scale(self.S("uncertainty_score"))
        if info.get("perturb_scale") != want:
            raise StageError(f"disagreement score {info.get('score')} / {info.get('perturb_scale')} != setting {want}")
        return [f, log], f"D6b {info.get('score')} disagreement per block"

    def stage_select(self):
        cmds, outs, windows = self.commands()["select"], [], set()
        for cmd, (seed, arm) in zip(cmds, fit_order(self.manifest["settings"])):
            code, log = self.call("select", f"{arm}_s{seed}", cmd)
            d = self.sel_dir(arm, seed)
            if not (d / "selection.json").is_file():
                raise StageError(f"no selection for {arm} seed {seed} (exit {code}; {log})")
            s = json.loads((d / "selection.json").read_text())
            if s["k"] != self.S("k_blocks") or any(g["found"] for g in s["split_proof"].values()):
                raise StageError(f"{arm} seed {seed}: K {s['k']} or held-out rows {s['split_proof']}")
            windows.add(s["windows"])
            outs += [d / "selection.json", d / "segments" / "t17_sel.csv", d / "segments" / "manifest.csv", log]
        if len(windows) != 1:
            raise StageError(f"unequal window counts across arms: {windows}")
        code, log = self.call("select", "compare", cmds[-1])
        cmp = self.out / "select" / "compare.json"
        if not cmp.is_file():
            raise StageError(f"no comparison (exit {code}; {log})")
        J = json.loads(cmp.read_text())["jaccard"]
        jc = max(v for k, v in J.items() if "curriculum" in k and "uncertainty" in k)
        return outs + [cmp, log], f"{len(outs) // 4} folders, {windows.pop()} windows each; Jaccard curriculum-uncertainty {jc:.3f}"

    def stage_fit(self):
        outs = []
        norm_sha = self.manifest["inputs"]["d2_norm"]["sha256"]
        for cmd, (seed, arm) in zip(self.commands()["fit"], fit_order(self.manifest["settings"])):
            tag = f"{arm}_s{seed}"
            wm, rec = self.out / "models" / f"{tag}.pt", self.out / "models" / f"{tag}.json"
            if rec.is_file() and wm.is_file() and json.loads(rec.read_text())["sha256"] == sha256(wm):
                outs += [wm, rec]                                   # finished before a retry: kept
                continue
            wm.parent.mkdir(exist_ok=True)
            if wm.exists():
                wm.rename(wm.with_suffix(f".pt.unrecorded_{int(time.time())}"))
            code, log = self.call("fit", tag, cmd, gpu=True, need_mb=12288)
            if not wm.is_file():
                raise StageError(f"{tag}: the fit wrote no model (exit {code}; {log})")
            text = log.read_text(errors="replace")
            if not re.search(r"normalizer loaded from .*" + norm_sha, text) or "warm-started from reference WM" not in text:
                raise StageError(f"{tag}: the fit log lacks D2's normalizer hash or the warm start from D6b")
            prov = self.fit_provenance(wm)
            want = dict(iter=self.S("fit_iterations"), b3_reset_per_head=True, init_mode="warm_start", normalized=True,
                        seed=seed, startup_windows_positive=True)
            if prov != want:
                raise StageError(f"{tag}: fit provenance {prov} != {want}")
            sel = json.loads((self.sel_dir(arm, seed) / "selection.json").read_text())
            rec.write_text(json.dumps(dict(tag=tag, arm=arm, seed=seed, sha256=sha256(wm), provenance=prov,
                                           selection_set_sha256=sel["set_sha256"], t17_sel_sha256=sel["t17_sel_sha256"],
                                           log=str(log), finished_utc=now()), indent=1))
            outs += [wm, rec, log]
        return outs, f"{len(fit_order(self.manifest['settings']))} fits from D6b"

    def stage_score(self):
        outs = []
        for cmd in self.commands()["score"]:
            tag = Path(cmd[cmd.index("--out") + 1]).name
            code, log = self.call("score", tag, cmd)
            f = self.out / "score" / "scores" / tag / "score.json"
            if not f.is_file():
                raise StageError(f"{tag}: no score (exit {code}; {log})")
            outs += [f, log]
        return outs, f"{len(outs) // 2} models scored"

    def stage_verdict(self):
        code, log = self.call("verdict", "verdict", self.commands()["verdict"][0])
        f = self.out / "verdict" / "v" / "verdict.json"
        if not f.is_file():
            raise StageError(f"no verdict (exit {code}; {log})")
        v = json.loads(f.read_text())
        return [f, log], f"VERDICT {v['verdict']} ({v['metric']}, {v['condition']})"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("init")
    i.add_argument("out", type=Path)
    i.add_argument("--approval-log", default=None)
    for k in ("approval-date", "approval-time", "protocol-date", "protocol-time"):
        i.add_argument(f"--{k}", default=None)
    i.add_argument("--rsl-root", default=None)
    i.add_argument("--pool-check-sha", default=None, help="sha256 prefix of the checked pool_check.json (protocol row)")
    for name in INPUTS:
        i.add_argument(f"--{name.replace('_', '-')}", default=None)
    i.add_argument("--settings-json", type=Path, default=None, help="(C) values overriding the defaults")
    for name in ("plan", "status"):
        sub.add_parser(name).add_argument("out", type=Path)
    r = sub.add_parser("run")
    r.add_argument("out", type=Path)
    r.add_argument("--until", default=None, choices=[s for s, _ in STAGES])
    r.add_argument("--retry", default=None, choices=[s for s, _ in STAGES])
    a = p.parse_args(argv)
    try:
        if a.cmd == "init":
            appr = None if not a.approval_log else dict(log=a.approval_log, date=a.approval_date, time=a.approval_time,
                                                         protocol_date=a.protocol_date, protocol_time=a.protocol_time)
            settings = json.loads(a.settings_json.read_text()) if a.settings_json else None
            man = T17Launch.init(a.out, appr, {k: getattr(a, k) for k in INPUTS}, settings, rsl_root=a.rsl_root,
                                 pool_check_sha=a.pool_check_sha)
            print(f"[t17] launch folder {a.out}; HEAD {man['head']}; settings {man['settings_digest']}; GPU stages "
                  f"{'allowed' if man['gpu_allowed'] else 'NOT allowed (no T17 approval row)'}")
            return 0
        L = T17Launch(a.out)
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
        print(f"[t17] {res}")
        return 0 if res in ("complete", "stopped") else 1
    except StageError as e:
        print(f"[t17] ERROR: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
