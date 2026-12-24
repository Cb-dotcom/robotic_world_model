# SPDX-License-Identifier: BSD-3-Clause
"""Run the unchanged recorder or the unchanged fall test with a side load and / or with many robots.

  go2_condition_run.py record [--side-load-kg 2] <arguments of record_pre_reset_transitions.py>
  go2_condition_run.py eval [--side-load-kg 2] <arguments of eval_episode_stats.py>

The original script runs from its own file (its hash stays valid) in a child process. Hooks are set right after the
simulator has started: the load (side_load.py) goes into the environment config, and the result gets extra fields.
  record: `side_load` in the metadata of the .npz and in its .json
  eval:   `summary.side_load` and `summary.run` (time, GPU memory, fewest completed episodes of a robot) in *_summary.json
The parent process checks the files and prints `[condition] EXIT 0` or `EXIT 1`. The simulator can hide the exit code of
a crash, so trust only this line. An error ends the child at once, before the simulator is closed: that close can hang.

Fall test sizes: 32, 1024 or 4096 robots, 20 s episodes. --num_steps must cover two full episodes (2,000 steps of 0.02 s).
Every episode ends after 1,000 steps at the latest, so each robot then completes at least two episodes.

What depends on the number of robots in eval_episode_stats.py (read in the code, not measured in the simulator):
  - no warm-up and no exclusion: the first episode counts. All robots start at the same moment in every size
  - the random body mass is drawn once per robot: 32 robots test only 32 bodies. Falls of one robot belong together
  - the number of steps sets the share of first episodes: 1 of 10 in the old test (32 x 10,000), 1 of 2 at 2,000 steps
  - unfinished episodes at the end add time but no fall. With 2,000 steps only robots that fell have one
  - the Poisson interval in the summary treats all falls as independent; go2_big_test_compare.py does not
  - a command curriculum would depend on all robots: a task with an active curriculum is refused
  - the floor is one endless plane: no terrain levels. The same seed gives other draws for another number of robots
  - memory: about 32 bytes for each robot and step in one Python list (0.26 GB for 4096 x 2,000); CSV about 0.2 KB a row

GPU memory: `device_used_peak_gb` is the memory in use on the whole card, all programs together, so other users of a
shared card count too. `device_used_before_env_gb` already contains the started simulator. shortcut: sampled every 20
steps, use nvidia-smi beside the run if short peaks matter.

Open points: "two full episodes for each robot" is read as time for two 20 s episodes; a robot that falls has shorter
ones. The load arguments mean the same as in go2_branch_record.py, but the method differs (see side_load.py).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
import time
import traceback

START = time.time()
HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parent / "model_based" / "analysis"
SCRIPTS = dict(record="record_pre_reset_transitions.py", eval="eval_episode_stats.py")
SEALED = re.compile(r"(?<![a-z0-9])t15(?![0-9])|holdout|sealed|anymal", re.I)
SIZES, EPISODE_S, FULL_EPISODES, STEP_DT = (32, 1024, 4096), 20.0, 2, 0.02
CHILD = "GO2_CONDITION_CHILD"

import side_load  # noqa: E402  (same folder, as cli_args for the original scripts)


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    p.add_argument("mode", choices=sorted(SCRIPTS))
    side_load.add_args(p)
    p.add_argument("--task", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--num_envs", type=int, required=True)
    p.add_argument("--num_steps", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", type=Path, help="record: the .npz file")
    p.add_argument("--out_csv", type=Path, help="eval: the .csv file")
    opt, rest = p.parse_known_args(argv)
    for text in argv + [str(Path(x).resolve()) for x in (opt.checkpoint, opt.out, opt.out_csv) if x]:
        if SEALED.search(text):
            p.error(f"refused: {text} looks like a sealed set or an ANYmal task")
    if opt.side_load_kg:
        try:
            side_load.check_request(opt.side_load_kg, opt.side_load_offset_m)
        except ValueError as error:
            p.error(str(error))
    out = opt.out if opt.mode == "record" else opt.out_csv
    if out is None or (opt.out_csv if opt.mode == "record" else opt.out):
        p.error("record needs --out, eval needs --out_csv")
    if out.suffix != (".npz" if opt.mode == "record" else ".csv"):
        p.error("record writes a .npz file, eval a .csv file")
    if opt.mode == "eval":
        need = round(FULL_EPISODES * EPISODE_S / STEP_DT)
        if opt.num_envs not in SIZES:
            p.error(f"--num_envs must be one of {SIZES}")
        if opt.num_steps < need:
            p.error(f"--num_steps {opt.num_steps} gives fewer than {FULL_EPISODES} full episodes per robot (need {need})")
    opt.files = [out, out.with_suffix(".json") if opt.mode == "record" else out.with_name(out.stem + "_summary.json")]
    if any(f.exists() for f in opt.files):
        p.error(f"the output already exists: {opt.files}")
    keep = [f"--task={opt.task}", f"--checkpoint={opt.checkpoint}", f"--num_envs={opt.num_envs}",
            f"--num_steps={opt.num_steps}", f"--seed={opt.seed}", f"--{'out' if opt.mode == 'record' else 'out_csv'}={out}"]
    return opt, keep + rest


# ---------------------------------------------------------------- child: hooks around the original script
def device_used_gb():
    import torch
    if not torch.cuda.is_available():
        return float("nan")
    free, total = torch.cuda.mem_get_info()
    return (total - free) / 1e9


def install(opt, run):
    """Called once, right after the simulator has started and before the original script imports the rest."""
    import gymnasium as gym
    sys.path.insert(0, str(ANALYSIS))
    make = gym.make

    def make_with_condition(task, **kwargs):
        run["device_used_before_env_gb"] = run["device_used_peak_gb"] = device_used_gb()
        if opt.side_load_kg:
            side_load.add_to(kwargs["cfg"], opt.side_load_kg, opt.side_load_offset_m)
        t0 = time.time()
        env = make(task, **kwargs)
        run["build_env_s"] = time.time() - t0
        base = run["base"] = env.unwrapped
        base.close = end_on_error(base.close)
        if opt.side_load_kg:
            side_load.watch_resets(base)
        if opt.mode == "eval":
            if abs(base.max_episode_length_s - EPISODE_S) > 1e-9 or opt.num_steps < FULL_EPISODES * base.max_episode_length:
                raise RuntimeError(f"[condition] episodes of {base.max_episode_length_s} s, {base.max_episode_length} steps: "
                                   f"{opt.num_steps} steps are not {FULL_EPISODES} full episodes of {EPISODE_S} s")
            if base.curriculum_manager.active_terms:
                raise RuntimeError(f"[condition] active curriculum: {base.curriculum_manager.active_terms}")
        return env
    gym.make = make_with_condition

    if opt.mode == "record":
        import pre_reset_transitions as storage

        class Buffer(storage.TransitionBuffer):
            def save(self, path, metadata):
                metadata["side_load"] = side_load.report(run["base"]) if opt.side_load_kg else None    # also in the .json
                super().save(path, metadata)
        storage.TransitionBuffer = Buffer
        return

    import episode_stats
    import numpy as np
    import torch

    class Stats(episode_stats.EpisodeStats):
        def step(self, *args):
            if self._t == 0:
                run["loop_start"] = time.time()
            super().step(*args)
            if self._t % 20 == 0:
                run["device_used_peak_gb"] = max(run["device_used_peak_gb"], device_used_gb())

        def finish(self):
            run["simulate_s"] = time.time() - run["loop_start"]
            super().finish()

        def summary(self):
            done = np.bincount([e["env"] for e in self.episodes if not e["censored"]], minlength=self.n)
            if done.min() < FULL_EPISODES:
                raise RuntimeError(f"[condition] robot {done.argmin()} completed only {done.min()} episodes")
            out = super().summary()
            peak = max(run["device_used_peak_gb"], device_used_gb())
            out["run"] = dict(total_s=time.time() - START, build_env_s=run["build_env_s"], simulate_s=run["simulate_s"],
                              steps_per_s=self._t / run["simulate_s"], device_used_peak_gb=peak,
                              device_used_before_env_gb=run["device_used_before_env_gb"],
                              torch_peak_reserved_gb=torch.cuda.max_memory_reserved() / 1e9
                              if torch.cuda.is_available() else 0.0,
                              fewest_completed_episodes=int(done.min()))
            out["side_load"] = side_load.report(run["base"]) if opt.side_load_kg else None
            return out
    episode_stats.EpisodeStats = Stats


def end(error):
    """End this process now. Nothing of the simulator runs any more, so nothing can hang."""
    if not isinstance(error, SystemExit):
        traceback.print_exception(error)
    code = error.code if isinstance(error, SystemExit) else 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code if isinstance(code, int) else int(code is not None))


def end_on_error(close):
    """The scripts call close() in a `finally`: during an exception end the process instead."""
    def wrapped(*args, **kwargs):
        if sys.exc_info()[1] is not None:
            end(sys.exc_info()[1])
        return close(*args, **kwargs)
    return wrapped


def child(opt, script_args):
    from isaaclab.app import AppLauncher
    init, run = AppLauncher.__init__, {}

    def init_then_install(self, *args, **kwargs):
        init(self, *args, **kwargs)
        self.app.close = end_on_error(self.app.close)
        install(opt, run)
    AppLauncher.__init__ = init_then_install
    script = HERE / SCRIPTS[opt.mode]
    sys.argv = [str(script), *script_args]
    try:
        runpy.run_path(str(script), run_name="__main__")
    except BaseException as error:
        end(error)


# ---------------------------------------------------------------- parent: did it really work?
def check_files(opt):
    missing = [str(f) for f in opt.files if not f.is_file()]
    if missing:
        return f"not written: {missing}"
    result = json.loads(opt.files[1].read_text())
    result = result if opt.mode == "record" else result["summary"]
    load = result["side_load"]
    if opt.side_load_kg and not (load and load["verified"] and load["load_kg"] == opt.side_load_kg):
        return "the result has no verified side load"
    if opt.mode == "eval":
        r = result["run"]
        print(f"[condition] {opt.num_envs} robots x {opt.num_steps} steps: {result['falls']} falls, "
              f"{result['falls_per_1000s']:.3f} per 1000 s; {r['total_s']:.0f} s in total, {r['simulate_s']:.0f} s simulated, "
              f"peak {r['device_used_peak_gb']:.2f} GB in use on the card", flush=True)
    return None


def main(argv):
    opt, script_args = parse(argv)
    if os.environ.get(CHILD) == "1":
        return child(opt, script_args)
    code = subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), *argv],
                          env=dict(os.environ, **{CHILD: "1"})).returncode
    problem = f"the simulator process ended with {code}" if code else check_files(opt)
    if problem:
        print(f"[condition] FAILED: {problem}", flush=True)
    print(f"[condition] EXIT {int(bool(problem))}", flush=True)
    return int(bool(problem))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
