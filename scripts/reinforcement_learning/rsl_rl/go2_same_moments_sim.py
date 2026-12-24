# SPDX-License-Identifier: BSD-3-Clause
"""Simulator part of go2_same_moments.py: one moments file, its five walkers, 16 runs of 50 steps for each moment.

Runs go2_branch_record.py --mode moments (its environment, restore and checks of mass, centre of mass and friction) and replaces three
functions of its library in this process: the test loop (also over walkers), the round (loads the walker first) and the output file.

WHAT DIFFERS BETWEEN THE 16 RUNS: only the noise of the task on the policy's observation, as in the restore test (and the GPU's summation order).
No start error, no action noise, no pushes. Every round sets the seed NOISE_SEED + round; all walkers use the same rounds and the same
seeds. The noise of two walkers is the same until robots reset at different steps, because all robots share one random generator.
TAKING OVER: the state, the previous action, the command and the foot timers are those of the recording. The first action is already the new
walker's. The previous action is part of its first observation. The motors keep nothing else between steps.
COMMAND: held at the value of the start, as in the model. The heading controller and the standing rule of the command term are switched off for the
whole process, and every scored row is checked.
AN ERROR prints its traceback and ends the process at once with exit code 1 (go2_branch_lib.end_on_error); closing the simulator could hang.

Usage: go2_same_moments_sim.py --moments FILE --out NEW [arguments of the simulator, e.g. --headless]   -> OUT/runs_NAME.npz and result.json
runs_NAME.npz [walkers, moments, runs]: max_tilt (deg, up to the end of the first episode), down (max_tilt >= 45), fall_step (terminated: step
1..50, else 0), start_gap; first_obs and first_action [walkers, runs, moments, 48 / 12]; metadata: hashes, seeds.
"""
import json
from pathlib import Path
import runpy
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import go2_branch_lib as lib  # noqa: E402  (no torch before the simulator starts)

NOISE_SEED, DOWN = 15060, 45.0
KINDS = ("1 s before", "0.5 s before", "9 rows before", "20 degrees", "first 20 degrees", "walking")


def install(walkers):
    """walkers: {name: dict(path, sha256)}. Replaces run_round, moments_test and write_runs of go2_branch_lib."""
    real, now, kept = lib.run_round, dict(loaded=None), {}

    def run_round(env, rec, policy, *a, **k):
        import torch
        if now["loaded"] != now["walker"]:                                     # the first round loads the recording's walker again: the same path for all
            path = walkers[now["walker"]]["path"]
            weights = torch.load(path, map_location=env.unwrapped.device, weights_only=False)["model_state_dict"]
            policy.__self__.load_state_dict(weights)                           # act_inference of the actor
            now["loaded"] = now["walker"]
        env.unwrapped.command_manager.get_term("base_velocity")._update_command = lambda: None
        torch.manual_seed(now["seed"])
        return real(env, rec, policy, *a, **k)

    def moments_test(run, m, starts, runs, steps):
        shape = (len(walkers), len(starts), runs)
        out = dict(max_tilt=np.zeros(shape), fall_step=np.zeros(shape, int), start_gap=np.zeros(shape),
                   first_obs=np.zeros((shape[0], runs, shape[1], 48), np.float32), first_action=np.zeros((shape[0], runs, shape[1], 12), np.float32))
        parts = lib.rounds([dict(env=int(m["env"][i]), start=i, row=k, run=r) for r in range(runs) for k, i in enumerate(starts)])
        for w, name in enumerate(walkers):
            now["walker"] = name
            for i, part in enumerate(parts):
                now["seed"] = NOISE_SEED + i
                data = run(jobs=part, steps=steps).data
                for j in part:
                    n, at = j["env"], (w, j["row"], j["run"])
                    end = np.flatnonzero(data["done"][:, n])
                    last = int(end[0]) + 1 if len(end) else steps
                    if not (data["command"][:last, n] == m["command"][j["start"]]).all():
                        raise RuntimeError(f"the command of robot {n} was not held")
                    out["max_tilt"][at] = lib.tilt_deg(data["next_state"][:last, n, 6:9]).max()
                    out["fall_step"][at] = lib.fall_step(data, n)
                    out["start_gap"][at] = np.abs(data["state"][0, n] - m["state"][j["start"]]).max()
                    out["first_obs"][w, j["run"], j["row"]] = data["policy_observation"][0, n]
                    out["first_action"][w, j["run"], j["row"]] = data["action"][0, n]
                print(f"[same moments] {name}: round {i + 1} of {len(parts)}", flush=True)
        kept.update(out, down=out["max_tilt"] >= DOWN)
        return out["fall_step"][0], out["start_gap"].max(0)                    # go2_branch_record.py prints the recording's walker

    def write_runs(path, moments_file, m, meta, fall, gap):
        info = dict(moments_sha256=lib.sha256(moments_file), walkers={k: v["sha256"] for k, v in walkers.items()}, constants_equal=True, command_held=True,
                    variation=f"observation noise of the task only, seed {NOISE_SEED} + round, the same for every walker; no start error, no action noise")
        with Path(path).open("xb") as f:
            np.savez_compressed(f, moment_id=m["moment_id"], **kept, metadata=json.dumps(info))
    lib.run_round, lib.moments_test, lib.write_runs, lib.MOMENT_GROUPS = run_round, moments_test, write_runs, KINDS


def main():
    args = sys.argv[1:]
    if args[:1] != ["--moments"] or args[2:3] != ["--out"] or len(args) < 4:
        sys.exit("usage: go2_same_moments_sim.py --moments FILE --out NEW [arguments of the simulator]")
    lib.refuse_sealed(args[1], args[3])
    with np.load(args[1], allow_pickle=False) as z:
        info = json.loads(str(z["metadata"]))["moments"]
    walkers = info["walkers"]
    for name, w in walkers.items():
        lib.refuse_sealed(w["path"])
        if lib.sha256(w["path"]) != w["sha256"]:
            sys.exit(f"refused: {w['path']} is not {name} of the moments file")
    install(walkers)
    script = HERE / "go2_branch_record.py"
    sys.argv = [str(script), "--mode", "moments", *args[:4], "--runs", str(info["runs"]), "--checkpoint", walkers["own"]["path"], *args[4:]]
    try:
        runpy.run_path(str(script), run_name="__main__")
    finally:
        lib.end_on_error()


if __name__ == "__main__":
    main()
