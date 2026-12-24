# SPDX-License-Identifier: BSD-3-Clause
"""Record Go2 with its full simulator state, then go back to a saved state in the same robot and run again.

Every run records OUT/trace.npz: the layout of record_pre_reset_transitions.py (its own hooks are used) plus the full
state (sim_*) at every step. Then the chosen tests run in the same process, on starts of that recording:
  level     nothing more: falls and recoveries of the recording under the chosen condition
  repeat    same start, same actions, before falls (8 / 16 / 24 / 40 steps), before recoveries and in normal walking:
            does the same thing happen again? go2_branch_lib.py holds the PASS rule and pools several recordings
  ceiling   start + an error as large as the model's one-step error, 32 tries, recorded actions and policy:
            the best fall score that a model with this error can reach; the same starts without the error as control
  branches  several endings from the same start -> branches_train.npz and branches_probe.npz (other robots, never fit)
  moments   alone, with --moments FILE of go2_moments.py: no recording; every start of the file runs --runs times for 1 s with
            the policy acting -> runs_NAME.npz for `go2_moments.py score`. The conditions come from the file; give only
            --checkpoint. --pilot runs 60 starts and prints the share with mixed endings, without a runs file
Conditions: --friction-scale, --side-load-kg (side_load.py: real mass, read back), --command-list. go2_branch_lib.py lists what a restore cannot bring back.
--versions A.pt B.pt ... (mode level alone, instead of --checkpoint): several policies in one recording, each drives its own equal block of robots,
in this order. The trace gets the field `version` [steps, robots] (the number in the file name) and the metadata `versions` (robots, sha256).
Every other option goes unchanged to record_pre_reset_transitions.py (--checkpoint, --num_envs, --num_steps, --seed,
--cmd_resample_s, --friction-scale, --headless).

Prepare branches: go2_multistage_prepare.py --source br:br:OUT/branches_train.npz --no-withhold br
                  --probe OUT/branches_probe.npz ...   (do not also give OUT/trace.npz: it holds the same rows)
"""
import argparse
import copy
import json
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
MB = HERE.parent / "model_based"
sys.path[:0] = [str(HERE), str(MB / "analysis")]
import go2_branch_lib as lib  # noqa: E402
import side_load  # noqa: E402

TASK = "Template-Isaac-Velocity-Flat-Unitree-Go2-Start-v0"
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
parser.add_argument("--mode", nargs="+", choices=("level", "repeat", "ceiling", "branches", "moments"), required=True)
parser.add_argument("--out", type=Path, required=True, help="new folder")
parser.add_argument("--offsets", type=int, nargs="+", default=[8, 16, 24, 40], help="repeat: steps before the fall")
parser.add_argument("--before", type=int, default=24, help="ceiling and branches: start this many steps before the fall")
parser.add_argument("--max-starts", type=int, default=64)
parser.add_argument("--walking-starts", type=int, default=lib.MIN_WALKING, help="repeat: starts in normal walking")
parser.add_argument("--tries", type=int, default=32, help="ceiling: tries per start")
parser.add_argument("--error", help="ceiling: the model's one-step error, a JSON file or 'key=value,...' with "
                                    + ", ".join(lib.ERROR_KEYS) + " (RMS per number; tilt_deg: whole angle)")
parser.add_argument("--branches", type=int, default=8, help="branches per start")
parser.add_argument("--branch-steps", type=int, default=64)
parser.add_argument("--history", type=int, default=48,
                    help="recorded rows in front of a branch; the model needs 32, 48 keeps falls from step 8 on in a 56-row window")
parser.add_argument("--action-noise", type=float, default=0.1, help="branches: noise added to the policy action")
side_load.add_args(parser)
parser.add_argument("--moments", type=Path, help="moments: file of go2_moments.py select")
parser.add_argument("--runs", type=int, default=16, help="moments: runs per start (4 is the fallback)")
parser.add_argument("--pilot", type=int, nargs="?", const=60, default=0, help="moments: only this many starts (60)")
parser.add_argument("--command-list", action="store_true",
                    help="fixed speed commands (forward 0 .30 .45 .60 x turn -.4 0 .4); --cmd_resample_s = time per command")
parser.add_argument("--versions", type=Path, nargs="+", help="level: policies *_NUMBER.pt, one for each block of robots")
opt, rest = parser.parse_known_args()
sigma = moments = None
try:
    # the checkpoint is the only other input file
    lib.refuse_sealed(opt.out, *[v for a in rest for v in [a.split("=", 1)[-1]] if "/" in v or v.endswith(".pt")])
    if "ceiling" in opt.mode:
        if not opt.error:
            raise ValueError("--mode ceiling needs --error")
        sigma = lib.parse_error(opt.error)
    if opt.side_load_kg:
        side_load.check_request(opt.side_load_kg, opt.side_load_offset_m)
    if opt.out.exists():
        raise ValueError(f"{opt.out} exists")
    if any(a.split("=")[0] == "--task" for a in rest):
        raise ValueError(f"--task is fixed: {TASK}")
    if ("moments" in opt.mode) != bool(opt.moments) or (opt.moments and len(opt.mode) > 1):
        raise ValueError("--mode moments runs alone and needs --moments FILE")
    if opt.moments:
        given = {a.split("=")[0] for a in sys.argv[1:]} & {"--num_envs", "--num_steps", "--seed", "--friction-scale", "--cmd_resample_s",
                                                           "--command-list", "--side-load-kg", "--side-load-offset-m"}
        if given:
            raise ValueError(f"the moments file sets {', '.join(sorted(given))}")
        if opt.runs < 2 or opt.pilot and opt.pilot < 3:
            raise ValueError("--runs needs 2 or more, --pilot 3 or more")
        own = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        own.add_argument("--checkpoint", required=True)
        moments, moments_meta, c = lib.load_moments(opt.moments, own.parse_known_args(rest)[0].checkpoint, TASK)
        opt.side_load_kg, opt.side_load_offset_m, opt.command_list = c["side_load_kg"], c["side_load_offset_m"], c["command_list"]
        rest += [f"--num_envs={c['num_envs']}", "--num_steps=1", f"--seed={c['seed']}", f"--cmd_resample_s={c['cmd_resample_s']}",
                 f"--friction-scale={c['friction']}"]
    if opt.versions:
        if opt.mode != ["level"] or any(a.split("=")[0] == "--checkpoint" for a in rest):
            raise ValueError("--versions needs --mode level alone and replaces --checkpoint")
        lib.refuse_sealed(*opt.versions)
        numbers = [int(re.search(r"_(\d+)\.pt$", v.name)[1]) if re.search(r"_(\d+)\.pt$", v.name) and v.is_file() else -1 for v in opt.versions]
        if min(numbers) < 0 or len(set(numbers)) != len(numbers):
            raise ValueError("--versions needs existing files *_NUMBER.pt with different numbers")
        rest += ["--checkpoint", str(opt.versions[0])]
    if opt.history < 32 or min(opt.offsets + [opt.before, opt.max_starts, opt.tries, opt.branches, opt.branch_steps, opt.walking_starts]) < 1:
        raise ValueError("--history must be 32 or more and all counts positive")
except (ValueError, OSError, KeyError) as error:
    parser.error(str(error))

sys.argv = [str(HERE / "record_pre_reset_transitions.py"), "--task", TASK, "--out", str(opt.out / "trace.npz"), *rest]
import record_pre_reset_transitions as rec  # noqa: E402  (reads these arguments and starts the simulator)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import cli_args  # noqa: E402
import friction_shift  # noqa: E402
sys.path.append(str(MB))     # last and only now: it holds folders named envs, utils and configs
from go2_t16_horizon_pilot import recovery_row  # noqa: E402
from pre_reset_transitions import validate_trace  # noqa: E402

args = rec.args
feet = []                    # [foot indices in the robot's body list, foot indices in the contact sensor's list]


class FullStateRecorder(rec.PreResetRecorder):
    def record_pre_step(self):
        out = super().record_pre_step()
        rec.buffer.pending.update({k: rec.array(v) for k, v in lib.snapshot(self._env, feet).items()})
        return out


def write_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=1)


def save_trace(buf, path, meta):
    """Same files as the normal recorder: npz + json with the hash, read back and validated."""
    buf.save(path, meta)
    with np.load(path) as trace:
        validate_trace(trace)
    write_json(path.with_suffix(".json"), dict(meta, trace_sha256=rec.sha256(path),
               falls=int((buf.data["terminated"] & ~buf.data["time_out"]).sum())))


@rec.hydra_task_config(TASK, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    env_source_hash = rec.check_hook_order()
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args)
    env_cfg.seed = agent_cfg.seed
    env_cfg.scene.num_envs = args.num_envs
    if args.device is not None:
        env_cfg.sim.device = args.device
    env_cfg.events.push_robot = None
    friction = friction_shift.scale_ground(env_cfg, args.friction_scale) if args.friction_scale != 1.0 else None
    if opt.side_load_kg:
        side_load.add_to(env_cfg, opt.side_load_kg, opt.side_load_offset_m)
    commands = env_cfg.commands.base_velocity
    commands.resampling_time_range = (args.cmd_resample_s, args.cmd_resample_s)
    if opt.command_list:
        commands.heading_command, commands.rel_standing_envs = False, 0.0
    recorder_cfg = rec.RecorderManagerBaseCfg(dataset_export_mode=rec.DatasetExportMode.EXPORT_NONE,
                                              export_in_record_pre_reset=False)
    recorder_cfg.transitions = rec.RecorderTermCfg(class_type=FullStateRecorder)
    env_cfg.recorders = recorder_cfg
    env = rec.gym.make(TASK, cfg=env_cfg, render_mode=None)
    base = env.unwrapped
    robot, sensor = base.scene["robot"], base.scene["contact_forces"]
    if opt.side_load_kg:                               # both before the wrapper: it resets the robots once
        side_load.watch_resets(base)
    if opt.command_list:
        lib.fixed_commands(base.command_manager.get_term("base_velocity"))
    env = rec.RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    result, lines = dict(complete=False, options={k: str(v) for k, v in vars(opt).items()}), []
    try:
        if friction is not None:
            friction = friction_shift.verify(friction, robot)
        feet[:] = robot.find_bodies(rec.ROBOT["foot"])[0], sensor.find_bodies(rec.ROBOT["foot"])[0]
        if [len(f) for f in feet] != [4, 4]:
            raise RuntimeError(f"expected 4 feet in the robot and in the contact sensor: {feet}")
        if sensor.cfg.history_length >= base.cfg.decimation or list(base.scene.articulations) != ["robot"]:
            raise RuntimeError("the contact history outlives one control step, or the scene holds another robot")
        checkpoint = Path(args.checkpoint).resolve()
        paths = [v.resolve() for v in opt.versions] if opt.versions else [checkpoint]
        size, left = divmod(args.num_envs, len(paths))
        if left:
            raise ValueError(f"{args.num_envs} robots cannot be shared equally by {len(paths)} versions")
        runner = getattr(rec.rsl_runners, agent_cfg.class_name)(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        policies = []
        for path in paths:
            runner.alg.policy = copy.deepcopy(runner.alg.policy)
            runner.alg.policy.load_state_dict(torch.load(path, map_location=base.device, weights_only=False)["model_state_dict"])
            runner.alg.policy.eval()
            policies.append(runner.get_inference_policy(device=base.device))

        def by_block(obs):
            return torch.cat([p(obs)[i * size:(i + 1) * size] for i, p in enumerate(policies)])
        policy = by_block if opt.versions else policies[0]            # go2_same_moments_sim.py needs the bound method
        versions = [dict(version=n, checkpoint=str(p), sha256=rec.sha256(p), robots=[i * size, (i + 1) * size])
                    for i, (n, p) in enumerate(zip(numbers, paths))] if opt.versions else None
        source = dict(checkpoint=str(checkpoint), checkpoint_sha256=rec.sha256(checkpoint))
        if versions:                                   # no single hash: a reader that checks one must stop here
            source = dict.fromkeys(source, "several, see versions")
        fixed = lib.constants(robot)
        result["condition"] = dict(checkpoint_sha256=source["checkpoint_sha256"], friction=args.friction_scale, side_load_kg=opt.side_load_kg,
                                   side_load_left_m=opt.side_load_offset_m, command_list=opt.command_list, num_envs=args.num_envs,
                                   num_steps=args.num_steps, cmd_resample_s=args.cmd_resample_s, seed=agent_cfg.seed)

        gen = torch.Generator(device=base.device).manual_seed(agent_cfg.seed)

        @torch.inference_mode()
        def run(**kw):
            return lib.run_round(env, rec, policy, trace, feet=feet, gen=gen, **kw)

        if moments is not None:
            lib.compare_constants(fixed, moments)
            if not env_cfg.observations.policy.enable_corruption:
                raise RuntimeError("the observation noise is off: all runs of a start would be the same")
            trace, name = lib.moments_trace(moments, args.num_envs), moments_meta["moments"]["name"]
            starts = lib.pilot_starts(moments["group"], opt.pilot, agent_cfg.seed) if opt.pilot else list(range(len(moments["env"])))
            fall, gap = lib.moments_test(run, moments, starts, opt.runs, moments_meta["moments"]["steps"])
            lib.compare_constants(lib.constants(robot), moments)
            if opt.side_load_kg:
                result["side_load"] = side_load.report(base)
            x = result["moments"] = lib.mixed_endings(fall, moments["group"][starts])
            opt.out.mkdir(parents=True)
            if not opt.pilot:
                lib.write_runs(opt.out / f"runs_{name}.npz", opt.moments, moments, moments_meta, fall, gap)
            result.update(moment_id=moments["moment_id"][starts].tolist(), fall_step=fall.tolist(), start_gap=float(gap.max()), complete=True)
            lines.append(f"MOMENTS {name}: {len(starts)} starts x {opt.runs} runs" + (f" (pilot, {opt.pilot} asked)" if opt.pilot else "")
                         + f"; largest restore error {gap.max():.1e}; mass, centre of mass and friction as recorded")
            lines += [f"  {g}: mixed endings in {v['mixed']} of {v['starts']} starts = {v['mixed'] / max(1, v['starts']):.0%} "
                      f"[{v['ci95'][0]:.0%}, {v['ci95'][1]:.0%}]; {v['fell']:.0%} of the runs fall" for g, v in x.items()]
            if opt.pilot:
                lines.append("  order: below 1 in 10 over all pilot starts, use --runs 4 and more starts")
            return

        # 1. the recording
        obs = env.get_observations()
        for t in range(args.num_steps):
            with torch.inference_mode():
                rec.policy_observation = obs["policy"].clone()
                actions = policy(obs)
                obs, _, _, _ = env.step(actions)
            if (t + 1) % 500 == 0:
                print(f"[branch] recorded {t + 1}/{args.num_steps}", flush=True)
        names = list(base.reward_manager.active_terms)
        terms = {n: base.reward_manager.get_term_cfg(n) for n in names}
        meta = dict(task=TASK, robot="go2", seed=agent_cfg.seed, num_envs=args.num_envs, num_steps=args.num_steps,
                    step_dt=float(base.step_dt), push_enabled=False, friction_shift=friction,
                    side_load=side_load.report(base) if opt.side_load_kg else None,
                    command_list=lib.COMMANDS if opt.command_list else None,
                    command_resampling_s=[args.cmd_resample_s, args.cmd_resample_s], **source,
                    git_commit=subprocess.check_output(["git", "-C", str(HERE), "rev-parse", "HEAD"], text=True).strip(),
                    isaaclab_env_source_sha256=env_source_hash, recorder_sha256=rec.sha256(rec.__file__),
                    storage_sha256=rec.sha256(MB / "analysis/pre_reset_transitions.py"),
                    branch_sha256=[rec.sha256(f) for f in (__file__, lib.__file__, side_load.__file__)],
                    policy_noise=bool(env_cfg.observations.policy.enable_corruption),
                    termination_names=list(base.termination_manager.active_terms), extra_observation_compute=True,
                    clip_actions=agent_cfg.clip_actions, reward_names=names,
                    action_space="ActionManager.action: wrapper-clipped, unscaled policy action; joint target scaling remains in simulator",
                    reward_weights={n: c.weight for n, c in terms.items()},
                    reward_units="reward_terms are weighted per-second; reward=sum(terms)*step_dt",
                    reward_params={n: {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
                                       for k, v in (c.params or {}).items()} for n, c in terms.items()},
                    joint_names=list(robot.joint_names), default_joint_pos=robot.data.default_joint_pos[0].tolist(),
                    soft_joint_pos_limits=robot.data.soft_joint_pos_limits[0].tolist(),
                    sensor_body_names=list(sensor.body_names), timer_foot_body_names=sensor.find_bodies(rec.ROBOT["foot"])[1],
                    terminal_semantics="Physical termination and timeout stored separately; terminal next_state captured before reset")
        if versions:
            meta["versions"] = versions
            rec.buffer.data["version"] = np.tile(np.repeat(numbers, size), (args.num_steps, 1))
        save_trace(rec.buffer, opt.out / "trace.npz", meta)
        np.savez(opt.out / "constants.npz", **fixed)
        trace = rec.buffer.data
        r = result["level"] = lib.level(trace, float(base.step_dt), recovery_row)
        lines += [f"RECORDING {r['falls']} falls, {r['recoveries']} recoveries in {r['episodes']} episodes, {r['seconds']:.0f} s "
                 f"({r['falls_per_1000_s']:.1f} falls per 1000 s); level {'OK' if r['level_ok'] else 'NOT OK'} "
                 "(needs 30 falls and 10 % recoveries among falls + recoveries)"]
        if opt.command_list:
            lines.append(f"  falls by forward command: {r['falls_by_forward_command']}")

        # 2. the tests
        limit = dict(max_len=base.max_episode_length, limit=opt.max_starts)
        if "repeat" in opt.mode:
            result["repeat"] = {}
            for b in opt.offsets:
                falls, skipped = lib.choose(trace, b, b + lib.LATE, **limit)
                rows = result["repeat"][str(b)] = lib.repeat_test(run, trace, falls, b + lib.LATE)
                lines.append(lib.repeat_line(f"REPEAT {b} steps before a fall (skipped {skipped})", lib.repeat_summary(rows, True), True))
            calm = lib.choose_calm(trace, lib.REPEAT_AT, walking=opt.walking_starts, recovery_row=recovery_row, seed=agent_cfg.seed, **limit)
            for name, jobs in zip(("recoveries", "walking"), calm):
                rows = result[name] = lib.repeat_test(run, trace, jobs, lib.REPEAT_AT + lib.AFTER)
                lines.append(lib.repeat_line(name, lib.repeat_summary(rows, False), False))
        if "ceiling" in opt.mode:
            falls, skipped = lib.choose(trace, opt.before, opt.before + lib.LATE, resample_dt=float(base.step_dt), **limit)
            lines.append(f"CEILING {len(falls)} starts {opt.before} steps before a fall (skipped {skipped}), error {sigma}")
            if falls:
                scores = lib.ceiling_test(run, falls, opt.before, sigma, opt.tries)
                result["ceiling"] = dict(before=opt.before, error=sigma, **scores)
                for arm, x in scores.items():
                    lines.append(f"  {arm}: {x['fell']:.0%} of {x['starts']} x {x['tries']} tries fall ({x['on_time']:.0%} on time); "
                                 f"{x['starts_80pct']:.0%} of the starts fall in 80 % or more of the tries")
        if "branches" in opt.mode:
            starts, skipped = lib.choose(trace, opt.before, opt.branch_steps, history=opt.history, **limit)
            lines.append(f"BRANCHES {len(starts)} starts {opt.before} steps before a fall (skipped {skipped})")
            if starts:
                columns, info = lib.branch_columns(run, trace, starts, opt.branches, opt.branch_steps, opt.history, opt.action_noise)
                probe = lib.split_robots(info)
                x = result["branches"] = dict(lib.branch_summary(info), probe_robots=sorted(probe))
                for name, keep in (("train", False), ("probe", True)):
                    pick = [i for i, v in enumerate(info) if (v["robot"] in probe) == keep]
                    if pick:
                        save_trace(lib.as_buffer([columns[i] for i in pick]), opt.out / f"branches_{name}.npz", dict(
                            meta, num_envs=len(pick), num_steps=opt.history + opt.branch_steps, columns=[info[i] for i in pick],
                            branch=dict(history=opt.history, action_noise=opt.action_noise, base_trace_sha256=rec.sha256(opt.out / "trace.npz"))))
                lines.append(f"  {x['columns']} branches, {x['fell']:.0%} fall in {opt.branch_steps} steps; both endings in "
                             f"{x['both_endings']:.0%} of the starts (needs 30 %); robots kept for the probe file: {len(probe)}")
        same = all(np.array_equal(v, fixed[k]) for k, v in lib.constants(robot).items())
        if opt.side_load_kg:                           # the restores must not have changed the load: stops the run if they did
            result["side_load"] = side_load.report(base)
        lines.append(f"mass, centre of mass and friction unchanged: {same}; files in {opt.out}")
        result.update(constants_unchanged=same, complete=True)
        if str(lib.REPEAT_AT) in result.get("repeat", {}):
            lines.append(lib.restore_verdict([result])[1][-1])
    finally:
        if lines:                                      # an error in a later test must not lose the earlier results
            write_json(opt.out / "result.json", result)
            print("\n".join(["==== go2_branch_record", *lines, "==== end"]), flush=True)
        lib.end_on_error()
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        lib.end_on_error()
        rec.simulation_app.close()
