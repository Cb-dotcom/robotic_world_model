# SPDX-License-Identifier: BSD-3-Clause
"""Logic of go2_branch_record.py: snapshot, restore, start choice, lockstep rounds and scores. Starts no simulator.

`restore` brings back, in the same robot index of the same process: root pose and velocity, joint position and
velocity, joint velocity target, last action, command (with heading, time left, counter), episode counter, foot
timers and the reported motor torque. Mass and friction do not change inside one process.

NOT brought back by any restore (IsaacLab 2.3.0 / PhysX):
  - PhysX contact points, contact and joint-limit impulses of the last step (solver warm start), friction anchors
  - PhysX sleep counters, pair order and GPU summation order (enable_enhanced_determinism is False)
  - contact force history (3 physics steps) and link / joint accelerations: old until the first control step ends
  - contact sensor clocks; air and contact timers of bodies that are not feet
  - random generators: observation noise, resets, the next random command
  - reward episode sums, command metrics, termination log, curriculum, common_step_counter, _sim_step_counter
  - the state of every other robot (robots do not touch each other, but they share the solver batch)
Nothing is lost in the motors: Go2 uses DCMotorCfg (no delay, no network, no memory between steps).

torch is imported inside the functions: the arguments are checked before the simulator starts, torch must come after.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

from pre_reset_transitions import TransitionBuffer, array

LATE = 5                     # a repeated fall counts within +-5 steps of the recorded one
SPLIT_SEED, PROBE_SHARE = 101, 0.2
COMMANDS = [(vx, wz) for vx in (0.0, 0.30, 0.45, 0.60) for wz in (-0.4, 0.0, 0.4)]
ERROR_KEYS = ("lin_vel_m_s", "ang_vel_rad_s", "tilt_deg", "joint_pos_rad", "joint_vel_rad_s")
SEALED = re.compile(r"(?<![a-z0-9])t15(?![0-9])|holdout|sealed|anymal", re.I)
COMMAND_FIELDS = ("heading_target", "is_heading_env", "is_standing_env", "time_left", "command_counter")
TIMERS = ("current_air_time", "last_air_time", "current_contact_time", "last_contact_time")


def refuse_sealed(*paths):
    for p in paths:
        for text in (str(p), str(Path(p).resolve())):
            if SEALED.search(text):
                raise ValueError(f"refused: {text} looks like a sealed holdout (T15, ANYmal, 'holdout', 'sealed')")


# ---------------------------------------------------------------- full state
def snapshot(base, feet):
    """The fields that the normal recorder does not store, taken at its pre-step hook (N robots first).
    feet = (indices in the robot's body list, indices in the contact sensor's list); the two orders differ."""
    d, term = base.scene["robot"].data, base.command_manager.get_term("base_velocity")
    out = dict(sim_root_pose=d.root_pose_w, sim_root_vel=d.root_vel_w, sim_joint_pos=d.joint_pos,
               sim_joint_vel=d.joint_vel, sim_joint_vel_target=d.joint_vel_target, sim_torque=d.applied_torque,
               sim_foot_height=d.body_link_pose_w[:, feet[0], 2], sim_episode_length=base.episode_length_buf)
    out.update({f"sim_{k}": getattr(term, k) for k in COMMAND_FIELDS})
    return out


def restore(base, snap, ids, feet, keep_foot_height=False):
    """Write `snap` (one row per robot in `ids`) into those robots. scene.reset_to, not env.reset_to: the second one
    runs a normal reset first and clears the action, the command and the counters."""
    robot, term = base.scene["robot"], base.command_manager.get_term("base_velocity")
    sensor, d = base.scene["contact_forces"], robot.data
    base.scene.reset_to(dict(articulation=dict(robot=dict(
        root_pose=snap["sim_root_pose"], root_velocity=snap["sim_root_vel"], joint_position=snap["sim_joint_pos"],
        joint_velocity=snap["sim_joint_vel"])), deformable_object={}, rigid_object={}, gripper={}), env_ids=ids)
    # reset_to leaves the joint velocity as the velocity TARGET; walking uses 0, so the motor damping would be wrong
    robot.set_joint_velocity_target(snap["sim_joint_vel_target"], env_ids=ids)
    d.applied_torque[ids] = snap["sim_torque"]
    base.action_manager._action[ids] = snap["previous_action"]
    term.vel_command_b[ids] = snap["command"]
    for k in COMMAND_FIELDS:
        getattr(term, k)[ids] = snap[f"sim_{k}"]
    base.episode_length_buf[ids] = snap["sim_episode_length"]
    timers = sensor.data                                         # refreshes the sensor first, then overwrite
    for k in TIMERS:
        getattr(timers, k)[ids[:, None], feet[1]] = snap[k]
    if keep_foot_height:                                         # a tilted start must not begin inside the floor
        want = snap["sim_foot_height"].amin(1)
        pose = d.root_pose_w[ids].clone()
        pose[:, 2] += want - d.body_link_pose_w[ids][:, feet[0], 2].amin(1)
        robot.write_root_pose_to_sim(pose, env_ids=ids)
        gap = (d.body_link_pose_w[ids][:, feet[0], 2].amin(1) - want).abs().max()
        if gap > 1e-3:
            raise RuntimeError(f"foot height is {gap:.4f} m off after the correction; link poses were not updated")
    base.sim.forward()


def perturb(snap, sigma, gen, limits):
    """Add one draw of the one-step model error (RMS per number, body frame; tilt_deg = RMS of the whole angle)."""
    import torch
    from isaaclab.utils import math as mu
    s, pose = dict(snap), snap["sim_root_pose"].clone()
    n = len(pose)

    def noise(width, scale):
        return torch.randn(n, width, generator=gen, device=pose.device) * scale
    turn = torch.cat([noise(2, math.radians(sigma["tilt_deg"]) / math.sqrt(2)), torch.zeros(n, 1, device=pose.device)], 1)
    angle = turn.norm(dim=1)
    q0 = pose[:, 3:7].clone()
    # about a horizontal world axis: the gravity direction then moves by the whole angle, also for a leaning robot
    q1 = mu.quat_mul(mu.quat_from_angle_axis(angle, turn / angle.clamp_min(1e-12)[:, None]), q0)
    pose[:, 3:7] = q1
    v = snap["sim_root_vel"]
    lin = mu.quat_apply_inverse(q0, v[:, :3]) + noise(3, sigma["lin_vel_m_s"])
    ang = mu.quat_apply_inverse(q0, v[:, 3:]) + noise(3, sigma["ang_vel_rad_s"])
    s["sim_root_pose"] = pose
    s["sim_root_vel"] = torch.cat([mu.quat_apply(q1, lin), mu.quat_apply(q1, ang)], 1)
    joints = snap["sim_joint_pos"].shape[1]
    s["sim_joint_pos"] = (snap["sim_joint_pos"] + noise(joints, sigma["joint_pos_rad"])).clamp(limits[..., 0], limits[..., 1])
    s["sim_joint_vel"] = snap["sim_joint_vel"] + noise(joints, sigma["joint_vel_rad_s"])
    return s


def parse_error(spec):
    """'key=value,...' or a JSON file. `gravity` (RMSE per gravity number) may stand in for tilt_deg."""
    import json
    if "=" in spec:
        values = {k.strip(): float(v) for k, v in (item.split("=", 1) for item in spec.split(","))}
    else:
        refuse_sealed(spec)
        values = json.loads(Path(spec).read_text())
    if "tilt_deg" not in values and "gravity" in values:
        values["tilt_deg"] = math.degrees(math.sqrt(3) * float(values["gravity"]))
    missing = [k for k in ERROR_KEYS if k not in values]
    if missing:
        raise ValueError(f"the one-step error needs {', '.join(ERROR_KEYS)}; missing: {', '.join(missing)}")
    out = {k: float(values[k]) for k in ERROR_KEYS}
    if not all(math.isfinite(v) and v >= 0 for v in out.values()) or not any(out.values()):
        raise ValueError(f"one-step error values must be finite, not negative and not all zero: {out}")
    return out


# ---------------------------------------------------------------- conditions
def fixed_commands(term):
    """Replace the random speed command by the fixed list. The index is the command counter, so a restored robot also
    gets the recorded next command. Step 5 (12 has no common factor with 5) changes forward speed and turn together."""
    import torch
    table = torch.tensor([(vx, 0.0, wz) for vx, wz in COMMANDS], device=term.vel_command_b.device)

    def resample(env_ids):
        ids = torch.arange(len(term.vel_command_b), device=table.device)[env_ids]
        term.vel_command_b[ids] = table[(ids + 5 * term.command_counter[ids]) % len(table)]
    term._resample_command = resample


def side_load(robot, mass_kg, offset_m):
    """Weight of `mass_kg` on the left side of the base. Call before every step: a robot reset clears it for all.
    shortcut: weight only, no added inertia, turned once per control step; use a real body if the mass passes 3 kg."""
    import torch
    from isaaclab.utils import math as mu
    q = robot.data.root_quat_w
    force = torch.zeros(len(q), 3, device=q.device)
    force[:, 2] = -9.81 * mass_kg
    arm = torch.zeros_like(force)
    arm[:, 1] = offset_m
    torque = torch.cross(mu.quat_apply(q, arm), force, dim=-1)
    body, _ = robot.find_bodies("base")
    robot.set_external_force_and_torque(force[:, None], torque[:, None], body_ids=body, is_global=True)


# ---------------------------------------------------------------- starts and rounds
def falls_of(trace):
    """[(robot, first row of the episode, fall row)], the first fall of every robot, then the second, ..."""
    done, fall = trace["done"], trace["terminated"] & ~trace["time_out"]
    out = []
    for n in range(done.shape[1]):
        first, count = 0, 0
        for e in np.flatnonzero(done[:, n]):
            if fall[e, n]:
                out.append((count, n, first, int(e)))
                count += 1
            first = int(e) + 1
    return [x[1:] for x in sorted(out)]


def choose(trace, before, steps, max_len, limit, history=0, resample_dt=None):
    """Starts `before` steps ahead of a fall (the fall is step number `before`), at least one step and `history` rows
    inside the episode, whose `steps` steps end before the time-out (and, with resample_dt, before a new command)."""
    jobs, skipped = [], dict(early=0, time_out=0, new_command=0)
    for n, first, fall in falls_of(trace):
        t0 = fall + 1 - before
        if t0 - history < first or t0 <= first:
            skipped["early"] += 1
        elif trace["sim_episode_length"][t0, n] + steps >= max_len:
            skipped["time_out"] += 1
        elif resample_dt and trace["sim_time_left"][t0, n] <= (steps + 1) * resample_dt:
            skipped["new_command"] += 1
        else:
            jobs.append(dict(env=n, start=t0, fall=fall))
    return jobs[:limit], dict(skipped, over_limit=max(0, len(jobs) - limit))


def rounds(jobs):
    """Lists of jobs with every robot at most once per list (a job runs in its own robot index)."""
    out = []
    for job in jobs:
        for r in out:
            if job["env"] not in r:
                r[job["env"]] = job
                break
        else:
            out.append({job["env"]: job})
    return [list(r.values()) for r in out]


def run_round(env, rec, policy, trace, jobs, steps, feet, replay=False, sigma=None, action_noise=0.0, gen=None,
              each_step=lambda: None):
    """Restore every job in its own robot and run `steps` steps; the other robots just keep walking. Returns the
    round as a normal transition buffer (rows that the recorder's own hooks checked). Call it in inference mode, as the
    recording loop: tensors made there cannot be changed outside."""
    import torch
    base = env.unwrapped
    dev = base.device
    ids = torch.tensor([j["env"] for j in jobs], device=dev)
    keys = [k for k in trace if k.startswith("sim_")] + ["previous_action", "command", *TIMERS]
    snap = {k: torch.as_tensor(np.stack([trace[k][j["start"], j["env"]] for j in jobs]), device=dev) for k in keys}
    if sigma:
        snap = perturb(snap, sigma, gen, base.scene["robot"].data.joint_pos_limits[ids])
    restore(base, snap, ids, feet, keep_foot_height=bool(sigma))
    rec.buffer = TransitionBuffer(steps, base.num_envs)
    obs = env.get_observations()
    for i in range(steps):
        rec.policy_observation = obs["policy"].clone()
        actions = policy(obs).clone()
        if replay:                         # after the recorded fall there is no action: hold the last one
            actions[ids] = torch.as_tensor(np.stack(
                [trace["action"][min(j["start"] + i, j["fall"]), j["env"]] for j in jobs]), device=dev)
        elif action_noise:
            actions[ids] += action_noise * torch.randn(len(ids), actions.shape[1], generator=gen, device=dev)
        each_step()
        obs, _, _, _ = env.step(actions)
    if rec.buffer.verified_terminal_rows != int(rec.buffer.data["done"].sum()):
        raise RuntimeError("a reset in a round was not checked")
    # the repeat test does not use the command, last action and timers, so a loss there would stay silent
    changed = {"sim_foot_height", "sim_root_pose"} if sigma else {"sim_foot_height"}      # sigma: new base height
    for k in set(keys) - changed:
        if np.abs(rec.buffer.data[k][0, [j["env"] for j in jobs]].astype(float) - snap[k].cpu().numpy()).max() > 1e-5:
            raise RuntimeError(f"{k} was not restored")
    return rec.buffer


def fall_step(data, n):
    """Step number (from 1) of the first end of robot n in a round if that end is a fall, else 0."""
    e = np.flatnonzero(data["done"][:, n])
    return int(e[0]) + 1 if len(e) and data["terminated"][e[0], n] and not data["time_out"][e[0], n] else 0


def tilt_deg(gravity):
    g = np.asarray(gravity, np.float64)
    return np.degrees(np.arccos(np.clip(-g[..., 2] / np.maximum(np.linalg.norm(g, axis=-1), 1e-9), -1.0, 1.0)))


# ---------------------------------------------------------------- the three tests
def repeat_test(run, trace, falls, offsets):
    """Same start, same actions: does the fall come back? `falls` were chosen for the largest offset."""
    out = {}
    for b in offsets:
        jobs = [dict(f, start=f["fall"] + 1 - b) for f in falls]
        at, diff, readback = [], {1: [], 4: [], 8: []}, 0.0
        for part in rounds(jobs):
            data = run(jobs=part, steps=b + LATE, replay=True).data
            for j in part:
                n, t0 = j["env"], j["start"]
                at.append(fall_step(data, n))
                readback = max(readback, float(np.abs(data["state"][0, n] - trace["state"][t0, n]).max()))
                for k in diff:             # only while both runs are still in the same episode
                    if k <= b and not data["done"][:k - 1, n].any():
                        diff[k].append(abs(float(tilt_deg(data["next_state"][k - 1, n, 6:9])
                                                 - tilt_deg(trace["next_state"][t0 + k - 1, n, 6:9]))))
        at = np.array(at)
        out[b] = dict(starts=len(jobs), fell_again=float(((at > 0) & (np.abs(at - b) <= LATE)).mean()),
                      fell_early=float(((at > 0) & (at < b - LATE)).mean()), readback_error=readback,
                      tilt_diff_deg={k: dict(n=len(v), median=float(np.median(v)), p90=float(np.percentile(v, 90)))
                                     for k, v in diff.items() if v}, fall_steps=at.tolist())
    return out


def ceiling_test(run, falls, before, sigma, tries):
    """Fall share when the start carries the model's one-step error: the best score a model with that error can get.
    The no_error arms use the same starts and differ only in the error: what they lose is the simulator (recorded
    actions) or the observation noise of the policy, not the error."""
    out = {}
    for arm, error in (("recorded_actions", sigma), ("policy", sigma), ("recorded_actions_no_error", None), ("policy_no_error", None)):
        at = {(j["env"], j["fall"]): [] for j in falls}
        for part in rounds([j for j in falls for _ in range(tries)]):
            data = run(jobs=part, steps=before + LATE, replay=arm.startswith("recorded"), sigma=error).data
            for j in part:
                at[j["env"], j["fall"]].append(fall_step(data, j["env"]))
        a = np.array(list(at.values()))    # starts x tries
        share = (a > 0).mean(1)
        out[arm] = dict(starts=len(a), tries=tries, fell=float(share.mean()), fall_steps=a.tolist(),
                        on_time=float(((a > 0) & (np.abs(a - before) <= LATE)).mean()),
                        starts_80pct=float((share >= 0.8).mean()))
    return out


def branch_columns(run, trace, starts, branches, steps, history, action_noise):
    """Every branch = `history` recorded rows + `steps` new rows of the same robot. Returns columns and one info row
    per column. The new rows start in the recorded state, so the two parts join."""
    columns, info = [], []
    for part in rounds([dict(j, branch=b) for j in starts for b in range(branches)]):
        data = run(jobs=part, steps=steps, action_noise=action_noise).data
        for j in part:
            n, t0 = j["env"], j["start"]
            gap = float(np.abs(data["state"][0, n] - trace["next_state"][t0 - 1, n]).max())
            if gap > 1e-5:
                raise RuntimeError(f"robot {n} row {t0}: the restored state differs by {gap:.2e}; the branch does not join")
            columns.append({k: np.concatenate([trace[k][t0 - history:t0, n], data[k][:, n]]) for k in data})
            info.append(dict(robot=n, start=t0, recorded_fall=j["fall"], branch=j["branch"], fall_step=fall_step(data, n)))
    return columns, info


def split_robots(info):
    """Robots kept out of fitting. Branches of one start share their history rows, so the split is by robot."""
    robots = sorted({i["robot"] for i in info})
    k = max(1, round(PROBE_SHARE * len(robots))) if len(robots) > 1 else 0
    return {int(r) for r in np.random.default_rng(SPLIT_SEED).choice(robots, size=k, replace=False)}


def as_buffer(columns):
    """Columns as a complete transition buffer; its rows were checked when they were recorded."""
    buf = TransitionBuffer(len(columns[0]["done"]), len(columns))
    buf.data = {k: np.stack([c[k] for c in columns], axis=1) for k in columns[0]}
    buf.index, buf.verified_terminal_rows = buf.steps, int(buf.data["done"].sum())
    return buf


def branch_summary(info):
    by = {}
    for i in info:
        by.setdefault((i["robot"], i["recorded_fall"]), []).append(i["fall_step"] > 0)
    share = np.array([np.mean(v) for v in by.values()])
    return dict(starts=len(share), columns=len(info), fell=float(share.mean()),
                both_endings=float(((share > 0) & (share < 1)).mean()))


# ---------------------------------------------------------------- level check
def level(trace, step_dt, recovery_row):
    """Falls and recoveries (T24 rule, `recovery_row`: an episode without a fall that tilts 20 deg or more and lasts
    25 more steps) of one recording."""
    done, fall = trace["done"], trace["terminated"] & ~trace["time_out"]
    T, N = done.shape
    falls, recoveries, episodes = int(fall.sum()), 0, 0
    tilt = tilt_deg(trace["next_state"][..., 6:9])
    for n in range(N):
        first = 0
        for e in [*np.flatnonzero(done[:, n]), T - 1]:
            if e < first:
                continue
            episodes += 1
            recoveries += not fall[e, n] and recovery_row(tilt[first:e + 1, n]) is not None
            first = int(e) + 1
    forward = trace["command"][..., 0]
    return dict(falls=falls, recoveries=recoveries, episodes=episodes, seconds=T * N * step_dt,
                falls_per_1000_s=1000 * falls / (T * N * step_dt), recovery_share=recoveries / max(1, falls + recoveries),
                level_ok=falls >= 30 and recoveries >= 0.1 * (falls + recoveries),
                falls_by_forward_command={f"{v:.2f}": int(fall[np.isclose(forward, v)].sum()) for v, _ in COMMANDS[::3]})


def constants(robot):
    """Mass, centre of mass and friction of every robot: one value for the whole process."""
    v = robot.root_physx_view
    return dict(masses=array(v.get_masses()), coms=array(v.get_coms()), materials=array(v.get_material_properties()))
