# SPDX-License-Identifier: BSD-3-Clause
"""Logic of go2_branch_record.py: snapshot, restore, start choice, lockstep rounds and scores. Starts no simulator.

`restore` brings back, in the same robot index of the same process: root pose and velocity, joint position and
velocity, joint velocity target, last action, command (with heading, time left, counter), episode counter, foot
timers and the reported motor torque. Mass, side load (side_load.py) and friction do not change inside one process: they
are compared before and after the tests.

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

THE RESTORE TEST (mode repeat; order D1) replays recorded actions from three kinds of starts of one recording:
  falls       8 / 16 / 24 / 40 steps before every fall; the verdict uses 24
  recoveries  24 steps before a recovery (T24 rule: tilt 20 deg or more in an episode without a fall), until 25 steps after it
  walking     49 steps in which the robot stays below 20 deg, from 32 rows before the start (or the start of the episode)
              until 25 rows after the window; half of these starts have 1 to 31 rows of history, one such start per episode
Starts with fewer than 32 rows of history are also counted alone. `go2_branch_lib.py verdict DIR ...` pools the recordings
of one floor (same walker, same condition, other seeds), so that a floor with rare falls can reach the minimum.
A floor gets PASS when, 24 steps before the fall, at least 90 % of the falls repeat within 5 steps; the median tilt
difference after 8 steps is at most 1 deg (falls and walking); at most 1 % of the walking starts fall; and there are at least
30 falls and 300 walking starts. With fewer it says TOO FEW and never PASS. Intervals are 95 %: Wilson for shares (by start),
bootstrap for the median. They are printed; the point values decide.

THE START MOMENTS (mode moments) read one file of go2_moments.py `select`, made in another process. The restoring process
takes robots, seed, floor, load and commands from the file, so that every robot gets the same body again; mass, centre of
mass and friction of every robot are compared with the recorded ones, and any difference stops the run. Each start then runs
16 times for 50 steps with the policy acting. The runs differ by the observation noise of the task only (and by the GPU's
summation order): no start error, no action noise. The result has the format of go2_moments.write_runs().

Open points (the orders give no number or leave the reading open):
  - "a minimum number of falls" = 30 per floor: if only 75 % of the falls really repeat, 30 falls pass in less than 5 % of the tests
  - "almost no new falls" = at most 1 % of at least 300 walking starts: with none in 300 the interval still ends near 1 %
  - "tilt difference after 8 steps" = the median; the 90th percentile is printed beside it
  - recoveries have no limit in the orders: new falls and tilt are printed, they do not decide
  - pilot: 60 starts = 20 of each group from the given file, drawn by seed; a group with fewer is not filled up by others
  - go2_moments.load_runs() accepts 16 runs only: with the fallback of 4 runs its RUNS must change too
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import traceback
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1] / "model_based" / "analysis"))
from pre_reset_transitions import TransitionBuffer, array, sha256

LATE = 5                     # a repeated fall counts within +-5 steps of the recorded one
MODEL_HISTORY = 32           # rows that the world model reads before a start
REPEAT_AT, AFTER, CALM_TILT = 24, 25, 20.0            # deciding offset; rows that must follow an event; T24's tilt limit
MIN_FALLS, MIN_WALKING, MIN_REPEAT, MAX_TILT_DEG, MAX_NEW_FALLS = 30, 300, 0.90, 1.0, 0.01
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


def end_on_error():
    """For `finally` and `except`: with an error on its way, print it and end the process. Closing the simulator after an error can hang."""
    if sys.exc_info()[0]:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)


# ---------------------------------------------------------------- full state
def snapshot(base, feet):
    """The fields that the normal recorder does not store, taken at its pre-step hook (N robots first).
    feet = (indices in the robot's body list, indices in the contact sensor's list); the two orders differ."""
    d, term = base.scene["robot"].data, base.command_manager.get_term("base_velocity")
    out = dict(sim_root_pose=d.root_pose_w, sim_root_vel=d.root_vel_w, sim_joint_pos=d.joint_pos,
               sim_joint_vel=d.joint_vel, sim_joint_vel_target=d.joint_vel_target, sim_torque=d.applied_torque,
               sim_foot_height=d.body_link_pose_w[:, feet[0], 2], sim_episode_length=base.episode_length_buf)
    out.update({f"sim_{k}": getattr(term, k) for k in COMMAND_FIELDS})
    if hasattr(term, "asked_command"):
        out["sim_asked_command"] = term.asked_command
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


def command_ramp(term, rate, dt, from_start=False):
    """The forward and sideways command moves to its new value by at most `rate` m/s in each second (length of the change in the plane). The start command of
    an episode comes at once, or with from_start it begins at zero too (orders 17.41); the turn command is untouched. Draws nothing: the same seed asks for the same commands until the first difference in the walk."""
    import torch
    goal, given = term.vel_command_b[:, :2].clone(), term.vel_command_b[:, :2].clone()
    resample, update = term._resample_command, term._update_command

    def _resample(env_ids):
        resample(env_ids)
        goal[env_ids] = term.vel_command_b[env_ids, :2]
        first = torch.zeros(len(goal), dtype=torch.bool, device=goal.device)
        first[env_ids] = True
        first &= term.command_counter == 0                                      # a reset: IsaacLab sets the counter to 0 before it draws
        given[first] = 0.0 if from_start else torch.where(term.is_standing_env[first, None], 0.0, goal[first])
        if from_start:                                                          # the very first observation is taken before any update
            term.vel_command_b[first, :2] = 0.0

    def _update():
        update()
        goal[term.is_standing_env] = 0.0
        step = goal - given
        size = step.norm(dim=1, keepdim=True)
        given.add_(step * torch.clamp(rate * dt / size.clamp_min(1e-9), max=1.0))
        term.vel_command_b[:, :2] = given
    term._resample_command, term._update_command, term.asked_command = _resample, _update, goal      # asked_command: written into every recording by snapshot()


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
            jobs.append(dict(env=n, start=t0, fall=fall, history=t0 - first))
    return jobs[:limit], dict(skipped, over_limit=max(0, len(jobs) - limit))


def choose_calm(trace, before, max_len, limit, walking, recovery_row, seed):
    """(recovery starts, walking starts), see the text at the top. `fall` is the last recorded row of the window here."""
    done, fall, steps = trace["done"], trace["terminated"] & ~trace["time_out"], before + AFTER
    tilt = tilt_deg(trace["next_state"][..., 6:9])
    rng, recoveries, short, long = np.random.default_rng(seed), [], [], []
    for n in range(done.shape[1]):
        first = 0
        for e in [*np.flatnonzero(done[:, n]).tolist(), len(done) - 1]:
            def job(t0):
                return dict(env=n, start=t0, fall=t0 + steps - 1, history=t0 - first)

            def in_time(t0):
                return trace["sim_episode_length"][t0, n] + steps < max_len

            def calm(t0):
                return in_time(t0) and (tilt[max(first, t0 - MODEL_HISTORY):t0 + steps + AFTER, n] < CALM_TILT).all()
            R = None if e < first or fall[e, n] else recovery_row(tilt[first:e + 1, n])
            if R is not None and in_time(first + R + 1 - before):
                recoveries.append(job(first + R + 1 - before))
            last = e - steps - AFTER                              # the episode goes on for AFTER rows behind the window
            early = [t for t in range(first + 1, min(first + MODEL_HISTORY - 1, last) + 1) if calm(t)]
            if early:
                short.append(job(int(rng.choice(early))))
            long += [job(t) for t in range(first + MODEL_HISTORY, last + 1, steps) if calm(t)]
            first = e + 1

    def draw(jobs, k):
        return [jobs[i] for i in sorted(rng.choice(len(jobs), min(k, len(jobs)), replace=False))] if jobs else []
    few = draw(short, walking // 2)
    return draw(recoveries, limit), few + draw(long, walking - len(few))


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


def run_round(env, rec, policy, trace, jobs, steps, feet, replay=False, sigma=None, action_noise=0.0, gen=None):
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
def repeat_test(run, trace, jobs, steps):
    """Same start, same actions. One row per start; `event_step` is the step number of the recorded fall (or window end)."""
    rows = []
    for part in rounds(jobs):
        data = run(jobs=part, steps=steps, replay=True).data
        for j in part:
            n, t0 = j["env"], j["start"]
            event, tilt = j["fall"] + 1 - t0, {}
            for k in (1, 4, 8):            # only while both runs are still in the same episode
                if k <= event and not data["done"][:k - 1, n].any():
                    tilt[str(k)] = abs(float(tilt_deg(data["next_state"][k - 1, n, 6:9])
                                             - tilt_deg(trace["next_state"][t0 + k - 1, n, 6:9])))
            rows.append(dict(robot=n, start=t0, history=j["history"], event_step=event, fall_step=fall_step(data, n), tilt=tilt,
                             readback=float(np.abs(data["state"][0, n] - trace["state"][t0, n]).max())))
    return rows


def wilson(k, n):
    """95 % interval of a share."""
    if not n:
        return [0.0, 1.0]
    z, p = 1.959964, k / n
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [max(0.0, (mid - half) / (1 + z * z / n)), min(1.0, (mid + half) / (1 + z * z / n))]


def repeat_summary(rows, falls):
    """falls: `good` = falls again within LATE steps of the recorded fall. Otherwise `good` = no fall in the window."""
    at, event = np.array([r["fall_step"] for r in rows], int), np.array([r["event_step"] for r in rows], int)
    good = (at > 0) & (np.abs(at - event) <= LATE) if falls else at == 0
    short = np.array([r["history"] < MODEL_HISTORY for r in rows], bool)
    out = dict(starts=len(rows), good=int(good.sum()), ci95=wilson(int(good.sum()), len(rows)), short_history=int(short.sum()),
               short_history_good=int(good[short].sum()), fell_early=int(((at > 0) & (at < event - LATE)).sum()),
               readback_error=max([r["readback"] for r in rows], default=0.0), tilt_diff_deg={})
    for k in ("1", "4", "8"):
        v = np.array([r["tilt"][k] for r in rows if k in r["tilt"]])
        if len(v):
            again = np.median(np.random.default_rng(0).choice(v, (2000, len(v))), axis=1)
            out["tilt_diff_deg"][k] = dict(n=len(v), median=float(np.median(v)), ci95=np.percentile(again, [2.5, 97.5]).tolist(),
                                           p90=float(np.percentile(v, 90)))
    return out


def repeat_line(name, x, falls):
    n, good, tilt = x["starts"], x["good"], x["tilt_diff_deg"].get("8")
    if not n:
        return f"  {name}: no starts"
    k, ci, few = good, x["ci95"], x["short_history_good"]
    if not falls:
        k, ci, few = n - good, [1 - ci[1], 1 - ci[0]], x["short_history"] - few
    return (f"  {name}: {'fall again within ' + str(LATE) + ' steps' if falls else 'new falls'} {k} of {n} = {k / n:.1%} "
            f"[{ci[0]:.1%}, {ci[1]:.1%}]" + (f", too early {x['fell_early']}" if falls else "")
            + f"; with fewer than {MODEL_HISTORY} rows of history {few} of {x['short_history']}; "
            + (f"tilt difference after 8 steps median {tilt['median']:.2f} [{tilt['ci95'][0]:.2f}, {tilt['ci95'][1]:.2f}], "
               f"p90 {tilt['p90']:.2f} deg (n {tilt['n']}); " if tilt else "") + f"restore error {x['readback_error']:.1e}")


def restore_verdict(results):
    """(PASS | FAIL | TOO FEW, lines) from the result.json contents of one floor."""
    where = [{k: v for k, v in r["condition"].items() if k != "seed"} for r in results]
    if any(w != where[0] for w in where) or len({r["condition"]["seed"] for r in results}) != len(results):
        raise ValueError("only recordings of one walker in one condition, each with another seed, can be pooled")
    if not all(r["complete"] and str(REPEAT_AT) in r.get("repeat", {}) for r in results):
        raise ValueError(f"a recording did not finish, or has no repeat test {REPEAT_AT} steps before the falls")
    f, rec, w = (repeat_summary([x for r in results for x in part(r)], falls) for part, falls in (
        (lambda r: r["repeat"][str(REPEAT_AT)], True), (lambda r: r["recoveries"], False), (lambda r: r["walking"], False)))
    fail, few = [], []
    if not all(r["constants_unchanged"] for r in results):
        fail.append("mass, centre of mass or friction changed")
    for name, x, least in (("falls", f, MIN_FALLS), ("walking starts", w, MIN_WALKING)):
        if x["starts"] < least:
            few.append(f"{x['starts']} {name} of {least}")
        elif not x["tilt_diff_deg"].get("8", dict(median=math.inf))["median"] <= MAX_TILT_DEG:
            fail.append(f"tilt difference of the {name}")
    if f["starts"] >= MIN_FALLS and f["good"] < MIN_REPEAT * f["starts"]:
        fail.append("falls do not repeat")
    if w["starts"] >= MIN_WALKING and w["starts"] - w["good"] > MAX_NEW_FALLS * w["starts"]:
        fail.append("new falls in walking")
    verdict = "FAIL" if fail else "TOO FEW" if few else "PASS"
    return verdict, [repeat_line(f"falls, {REPEAT_AT} steps before", f, True), repeat_line("recoveries", rec, False),
                     repeat_line("walking", w, False),
                     f"  RESTORE friction x{where[0]['friction']:g}: {verdict}" + (f" ({'; '.join(fail + few)})" if fail or few else "")]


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


# ---------------------------------------------------------------- start moments of go2_moments.py
MOMENT_GROUPS = ("fall", "recovery", "walking")


def load_moments(path, checkpoint, task):
    """(arrays, metadata, arguments that rebuild the recorded process). Refuses what cannot be restored faithfully."""
    refuse_sealed(path)
    with np.load(path, allow_pickle=False) as z:
        m, meta = {k: z[k] for k in z.files if k != "metadata"}, json.loads(str(z["metadata"]))
    if "moments" not in meta or meta["task"] != task or not len(m["moment_id"]):
        raise ValueError(f"{path} is not a file of go2_moments.py select for {task}")
    if meta["checkpoint_sha256"] != sha256(checkpoint):
        raise ValueError(f"{checkpoint} is not the policy of the recording ({meta['checkpoint_sha256'][:12]})")
    if not meta["policy_noise"] or meta["push_enabled"]:
        raise ValueError("the recording needs observation noise on and pushes off")
    load = meta.get("side_load")
    if load and not load.get("verified"):
        raise ValueError("the recording has the old side load (a force); never mix the two loads")
    return m, meta, dict(num_envs=meta["num_envs"], seed=meta["seed"], cmd_resample_s=meta["command_resampling_s"][0],
                         friction=(meta.get("friction_shift") or {}).get("factor", 1.0), command_list=bool(meta.get("command_list")),
                         side_load_kg=load["load_kg"] if load else 0.0, side_load_offset_m=load["left_m"] if load else 0.10)


def moments_trace(m, num_envs):
    """The moments as a trace for run_round: row = moment, the same row for every robot (views, no copies)."""
    return {k: np.broadcast_to(v[:, None], (len(v), num_envs, *v.shape[1:]))
            for k, v in m.items() if k.startswith("sim_") or k in ("previous_action", "command", "state", *TIMERS)}


def compare_constants(now, recorded):
    for k, v in now.items():
        if v.shape != recorded[k].shape or not np.array_equal(v, recorded[k]):
            gap = f"largest difference {np.abs(v - recorded[k]).max():.3g}" if v.shape == recorded[k].shape else f"{v.shape} against {recorded[k].shape}"
            raise RuntimeError(f"{k} of the robots are not those of the recording ({gap}); nothing was simulated")


def pilot_starts(groups, count, seed):
    rng = np.random.default_rng(seed)
    return sorted(int(i) for g in MOMENT_GROUPS for ix in [np.flatnonzero(groups == g)]
                  for i in (rng.choice(ix, min(count // 3, len(ix)), replace=False) if len(ix) else []))


def moments_test(run, m, starts, runs, steps):
    """(fall step [starts, runs], 0 = no fall; largest difference between restored and asked state [starts, runs])."""
    fall, gap = np.zeros((len(starts), runs), int), np.zeros((len(starts), runs))
    for part in rounds([dict(env=int(m["env"][i]), start=i, row=k, run=r) for r in range(runs) for k, i in enumerate(starts)]):
        data = run(jobs=part, steps=steps).data
        for j in part:
            fall[j["row"], j["run"]] = fall_step(data, j["env"])
            gap[j["row"], j["run"]] = np.abs(data["state"][0, j["env"]] - m["state"][j["start"]]).max()
    return fall, gap


def mixed_endings(fall, groups):
    """{group: starts, starts with mixed endings, 95 % interval of their share, share of runs that fall}."""
    share, out = (fall > 0).mean(1), {}
    for g in ("all", *MOMENT_GROUPS):
        s = share if g == "all" else share[groups == g]
        k = int(((s > 0) & (s < 1)).sum())
        out[g] = dict(starts=len(s), mixed=k, ci95=wilson(k, len(s)), fell=float(s.mean()) if len(s) else 0.0)
    return out


def write_runs(path, moments_file, m, meta, fall, gap):
    """The format of go2_moments.write_runs() (that file hides the GPU when it is imported, so it cannot run in here)."""
    noise = f"observation noise of the task only; no start error, no action noise; {fall.shape[1]} runs, seed {meta['seed']}"
    with Path(path).open("xb") as f:
        np.savez_compressed(f, moment_id=m["moment_id"], fall_step=fall.astype(np.int64), start_gap=gap.astype(np.float64),
                            metadata=json.dumps(dict(moments_sha256=sha256(moments_file), checkpoint_sha256=meta["checkpoint_sha256"],
                                                     constants_equal=True, variation=noise)))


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


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] != "verdict":
        sys.exit("usage: go2_branch_lib.py verdict OUT ...   (folders of go2_branch_record.py --mode repeat, one floor)")
    print("\n".join(restore_verdict([json.loads((Path(p) / "result.json").read_text()) for p in sys.argv[2:]])[1]))
