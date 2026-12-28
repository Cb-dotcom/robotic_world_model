"""Per-update record of what the policy meets in imagination (p15_train.py / e1_train.py --record-imagination).

Watches a BaseEnv: it changes no value and draws no random number, so a recorded run trains exactly like an unrecorded
one. One json line per PPO update in <run folder>/imagination_log.jsonl. The values cover the num_envs x num_steps
imagined robot-steps of that update; an episode is counted in the update in which it ends.
  iteration, time (unix s at the end of the update), seconds (imagined robot-seconds)
  history_*, reset_*, cold_*   by kind of start:
      history  memory filled from a recorded history     reset  recorded physical reset state, empty memory
      cold     one recorded row, empty memory (resets of the "paper" and "shipped" modes)
    _seconds   imagined robot-seconds in episodes of this kind
    _episodes  ended episodes = falls + time-outs
    _falls     imagined falls: the stop output ended the episode (a stop on the time-out step counts as a time-out)
    _falls_early   those of them in the first second after the start
    _tilt45    episodes in which the predicted body passed 45 degrees (counted when it first does)
    _tilt45_falls  falls in whose episode the body had passed 45 degrees
    _tilt60, _tilt60_falls   the same for 60 degrees, the simulator's fall limit (terminations.py, PLAN_FALL_TILT_RAD)
  tracking     mean of exp(-|command - speed|^2 / 0.25), forward and sideways; null if the task has no such term
  speed_ratio  sum of predicted speed / sum of commanded speed (forward and sideways)
  uncertainty  mean disagreement of the ensemble per robot-step
  penalty_per_step  mean penalty term, as added to the reward of one step (weight x penalty x step time)
  gpu_peak_mib  highest GPU memory PyTorch held so far; only on a GPU
"""
import json
import math
import time

import torch

KINDS = ("history", "reset", "cold")
COUNTS = ("steps", "episodes", "falls", "falls_early", "tilt45", "tilt45_falls", "tilt60", "tilt60_falls")
SUMS = ("tracking", "speed", "command", "uncertainty", "penalty")
COS_LIMITS = [math.cos(math.radians(d)) for d in (45.0, 60.0)]


class ImaginationRecorder:
    def __init__(self, env, path):
        self.env, self.path = env, path
        self.kind = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)       # prepare_imagination: histories
        self.tilted = torch.zeros(len(COS_LIMITS), env.num_envs, dtype=torch.bool, device=env.device)
        self.kinds = torch.arange(len(KINDS), device=env.device)
        self._zero()
        step, reward, history, startup = (env.imagination_step, env._compute_imagination_reward_terms,
                                          env._reset_imagination_history, env._startup_mask)

        def _startup(n):
            self._mask = startup(n)
            return self._mask

        def _history(env_ids, *args):
            self._mask = None
            out = history(env_ids, *args)
            kind = 0 if getattr(env, "warm_start_resets", False) else 2
            self.kind[env_ids] = kind if self._mask is None else torch.where(self._mask, 1, kind)
            return out

        def _reward(states, *args):
            g, v = states["projected_gravity"], states["base_lin_vel"][:, :2]
            self._tilt = torch.stack([-g[:, 2] < c * g.norm(dim=1) for c in COS_LIMITS])
            self.sums["speed"] += v.norm(dim=1).double().sum()              # before an imagined push changes it
            self.sums["command"] += env.base_velocity[:, :2].norm(dim=1).double().sum()
            return reward(states, *args)

        def _step(*args):
            kind = self.kind.clone()                                        # kinds and ages before this step's resets
            self._early = (env.episode_length_buf + 1) * env._step_dt <= 1.0 + 1e-6
            out = step(*args)
            self._row(kind, out[2].bool(), out[3]["time_outs"].bool())
            return out

        env.imagination_step, env._compute_imagination_reward_terms = _step, _reward
        env._reset_imagination_history, env._startup_mask = _history, _startup

    def _zero(self):
        self.counts = torch.zeros(len(COUNTS), len(KINDS), dtype=torch.long, device=self.env.device)
        self.sums = {k: torch.zeros((), dtype=torch.float64, device=self.env.device) for k in SUMS}

    def _row(self, kind, done, time_out):
        env = self.env
        fall, first = done & ~time_out, self._tilt & ~self.tilted
        self.tilted = self.tilted | self._tilt
        for i, x in enumerate((torch.ones_like(done), done, fall, fall & self._early,
                               first[0], fall & self.tilted[0], first[1], fall & self.tilted[1])):
            self.counts[i] += (x[:, None] & (kind[:, None] == self.kinds)).sum(0)
        self.tilted = self.tilted & ~done
        track = env.imagination_reward_per_step.get("track_lin_vel_xy_exp")
        self.sums["tracking"] += math.nan if track is None else track.double().sum()
        self.sums["uncertainty"] += env.epistemic_uncertainty.double().sum()
        paid = getattr(env, "paid_signal", None)                                 # penalty_control.py: another robot's, or the distance to START
        self.sums["penalty"] += (env.f1_penalty if env._f1_on() else env.epistemic_uncertainty if paid is None else paid).double().sum()

    def write(self, iteration):
        """End of one PPO update: append its line and start again from zero."""
        env, count = self.env, {k: dict(zip(KINDS, row)) for k, row in zip(COUNTS, self.counts.tolist())}
        s, n = {k: float(v) for k, v in self.sums.items()}, max(sum(count["steps"].values()), 1)
        rec = dict(iteration=iteration, time=round(time.time(), 2), seconds=n * env._step_dt)
        for k in KINDS:
            rec[f"{k}_seconds"] = count["steps"][k] * env._step_dt
            rec.update({f"{k}_{c}": count[c][k] for c in COUNTS[1:]})
        rec.update(tracking=s["tracking"] / n, speed_ratio=s["speed"] / s["command"] if s["command"] else None,
                   uncertainty=s["uncertainty"] / n,
                   penalty_per_step=env.uncertainty_penalty_weight * env._step_dt * s["penalty"] / n)
        rec = {k: None if isinstance(v, float) and not math.isfinite(v) else v for k, v in rec.items()}
        if torch.device(env.device).type == "cuda":
            rec["gpu_peak_mib"] = round(torch.cuda.max_memory_reserved() / 2 ** 20)
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        self._zero()
