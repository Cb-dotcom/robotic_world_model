# SPDX-License-Identifier: BSD-3-Clause
"""T36: every command transition and the time at risk after it, for a real-env evaluation (numpy only).

Opt-in: rsl_rl/eval_episode_stats_cmdlog.py runs eval_episode_stats.py UNCHANGED with EpisodeStats replaced by
LoggingEpisodeStats below. LoggingEpisodeStats is EpisodeStats plus an observer: it calls EpisodeStats.step / finish
first and never changes their inputs or state, so episodes.csv and episodes_summary.json are the same; it draws no
random numbers and does not touch the simulator (it only reads the command term's tensors), so the RNG stream is the
same.

One row per COMMAND INTERVAL (the time one command was in force), written to <out_csv stem>_cmd_intervals.csv:
  env, episode_start (global step, = EpisodeStats 'start'), interval (0 = the episode's first command), kind
  (episode_start | resample), t0_steps (episode step the interval starts at; resample: the EpisodeStats step count at
  which the new command is first read), length_steps, end (fall | time_out | resample | censored), cmd_vx, cmd_vy, cmd_wz
  (the command read after the interval's first step), heading_target (NaN without a heading command), jump_xy |new - old|
  of the xy command and jump_wz (new - old yaw-rate command; NaN at an episode start), detected_by (time_left: the
  command term's resampling timer jumped up; xy_jump: fallback, an xy change > 1e-6, which misses a resample to the same
  xy command, e.g. standing -> standing).
So: time since the last transition at a fall = length_steps x step_dt of the interval that ends in 'fall'; time at
risk after a transition = the interval lengths; transition magnitudes = jump_xy, jump_wz. Conventions follow
EpisodeStats (the measurement after a done step belongs to the new episode; the interval lengths of an episode sum to
its EpisodeStats length; the last interval's length is EpisodeStats' steps_since_cmd_change when the change was an xy
change). <stem>_cmd_summary.json holds the counts, the hazard table by time since the transition (per kind) and the
consistency checks against EpisodeStats' episodes.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from episode_stats import EpisodeStats  # noqa: E402

FIELDS = ("env", "episode_start", "interval", "kind", "t0_steps", "length_steps", "end", "cmd_vx", "cmd_vy", "cmd_wz",
          "heading_target", "jump_xy", "jump_wz", "detected_by")
BINS_S = (0.0, 0.5, 1.0, 2.0, 3.3, 5.1, 10.0, 20.0, math.inf)


def _np(x, n, cols=None):
    """A tensor (torch: detach / cpu) or array as float64 [n] or [n, cols]."""
    if x is None:
        return None
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    x = np.asarray(x, dtype=np.float64)
    if cols is None:
        return x.reshape(n)
    x = x.reshape(n, -1)
    return np.concatenate([x, np.full((n, max(0, cols - x.shape[1])), np.nan)], axis=1)[:, :cols]


class CommandIntervals:
    def __init__(self, n_envs, step_dt):
        self.n, self.dt = int(n_envs), float(step_dt)
        self.rows = []
        self._t = 0
        self._len = np.zeros(self.n, dtype=np.int64)
        self._open = [None] * self.n
        self._prev_cmd = np.full((self.n, 3), np.nan)
        self._prev_tl = None

    def _start(self, i, kind, t0, ep_start, interval, cmd, heading, prev, by):
        self._open[i] = dict(env=i, episode_start=ep_start, interval=interval, kind=kind, t0_steps=t0, cmd_vx=cmd[0], cmd_vy=cmd[1], cmd_wz=cmd[2],
                             heading_target=float("nan") if heading is None else float(heading),
                             jump_xy=float(np.linalg.norm(cmd[:2] - prev[:2])) if prev is not None else float("nan"),
                             jump_wz=float(cmd[2] - prev[2]) if prev is not None else float("nan"), detected_by=by)

    def _close(self, i, end):
        r = self._open[i]
        r.update(length_steps=int(self._len[i] - r["t0_steps"]), end=end)
        self.rows.append({k: r[k] for k in FIELDS})
        self._open[i] = None

    def step(self, cmd, done, time_out, time_left=None, heading=None):
        """Once per env.step, after EpisodeStats.step, with the same done / time_out and the command read after the step
        (cmd [n, 2 or 3]); time_left / heading: the command term's resampling timer and heading target (optional)."""
        n = self.n
        cmd = _np(cmd, n, 3)
        done = np.asarray(done, dtype=bool).reshape(-1)
        time_out = np.asarray(time_out, dtype=bool).reshape(-1) & done
        tl, hd = _np(time_left, n), _np(heading, n)
        self._len += 1
        by = "time_left" if tl is not None else "xy_jump"
        for i in range(n):
            h = None if hd is None else hd[i]
            if self._open[i] is None:                         # the first step: the first episode's command
                self._start(i, "episode_start", 0, 0, 0, cmd[i] if not done[i] else np.full(3, np.nan), h, None, by)
            if done[i]:
                self._close(i, "time_out" if time_out[i] else "fall")
                self._len[i] = 0
                self._start(i, "episode_start", 0, self._t + 1, 0, cmd[i], h, None, by)
                continue
            if tl is not None and self._prev_tl is not None:
                resampled = tl[i] > self._prev_tl[i] + 1e-6
            else:
                prev = self._prev_cmd[i]
                resampled = not np.isnan(prev[:2]).any() and float(np.linalg.norm(cmd[i, :2] - prev[:2])) > 1e-6
            if resampled:
                prev, o = self._prev_cmd[i].copy(), self._open[i]
                self._close(i, "resample")
                self._start(i, "resample", int(self._len[i]), o["episode_start"], o["interval"] + 1, cmd[i], h, prev, by)
        self._prev_cmd = cmd.copy()
        self._prev_tl = None if tl is None else tl.copy()
        self._t += 1

    def finish(self):
        for i in range(self.n):
            if self._open[i] is not None and self._len[i] > 0:     # as EpisodeStats.finish: an episode reset on the
                self._close(i, "censored")                        # last step has no step yet and is not an episode

    def summary(self, episodes=None):
        rows, dt = self.rows, self.dt
        out = dict(step_dt=dt, intervals=len(rows), resamples=sum(r["kind"] == "resample" for r in rows),
                   falls=sum(r["end"] == "fall" for r in rows), detected_by=sorted({r["detected_by"] for r in rows}),
                   falls_after=dict(episode_start=sum(r["end"] == "fall" and r["kind"] == "episode_start" for r in rows),
                                    resample=sum(r["end"] == "fall" and r["kind"] == "resample" for r in rows)))
        hz = {}
        for kind in ("episode_start", "resample"):
            L = np.array([r["length_steps"] for r in rows if r["kind"] == kind], dtype=np.float64) * dt
            F = np.array([r["end"] == "fall" for r in rows if r["kind"] == kind], dtype=bool)
            tab = []
            for a, b in zip(BINS_S[:-1], BINS_S[1:]):
                expo = float(np.clip(L - a, 0.0, b - a).sum())
                falls = int((F & (L > a) & (L <= b)).sum())
                tab.append(dict(bin_s=[a, b], falls=falls, exposure_s=expo, per_1000s=1000.0 * falls / expo if expo > 0 else None))
            hz[kind] = tab
        out["hazard_by_time_since_transition"] = hz
        if episodes is not None:                         # the intervals must tile EpisodeStats' episodes exactly
            by = {}
            for r in rows:
                b = by.setdefault((r["env"], r["episode_start"]), dict(length=0, falls=0, last=None))
                b["length"] += r["length_steps"]
                b["falls"] += r["end"] == "fall"
                b["last"] = r
            bad = [e for e in episodes if (e["env"], e["start"]) not in by or by[(e["env"], e["start"])]["length"] != e["length"]
                   or by[(e["env"], e["start"])]["falls"] != int(e["fall"])]
            out["checks"] = dict(episodes=len(episodes), interval_episodes=len(by), episodes_mismatched=len(bad),
                                 falls_equal=out["falls"] == sum(int(e["fall"]) for e in episodes), ok=not bad and len(by) == len(episodes))
        return out

    def write(self, stem, episodes=None):
        stem = Path(stem)
        with open(f"{stem}_cmd_intervals.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(self.rows)
        s = self.summary(episodes)
        Path(f"{stem}_cmd_summary.json").write_text(json.dumps(s, indent=1))
        return s


class LoggingEpisodeStats(EpisodeStats):
    """EpisodeStats + CommandIntervals. source(): (cmd [n, 3], time_left [n] | None, heading [n] | None) from the
    simulator's command term, or None (then the xy command EpisodeStats gets is used). out_stem: where finish() writes."""
    source = None
    out_stem = None

    def __init__(self, n_envs, step_dt, episode_length_s, std=0.5):
        super().__init__(n_envs, step_dt, episode_length_s, std=std)
        self.cmdlog = CommandIntervals(n_envs, step_dt)
        self.cmdlog_summary = None

    def step(self, cmd, act, done, time_out):
        super().step(cmd, act, done, time_out)
        src = type(self).source() if type(self).source is not None else None
        c, tl, hd = src if src is not None else (cmd, None, None)
        self.cmdlog.step(c, done, time_out, tl, hd)

    def finish(self):
        super().finish()
        self.cmdlog.finish()
        if type(self).out_stem is not None:
            self.cmdlog_summary = self.cmdlog.write(type(self).out_stem, self.episodes)
            print(f"[cmdlog] {self.cmdlog_summary['intervals']} command intervals, {self.cmdlog_summary['resamples']} "
                  f"resamples, checks {self.cmdlog_summary.get('checks')} -> {type(self).out_stem}_cmd_intervals.csv", flush=True)
