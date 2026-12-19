"""T36 command-transition logging (cmd_transitions.py, rsl_rl/eval_episode_stats_cmdlog.py) on synthetic rollouts, no
Isaac Sim: the default path is byte-identical (the evaluator and EpisodeStats files are pinned), LoggingEpisodeStats
gives exactly EpisodeStats' episodes and summary, consumes no random numbers, and its intervals tile every episode."""
import csv
import hashlib
import json
import random
import re
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest

AN = Path(__file__).resolve().parents[1]
RSL = AN.parents[1] / "rsl_rl"
sys.path[:0] = [str(AN), str(RSL)]
import cmd_transitions as ct  # noqa: E402
import episode_stats  # noqa: E402
from episode_stats import EpisodeStats  # noqa: E402

EVAL_SHA = "6f77d10207975a2390c5c76348f4c047001da7b13c3cd20662cbd7884c203f8e"     # eval_episode_stats.py at a2ef75b (T28 / T32)
DT, MAX, RESAMPLE = 0.02, 1000, 500


class Sim:
    """A Go2-like command schedule without physics: 20 s episodes, a 10 s resampling timer (Isaac Lab CommandTerm:
    time_left -= dt, resample at <= 0, reset resamples), falls at given episode steps, standing envs (xy = 0)."""

    def __init__(self, n, falls, standing=(), seed=0):
        self.rng = np.random.default_rng(seed)                       # the test's own stream, never the logger's
        self.n, self.falls, self.standing = n, falls, set(standing)
        self.cmd = np.zeros((n, 3))
        self.time_left = np.zeros(n)
        self.ep = np.zeros(n, dtype=int)
        self.k = np.zeros(n, dtype=int)
        for i in range(n):
            self._resample(i)

    def _resample(self, i):
        self.time_left[i] = 10.0
        self.cmd[i] = [0.0, 0.0, 0.0] if i in self.standing else self.rng.uniform(-1, 1, 3)

    def step(self):
        self.ep += 1
        done, tout = np.zeros(self.n, bool), np.zeros(self.n, bool)
        for i in range(self.n):
            f = self.falls.get(i, [])
            if self.k[i] < len(f) and self.ep[i] == f[self.k[i]]:
                done[i] = True
                self.k[i] += 1
            elif self.ep[i] >= MAX:
                done[i] = tout[i] = True
            if done[i]:
                self.ep[i] = 0
                self._resample(i)
        self.time_left -= DT
        for i in np.flatnonzero(self.time_left <= 0.0):
            self._resample(i)
        act = self.cmd[:, :2] * 0.9
        return self.cmd.copy(), act, done, tout


def roll(cls, steps=3000, source=True, **kw):
    sim = Sim(**kw)
    s = cls(sim.n, DT, MAX * DT)
    if source and cls is ct.LoggingEpisodeStats:
        cls.source = staticmethod(lambda: (sim.cmd, sim.time_left, sim.cmd[:, 2] * 3))
    for _ in range(steps):
        cmd, act, done, tout = sim.step()
        s.step(cmd[:, :2], act, done, tout)
    s.finish()
    cls.source = None
    return s


CASE = dict(n=6, falls={0: [37, 520, 900], 1: [499], 2: [501, 2]}, standing=(3,))


def same(a, b):
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


def test_the_default_path_files_are_unchanged():
    assert hashlib.sha256((RSL / "eval_episode_stats.py").read_bytes()).hexdigest() == EVAL_SHA
    pinned = json.loads((AN / "tests" / "pinned_scorers.json").read_text())["episode_stats.py"]
    assert hashlib.sha256((AN / "episode_stats.py").read_bytes()).hexdigest() == pinned


@pytest.mark.parametrize("source", [True, False])
def test_logging_stats_are_episode_stats_exactly_and_draw_no_random_numbers(source):
    base = roll(EpisodeStats, **CASE)
    np.random.seed(1234)
    random.seed(1234)
    st, rs = np.random.get_state(), random.getstate()
    log = roll(ct.LoggingEpisodeStats, source=source, **CASE)
    st2 = np.random.get_state()
    assert st[0] == st2[0] and np.array_equal(st[1], st2[1]) and st[2:] == st2[2:] and random.getstate() == rs
    assert same(base.episodes, log.episodes) and same(base.summary(), log.summary())
    for f in (AN / "cmd_transitions.py", RSL / "eval_episode_stats_cmdlog.py"):
        assert not re.search(r"np\.random|import random|\brandom\.|torch\.rand|manual_seed|\.seed\(", f.read_text()), f


def test_intervals_tile_every_episode_and_catch_the_resample_episode_stats_misses():
    s = roll(ct.LoggingEpisodeStats, **CASE)
    rows, summ = s.cmdlog.rows, s.cmdlog.summary(s.episodes)
    assert summ["checks"]["ok"] and summ["checks"]["falls_equal"] and summ["falls"] == sum(e["fall"] for e in s.episodes) == 6
    assert summ["detected_by"] == ["time_left"]
    for e in s.episodes:                                   # the last interval = EpisodeStats' time since the last change
        last = [r for r in rows if (r["env"], r["episode_start"]) == (e["env"], e["start"])][-1]
        if last["kind"] == "resample" and last["jump_xy"] > 1e-6:
            assert last["length_steps"] == e["steps_since_cmd_change"] and last["jump_xy"] == pytest.approx(e["last_cmd_jump"])
    standing = [r for r in rows if r["env"] == 3 and r["kind"] == "resample"]
    eps3 = [e for e in s.episodes if e["env"] == 3]
    assert standing and all(r["jump_xy"] == 0.0 for r in standing)       # standing -> standing resample: logged here,
    assert all(np.isnan(e["last_cmd_jump"]) for e in eps3)              # invisible to EpisodeStats (no xy change)
    assert {r["t0_steps"] for r in rows if r["kind"] == "resample"} <= {499, 500, 501}
    f0 = [r for r in rows if r["env"] == 0 and r["end"] == "fall"]
    assert [r["kind"] for r in f0] == ["episode_start", "resample", "resample"] and f0[0]["length_steps"] == 37
    assert f0[1]["t0_steps"] + f0[1]["length_steps"] == 520 and f0[2]["t0_steps"] + f0[2]["length_steps"] == 900
    hz = summ["hazard_by_time_since_transition"]
    total = sum(x["exposure_s"] for k in hz.values() for x in k)
    assert total == pytest.approx(6 * 3000 * DT) and sum(x["falls"] for k in hz.values() for x in k) == 6


def test_without_a_timer_the_xy_fallback_matches_episode_stats():
    s = roll(ct.LoggingEpisodeStats, source=False, **CASE)
    rows = s.cmdlog.rows
    assert {r["detected_by"] for r in rows} == {"xy_jump"} and s.cmdlog.summary(s.episodes)["checks"]["ok"]
    for e in s.episodes:
        last = [r for r in rows if (r["env"], r["episode_start"]) == (e["env"], e["start"])][-1]
        assert last["length_steps"] == e["steps_since_cmd_change"]
        assert (last["kind"] == "resample") == (not np.isnan(e["last_cmd_jump"]))


FAKE_EVAL = '''
import argparse, csv, json, os, sys
sys.path.insert(0, {an!r})
from episode_stats import EpisodeStats
sys.path.insert(0, {tests!r})
from test_cmd_transitions import Sim, CASE

class Term:
    def __init__(self, sim): self.sim = sim
    @property
    def command(self): return self.sim.cmd
    @property
    def time_left(self): return self.sim.time_left

class CM:
    def __init__(self, sim): self.t = Term(sim)
    def get_term(self, name): return self.t

class Base:
    def __init__(self, sim): self.command_manager = CM(sim)

def main():
    p = argparse.ArgumentParser(); p.add_argument("--out_csv"); a, _ = p.parse_known_args()
    sim = Sim(**CASE)
    base = Base(sim)
    stats = EpisodeStats(sim.n, 0.02, 20.0, std=0.5)
    for t in range(3000):
        cmd, act, done, tout = sim.step()
        stats.step(cmd[:, :2], act, done, tout)
    stats.finish()
    with open(a.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(stats.episodes[0].keys())); w.writeheader(); w.writerows(stats.episodes)
    open(os.path.splitext(a.out_csv)[0] + "_summary.json", "w").write(json.dumps(stats.summary(), default=str))

if __name__ == "__main__":
    main()
'''


def test_the_wrapper_runs_the_evaluator_file_unchanged_and_adds_the_interval_files(tmp_path, monkeypatch):
    import eval_episode_stats_cmdlog as w
    cls = ct.LoggingEpisodeStats
    for k in ("__init__", "source", "out_stem"):
        monkeypatch.setattr(cls, k, cls.__dict__[k])
    monkeypatch.setattr(cls, "base", None, raising=False)
    monkeypatch.setattr(episode_stats, "EpisodeStats", EpisodeStats)
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    fake = tmp_path / "fake_eval.py"
    fake.write_text(FAKE_EVAL.format(an=str(AN), tests=str(AN / "tests")))
    plain = tmp_path / "plain" / "episodes.csv"
    plain.parent.mkdir()
    monkeypatch.setattr(sys, "argv", [str(fake), "--out_csv", str(plain)])
    runpy.run_path(str(fake), run_name="__main__")                    # default path: the evaluator alone
    logged = tmp_path / "logged" / "episodes.csv"
    logged.parent.mkdir()
    w.run(["--out_csv", str(logged)], evaluator=str(fake))
    assert plain.read_bytes() == logged.read_bytes()
    assert (plain.parent / "episodes_summary.json").read_bytes() == (logged.parent / "episodes_summary.json").read_bytes()
    assert not (plain.parent / "episodes_cmd_intervals.csv").exists()
    summ = json.loads((logged.parent / "episodes_cmd_summary.json").read_text())
    assert summ["checks"]["ok"] and summ["detected_by"] == ["time_left"] and summ["resamples"] > 0
    with open(logged.parent / "episodes_cmd_intervals.csv") as f:
        rows = list(csv.DictReader(f))
    assert tuple(rows[0]) == ct.FIELDS and sum(r["end"] == "fall" for r in rows) == 6
    with pytest.raises(SystemExit, match="--out_csv is required"):
        w.install(["--num_envs", "4"])
