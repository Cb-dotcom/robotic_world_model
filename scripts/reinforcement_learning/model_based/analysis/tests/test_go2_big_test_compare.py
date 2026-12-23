"""E3: old 32-robot fall test against the big one, on made-up falls."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import go2_big_test_compare as g  # noqa: E402
from episode_stats import EpisodeStats  # noqa: E402
from fall_rate import falls_per_1000s  # noqa: E402


def make(folder, n, steps, risk, seed=1, first_only=False, **meta):
    """Falls with probability `risk` (scalar or per robot) per step, written as eval_episode_stats.py writes them."""
    rng, s, age = np.random.default_rng(seed), EpisodeStats(n, 0.02, 20.0), np.zeros(n, int)
    for t in range(steps):
        age += 1
        fall = rng.random(n) < risk
        if first_only:
            fall &= age == t + 1
        late = age >= 1000
        s.step(np.zeros((n, 2)), np.zeros((n, 2)), fall | late, late & ~fall)
        age[fall | late] = 0
    s.finish()
    folder.mkdir()
    with open(folder / "e.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(s.episodes[0]))
        w.writeheader()
        w.writerows(s.episodes)
    (folder / "e_summary.json").write_text(json.dumps(dict(dict(
        checkpoint="p.pt", task="Go2", num_envs=n, num_steps=steps, no_push=False, cmd_resample_s=10.0, step_dt=0.02,
        episode_length_s=20.0, friction_shift=None, seed=seed, summary=s.summary()), **meta)))
    return folder / "e.csv"


def test_rate_with_independent_falls_is_close_to_the_poisson_interval():
    falls = np.random.default_rng(0).poisson(.05, 4096)
    r = g.rate(falls, np.full(4096, 40.0))
    want = falls_per_1000s(int(falls.sum()), 4096 * 40.0)
    assert r["per_1000s"] == pytest.approx(want[0])
    if r["cluster_factor"] == 1:
        np.testing.assert_allclose((r["lo"], r["hi"]), want[1:], rtol=2e-3)
    else:
        assert r["lo"] <= want[1] and r["hi"] >= want[2]


def test_falls_of_one_robot_do_not_count_as_many():
    spread, one = np.zeros(32), np.zeros(32)
    spread[:20], one[0] = 1, 20
    e = np.full(32, 200.0)
    a, b = g.rate(spread, e), g.rate(one, e)
    assert a["per_1000s"] == b["per_1000s"] and a["cluster_factor"] == 1 and b["cluster_factor"] > 15
    assert b["hi"] - b["lo"] > 3 * (a["hi"] - a["lo"])


def test_interval_covers_the_truth_when_robots_differ():
    rng, hit = np.random.default_rng(2), 0
    for _ in range(400):
        risk = rng.gamma(.5, 2 * 2.0, 64)                      # falls per robot: mean 2, very different robots
        r = g.rate(rng.poisson(risk), np.full(64, 1000.0))
        hit += r["lo"] <= 2.0 <= r["hi"]
    assert hit / 400 > 0.90


def test_no_falls_gives_a_finite_upper_limit():
    r = g.rate(np.zeros(32), np.full(32, 200.0))
    assert r["per_1000s"] == r["lo"] == 0 and r["hi"] == pytest.approx(1000 * 3.689 / 6400, rel=.1)


def test_same_policy_agrees_and_first_episode_falls_are_seen(tmp_path):
    old = [g.read(make(tmp_path / f"o{s}", 32, 10000, 4e-4, seed=s)) for s in (42, 43)]
    big = [g.read(make(tmp_path / "b", 1024, 2000, 4e-4))]
    r = g.compare(old, big)
    rows = r["rows"]
    assert r["agrees"] and rows["all"]["old"]["robots"] == 64
    for k in ("old", "big"):
        assert rows["first episode"][k]["falls"] + rows["later episodes"][k]["falls"] == rows["all"][k]["falls"]
        assert rows["first episode"][k]["seconds"] + rows["later episodes"][k]["seconds"] == \
            pytest.approx(rows["all"][k]["seconds"])
    assert rows["all"]["big"]["seconds"] == pytest.approx(1024 * 40)
    assert rows["first second after any start"]["big"]["per_1000s"] == pytest.approx(20, rel=.4)
    # falls only in the first episode: 1 of 10 episodes in the old test, 1 of 2 in the big one
    start = [g.read(make(tmp_path / "s", 1024, 2000, 4e-4, first_only=True))]
    assert g.compare(old, start)["rows"]["later episodes"]["big"]["falls"] == 0


def test_refusals(tmp_path):
    a, b = make(tmp_path / "a", 32, 2000, 1e-3), make(tmp_path / "b", 64, 2000, 1e-3, seed=2)
    c = make(tmp_path / "c", 32, 2000, 1e-3, seed=3, friction_shift=dict(factor=.3))
    d = make(tmp_path / "d", 32, 1500, 1e-6, seed=4)
    A, B, C, D = map(g.read, (a, b, c, d))
    with pytest.raises(ValueError, match="differ in n"):
        g.compare([A], [A, B])
    with pytest.raises(ValueError, match="differ in condition"):
        g.compare([A], [C])
    with pytest.raises(ValueError, match="same seed"):
        g.compare([A, A], [B])
    with pytest.raises(ValueError, match="fewer than two"):
        g.compare([A], [D])
    with pytest.raises(ValueError, match="differ in n"):
        g.main(["--arms", str(a), str(b)])
    assert g.main(["--arms", str(a), str(a)]) == 0
    with pytest.raises(ValueError, match="refused"):
        g.read(tmp_path / "holdout" / "e.csv")
    lines = a.read_text().splitlines()
    a.write_text("\n".join(lines[:-1]))
    with pytest.raises(ValueError, match="do not cover"):
        g.read(a)


def test_command_line(tmp_path, capsys):
    a, b = make(tmp_path / "a", 32, 4000, 1e-3), make(tmp_path / "b", 1024, 2000, 1e-3, seed=2)
    out = tmp_path / "r.json"
    assert g.main(["--old", str(a), "--big", str(b), "--out", str(out)]) == 0
    assert "RESULT: the big test" in capsys.readouterr().out and json.loads(out.read_text())["rows"]
    with pytest.raises(SystemExit):
        g.main(["--old", str(a), "--big", str(b), "--out", str(out)])
