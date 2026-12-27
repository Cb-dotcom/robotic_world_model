"""go2_small_gate.py on hand-made numbers (CPU): the choice of the quarter, the two shares, and the rows around a change."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import go2_small_gate as g  # noqa: E402


def test_shares():
    gain, robot = np.r_[np.full(10, 3.), np.zeros(30)], np.arange(40)
    a, b = g.shares(gain, gain, robot)
    assert a[0] == pytest.approx(3 - .75) and b[0] == 1
    a, b = g.shares(-gain, gain, robot)
    assert a[0] == pytest.approx(-.75) and b[0] == 0
    x = np.zeros(4000)
    a, b = g.shares(x, np.ones(4000), np.arange(4000) // 10)                     # no signal at all: blind
    assert a[0] == pytest.approx(0) and abs(g.top(x)[:1000].mean() - .25) < .06


def test_rows_around_a_change(tmp_path):
    T, N, c = 400, 3, g.fc
    z = {k: np.zeros((T, N, n), np.float32) for k, n in (("command", 3), ("next_state", 45), ("state", 45), ("action", 12), ("previous_action", 12), *((t, 4) for t in c.sm.TIMERS))}
    z.update({k: np.zeros((T, N), bool) for k in ("done", "terminated", "time_out")}, sim_time_left=np.full((T, N), 9.))
    deg = np.tile(np.arange(T)[:, None] * .1, (1, N))
    z["state"][..., 6], z["state"][..., 8] = np.sin(np.radians(deg)), -np.cos(np.radians(deg))
    z["next_state"][:-1] = z["state"][1:]
    z["action"][..., 0] = np.arange(T)[:, None]
    z["command"][100:, 0, 0], z["command"][100:, 1, 1] = 1.2, -1.5
    z["done"][120, 1] = z["terminated"][120, 1] = z["done"][140, 1] = z["terminated"][140, 1] = True
    np.savez(tmp_path / "trace.npz", **z, metadata=json.dumps({}))
    m = g.moments(tmp_path / "trace.npz", "r")
    assert len(m["S"]) == 2 and m["fell"].tolist() == [False, True] and m["robot"].tolist() == ["r/0", "r/1"]
    assert np.allclose(m["real"][0], np.arange(101, 176) * .1, atol=1e-3) and np.isfinite(m["real"][1]).sum() == 21      # rows 100 to 120
    assert np.allclose(g.up.tilt(m["S"][0, -1]), 10, atol=1e-3) and m["A"][0, 31, 0] == 100 and m["A"].shape == (2, 106, 12)
    assert m["cue"][1, :10].tolist() == pytest.approx([0, 0, 0, 0, -1.5, 0, 0, -1.5, 0, 1.5]) and m["cue"].shape == (2, 55)
