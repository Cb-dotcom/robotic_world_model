"""go2_fixed_checks.py: the limit and the choice of moments on hand-made rows (CPU). The real numbers are compared with the advisor's in the build note."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import go2_fixed_checks as c  # noqa: E402


def test_limit():
    h = dict(START=.0, s2=.01, **{"7101": .02, "7104": .09})
    assert c.missed(dict(H24=h, a=dict(h, START=.05, **{"7104": .9}))) == []
    assert len(c.missed(dict(H24=h, a=dict(h, START=.051)))) == 1 and c.missed(dict(H24=h, a=dict(h, s2=.07)))[0].startswith("a: s2 7.0 %")


def test_calm_moments_leave_out_tilted_robots_and_resets():
    T, N = 300, 4
    S, A, d = np.zeros((T, N, 45)), np.zeros((T, N, 12)), np.zeros((T, N), bool)
    S[..., 8] = -1
    S[:, 1, 8], S[:, 1, 6] = -np.cos(.3), np.sin(.3)              # 17 degrees all the time
    d[::60, 2] = True                                            # a reset in every window of 82 rows
    S[..., 0] = np.arange(T)[:, None]
    s, a = c.calm_moments(dict(state=S, action=A, done=d))
    assert len(s) == 2 and s.shape[1:] == (32, 45) and a.shape[1:] == (81, 12) and (np.diff(s[:, :, 0], axis=1) == 1).all()


def test_changes_and_real_falls():
    T, N = 400, 4
    z = {k: np.zeros((T, N, n)) for k, n in (("command", 3), ("next_state", 45), ("state", 45), ("action", 12), ("previous_action", 12), *((t, 4) for t in c.sm.TIMERS))}
    z.update({k: np.zeros((T, N), bool) for k in ("done", "terminated", "time_out")}, sim_time_left=np.full((T, N), 9.))
    z["command"][100:, 0, 0] = 1.2                               # falls at step 75: counts; robot 1 one step later: does not
    z["command"][100:, 1, 0] = 1.2
    z["command"][100:, 2, 0] = 1.1                               # too small
    z["command"][20:, 3, 0] = 2                                  # no 32 rows before
    for e, t in ((0, 174), (1, 175)):
        z["done"][t, e] = z["terminated"][t, e] = True

    class Z(dict):
        files = list(z)
    m, real, robots = c.changes(Z(z), "s")
    assert real.tolist() == [True, False] and robots.tolist() == ["s/0", "s/1"] and m["hist_state"].shape[0] == 2
