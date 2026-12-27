"""go2_three_models.py on hand-made numbers (CPU): which changes count, the reading, and that the cue is chosen on whole robots."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import go2_three_models as g  # noqa: E402


def test_picks():
    T, N = 600, 7
    z = dict(command=np.zeros((T, N, 3)), done=np.zeros((T, N), bool), terminated=np.zeros((T, N), bool), time_out=np.zeros((T, N), bool))
    z["command"][..., 2] = np.sin(np.arange(T))[:, None]                          # turning changes all the time and never counts
    for e in range(N):
        z["command"][100:, e, 0] = .05                                             # any size counts
    end = lambda r, e, k: (z["done"].__setitem__((r, e), True), z[k].__setitem__((r, e), True))
    end(140, 1, "terminated")                                                      # a fall 40 steps later
    end(174, 2, "terminated")                                                      # the last step that counts
    end(175, 3, "terminated")                                                      # one too late: a change without a fall
    end(140, 4, "time_out")                                                        # out: we do not know what would have come
    end(80, 5, "terminated")                                                       # out: only 19 rows after a start
    z["command"][150:, 6, 1] = 1                                                   # the first change of robot 6 is out, the second counts
    got = sorted(g.picks(z), key=lambda x: x[1])
    assert got == [(100, 0, False, 74), (100, 1, True, 40), (100, 2, True, 74), (100, 3, False, 74), (150, 6, False, 74)]
    z["command"][530:, 0, 0] = 1                                                   # only 70 rows left
    assert (530, 0) not in [x[:2] for x in g.picks(z)]


def test_reading():
    assert g.reading([.2, .1, .3], 39).startswith("NOT DECIDED")
    assert "warns better" in g.reading([.05, .01, .1], 40)
    assert g.reading([.05, 0., .1], 40).startswith("not shown") and g.reading([.04, .01, .1], 400).startswith("not shown")


def test_compare_and_caught():
    r = np.random.default_rng(0)
    y = r.random(3000) < .05
    good, blind, robot = y + r.normal(0, .3, 3000), r.random(3000), np.arange(3000) // 6
    a, b, d = g.compare(good, blind, y, robot)
    assert a[0] > .95 and abs(b[0] - .5) < .06 and d[1] > .3 and g.caught(good, y) > .7 and g.caught(blind, y) < .15
    assert g.compare(good, good, y, robot)[2] == [0, 0, 0]


def test_cue_is_learned_on_whole_robots():
    r = np.random.default_rng(1)
    x = r.normal(size=(1500, 55))
    fell = x[:, 4] + r.normal(0, .5, 1500) > 1.8                                  # a straight rule: both learners find it
    name, cue, score = g.learn_cue(dict(cue=x, fell=fell, robot=np.array([f"r{i // 6}" for i in range(1500)])))
    assert score[name] == max(score.values()) > .85 and cue.predict_proba(x).shape == (1500, 2)
