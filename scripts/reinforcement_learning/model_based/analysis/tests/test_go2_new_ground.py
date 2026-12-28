"""go2_new_ground.py: the reading table on hand-made numbers, and the whole reading on small made-up recordings (CPU)."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import go2_new_ground as g  # noqa: E402

OK, LOW, SMALL = [.10, .02, .18], [.10, 0., .2], [.04, .01, .07]


def table(A, B, falls=(100, 100)):
    d = {s: {x: dict(tilt=v[0], cue=v[1]) for x, v in zip(("R1", "L2"), V)} for s, V in dict(A=A, B=B).items()}
    return {k: v[0] or v[1] for k, v in g.reading(dict(R1=falls[0], L2=falls[1]), d).items()}


def test_reading():
    good, bad = [(OK, OK)] * 2, [(OK, OK), (OK, SMALL)]
    assert table(good, good) == dict(A="yes", B="yes")
    assert table(good, bad) == dict(A="yes", B="not shown")
    r = table(bad, good)
    assert (r["A"], r["B"]) == ("not shown", "yes") and "did not pass the same bar" in r["both"]
    for one in ([(LOW, OK), (OK, OK)], [(OK, LOW), (OK, OK)], [(SMALL, OK), (OK, OK)], [(OK, OK), (LOW, LOW)]):      # every reference on every ground counts
        assert table(one, one) == dict(A="not shown", B="not shown")
    assert table(good, good, (39, 400)) == table(good, good, (400, 0)) == dict(A="not decided", B="not decided")
    nan = [(OK, OK), ([float("nan")] * 3,) * 2]
    assert table(nan, nan, (100, 0))["A"] == "not decided" and table(nan, nan) == dict(A="not shown", B="not shown")


def test_grounds_are_what_the_page_says():
    assert g.GROUNDS["R1"]["left"] == -.1 and g.GROUNDS["L2"]["left"] == .1 and g.GROUNDS["L2"]["kg"] == 2
    assert not {*g.GROUNDS["R1"]["seeds"], *g.GROUNDS["L2"]["seeds"]} & {7300, 7301, 7454, 7455, 7456, 7457}


def test_side_of_a_fall(tmp_path):
    T, N = 200, 2
    z = dict(command=np.zeros((T, N, 3)), done=np.zeros((T, N), bool), terminated=np.zeros((T, N), bool), time_out=np.zeros((T, N), bool), next_state=np.zeros((T, N, 45)))
    z["command"][100:, :, 0] = .5
    z["done"][140] = z["terminated"][140] = True
    z["next_state"][140, :, 7] = (.8, -.8)                                       # gravity towards y > 0: the left side is down
    np.savez(tmp_path / "a.npz", **z)
    assert g.to_the_left(tmp_path / "a.npz") == [True, False]
