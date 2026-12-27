"""go2_live_refit.py on hand-made numbers (CPU): both sides get the same number of windows, whatever their size."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import go2_live_refit as R  # noqa: E402


def test_both_sides_weigh_the_same():
    old = {f"o{i:03d}": 1 for i in range(154)}
    for n in (1, 5, 14, 100, 153, 154, 300):                                       # fewer and more falls than e1 has
        own = {f"a{i:03d}": 1 for i in range(n)}
        a, b = R.balance(old, own, np.random.default_rng(0))
        assert len(a) == len(b) == max(154, n) and set(a) == set(old) and set(b) == set(own)
        few = np.unique(b if n < 154 else a, return_counts=True)[1]
        assert few.max() - few.min() <= 1                                          # nobody is repeated twice more than another
    rng = np.random.default_rng(1)
    own = {f"a{i}": int(w) for i, w in enumerate(rng.integers(20, 960, 40))}
    old = {f"o{i}": int(w) for i, w in enumerate(rng.integers(20, 960, 300))}
    a, b = R.balance(old, own, rng)
    share = sum(own[n] for n in b) / (sum(own[n] for n in b) + sum(old[n] for n in a))
    assert abs(share - .5) < .01 and sorted(a) == sorted(old)
    assert R.balance(old, {}, rng) == (sorted(old), [])                            # an arm without a fall: everything stays with e1's


def test_windows_and_names():
    g = lambda deg: np.c_[np.zeros((len(deg), 6)), np.sin(np.radians(deg)), 0 * deg, -np.cos(np.radians(deg)), np.zeros((len(deg), 57))]
    calm = np.zeros(100)
    assert R.weigh(g(calm)) == ("calm", [68, 65, 61, 45])
    one = calm.copy()
    one[50] = 15
    assert R.weigh(g(one)) == ("recovery", [1, 4, 8, 19])                         # one row holds as many windows as steps ahead, fewer near the start
    fell = g(one)
    fell[-1, -1] = 1
    assert R.weigh(fell) == ("fall", [0, 0, 0, 0])                                 # tilted only 50 rows before the end: no window meets both rules
    rng = np.random.default_rng(3)
    for fall in (0, 1):                                                            # against the plain loop over all windows
        for n in (56, 70, 200):
            deg = np.where(rng.random(n) < .1, 20., 0.)
            deg[-1] = 40
            x = g(deg)
            x[-1, -1] = fall
            loop = [sum((deg[s + 32:s + 32 + f] >= 10).any() and (not fall or s + 31 + f >= n - 25) for s in range(n - 32 - f + 1)) for f in R.GROUPS]
            assert R.weigh(x) == ("fall" if fall else "recovery", loop)
    assert R.named(["x", "y", "x", "x"]) == [("x", "x"), ("y", "y"), ("x__2", "x"), ("x__3", "x")]
