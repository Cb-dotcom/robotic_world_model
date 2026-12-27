"""go2_command_ramp.py on a hand-made recording (CPU)."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import go2_command_ramp as r  # noqa: E402


def test_numbers():
    T, N = 1000, 2
    c, done = np.zeros((T, N, 3)), np.zeros((T, N), bool)
    left = np.tile((10 - .02 * (np.arange(T) % 500))[:, None], (1, N))
    c[500:, 0, 0] = np.minimum(1.6, .04 * np.arange(1, 501))                    # robot 0: a ramp of 0.8 s to 1.6 m/s, falls 2 s after the change
    c[500:, 1, 0] = .5                                                          # robot 1: a small jump
    done[600, 0] = True
    left[601:, 0] = 10 - .02 * np.arange(399)
    c[601:, 0, 0] = 1.
    x = np.zeros((T, N, 45))
    x[..., 0] = c[..., 0]                                                       # follows the given command exactly
    z = dict(command=c, done=done, terminated=done, time_out=np.zeros((T, N), bool), sim_time_left=left, next_state=x)
    n = r.numbers(z)
    assert (n["falls"], n["hard_changes"], n["falls_1_5_s"], n["falls_3_s"]) == (1, 1, 0, 1) and n["left_out"] == 0
    assert n["error_given"] == 0 and n["error_asked"] == pytest.approx(sum(1.6 - .04 * k for k in range(1, 40)) / (2 * T - 1)) and n["largest_step"] == pytest.approx(.5)
    done[600, 0], done[510, 0] = False, True                                    # cut while the command still moves: what was asked is not known
    n = r.numbers(z)
    assert n["left_out"] == pytest.approx(10 / 2000) and (n["hard_changes"], n["falls_1_5_s"]) == (0, 0)       # the hidden fall ...
    asked = c[..., :2].copy()
    asked[500:511, 0, 0] = 1.6
    n = r.numbers(dict(z, sim_asked_command=asked))
    assert n["left_out"] == 0 and (n["falls"], n["hard_changes"], n["falls_1_5_s"]) == (1, 1, 1)                # ... and with the stored command
