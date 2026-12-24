"""go2_upright_pull.py: which rows are starts, and the pull of a model that is known by hand. CPU."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import go2_upright_pull as up

NORM = dict(state_mean=np.zeros(45), state_std=np.ones(45), action_mean=np.zeros(12), action_std=np.ones(12))


def episode(deg, roll_speed, fall):
    """Tilt by row (roll), rotation speed about x in deg/s that turns the body further over."""
    deg = np.asarray(deg, float)
    S = np.zeros((len(deg) + 1, 45))
    S[:-1, 7], S[:-1, 8] = np.sin(np.radians(deg)), -np.cos(np.radians(deg))
    S[-1] = S[-2]
    S[:, 3] = -np.radians(roll_speed)
    return S[:-1], np.zeros((len(deg), 12)), S[1:], fall


def model(gain):
    """The next state is the last one, with the rotation speed times gain."""
    scale = torch.ones(45); scale[3:6] = gain
    return SimpleNamespace(state_base=SimpleNamespace(memory=SimpleNamespace(rnn=torch.nn.GRU(57, 4, batch_first=True))),
                           state_heads=[lambda y, x: (x[:, -1] * scale,)] * 5)


def test_starts_and_pull():
    calm = [2.0] * 40
    tips = calm + [10.0] * 30 + [2.0] * 30
    w = up.starts([episode(tips, 50, False), episode(tips, 20, False),              # the second is too slow
                   episode(calm + [10.0] * 60, 50, True),                           # only 60 rows before its fall: no recovery
                   episode([10.0] * 50 + calm + calm, 50, True), episode(calm, 50, True)])   # one with both; one too short
    assert len(w["recovery"][0]) == 2 and len(w["fall"][0]) == 2
    np.testing.assert_allclose(up.tilt(w["recovery"][0][:, -1]), 10)
    assert w["recovery"][1].shape[1:] == (35, 12) and w["recovery"][2].shape[1:] == (4, 45)
    r = up.pull(model(1.0), NORM, w)["recovery"]
    assert r["n"] == 2 and r["real"] == pytest.approx(50, abs=0.1) and all(abs(v) < 1e-3 for v in r["steps"][1])
    r = up.pull(model(0.5), NORM, w)["recovery"]["steps"]
    assert [r[k][0] for k in up.STEPS] == pytest.approx([-25, -37.5, -46.9], abs=0.1)      # negative: towards upright


def test_sealed_and_missing(tmp_path):
    with pytest.raises(SystemExit):
        up.episodes(str(tmp_path / "none.npz"))
    (tmp_path / "t15").mkdir(); (tmp_path / "t15" / "a.csv").write_text("")
    with pytest.raises(SystemExit, match="refused"):
        up.episodes(str(tmp_path / "t15" / "a.csv"))
