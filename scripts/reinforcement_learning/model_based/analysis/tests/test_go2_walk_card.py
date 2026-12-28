"""go2_walk_card.py on made-up recordings (CPU): refused before the registered reading, the numbers of a known walk, the six pairs."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import go2_walk_card as g  # noqa: E402

META = dict(step_dt=.02, default_joint_pos=[0.] * 12, soft_joint_pos_limits=[[-1., 1.]] * 12, reward_weights={**{k: 1. for k in g.KEPT}, "ang_vel_xy_l2": -.05},
            reward_params={**{k: dict(std=.5) for k in g.KEPT[:2]}, "stand_still": dict(threshold=.05)})


def trace(f, slow=0., fall=False, T=40, N=4):
    z = dict(next_state=np.zeros((T, N, 45), np.float32), action=np.ones((T, N, 12), np.float32), command=np.zeros((T, N, 3), np.float32), **{k: np.zeros((T, N), bool) for k in ("done", "terminated", "time_out")})
    z["command"][..., 0], z["next_state"][..., 0], z["next_state"][..., 8] = 1, 1 - slow, -1
    z["next_state"][..., 21], z["next_state"][..., 33] = 2, 3                    # one joint: 6 W
    if fall:
        z["done"][20, 0] = z["terminated"][20, 0] = True
        z["next_state"][20, 0] = 99                                              # the row of an end never counts
        z["action"][21:, 0] = 0
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, metadata=json.dumps(META), **z)


def test_one_recording(tmp_path):
    trace(tmp_path / "t.npz", slow=.1, fall=True)
    c = g.card(tmp_path / "t.npz")
    assert c["falls"] == pytest.approx(1000 / (40 * 4 * .02)) and c["speed_error"] == pytest.approx(.1) and c["power"] == pytest.approx(6) and c["tilt99"] == 0 and c["action_change"] == 0
    assert c["terms"]["track_lin_vel_xy_exp"] == pytest.approx(np.exp(-.04)) and c["terms"]["dof_torques_l2"] == pytest.approx(9) and c["terms"]["stand_still"] == 0


def test_exam(tmp_path, capsys):
    W = [("START", "START", 0), *((f"{x}{9400 + k}", x, k) for x in "ABC" for k in range(1, 7)), *((f"{x}{3700 + k}", x, k) for x in ("ON", "OFF") for k in range(1, 7))]
    L = [dict(name=f"{n}_hard_{f}_s{s}", walker=n, group=x, pair=k, floor=f, seed=s, kind="hard") for f, s in (("x0.30", 1), ("x0.30", 2), ("x1.0", 3), ("x1.0", 4)) for n, x, k in W]
    for r in L:
        trace(tmp_path / r["name"] / "trace.npz", slow=.2 + .01 * r["pair"] if r["group"] == "OFF" else .1)
    (tmp_path / "list.json").write_text(json.dumps(dict(recordings=L)))
    a = ["exam", "--dir", str(tmp_path), "--out", str(tmp_path / "card.json")]
    assert g.main(a) == 1 and "not there yet" in capsys.readouterr().out and not (tmp_path / "card.json").exists()
    (tmp_path / "exam31.json").write_text(json.dumps(dict(guard_missed={"OFF3701": ["x"]})))
    assert g.main(a) == 0
    t, d = capsys.readouterr().out, json.loads((tmp_path / "card.json").read_text())
    m, lo, hi = d["pairs"]["ON_OFF_x1.0"]["speed_error"]
    assert "NO VOTE" in t and "OFF3701" in t and d["vote"] is False and m == pytest.approx(-.135) and lo < m < hi < 0
    assert d["pairs"]["C_B_x0.30"]["reward"] == pytest.approx([0, 0, 0], abs=1e-6) and g.main(a) == 1                  # never written twice
