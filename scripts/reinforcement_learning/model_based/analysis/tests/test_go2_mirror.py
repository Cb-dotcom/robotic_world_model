"""go2_mirror.py and go2_mirror_read.py on made-up data, and (only where the file is) on one recording with the simulator's own foot heights:
MIRROR_TRACE = trace.npz of the restore test."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_go2_signal_tests import ID, fake_go2_wm, restore_go2_class, st, traces  # noqa: E402,F401
from test_go2_first_step import Turning, turning                              # noqa: E402
import go2_mirror as gm                                                       # noqa: E402
import go2_mirror_read as mr                                                  # noqa: E402
fs = mr.fs
TRACE = os.environ.get("MIRROR_TRACE", "/mnt/UbuntuData/go2_sprint/restore_1224_010132/x0.30_1/trace.npz")


def test_the_map_by_hand():
    x = np.arange(1, 67, dtype=np.float32)
    want = [1, -2, 3, -4, 5, -6, 7, -8, 9]
    for b in (10, 22, 34, 46):                                                 # joint pos, joint vel, torque, action; FL FR RL RR
        want += [-(b + 1), -b, -(b + 3), -(b + 2), b + 5, b + 4, b + 7, b + 6, b + 9, b + 8, b + 11, b + 10]
    want += [59, 58, 61, 60, 63, 62, 65, 64, 66]                               # thigh contacts, foot contacts, termination
    assert gm.mirror(x).tolist() == want and np.array_equal(gm.mirror(gm.mirror(x)), x)
    assert np.array_equal(gm.mirror(x[None, :45])[0], gm.mirror(x)[:45]) and np.array_equal(gm.mirror(x[45:57], 45), gm.mirror(x)[45:57])


def test_text_and_numbers_agree_and_twice_is_the_same_text():
    x = np.random.default_rng(0).normal(size=(4, 66)).astype(np.float32)
    x[0] = 0
    text = "".join(",".join("%.9g" % v for v in r) + "\n" for r in x)
    m = gm.mirror_text(text)
    assert gm.mirror_text(m) == text != m
    assert np.array_equal(np.array([[np.float32(v) for v in r.split(",")] for r in m.splitlines()]), gm.mirror(x))


def test_geometry_of_the_mirror():
    """The feet of the mirrored joints are the feet of the other side with y switched, and gravity turns the mirrored way."""
    import torch
    from envs.go2_kinematics import foot_positions_and_velocities
    s = np.random.default_rng(1).normal(0, 0.4, (50, 45))
    feet = lambda x: [v.numpy() for v in foot_positions_and_velocities(torch.from_numpy(x[:, 9:21]), torch.from_numpy(x[:, 21:33]))]
    for a, b in zip(feet(s), feet(gm.mirror(s))):
        assert np.allclose(b, a[:, gm.LEGS] * [1, -1, 1], atol=1e-6)
    m = gm.mirror(s)
    assert np.allclose(fs.turn(m[:, 6:9], m[:, 3:6]), fs.turn(s[:, 6:9], s[:, 3:6]) * [1, -1, 1])


@pytest.mark.skipif(not Path(TRACE).is_file(), reason="no recording here")
def test_against_the_simulator():
    import torch
    from envs.go2_kinematics import DEFAULT_Q, foot_positions_and_velocities
    with np.load(TRACE) as z:
        s, c, sim, root = z["state"][:, ::4], z["contact"], z["sim_foot_height"][:, ::4], z["sim_root_pose"][:, ::4, 2]
        nx, meta = z["next_state"], json.loads(str(z["metadata"]))
    s, sim, root = s.reshape(-1, 45), sim.reshape(-1, 4), root.reshape(-1)

    def heights(x, two=True):                                                  # foot (or knee) above the base along gravity
        x = x.astype(np.float64)
        r = foot_positions_and_velocities(torch.from_numpy(x[:, 9:21]), torch.from_numpy(x[:, 21:33]))[0].numpy()
        if not two:
            q = x[:, 9:21] + DEFAULT_Q                                         # the knee: take the lower leg away again
            back = 0.213 * np.stack([np.sin(q[:, 4:8] + q[:, 8:]), -np.sin(q[:, :4]) * np.cos(q[:, 4:8] + q[:, 8:]), np.cos(q[:, :4]) * np.cos(q[:, 4:8] + q[:, 8:])], -1)
            r = r + back
        return -np.einsum("nfi,ni->nf", r, x[:, 6:9]) / np.linalg.norm(x[:, 6:9], axis=1, keepdims=True)
    e, m = root[:, None] + heights(s) - sim, root[:, None] + heights(gm.mirror(s)) - sim[:, gm.LEGS]
    wrong = root[:, None] + heights(gm.mirror(s)) - sim
    print(f"foot height, formula - simulator: mean {1e3 * np.abs(e).mean():.2f} mm, max {1e3 * np.abs(e).max():.2f}; mirrored against swapped legs: "
          f"{1e3 * np.abs(m).mean():.2f}, {1e3 * np.abs(m).max():.2f}; against legs not swapped: {1e3 * np.abs(wrong).mean():.1f}")
    assert np.abs(m).max() < 2e-3 and np.allclose(m, e[:, gm.LEGS], atol=1e-6) and np.abs(wrong).mean() > 5e-3
    assert [n for n in meta["sensor_body_names"] if n.endswith("_thigh")] == ["FL_thigh", "FR_thigh", "RL_thigh", "RR_thigh"]
    assert meta["timer_foot_body_names"] == ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
    for block, two, least in ((c[..., 4:8], True, 100), (c[..., :4], False, 20)):      # the only leg that touches is the lowest one
        for leg in range(4):
            only = block[..., leg] & (block.sum(-1) == 1)
            if only.sum() < least:
                print(f"{'foot' if two else 'thigh'} {leg}: only {only.sum()} rows, not judged")
                continue
            share = (heights(nx[only], two).argmin(1) == leg).mean()
            print(f"{'foot' if two else 'thigh'} {leg}: lowest in {share:.3f} of {only.sum()} rows")
            assert share > 0.9


def parent_pool(d, o1=True):
    """Three s2 files (fall, recovery, quiet) and one START file."""
    (d / "segments").mkdir(parents=True)
    g, names = np.random.default_rng(0), ["f030k1_env000_r00000", "f030k1_env001_r00000", "f100k1_env000_r00007"] + ["o1_env000_r00000"] * o1
    rows = []
    for i, n in enumerate(names):
        x = g.normal(0, 0.1, (120 + i, 66)).astype(np.float32)
        x[:, 6:9], x[:, 57:] = [0, 0.05, -1], 0
        x[0] = 0
        x[0, 8] = -1
        if i in (0, 3):
            x[-1, -1] = 1
        if i == 1:
            x[70:75, 6:9] = [0, 0.5, -0.85]
        np.savetxt(d / f"segments/{n}.csv", x, delimiter=",", fmt="%.9g")
        rows.append(f"{n},{len(x)},{len(x)},1")
    (d / "segments/manifest.csv").write_text("name,steps,rows,num_envs\n" + "\n".join(rows) + "\n")
    (d / "startup.json").write_text(json.dumps(dict(segments=names, rule="r")))
    (d / "manifest.json").write_text(json.dumps(dict(split_check_ok=True, reset_torque="zero", sources={t: dict(path=t, checkpoint_sha256="x") for t in ("f030k1", "f100k1", "o1")})))
    return d


def test_pools(tmp_path, capsys):
    out = tmp_path / "pools"
    gm.build(parent_pool(tmp_path / "parent"), out)
    gm.check(out)
    t = capsys.readouterr().out
    assert "pool a: {'files': 3, 'rows': 363, 'falls': 1, 'recoveries': 1, 'start_segments': 3}" in t
    assert "pool b: {'files': 6, 'rows': 726, 'falls': 2, 'recoveries': 2, 'start_segments': 6}" in t and "MIRROR CHECK PASS" in t
    assert not list(out.glob("*/segments/o1*")) and "o1" not in (out / "b/startup.json").read_text() + (out / "b/segments/manifest.csv").read_text()
    with pytest.raises(FileExistsError):
        gm.build(tmp_path / "parent", out)
    p = out / "b/segments/f030k1m_env001_r00000.csv"
    good = p.read_text()
    p.write_text(good.replace(good.splitlines()[5], good.splitlines()[6], 1))
    with pytest.raises(SystemExit, match="mirrored twice"):
        gm.check(out)
    p.write_text((out / "a/segments/f030k1_env001_r00000.csv").read_text())    # a plain copy is not a mirror copy
    with pytest.raises(SystemExit, match="mirrored twice"):
        gm.check(out)


def test_stop_calibration_rows_in_place(tmp_path):
    """The in-place training set of the stop calibration is the plain concatenation, segment after segment."""
    import torch
    import go2_g0_replay as rp
    import go2_stop_retrain as sr
    from fit_world_model_go2_pilot_segments import read_segments
    sd = rp.load_model(fake_go2_wm(tmp_path / "m.pt", ID, seed=0), np_norm(tmp_path), "cpu")[0]
    seg = parent_pool(tmp_path / "p") / "segments"
    F, Y = sr.training_set(sd, seg, ID, "cpu")
    data = [d for _, _, d, _ in read_segments(seg, 45, 12, 0, 8, 1)[0]]
    assert torch.equal(F, torch.cat([sr.features(sd, d[:, :45], d[:, 45:57], "cpu") for d in data]))
    assert torch.equal(Y, torch.cat([torch.from_numpy(d[1:, -1]) for d in data])) and Y.sum() == 2 and len(Y) == sum(len(d) - 1 for d in data)


def np_norm(d):
    np.savez(d / "norm.npz", **ID)
    return str(d / "norm.npz")


def record(k=1, **kw):
    g = {n: dict(updates=5, windows=10, rows=90, target_rows=20, fall_rows=3) for n in ("1", "startup")}
    return dict({x: 1 for x in gm.SAME}, **{x: 7 * k for x in gm.TWICE}, groups=g, fall_share_expected=0.01, different_falls=3, **kw)


def test_pair(tmp_path, capsys):
    def go(b):
        for n, r in (("a", record()), ("b", b)):
            (tmp_path / n).write_text(json.dumps(r))
        gm.pair(tmp_path / "a", tmp_path / "b")
    go(record(2))
    assert "MIRROR PAIR PASS" in capsys.readouterr().out
    other = record(2)
    other["groups"]["1"]["windows"] = 11
    for b, word in ((record(1), "pool_rows"), (dict(record(2), seed=2), "seed"), (other, "group 1: windows")):
        with pytest.raises(SystemExit, match=word):
            go(b)


def test_lean_and_side():
    S, A, ep = turning()
    real = fs.tilt(S[:, -1]) - fs.tilt(S[:, -2])
    masks, e = mr.lean(S, fs.roll(Turning(0.5), S, A, 1, ID))
    assert np.allclose(e, -0.5 * real, atol=0.01) and real.min() > 0            # half of the tipping is shown: the lean is minus the other half
    t = fs.tilt(S[:, -2])
    assert np.array_equal(masks[10, True], (t >= 10) & (t < 20)) and np.array_equal(masks[20, True], (t >= 20) & (t < 30)) and not masks[20, False].any()
    back = S.copy()
    back[..., 4] *= -1                                                         # the input row's rotation decides, not the next row
    assert np.array_equal(mr.lean(back, fs.roll(Turning(0.5), S, A, 1, ID))[0][20, False], masks[20, True])
    L = np.zeros((2, 3, 45))
    L[0, -1, 7], L[1, -1, 7] = 0.4, -0.4
    assert mr.side(L).tolist() == ["left", "right"] and mr.side(gm.mirror(L)).tolist() == ["right", "left"]


def test_the_fixed_reading():
    r = mr.reading
    assert r([0.05], [1.10]).endswith("TWO MORE SEEDS") and r([0.049], [1.0]).endswith("STOP") and r([0.3], [1.11]).endswith("STOP")
    assert r([0.10, 0.12, 0.09], [2] * 3).endswith(": MIRROR COPIES REPAIR A PART") and r([0.4, 0.4, -0.01], [1] * 3).endswith("NOT DECIDED")
    assert r([0.07] * 3, [1] * 3).endswith("NOT DECIDED") and r([0.04, 0.05, 0.05], [1] * 3).endswith("DO NOT REPAIR") and "no reading" in r([0.2, 0.2], [1, 1])


def test_end_to_end(tmp_path, capsys, monkeypatch, traces):
    np.savez(tmp_path / "norm.npz", **ID)
    h24 = fake_go2_wm(tmp_path / "h24.pt", ID, seed=0)
    for i, arm in enumerate("ab"):
        d = tmp_path / f"fits/{arm}/closed_s7501"
        (d / "stop").mkdir(parents=True)
        fake_go2_wm(d / ("stop/wm_stop.pt" if arm == "a" else "wm.pt"), ID, seed=i + 1)
        (d / "wm.pt.pilot.json").write_text(json.dumps(record(i + 1)))
    traces(tmp_path / "r.npz", 9, friction=0.3)
    pol, root, rec = json.loads(str(np.load(tmp_path / "r.npz")["metadata"]))["checkpoint_sha256"], tmp_path / "rec", []
    for w, n in (("7103", "7103_x0.30_last"), ("7104", "7104_x0.30_last"), ("START", "START_x0.30_seed7301_training")):
        (root / n).mkdir(parents=True)
        traces(root / n / "trace.npz", len(rec), friction=0.3)
        (root / n / "summary.json").write_text(json.dumps(dict(trace_sha256=st.sha(root / n / "trace.npz"))))
        rec.append(dict(name=n, walker=w, versions=[dict(sha256=pol)]))
    (root / "list.json").write_text(json.dumps(dict(recordings=rec)))
    monkeypatch.setattr(fs.fd, "H24", st.sha(h24)[:12])
    monkeypatch.setattr(fs.fd, "NORM", st.sha(tmp_path / "norm.npz")[:12])
    monkeypatch.setattr(mr, "POLICY", {"7101": pol[:12], "START": pol[:12]})
    go = lambda out: (mr.main(["--fits", str(tmp_path / "fits"), "--recordings", str(root), "--restore-7101", str(tmp_path / "r.npz"), "--h24", str(h24),
                               "--norm", str(tmp_path / "norm.npz"), "--out", str(tmp_path / out)]), capsys.readouterr().out)
    rc, t = go("o.json")
    assert rc == 0, t
    o = json.loads((tmp_path / "o.json").read_text())
    x = o["results"]
    want = np.mean([x[w]["b 7501"]["kept|all"][0] - x[w]["a 7501"]["kept|all"][0] for w in ("7103", "7104")])
    assert o["gains"] == [pytest.approx(want)] and "READING, FIRST SEED" in t and "missing: 7102_x0.30_last" in t and "b 7501: no stop calibration" in t
    assert set(x) == {"7103", "7104", "7101", "START"} and o["stops"]["7103|H24"][1] == 13
    rc, t = go("o.json")
    assert rc == 2 and "exists" in t
    (root / "7104_x0.30_last/summary.json").unlink()                           # a recording without its summary does not count
    rc, t = go("p.json")
    assert rc == 0 and "READING: none" in t and "FIRST SEED" not in t
    (root / "7103_x0.30_last/summary.json").write_text(json.dumps(dict(trace_sha256="0")))
    rc, t = go("q.json")
    assert rc == 2 and "not the recorded file" in t
