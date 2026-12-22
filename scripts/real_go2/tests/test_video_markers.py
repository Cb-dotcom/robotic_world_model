# SPDX-License-Identifier: BSD-3-Clause
"""go2_video_markers: synthetic frames and bags with known answers (no real video exists yet)."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import go2_video_markers as vm  # noqa: E402
import t11_base_velocity as bv  # noqa: E402

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


def pinhole(X, Y, yaw_deg, D=2.5, f=1400.0, cu=960.0, cv=540.0):
    """Path point (X along, Y up, m) at depth D seen by a camera yawed from perpendicular -> (u, v)."""
    a = np.radians(yaw_deg)
    xc, zc = np.cos(a) * X + np.sin(a) * D, -np.sin(a) * X + np.cos(a) * D
    return np.c_[cu + f * xc / zc, cv - f * Y / zc]


def test_fit_scale_affine_reading_and_height():
    m = np.arange(0, 1.01, 0.1)
    pts = np.c_[100 + 400 * m, 300 - 0 * m, m]  # 400 px/m, readings grow to the right
    sc = vm.fit_scale(pts)
    x, y = vm.to_metric(sc, [[300, 300], [300, 260]])
    assert np.allclose(x, 0.5) and np.allclose(y, [0, 0.1]) and sc["rms_mm"] < 1e-6
    sc2 = vm.fit_scale(np.c_[100 + 400 * m[::-1], 300 + 0 * m, m][[0, -1]])  # 2 points, readings grow leftwards
    assert np.isclose(vm.to_metric(sc2, [[200, 300]])[0][0], 0.75) and np.isclose(vm.to_metric(sc2, [[200, 200]])[1][0], 0.25)


@pytest.mark.parametrize("yaw_deg", [5.0, 10.0])
def test_fit_scale_projective_removes_camera_yaw(yaw_deg):
    """Floor marks every 10 cm over +-1 m: the 1-D projective fit is exact under yaw; an affine fit is not."""
    X = np.arange(-1.0, 1.001, 0.1)
    uv = pinhole(X, 0 * X, yaw_deg)
    proj = vm.fit_scale(np.c_[uv, X])
    aff = vm.fit_scale(np.c_[uv, X][[0, -1]])  # two end points only -> affine
    Xt = np.linspace(-1, 1, 201)
    e_proj = np.abs(vm.to_metric(proj, pinhole(Xt, 0 * Xt, yaw_deg))[0] - Xt).max()
    e_aff = np.abs(vm.to_metric(aff, pinhole(Xt, 0 * Xt, yaw_deg))[0] - Xt).max()
    assert e_proj < 1e-4  # < 0.1 mm
    assert e_aff > 0.01  # > 1 cm (5 deg: 3.5 cm, 10 deg: 7.1 cm at D 2.5 m)
    # a point 10 cm nearer the camera than the scale: x error grows with |X| (depth not modelled)
    near = vm.to_metric(proj, pinhole(Xt, 0 * Xt, yaw_deg, D=2.4))[0]
    assert np.abs(near - Xt).max() > 0.03


def test_slope_zero_lag_and_nan_windows():
    fps = 120.0
    t = np.arange(0, 3, 1 / fps)
    v_true = np.clip((t - 1) / 0.3, 0, 1) * 0.3
    x = np.cumsum(v_true) / fps
    v = vm.slope(x, fps, 0.1)
    ok = np.isfinite(v)
    assert np.abs(v[ok & (t > 1.5)] - 0.3).max() < 1e-3
    # half-speed crossing not shifted by the centred window (true crossing at 1.15 s)
    assert abs(t[np.argmax(v > 0.15)] - 1.15) <= 1 / fps + 1e-9
    x[100] = np.nan
    assert np.isnan(vm.slope(x, fps, 0.1)[88:113]).all()


# --- synthetic side-on video --------------------------------------------------------------
FPS, W, H = 120.0, 640, 160
BODY_PPM, FLOOR_PPM = 260.0, 240.0  # px per m in the body plane and the floor plane
BODY_U0, FLOOR_U0, BODY_V, FOOT_V, FLOOR_V = 20.0, 30.0, 45.0, 135.0, 150.0
LIFT = 0.04


def body_x(t):
    """still 1 s, 0.3 s ramp to 0.30 m/s, 2 s cruise, 0.3 s ramp down, still; reading starts at 0.5 m."""
    tt = np.arange(0, 6, 1e-4)
    v = 0.3 * np.clip(np.minimum((tt - 1.0) / 0.3, (3.6 - tt) / 0.3), 0, 1)
    return np.interp(t, tt, 0.5 + np.cumsum(v) * 1e-4), np.interp(t, tt, v)


def foot_xz(t, phases, x0):
    """phases: (t0, t1, 'st' | 'sw', dx). Stance: dx is slip, linear. Swing: dx step, cycloid, LIFT high."""
    x, z = np.full_like(t, np.nan), np.zeros_like(t)
    for t0, t1, kind, dx in phases:
        m = (t >= t0) & (t < t1)
        tau = (t[m] - t0) / (t1 - t0)
        x[m] = x0 + dx * (tau if kind == "st" else tau - np.sin(2 * np.pi * tau) / (2 * np.pi))
        if kind == "sw":
            z[m] = LIFT * np.sin(np.pi * tau) ** 2
        x0 += dx
    return x, z


T_END = 4.5
FRONT = [(0, 1.0, "st", 0)] + sum([[(1.0 + 0.5 * i, 1.25 + 0.5 * i, "sw", 0.15),
                                    (1.25 + 0.5 * i, 1.5 + 0.5 * i, "st", 0.010 if i == 0 else 0)] for i in range(5)], [])
FRONT[-1] = (FRONT[-1][0], T_END + 1, "st", 0)
REAR = [(0, 1.0, "st", 0), (1.0, 1.25, "st", -0.008)] + sum([[(1.25 + 0.5 * i, 1.5 + 0.5 * i, "sw", 0.15),
                                                              (1.5 + 0.5 * i, 1.75 + 0.5 * i, "st", 0)] for i in range(5)], [])
REAR[-1] = (REAR[-1][0], T_END + 1, "st", 0)


def _blob(u, v, uu, vv):
    """Round marker: dark disc r 6 px with a white dot sigma 2 px, anti-aliased."""
    r = np.hypot(uu - u, vv - v)
    return -35 * (1 - np.tanh(r - 6)) + 170 * np.exp(-r ** 2 / 8)


def render(t, rng, bg):
    """One grey frame with motion blur (4 sub-samples over a 180 deg shutter) and sensor noise."""
    img = bg.copy()
    vv, uu = np.mgrid[0:H, 0:W].astype(np.float64)
    acc = np.zeros_like(img)
    for ts in np.maximum(t + (np.arange(4) - 1.5) / 4 * 0.5 / FPS, 0):
        xb = body_x(np.array([ts]))[0][0]
        xf, zf = foot_xz(np.array([ts]), FRONT, 0.75)
        xr, zr = foot_xz(np.array([ts]), REAR, 0.35)
        acc += _blob(BODY_U0 + BODY_PPM * xb, BODY_V, uu, vv)
        for x, z in ((xf[0], zf[0]), (xr[0], zr[0])):
            acc += _blob(FLOOR_U0 + FLOOR_PPM * x, FOOT_V - FLOOR_PPM * z, uu, vv)
    return np.clip(img + acc / 4 + rng.normal(0, 2, img.shape), 0, 255).astype(np.uint8)


def write_video(path: Path, n: int):
    rng = np.random.default_rng(0)
    k = np.ones(9) / 9
    bg = rng.normal(0, 12, (H, W))
    bg = 120 + np.apply_along_axis(lambda r: np.convolve(r, k, "same"), 1, bg)  # static floor/wall texture
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{W}x{H}",
                          "-r", str(FPS), "-i", "-", "-c:v", "ffv1", str(path)], stdin=subprocess.PIPE)
    for i in range(n):
        p.stdin.write(render(i / FPS, rng, bg).tobytes())
    p.stdin.close()
    assert p.wait() == 0


def calib():
    m = np.arange(0, 2.41, 0.1)
    mb = np.arange(0, 1.01, 0.1)
    xf0, xr0 = 0.75, 0.35
    return {"scales": {"floor": np.c_[FLOOR_U0 + FLOOR_PPM * m, FLOOR_V + 0 * m, m].tolist(),
                       "body": np.c_[BODY_U0 + BODY_PPM * mb, BODY_V + 0 * mb, mb].tolist()},
            "markers": {"body": {"uv": [BODY_U0 + BODY_PPM * 0.5 + 1, BODY_V - 1], "scale": "body"},  # click 1 px off
                        "foot_front": {"uv": [FLOOR_U0 + FLOOR_PPM * xf0, FOOT_V], "scale": "floor"},
                        "foot_rear": {"uv": [FLOOR_U0 + FLOOR_PPM * xr0, FOOT_V], "scale": "floor"}},
            "template_px": 21, "search_px": 20}


@needs_ffmpeg
def test_video_end_to_end_speed_start_stop_slip(tmp_path, monkeypatch):
    n = int(T_END * FPS)
    write_video(tmp_path / "ss.mkv", n)
    (tmp_path / "calib.json").write_text(json.dumps(calib()))
    assert vm.main([str(tmp_path / "ss.mkv"), str(tmp_path / "calib.json"), "--fps", str(FPS), "--out", str(tmp_path / "o")]) == 0
    s = json.loads((tmp_path / "o" / "summary.json").read_text())
    assert s["frames"] == n and s["forward_sign"] == 1.0
    vel = np.genfromtxt(tmp_path / "o" / "velocity.csv", delimiter=",", names=True)
    t, vx = vel["t_video_s"], vel["vx_mps"]
    v_true = body_x(t)[1]
    cruise = (t > 1.45) & (t < 3.15)
    err = vx[cruise] - v_true[cruise]
    assert abs(err.mean()) < 0.002 and np.sqrt(np.mean(err ** 2)) < 0.005  # m/s
    ok = np.isfinite(vx)
    assert np.sqrt(np.mean((vx[ok] - v_true[ok]) ** 2)) < 0.01  # whole clip, ramps included
    (w,) = s["walks"]
    # true speed crosses 0.05 m/s at 1.05 s and 3.55 s; the centred window rounds the ramp corners
    assert abs(w["start_s"] - 1.05) < 0.02 and abs(w["stop_s"] - 3.55) < 0.02
    assert abs(w["disp_m"] - (body_x(np.array([w["stop_s"]]))[0][0] - body_x(np.array([w["start_s"]]))[0][0])) < 0.002
    st = {k: [(x["t0_s"], x["t1_s"], x["slip_m"]) for x in v] for k, v in s["stances"].items()}
    assert len(st["foot_front"]) == 6 and len(st["foot_rear"]) == 6
    slip_f = [x[2] for x in st["foot_front"]]
    slip_r = [x[2] for x in st["foot_rear"]]
    assert abs(slip_f[1] - 0.010) < 0.001 and abs(slip_r[0] + 0.008) < 0.001  # the two slipping stances
    assert max(abs(x) for i, x in enumerate(slip_f) if i != 1) < 0.001
    assert max(abs(x) for x in slip_r[1:]) < 0.001
    # first 0.5 s of the walk: the rear foot's slip from the walk start to its lift-off at 1.25 s
    assert abs(w["foot_rear_slip_first_m"] - 0.008 * (1.25 - w["start_s"]) / 0.25) < 0.001
    assert abs(w["foot_front_slip_first_m"] - 0.010) < 0.001 and w["foot_front_slip_last_m"] < 0.001
    # --bag glue (bag reader replaced by a synthetic bag whose taps match tap frames 60 and 500)
    monkeypatch.setattr(vm.bv, "load", lambda p: synthetic_bag([1.5, 1.5 + 440 / FPS], walk_spikes=False))
    (tmp_path / "calib.json").write_text(json.dumps({**calib(), "tap_frames": [60, 500]}))
    assert vm.main([str(tmp_path / "ss.mkv"), str(tmp_path / "calib.json"), "--fps", str(FPS), "--out", str(tmp_path / "b"),
                    "--bag", "unused"]) == 0
    s = json.loads((tmp_path / "b" / "summary.json").read_text())
    assert abs(s["alignment"]["rate_ppm"]) < 1000 and len(s["check_d"]["walks"]) == 1
    assert {"pl_hold", "pointlio_ref", "sportmodestate"} <= set(s["check_d"]["walks"][0])
    vel = np.genfromtxt(tmp_path / "b" / "velocity.csv", delimiter=",", names=True)
    assert abs(vel["t_bag_s"][60] - (1.5 + 0.5 / FPS)) < 0.002  # contact half a frame before frame 60 = tick 1500 = 1.5 s


@needs_ffmpeg
def test_frame_folder_matches_video(tmp_path):
    rng = np.random.default_rng(1)
    imgs = rng.integers(0, 255, (5, 24, 32), dtype=np.uint8)
    (tmp_path / "f").mkdir()
    for i, im in enumerate(imgs):
        (tmp_path / "f" / f"{i:06d}.pgm").write_bytes(b"P5 32 24 255\n" + im.tobytes())
    assert np.array_equal(np.array(list(vm.frames(tmp_path / "f"))), imgs)
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(tmp_path / "f" / "%06d.pgm"), "-c:v", "ffv1",
                    str(tmp_path / "v.mkv")], check=True)
    assert np.array_equal(np.array(list(vm.frames(tmp_path / "v.mkv"))), imgs)


# --- alignment and check (d) on a synthetic bag ---------------------------------------
class Tab:  # minimal stand-in for go2_bag.Table
    def __init__(self, t_ns, **cols):
        self.t_ns, self.cols = np.asarray(t_ns, np.int64), cols

    def __len__(self):
        return len(self.t_ns)


E_MS = 1_765_000_000_000  # receive clock epoch (ms) at tick 0


def ss_velocity(t):
    """Two start/stop cycles: 3 s still, 0.5 s ramp to 0.30 m/s, 2.5 s, 0.5 s down, ... (physical time, s)."""
    v = np.zeros_like(t)
    for t0 in (3.0, 9.5):
        v += 0.3 * np.clip(np.minimum((t - t0) / 0.5, (t0 + 3.5 - t) / 0.5), 0, 1)
    return v


def synthetic_bag(taps_s, seed=0, walk_spikes=True):
    rng = np.random.default_rng(seed)
    tick = np.arange(0, 17_000, 2)  # 500 Hz, ms
    ts = tick * 1e-3
    recv = ((tick + E_MS + 3 + rng.exponential(1.0, len(tick))) * 1e6).astype(np.int64)
    acc = rng.normal(0, 0.02, (len(tick), 3)) + [0, 0, bv.GRAVITY]
    for tp in taps_s:  # stick tap: 2 m/s^2 decaying in 15 ms
        m = ts >= tp
        acc[m, 0] += 2.0 * np.exp(-(ts[m] - tp) / 0.015) * np.cos(2 * np.pi * 60 * (ts[m] - tp))
    if walk_spikes:  # footfalls every 0.25 s while walking: big, but never isolated
        for tf in np.r_[np.arange(3.1, 6.5, 0.25), np.arange(9.6, 13.0, 0.25)]:
            m = ts >= tf
            acc[m, 2] += 3.0 * np.exp(-(ts[m] - tf) / 0.02)
    ls = Tab(recv, tick=tick, accelerometer=acc, gyroscope=np.zeros((len(tick), 3)),
             quaternion=np.tile([1.0, 0, 0, 0], (len(tick), 1)))
    tt = np.arange(0, 17, 1e-3)
    xb = np.cumsum(ss_velocity(tt)) * 1e-3
    st = np.arange(0.05, 17, 0.067)  # Point-LIO scans: header clock 40 ms behind, pose age 55 ms, link 3 ms
    pos = np.c_[np.interp(st, tt, xb), 0 * st, 0 * st] + bv.LEVER
    pl = Tab(((st * 1e3 + E_MS + 3 + 55) * 1e6).astype(np.int64), position=pos, quat_wxyz=np.tile([1.0, 0, 0, 0], (len(st), 1)),
             stamp_ns=((st * 1e3 + E_MS - 40) * 1e6).astype(np.int64))
    sp = Tab(recv, velocity=np.c_[ss_velocity(ts), 0 * ts, 0 * ts])
    return {bv.LS_TOPIC: ls, bv.PL_TOPIC: pl, bv.SP_TOPIC: sp}


def test_bag_taps_finds_only_isolated_spikes():
    d = synthetic_bag([1.5, 15.0])
    taps = vm.bag_taps(d[bv.LS_TOPIC].cols["tick"], d[bv.LS_TOPIC].cols["accelerometer"])
    assert [round(tk) for tk, _ in taps] == [1500, 15000] and min(r for _, r in taps) > 10


def test_alignment_recovers_offset_and_drift():
    fps, a_true, b_true = 120.0, 1000.0 * (1 + 150e-6), 2345.6  # phone clock 150 ppm slow vs the tick
    tap_ticks = np.array([1500.0, 15000.0])
    frames = np.ceil((tap_ticks - b_true) / a_true * fps)  # first frame showing the contact
    fit = vm.fit_video_tick(frames, fps, tap_ticks)
    tv = np.linspace(0, 15, 50)
    assert np.abs(fit["a_ms_per_s"] * tv + fit["b_ms"] - (a_true * tv + b_true)).max() < 500 / fps  # < half a frame
    with pytest.raises(ValueError):
        vm.fit_video_tick(frames, fps / 8, tap_ticks)  # slow-motion file read at the wrong rate


def test_check_d_lag_through_video_alignment():
    """Camera vx on its own clock -> taps -> bag clock -> check (d): same lags as against the truth."""
    fps, a_true, b_true = 120.0, 1000.0 * (1 - 80e-6), -1234.0
    d = synthetic_bag([1.5, 15.0])
    ls = d[bv.LS_TOPIC]
    taps = [tk for tk, _ in vm.bag_taps(ls.cols["tick"], ls.cols["accelerometer"])]
    tap_frames = np.ceil((np.array(taps) - b_true) / a_true * fps)  # first frame after contact
    fit = vm.fit_video_tick(tap_frames, fps, taps)
    tvid = np.arange(int((16_500 - b_true) / a_true * fps)) / fps
    phys_ms = a_true * tvid + b_true
    vx_cam = vm.slope(np.cumsum(ss_velocity(phys_ms * 1e-3)) / fps, fps, vm.BODY_HALF_S)
    t_bag = vm.tick_to_bag_s(ls, fit["a_ms_per_s"] * tvid + fit["b_ms"])
    walks = vm.find_walks(tvid, vx_cam)
    assert len(walks) == 2
    res = vm.score_d(d, t_bag, vx_cam, [(t_bag[s] - 1, t_bag[e - 1] + 1) for s, e in walks])
    # truth on the bag clock directly (tick + 3 ms min latency - first receive)
    t_truth = vm.tick_to_bag_s(ls, phys_ms)
    assert np.abs(t_bag - t_truth).max() < 0.5 / fps  # video -> bag clock within half a frame
    for row in res["walks"]:
        win = row["window_bag_s"]
        r = row["pointlio_ref"]
        # ramp_lag works on the 20 ms step grid: a lag is resolved to one grid step only
        assert abs(r["lag_rise_ms"]) <= 20 and abs(r["lag_fall_ms"]) <= 20 and r["rmse_1s_vx_vy"][0] < 0.01
        truth = bv.metrics(t_truth, np.c_[ss_velocity(phys_ms * 1e-3), 0 * tvid], *res_src(d, "pl_hold"), win)
        h = row["pl_hold"]
        assert abs(h["lag_rise_ms"] - truth["lag_rise_ms"]) <= 20 and abs(h["lag_fall_ms"] - truth["lag_fall_ms"]) <= 20
        assert abs(h["rmse_1s_vx_vy"][0] - truth["rmse_1s_vx_vy"][0]) < 0.002
        assert 50 < h["lag_rise_ms"] < 200 and abs(row["sportmodestate"]["lag_rise_ms"]) <= 20


def res_src(d, name):
    ls = d[bv.LS_TOPIC]
    t0 = ls.t_ns[0]
    tl = (ls.t_ns - t0) * 1e-9
    tv, tavail, tstamp, pb, R = bv.pl_base(d, t0)
    steps = np.arange(tl[0], tl[-1], bv.STEP_S)
    c = ls.cols
    return steps, bv.causal_velocity(steps, tl, c["accelerometer"], c["gyroscope"], c["quaternion"],
                                     tavail, tv, tstamp, pb, R, **bv.VARIANTS[name])
