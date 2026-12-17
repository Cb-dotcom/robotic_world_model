# SPDX-License-Identifier: BSD-3-Clause
"""T11b base velocity: synthetic signals with known answers."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import t11_base_velocity as bv  # noqa: E402


def rz(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.zeros((len(yaw), 3, 3))
    R[:, 0, 0], R[:, 0, 1], R[:, 1, 0], R[:, 1, 1], R[:, 2, 2] = c, -s, s, c, 1
    return R


def quat_z(yaw):
    return np.stack([np.cos(yaw / 2), 0 * yaw, 0 * yaw, np.sin(yaw / 2)], 1)


def test_quat_rot_matches_yaw():
    y = np.array([0.0, 0.7, -2.0])
    assert np.allclose(bv.quat_rot(quat_z(y)), rz(y))
    assert np.allclose(bv.yaw_of(rz(y)), np.unwrap(y))


def test_clock_stats_offset_and_drift():
    ref = np.arange(0, 60e9, 1e7).astype(np.int64)  # 60 s at 100 Hz
    recv = ref + (50e6 + 2e6 * ref / 60e9).astype(np.int64)  # +50 ms, +2 ms over the minute
    c = bv.clock_stats(recv, ref)
    assert abs(c["median_ms"] - 51.0) < 0.05 and abs(c["drift_ms_per_min"] - 2.0) < 0.01


def test_lag_xcorr_recovers_delay():
    t = np.arange(0, 20, 0.001)
    a = np.sin(2 * np.pi * 0.7 * t) + 0.5 * np.sin(2 * np.pi * 1.9 * t)
    tb = t[::67]  # ~15 Hz samples of the same signal 55 ms later
    b = np.interp(tb - 0.055, t, a)
    lag, r = bv.lag_xcorr(t, a, tb, b)
    assert abs(lag - 0.055) < 0.003 and r > 0.99


def test_rolling_min_is_causal():
    x = np.array([5.0, 3.0, 4.0, 9.0, 1.0, 7.0])
    assert bv.rolling_min(x, 2).tolist() == [5, 3, 3, 4, 1, 1]


def test_turn_in_place_base_still_and_arm_fitted():
    yaw = np.linspace(0, np.pi, 200)
    R = rz(yaw)
    centre = np.array([1.0, -2.0, 0.3])
    p_lidar = centre + R @ bv.LEVER
    assert np.allclose(bv.lidar_to_base(p_lidar, R), centre)
    c, arm, rms = bv.fit_lever_xy(p_lidar, yaw)
    assert np.allclose(c, centre[:2]) and np.allclose(arm, bv.LEVER[:2]) and rms < 1e-9


def test_pl_valid_time_tracks_offset_step():
    stamp = np.arange(100) * 67_000_000 + 10**18
    jitter = np.tile([5, 0, 20, 2], 25) * 1_000_000
    off = np.where(np.arange(100) < 50, 100_000_000, -50_000_000)  # clock step mid-bag
    recv = stamp + off + jitter
    tv = bv.pl_valid_time(recv, stamp, t0_ns=stamp[0], n=4, lag=0.055)
    true = (stamp - stamp[0]) * 1e-9 + off * 1e-9 - 0.055
    assert np.allclose(tv[4:50], true[4:50]) and np.allclose(tv[54:], true[54:])


def test_reference_velocity_in_body_frame():
    t = np.arange(50) * 0.067
    yaw = np.full(50, np.pi / 2)  # body x = world y
    pb = np.stack([0 * t, 0.3 * t, 0 * t], 1)
    v = bv.reference_velocity(t, pb, rz(yaw))
    assert np.allclose(v[2:-2], [0.3, 0, 0]) and np.isnan(v[:2]).all()


def _walk(seed=0):
    """Ramp 0 -> 0.4 m/s along body x (yaw 0.3 rad), IMU at 500 Hz, Point-LIO at 15 Hz."""
    rng = np.random.default_rng(seed)
    T = np.arange(0, 12, 0.002)
    vel = np.clip((T - 3) / 2, 0, 1) * 0.4
    pos = np.cumsum(vel) * 0.002
    acc_x = np.gradient(vel, T)
    yaw = 0.3
    imu = dict(imu_t=T, acc=np.stack([acc_x, 0 * T, 0 * T + bv.GRAVITY], 1) + [0.05, 0, 0],  # 0.05 bias
               gyro=np.zeros((len(T), 3)), quat=quat_z(np.full(len(T), 0.0)))
    st = np.arange(0.05, 12, 0.067)
    lag = 0.055
    x = np.interp(st, T, pos)
    pb = np.stack([np.cos(yaw) * x, np.sin(yaw) * x, 0 * x], 1) + rng.normal(0, 0.0005, (len(st), 3))
    pl = dict(pl_avail=st + lag, pl_valid=st, pl_stamp_s=st, pb=pb, R_pl=rz(np.full(len(st), yaw)))
    return T, vel, imu, pl


def test_causal_velocity_tracks_ramp():
    T, vel, imu, pl = _walk()
    steps = np.arange(0, 12, 0.02)
    true = np.interp(steps, T, vel)
    hold = bv.causal_velocity(steps, **imu, **pl, **bv.VARIANTS["pl_hold"])
    fused = bv.causal_velocity(steps, **imu, **pl, **bv.VARIANTS["imu_pl"])
    late = steps > 8  # steady 0.4 m/s
    assert abs(hold[late, 0].mean() - 0.4) < 0.01 and abs(hold[late, 1]).max() < 0.05
    assert abs(fused[late, 0].mean() - 0.4) < 0.01  # accel bias removed
    ramp = (steps > 3.5) & (steps < 4.5)
    # the hold is ~0.055 + 0.034 + ~0.034 s behind; IMU propagation must lag less on the ramp
    assert np.abs(fused[ramp, 0] - true[ramp]).mean() < np.abs(hold[ramp, 0] - true[ramp]).mean()


def test_causal_velocity_uses_no_future_data():
    T, vel, imu, pl = _walk()
    steps = np.arange(0, 12, 0.02)
    a = bv.causal_velocity(steps, **imu, **pl, **bv.VARIANTS["imu_pl"])
    cut = 6.0
    imu2 = dict(imu, acc=np.where((imu["imu_t"] > cut)[:, None], 50.0, imu["acc"]))
    pl2 = dict(pl, pb=np.where((pl["pl_avail"] > cut)[:, None], 99.0, pl["pb"]))
    b = bv.causal_velocity(steps, **imu2, **pl2, **bv.VARIANTS["imu_pl"])
    assert np.array_equal(a[steps <= cut], b[steps <= cut]) and not np.array_equal(a, b)


def test_causal_velocity_sport_drive_removes_scale():
    T, vel, imu, pl = _walk()
    steps = np.arange(0, 12, 0.02)
    drive = (T, np.stack([0.85 * vel, 0 * T, 0 * T], 1))  # reads 15 % short
    v = bv.causal_velocity(steps, **imu, **pl, kp=1.0, ki=0.0, drive=drive)
    assert abs(v[steps > 8, 0].mean() - 0.4) < 0.01


def test_ramp_lag_of_shifted_walk():
    t = np.arange(0, 20, 0.02)
    v = np.clip((t - 5) / 0.5, 0, 1) * np.clip((15 - t) / 0.5, 0, 1) * 0.3
    v[::40] += 0.3  # single-sample spikes must not count as the start
    rise, fall = bv.ramp_lag(t, v, t + 0.12, v, (3.0, 17.0))
    assert abs(rise - 0.12) < 0.021 and abs(fall - 0.12) < 0.021


def test_read_sheet_counts_only(tmp_path):
    p = tmp_path / "s.csv"
    p.write_text("walk,set_speed_mps,forward_cm,sideways_left_cm,counts,note\n"
                 "a,0.3,300,400,yes,\nb,0.3,,,no,not measured\n")
    assert bv.read_sheet(p) == {"a": 5.0}


def test_integrate_xy_lidar_point_of_turn_in_place():
    t = np.arange(0, 10, 0.01)
    yaw = np.linspace(0, np.pi / 2, len(t))
    v = np.zeros((len(t), 3))  # base centre still while turning 90 deg
    assert bv.integrate_xy(t, v, t, yaw, (0, 10)) < 1e-12
    arm = np.hypot(*bv.LEVER[:2])
    assert abs(bv.integrate_xy(t, v, t, yaw, (0, 10), bv.LEVER) - np.sqrt(2) * arm) < 1e-6


def test_foot_fk_standing_pose():
    q = np.tile([0.0, 0.8, -1.6], 4)[None]  # SDK order FR, FL, RR, RL
    p = bv.foot_fk(q)[0]
    assert np.allclose(p[:, 1], [-0.142, 0.142, -0.142, 0.142])  # hip y +- thigh offset
    assert np.allclose(p[:, 2], -2 * 0.213 * np.cos(0.8)) and np.allclose(p[[0, 1], 0], 0.1934)


def test_leg_velocity_is_minus_stance_foot_motion():
    t = np.arange(0, 1, 0.002)
    q = np.tile([0.05, 0.8, -1.6], (len(t), 4))
    q[:, [4, 7]] += 0.2 * np.sin(2 * np.pi * t)[:, None]  # FL, RR thighs swing; their pair stays lower?
    q[:, [1, 10]] -= 0.3  # FR, RL thighs raised a lot: FR+RL feet higher -> FL+RR is the stance pair
    dq = np.gradient(q, t, axis=0)
    quat = np.tile([1.0, 0, 0, 0], (len(t), 1))
    v, fl_rr = bv.leg_velocity(q, dq, np.zeros((len(t), 3)), quat, roll=False)
    assert fl_rr.all()
    expect = -np.gradient(bv.foot_fk(q)[:, [1, 2]].mean(1), t, axis=0)
    assert np.allclose(v[5:-5], expect[5:-5], atol=1e-4)


def test_leg_velocity_rolling_term():
    n = 10
    q, dq = np.tile([0.0, 0.0, 0.0], (n, 4)), np.zeros((n, 12))
    gyro = np.tile([0.0, 0.5, 0.0], (n, 1))  # pitch rate, legs straight down
    quat = np.tile([1.0, 0, 0, 0], (n, 1))
    v0 = bv.leg_velocity(q, dq, gyro, quat, roll=False)[0]
    v1 = bv.leg_velocity(q, dq, gyro, quat, roll=True)[0]
    assert np.allclose(v0[:, 0], 0.5 * 2 * 0.213) and np.allclose(v1[:, 0] - v0[:, 0], 0.5 * bv.FOOT_R)


def test_step_mean_causal_and_held():
    t = np.array([0.001, 0.005, 0.015, 0.045])
    x = np.array([[1.0], [3.0], [5.0], [7.0]])
    out = bv.step_mean(np.array([0.0, 0.01, 0.02, 0.03, 0.04, 0.05]), t, x)
    assert out[:, 0].tolist() == [0.0, 2.0, 5.0, 5.0, 5.0, 7.0]


def test_envelope_fit_slew_jitter_and_step():
    rng = np.random.default_rng(1)
    tick = np.arange(0, 120_000, 2)  # 2 min at 500 Hz
    clean = 50.0 + 4.0 * tick / 60_000  # +4 ms/min slew
    y = clean + rng.exponential(3.0, len(tick))  # one-sided transport jitter
    f = bv.envelope_fit(tick, y)
    assert abs(f["slew_ms_per_min"] - 4.0) < 0.05 and abs(f["offset_ms"] - 50.0) < 0.1 and f["max_step_ms"] < 1.0
    stepped = bv.envelope_fit(tick, y + np.where(tick >= 60_000, 20.0, 0.0))
    assert 19.0 < stepped["max_step_ms"] < 21.0


def test_session_clock_flags_only_unexplained_gap_changes():
    def fit(t0, t1, off0, slew):
        return {"tick0": t0, "tick1": t1, "offset_ms": off0, "offset_end_ms": off0 + slew * (t1 - t0) / 60_000,
                "slew_ms_per_min": slew}
    a = fit(0, 60_000, 0.0, 2.0)  # ends at +2 ms
    slewed = fit(660_000, 720_000, 2.0 + 15.0, 2.0)  # 10 min gap, +15 ms: within 2 ms/min * 10 + 5
    stepped = fit(660_000, 720_000, 2.0 + 60.0, 2.0)
    assert not bv.session_clock([("a", a), ("b", slewed)])[0]["step_in_gap"]
    r = bv.session_clock([("b", stepped), ("a", a)])[0]  # sorted by tick
    assert r["from"] == "a" and r["step_in_gap"] and abs(r["rate_ms_per_min"] - 6.0) < 1e-9


def test_read_timesync(tmp_path):
    p = tmp_path / "timesync_start.txt"
    p.write_text("JETSON_EPOCH 1799000000.123\nLABEL start\n"
                 "               Local time: Fri 2027-01-08 10:00:00 CET\n"
                 "System clock synchronized: yes\n              NTP service: active\n"
                 "Reference ID    : C0A87B01 (192.168.123.1)\nSystem time     : 0.000123456 seconds fast of NTP time\n"
                 "Frequency       : 12.345 ppm slow\nLeap status     : Normal\n")
    t = bv.read_timesync(p)
    assert t["JETSON_EPOCH"] == "1799000000.123" and t["System clock synchronized"] == "yes"
    assert t["System time"].startswith("0.000123456") and t["Frequency"] == "12.345 ppm slow" and "Local time" not in t


def test_clocks_header_vs_tick_through_receive_clock():
    """Header clock slews +10 ms/min against the tick; the receive clock runs with the tick."""
    class T:  # minimal stand-in for go2_bag.Table
        def __init__(self, t_ns, **cols):
            self.t_ns, self.cols = np.asarray(t_ns, np.int64), cols

        def __len__(self):
            return len(self.t_ns)
    rng = np.random.default_rng(2)
    tick = np.arange(1_000_000, 1_060_000, 2)  # 60 s at 500 Hz, ms
    recv_ls = (tick + 5_000_000_000_000 + rng.exponential(1.0, len(tick))) * 1_000_000
    t_sp = tick[::1] + 0.3
    stamp = (t_sp + 5_000_000_000_000 - 40.0 + 10.0 * (tick - tick[0]) / 60_000) * 1_000_000
    recv_sp = np.maximum.accumulate((t_sp + 5_000_000_000_000 + rng.exponential(2.0, len(tick))) * 1_000_000)  # bag order
    d = {bv.LS_TOPIC: T(recv_ls, tick=tick, gyroscope=np.zeros((len(tick), 3))),
         bv.SP_TOPIC: T(recv_sp, stamp_ns=stamp.astype(np.int64))}
    hc = bv.clocks(d)["header_clock"]
    assert abs(hc["stamp_vs_tick"]["slew_ms_per_min"] - 10.0) < 0.2
    assert abs(hc["recv_vs_tick"]["slew_ms_per_min"]) < 0.2 and hc["recv_minus_stamp"]["max_step_ms"] < 2.0
