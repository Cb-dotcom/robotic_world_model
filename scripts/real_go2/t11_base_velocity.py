# SPDX-License-Identifier: BSD-3-Clause
"""T11b (issue #11): base velocity from the 11 Dec lab bags. Off-robot, CPU only.

1. Clocks: per topic, receive time minus header stamp (or /lowstate tick), its spread and
   its drift within the bag; plus the motion lag of each source behind the /lowstate gyro
   (yaw-rate cross-correlation). Offsets are descriptive, not sensor latency.
2. Frames: Point-LIO's pose is the lidar point, LEVER ahead/below the base centre
   (tf_static base -> radar). p_base = p_lidar - R lever.
3. A causal 50 Hz body-frame velocity: /lowstate IMU propagation corrected by
   Point-LIO base displacements (delayed-interval update), compared with a non-causal
   Point-LIO reference and with /sportmodestate velocity.

Run: python t11_base_velocity.py BAG_DIR --sheet walk_sheet.csv [--json out.json]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import go2_bag as g  # noqa: E402
from t11_v_check import find_walk, still_pose  # noqa: E402

LEVER = np.array([0.28945, 0.0, -0.046825])  # tf_static base -> radar translation (m, base frame)
# Point-LIO's state is the L1 IMU, not the lidar origin: extrinsic_T in unilidar.yaml is the lidar
# in the IMU frame (0.007698, 0.014655, -0.00667); its axes are about base-aligned (seen in the bags).
LEVER_IMU = LEVER - np.array([0.007698, 0.014655, -0.00667])
# Point-LIO pose age at arrival: yaw rate vs /lowstate gyro on turn_1 / turn_2 gave 58 / 52 ms.
PL_LAG_S = 0.055
GRAVITY = 9.81
STEP_S = 0.02  # 50 Hz policy step
PL_TOPIC, UO_TOPIC, SP_TOPIC, LS_TOPIC = (
    "/state_estimation_at_scan", "/utlidar/robot_odom", "/sportmodestate", "/lowstate")


# --- small helpers -------------------------------------------------------------
def quat_rot(q_wxyz: np.ndarray) -> np.ndarray:
    """(n,4) w,x,y,z -> (n,3,3) body-to-world rotation."""
    w, x, y, z = np.asarray(q_wxyz, dtype=np.float64).T
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def yaw_of(R: np.ndarray) -> np.ndarray:
    return np.unwrap(np.arctan2(R[:, 1, 0], R[:, 0, 0]))


def rolling_min(x: np.ndarray, n: int) -> np.ndarray:
    """Causal: min of the last n values (current included)."""
    return np.array([x[max(0, i - n + 1):i + 1].min() for i in range(len(x))])


def clock_stats(recv_ns: np.ndarray, ref_ns: np.ndarray) -> dict:
    """recv - ref in ms: median, 5/95 % spread, linear drift over the bag (ms/min)."""
    off = (np.asarray(recv_ns, np.int64) - np.asarray(ref_ns, np.int64)) * 1e-6
    t = (recv_ns - recv_ns[0]) * 1e-9
    drift = float(np.polyfit(t, off, 1)[0] * 60) if t[-1] > 1 else float("nan")
    med = float(np.median(off))
    return {"median_ms": med, "p5_ms": float(np.percentile(off, 5)) - med,
            "p95_ms": float(np.percentile(off, 95)) - med, "drift_ms_per_min": drift,
            "dur_s": float(t[-1]), "n": int(len(off))}


def lag_xcorr(ta, a, tb, b, maxlag=0.3, dt=0.002):
    """Delay of signal b behind a (s) by normalized cross-correlation, and its peak r."""
    grid = np.arange(max(ta[0], tb[0]) + maxlag, min(ta[-1], tb[-1]) - maxlag, dt)
    A = np.interp(grid, ta, a)
    lags = np.arange(-maxlag, maxlag + dt / 2, dt)
    c = np.array([np.corrcoef(A, np.interp(grid + L, tb, b))[0, 1] for L in lags])
    c = np.nan_to_num(c, nan=-1.0)
    i = int(np.argmax(c))
    L = lags[i]
    if 0 < i < len(c) - 1 and (den := c[i - 1] - 2 * c[i] + c[i + 1]) != 0:
        L += dt * 0.5 * (c[i - 1] - c[i + 1]) / den
    return float(L), float(c[i])


def boxcar(x: np.ndarray, n: int) -> np.ndarray:
    return np.convolve(x, np.ones(n) / n, "same")


# --- frames ----------------------------------------------------------------------
def lidar_to_base(p: np.ndarray, R: np.ndarray, lever: np.ndarray = LEVER) -> np.ndarray:
    """Point-LIO lidar position -> base-centre position (world)."""
    return p - R @ lever


def fit_lever_xy(p: np.ndarray, yaw: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit p = c + Rz(yaw) a (planar): fixed centre c, arm a in the yawing frame. rms in m."""
    n = len(yaw)
    M = np.zeros((2 * n, 4))
    M[:n, 0] = 1
    M[n:, 1] = 1
    M[:n, 2], M[:n, 3] = np.cos(yaw), -np.sin(yaw)
    M[n:, 2], M[n:, 3] = np.sin(yaw), np.cos(yaw)
    rhs = np.r_[p[:, 0], p[:, 1]]
    x = np.linalg.lstsq(M, rhs, rcond=None)[0]
    return x[:2], x[2:], float(np.sqrt(np.mean((M @ x - rhs) ** 2)))


def pl_valid_time(recv_ns, stamp_ns, t0_ns, n=30, lag=PL_LAG_S) -> np.ndarray:
    """Point-LIO time of validity on the receive clock (s from t0), causal.

    Header stamps are on a clock that steps/slews against the Jetson clock, so the offset is
    tracked by the running minimum of recv - stamp; lag is the calibrated pose age.
    """
    off = (np.asarray(recv_ns, np.int64) - np.asarray(stamp_ns, np.int64)) * 1e-9
    return (np.asarray(stamp_ns, np.int64) - t0_ns) * 1e-9 + rolling_min(off, n) - lag


def reference_velocity(t: np.ndarray, pb: np.ndarray, R: np.ndarray, half: int = 2) -> np.ndarray:
    """Non-causal body-frame base velocity: centred difference over +-half scans."""
    v = np.full_like(pb, np.nan)
    i = np.arange(half, len(t) - half)
    vw = (pb[i + half] - pb[i - half]) / (t[i + half] - t[i - half])[:, None]
    v[i] = np.einsum("nji,nj->ni", R[i], vw)
    return v


# --- causal estimator -------------------------------------------------------------
def causal_velocity(t_steps, imu_t, acc, gyro, quat, pl_avail, pl_valid, pl_stamp_s, pb, R_pl,
                    kp=0.25, ki=0.02, max_gap_s=0.2, imu=True, drive=None):
    """Body-frame base velocity at each step from data received up to that step only.

    Propagation: v' = f + R^T g - w x v - b with the mean /lowstate IMU sample of the step.
    Update, per new Point-LIO message j: z = mean body velocity over [valid_{j-1}, valid_j]
    from the base displacement; the innovation against the stored estimate over the same
    interval corrects v (kp), the history after valid_j (kp) and the accel bias b (ki).
    imu=False: no propagation (kp=1 is a hold of the last Point-LIO interval velocity).
    drive=(t, v): propagate with the step change of another body velocity (e.g. /sportmodestate)
    instead of the IMU; the Point-LIO update then removes its scale error and offset.
    """
    n = len(t_steps)
    v_out = np.zeros((n, 3))
    v, b = np.zeros(3), np.zeros(3)
    Rimu = quat_rot(quat)
    gw = np.array([0.0, 0.0, -GRAVITY])
    i_imu, j_pl = 0, 1
    hist_t, hist_v = np.full(n, np.inf), np.zeros((n, 3))
    f, w, Rk = np.zeros(3), np.zeros(3), np.eye(3)
    for k, tk in enumerate(t_steps):
        i1 = np.searchsorted(imu_t, tk, side="right")
        if i1 > i_imu:  # else stale: keep last sample
            f, w, Rk = acc[i_imu:i1].mean(0), gyro[i_imu:i1].mean(0), Rimu[i1 - 1]
            i_imu = i1
        if k and drive is not None:
            i0, i1d = (np.searchsorted(drive[0], x, side="right") - 1 for x in (t_steps[k - 1], tk))
            if i0 >= 0:
                v = v + drive[1][i1d] - drive[1][i0]
        elif k and imu:
            dt = tk - t_steps[k - 1]
            v = v + dt * (f + Rk.T @ gw - np.cross(w, v) - b)
        hist_t[k], hist_v[k] = tk, v
        while j_pl < len(pl_avail) and pl_avail[j_pl] <= tk:
            a, c = j_pl - 1, j_pl
            j_pl += 1
            dts = pl_stamp_s[c] - pl_stamp_s[a]
            if not 0 < dts <= max_gap_s:
                continue
            z = 0.5 * (R_pl[a] + R_pl[c]).transpose() @ ((pb[c] - pb[a]) / dts)
            m = (hist_t[:k + 1] > pl_valid[a]) & (hist_t[:k + 1] <= pl_valid[c])
            if not m.any():
                continue
            e = z - hist_v[:k + 1][m].mean(0)
            v = v + kp * e
            hist_v[:k + 1][hist_t[:k + 1] > pl_valid[c]] += kp * e
            b = b - ki * e
        v_out[k] = v
    return v_out


# --- leg kinematics (independent of Point-LIO and of Unitree's estimator) ----------
# Go2 URDF geometry as in h0_gait.py (ter_go2): hip joints, thigh offset, link lengths, foot sphere.
# The bags hold only q, dq (/lowstate, SDK order FR, FL, RR, RL x hip, thigh, calf), the IMU and foot force.
HIP_XY = np.array([(0.1934, -0.0465), (0.1934, 0.0465), (-0.1934, -0.0465), (-0.1934, 0.0465)])
HIP_Y, L_LINK, FOOT_R = 0.0955, 0.213, 0.022


def foot_fk(q: np.ndarray) -> np.ndarray:
    """q (n,12) -> foot-sphere centres in the base frame (n,4,3), legs FR, FL, RR, RL."""
    out = np.zeros((len(q), 4, 3))
    for leg, (hx, hy) in enumerate(HIP_XY):
        qh, qt, qc = q[:, 3 * leg], q[:, 3 * leg + 1], q[:, 3 * leg + 2]
        vx = -L_LINK * (np.sin(qt) + np.sin(qt + qc))
        vz = -L_LINK * (np.cos(qt) + np.cos(qt + qc))
        wy = np.sign(hy) * HIP_Y
        out[:, leg] = np.stack([hx + vx, hy + np.cos(qh) * wy - np.sin(qh) * vz, np.sin(qh) * wy + np.cos(qh) * vz], 1)
    return out


def leg_velocity(q, dq, gyro, quat, roll=True, eps=1e-5):
    """Per-sample body-frame base velocity from the stance pair of legs (n,3), and the pair mask.

    Contact without force sensors (back-left is faulty): in the trot the diagonal pair whose feet
    are lower in the gravity frame (IMU roll/pitch) is the stance pair. Stance feet do not slip:
    v_base = -(J dq + w x p) + w_foot x (FOOT_R up), the last term for the foot sphere rolling.
    """
    p = foot_fk(q)
    vf = np.cross(gyro[:, None, :], p)
    for j in range(12):  # J dq by central differences
        dqj = np.zeros(12)
        dqj[j] = eps
        vf[:, j // 3] += (foot_fk(q + dqj)[:, j // 3] - foot_fk(q - dqj)[:, j // 3]) / (2 * eps) * dq[:, j, None]
    R = quat_rot(quat)
    if roll:
        up = R[:, 2, :]  # world z in body coordinates (row 2 of body->world)
        for leg in range(4):
            qh, s_ = q[:, 3 * leg], dq[:, 3 * leg + 1] + dq[:, 3 * leg + 2]
            w_foot = gyro + np.stack([dq[:, 3 * leg], np.cos(qh) * s_, np.sin(qh) * s_], 1)
            vf[:, leg] -= np.cross(w_foot, FOOT_R * up)
    h = np.einsum("nij,nkj->nki", R, p)[..., 2]
    fl_rr = h[:, [1, 2]].mean(1) < h[:, [0, 3]].mean(1)
    v = -np.where(fl_rr[:, None], vf[:, [1, 2]].mean(1), vf[:, [0, 3]].mean(1))
    return v, fl_rr


def step_mean(t_steps, t, x):
    """Causal 50 Hz: mean of the samples received in (t_{k-1}, t_k]; held when there are none."""
    idx = np.searchsorted(t, t_steps, side="right")
    c = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x, 0)])
    out = np.zeros((len(t_steps), x.shape[1]))
    prev = 0
    for k, i in enumerate(idx):
        out[k] = (c[i] - c[prev]) / (i - prev) if i > prev else (out[k - 1] if k else 0)
        prev = max(prev, i)
    return out


# --- per-bag analysis -------------------------------------------------------------
def load(bag: str | Path) -> dict:
    info = g.topic_info(bag)
    return {tp: g.read_topic(bag, tp) for tp in (PL_TOPIC, UO_TOPIC, SP_TOPIC, LS_TOPIC, "/api/sport/request")
            if info.get(tp, (None, 0))[1] > 0}


def envelope_fit(tick_ms: np.ndarray, y_ms: np.ndarray, win_ms: int = 1000) -> dict:
    """Clock offset y (ms) against the tick: lower envelope per win_ms of tick (drops transport
    jitter), then a line. offset at the first/last tick, slew (ms/min and ppm), rms about the line,
    largest change between neighbouring windows (a step shows here, a slew does not)."""
    tick_ms = np.asarray(tick_ms, np.int64)
    k = (tick_ms - tick_ms[0]) // win_ms
    cut = np.r_[0, np.flatnonzero(np.diff(k)) + 1]
    ey = np.minimum.reduceat(np.asarray(y_ms, np.float64), cut)
    ex = np.array([tick_ms[a + np.argmin(y_ms[a:b])] for a, b in zip(cut, np.r_[cut[1:], len(y_ms)])], np.float64)
    if len(ey) < 2:
        return {"tick0": int(tick_ms[0]), "tick1": int(tick_ms[-1]), "offset_ms": float(ey[0]), "offset_end_ms": float(ey[0]),
                "slew_ms_per_min": float("nan"), "slew_ppm": float("nan"), "rms_ms": 0.0, "max_step_ms": 0.0}
    a, b = np.polyfit(ex - tick_ms[0], ey, 1)
    return {"tick0": int(tick_ms[0]), "tick1": int(tick_ms[-1]), "offset_ms": float(b),
            "offset_end_ms": float(b + a * (tick_ms[-1] - tick_ms[0])), "slew_ms_per_min": float(a * 60_000),
            "slew_ppm": float(a * 1e6), "rms_ms": float(np.sqrt(np.mean((ey - (b + a * (ex - tick_ms[0]))) ** 2))),
            "max_step_ms": float(np.abs(np.diff(ey)).max())}


def session_clock(fits: list[tuple[str, dict]], step_ms: float = 5.0) -> list[dict]:
    """Bags in tick order: change of an offset across each gap and the rate it implies.

    A change bigger than the in-bag slews would explain (largest |slew| of the two bags times the
    gap, + step_ms) is flagged as a step during the gap; else it fits a continuous slew."""
    fits = sorted(fits, key=lambda f: f[1]["tick0"])
    out = []
    for (b0, f0), (b1, f1) in zip(fits, fits[1:]):
        gap_min = (f1["tick0"] - f0["tick1"]) / 60_000
        jump = f1["offset_ms"] - f0["offset_end_ms"]
        bound = np.nanmax([abs(f0["slew_ms_per_min"]), abs(f1["slew_ms_per_min"]), 0.0]) * gap_min + step_ms
        out.append({"from": b0, "to": b1, "gap_min": gap_min, "change_ms": jump,
                    "rate_ms_per_min": jump / gap_min if gap_min > 0 else float("nan"), "step_in_gap": bool(abs(jump) > bound)})
    return out


_TS_KEYS = ("System clock synchronized", "NTP service", "Time zone", "Reference ID", "Stratum", "System time",
            "Last offset", "RMS offset", "Frequency", "Skew", "Leap status")


def read_timesync(path) -> dict:
    """A timesync_<label>.txt written by the checklist §2 block: Jetson epoch and the chrony /
    timedatectl fields that say whether and how the Jetson clock is being steered."""
    out = {}
    for line in Path(path).read_text(errors="replace").splitlines():
        if line.startswith(("JETSON_EPOCH ", "LABEL ")):
            k, v = line.split(" ", 1)
            out[k] = v.strip()
        elif ":" in line and (k := line.split(":", 1)[0].strip()) in _TS_KEYS:
            out[k] = line.split(":", 1)[1].strip()
    return out


def clocks(d: dict) -> dict:
    out = {}
    for tp in (PL_TOPIC, UO_TOPIC, SP_TOPIC):
        if tp in d:
            out[tp] = clock_stats(d[tp].t_ns, d[tp].cols["stamp_ns"])
    if LS_TOPIC in d:
        ls = d[LS_TOPIC]
        out["/lowstate tick"] = clock_stats(ls.t_ns, ls.cols["tick"].astype(np.int64) * 1_000_000)
        out["/lowstate tick"]["median_ms"] = None  # tick origin is arbitrary
        if SP_TOPIC in d:
            # header clock and Jetson clock against the 1 kHz tick, which runs on over the session
            sp = d[SP_TOPIC]
            j = np.clip(np.searchsorted(ls.t_ns, sp.t_ns, side="right") - 1, 0, len(ls) - 1)
            tk = ls.cols["tick"].astype(np.int64)
            # Pairing a stamp with the latest tick directly is as noisy as the two topics' bursts
            # (12-22 ms); both clocks have tight lower envelopes against the receive clock, so
            # stamp - tick = (recv - tick) - (recv - stamp), on the tick axis.
            rvt = envelope_fit(tk, ls.t_ns * 1e-6 - tk)
            rms_ = envelope_fit(tk[j], (sp.t_ns - sp.cols["stamp_ns"]) * 1e-6)
            svt = {"tick0": rms_["tick0"], "tick1": rms_["tick1"],
                   **{k: rvt[k] - rms_[k] for k in ("slew_ms_per_min", "slew_ppm")},
                   "offset_ms": rvt["offset_ms"] + rvt["slew_ms_per_min"] * (rms_["tick0"] - rvt["tick0"]) / 60_000 - rms_["offset_ms"],
                   "offset_end_ms": rvt["offset_ms"] + rvt["slew_ms_per_min"] * (rms_["tick1"] - rvt["tick0"]) / 60_000 - rms_["offset_end_ms"],
                   "rms_ms": float(np.hypot(rvt["rms_ms"], rms_["rms_ms"])), "max_step_ms": rms_["max_step_ms"]}
            out["header_clock"] = {"start_utc_s": float(sp.t_ns[0] * 1e-9), "tick0": int(tk[0]),
                                   "stamp_vs_tick": svt, "recv_vs_tick": rvt, "recv_minus_stamp": rms_,
                                   "max_sport_gap_ms": float(np.diff(sp.t_ns).max() * 1e-6)}
        if PL_TOPIC in d and SP_TOPIC in d:
            # motion lags behind the gyro (receive clock); valid only when the robot turns or walks
            t0 = ls.t_ns[0]
            tl = (ls.t_ns - t0) * 1e-9
            gz = boxcar(ls.cols["gyroscope"][:, 2], 68)  # ~ one lidar scan
            lags = {}
            for tp in (PL_TOPIC, UO_TOPIC):
                o = d[tp]
                tr = (o.t_ns - t0) * 1e-9
                lags[tp + " recv"] = lag_xcorr(tl, gz, tr, np.gradient(yaw_of(quat_rot(o.cols["quat_wxyz"])), tr))
            pl = d[PL_TOPIC]
            tv = pl_valid_time(pl.t_ns, pl.cols["stamp_ns"], t0, lag=0.0)
            lags[PL_TOPIC + " stamp+runmin"] = lag_xcorr(tl, gz, tv, np.gradient(yaw_of(quat_rot(pl.cols["quat_wxyz"])), tv))
            sp = d[SP_TOPIC]
            lags[SP_TOPIC + " yaw_speed recv"] = lag_xcorr(tl, gz, (sp.t_ns - t0) * 1e-9, boxcar(sp.cols["yaw_speed"], 34))
            out["motion_lag_vs_gyro_s_r"] = lags
    return out


def pl_base(d: dict, t0_ns: int, lever=LEVER):
    pl = d[PL_TOPIC]
    R = quat_rot(pl.cols["quat_wxyz"])
    pb = lidar_to_base(pl.cols["position"], R, lever)
    tv = pl_valid_time(pl.t_ns, pl.cols["stamp_ns"], t0_ns)
    return tv, (pl.t_ns - t0_ns) * 1e-9, (pl.cols["stamp_ns"] - pl.cols["stamp_ns"][0]) * 1e-9, pb, R


def turn_check(d: dict) -> dict:
    """Turn in place: how far the lidar point and the base centre move; fitted arm."""
    rq = d["/api/sport/request"]
    m = rq.cols["api_id"] == g.SPORT_API_MOVE
    t0c, t1c = rq.t_ns[m][0], rq.t_ns[m][-1]
    pl = d[PL_TOPIC]
    t = pl.t_ns
    R = quat_rot(pl.cols["quat_wxyz"])
    yaw = yaw_of(R)
    before, after = t < t0c, t > t1c + 1.5e9
    sel = (t > t0c - 0.5e9) & (t < t1c + 1.5e9)
    out = {"turn_deg": float(np.degrees(np.median(yaw[after]) - np.median(yaw[before])))}
    for name, lever in (("lidar_point", np.zeros(3)), ("base_tf_lever", LEVER), ("base_imu_lever", LEVER_IMU)):
        p = lidar_to_base(pl.cols["position"], R, lever)
        p0 = np.median(p[before], 0)
        out[name] = {"net_cm": float(100 * np.hypot(*(np.median(p[after], 0) - p0)[:2])),
                     "max_excursion_cm": float(100 * np.hypot(*(p[sel] - p0)[:, :2].T).max())}
    _, arm, rms = fit_lever_xy(pl.cols["position"][sel], yaw[sel])
    out["fitted_arm_ahead_left_cm"] = (100 * arm).round(1).tolist()
    out["fit_rms_cm"] = 100 * rms
    # leg odometry over the same turn: where the base centre turns (no-slip assumption)
    ls = d[LS_TOPIC]
    vl, _ = leg_velocity(ls.cols["q"], ls.cols["dq"], ls.cols["gyroscope"], ls.cols["quaternion"])
    yl = yaw_of(quat_rot(ls.cols["quaternion"]))
    tl = ls.t_ns * 1e-9
    vw = np.stack([np.cos(yl) * vl[:, 0] - np.sin(yl) * vl[:, 1], np.sin(yl) * vl[:, 0] + np.cos(yl) * vl[:, 1]], 1)
    pl_leg = np.vstack([[0, 0], np.cumsum(0.5 * (vw[1:] + vw[:-1]) * np.diff(tl)[:, None], 0)])
    sl = (ls.t_ns > t0c - 0.5e9) & (ls.t_ns < t1c + 1.5e9)
    p0 = np.median(pl_leg[ls.t_ns < t0c], 0)
    _, arm_l, rms_l = fit_lever_xy(pl_leg[sl], yl[sl])
    out["legs_base"] = {"net_cm": float(100 * np.hypot(*(np.median(pl_leg[ls.t_ns > t1c + 1.5e9], 0) - p0))),
                        "max_excursion_cm": float(100 * np.hypot(*(pl_leg[sl] - p0).T).max()),
                        "base_arm_ahead_left_of_turn_centre_cm": (100 * arm_l).round(1).tolist(), "fit_rms_cm": 100 * rms_l}
    uo = d[UO_TOPIC]
    su = (uo.t_ns > t0c - 0.5e9) & (uo.t_ns < t1c + 1.5e9)
    out["robot_odom_arm_cm"] = (100 * fit_lever_xy(uo.cols["position"][su], yaw_of(quat_rot(uo.cols["quat_wxyz"]))[su])[1]).round(1).tolist()
    return out


def metrics(t_ref, v_ref, t_x, v_x, win) -> dict:
    """x against the reference on the walk window (+-1 s): bias, RMSE, 1 s-mean RMSE, lag, ratio."""
    lo, hi = win
    m = (t_ref >= lo) & (t_ref <= hi) & np.isfinite(v_ref[:, 0])
    vi = np.stack([np.interp(t_ref[m], t_x, v_x[:, i]) for i in range(2)], 1)
    e = vi - v_ref[m, :2]
    edges = np.arange(lo, hi, 1.0)
    idx = np.digitize(t_ref[m], edges)
    e1 = np.array([e[idx == i].mean(0) for i in np.unique(idx)])
    ok = np.isfinite(v_ref[:, 0])
    rise, fall = ramp_lag(t_ref[ok], v_ref[ok, 0], t_x, v_x[:, 0], win)
    return {"bias_vx_vy": e.mean(0).round(4).tolist(), "rmse_vx_vy": np.sqrt((e ** 2).mean(0)).round(4).tolist(),
            "rmse_1s_vx_vy": np.sqrt((e1 ** 2).mean(0)).round(4).tolist(),
            "lag_rise_ms": round(1e3 * rise, 1), "lag_fall_ms": round(1e3 * fall, 1),
            "vx_ratio": float(vi[:, 0].mean() / v_ref[m, 0].mean())}


def ramp_lag(t_ref, v_ref, t_x, v_x, win, smooth_s=0.2):
    """Delay of x behind the reference at the start (rise) and stop (fall) of the walk (s):
    where 0.2 s-smoothed vx crosses half the reference's median walking speed."""
    grid = np.arange(win[0], win[1], STEP_S)
    n = max(1, int(round(smooth_s / STEP_S)))
    a, b = (boxcar(np.interp(grid, tt, vv), n) for tt, vv in ((t_ref, v_ref), (t_x, v_x)))
    mid = (grid > win[0] + 2) & (grid < win[1] - 2)
    lvl = 0.5 * np.median(a[mid])

    hold = int(round(0.5 / STEP_S))  # stay above for 0.5 s: ignores noise blips before / after

    def cross(y, first):
        ok = np.convolve(y > lvl, np.ones(hold), "valid") == hold  # ok[i]: y[i:i+hold] all above
        i = np.flatnonzero(ok)
        return grid[i[0]] if first else grid[i[-1] + hold - 1]
    return cross(b, True) - cross(a, True), cross(b, False) - cross(a, False)


def integrate_xy(t, v_body, yaw_t, yaw, win, lever=np.zeros(3)) -> float:
    """Straight-line displacement over win from base body velocity rotated by yaw (m).

    lever != 0: displacement of that body point instead of the base centre (adds the arm's
    rotation between the window ends; LEVER gives the lidar point, where the tape was read).
    """
    m = (t >= win[0]) & (t <= win[1])
    th = np.interp(t[m], yaw_t, yaw)
    vw = np.stack([np.cos(th) * v_body[m, 0] - np.sin(th) * v_body[m, 1],
                   np.sin(th) * v_body[m, 0] + np.cos(th) * v_body[m, 1]], 1)
    d = np.trapezoid(vw, t[m], axis=0)
    arm = lambda a: np.array([np.cos(a) * lever[0] - np.sin(a) * lever[1], np.sin(a) * lever[0] + np.cos(a) * lever[1]])
    return float(np.hypot(*(d + arm(th[-1]) - arm(th[0]))))


# Causal variants, gains picked on the five walks that do not count (w030_1, w030_2, w045_1,
# v030_1, v045_3) against the Point-LIO reference; lower kp only added lag there.
VARIANTS = {
    "pl_hold": dict(kp=1.0, ki=0.0, imu=False),        # last Point-LIO interval velocity
    "imu_pl": dict(kp=1.0, ki=0.2),                   # + /lowstate IMU propagation
    "sport_pl": dict(kp=1.0, ki=0.0, sport_drive=True),  # + /sportmodestate velocity changes
}


def walk_eval(d: dict, tape_m: float | None, variants: dict = VARIANTS) -> dict:
    ls, sp = d[LS_TOPIC], d[SP_TOPIC]
    t0 = ls.t_ns[0]
    tl = (ls.t_ns - t0) * 1e-9
    ts = (sp.t_ns - t0) * 1e-9
    vs = sp.cols["velocity"]
    tv, tavail, tstamp, pb, R = pl_base(d, t0)
    v_ref = reference_velocity(tstamp, pb, R)
    s, e, n = find_walk(ts, np.hypot(vs[:, 0], vs[:, 1]), 0.1, 0.5)
    win = (ts[s] - 1.0, ts[e - 1] + 1.0)
    yaw_imu = yaw_of(quat_rot(ls.cols["quaternion"]))
    pl_lidar = d[PL_TOPIC].cols["position"]

    def still_disp(p):  # as t11_v_check: 0.5 s still poses at the walk edges, receive clock
        return float(np.hypot(*(still_pose(tavail, p, ts[s], 0.5, True)[0]
                                - still_pose(tavail, p, ts[e - 1], 0.5, False)[0])[:2]))
    # 11 Dec rule (decisions-log 13:48): the counting walks' tape was read under the lidar
    out = {"walk_s": float(ts[e - 1] - ts[s]), "walks_in_bag": n, "tape_m": tape_m,
           "pointlio_lidar_disp_m": still_disp(pl_lidar), "pointlio_base_disp_m": still_disp(pb),
           "vs_ref": {"sportmodestate": metrics(tv, v_ref, ts, vs, win)},
           "disp_m": {"sportmodestate": integrate_xy(ts, vs, tl, yaw_imu, win)},
           "disp_lidar_m": {"sportmodestate": integrate_xy(ts, vs, tl, yaw_imu, win, LEVER)}}
    steps = np.arange(tl[0], tl[-1], STEP_S)
    for name, gk in variants.items():
        gk = dict(gk)
        drive = (ts, vs) if gk.pop("sport_drive", False) else None
        v = causal_velocity(steps, tl, ls.cols["accelerometer"], ls.cols["gyroscope"], ls.cols["quaternion"],
                            tavail, tv, tstamp, pb, R, drive=drive, **gk)
        out["vs_ref"][name] = metrics(tv, v_ref, steps, v, win)
        out["disp_m"][name] = integrate_xy(steps, v, tl, yaw_imu, win)
        out["disp_lidar_m"][name] = integrate_xy(steps, v, tl, yaw_imu, win, LEVER)
        if name == "pl_hold":
            v_hold = v
    # leg kinematics: independent source; also scored against the Point-LIO hold and Unitree
    vl, fl_rr = leg_velocity(ls.cols["q"], ls.cols["dq"], ls.cols["gyroscope"], ls.cols["quaternion"])
    v_leg = step_mean(steps, tl, vl)
    out["vs_ref"]["legs"] = metrics(tv, v_ref, steps, v_leg, win)
    out["disp_m"]["legs"] = integrate_xy(steps, v_leg, tl, yaw_imu, win)
    out["disp_lidar_m"]["legs"] = integrate_xy(steps, v_leg, tl, yaw_imu, win, LEVER)
    v_leg0 = step_mean(steps, tl, leg_velocity(ls.cols["q"], ls.cols["dq"], ls.cols["gyroscope"],
                                               ls.cols["quaternion"], roll=False)[0])
    out["vs_ref"]["legs_no_roll"] = metrics(tv, v_ref, steps, v_leg0, win)
    out["disp_lidar_m"]["legs_no_roll"] = integrate_xy(steps, v_leg0, tl, yaw_imu, win, LEVER)
    out["disp_m"]["legs_no_roll"] = integrate_xy(steps, v_leg0, tl, yaw_imu, win)
    out["legs_vs_pl_hold"] = metrics(steps, v_hold, steps, v_leg, win)
    out["legs_vs_sport"] = metrics(ts, vs, steps, v_leg, win)
    walking = (tl > ts[s] + 1) & (tl < ts[e - 1] - 1)
    ff = ls.cols["foot_force"][walking]  # contact rule vs the three working force sensors
    out["contact_agree_FR_FL_RR"] = [float(((ff[:, k] > np.median(ff[:, k])) == (fl_rr[walking] ^ (k == 0))).mean())
                                     for k in range(3)]
    return out


def read_sheet(path) -> dict[str, float]:
    """walk -> tape straight-line distance (m) for rows that count (read under the lidar)."""
    out = {}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            if r["counts"].strip() == "yes":
                out[r["walk"]] = float(np.hypot(float(r["forward_cm"]), float(r["sideways_left_cm"] or 0)) / 100)
    return out


def print_bag(b: str, rep: dict) -> None:
    for tp, c in rep["clocks"].items():
        if tp.startswith("/"):
            med = "      -" if c["median_ms"] is None else f"{c['median_ms']:+7.1f}"
            print(f"{b:8s} recv-{tp:26s} med {med} ms  p5/p95 {c['p5_ms']:+5.1f}/{c['p95_ms']:+5.1f}"
                  f"  drift {c['drift_ms_per_min']:+6.2f} ms/min over {c['dur_s']:.0f} s")
    if hc := rep["clocks"].get("header_clock"):
        for k in ("stamp_vs_tick", "recv_vs_tick", "recv_minus_stamp"):
            f = hc[k]
            print(f"{b:8s} {k:13s} slew {f['slew_ms_per_min']:+6.2f} ms/min ({f['slew_ppm']:+5.0f} ppm), rms {f['rms_ms']:.2f} ms,"
                  f" largest 1 s step {f['max_step_ms']:.1f} ms (tick {f['tick0']}-{f['tick1']})")
    for k, (lag, r) in rep["clocks"].get("motion_lag_vs_gyro_s_r", {}).items():
        print(f"{b:8s} motion lag behind gyro  {k:34s} {1e3 * lag:+6.0f} ms (r {r:.2f})")
    if "turn" in rep:
        t = rep["turn"]
        print(f"{b:8s} turn {t['turn_deg']:.0f} deg: lidar point moved {t['lidar_point']['net_cm']:.1f} cm "
              f"(max {t['lidar_point']['max_excursion_cm']:.1f}), base centre {t['base_tf_lever']['net_cm']:.1f} cm "
              f"(max {t['base_tf_lever']['max_excursion_cm']:.1f}), with the IMU lever {t['base_imu_lever']['net_cm']:.1f} cm "
              f"(max {t['base_imu_lever']['max_excursion_cm']:.1f}); fitted arm ahead/left {t['fitted_arm_ahead_left_cm']} cm")
        lb = t["legs_base"]
        print(f"{b:8s} legs: base centre moved {lb['net_cm']:.1f} cm (max {lb['max_excursion_cm']:.1f}); base is "
              f"{lb['base_arm_ahead_left_of_turn_centre_cm']} cm ahead/left of the turning centre (robot_odom {t['robot_odom_arm_cm']})")
    if "walk" in rep:
        w = rep["walk"]
        print(f"{b:8s} walk {w['walk_s']:.1f} s, tape (under lidar) {w['tape_m']:.3f} m, Point-LIO lidar point "
              f"{w['pointlio_lidar_disp_m']:.3f} m, base point {w['pointlio_base_disp_m']:.3f} m")
        print(f"{b:8s}   contact rule agrees with FR/FL/RR force sensors {np.round(w['contact_agree_FR_FL_RR'], 2).tolist()}")
        for k in ("legs_vs_pl_hold", "legs_vs_sport"):
            mt = w[k]
            print(f"{b:8s}   {k:15s}: rmse vx/vy {mt['rmse_vx_vy']} 1s {mt['rmse_1s_vx_vy']} bias {mt['bias_vx_vy']}"
                  f" lag rise/fall {mt['lag_rise_ms']:+.0f}/{mt['lag_fall_ms']:+.0f} ms vx ratio {mt['vx_ratio']:.3f}")
        for name, mt in w["vs_ref"].items():
            print(f"{b:8s}   {name:15s} vs PL ref: rmse vx/vy {mt['rmse_vx_vy']} 1s {mt['rmse_1s_vx_vy']} bias {mt['bias_vx_vy']}"
                  f" lag rise/fall {mt['lag_rise_ms']:+.0f}/{mt['lag_fall_ms']:+.0f} ms vx ratio {mt['vx_ratio']:.3f}"
                  f" | lidar-point disp {w['disp_lidar_m'][name]:.3f} m ({w['disp_lidar_m'][name] / w['tape_m']:.3f} of tape),"
                  f" base point {w['disp_m'][name]:.3f} m")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("bag_dir")
    ap.add_argument("--sheet", required=True, help="walk_sheet.csv (walk, forward_cm, sideways_left_cm, counts)")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    root = Path(a.bag_dir)
    tape = read_sheet(a.sheet)
    bags = sorted(p.name for p in root.iterdir() if (p / "metadata.yaml").exists())
    report = {}
    for b in bags:
        d = load(root / b)
        rep = {"clocks": clocks(d)}
        if b.startswith("turn_"):
            rep["turn"] = turn_check(d)
        if b in tape:
            rep["walk"] = walk_eval(d, tape[b])
        report[b] = rep
        print_bag(b, rep)
    fits = {k: [(b, r["clocks"]["header_clock"][k]) for b, r in report.items() if "header_clock" in r["clocks"]]
            for k in ("stamp_vs_tick", "recv_vs_tick")}
    session = {k: session_clock(v) for k, v in fits.items()}
    for k, rows in session.items():
        ref = min(f["offset_ms"] for _, f in fits[k]) if fits[k] else 0.0
        print(f"session {k}: offsets relative to {ref:.1f} ms")
        for (b, f) in sorted(fits[k], key=lambda x: x[1]["tick0"]):
            print(f"  {b:8s} {f['offset_ms'] - ref:+8.1f} -> {f['offset_end_ms'] - ref:+8.1f} ms")
        for r in rows:
            print(f"  gap {r['from']} -> {r['to']}: {r['gap_min']:.1f} min, change {r['change_ms']:+.1f} ms"
                  f" ({r['rate_ms_per_min']:+.1f} ms/min){'  STEP?' if r['step_in_gap'] else ''}")
    ts = {p.name: read_timesync(p) for p in sorted(root.glob("timesync_*.txt"))}
    for name, t in ts.items():
        print(f"{name}: " + "; ".join(f"{k} {v}" for k, v in t.items()))
    report["_session"] = {"clock_gaps": session, "timesync": ts}
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
