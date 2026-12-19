# SPDX-License-Identifier: BSD-3-Clause
"""T11 (issue #11): rotation between Point-LIO's body frame and the /lowstate IMU frame. Off-robot, CPU.

tf_static says base -> radar has no rotation, and t11_base_velocity.py assumes it. This checks it:
1. Rates: Point-LIO body rate from consecutive poses vs the /lowstate gyro averaged over the same
   interval; per-axis slope and r. Descriptive only: at 15 Hz poses the gait roll / pitch rates are
   near Nyquist and r collapses at +-50 ms extra lag, so a rotation fitted to rates is not a frame estimate.
2. Tilt: roll / pitch of Point-LIO's orientation minus those of the /lowstate quaternion (median and
   5-95 % spread) per bag; pooled over the bags given, a least-squares split into a body-fixed mount
   tilt (constant in the body frame) and a Point-LIO world tilt (turns with heading). Pass the bags of
   one Point-LIO run only: a restart re-initializes its world frame.
3. Gravity: on still samples, angle between the /lowstate accelerometer and the gravity direction
   that the /lowstate quaternion predicts (accelerometer vs IMU attitude, same sensor).

Run: python t11_frame_rot.py BAG_DIR [BAG_DIR ...] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import go2_bag as g  # noqa: E402
from t11_base_velocity import LS_TOPIC, PL_TOPIC, pl_valid_time, quat_rot  # noqa: E402


def rotvec(R: np.ndarray) -> np.ndarray:
    """(n,3,3) rotations -> (n,3) rotation vectors (angle < pi)."""
    c = np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1, 1)
    ang = np.arccos(c)
    v = np.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], -1) / 2
    s = np.sin(ang)
    k = np.where(s > 1e-9, ang / np.where(s > 1e-9, s, 1), 1.0)
    return v * k[:, None]


def interval_mean(t_edges: np.ndarray, t: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Mean of x over each [t_edges[k], t_edges[k+1]] from the trapezoid integral (x sampled at t)."""
    ci = np.concatenate([np.zeros((1, x.shape[1])), np.cumsum((x[1:] + x[:-1]) / 2 * np.diff(t)[:, None], 0)])
    I = np.stack([np.interp(t_edges, t, ci[:, j]) for j in range(x.shape[1])], -1)
    return np.diff(I, axis=0) / np.diff(t_edges)[:, None]


def roll_pitch(R: np.ndarray) -> np.ndarray:
    return np.stack([np.arctan2(R[:, 2, 1], R[:, 2, 2]), -np.arcsin(np.clip(R[:, 2, 0], -1, 1))], -1)


def rate_fit(t_pl, R_pl, t_imu, gyro, min_rate=0.05) -> dict:
    """Point-LIO body rates vs mean gyro over the same pose intervals."""
    ok = np.r_[True, np.diff(t_pl) > 1e-4]
    t_pl, R_pl = t_pl[ok], R_pl[ok]
    in_imu = (t_pl >= t_imu[0]) & (t_pl <= t_imu[-1])
    t_pl, R_pl = t_pl[in_imu], R_pl[in_imu]
    dt = np.diff(t_pl)
    w_pl = rotvec(np.einsum("nji,njk->nik", R_pl[:-1], R_pl[1:])) / dt[:, None]
    w_imu = interval_mean(t_pl, t_imu, gyro)
    m = (np.linalg.norm(w_imu, axis=1) > min_rate) & (dt < 0.25)  # moving, no pose gap
    if m.sum() < 20:
        return {"n": int(m.sum())}
    slope = [float(np.dot(w_imu[m, j], w_pl[m, j]) / np.dot(w_imu[m, j], w_imu[m, j])) for j in range(3)]
    r = [float(np.corrcoef(w_imu[m, j], w_pl[m, j])[0, 1]) for j in range(3)]
    return {"n": int(m.sum()), "slope_xyz": slope, "r_xyz": r,
            "rms_rate_rad_s": [float(np.sqrt((w_imu[m, j] ** 2).mean())) for j in range(3)]}


def tilt_diff(t_pl, R_pl, t_imu, q_imu) -> dict:
    in_imu = (t_pl >= t_imu[0]) & (t_pl <= t_imu[-1])
    q = np.stack([np.interp(t_pl[in_imu], t_imu, q_imu[:, j]) for j in range(4)], -1)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    d = np.degrees(roll_pitch(R_pl[in_imu]) - roll_pitch(quat_rot(q)))
    med = np.median(d, 0)
    psi = np.arctan2(R_pl[in_imu, 1, 0], R_pl[in_imu, 0, 0])  # Point-LIO heading
    return {"roll_pitch_median_deg": med.tolist(), "roll_pitch_p5_deg": (np.percentile(d, 5, 0) - med).tolist(),
            "roll_pitch_p95_deg": (np.percentile(d, 95, 0) - med).tolist(), "n": int(in_imu.sum()),
            "_psi": psi, "_d_deg": d}


def tilt_split(psi: np.ndarray, d_deg: np.ndarray) -> dict:
    """d = mount + Rz(psi)^T world (small angles): roll = m_r + c tx + s ty, pitch = m_p - s tx + c ty."""
    c, s = np.cos(psi), np.sin(psi)
    one, zero = np.ones_like(c), np.zeros_like(c)
    A = np.vstack([np.stack([one, zero, c, s], -1), np.stack([zero, one, -s, c], -1)])
    y = np.r_[d_deg[:, 0], d_deg[:, 1]]
    x, *_ = np.linalg.lstsq(A, y, rcond=None)
    span = float(np.degrees(np.ptp(np.unwrap(np.sort(psi))))) if len(psi) else 0.0
    return {"mount_roll_pitch_deg": x[:2].tolist(), "world_tilt_xy_deg": x[2:].tolist(),
            "world_tilt_deg": float(np.hypot(*x[2:])), "rms_resid_deg": float(np.sqrt(np.mean((y - A @ x) ** 2))),
            "heading_span_deg": span, "n": int(len(psi))}


def gravity_check(gyro, acc, q_imu, still_rate=0.02) -> dict:
    still = np.linalg.norm(gyro, axis=1) < still_rate
    if still.sum() < 100:
        return {"n_still": int(still.sum())}
    g_body = quat_rot(q_imu[still])[:, 2, :]  # world z in body coordinates
    a = acc[still] / np.linalg.norm(acc[still], axis=1, keepdims=True)
    ang = np.degrees(np.arccos(np.clip((a * g_body).sum(1), -1, 1)))
    return {"n_still": int(still.sum()), "angle_median_deg": float(np.median(ang)),
            "angle_p95_deg": float(np.percentile(ang, 95)), "acc_norm_median": float(np.median(np.linalg.norm(acc[still], axis=1)))}


def check_bag(bag: Path) -> dict:
    info = g.topic_info(bag)
    if info.get(PL_TOPIC, (None, 0))[1] == 0 or info.get(LS_TOPIC, (None, 0))[1] == 0:
        return {"skipped": "no Point-LIO or /lowstate"}
    ls, pl = g.read_topic(bag, LS_TOPIC), g.read_topic(bag, PL_TOPIC)
    t0 = int(ls.t_ns[0])
    t_imu = (ls.t_ns - t0) * 1e-9
    t_pl = pl_valid_time(pl.t_ns, pl.cols["stamp_ns"], t0)
    R_pl = quat_rot(pl.cols["quat_wxyz"])
    gyro, acc, q = ls.cols["gyroscope"], ls.cols["accelerometer"], ls.cols["quaternion"]
    return {"rates": rate_fit(t_pl, R_pl, t_imu, gyro), "tilt": tilt_diff(t_pl, R_pl, t_imu, q),
            "gravity": gravity_check(gyro, acc, q)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("bags", nargs="+", help="bag directories, or a folder of bags")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    bags = []
    for p in map(Path, a.bags):
        bags += [p] if (p / "metadata.yaml").exists() else sorted(q for q in p.iterdir() if (q / "metadata.yaml").exists())
    rep = {}
    for b in bags:
        r = rep[b.name] = check_bag(b)
        if "skipped" in r:
            print(f"{b.name:8s} skipped: {r['skipped']}")
            continue
        w, t, gr = r["rates"], r["tilt"], r["gravity"]
        if "slope_xyz" in w:
            print(f"{b.name:8s} rates n {w['n']:4d}: slope xyz {np.round(w['slope_xyz'], 3).tolist()} r {np.round(w['r_xyz'], 3).tolist()}"
                  f" rms gyro {np.round(w['rms_rate_rad_s'], 3).tolist()} rad/s")
        else:
            print(f"{b.name:8s} rates: too few moving intervals ({w['n']})")
        print(f"{b.name:8s} tilt PL - IMU roll/pitch median {np.round(t['roll_pitch_median_deg'], 2).tolist()} deg,"
              f" p5 {np.round(t['roll_pitch_p5_deg'], 2).tolist()} p95 {np.round(t['roll_pitch_p95_deg'], 2).tolist()}")
        if "angle_median_deg" in gr:
            print(f"{b.name:8s} gravity: acc vs quaternion {gr['angle_median_deg']:.2f} deg median, p95 {gr['angle_p95_deg']:.2f},"
                  f" |acc| {gr['acc_norm_median']:.3f} on {gr['n_still']} still samples")
        else:
            print(f"{b.name:8s} gravity: too few still samples ({gr['n_still']})")
    pool = [r["tilt"] for r in rep.values() if "tilt" in r]
    if pool:
        sp = rep["_pooled_tilt_split"] = tilt_split(np.concatenate([t["_psi"] for t in pool]),
                                                    np.concatenate([t["_d_deg"] for t in pool]))
        print(f"pooled ({len(pool)} bags, heading span {sp['heading_span_deg']:.0f} deg): mount roll/pitch"
              f" {np.round(sp['mount_roll_pitch_deg'], 2).tolist()} deg, Point-LIO world tilt {sp['world_tilt_deg']:.2f} deg"
              f" (x/y {np.round(sp['world_tilt_xy_deg'], 2).tolist()}), residual rms {sp['rms_resid_deg']:.2f} deg")
    for r in pool:
        r.pop("_psi"), r.pop("_d_deg")
    if a.json:
        Path(a.json).write_text(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
