# SPDX-License-Identifier: BSD-3-Clause
"""t11_frame_rot.py on synthetic data with a known Point-LIO-to-IMU rotation."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import t11_frame_rot as fr  # noqa: E402


def _expm(w):
    th = np.linalg.norm(w)
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    if th < 1e-12:
        return np.eye(3) + K
    return np.eye(3) + np.sin(th) / th * K + (1 - np.cos(th)) / th ** 2 * K @ K


def _imu(n=30000, dt=0.002, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) * dt
    f = [0.7, 1.9, 0.3]  # roll, pitch, yaw rate frequencies (Hz)
    gyro = np.stack([0.4 * np.sin(2 * np.pi * f[0] * t), 0.3 * np.cos(2 * np.pi * f[1] * t),
                     0.8 * np.sin(2 * np.pi * f[2] * t + 1)], -1) + 0.01 * rng.standard_normal((n, 3))
    R = np.empty((n, 3, 3))
    R[0] = np.eye(3)
    for k in range(1, n):
        R[k] = R[k - 1] @ _expm(gyro[k - 1] * dt)
    return t, gyro, R


def test_rate_fit_identity_frames():
    t, gyro, R_imu = _imu()
    idx = np.arange(0, len(t), 50)  # 10 Hz poses
    out = fr.rate_fit(t[idx], R_imu[idx], t, gyro)
    assert all(abs(s - 1) < 0.05 for s in out["slope_xyz"]), out
    assert all(r > 0.95 for r in out["r_xyz"]), out


def test_tilt_split_separates_mount_and_world_tilt():
    psi = np.linspace(-np.pi, np.pi, 400, endpoint=False)
    Rz = np.stack([_expm([0, 0, p]) for p in psi])
    M = _expm(np.radians([1.0, -2.0, 0.0]))  # mount tilt, fixed in the body
    T = _expm(np.radians([0.0, 3.0, 0.0]))  # Point-LIO world tilted about its y axis
    R_pl = np.einsum("ij,njk,kl->nil", T, Rz, M)
    d = np.degrees(fr.roll_pitch(R_pl) - fr.roll_pitch(Rz))
    sp = fr.tilt_split(psi, d)
    assert np.allclose(sp["mount_roll_pitch_deg"], [1.0, -2.0], atol=0.1), sp
    assert np.allclose(sp["world_tilt_xy_deg"], [0.0, 3.0], atol=0.1), sp


def test_identity_tilt_and_gravity():
    t, gyro, R_imu = _imu(n=5000)
    idx = np.arange(0, len(t), 50)
    q = np.array([_wxyz(r) for r in R_imu])
    tilt = fr.tilt_diff(t[idx], R_imu[idx], t, q)
    assert max(abs(x) for x in tilt["roll_pitch_median_deg"]) < 0.05
    acc = np.einsum("nji,j->ni", R_imu, [0, 0, 9.81])  # gravity reaction in body coordinates
    grav = fr.gravity_check(np.zeros_like(gyro), acc, q)
    assert grav["angle_median_deg"] < 0.01


def _wxyz(R):
    w = np.sqrt(max(1e-12, 1 + np.trace(R))) / 2
    return np.array([w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)])
