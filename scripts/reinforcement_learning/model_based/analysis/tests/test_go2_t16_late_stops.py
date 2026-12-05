"""T16 late-stop replay (5 Dec 2026): event reading on synthetic arrays (numpy only)."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import go2_t16_late_stops as ls  # noqa: E402


def test_reading_classes():
    n, E, K = 3, 5, 100
    norm = dict(state_mean=np.zeros(45), state_std=np.ones(45))
    rec = np.zeros((n, K, 45)); rec[..., 0] = 0.5; rec[..., 8] = -1.0
    pr = np.repeat(rec[:, None], E, 1).copy()
    P, Pf = np.full((n, E, K), 0.01), np.full((n, E, K), 0.01)
    # start 0, head 1: tilt drifts from step 60 to 30 deg, stops at step 80; recorded states never stop -> drift
    ang = np.radians(np.clip(np.arange(1, K + 1) - 60, 0, None) * 1.5)
    pr[0, 0, :, 6], pr[0, 0, :, 8] = np.sin(ang), -np.cos(ang)
    P[0, 0, 79:] = 0.9
    # start 1, head 4: no drift, stops at 70; forced replay stops at 72 -> stop_head
    P[1, 3, 69:] = 0.9; Pf[1, 3, 71:] = 0.9
    # start 2, head 1: no drift, stops at 90, forced never stops -> unclear
    P[2, 0, 89:] = 0.9
    s, ev = ls.analyse(P, Pf, pr, rec, norm, [0, 3], window=10)
    got = {(e["start"], e["head"]): e["class"] for e in ev}
    assert got == {(0, 1): "drift", (2, 1): "unclear", (1, 4): "stop_head"}
    assert s["classes"] == dict(stop_head=1, drift=1, unclear=1) and s["dominant"] == "mixed"
    assert s["rollout_survival_K"] == [1 / 3, 1.0, 1.0, 2 / 3, 1.0]
    assert s["forced_survival_K"][3] == 2 / 3 and s["forced_survival_K"][0] == 1.0
    e0 = next(e for e in ev if e["start"] == 0)
    assert e0["surviving_heads"] == [2, 3, 4, 5] and e0["pre_tilt_err"] > 5 and e0["pre_tilt_err_alive"] == 0.0
    assert e0["trace"]["steps"] == list(range(70, 81)) and len(e0["trace"]["tilt_pred"]) == 11
    assert s["horizons"]["51-100"]["g"]["stopped"] > 0 and s["horizons"]["1-10"]["g"]["stopped"] == 0
    assert ls.text(s, dict(wm_name="x.pt", wm_sha256="0" * 64, repro="yes", step1="0")).count("head ") >= 2


def test_dominance_and_edges():
    assert ls.classify(True, 0, 0) == "stop_head" and ls.classify(False, 6, 0) == "drift"
    assert ls.classify(False, 1, 0.5) == "drift" and ls.classify(False, 1, 0.1) == "unclear"
    stop = np.zeros((1, 2, 4), bool); stop[0, 1, 0] = True
    assert ls.first_stop(stop).tolist() == [[5, 1]]
    n, E, K = 3, 2, 10
    norm = dict(state_mean=np.zeros(45), state_std=np.ones(45))
    rec = np.zeros((n, K, 45)); rec[..., 8] = -1.0
    P, Pf = np.full((n, E, K), 0.9), np.full((n, E, K), 0.9)       # every copy stops at step 1, also on recorded states
    s, ev = ls.analyse(P, Pf, np.repeat(rec[:, None], E, 1), rec, norm, [0], window=5)
    assert s["dominant"] == "stop_head" and all(np.isnan(e["pre_tilt_err"]) for e in ev)


def test_pilot_read_per_head():
    import go2_t16_pilot_read as pr
    norm = dict(state_mean=np.zeros(45), state_std=np.ones(45))
    true = np.zeros((4, 45)); true[:, 8] = -1.0; true[:, 3] = 0.2
    pred = np.repeat(true[:, None], 2, 1).copy()
    pred[:, 1, 3] += 0.3; pred[:, 1, 5] += 0.4                        # head 2: |w| error 0.5, w_xy 0.3
    ang = np.radians(10); pred[:, 1, 6], pred[:, 1, 8] = np.sin(ang), -np.cos(ang)
    r = pr.per_head(pred, true, norm)
    assert r["omega_rmse"][0] == 0 and abs(r["omega_rmse"][1] - 0.5) < 1e-9 and abs(r["omega_xy_rmse"][1] - 0.3) < 1e-9
    assert r["tilt_rmse"][0] == 0 and abs(r["tilt_rmse"][1] - 10.0) < 1e-6
