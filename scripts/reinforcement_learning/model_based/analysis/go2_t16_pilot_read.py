#!/usr/bin/env python3
"""T16 dynamics pilot read (#16, 5 Dec 2026). Read-only, CPU; trains nothing.

Per head, on the qualifier's starts (round-0 withheld nominal s2 episodes, warm start with 32 recorded steps, recorded
actions, starts every 50 rows, K 100): angular-velocity RMSE (|w| over 3 components and |w_xy|, rad/s) and tilt RMSE
(deg) at rollout steps 25, 50 and 100, over ALL starts, including copies whose head stopped earlier (the rollout keeps
running after a stop, as in the qualifier), plus survival to 100. The same numbers for each model given, so the T16
starting point and both pilot arms are read on identical starts. The qualification itself (Q1-Q3, all five heads,
95 % survival) and the startup check are run separately with the unchanged scripts.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
MB = HERE.parent
for p in (str(HERE), str(MB)):
    if p not in sys.path:
        sys.path.insert(0, p)

from go2_t16_late_stops import tilt_deg  # noqa: E402

STEPS = (25, 50, 100)


def per_head(pred_norm, true_raw, norm):
    """pred_norm [n, E, 45] normalized predictions at one step; true_raw [n, 45] -> per-head RMSEs (lists of E)."""
    pred = pred_norm * norm["state_std"] + norm["state_mean"]
    t = true_raw[:, None, :]
    w = np.sqrt(np.mean(np.sum((pred[..., 3:6] - t[..., 3:6]) ** 2, -1), 0))
    wxy = np.sqrt(np.mean(np.sum((pred[..., 3:5] - t[..., 3:5]) ** 2, -1), 0))
    tilt = np.sqrt(np.mean((tilt_deg(pred[..., 6:9]) - tilt_deg(t[..., 6:9])) ** 2, 0))
    return dict(omega_rmse=[float(x) for x in w], omega_xy_rmse=[float(x) for x in wxy], tilt_rmse=[float(x) for x in tilt])


def text(tag, r):
    L = [f"{tag}: model {r['wm_sha256'][:12]}, {r['starts']} starts; survival to 100 per head "
         + ", ".join(f"{x:.3f}" for x in r["survival_100"]) + f" (mean {np.mean(r['survival_100']):.4f})"]
    for s in STEPS:
        d = r["steps"][str(s)]
        L.append(f"  step {s:>3}: |w| RMSE " + ", ".join(f"{x:.3f}" for x in d["omega_rmse"])
                 + " rad/s; tilt RMSE " + ", ".join(f"{x:.2f}" for x in d["tilt_rmse"]) + " deg")
    return "\n".join(L)


def read(wm, norm_path, round0, r0_withheld, K=100, start_every=50, device="cpu"):
    import torch
    import go2_g0_replay as rp
    from go2_d2_qualify import load
    from pre_reset_transitions import sha256
    torch.set_num_threads(8)
    sd, H, norm, _ = rp.load_model(wm, norm_path, device)
    tr0, _ = load(round0)
    held = rp.heldout(tr0, r0_withheld, 0.1, 101)
    walk = [rp.Episode(tr0, h, norm) for h in held if h["kind"] != "fall"]
    starts = [(i, j) for i, ep in enumerate(walk) for j in range(H, ep.L - K + 1, start_every)]
    P, _, kept = rp.rollouts(sd, walk, starts, K, H, "warm", device, keep=STEPS)
    raw = [ep.S * norm["state_std"] + norm["state_mean"] for ep in walk]
    steps = {str(s): per_head(kept[s], np.stack([raw[i][j + s - 1] for i, j in starts]), norm) for s in STEPS}
    return dict(wm=str(wm), wm_sha256=sha256(wm), starts=len(starts), episodes=len(walk),
                survival_100=rp.survival(P > 0.5, (K,))[str(K)], steps=steps)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--wm", nargs="+", required=True, metavar="TAG=PATH")
    p.add_argument("--norm", type=Path, required=True)
    p.add_argument("--round0", type=Path, required=True)
    p.add_argument("--r0-withheld", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    t0, res, lines = time.time(), {}, ["T16 dynamics pilot read (per head, same starts; heads 1-5)"]
    for item in a.wm:
        tag, path = item.split("=", 1)
        res[tag] = read(Path(path), a.norm, a.round0, a.r0_withheld, device=a.device)
        lines.append(text(tag, res[tag]))
    (a.out / "pilot_read.json").write_text(json.dumps(dict(models=res, wall_s=time.time() - t0), indent=1))
    (a.out / "pilot_read.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
