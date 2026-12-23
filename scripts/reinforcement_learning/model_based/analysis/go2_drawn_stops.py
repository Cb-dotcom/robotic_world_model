#!/usr/bin/env python3
"""Imagined stops counted in two ways: above 50 % (as our imagination does it) and drawn from the probability. CPU, read only.

Print both for EVERY model that is compared, never the drawn count for 3a alone: it would then differ in two things.
Call it where a scorer now writes `P > 0.5`, with P = stop probabilities [..., steps]:
  above = P > 0.5;  chance = drawn(P)          then .any(-1) on both
Places (23 Dec 2026): go2_copy_falls.py replay (keys "missed", "missed_rec"), go2_g0_replay.py rollouts and episode_context,
go2_stop_retrain.py score. The E5/E8 scorers (go2_sprint_score.py, go2_fall_sets.py) count simulator falls only: no call there.

THIRD COLUMN, weight removed: the stop layers are trained with a positive weight w (1, 10, 30 or 100, in the checkpoint). That
multiplies the odds of the prediction by about w, so a stop drawn from the raw output comes up to w times too often.
unweight() divides the odds by w. Without this column a drawn count compares the weights w, not the models.
How to read a spread label (3a, 1/64 per row): a perfect model gives 1.0 expected stops per fall, but a drawn stop in only
1 - (1 - 1/64)^64 = 63 % of the falls, 16 % within the last 11 rows, and nothing above 50 %. So do not hold it to the limits
of the 50 % rule.

Usage: go2_drawn_stops.py --wm MODEL [MODEL ...] --norm go2_norm.npz --recording PROBE.npz [--seed 0]
Every number is a mean over (episode, head) pairs, with recorded states and memory from the episode start.
The seed is fixed, so two models get the same random numbers on the same recording.
Open point: the calibration recording also chose w; a claim needs another recording.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
for p in (str(HERE), str(HERE.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

SEED, LAST, SPREAD = 0, 11, 64


def drawn(P, seed=SEED):
    """Bool like P: a stop drawn on each step with its probability (NaN = no stop)."""
    return np.random.default_rng(seed).random(np.shape(P)) < P


def unweight(P, w):
    """Probability without the positive weight w of the training loss."""
    return P / (P + w * (1 - P))


def count(episodes, w=1.0, seed=SEED):
    """episodes: [(kind, P [heads, rows])], kind "fall" or "time_out". {way: shares of pairs with a stop, stops per fall}."""
    out = {}
    for way, use in (("above 50 %", None), ("drawn", 1.0), ("drawn, weight removed", w)):
        rng, fall, calm = np.random.default_rng(seed), [], []
        for kind, P in episodes:
            Q = P if use is None else unweight(P, use)
            stop = P > 0.5 if use is None else drawn(Q, rng)
            if kind == "fall":
                expected = (stop if use is None else Q)[:, -SPREAD:].sum(1)
                fall.append([stop[:, -LAST:].any(1), stop[:, -SPREAD:].any(1), stop[:, :-SPREAD].any(1), expected])
            else:
                calm.append(stop.any(1))
        f = np.mean(fall, axis=(0, 2)) if fall else np.full(4, np.nan)
        out[way] = dict(last_11=float(f[0]), last_64=float(f[1]), earlier=float(f[2]), stops_per_fall=float(f[3]),
                        false_stop=float(np.mean(calm)) if calm else float("nan"))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--wm", type=Path, nargs="+", required=True)
    p.add_argument("--norm", type=Path, required=True)
    p.add_argument("--recording", type=Path, required=True)
    p.add_argument("--seed", type=int, default=SEED)
    a = p.parse_args(argv)
    for path in (*a.wm, a.norm, a.recording):
        if re.search(r"t15(?![0-9])|holdout|sealed|anymal", str(path.resolve()).lower()):
            raise SystemExit(f"{path}: sealed or foreign path; refused")
    import torch
    import go2_g0_replay as rp
    from go2_d2_qualify import probe_episodes
    with np.load(a.recording, allow_pickle=False) as z:
        trace = {k: z[k] for k in z.files if k != "metadata"}
    for wm in a.wm:
        sd, _, norm, _ = rp.load_model(wm, a.norm, "cpu")
        prov = torch.load(wm, map_location="cpu", weights_only=False).get("provenance", {})
        w = prov.get("stop_retrain_pos_weight")
        eps = [(ep.kind, rp.episode_context(sd, ep, "cpu")[0][:, 1:]) for ep in probe_episodes(trace, norm) if ep.L >= 2]
        falls = sum(k == "fall" for k, _ in eps)
        print(f"STOPS {wm}: {falls} falls, {len(eps) - falls} surviving episodes; weight w {'not recorded, 1 used' if w is None else f'{w:g}'}, "
              f"label spread over {prov.get('stop_retrain_label_lookahead', 1)} row(s), seed {a.seed}")
        for way, r in count(eps, 1.0 if w is None else w, a.seed).items():
            print(f"  {way:22s} falls with a stop in the last 11 rows {r['last_11']:.3f}, last 64 {r['last_64']:.3f}, earlier "
                  f"{r['earlier']:.3f}; expected stops per fall (last 64) {r['stops_per_fall']:.2f}; surviving with a stop {r['false_stop']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
