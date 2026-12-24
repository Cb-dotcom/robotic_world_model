#!/usr/bin/env python3
"""How much does the world model turn the body upright at its first own steps? CPU, read only.

pull = tipping speed in the model minus the real one (deg/s) at own steps 1, 2 and 4; below 0 = the model turns the body upright.
Input: 32 recorded rows, then the model's own states with the recorded actions; each head alone, then the mean of the heads.
Tipping speed of a row = change of the tilt when gravity is turned for one step by the row's own rotation speed.
Starts, at most one per episode, so the 95 % intervals (2,000 resamples) are over whole episodes:
  recovery  first row with 8 to 14 deg and tipping over 30 deg/s that does not end in a fall (in an episode that falls: >= 70 rows
            before its end)
  fall      18 rows before the fall row
Unregistered reference (H24, recovery, step 1): START -11.9, s2 -0.2, 7101 -1.8, 7102 +0.5 deg/s.

Usage: go2_upright_pull.py --norm NPZ --model H24=wm.pt [--model ...] --walker "7101=a.npz,b.npz" --walker "START=<folder>/o1_env*.csv"
As a module: starts(episodes(source)), then pull(sd, norm, starts); print_table({walker: starts}, {model: (sd, norm)}).
"""
import argparse
import glob
import os
from pathlib import Path
import re
import sys

import numpy as np

H, LENGTH, DT, STEPS = 32, 16, 0.02, (1, 2, 4)                       # LENGTH: rows that must follow a start
LOW, HIGH, FAST, SAFE, BEFORE, MIN_ROWS = 8, 14, 30, 70, 18, 34


def tilt(s):
    s = np.asarray(s, np.float64)
    return np.degrees(np.arccos(np.clip(-s[..., 8] / np.linalg.norm(s[..., 6:9], axis=-1), -1, 1)))


def tipping(s):
    q = np.array(s, np.float64)
    q[..., 6:9] += np.cross(q[..., 6:9], q[..., 3:6]) * DT
    return (tilt(q) - tilt(s)) / DT


def episodes(source):
    """[(state, action, next state, ends in a fall)], raw units; source: comma list of recordings (.npz) or patterns of segment files (.csv)."""
    out = []
    for pattern in source.split(","):
        files = sorted(glob.glob(pattern))
        if not files:
            raise SystemExit(f"no file: {pattern}")
        for f in files:
            if re.search(r"(?<![a-z0-9])t15(?![0-9])|holdout|sealed|anymal", os.path.realpath(f).lower()):
                raise SystemExit(f"{f}: sealed or foreign; refused")
            if f.endswith(".csv"):                                   # rows: next state, the action that led to it, contacts, fall
                x = np.loadtxt(f, delimiter=",", dtype=np.float32, ndmin=2)
                out.append((x[:-1, :45], x[1:, 45:57], x[1:, :45], bool(x[-1, 65] > 0.5)))
                continue
            with np.load(f, allow_pickle=False) as z:
                S, A, N, done, fall = z["state"], z["action"], z["next_state"], z["done"], z["terminated"] & ~z["time_out"]
            for e in range(done.shape[1]):
                a = 0
                for b in [*np.flatnonzero(done[:, e]), len(done) - 1]:
                    if b >= a:
                        out.append((S[a:b + 1, e].copy(), A[a:b + 1, e].copy(), N[a:b + 1, e].copy(), bool(done[b, e] and fall[b, e])))
                    a = b + 1
    return [x for x in out if len(x[0]) >= MIN_ROWS]


def starts(eps):
    """{kind: (states [n, 32, 45], actions [n, 32 + 3, 12], real next states [n, 4, 45])}."""
    rows = dict(recovery=[], fall=[])
    for S, A, N, fall in eps:
        L = len(S)
        i = np.arange(H, L - (SAFE if fall else LENGTH + 1))
        t, v = tilt(S), tipping(S)
        ok = i[(t[i] >= LOW) & (t[i] <= HIGH) & (v[i] > FAST)]
        if len(ok):
            rows["recovery"].append((S, A, N, ok[0]))
        if fall and L >= H + BEFORE + 1:
            rows["fall"].append((S, A, N, L - 1 - BEFORE))
    K = max(STEPS)
    return {k: tuple(np.stack(x) for x in zip(*((S[i - H + 1:i + 1], A[i - H + 1:i + K], N[i:i + K]) for S, A, N, i in r)))
            for k, r in rows.items() if r}


def roll(sd, norm, S, A, steps):
    """The model's own states [heads, n, steps, 45], raw units: S [n, 32, 45] recorded, A [n, 32 + steps - 1, 12] recorded actions."""
    import torch
    scaled = lambda x, k: torch.from_numpy(((x - norm[f"{k}_mean"]) / norm[f"{k}_std"]).astype(np.float32))
    s, a, own = scaled(S, "state"), scaled(A, "action"), []
    with torch.no_grad():
        y0, h0 = sd.state_base.memory.rnn(torch.cat([s, a[:, :H]], -1))
        for head in sd.state_heads:
            y, h, x, rows = y0[:, -1], h0, s[:, -1:], []
            for k in range(steps):
                p = head(y, x)[0]
                rows.append(p.numpy() * norm["state_std"] + norm["state_mean"])
                if k + 1 < steps:
                    x = p[:, None]
                    y, h = sd.state_base.memory.rnn(torch.cat([x, a[:, H + k:H + k + 1]], -1), h)
                    y = y[:, -1]
            own.append(np.stack(rows, 1))
    return np.stack(own)


def pull(sd, norm, windows):
    """{kind: dict(n, real tipping at step 1, steps {step: (mean, low, high)})}, deg/s."""
    out = {}
    for kind, (S, A, N) in windows.items():
        real = tipping(N)
        d = tipping(roll(sd, norm, S, A, N.shape[1])).mean(0) - real
        b = d[np.random.default_rng(0).integers(0, len(d), (2000, len(d)))].mean(1)
        lo, hi = np.percentile(b, [2.5, 97.5], axis=0)
        out[kind] = dict(n=len(d), real=float(real[:, 0].mean()), steps={k: (float(d[:, k - 1].mean()), float(lo[k - 1]), float(hi[k - 1])) for k in STEPS})
    return out


def print_table(windows, models):
    """windows {walker: starts()}, models {name: (sd, norm)} -> {walker: {model: pull()}}, printed."""
    print("UPRIGHT PULL: tipping speed, model minus real, deg/s [95 %, whole episodes]; below 0 = the model turns the body upright")
    res = {w: {m: pull(sd, norm, x) for m, (sd, norm) in models.items()} for w, x in windows.items()}
    for kind in ("recovery", "fall"):
        for w, by in res.items():
            for m, r in by.items():
                print(f"  {kind:8s} {w:14s} {m:10s} " + ("no start" if kind not in r else f"n {r[kind]['n']:4d}, real {r[kind]['real']:4.0f} | " + " | ".join(
                    "step {} {:+.1f} [{:+.1f}, {:+.1f}]".format(k, *v) for k, v in r[kind]["steps"].items())))
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--norm", required=True)
    p.add_argument("--model", action="append", required=True, help="name=checkpoint")
    p.add_argument("--walker", action="append", required=True, help="name=recordings")
    a = p.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    here = Path(__file__).resolve().parent
    sys.path[:0] = [str(here), str(here.parent)]
    import torch
    import go2_g0_replay as rp
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 3)))
    models = {}
    for name, path in (x.split("=", 1) for x in a.model):
        sd, hist, norm, _ = rp.load_model(path, a.norm, "cpu")
        if hist != H:
            raise SystemExit(f"{path}: history {hist}")
        models[name] = sd, norm
    print_table({w: starts(episodes(src)) for w, src in (x.split("=", 1) for x in a.walker)}, models)


if __name__ == "__main__":
    main()
