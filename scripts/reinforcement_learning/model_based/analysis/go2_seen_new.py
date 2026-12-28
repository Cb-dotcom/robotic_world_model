#!/usr/bin/env python3
"""The row "falls after command changes the fit has seen, and after others" for a finished live pair (orders 17.70 B 6), beside the pinned reader of the live run. No vote. CPU only; same functions as go2_first_day_read.py.

  --root /mnt/UbuntuData/go2_sprint --h24 PT --norm NPZ --pairs 7601 7602 --out NEW.json
A pair counts only after its own reading (live_s<pair>/read.ok). "seen" = the last command change before a test fall is also the last one before a fall of that arm's own run.
Exit: 0 written, 1 an input is missing.
"""
import argparse
import json
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
FITS = dict(random="er", rule="ep", tilt="et", spread="es")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("--root", "--h24", "--norm", "--out"):
        p.add_argument(x, required=True)
    p.add_argument("--pairs", nargs="+", type=int, choices=(7601, 7602, 7603), required=True)
    a = p.parse_args(argv)
    import go2_first_day_read as r
    import go2_own_data_read as O
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2)))
    G, out = Path(a.root), {}
    if Path(a.out).exists():
        print(f"SEEN STOP: {a.out} exists")
        return 1
    for s in a.pairs:
        d, q = G / f"live_s{s}", G / f"night6_family_s{s}/fits"
        if not (d / "read.ok").is_file():
            print(f"SEEN STOP: pair {s} has no reading of its own yet")
            return 1
        M = dict(H24=Path(a.h24), control=q / f"e1_s{s}/stop/wm_stop.pt", **{n: d / f"fits/{f}_s{s}/stop/wm_stop.pt" for n, f in FITS.items()}, e5=q / f"e5_s{s}/stop/wm_stop.pt")
        tests = sorted((d / "rec").glob("test_*.npz"))
        for arm in FITS:
            V, share, n = r.seen_new(O, {k: M[k] for k in ("H24", "control", arm, "e5")}, a.norm, tests, d / f"rec/{arm}.npz")
            out[f"{s} {arm}"] = dict(kept_seen_new=V, seen_share=share, changes=n)
            print(f"{s} | falls of the arm {arm}: {n} command changes; {100 * share:.0f} % of the test falls after a seen one | " + " | ".join(f"{k} seen {v[0]:.2f}, new {v[1]:.2f}" for k, v in V.items()), flush=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
