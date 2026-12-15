#!/usr/bin/env python3
"""T28 (#23) draw readout of one refit, by source and friction, startup draws included. CPU, read only; writes --out.

The refit (go2_t16_horizon_pilot.py at d05fa29, no --event-weight: the uniform T16 / T23 draw) takes every index (startup
or standard, the startup shape, the minibatch rows, the per-head bootstrap) from one CPU torch.Generator seeded with
--seed, and records the sha256 of the whole stream (draws_sha256) and its totals. This tool rebuilds the draw's inputs
from the same pool on CPU (standard windows, startup groups, event mask), calls the fitter's own draw() with the recorded
seed and settings, hashes the stream as the fit loop does, and refuses unless the stream sha256 and the totals
(standard_draws, event_draws, startup_minibatches) and the inputs (standard_windows, startup_windows, startup_p,
event_mask_sha256, startup.json) equal the fit's record (the approach of approvals/t25_draws.py).
Reported per source tag (segment-name prefix) with its recording's friction: fit-eligible standard windows and the
standard draws; startup windows and startup draws (rows drawn in startup minibatches), and totals per friction.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
for p in (str(HERE.parent), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)


class Bad(Exception):
    pass


def need(ok, text):
    if not ok:
        raise Bad(text)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def friction_of(path):
    with np.load(path, allow_pickle=False) as z:
        m = json.loads(str(z["metadata"]))
    return float((m.get("friction_shift") or {}).get("factor") or 1.0)


def tag_of(name):
    return name.split("_env")[0]


def replay(pool, pilot, hp, heads):
    """pool: prepared data folder (segments/, startup.json, manifest.json); pilot: the fit's <wm.pt>.pilot.json dict."""
    import torch
    F, pool, p = hp.F, Path(pool), pilot
    need(p.get("event_weight") is None, "T28 refits use the uniform draw (no --event-weight)")
    need(p["startup_segments_sha256"] == sha(pool / "startup.json"), "startup.json is not the fit's")
    man = json.loads((pool / "manifest.json").read_text())
    friction = {t: friction_of(s["path"]) for t, s in man["sources"].items()}
    H, efc, fc, sfc = p["history"], p["eligible_forecast"], p["forecast"], p["startup_forecast"]
    z, o = (lambda d: torch.zeros(1, 1, d)), (lambda d: torch.ones(1, 1, d))
    names = json.loads((pool / "startup.json").read_text())["segments"]
    with contextlib.redirect_stdout(io.StringIO()):
        segs = F.read_segments(pool / "segments", 45, 12, 0, 8, 1)[0]
        elig = F.build_segment_windows(segs, 45, 12, 8, 1, H, efc, "cpu", z(45), o(45), z(12), o(12),
                                       normalize=False, lazy=True, skip_short=[])
        groups = F.build_startup_groups(segs, names, 45, 12, H, sfc, "cpu", z(45), o(45), z(12), o(12), normalize=False)
    starts = elig.starts.numpy()
    sizes = torch.tensor([groups[k].shape[0] for k in groups], dtype=torch.float)
    S, Nw = int(sizes.sum().item()), len(starts)
    ev, rows = hp.event_rows(segs, H + efc)
    mask = hp.event_mask(starts, ev, rows, H, fc, p["event_span"])
    got = dict(standard_windows=Nw, startup_windows=S, startup_p=S / (S + Nw),
               event_mask_sha256=hashlib.sha256(np.packbits(mask).tobytes()).hexdigest())
    for k, v in got.items():
        need(p[k] == v, f"{k}: the fit recorded {p.get(k)}, the pool gives {v}")
    # source of every standard window (the fitter's flat-row order: segments with a window, in manifest order)
    offs, tags, off, member = [], [], 0, {}
    for name, steps, data, _ in segs:
        if steps >= H + efc:
            offs.append(off)
            tags.append(tag_of(name))
            off += steps
    need(off == rows, "row offsets differ from the fitter's")
    std_src = np.array(tags)[np.searchsorted(np.array(offs), starts, side="right") - 1] if Nw else np.array([], str)
    # source of every startup window: build_startup_groups' order (segment order, h ascending, grouped by shape)
    nameset = set(names)
    for name, _, data, _ in segs:
        if name in nameset:
            n = int(data.shape[0])
            for h in range(1, min(H - 1, n - 1) + 1):
                member.setdefault((h, min(sfc, n - h)), []).append(tag_of(name))
    need(list(groups) == sorted(member) and all(len(member[k]) == groups[k].shape[0] for k in groups),
         "startup groups differ from the fitter's")
    st_src = [np.array(member[k]) for k in groups]
    gen = torch.Generator().manual_seed(p["seed"])
    h = hashlib.sha256()
    count, st_count = np.zeros(Nw, np.int64), [np.zeros(len(x), np.int64) for x in st_src]
    n_mb, n_startup = p["iterations"] * p["num_mini_batches"], 0
    for _ in range(n_mb):
        g, ids, boot = hp.draw(gen, sizes, got["startup_p"], Nw, p["mini_batch_size"], heads)
        for t in (torch.tensor([-1 if g is None else g]), ids, *boot):
            h.update(t.numpy().tobytes())
        if g is None:
            count += np.bincount(ids.numpy(), minlength=Nw)
        else:
            st_count[g] += np.bincount(ids.numpy(), minlength=len(st_src[g]))
            n_startup += 1
    for k, v in (("draws_sha256", h.hexdigest()), ("standard_draws", int(count.sum())),
                 ("event_draws", int(count[mask].sum())), ("startup_minibatches", n_startup)):
        need(p[k] == v, f"replay does not reproduce the fit: {k} recorded {p.get(k)}, replayed {v}")
    st_all, st_cnt = (np.concatenate(x) if x else np.array([]) for x in (st_src, st_count))
    by = {}
    for t in man["sources"]:
        sel, ss = std_src == t, st_all == t
        by[t] = dict(friction=friction[t], standard_windows=int(sel.sum()), standard_draws=int(count[sel].sum()),
                     startup_windows=int(ss.sum()), startup_draws=int(st_cnt[ss].sum()))
    fr = {}
    for t, x in by.items():
        k = "nominal" if x["friction"] == 1.0 else f"x{x['friction']:g}"
        f = fr.setdefault(k, dict(standard_windows=0, standard_draws=0, startup_windows=0, startup_draws=0))
        for c in f:
            f[c] += x[c]
    return dict(seed=p["seed"], minibatches=n_mb, startup_minibatches=n_startup, startup_p=got["startup_p"],
                standard_windows=Nw, startup_windows=S, standard_draws=int(count.sum()), startup_draws=int(st_cnt.sum()),
                draws_sha256=p["draws_sha256"], reproduced=True, by_source=by, by_friction=fr)


def text(r):
    tot = r["standard_draws"] + r["startup_draws"]
    L = [f"T28 draws (replayed; stream sha256 {r['draws_sha256'][:12]} and totals equal the fit's record): {r['minibatches']} "
         f"minibatches, startup {r['startup_minibatches']} (p {r['startup_p']:.4f}); pool {r['pool']}"]
    for t, x in list(r["by_source"].items()) + [(f"[{k}]", x) for k, x in r["by_friction"].items()]:
        L.append(f"  {t:12s} {x.get('friction', '')!s:5s} standard windows {x['standard_windows']:9d} draws {x['standard_draws']:10d}; "
                 f"startup windows {x['startup_windows']:7d} draws {x['startup_draws']:9d}; "
                 f"{(x['standard_draws'] + x['startup_draws']) / max(tot, 1):.4f} of all rows drawn")
    return "\n".join(L) + "\n"


def main(argv=None):
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument("--pool", required=True, type=Path)
    pa.add_argument("--pilot", required=True, type=Path, help="<wm.pt>.pilot.json of the refit")
    pa.add_argument("--out", required=True, type=Path, help="new folder")
    a = pa.parse_args(argv)
    try:
        need(not a.out.exists(), f"{a.out} exists")
        import go2_t16_horizon_pilot as hp
        need(hasattr(hp, "event_mask"), "go2_t16_horizon_pilot.py is not the d05fa29 fitter")
        p = json.loads(a.pilot.read_text())
        need(p["script_sha256"] == sha(hp.__file__), "fitted with another go2_t16_horizon_pilot.py")
        r = replay(a.pool, p, hp, hp.F.Go2FlatConfig().model_architecture_config.ensemble_size)
        r.update(pool=str(a.pool), pilot=str(a.pilot), pilot_sha256=sha(a.pilot), tool_sha256=sha(__file__))
        a.out.mkdir(parents=True)
        (a.out / "draws.json").write_text(json.dumps(r, indent=1))
        (a.out / "draws.txt").write_text(text(r))
        print(text(r), end="")
    except (Bad, OSError, KeyError, ValueError, RuntimeError) as e:
        print(f"T28 DRAWS: FAIL: {type(e).__name__}: {e}")
        return 1
    print("T28 DRAWS: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
