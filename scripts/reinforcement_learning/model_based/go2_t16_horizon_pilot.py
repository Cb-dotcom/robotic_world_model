#!/usr/bin/env python3
"""T16 dynamics pilot (#16, 5 Dec 2026): short paired continuation of the T16 model, 8- vs 24-step training horizon.

Why: the late-stop replay (5 Dec) found every late Q1c stop of T16 is drift of the predicted motion (angular velocity
and orientation first), never the stop branch firing on recorded walking. The fitter trains the state heads on
autoregressive forecasts of `--forecast` steps after 32 recorded steps; T16 used 8. This pilot asks whether a
24-step training horizon reduces long-rollout drift, everything else equal.

Paired design (both arms identical except the forecast length of the standard windows):
  * init: the same T16 checkpoint (after its stop-layer retrain), loaded strictly;
  * the whole stop-prediction branch (auxiliary_base GRU trunk + auxiliary heads: termination, contact) is FROZEN:
    no gradient, not in the optimizer, not run during training; the script verifies it is bit-identical at the end;
  * standard windows: the start rows eligible for a 32 + `--eligible-forecast` window (no termination before its
    last target row), in both arms; each arm then reads `--forecast` rows after the history from the same starts.
    The flat rows and start indices are hashed (starts_sha256) so the launcher can require equality across arms;
  * startup windows: built once with `--startup-forecast` (8) in both arms, so the startup examples are identical;
  * every random index (startup-or-standard, startup shape, minibatch rows, the per-head bootstrap resample) comes
    from one CPU generator seeded with `--seed`; the stream is hashed (draws_sha256) and must match across arms;
  * same normalizer (checked against the checkpoint), optimizer (Adam), lr, gradient clip, iterations x minibatches
    x batch size. Each head's state loss starts from zero trunk memory (the B3 reset of fit_reset_per_head.py).
The arms differ in compute per update (24 vs 8 autoregressive steps); s/it is logged and saved for the timing.
Writes the checkpoint (same format as the fitter, readable by the qualifier) and <output>.pilot.json.

T25 (#23, 10 Dec 2026): --event-weight K draws the standard windows with weight K for EVENT windows and 1 otherwise
(the startup draw, the bootstrap and everything else unchanged). Without it the sampler is the one above, unchanged.
Event windows, from the raw rows of each segment (one episode per segment), fixed before any T25 fit:
  fall      the segment's last row is a real termination (row T = the fall row)
  recovery  T24's: in a segment that does not fall, the first row R >= 50 with tilt >= 20 deg whose 50 rows before are
            all < 20 deg, with >= 25 rows after R (tilt from projected gravity, go2_d2_qualify.tilt_deg)
  a standard window is an event window if its forecast rows [e - forecast + 1, e] (e = its last target row) meet the
  --event-span rows ending at the event row: [T - span + 1, T] or [R - span + 1, R].
Event counts, the natural and the realized event share of the standard draws are written to the pilot record for both
arms.

Step C repair arms (#23, 23 Dec 2026), all off by default (then the sampler, the loss and the numbers are the old ones):
--forecast-groups 1,4,8,24  one group per standard update, drawn uniformly (one window shape per minibatch, as for startup
  windows, so the gradient clip gives every group the same step; in one summed loss the 24-step errors dominate).
  Fair arms: every update of a grouped fit, startup or not, reads the same number of recorded rows (history + forecast),
  mini-batch-size x (32 + eligible-forecast), rounded down to whole windows; the startup share is the one of the
  eligible-forecast windows; which updates are startup updates depends only on --seed. So run EVERY arm with this option:
    today's recipe           --forecast 24 --forecast-groups 24       --startup-forecast 8
    mixed, holes as today    --forecast 24 --forecast-groups 1,4,8,24 --startup-forecast 8
    mixed, both holes closed --forecast 24 --forecast-groups 1,4,8,24 --startup-forecast 8 --reach-fall
  Target rows (rows that carry a loss) cannot be equal at the same time; they are logged.
--reach-fall  every group uses all starts valid for its own length: with group 1 the last recorded input is 1 row before
  the fall (hole 1), and a fall at rows 40 to 55 of an episode becomes a target (hole 2; startup windows end at row 39).
  Without it every group reads from the 32 + eligible-forecast starts, so that input stays 24 rows away from the fall.
--match-target-rows 1,4,8,24  extra check: a one-group fit carries as many target rows in its standard updates as a fit with
  these groups and the same seed would (fewer windows per update; same updates, same startup updates).
--fall-share X  sets the event weight so that fall windows are the expected share X of the standard draws (one weight for all
  groups; recoveries get the same weight, as in T25). For arms on another pool than the arm that defines X.
--backward-per-head  frees each head's graph before the next head: same gradient, about 1/5 of the graph memory.
--new-segments JSON  own-data test (24 Dec 2026): {"calm": [names], "tilted": [names]} marks the new episodes of the pool. In every
  group 80 % of the standard draws are old windows, 10 % windows of the calm new episodes and 10 % windows of the tilted new episodes
  with at least one target row of 10 degrees or more (their other windows are never drawn); equal weights inside each kind. The startup
  updates read old episodes only, and their number depends on the old windows only: the same updates for every new part.
  Needs --forecast-groups. The record's "new_draws" counts what was drawn.
--new-falls X  own-falls family (orders 17.20 D, 26 Dec 2026), only with --new-segments: the 10 % of the tilted new episodes are split into X fall
  windows and 0.1 - X recovery windows, in every group. Fall window: from a new episode that ends in a fall, target rows meet the --event-span
  rows ending at the fall; recovery window: from a tilted new episode without a fall; both with a target row of 10 degrees or more. The other
  windows of new fall episodes are never drawn. Few falls are repeated until they fill X. Old and calm windows: as without it.
--state-loss gaussian_nll, --open-spread STD  the existing predicted spread trained as a spread (see open_spread).
The record's "groups" gives updates, windows, rows, target rows, drawn fall rows and different falls per group.
<output>.falls.csv: one row per fall of the pool: rows, and per group the windows that have it as a target and how often it was
drawn. --draws-only: the same draws and records, no training and no model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), str(HERE / "analysis")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fit_world_model_go2_pilot_segments as F  # noqa: E402

AUX_PREFIXES = ("auxiliary_base.", "auxiliary_heads.")
NORM_KEYS = ("state_mean", "state_std", "action_mean", "action_std")


def aux_digest(sd_state):
    h = hashlib.sha256()
    for k in sorted(sd_state):
        if k.startswith(AUX_PREFIXES):
            h.update(k.encode()); h.update(sd_state[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def tensor_digest(*ts):
    h = hashlib.sha256()
    for t in ts:
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


TILT_REC, BELOW, AFTER = 20.0, 50, 25           # T24's recovery rule
NEW_TILT, NEW_SHARES = 10.0, (0.8, 0.1, 0.1)    # --new-segments: old, calm new, tilted new


def recovery_row(tilt):
    """First R >= BELOW with tilt[R] >= TILT_REC, the BELOW rows before it all below, and >= AFTER rows after R; else None."""
    for R in np.flatnonzero(tilt >= TILT_REC):
        if R >= BELOW and R + AFTER <= len(tilt) - 1 and (tilt[R - BELOW:R] < TILT_REC).all():
            return int(R)
    return None


def event_rows(segs, seq_len):
    """Event rows of the segments that hold a standard window, in build_segment_windows' flat-row order:
    ({fall: [(offset, T, steps)], recovery: [(offset, R, steps)]}, total rows)."""
    from go2_d2_qualify import tilt_deg
    ev, off = dict(fall=[], recovery=[]), 0
    for name, steps, data, num_envs in segs:
        if steps < seq_len:
            continue                                            # no window: skipped by build_segment_windows
        if num_envs != 1:
            raise RuntimeError(f"{name}: event windows need one episode per segment")
        if data[-1, -1] > 0.5:
            ev["fall"].append((off, steps - 1, steps))
        else:
            R = recovery_row(tilt_deg(data[:, 6:9]))
            if R is not None:
                ev["recovery"].append((off, R, steps))
        off += steps
    return ev, off


def event_mask(starts, ev, rows, H, forecast, span):
    """Bool per standard window (flat start rows): its forecast rows meet the `span` rows ending at an event row."""
    hit = np.zeros(rows, bool)                                  # indexed by the window's last target row e
    for off, T, steps in ev["fall"] + ev["recovery"]:
        hit[off + max(0, T - span + 1):off + min(steps, T + forecast)] = True   # e >= T - span + 1, e - forecast + 1 <= T
    return hit[np.asarray(starts) + H + forecast - 1]


def group_starts(store, segs, H, base, forecast):
    """Starts of the 32 + `forecast` windows on the flat rows of `store` (built by build_segment_windows for the shorter
    32 + `base`), with its rule: inside one episode block and no termination before the last target row."""
    steps = torch.tensor([n for _, n, _, envs in segs if n >= H + base for _ in range(envs)])
    end = torch.repeat_interleave(torch.cumsum(steps, 0), steps).to(store.starts.device)      # row after the block
    falls = torch.cumsum((store.flat[:, -1] > 0.5).long(), 0)
    s = store.starts[store.starts + H + forecast <= end[store.starts]]
    return s[falls[s + H + forecast - 2] == falls[s]]          # a valid start row is never itself a termination


def fall_ids(segs, keep, starts):
    """Per window: number (in `segs`) of the segment whose fall is the window's last target row, else -1. keep: rows of each
    segment on the windows' flat rows (0 = not there); starts: {key: (flat start rows, window length)}."""
    keep = np.asarray(keep)
    row = np.full(int(keep.sum()), -1)
    for i, (end, (_, n, data, _)) in enumerate(zip(np.cumsum(keep), segs)):
        if keep[i] == n and data[-1, -1] > 0.5:
            row[end - 1] = i
    return {k: torch.from_numpy(row[s.cpu().numpy() + n - 1]) for k, (s, n) in starts.items()}


def fall_weight(share, counts):
    """Event weight that makes fall windows the expected `share` of the standard draws, and the function that gives the share.
    counts: per equally likely group (windows per update, all windows, event windows, fall windows)."""
    total = sum(c[0] for c in counts)
    got = lambda w: sum(b * w * fall / (w * ev + n - ev) for b, n, ev, fall in counts) / total
    if share is None:
        return None, got
    lo, hi = 1e-6, 1e6
    if not got(lo) < share < got(hi):
        raise SystemExit(f"--fall-share {share}: not reachable with this pool")
    for _ in range(100):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if got(mid) < share else (lo, mid)
    return math.sqrt(lo * hi), got


def new_window_kinds(segs, new, seq_len, starts, H):
    """{forecast: kind of every standard window}: 0 old, 1 calm new episode, 2 tilted new episode with a target row >= NEW_TILT, 3 its others."""
    from go2_d2_qualify import tilt_deg
    of = {n: k for k, part in ((1, "calm"), (2, "tilted")) for n in new[part]}
    if set(of) - {x[0] for x in segs} or len(of) != len(new["calm"]) + len(new["tilted"]):
        raise SystemExit("--new-segments: a name is missing in the pool or listed twice")
    segs = [x for x in segs if x[1] >= seq_len]                                      # the flat rows of build_segment_windows
    row = np.concatenate([np.full(x[1] * x[3], of.get(x[0], 0)) for x in segs])
    high = np.r_[0, np.cumsum(np.concatenate([tilt_deg(x[2][:, 6:9]) for x in segs]) >= NEW_TILT)]
    out = {}
    for f, s in starts.items():
        s = s.cpu().numpy()
        out[f] = np.where((row[s] == 2) & (high[s + H + f] == high[s + H]), 3, row[s])
    return out


def split_falls(kinds, segs, seq_len, starts, is_fall):
    """--new-falls: kind 2 becomes 2 recovery window (episode without a fall), 4 fall window, 3 any other window of a fall episode."""
    fell = np.concatenate([np.full(n * envs, x[-1, -1] > 0.5) for _, n, x, envs in segs if n >= seq_len])
    return {f: np.where((k == 2) & fell[starts[f].cpu().numpy()], np.where(is_fall[f], 4, 3), k) for f, k in kinds.items()}


def new_share_cdf(kind, falls=None, shares=None):
    """Cumulative weights of the standard windows: a fixed share for every kind, equal weights inside it. falls: the share of --new-falls."""
    base = shares or NEW_SHARES
    share = np.array([*base, 0.0] if falls is None else [*base[:2], base[2] - falls, 0.0, falls])
    n = np.bincount(kind, minlength=len(share))
    if not n[share > 0].all():
        raise SystemExit(f"--new-segments: a kind has no window (old, calm, tilted{'' if falls is None else ' without a fall, never drawn, fall'}: {n[:3 if falls is None else 5].tolist()})")
    return torch.cumsum(torch.from_numpy((share / np.maximum(n, 1))[kind]), 0)


def open_spread(sd, std):
    """Set the upper limit of every state head's predicted spread to `std` (normalized units); the lower limit stays.
    The squared-error fit squeezes the range to nothing and Adam moves a limit by at most ~lr per update, so a
    likelihood continuation at lr 1e-4 cannot open it again by itself."""
    with torch.no_grad():
        for head in sd.state_heads:
            gap = math.log(std) - head.state_min_logstd
            if not (gap > 0).all():
                raise SystemExit(f"--open-spread {std} is below a head's lower limit")
            head.state_log_delta_logstd.copy_(gap.log())


def draw(gen, sizes, startup_p, n_standard, batch, heads, cdf=None):
    """One minibatch of indices from the dedicated generator: (group or None, row ids, [bootstrap ids per head]).
    cdf: cumulative standard-window weights (float64) for the T25 weighted draw; None = the uniform draw."""
    g = None
    if sizes is not None and torch.rand(1, generator=gen).item() < startup_p:
        g = int(torch.multinomial(sizes, 1, generator=gen).item())
    n = n_standard if g is None else int(sizes[g].item())
    if g is None and cdf is not None:
        u = torch.rand(batch, generator=gen, dtype=torch.float64) * cdf[-1]
        ids = torch.searchsorted(cdf, u, right=True).clamp_(max=n - 1)
    else:
        ids = torch.randint(0, n, (batch,), generator=gen)
    boot = [torch.randint(0, batch, (batch,), generator=gen) for _ in range(heads)]
    return g, ids, boot


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="T16 prepare/data/segments")
    p.add_argument("--startup-segments", required=True, help="T16 prepare/data/startup.json")
    p.add_argument("--norm", required=True, help="T16 prepare/data/go2_norm.npz")
    p.add_argument("--init", required=True, help="T16 model after the stop-layer retrain")
    p.add_argument("--output", required=True)
    p.add_argument("--forecast", type=int, required=True)
    p.add_argument("--eligible-forecast", type=int, default=24)
    p.add_argument("--startup-forecast", type=int, default=8)
    p.add_argument("--iterations", type=int, required=True)
    p.add_argument("--num-mini-batches", type=int, default=20)
    p.add_argument("--mini-batch-size", type=int, default=2048)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--event-weight", type=float, default=None, help="T25: weight of event windows (None = uniform draw)")
    p.add_argument("--event-span", type=int, default=25, help="T25: rows ending at the event row")
    p.add_argument("--forecast-groups", default=None, help="step C: comma list of forecast lengths, e.g. 1,4,8,24")
    p.add_argument("--reach-fall", action="store_true", help="step C: each group uses all starts valid for its own length")
    p.add_argument("--match-target-rows", default=None, help="comma list of groups whose target rows a one-group fit matches")
    p.add_argument("--fall-share", type=float, default=None, help="set the event weight from this share of fall windows")
    p.add_argument("--new-segments", default=None, help="own-data test: json with the calm and the tilted new episodes; fixes their draw share")
    p.add_argument("--new-shares", default=None, help="START's ladder (orders 17.51 F): shares of the standard draws old,calm,tilted instead of 0.8,0.1,0.1; with --new-falls the falls are part of tilted (first day, orders 17.69)")
    p.add_argument("--new-falls", type=float, default=None, help="own-falls family: share of the standard draws that are fall windows of new episodes")
    p.add_argument("--draws-only", action="store_true", help="draw and count, do not train, write no model")
    p.add_argument("--backward-per-head", action="store_true", help="one backward per head: same gradient, less memory")
    p.add_argument("--state-loss", choices=F.STATE_LOSSES, default="mse")
    p.add_argument("--open-spread", type=float, default=None, help="upper limit of the predicted spread before the fit")
    a = p.parse_args()
    if a.event_weight is not None and not a.event_weight > 0:
        raise SystemExit("--event-weight must be > 0")
    if not 1 <= a.forecast <= a.eligible_forecast:
        raise SystemExit("--forecast must be in 1 .. --eligible-forecast")
    if a.forecast_groups is None:
        if a.reach_fall:
            raise SystemExit("--reach-fall needs --forecast-groups")
        lengths = [a.forecast]
    else:
        lengths = sorted({int(x) for x in a.forecast_groups.split(",")})
        if lengths[0] < 1 or lengths[-1] != a.forecast:
            raise SystemExit("--forecast-groups: lengths >= 1, the longest equal to --forecast")
    match = None if a.match_target_rows is None else sorted({int(x) for x in a.match_target_rows.split(",")})
    if match and (a.forecast_groups is None or len(lengths) != 1 or not 1 <= match[0] <= match[-1] <= a.forecast):
        raise SystemExit("--match-target-rows needs one --forecast-groups length and groups in 1 .. --forecast")
    if a.fall_share is not None and a.event_weight is not None:
        raise SystemExit("give --event-weight or --fall-share, not both")
    if a.new_segments and (a.forecast_groups is None or a.forecast != a.eligible_forecast or a.event_weight is not None or a.fall_share is not None):
        raise SystemExit("--new-segments needs --forecast-groups up to --eligible-forecast and no event weight")
    if a.new_falls is not None and not (a.new_segments and 0 < a.new_falls < NEW_SHARES[2]):
        raise SystemExit(f"--new-falls needs --new-segments and a share between 0 and {NEW_SHARES[2]}")
    shares = None if a.new_shares is None else [float(x) for x in a.new_shares.split(",")]
    if shares and not (a.new_segments and len(shares) == 3 and (a.new_falls is None or a.new_falls < shares[2]) and min(shares) >= 0 and shares[0] > 0 and abs(sum(shares) - 1) < 1e-9):
        raise SystemExit("--new-shares needs --new-segments and three shares that add up to 1, the last one above --new-falls")
    for path in (a.data, a.startup_segments, a.norm, a.init):
        if re.search(r"(?<![a-z0-9])t15(?![0-9])|holdout|sealed", str(Path(path).resolve()).lower()):
            raise SystemExit(f"{path}: this path belongs to a sealed holdout; refused")
    out = Path(a.output)
    if out.exists():
        raise SystemExit(f"{out} exists")
    out.parent.mkdir(parents=True, exist_ok=True)
    dev = a.device
    F.seed_everything(a.seed)                                     # model-side noise (sampled feedback) only

    mac = F.Go2FlatConfig().model_architecture_config
    H, E, action_dim = mac.history_horizon, mac.ensemble_size, 12
    ext_dim, contact_dim, term_dim = mac.extension_dim, mac.contact_dim, mac.termination_dim
    import pandas as pd
    first = pd.read_csv(Path(a.data) / "manifest.csv").iloc[0]["name"]
    state_dim = len(pd.read_csv(Path(a.data) / f"{first}.csv", header=None, nrows=1).columns) \
        - action_dim - ext_dim - contact_dim - term_dim

    sd = F.SystemDynamicsEnsemble(state_dim, action_dim, ext_dim, contact_dim, term_dim, dev, ensemble_size=E,
                                  history_horizon=H, architecture_config=mac.architecture_config,
                                  freeze_auxiliary=False).to(dev)
    ck = torch.load(a.init, map_location=dev, weights_only=False)
    sd.load_state_dict(ck["system_dynamics_state_dict"], strict=True)
    s_mean, s_std, a_mean, a_std = F.load_normalizer(a.norm, state_dim, action_dim)
    diff = max(float((torch.as_tensor(ck[k]).float().view(-1).cpu() - t.view(-1)).abs().max())
               for k, t in zip(NORM_KEYS, (s_mean, s_std, a_mean, a_std)))
    if diff > 1e-6:
        raise SystemExit(f"--norm differs from the checkpoint's normalizer (max |diff| {diff:.2e})")
    aux_before = aux_digest(sd.state_dict())
    for n_, prm in sd.named_parameters():
        if n_.startswith(AUX_PREFIXES):
            prm.requires_grad_(False)
    train_params = [prm for prm in sd.parameters() if prm.requires_grad]
    n_aux = sum(prm.numel() for n_, prm in sd.named_parameters() if n_.startswith(AUX_PREFIXES))
    print(f"[pilot] init {a.init}; stop branch frozen ({n_aux} parameters); trainable {sum(x.numel() for x in train_params)}")
    F.set_state_loss(sd, a.state_loss)
    if a.open_spread is not None:
        open_spread(sd, a.open_spread)
    optimizer = torch.optim.Adam(train_params, lr=a.lr, weight_decay=0.0)

    segs, total_rows, total_terms = F.read_segments(a.data, state_dim, action_dim, ext_dim, contact_dim, term_dim)
    skipped = []
    base = lengths[0] if a.reach_fall else a.eligible_forecast
    elig = F.build_segment_windows(segs, state_dim, action_dim, contact_dim, term_dim, H, base, dev,
                                   s_mean, s_std, a_mean, a_std, normalize=True, lazy=True, skip_short=skipped)
    starts = {f: group_starts(elig, segs, H, base, f) if a.reach_fall else elig.starts for f in lengths}
    std = {f: F.LazyWindows(elig.flat, starts[f], H + f) for f in lengths}
    Nw = int((group_starts(elig, segs, H, base, a.eligible_forecast) if a.reach_fall else elig.starts).shape[0])
    starts_sha = tensor_digest(elig.flat, elig.starts)
    names = json.loads(Path(a.startup_segments).read_text())["segments"]
    kinds = None
    if a.new_segments:
        new = json.loads(Path(a.new_segments).read_text())
        if set(names) & {*new["calm"], *new["tilted"]}:
            raise SystemExit("--new-segments: a new episode is listed as a startup segment")
        kinds = new_window_kinds(segs, new, H + base, starts, H)
    groups = F.build_startup_groups(segs, names, state_dim, action_dim, H, a.startup_forecast, dev,
                                    s_mean, s_std, a_mean, a_std, normalize=True)
    shapes = list(groups)
    sizes = torch.tensor([groups[k].shape[0] for k in shapes], dtype=torch.float)
    S = int(sizes.sum().item())
    startup_p = S / (S + (int((kinds[a.forecast] == 0).sum()) if kinds else Nw))
    startup_sha = tensor_digest(*[t for k in shapes for t in (groups[k].flat, groups[k].starts)])
    print(f"[pilot] standard windows {Nw} (eligible for 32 + {a.eligible_forecast}, read 32 + {a.forecast}); "
          f"startup {S} in {len(shapes)} shapes (forecast <= {a.startup_forecast}); p_startup {startup_p:.5f}")
    if a.forecast_groups is not None:
        print(f"[pilot] windows per forecast group {dict((f, w.shape[0]) for f, w in std.items())}, reach fall {a.reach_fall}")
    ev, ev_rows = event_rows(segs, H + base)
    masks = {f: event_mask(starts[f].cpu().numpy(), ev, ev_rows, H, f, a.event_span) for f in lengths}
    falls = fall_ids(segs, [n if n >= H + base else 0 for _, n, _, _ in segs], {f: (starts[f], H + f) for f in lengths})
    listed = set(names)
    falls.update(fall_ids(segs, [min(n, H - 1 + a.startup_forecast) if name in listed else 0 for name, n, _, _ in segs],
                          {k: (groups[k].starts, sum(k)) for k in shapes}))
    is_event = masks[a.forecast]
    n_event = int(is_event.sum())
    is_event_t = {f: torch.from_numpy(m) for f, m in masks.items()}
    budget = a.mini_batch_size * (H + a.eligible_forecast)
    is_fall = {f: event_mask(starts[f].cpu().numpy(), dict(ev, recovery=[]), ev_rows, H, f, a.event_span) for f in lengths}
    weight, share_at = fall_weight(a.fall_share, [(a.mini_batch_size if a.forecast_groups is None else budget // (H + f), len(m),
                                                   int(m.sum()), int(is_fall[f].sum())) for f, m in masks.items()])
    if a.fall_share is not None:
        a.event_weight = weight
    fall_share = share_at(1.0 if a.event_weight is None else a.event_weight)
    cdf = {f: None if a.event_weight is None else torch.cumsum(torch.where(m, a.event_weight, 1.0).double(), 0)
           for f, m in is_event_t.items()}
    fall_share_group = None
    if kinds:
        if a.new_falls is not None:
            kinds = split_falls(kinds, segs, H + base, starts, is_fall)
        n_kinds = 4 if a.new_falls is None else 5
        cdf = {f: new_share_cdf(k, a.new_falls, shares) for f, k in kinds.items()}
        size = {f: budget // (H + f) for f in lengths}
        fall_share_group = {f: float(np.diff(cdf[f].numpy(), prepend=0)[is_fall[f]].sum()) for f in lengths}
        fall_share = sum(size[f] * fall_share_group[f] for f in lengths) / sum(size.values())
        print(f"[pilot] windows old / calm new / tilted new / new and never drawn{'' if a.new_falls is None else ' / new fall (tilted new = without a fall)'}: "
              + ", ".join(f"{f}: {np.bincount(k, minlength=n_kinds).tolist()}" for f, k in kinds.items()))
    print(f"[pilot] event windows {n_event} of {Nw} (natural share {n_event / max(Nw, 1):.5f}; {len(ev['fall'])} falls, "
          f"{len(ev['recovery'])} recoveries, span {a.event_span}); draw "
          f"{'fixed new share' if kinds else 'uniform' if a.event_weight is None else f'weighted, event weight {a.event_weight:g}'}; "
          f"fall windows are {fall_share:.5f} of the standard draws (expected)")

    gen = torch.Generator().manual_seed(a.seed)
    if a.forecast_groups is not None:              # the whole schedule first: startup updates are the same in every arm
        schedule = torch.rand(a.iterations, a.num_mini_batches, 3, generator=gen, dtype=torch.float64).tolist()
        shape_cdf = torch.cumsum(sizes.double(), 0) / S
        standard = [m[2] for it in schedule for m in it if m[0] >= startup_p]
        n_std = budget // (H + a.forecast)
        if match:
            carried = sum((budget // (H + g)) * g for g in (match[int(u * len(match))] for u in standard))
            n_std = round(carried / (a.forecast * max(len(standard), 1)))
    tally = {f: dict(updates=0, windows=0, rows=0, target_rows=0, fall_rows=0, fall_windows=0, loss=0.0, grad_norm=0.0)
             for f in (*lengths, "startup")}
    drawn = {k: np.zeros(len(segs), np.int64) for k in tally}
    new_draws = {f: np.zeros(n_kinds if kinds else 4, np.int64) for f in lengths}
    draws = hashlib.sha256()
    s0, a0, a1 = 0, state_dim, state_dim + action_dim
    sd.train()
    t0, n_startup, log = time.time(), 0, []
    n_std_draws = n_event_draws = 0
    for it in range(a.iterations):
        tot = 0.0
        for mb in range(a.num_mini_batches):
            f = a.forecast
            if a.forecast_groups is None:
                g, ids, boot = draw(gen, sizes, startup_p, Nw, a.mini_batch_size, E, cdf[f])
            else:
                u, u_shape, u_group = schedule[it][mb]
                f = lengths[int(u_group * len(lengths))]
                g = int(torch.searchsorted(shape_cdf, u_shape, right=True).clamp(max=len(shapes) - 1)) if u < startup_p else None
                n, seq_len, _ = (std[f] if g is None else groups[shapes[g]]).shape
                size = n_std if g is None and match else budget // seq_len
                _, ids, boot = draw(gen, None, 0.0, n, size, E, cdf[f] if g is None else None)
            if g is None:
                n_std_draws += len(ids)
                n_event_draws += int(is_event_t[f][ids].sum())
                if kinds:
                    new_draws[f] += np.bincount(kinds[f][ids.numpy()], minlength=n_kinds)
            head = [-1 if g is None else g] + ([] if a.forecast_groups is None else [f])
            for t in (torch.tensor(head), ids, *boot):
                draws.update(t.numpy().tobytes())
            store, hist = (std[f], H) if g is None else (groups[shapes[g]], shapes[g][0])
            n_startup += g is not None
            hit = falls[f if g is None else shapes[g]][ids].numpy()
            hit = hit[hit >= 0]
            np.add.at(drawn[f if g is None else "startup"], hit, 1)
            n, seq_len, _ = len(ids), *store.shape[1:]
            for k, v in dict(updates=1, windows=n, rows=n * seq_len, target_rows=n * (seq_len - hist), fall_rows=len(hit),
                             fall_windows=0 if g is not None else int(is_fall[f][ids.numpy()].sum())).items():
                tally[f if g is None else "startup"][k] += v
            if a.draws_only:
                continue
            batch = store[ids.to(dev)]
            s_b, a_b = batch[:, :, s0:a0], batch[:, :, a0:a1]
            sd.history_horizon = hist
            optimizer.zero_grad()
            per_head = []
            for i in range(E):
                b = boot[i].to(dev)
                sd.state_base.reset()                                   # B3: zero trunk memory for every head
                sl, seq, bound, kl = sd.compute_state_loss(sd.state_heads[i], s_b[b], a_b[b])
                head_loss = sl + seq + bound + kl
                if a.backward_per_head:
                    (head_loss / E).backward()
                    head_loss = head_loss.detach()
                per_head.append(head_loss)
            loss = torch.stack(per_head).mean()
            if not a.backward_per_head:
                loss.backward()
            sd.history_horizon = H
            grad_norm = nn.utils.clip_grad_norm_(train_params, a.max_grad_norm)
            optimizer.step()
            tot += float(loss.item())
            for k, v in dict(loss=float(loss), grad_norm=float(grad_norm)).items():
                tally[f if g is None else "startup"][k] += v
        if (it + 1) % a.log_interval == 0 or it + 1 == a.iterations:
            spi = (time.time() - t0) / (it + 1)
            log.append(dict(it=it + 1, state_loss=tot / a.num_mini_batches, s_per_it=spi))
            print(f"[pilot] it {it + 1}/{a.iterations} state_loss={tot / a.num_mini_batches:.4f} ({spi:.2f} s/it) "
                  f"startup_minibatches={n_startup}", flush=True)
    wall = time.time() - t0
    peak = torch.cuda.max_memory_reserved(dev) / 2**20 if str(dev).startswith("cuda") else None
    print("[pilot] peak GPU memory " + ("none (CPU)" if peak is None else f"{peak:.0f} MiB"))
    sd.history_horizon = H
    aux_after = aux_digest(sd.state_dict())
    if aux_after != aux_before:
        raise SystemExit("stop branch changed during training")

    total = {k: max(sum(t[k] for t in tally.values()), 1) for k in ("updates", "rows", "target_rows", "fall_rows")}
    for name, t in tally.items():
        for k in ("loss", "grad_norm"):
            t[f"mean_{k}"] = t.pop(k) / max(t["updates"], 1)                   # grad_norm: before the clip
        t.update({f"{k}_share": t[k] / total[k] for k in total}, different_falls=int((drawn[name] > 0).sum()), fall_share_of_targets=t["fall_rows"] / max(t["target_rows"], 1))
        print(f"[pilot] group {name}: updates {t['updates']} ({t['updates_share']:.3f}), rows/update "
              f"{t['rows'] / max(t['updates'], 1):.0f}, target rows {t['target_rows']} ({t['target_rows_share']:.3f}), fall rows "
              f"{t['fall_rows']} ({t['fall_share_of_targets']:.5f} of its targets, {t['different_falls']} different falls), loss {t['mean_loss']:.3f}, gradient "
              f"{t['mean_grad_norm']:.2f}")

    if kinds:
        got = sum(new_draws.values())
        print(f"[pilot] standard draws: old {got[0]}, calm new {got[1]}, tilted new {got[2]} (shares {np.round(got / got.sum(), 4)[:3].tolist()})")
        if a.new_falls is not None:
            print(f"[pilot] standard draws: fall windows of new episodes {got[4]} ({got[4] / got.sum():.4f}); per group "
                  + ", ".join(f"{f}: {v[4] / max(v.sum(), 1):.4f}" for f, v in new_draws.items()))
    pilot = dict(protocol="T16 dynamics pilot (#16), 8 vs 24-step training horizon, stop branch frozen",
                 init=str(a.init), init_sha256=F.sha256_file(a.init), norm_sha256=F.sha256_file(a.norm),
                 startup_segments_sha256=F.sha256_file(a.startup_segments), forecast=a.forecast,
                 eligible_forecast=a.eligible_forecast, startup_forecast=a.startup_forecast, history=H,
                 standard_windows=Nw, skipped_short_segments=len(skipped), startup_windows=S, startup_shapes=len(shapes),
                 startup_p=startup_p, starts_sha256=starts_sha, startup_sha256=startup_sha,
                 draws_sha256=draws.hexdigest(), startup_minibatches=n_startup, iterations=a.iterations,
                 num_mini_batches=a.num_mini_batches, mini_batch_size=a.mini_batch_size, lr=a.lr,
                 max_grad_norm=a.max_grad_norm, seed=a.seed, aux_sha256=aux_after, frozen_aux_parameters=n_aux,
                 wall_s=wall, s_per_it=wall / max(a.iterations, 1), log=log, device=str(dev),
                 event_weight=a.event_weight, event_span=a.event_span, event_falls=len(ev["fall"]),
                 event_recoveries=len(ev["recovery"]), event_windows=n_event, event_share_natural=n_event / max(Nw, 1),
                 standard_draws=n_std_draws, event_draws=n_event_draws,
                 event_share_realized=n_event_draws / max(n_std_draws, 1),
                 event_mask_sha256=hashlib.sha256(np.packbits(is_event).tobytes()).hexdigest(),
                 forecast_groups=None if a.forecast_groups is None else lengths, reach_fall=a.reach_fall,
                 backward_per_head=a.backward_per_head, state_loss=a.state_loss, open_spread=a.open_spread,
                 group_windows={str(f): w.shape[0] for f, w in std.items()}, groups={str(k): t for k, t in tally.items()},
                 peak_gpu_mib=peak, new_segments_sha256=F.sha256_file(a.new_segments) if a.new_segments else None,
                 new_draws={str(f): v.tolist() for f, v in new_draws.items()} if kinds else None,
                 new_falls=a.new_falls, new_shares=shares, fall_share_group=fall_share_group and {str(f): v for f, v in fall_share_group.items()},
                 match_target_rows=match, fall_share=a.fall_share, fall_share_expected=fall_share, draws_only=a.draws_only,
                 pool_rows=total_rows, pool_falls=int(sum(x[2][-1, -1] > 0.5 for x in segs)),
                 different_falls=int((sum(drawn.values()) > 0).sum()), rows_per_update=total["rows"] / max(total["updates"], 1), script_sha256=F.sha256_file(__file__))
    keys = [*lengths, "startup"]
    windows = {f: falls[f] for f in lengths} | dict(startup=torch.cat([falls[k] for k in shapes]))
    windows = {k: np.bincount(v[v >= 0].numpy(), minlength=len(segs)) for k, v in windows.items()}
    pd.DataFrame([dict(name=x[0], rows=x[1], **{f"windows_{k}": windows[k][i] for k in keys}, **{f"drawn_{k}": drawn[k][i] for k in keys})
                  for i, x in enumerate(segs) if x[2][-1, -1] > 0.5]).to_csv(str(out) + ".falls.csv", index=False)
    if a.draws_only:
        Path(str(out) + ".pilot.json").write_text(json.dumps(pilot, indent=1))
        print(f"[pilot] DRAWS ONLY, no model written; draws {pilot['draws_sha256'][:12]}")
        return
    torch.save({"system_dynamics_state_dict": sd.state_dict(), "iter": a.iterations,
                "state_mean": s_mean.cpu(), "state_std": s_std.cpu(), "action_mean": a_mean.cpu(), "action_std": a_std.cpu(),
                "normalized": True, "segment_aware": True, "total_rows": total_rows, "total_real_terms": total_terms,
                "num_windows": Nw, "norm_stats_path": str(Path(a.norm).resolve()), "norm_stats_sha256": pilot["norm_sha256"],
                "provenance": {**ck.get("provenance", {}), "b3_reset_per_head": True, "t16_horizon_pilot": pilot}}, out)
    Path(str(out) + ".pilot.json").write_text(json.dumps(pilot, indent=1))
    print(f"[pilot] DONE -> {out} ({wall:.0f} s, {pilot['s_per_it']:.2f} s/it); starts {starts_sha[:12]} draws "
          f"{pilot['draws_sha256'][:12]} aux {aux_after[:12]} (unchanged)", flush=True)


if __name__ == "__main__":
    main()
