# SPDX-License-Identifier: BSD-3-Clause
"""Boundary-aware offline world-model fit for the Go2 1M pilot dataset.

This trainer uses:
  - clean real termination labels from assets/data/go2_pilot_1m/segments_clean_terms
  - manifest.csv to respect env-major block boundaries
  - no artificial seam labels as termination targets
  - no sequence windows crossing env boundaries or real terminations

It avoids the single-column ambiguity where termination was both a fall label and
a sequence-boundary mask.

Optional (all default to the original behaviour):
  --seed INT          seed python/numpy/torch(+cuda) before model construction.
  --norm_stats PATH   load state/action mean/std from an .npz instead of computing them.
  --lazy_windows      gather training windows on the fly from the flat normalized data
                      instead of materializing a [num_windows, 40, 66] tensor (identical
                      batches; ~12 GB less GPU memory for 1.2M windows).
  --state_loss KIND   mse (default, ETH's sampled MSE) or gaussian_nll (ETH's own NLL branch of
                      compute_regression_loss; plan v6 C5).
  --backward_per_head one backward per head: same draws and gradient (up to float summation order), less memory.
  --resume_state PATH every --save_interval updates, except the last, save weights, optimizer and random states there;
                      if the file exists, continue from it (refused when the options, the data or the code differ).
  manifest.csv may carry a ``num_envs`` column (default 64 when absent): each file is
  env-major with rows == steps * num_envs.
"""

import argparse
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from rsl_rl.modules import SystemDynamicsEnsemble

from configs.go2_flat_cfg import Go2FlatConfig
from configs.anymal_d_flat_cfg import AnymalDFlatConfig
from run_provenance import runtime_identity

_CONFIGS = {"go2_flat": Go2FlatConfig, "anymal_d_flat": AnymalDFlatConfig}


def read_segments(root, state_dim, action_dim, ext_dim, contact_dim, term_dim):
    root = Path(root)
    manifest = pd.read_csv(root / "manifest.csv")
    expected_cols = state_dim + action_dim + ext_dim + contact_dim + term_dim

    has_num_envs = "num_envs" in manifest.columns
    segs = []
    total_rows = 0
    total_terms = 0

    for row in manifest.itertuples(index=False):
        f = root / f"{row.name}.csv"
        steps = int(row.steps)
        rows_expected = int(row.rows)
        num_envs = int(row.num_envs) if has_num_envs else 64

        data = pd.read_csv(f, header=None).values.astype(np.float32)
        if data.shape[1] != expected_cols:
            raise RuntimeError(f"{f}: expected {expected_cols} cols, got {data.shape[1]}")
        if data.shape[0] != rows_expected:
            raise RuntimeError(f"{f}: expected {rows_expected} rows, got {data.shape[0]}")
        if data.shape[0] != steps * num_envs:
            raise RuntimeError(f"{f}: rows {data.shape[0]} != steps*num_envs {steps}*{num_envs}")

        terms = int((data[:, -1] > 0.5).sum())
        print(f"[load] {f.name}: rows={data.shape[0]} steps={steps} envs={num_envs} terms={terms}")

        segs.append((row.name, steps, data, num_envs))
        total_rows += data.shape[0]
        total_terms += terms

    print(f"[load] total_rows={total_rows} total_real_terms={total_terms}")
    return segs, total_rows, total_terms


def compute_normalizer(segs, state_dim, action_dim):
    s_sum = np.zeros((state_dim,), dtype=np.float64)
    s_sumsq = np.zeros((state_dim,), dtype=np.float64)
    a_sum = np.zeros((action_dim,), dtype=np.float64)
    a_sumsq = np.zeros((action_dim,), dtype=np.float64)
    n = 0

    for _, _, data, _ in segs:
        state = data[:, 0:state_dim].astype(np.float64)
        action = data[:, state_dim:state_dim + action_dim].astype(np.float64)
        s_sum += state.sum(axis=0)
        s_sumsq += (state * state).sum(axis=0)
        a_sum += action.sum(axis=0)
        a_sumsq += (action * action).sum(axis=0)
        n += data.shape[0]

    s_mean = s_sum / n
    a_mean = a_sum / n
    s_var = np.maximum(s_sumsq / n - s_mean * s_mean, 1e-12)
    a_var = np.maximum(a_sumsq / n - a_mean * a_mean, 1e-12)

    s_std = np.sqrt(s_var) + 1e-6
    a_std = np.sqrt(a_var) + 1e-6

    return (
        torch.tensor(s_mean, dtype=torch.float32).view(1, 1, -1),
        torch.tensor(s_std, dtype=torch.float32).view(1, 1, -1),
        torch.tensor(a_mean, dtype=torch.float32).view(1, 1, -1),
        torch.tensor(a_std, dtype=torch.float32).view(1, 1, -1),
    )


def load_normalizer(path, state_dim, action_dim):
    """Load state/action mean/std (std already includes the eps) from an .npz.

    Returns the same (1, 1, D) float32 tensors as compute_normalizer.
    """
    with np.load(path, allow_pickle=False) as z:
        stats = {k: np.asarray(z[k], dtype=np.float64).reshape(-1) for k in ("state_mean", "state_std", "action_mean", "action_std")}
    for k, d in (("state_mean", state_dim), ("state_std", state_dim), ("action_mean", action_dim), ("action_std", action_dim)):
        if stats[k].shape != (d,):
            raise RuntimeError(f"{path}: {k} has shape {stats[k].shape}, expected ({d},)")
        if not np.isfinite(stats[k]).all():
            raise RuntimeError(f"{path}: {k} has non-finite values")
    if (stats["state_std"] <= 0).any() or (stats["action_std"] <= 0).any():
        raise RuntimeError(f"{path}: std must be > 0")
    return tuple(torch.tensor(stats[k], dtype=torch.float32).view(1, 1, -1) for k in ("state_mean", "state_std", "action_mean", "action_std"))


class LazyWindows:
    """Window store that gathers [B, seq_len, cols] batches from the flat normalized rows.

    ``starts`` holds the flat row index of every valid window in exactly the order in
    which build_segment_windows concatenates them, so ``lazy[ids]`` equals
    ``materialized[ids]`` element for element.
    """

    def __init__(self, flat, starts, seq_len):
        self.flat = flat
        self.starts = starts
        self.offsets = torch.arange(seq_len, device=flat.device, dtype=torch.long).view(1, -1)
        self.shape = (int(starts.shape[0]), seq_len, int(flat.shape[1]))

    def __getitem__(self, ids):
        return self.flat[self.starts[ids].unsqueeze(1) + self.offsets]


def build_segment_windows(
    segs,
    state_dim,
    action_dim,
    contact_dim,
    term_dim,
    history_horizon,
    forecast_horizon,
    device,
    s_mean,
    s_std,
    a_mean,
    a_std,
    normalize=True,
    lazy=False,
    skip_short=None,
):
    """skip_short: None = a segment shorter than seq_len is an error (default, as before);
    a list = such segments are skipped (they hold no window) and their names appended to it."""
    seq_len = history_horizon + forecast_horizon
    windows = []
    flats = []
    row_offset = 0
    valid_total = 0
    skipped_total = 0

    s_mean = s_mean.to(device)
    s_std = s_std.to(device)
    a_mean = a_mean.to(device)
    a_std = a_std.to(device)

    for name, steps, data_np, num_envs in segs:
        x = torch.from_numpy(data_np).to(device)
        x = x.view(num_envs, steps, -1).contiguous()

        if normalize:
            x[:, :, 0:state_dim] = (x[:, :, 0:state_dim] - s_mean) / s_std
            a0 = state_dim
            a1 = state_dim + action_dim
            x[:, :, a0:a1] = (x[:, :, a0:a1] - a_mean) / a_std

        # Window view: [num_envs, W, seq_len, cols]
        W = steps - seq_len + 1
        if W <= 0:
            if skip_short is None:
                raise RuntimeError(f"{name}: steps {steps} < seq_len {seq_len}")
            skip_short.append(name)
            print(f"[windows] {name}: steps {steps} < seq_len {seq_len}: no window, skipped")
            continue

        term = x[:, :, -1]
        # A window starting at i is invalid if a real termination appears before
        # the final target row, i.e. in [i, i+seq_len-2].
        reset_roll = term.unfold(1, seq_len - 1, 1)[:, :W].sum(dim=-1)
        valid = reset_roll <= 0.5

        if lazy:
            # Flat row index of window (env e, start w) = row_offset + e*steps + w; boolean
            # indexing keeps the same (env, start) row-major order as win[valid] below.
            start_grid = row_offset + torch.arange(num_envs, device=device).view(-1, 1) * steps + torch.arange(W, device=device).view(1, -1)
            valid_win = start_grid[valid]
            flats.append(x.view(num_envs * steps, -1))
            row_offset += num_envs * steps
        else:
            win = x.unfold(1, seq_len, 1).permute(0, 1, 3, 2)
            valid_win = win[valid].contiguous()

        skipped = int((~valid).sum().item())
        kept = int(valid_win.shape[0])
        print(f"[windows] {name}: kept={kept} skipped_cross_reset={skipped}")

        windows.append(valid_win)
        valid_total += kept
        skipped_total += skipped

    if lazy:
        all_windows = LazyWindows(torch.cat(flats, dim=0).contiguous(), torch.cat(windows, dim=0).contiguous(), seq_len)
        print(f"[windows] total={valid_total} skipped={skipped_total} lazy window shape={all_windows.shape} flat_rows={tuple(all_windows.flat.shape)}")
        return all_windows

    all_windows = torch.cat(windows, dim=0).contiguous()
    print(f"[windows] total={valid_total} skipped={skipped_total} tensor_shape={tuple(all_windows.shape)}")
    return all_windows


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def git_info(path):
    """Commit of the repo containing ``path`` and whether tracked files are modified (None if no git)."""
    try:
        commit = subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
        dirty = subprocess.check_output(
            ["git", "-C", path, "status", "--porcelain", "--untracked-files=no"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        return {"commit": commit, "dirty": bool(dirty), "dirty_files": dirty.splitlines()[:50]}
    except Exception:
        return {"commit": None, "dirty": None, "dirty_files": []}


BASE_PREFIXES = ("state_base.", "auxiliary_base.")
HEAD_PREFIXES = ("state_heads.", "auxiliary_heads.")


def partial_warm_start(model, ref, member=None):
    """Load only the two trunks (and, with member=i, head i of the reference into head 0).

    Plan v6 C8 (more heads on ETH's trunks, fresh heads) and C1(c) (one model per ETH member, each with
    its own trunk copy). Every trunk key of the model must exist in ref with the same shape; head keys
    stay at their (seeded) fresh initialization unless member is given. Returns the loaded key names.
    """
    own = model.state_dict()
    load = {k: v for k, v in ref.items() if k.startswith(BASE_PREFIXES)}
    if member is not None:
        if getattr(model, "ensemble_size", None) != 1:
            raise ValueError("--warm_start_member needs --ensemble_size 1")
        for prefix in HEAD_PREFIXES:
            src = f"{prefix}{member}."
            found = {prefix + "0." + k[len(src):]: v for k, v in ref.items() if k.startswith(src)}
            if not found:
                raise ValueError(f"reference has no {src}* keys")
            load.update(found)
    trunk_own = [k for k in own if k.startswith(BASE_PREFIXES)]
    missing = [k for k in trunk_own if k not in load]
    if missing:
        raise ValueError(f"reference lacks trunk keys: {missing[:5]}")
    for k, v in load.items():
        if k not in own or tuple(own[k].shape) != tuple(v.shape):
            raise ValueError(f"shape/key mismatch for {k}")
    own.update({k: v.to(own[k].device, own[k].dtype) for k, v in load.items()})
    model.load_state_dict(own, strict=True)
    return sorted(load)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


STATE_LOSSES = ("mse", "gaussian_nll")


def set_state_loss(model, kind):
    """Select the loss branch of SystemDynamicsEnsemble.compute_regression_loss for this model.

    compute_state_loss always calls compute_regression_loss with the default loss_type "mse".
    "gaussian_nll" binds an instance method that forces ETH's own NLL branch; nothing else changes
    (sampled autoregressive feedback, bound loss and auxiliary losses stay as they are).
    """
    if kind not in STATE_LOSSES:
        raise ValueError(f"state loss must be one of {STATE_LOSSES}, got {kind!r}")
    if kind == "mse":
        return model
    original = type(model).compute_regression_loss

    def compute_regression_loss(self, state_mean_pred, state_std_pred, state_target, loss_type=None):
        return original(self, state_mean_pred, state_std_pred, state_target, loss_type=kind)

    model.compute_regression_loss = types.MethodType(compute_regression_loss, model)
    return model


def build_startup_groups(segs, names, state_dim, action_dim, history_horizon, forecast_horizon, device,
                         s_mean, s_std, a_mean, a_std, normalize=True):
    """A4 D6 (22 Nov 2026): startup windows from each listed segment's first row (a physical reset row).

    For a segment of n rows and h = 1 .. min(history_horizon - 1, n - 1): history = rows 0 .. h-1 (real rows from
    the reset; the GRU starts from zero memory, as after a physical reset), forecast f = min(forecast_horizon, n - h),
    so an episode shorter than the standard window still gives every transition, its terminal one included, as a
    target. Windows are grouped by shape (h, f): one shape per minibatch, so no padding and no masking.
    Returns {(h, f): LazyWindows over the normalized prefix rows}, sorted by shape.
    """
    names = set(names)
    s_mean, s_std, a_mean, a_std = (t.to(device) for t in (s_mean, s_std, a_mean, a_std))
    flats, starts, offset, seen = [], {}, 0, set()
    for name, steps, data_np, num_envs in segs:
        if name not in names:
            continue
        if num_envs != 1:
            raise RuntimeError(f"{name}: startup windows need one episode per segment")
        seen.add(name)
        n = int(data_np.shape[0])
        keep = min(n, history_horizon - 1 + forecast_horizon)
        x = torch.from_numpy(data_np[:keep].copy()).to(device)
        if normalize:
            x[:, 0:state_dim] = (x[:, 0:state_dim] - s_mean) / s_std
            x[:, state_dim:state_dim + action_dim] = (x[:, state_dim:state_dim + action_dim] - a_mean) / a_std
        for h in range(1, min(history_horizon - 1, n - 1) + 1):
            f = min(forecast_horizon, n - h)
            starts.setdefault((h, f), []).append(offset)
        flats.append(x)
        offset += keep
    missing = names - seen
    if missing:
        raise RuntimeError(f"startup segments not in --data: {sorted(missing)[:5]}")
    if not flats:
        raise RuntimeError("no startup segment")
    flat = torch.cat(flats, dim=0).contiguous()
    groups = {k: LazyWindows(flat, torch.tensor(v, device=device, dtype=torch.long), k[0] + k[1])
              for k, v in sorted(starts.items())}
    print(f"[startup] {len(seen)} segments -> {sum(g.shape[0] for g in groups.values())} startup windows in "
          f"{len(groups)} shapes (h, f); flat rows {tuple(flat.shape)}")
    return groups


def save_training_state(path, ident, model, optimizer, **more):
    """Everything an unbroken run would carry into the next update; written whole or not at all."""
    state = dict(ident=ident, model=model.state_dict(), optimizer=optimizer.state_dict(), **more,
                 python_rng=random.getstate(), numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_training_state(path, ident, model, optimizer):
    """The saved state, put back into model, optimizer and random generators; None without a file."""
    if path is None or not os.path.exists(path):
        return None
    state = torch.load(path, map_location="cpu", weights_only=False)
    bad = sorted(k for k in set(ident) | set(state["ident"]) if ident.get(k) != state["ident"].get(k))
    if bad:
        raise SystemExit(f"{path} belongs to another fit: {bad} differ")
    model.load_state_dict(state["model"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    random.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])
    torch.set_rng_state(state["torch_rng"])
    if state["cuda_rng"]:
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    return state


def main():
    p = argparse.ArgumentParser(description="Boundary-aware Go2 pilot world-model fit.")
    p.add_argument("--data", required=True, help="segments_clean_terms directory containing manifest.csv")
    p.add_argument("--output", required=True, help="output WM checkpoint path")
    p.add_argument("--iterations", type=int, default=2000)
    p.add_argument("--num_mini_batches", type=int, default=20)
    p.add_argument("--mini_batch_size", type=int, default=2048)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--forecast_horizon", type=int, default=None)
    p.add_argument("--termination_loss_weight", type=float, default=1.0)
    p.add_argument("--termination_pos_weight", type=float, default=0.0)
    p.add_argument("--ensemble_size", type=int, default=None,
                   help="number of heads; default: the config value (before 14 Nov the config always won, also over this flag)")
    p.add_argument("--config", type=str, default="go2_flat", choices=["go2_flat", "anymal_d_flat"])
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--no_normalize", action="store_true")
    p.add_argument("--log_interval", type=int, default=50)
    p.add_argument("--save_interval", type=int, default=500)
    p.add_argument("--reference_wm", type=str, default=None)
    p.add_argument("--warm_start", action="store_true")
    p.add_argument("--warm_start_trunk", action="store_true", help="load only the two trunks from --reference_wm; heads fresh (C8)")
    p.add_argument("--warm_start_member", type=int, default=None, help="with --ensemble_size 1: trunks + reference head i (C1c)")
    p.add_argument("--head_lr", type=float, default=None, help="learning rate for the heads (default: --lr)")
    p.add_argument("--skip_short_segments", action="store_true",
                   help="skip segments shorter than history+forecast (they hold no window) instead of failing; C4, N = 24")
    p.add_argument("--grad_accum_chunks", type=int, default=1, help="split each minibatch into k chunks, one optimizer step (memory only)")
    p.add_argument("--seed", type=int, default=None, help="seed python/numpy/torch(+cuda) before model construction; default: unseeded")
    p.add_argument("--norm_stats", type=str, default=None, help=".npz with state_mean/state_std/action_mean/action_std (std incl. eps); default: compute from --data")
    p.add_argument("--lazy_windows", action="store_true", help="gather windows on the fly (identical batches, far less memory)")
    p.add_argument("--startup_segments", type=str, default=None,
                   help="A4 D6: JSON {'segments': [...]} of segments whose first row is a physical reset row; adds "
                        "startup windows (real history h = 1..H-1 from the reset, forecast min(F, rest)), one shape "
                        "per minibatch, drawn with probability = startup windows / all windows")
    p.add_argument("--state_loss", choices=STATE_LOSSES, default="mse",
                   help="state regression loss: mse (default) or ETH's gaussian_nll branch (plan v6 C5)")
    p.add_argument("--backward_per_head", action="store_true", help="one backward per head: same gradient, less memory")
    p.add_argument("--resume_state", type=str, default=None, help="save the full training state here and continue from it")
    args = p.parse_args()
    t_wall_start = time.time()

    if args.seed is not None:
        seed_everything(args.seed)
        print(f"[fit] seeded python/numpy/torch with {args.seed}")

    device = args.device
    cfg = _CONFIGS[args.config]()
    print(f"[fit] config = {args.config}")

    mac = cfg.model_architecture_config
    architecture_config = mac.architecture_config
    history_horizon = getattr(mac, "history_horizon", 32)
    cfg_forecast = getattr(mac, "forecast_horizon", 8)
    forecast_horizon = args.forecast_horizon if args.forecast_horizon is not None else cfg_forecast
    ext_dim = getattr(mac, "extension_dim", 0)
    contact_dim = getattr(mac, "contact_dim", 8)
    term_dim = getattr(mac, "termination_dim", 1)
    action_dim = 12

    # Infer state_dim from the first segment.
    manifest = pd.read_csv(Path(args.data) / "manifest.csv")
    first_name = manifest.iloc[0]["name"]
    first = pd.read_csv(Path(args.data) / f"{first_name}.csv", header=None, nrows=1)
    ncols = len(first.columns)
    state_dim = ncols - action_dim - ext_dim - contact_dim - term_dim

    if args.ensemble_size is not None:
        ensemble_size = args.ensemble_size
    else:
        ensemble_size = getattr(mac, "ensemble_size", None) or getattr(mac, "num_models", None) or 5
    if sum([args.warm_start, args.warm_start_trunk, args.warm_start_member is not None]) > 1:
        raise SystemExit("--warm_start, --warm_start_trunk and --warm_start_member exclude each other")
    if (args.warm_start_trunk or args.warm_start_member is not None) and args.reference_wm is None:
        raise SystemExit("partial warm start needs --reference_wm")
    if args.mini_batch_size % max(args.grad_accum_chunks, 1):
        raise SystemExit("--mini_batch_size must be divisible by --grad_accum_chunks")

    print(f"[fit] state={state_dim} action={action_dim} ext={ext_dim} contact={contact_dim} term={term_dim}")
    print(f"[fit] ensemble={ensemble_size} hist={history_horizon} forecast={forecast_horizon}")
    print(f"[fit] arch={architecture_config}")

    def build():
        return SystemDynamicsEnsemble(
            state_dim,
            action_dim,
            ext_dim,
            contact_dim,
            term_dim,
            device,
            ensemble_size=ensemble_size,
            history_horizon=history_horizon,
            architecture_config=architecture_config,
            freeze_auxiliary=False,
        ).to(device)

    sd = build()

    if args.reference_wm is not None:
        ref = torch.load(args.reference_wm, map_location=device)["system_dynamics_state_dict"]
        if args.warm_start:
            sd.load_state_dict(ref, strict=True)
            print("[fit] warm-started from reference WM.")
        elif args.warm_start_trunk or args.warm_start_member is not None:
            loaded = partial_warm_start(sd, ref, args.warm_start_member)
            print(f"[fit] partial warm start: {len(loaded)} tensors (trunks"
                  + (f" + reference head {args.warm_start_member}" if args.warm_start_member is not None else "; heads fresh") + ")")
        else:
            tmp = build()
            try:
                tmp.load_state_dict(ref, strict=True)
                print("[fit] architecture VERIFIED by strict reference load. Training from scratch.")
            except Exception as e:
                print(f"[fit] WARNING: reference WM strict load failed: {e}")
            del tmp

    set_state_loss(sd, args.state_loss)
    print(f"[fit] state loss = {args.state_loss}")

    if args.head_lr is None:
        optimizer = torch.optim.Adam(sd.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    else:
        head_params = [p_ for n_, p_ in sd.named_parameters() if n_.startswith(HEAD_PREFIXES)]
        other_params = [p_ for n_, p_ in sd.named_parameters() if not n_.startswith(HEAD_PREFIXES)]
        optimizer = torch.optim.Adam([{"params": other_params, "lr": args.lr},
                                      {"params": head_params, "lr": args.head_lr}], weight_decay=args.weight_decay)
        print(f"[fit] lr trunks {args.lr}, heads {args.head_lr}")
    loss_weights = {
        "state": 1.0,
        "sequence": 1.0,
        "bound": 1.0,
        "kl": 1.0,
        "extension": 1.0,
        "contact": 1.0,
        "termination": args.termination_loss_weight,
    }

    segs, total_rows, total_terms = read_segments(args.data, state_dim, action_dim, ext_dim, contact_dim, term_dim)
    if args.norm_stats is not None:
        s_mean, s_std, a_mean, a_std = load_normalizer(args.norm_stats, state_dim, action_dim)
        norm_sha = sha256_file(args.norm_stats)
        print(f"[fit] normalizer loaded from {args.norm_stats} (sha256 {norm_sha})")
    else:
        s_mean, s_std, a_mean, a_std = compute_normalizer(segs, state_dim, action_dim)

    if args.no_normalize:
        print("[fit] --no_normalize set: training on raw state/action.")
    else:
        print(f"[fit] z-score stats: s_std[:3]={s_std.flatten()[:3].tolist()} a_std[:3]={a_std.flatten()[:3].tolist()}")

    short_segments = [] if args.skip_short_segments else None
    all_windows = build_segment_windows(
        segs,
        state_dim,
        action_dim,
        contact_dim,
        term_dim,
        history_horizon,
        forecast_horizon,
        device,
        s_mean,
        s_std,
        a_mean,
        a_std,
        normalize=(not args.no_normalize),
        lazy=args.lazy_windows,
        skip_short=short_segments,
    )
    if short_segments:
        print(f"[fit] skipped {len(short_segments)} segment(s) shorter than {history_horizon + forecast_horizon} steps")

    Nw = all_windows.shape[0]
    seq_len = history_horizon + forecast_horizon

    startup_groups, startup_p, startup_shapes, startup_sizes = None, 0.0, [], None
    if args.startup_segments is not None:
        startup_names = json.loads(Path(args.startup_segments).read_text())["segments"]
        startup_groups = build_startup_groups(segs, startup_names, state_dim, action_dim, history_horizon,
                                              forecast_horizon, device, s_mean, s_std, a_mean, a_std,
                                              normalize=(not args.no_normalize))
        startup_shapes = list(startup_groups)
        startup_sizes = torch.tensor([startup_groups[k].shape[0] for k in startup_shapes], dtype=torch.float, device=device)
        S = int(startup_sizes.sum().item())
        startup_p = S / (S + Nw)
        print(f"[startup] {S} startup windows vs {Nw} standard windows -> startup minibatch probability {startup_p:.5f}")

    pos_w_val = args.termination_pos_weight if args.termination_pos_weight > 0 else (total_rows - total_terms) / max(total_terms, 1)
    pos_w = torch.tensor([pos_w_val], device=device)
    print(f"[fit] transition-level termination pos_weight={pos_w_val:.1f}")

    def _termination_loss_posweighted(self, termination_pred, termination_target):
        if termination_pred is None or termination_target is None:
            return torch.tensor(0.0, device=self.device)
        if self.prediction_type == "sequence":
            termination_pred = termination_pred[:, -1]
        return nn.BCEWithLogitsLoss(pos_weight=pos_w)(termination_pred, termination_target)

    sd.compute_termination_loss = types.MethodType(_termination_loss_posweighted, sd)

    # Provenance (plain python types only, so torch.load(weights_only=True) still works).
    data_root = Path(args.data)
    provenance = {
        "script": os.path.abspath(__file__),
        "script_sha256": sha256_file(os.path.abspath(__file__)),
        "argv": list(sys.argv),
        "args": dict(vars(args)),
        "git": git_info(os.path.dirname(os.path.abspath(__file__))),
        "rsl_rl_system_dynamics": sys.modules[SystemDynamicsEnsemble.__module__].__file__,
        "rsl_rl_git": git_info(os.path.dirname(sys.modules[SystemDynamicsEnsemble.__module__].__file__)),
        "data_dir": os.path.abspath(args.data),
        "manifest_csv": (data_root / "manifest.csv").read_text(),
        "data_files": [
            {"name": name, "steps": int(steps), "num_envs": int(ne), "rows": int(d.shape[0]),
             "realpath": os.path.realpath(data_root / f"{name}.csv"), "sha256": sha256_file(data_root / f"{name}.csv")}
            for name, steps, d, ne in segs
        ],
        "total_rows": int(total_rows),
        "total_real_terms": int(total_terms),
        "num_windows": int(Nw),
        "startup": (None if startup_groups is None else {
            "segments_json": os.path.abspath(args.startup_segments),
            "segments_json_sha256": sha256_file(args.startup_segments),
            "windows": int(startup_sizes.sum().item()), "shapes": len(startup_shapes), "probability": float(startup_p)}),
        "skipped_short_segments": list(short_segments or []),
        "seq_len": int(seq_len),
        "termination_pos_weight_used": float(pos_w_val),
        "ensemble_size": int(ensemble_size),
        "forecast_horizon": int(forecast_horizon),
        "init_mode": ("warm_start" if args.warm_start else "warm_start_trunk" if args.warm_start_trunk
                      else f"warm_start_member_{args.warm_start_member}" if args.warm_start_member is not None
                      else "scratch"),
        "normalizer_source": args.norm_stats if args.norm_stats is not None else "computed_from_data",
        "state_loss": args.state_loss,
        "runtime": runtime_identity(),
        "seed": args.seed,
        "versions": {"python": platform.python_version(), "torch": str(torch.__version__), "numpy": str(np.__version__), "pandas": str(pd.__version__)},
        "device": str(device),
        "cuda_device_name": torch.cuda.get_device_name(torch.device(device)) if str(device).startswith("cuda") else None,
        "host": platform.node(),
        "start_time_unix": t_wall_start,
    }
    extra_ckpt = {}
    if args.norm_stats is not None:
        extra_ckpt = {"norm_stats_path": os.path.abspath(args.norm_stats), "norm_stats_sha256": norm_sha}

    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    keys = ["state", "sequence", "bound", "kl", "extension", "contact", "termination"]
    t_start = time.time()

    s0 = 0
    a0 = state_dim
    e0 = a0 + action_dim
    c0 = e0 + ext_dim
    t0 = c0 + contact_dim

    n_startup, first_it = 0, 0
    ident = {**{k: v for k, v in vars(args).items() if k not in ("data", "output", "norm_stats", "startup_segments", "resume_state")},
             "script_sha256": provenance["script_sha256"], "data": [(d["name"], d["sha256"]) for d in provenance["data_files"]],
             "norm": extra_ckpt.get("norm_stats_sha256"), "startup": (provenance["startup"] or {}).get("segments_json_sha256")}
    state = load_training_state(args.resume_state, ident, sd, optimizer)
    if state is not None:
        first_it, n_startup, t_start = state["it"], state["n_startup"], time.time() - state["elapsed"]
        print(f"[fit] RESUMED after update {first_it} from {args.resume_state}", flush=True)
    for it in range(first_it, args.iterations):
        sums = {k: 0.0 for k in keys}
        nb = 0

        for _ in range(args.num_mini_batches):
            store, hist = all_windows, history_horizon
            if startup_groups is not None and torch.rand(1, device=device).item() < startup_p:
                g = int(torch.multinomial(startup_sizes, 1).item())
                hist, _f = startup_shapes[g]
                store = startup_groups[startup_shapes[g]]
                n_startup += 1
            ids = torch.randint(0, store.shape[0], (args.mini_batch_size,), device=device)
            sd.history_horizon = hist                   # one window shape per minibatch (D6 startup windows)
            chunks = max(args.grad_accum_chunks, 1)
            optimizer.zero_grad()
            for chunk_ids in ids.chunk(chunks):
                batch = store[chunk_ids]

                s_b = batch[:, :, s0:a0]
                a_b = batch[:, :, a0:e0]
                ext_b = None
                c_b = batch[:, :, c0:t0]
                term_b = batch[:, :, t0:t0 + term_dim]

                sd.reset()

                def w(weight, loss):
                    return weight * loss if loss is not None else 0.0

                if args.backward_per_head:
                    total = [0.0] * len(keys)
                    for i in range(ensemble_size):      # sd.compute_loss(bootstrap=True) head by head, same random draws
                        b = torch.randint(0, s_b.shape[0], (s_b.shape[0],), device=sd.device)
                        parts = (*sd.compute_state_loss(sd.state_heads[i], s_b[b], a_b[b]),
                                 *sd.compute_auxiliary_loss(sd.auxiliary_heads[i], s_b[b], a_b[b], None, c_b[b], term_b[b]))
                        (sum(w(loss_weights[k], x) for k, x in zip(keys, parts)) / ensemble_size / chunks).backward()
                        total = [t + x.detach() / ensemble_size for t, x in zip(total, parts)]
                    state_loss, sequence_loss, bound_loss, kl_loss, extension_loss, contact_loss, termination_loss = total
                    continue
                (
                    state_loss,
                    sequence_loss,
                    bound_loss,
                    kl_loss,
                    extension_loss,
                    contact_loss,
                    termination_loss,
                ) = sd.compute_loss(s_b, a_b, ext_b, c_b, term_b, bootstrap=True)

                loss = (
                    w(loss_weights["state"], state_loss)
                    + w(loss_weights["sequence"], sequence_loss)
                    + w(loss_weights["bound"], bound_loss)
                    + w(loss_weights["kl"], kl_loss)
                    + w(loss_weights["extension"], extension_loss)
                    + w(loss_weights["contact"], contact_loss)
                    + w(loss_weights["termination"], termination_loss)
                )
                (loss / chunks).backward()
            sd.history_horizon = history_horizon
            nn.utils.clip_grad_norm_(sd.parameters(), args.max_grad_norm)
            optimizer.step()

            def val(x):
                return x.item() if (x is not None and hasattr(x, "item")) else 0.0

            sums["state"] += val(state_loss)
            sums["sequence"] += val(sequence_loss)
            sums["bound"] += val(bound_loss)
            sums["kl"] += val(kl_loss)
            sums["extension"] += val(extension_loss)
            sums["contact"] += val(contact_loss)
            sums["termination"] += val(termination_loss)
            nb += 1

        if (it + 1) % args.log_interval == 0:
            m = {k: sums[k] / max(nb, 1) for k in keys}
            print(
                f"[fit] it {it+1}/{args.iterations} "
                f"state={m['state']:.4f} seq={m['sequence']:.4f} "
                f"contact={m['contact']:.4f} term={m['termination']:.4f} "
                f"kl={m['kl']:.4f} ({(time.time()-t_start)/(it+1):.2f}s/it)"
                + (f" startup_minibatches={n_startup}" if startup_groups is not None else "")
            )

        if (it + 1) % args.save_interval == 0 or (it + 1) == args.iterations:
            torch.save(
                {
                    "system_dynamics_state_dict": sd.state_dict(),
                    "iter": it + 1,
                    "state_mean": s_mean.cpu(),
                    "state_std": s_std.cpu(),
                    "action_mean": a_mean.cpu(),
                    "action_std": a_std.cpu(),
                    "normalized": (not args.no_normalize),
                    "segment_aware": True,
                    "total_rows": total_rows,
                    "total_real_terms": total_terms,
                    "num_windows": Nw,
                    **extra_ckpt,
                    "provenance": {**provenance, "saved_iter": it + 1, "save_time_unix": time.time()},
                },
                args.output,
            )
            if args.resume_state and it + 1 < args.iterations:
                save_training_state(args.resume_state, ident, sd, optimizer, it=it + 1, n_startup=n_startup, elapsed=time.time() - t_start)
                print(f"[fit] state saved after update {it + 1}", flush=True)

    if str(device).startswith("cuda"):
        print(f"[fit] cuda peak_allocated_mb={torch.cuda.max_memory_allocated(torch.device(device)) / 2**20:.0f} "
              f"peak_reserved_mb={torch.cuda.max_memory_reserved(torch.device(device)) / 2**20:.0f}")
    print(f"[fit] DONE -> {args.output}  rows={total_rows} real_terms={total_terms} windows={Nw}")


if __name__ == "__main__":
    main()
