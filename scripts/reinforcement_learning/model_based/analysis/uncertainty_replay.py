#!/usr/bin/env python3
"""T15 (#15) short-horizon uncertainty replay: one runner, one rollout cache, every candidate scored on the same rows.
CPU, numpy + torch only (no sklearn). Retrospective on saved pre-reset traces (ANYmal batches A and C).

Rollouts (from the same 32-row recorded history, checkpoint, normalization, command and action rule):
  P = 1 + heads paths are run together, 8 model steps each (steps 1, 4, 8 are read):
  path 0   ensemble-mean path: all heads predict from the shared imagined state, their mean is fed forward; the
           per-head predictions are kept (ang vel, gravity) for the per-component disagreement on this path;
  path 1+h head-driven path: head h feeds its own prediction (RWM-U imagination, one driving head per path).
  Step k (1-based) predicts the state of row t + k from rows t-31 .. t+k-1; t is the scoring row (last real row).
Actions after the history (the action at row t is always the recorded one):
  recorded  the recorded actions of rows t+1 .. t+7. NOT available at rollout time: diagnostic only. Always used for
            the prediction-error readout (the true next states belong to the recorded actions).
  policy    the frozen policy of the trace (policy_loop: checkpoint from the trace metadata or --policy, sha256 and
            reproduction checks) acts on each path's own imagined state, the recorded command of the scoring row t
            HELD over the rollout (no later command is read) and its own previous action. Available at rollout time.
            Used for every warning score when --actions policy.
  The warning scores use --actions (policy, or recorded flagged "diagnostic only"); the error readout uses recorded.
Components: tilt (degrees, from the gravity vector) and angular velocity (rad/s, physical).
  dis_mean/<c>/h<h>   disagreement of the heads on the mean path (tilt: std over heads of the predicted tilt; ang_vel:
                      sum over the 3 dims of the std over heads), averaged over steps 1..h
  dis_paths/<c>/h<h>  spread across the five head-driven paths' states at step h (same definitions)
  stock/h<h>          stock disagreement as the policy-training penalty computes it (SystemDynamicsEnsemble.forward:
                      sum over the 45 normalized dims of the std over heads, ddof 1) on each head-driven path, mean
                      over the driving paths (= expectation over the random driving head) and over steps 1..h
  vote/h<h>           instability rule per head-driven path at step h, fraction of heads that vote unstable (0..1)
  mean_rule/h<h>      the same rule on the ensemble-mean path at step h (0 / 1)
  cue/h<h>            fallback "predicted tilt + rotation": max over steps 1..h on the mean path of
                      max(tilt / tilt_threshold, tilt rate / rate_threshold); >= 1 where the rule fires
  probe               fallback short-horizon fall-risk probe: numpy logistic regression (L2) on imagination-available
                      features only (current tilt and |ang vel|; mean-path tilt, tilt rate and |ang vel| at steps 1, 4,
                      8); no disagreement inside. Label: a fall (terminated, not timed out) at lead 10..25 rows after t
  tilt_now            current body tilt at row t (recorded; also the current imagined state) - baseline
  cue_now             current tilt + rotation cue: max(tilt_now / tilt_threshold, tilt rate now / rate_threshold) from
                      the recorded gravity and angular velocity at row t, same rule as cue/h - baseline of the cues
  penalty_now         the deployed training penalty (envs/base.py: uncertainty_penalty_weight x epistemic_uncertainty
                      x step_dt; SystemDynamicsEnsemble.forward: sum over the 45 normalized dims of the std over heads,
                      ddof 1) for the step taken at row t: model step 1 from the recorded history (rows t-31 .. t,
                      recorded action at t), where every path has the same input - baseline of the training signal
  penalty_now+cue/h8  the proposed training signal: penalty_now + s x cue/h8, s = params.combined_scale (sd(penalty_now)
                      / sd(cue/h8) on dev rows without a fall in the label window; frozen with params)
  penalty_now+cue_now control (dev): penalty_now + s_c x cue_now, s_c = params.control_scale (sd(penalty_now) /
                      sd(cue_now) on the same rows): does the predicted cue add over the current state in the signal?
  stock+<X>           stock/h + scale x X (h = X's horizon; scale = sd(stock) / sd(X) on dev surviving rows); dev only
Instability rule (fixed on dev data): tilt > 30 deg OR tilt rate > r, tilt rate = d/dt of the tilt angle when the body
  turns with the predicted angular velocity (g_dot = g x w, body frame), deg/s; r = the --rate-quantile (0.9) of the
  mean-path tilt rate at step 1 on dev rows without a fall in the label window.
Rows and splits:
  episodes  per env, split by done; outcome fall (terminated, not timed out), timeout, or censored (trace end).
  split     dev / cal / fresh fixed per episode by sha256(seed : trace sha256 : env : episode) (default 0.5 / 0.25 /
            0.25); --fresh-trace makes every episode of a trace fresh. A dev run never builds, rolls out or reads a
            fresh row.
  grid      scoring rows every --stride rows counted back from the episode's last row, with 31 clean rows before.
            Fall episodes: lead L = last row - t >= 10 (detection zone L = 10..25; L > 25 rows are probe negatives).
            Other episodes: t <= last row - 25 (full follow-up; censored episodes are kept as surviving, flagged).
  pairs     (window readouts, dev episodes only) the C0 fall windows of the trace and their matched non-fall windows
            (c0_battery.fall_windows / match_nonfalls, seed 0, candidates restricted to dev episodes); scoring row
            t = window start + 25 - L for L in 10, 15, 20, 25 (fall and non-fall at the same offset).
Warning protocol (rollout horizon 1 / 4 / 8 model steps is kept apart from the lead time 10..25 rows before contact):
  unit      a fall unit = the detection-zone rows of one fall episode (max score); a surviving unit = all grid rows of
            a surviving episode (--unit episode, the episode-level false-alarm rate) or consecutive chunks of as many
            rows as the zone holds (--unit segment, equal exposure).
  threshold set on calibration surviving units of all sources pooled: alarm iff score > thr, thr = the
            (floor(target x n) + 1)-th largest unit max, so the calibration false-alarm rate is <= target.
  report    per source (batch A, batch C apart): realized false alarms on surviving units, pre-contact detection,
            detection at each lead, median lead time of the earliest alarm in the zone, AUROC; 95 % intervals from an
            episode-cluster bootstrap stratified by source.
Freeze and one-shot confirmation:
  freeze    writes a config JSON (candidate definitions with scale, rule, probe weights, horizon, thresholds from the
            calibration units at the target false-alarm rate, the pass rule against both baselines) and prints its sha256.
            freeze also records every trace read before it (dev run and scale calibration: sha256, splits read,
            per-episode content hashes of state / action / next_state), the planned fresh sources (--fresh-source
            NAME=SHA256 for the fresh split of a dev trace or a known new file, NAME=new:NOTE for a recording still to
            be made) with their planned actors (--fresh-actor), the calibration unit maxima (reference only),
            fa_tolerance (0.02 absolute), fa_match_tolerance (required) and min_episodes (fall, surviving). It
            refuses recorded actions (they are future information) and a baseline as a candidate.
  fresh     run --split fresh needs --config and --config-sha256 equal to the file's sha256; the model, branch set and
            rollout settings must match the config. The traces given must be exactly the planned fresh sources (none
            missing, none extra). A trace read before (by sha256) is refused as --fresh-trace and as a new recording;
            only its hashed fresh split, never rolled out, may be read. Any fresh episode whose content (sha256 of its
            state / action / next_state rows as float32; not the file, metadata or episode index) equals a dev / cal
            episode or another fresh episode of this read is refused. The ledger entry (fresh episode keys and
            contents) is written BEFORE scoring; a later fresh read of any of the same episodes, by key or by content
            (e.g. repackaged in another file), is refused. All frozen candidates are scored in one read.
            Before the ledger entry the read also refuses: an incomplete config, a code sha256 other than the frozen
            one, a policy whose sha256 differs from the planned actor (--fresh-actor at freeze; a dev trace's split
            uses the dev run's policy) or that fails its reproduction check.
            Coverage: each planned source needs >= min_episodes (fall, surviving) eligible episodes (fall units,
            surviving episodes with a unit), else that source and the candidate overall are INCONCLUSIVE.
            Baselines: penalty_now+X (a forecast cue X) vs penalty_now AND vs penalty_now+cue_now (it passes only by
            beating the same addition from the current state directly); penalty_now+cue_now vs penalty_now; a warning
            score vs cue_now and tilt_now (a warning question only).
            Rows: every score is read on the same rows (a grid row has its 31 history rows and >= 10 future rows in
            its episode, so horizons 1..8 never drop a row); table refuses a non-finite score and records the rows.
            PRIMARY: every threshold is the frozen one (calibration split only); fresh labels never move it. Detection,
            FA and AUROC of candidate and baseline are read on fresh units at their frozen thresholds. The candidate's
            realized FA must stay <= target + fa_tolerance (calibration transfer), else FAIL. A comparison is
            INCONCLUSIVE if the baseline's FA is over that limit or |FA candidate - FA baseline| > fa_match_tolerance.
            One-sided paired bootstrap p-values (every planned hypothesis, every covered source) get one Holm
            correction; a source passes if its FA check holds and every hypothesis is comparable and rejected; the
            candidate passes if every planned source passes.
            SECONDARY (reported, never a verdict): matched-rate detection, the candidate threshold chosen at the
            baseline's FA inside every bootstrap resample (matched_rate); its own Holm family.
Cache: rollouts are saved to <cache>/<key>.npz, key = sha256 of (model sha256, branch set, trace sha256, rows, horizon,
  actions, policy sha256, cache version); a rerun loads them.
Branch sets (#10 trunk probe; --branch-set), all read with the same rows, histories, actions, rollout geometry (mean
  path + one path per branch) and horizons:
  shared       the checkpoint as fitted: one recurrent state trunk, its heads (default).
  perturbed    member k = a copy of the frozen checkpoint whose recurrent STATE trunk weight matrices (state_base:
               GRU/LSTM weight_ih / weight_hh; biases, heads, auxiliary trunk + heads and normalization unchanged) get
               W += scale x std(W) x N(0, 1) drawn once from seed k (fixed for the whole branch, history warm-up
               included), with head k of the checkpoint (same head assignment as shared). Each member keeps its own
               memory. Scale 0 reproduces shared bit for bit. The scale comes from calibrate-scale (--scale-file).
  independent  separately fitted trunks (C1c: --wm a.pt,b.pt,...; c0_battery.ModelSet, each keeps its own memory;
               the normalizers must be equal).
calibrate-scale  healthy dev rows only (grid rows of surviving dev episodes), recorded actions: drift of the
  ensemble-mean path from the shared checkpoint's (tilt deg; ang vel RMS rad/s; mean over steps 1..8) relative to the
  shared checkpoint's own error on the same rows. Chosen scale = the largest grid scale such that it and every smaller
  grid scale keep max(relative drift over tilt, ang_vel) <= --cap (proposal 0.25). The file (and its sha256) goes
  into the dev report and the freeze config; freeze refuses a perturbed set without it. Also written: the sensitivity
  table (per scale: drift, error, stock and tilt / ang-vel spread on healthy and fall-zone dev rows, row AUROC of the
  spread). A spread increase alone is never a pass: the frozen pass rule (detection or AUROC vs both baselines) holds.
check-branches  can the independent fits be reused: load, heads, normalizer equal to the shared checkpoint's, trace
  eligibility (trace sha256 in a fit manifest, the checkpoint provenance or a JSON next to it), forward cost per step.
compare  side by side of several dev reports (one per branch set) on identical rows: error and disagreement by
  component on the dev windows, AUROC / detection at the matched false-alarm rate.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
for p in (str(HERE), str(HERE.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

import c0_battery as c0  # noqa: E402
from pre_reset_transitions import gather, sha256, validate_trace  # noqa: E402

CACHE_VERSION = 1
HISTORY = c0.HISTORY
H = 8
STEPS = (1, 4, 8)
LEADS = (10, 15, 20, 25)
LEAD_MIN, LEAD_MAX = 10, 25
COMPS = ("tilt", "ang_vel")
TILT_THR = 30.0
RATE_SOURCE = "recorded_state"
SPLIT_FRAC = (0.5, 0.25)            # dev, cal; the rest is fresh
BASE_TILT = "tilt_now"
BASE_CUE = "cue_now"
PENALTY = "penalty_now"
CUE = "cue/h8"
COMBINED = f"{PENALTY}+{CUE}"
CONTROL = f"{PENALTY}+{BASE_CUE}"   # 2 Dec review: same addition from the current state, no prediction
BASELINES = (BASE_TILT, BASE_CUE, PENALTY)
PLANNED = ((COMBINED, PENALTY), (CUE, BASE_CUE), (CUE, BASE_TILT),   # (a) policy-test comparison; (b) warning only
           (COMBINED, CONTROL), (CONTROL, PENALTY))                  # (c) control: prediction vs current state


# ---------------------------------------------------------------- branch sets (#10 hook)
BRANCH_SETS = ("shared", "perturbed", "independent")


def model_sha(wm_path):
    """sha256 of one checkpoint, or of the member hashes of a comma list."""
    paths = [x for x in str(wm_path).split(",") if x]
    return sha256(paths[0]) if len(paths) == 1 else hashlib.sha256(",".join(sha256(x) for x in paths).encode()).hexdigest()


def perturb_trunk(model, scale, seed):
    """W += scale x std(W) x N(0, 1) on the recurrent state trunk's weight matrices only, one generator per member."""
    g = torch.Generator().manual_seed(int(seed))
    with torch.no_grad():
        for name, w in sorted(model.state_base.named_parameters()):
            if "weight" in name:
                w.add_(float(scale) * w.std() * torch.randn(w.shape, generator=g))
    return model


def perturbed_set(model, scale, seeds):
    """Member k = copy of the checkpoint with a perturbed state trunk (seed seeds[k]) and head k."""
    members = []
    for k, seed in enumerate(seeds):
        m = copy.deepcopy(model)
        m.state_heads = torch.nn.ModuleList([m.state_heads[k]])
        m.auxiliary_heads = torch.nn.ModuleList([m.auxiliary_heads[k]])
        m.ensemble_size = 1
        members.append(perturb_trunk(m, scale, seed))
    return c0.ModelSet(members)


def load_branch_set(wm, kind="shared", scale=0.0, seeds=None, calibration=None):
    """-> model (forward_all-compatible: ensemble_size, reset), contract, description (goes into the cache key)."""
    from analyse_transition_fidelity import load_model
    paths = [x for x in str(wm).split(",") if x]
    if kind == "independent":
        if len(paths) < 2:
            raise ValueError("independent branch set: give two or more checkpoints, a.pt,b.pt,...")
        model, contract, _ = c0.load_models(",".join(paths))
        return model, contract, dict(kind=kind, members=[sha256(x) for x in paths])
    if len(paths) != 1:
        raise ValueError(f"branch set {kind!r} takes one checkpoint")
    model, contract = load_model(Path(paths[0]))
    if kind == "shared":
        return model, contract, dict(kind=kind)
    if kind != "perturbed":
        raise ValueError(f"branch set must be one of {BRANCH_SETS}")
    seeds = [int(x) for x in (range(model.ensemble_size) if seeds is None else seeds)]
    if len(seeds) != model.ensemble_size:
        raise ValueError(f"{len(seeds)} seeds for {model.ensemble_size} heads")
    return perturbed_set(model, scale, seeds), contract, dict(
        kind=kind, scale=float(scale), seeds=seeds, calibration=calibration,
        perturbed="state trunk weight matrices, W += scale * std(W) * N(0,1); head k on member k")


# ---------------------------------------------------------------- physics
def tilt_deg(g):
    """Tilt angle (deg) of a physical gravity vector [..., 3]: atan2(|g_xy|, -g_z) (as c0_battery.tilt_deg)."""
    return np.degrees(np.arctan2(np.linalg.norm(g[..., :2], axis=-1), -g[..., 2]))


def tilt_rate(g, w, dt=1e-3):
    """d tilt / dt in deg/s when the body turns with angular velocity w (body frame): g_dot = g x w."""
    return (tilt_deg(g + dt * np.cross(g, w)) - tilt_deg(g)) / dt


# ---------------------------------------------------------------- rows
def episodes(trace):
    """[(env, k, first row, last row, outcome)]; outcome fall / timeout / censored."""
    done, T = trace["done"], trace["done"].shape[0]
    fall = done & trace["terminated"] & ~trace["time_out"]
    out = []
    for n in range(done.shape[1]):
        ends = np.flatnonzero(done[:, n]).tolist()
        if not ends or ends[-1] != T - 1:
            ends.append(T - 1)
        s = 0
        for k, e in enumerate(ends):
            out.append((n, k, s, e, "fall" if fall[e, n] else "timeout" if done[e, n] else "censored"))
            s = e + 1
    return out


def split_of(trace_sha, n, k, seed=0, frac=SPLIT_FRAC):
    u = int(hashlib.sha256(f"{seed}:{trace_sha}:{n}:{k}".encode()).hexdigest()[:12], 16) / 16 ** 12
    return "dev" if u < frac[0] else "cal" if u < frac[0] + frac[1] else "fresh"


def grid_rows(trace, name, trace_sha, splits, stride=5, seed=0, all_fresh=False):
    """Scoring rows of the episodes whose split is in `splits`. Dict of arrays [R]."""
    rec = []
    for n, k, s, e, outcome in episodes(trace):
        sp = "fresh" if all_fresh else split_of(trace_sha, n, k, seed)
        if sp not in splits:
            continue
        first = e - LEAD_MIN if outcome == "fall" else e - LEAD_MAX
        for t in range(first, s + HISTORY - 1 - 1, -stride):
            lead = e - t if outcome == "fall" else -1
            label = int(LEAD_MIN <= lead <= LEAD_MAX)
            rec.append((t, n, f"{name}/{n}/{k}", f"{trace_sha[:16]}/{n}/{k}", outcome, lead, sp, label))
    cols = list(zip(*rec)) if rec else [()] * 8
    keys = ("t", "n", "episode", "episode_key", "outcome", "lead", "split", "label")
    out = {k: np.asarray(v) for k, v in zip(keys, cols)}
    out["t"], out["n"], out["lead"], out["label"] = (out[k].astype(int) for k in ("t", "n", "lead", "label"))
    out["source"] = np.full(len(out["t"]), name)
    return out


def pair_rows(trace, name, trace_sha, seed=0, leads=LEADS):
    """C0 fall windows of dev episodes and matched dev non-fall windows. {lead: (fall origins, nonfall origins)},
    clusters (fall, nonfall)."""
    ep = c0.episode_index(trace["done"])
    is_dev = lambda o: np.array([split_of(trace_sha, n, ep[t, n], seed) == "dev" for t, n in o], bool)
    falls, _ = c0.fall_windows(trace)
    falls = falls[is_dev(falls)] if len(falls) else falls
    cand = c0.nonfall_candidates(trace["done"])
    cand = cand[is_dev(cand)] if len(cand) else cand
    if not len(falls):
        return {}, (np.array([]), np.array([]))
    non, _ = c0.match_nonfalls(trace, falls, cand, seed)
    out = {}
    for L in leads:
        off = np.array([c0.HORIZON - 1 - L, 0])
        out[L] = (falls + off, non + off)
    cl = lambda o: np.array([f"{name}/{n}/{ep[t, n]}" for t, n in o])
    return out, (cl(falls), cl(non))


# ---------------------------------------------------------------- rollouts
def _norm(trace, origins, lo, hi, key, st):
    return (torch.from_numpy(gather(trace[key], origins, lo, hi)).float() - st[f"{key}_mean"]) / st[f"{key}_std"]


@torch.no_grad()
def rollout(model, stats, trace, origins, actions="recorded", policy=None, builder=None, batch=512):
    """origins [W, 2] (t, n). Returns numpy arrays:
    fed [H, P, W, 45] fed (predicted) states, normalized; P = 1 + heads (0: mean path, 1 + h: head h drives);
    u_sum [H, P, W] stock disagreement on each path; mean_heads [H, heads, W, 6] each head's ang vel + gravity
    prediction on the mean path (normalized); now [W, 45] the recorded state at row t."""
    heads = model.ensemble_size
    P = heads + 1
    parts = []
    for b in range(0, len(origins), batch):
        o = origins[b:b + batch]
        W = len(o)
        xs = _norm(trace, o, -31, 1, "state", stats)
        xa = _norm(trace, o, -31, H, "action", stats)                     # rows t-31 .. t+H-1
        if actions == "policy":
            cmd = torch.from_numpy(trace["command"][o[:, 0], o[:, 1]]).float().repeat(P, 1)   # row t, held
        model.reset()
        x, a = xs.repeat(P, 1, 1), xa[:, :HISTORY].repeat(P, 1, 1)
        last_a = xa[:, HISTORY - 1].repeat(P, 1)
        fed_k, u_k, mh_k = [], [], []
        for k in range(H):
            m = c0.forward_all(model, x, a)[0].view(heads, P, W, 45)
            spread = m.std(0)
            spread[(m == m[:1]).all(0)] = 0                                 # identical heads: exactly 0
            fed = torch.cat([m[:, 0].mean(0, keepdim=True), m[torch.arange(heads), 1 + torch.arange(heads)]])
            fed_k.append(fed.numpy())
            u_k.append(spread.sum(-1).numpy())
            mh_k.append(m[:, 0, :, 3:9].numpy())
            if k + 1 < H:
                flat = fed.reshape(P * W, 45)
                if actions == "policy":
                    a_phys = policy(builder(flat, last_a, cmd))
                    last_a = (a_phys - stats["action_mean"]) / stats["action_std"]
                else:
                    last_a = xa[:, HISTORY + k].repeat(P, 1)
                x, a = flat[:, None], last_a[:, None]
        parts.append(dict(fed=np.stack(fed_k), u_sum=np.stack(u_k), mean_heads=np.stack(mh_k), now=xs[:, -1].numpy()))
    model.reset()
    if not parts:
        return dict(fed=np.zeros((H, P, 0, 45), np.float32), u_sum=np.zeros((H, P, 0), np.float32),
                    mean_heads=np.zeros((H, heads, 0, 6), np.float32), now=np.zeros((0, 45), np.float32))
    return {k: np.concatenate([p[k] for p in parts], axis=0 if k == "now" else 2) for k in parts[0]}


def cache_path(cache, key):
    return Path(cache) / (hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:24] + ".npz")


def cached_rollout(cache, key, fn):
    """Load <cache>/<sha256(key)>.npz or compute fn() and save it. Returns (arrays, hit)."""
    path = cache_path(cache, key)
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files if k != "key"}, True
    out = fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, key=np.array(json.dumps(key, sort_keys=True)), **out)
    tmp.replace(path)
    return out, False


# ---------------------------------------------------------------- features and scores
def derive(ro, stats, dt, *, recorded_state=None):
    """Physical quantities of a rollout: tilt / rate / w per path and step, spreads, stock disagreement."""
    sm, ss = (np.asarray(stats[k], np.float64) for k in ("state_mean", "state_std"))
    phys = ro["fed"] * ss + sm                                         # [H, P, W, 45]
    g, w = phys[..., 6:9], phys[..., 3:6]
    mh = ro["mean_heads"] * ss[3:9] + sm[3:9]                          # [H, heads, W, 6]
    now = ro["now"] * ss + sm if recorded_state is None else np.asarray(recorded_state, dtype=np.float64)
    sd = _sd
    return dict(tilt=tilt_deg(g), rate=tilt_rate(g, w), wn=np.linalg.norm(w, axis=-1), w=w,
                tilt_now=tilt_deg(now[:, 6:9]), wn_now=np.linalg.norm(now[:, 3:6], axis=-1),
                rate_now=tilt_rate(now[:, 6:9], now[:, 3:6]),
                penalty_now=ro["u_sum"][0, 0],       # step 1 from the recorded history: every path has the same input
                dis_mean={"tilt": sd(tilt_deg(mh[..., 3:6]), 1), "ang_vel": sd(mh[..., 0:3], 1).sum(-1)},
                dis_paths={"tilt": sd(tilt_deg(g[:, 1:]), 1), "ang_vel": sd(w[:, 1:], 1).sum(-1)},
                stock=ro["u_sum"][:, 1:].mean(1))


def _sd(x, ax):
    """std over heads / paths (ddof 1); exactly 0 where all are equal (not float noise ~1e-14)."""
    s = x.std(ax, ddof=1)
    s[(x == np.take(x, [0], ax)).all(ax)] = 0
    return s


def unstable(tilt, rate, rule):
    return (tilt > rule["tilt_deg"]) | (rate > rule["rate_deg_s"])


def probe_features(d):
    cols = [d["tilt_now"], d["wn_now"]]
    for h in STEPS:
        cols += [d["tilt"][h - 1, 0], d["rate"][h - 1, 0], d["wn"][h - 1, 0]]
    return np.column_stack(cols)


PROBE_NAMES = ["tilt_now", "absw_now"] + [f"{q}_mean_s{h}" for h in STEPS for q in ("tilt", "tilt_rate", "absw")]


def fit_logistic(X, y, l2=1e-2, iters=50):
    """L2 logistic regression by Newton steps on standardized features (bias not penalized)."""
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Z = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    w, R = np.zeros(Z.shape[1]), np.eye(Z.shape[1]) * l2
    R[0, 0] = 0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Z @ w))
        step = np.linalg.solve(Z.T @ (Z * (p * (1 - p))[:, None]) + R + 1e-9 * np.eye(len(w)), Z.T @ (p - y) + R @ w)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return dict(mean=mu.tolist(), std=sd.tolist(), w=w.tolist(), l2=l2, features=PROBE_NAMES)


def logistic(model, X):
    Z = (X - np.asarray(model["mean"])) / np.asarray(model["std"])
    w = np.asarray(model["w"])
    return 1 / (1 + np.exp(-(w[0] + Z @ w[1:])))


def additions(d, rule):
    """Imagination-available additions (without probe) {name: [W]}."""
    out = {}
    for h in STEPS:
        for c in COMPS:
            out[f"dis_mean/{c}/h{h}"] = d["dis_mean"][c][:h].mean(0)
            out[f"dis_paths/{c}/h{h}"] = d["dis_paths"][c][h - 1]
        out[f"vote/h{h}"] = unstable(d["tilt"][h - 1, 1:], d["rate"][h - 1, 1:], rule).mean(0)
        out[f"mean_rule/h{h}"] = unstable(d["tilt"][h - 1, 0], d["rate"][h - 1, 0], rule).astype(float)
        out[f"cue/h{h}"] = np.maximum(d["tilt"][:h, 0] / rule["tilt_deg"], d["rate"][:h, 0] / rule["rate_deg_s"]).max(0)
    return out


def horizon_of(name):
    return int(name.rsplit("/h", 1)[1]) if "/h" in name else H


def all_scores(d, params):
    """Every score {name: [W]} from derived quantities and the dev-fixed parameters (rule, scales, probe)."""
    rule = params["rule"]
    out = {BASE_TILT: d["tilt_now"], PENALTY: d["penalty_now"],
           BASE_CUE: np.maximum(d["tilt_now"] / rule["tilt_deg"], d["rate_now"] / rule["rate_deg_s"])}
    for h in STEPS:
        out[f"stock/h{h}"] = d["stock"][:h].mean(0)
    add = additions(d, params["rule"])
    if params.get("probe"):
        add["probe"] = logistic(params["probe"], probe_features(d))
    out.update(add)
    for name, x in add.items():
        if name in params.get("scales", {}):
            out[f"stock+{name}"] = out[f"stock/h{horizon_of(name)}"] + params["scales"][name] * x
    if params.get("combined_scale"):                     # absent in dev reports before 2 Dec (v2): not computed
        out[COMBINED] = d["penalty_now"] + params["combined_scale"]["scale"] * add[CUE]
    if params.get("control_scale"):                      # absent in dev reports before the v4 rerun (2 Dec)
        out[CONTROL] = d["penalty_now"] + params["control_scale"]["scale"] * out[BASE_CUE]
    return out


def baselines_of(name):
    """penalty_now + X (a training signal) vs the deployed penalty and, for a forecast X, vs the same addition from
    the current state (penalty_now+cue_now); stock + X vs stock (dev only); a warning score vs the current tilt +
    rotation cue and the current tilt."""
    if name == CONTROL:
        return [PENALTY]
    if name.startswith(PENALTY + "+"):
        return [PENALTY, CONTROL]
    if name.startswith("stock+"):
        return [f"stock/h{horizon_of(name.removeprefix('stock+'))}", BASE_TILT]
    return [BASE_CUE, BASE_TILT]


# ---------------------------------------------------------------- statistics
def auroc(pos, neg, wp=None, wn=None):
    """P(pos > neg) + 0.5 P(tie), with optional weights (bootstrap multiplicities)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float("nan")
    wp = np.ones(len(pos)) if wp is None else wp
    wn = np.ones(len(neg)) if wn is None else wn
    order = np.argsort(neg)
    ns, cw = neg[order], np.concatenate([[0.0], np.cumsum(wn[order])])
    lo, hi = np.searchsorted(ns, pos, "left"), np.searchsorted(ns, pos, "right")
    den = wp.sum() * wn.sum()
    return float((wp * (cw[lo] + 0.5 * (cw[hi] - cw[lo]))).sum() / den) if den > 0 else float("nan")


def threshold_at_fa(neg_max, target):
    """Alarm iff score > thr; thr = the (floor(target n) + 1)-th largest value, so the false-alarm rate is <= target
    (= target without ties)."""
    s = np.sort(np.asarray(neg_max, float))[::-1]
    k = int(np.floor(target * len(s) + 1e-9))
    return float(s[k]) if k < len(s) else float("-inf")


def holm(pvals, alpha=0.05):
    """Holm step-down: reject[i] for the sorted p-values while p_(j) <= alpha / (m - j)."""
    p = np.asarray(pvals, float)
    rej = np.zeros(len(p), bool)
    for j, i in enumerate(np.argsort(p)):
        if p[i] > alpha / (len(p) - j):
            break
        rej[i] = True
    return rej


def units(rows, unit):
    """Fall units (zone rows of each fall episode) and surviving units. -> dict(idx [U] index arrays, pos [U] bool,
    episode [U], source [U], lead [U] per-row leads)."""
    zone = (rows["outcome"] == "fall") & (rows["lead"] >= LEAD_MIN) & (rows["lead"] <= LEAD_MAX)
    n_zone = len(range(LEAD_MIN, LEAD_MAX + 1, max(1, int(rows.get("stride", 5)))))
    idx, pos, ep = [], [], []
    for e in np.unique(rows["episode"]):
        r = np.flatnonzero(rows["episode"] == e)
        if rows["outcome"][r[0]] == "fall":
            z = r[zone[r]]
            if len(z):
                idx.append(z), pos.append(True), ep.append(e)
        else:
            r = r[np.argsort(rows["t"][r])]
            chunks = [r] if unit == "episode" else [r[i:i + n_zone] for i in range(0, len(r) - n_zone + 1, n_zone)]
            for c in chunks:
                idx.append(c), pos.append(False), ep.append(e)
    src = np.array([rows["source"][i[0]] for i in idx]) if idx else np.array([])
    return dict(idx=idx, pos=np.array(pos, bool), episode=np.array(ep), source=src)


def unit_max(score, U):
    if not U["idx"]:
        return np.array([])
    cat = np.concatenate(U["idx"])
    off = np.cumsum([0] + [len(i) for i in U["idx"][:-1]])
    return np.maximum.reduceat(score[cat], off)


def protocol(score, rows, U, thr):
    """Point metrics of one score: fa, det, auroc, det by lead, median lead of the earliest alarm in the zone."""
    m = unit_max(score, U)
    p, n = U["pos"], ~U["pos"]
    mean = lambda x: float(np.mean(x)) if len(x) else float("nan")
    out = dict(fa=mean(m[n] > thr), det=mean(m[p] > thr), auroc=auroc(m[p], m[n]))
    leads = [rows["lead"][U["idx"][j]][score[U["idx"][j]] > thr] for j in np.flatnonzero(p)]
    leads = np.array([x.max() for x in leads if len(x)], float)
    out["lead_median"] = float(np.median(leads)) if len(leads) else float("nan")
    for L in LEADS:
        at = [score[i][rows["lead"][i] == L] for i in (U["idx"][j] for j in np.flatnonzero(p))]
        out[f"det_L{L}"] = mean([bool((x > thr).any()) for x in at if len(x)])
    return out


def boot_metrics(m, pos, thr, W):
    """fa, det, auroc of unit maxima m under bootstrap multiplicities W [n_boot, units]."""
    a, neg = (m > thr).astype(float), ~pos
    with np.errstate(invalid="ignore", divide="ignore"):
        fa = (W[:, neg] * a[neg]).sum(1) / W[:, neg].sum(1)
        det = (W[:, pos] * a[pos]).sum(1) / W[:, pos].sum(1)
    return dict(fa=fa, det=det, auroc=np.array([auroc(m[pos], m[neg], w[pos], w[neg]) for w in W]))


def cluster_weights(U, n_boot, seed):
    """Episode-cluster bootstrap stratified by source: [n_boot, units] multiplicities (shared by every score)."""
    rng = np.random.default_rng(seed)
    w = np.zeros((n_boot, len(U["pos"])))
    for s in np.unique(U["source"]):
        eps = np.unique(U["episode"][U["source"] == s])
        inv = {e: i for i, e in enumerate(eps)}
        cnt = np.stack([np.bincount(rng.integers(0, len(eps), len(eps)), minlength=len(eps)) for _ in range(n_boot)])
        cols = np.flatnonzero(U["source"] == s)
        w[:, cols] = cnt[:, [inv[e] for e in U["episode"][cols]]]
    return w


def ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))] if len(x) else [float("nan")] * 2


def table(scores, rows, unit, thr, names, n_boot, seed):
    """Per source: {name: metrics with intervals}, the bootstrap draws of det / auroc / fa for the pass rule, and
    {source: (row mask, units, bootstrap weights)}."""
    res, draws, aux = {}, {}, {}
    bad = [n for n in names if len(scores[n]) != len(rows["t"]) or not np.isfinite(scores[n]).all()]
    if bad:                                          # a NaN row would drop out of one score only: unequal coverage
        raise ValueError(f"scores not defined on every row: {bad}")
    for src in np.unique(rows["source"]):
        sel = rows["source"] == src
        sub = {k: v[sel] for k, v in rows.items() if isinstance(v, np.ndarray) and len(v) == len(sel)}
        U = units(dict(sub, stride=rows.get("stride", 5)), unit)
        W = cluster_weights(U, n_boot, seed)
        aux[src] = (sel, U, W)
        res[src] = dict(rows=int(sel.sum()), fall_units=int(U["pos"].sum()), surviving_units=int((~U["pos"]).sum()),
                        surviving_episodes=int(len(np.unique(U["episode"][~U["pos"]]))))
        for name in names:
            s = scores[name][sel]
            point = protocol(s, sub, U, thr[name])
            draws[src, name] = boot_metrics(unit_max(s, U), U["pos"], thr[name], W)
            res[src][name] = dict(point, threshold=thr[name], **{f"{k}_ci": ci(draws[src, name][k])
                                                               for k in ("det", "auroc", "fa")})
    return res, draws, aux


# ---------------------------------------------------------------- loading
def branch_spec(branch, wm_path):
    """"shared" | dict(kind, scale, seeds, scale_file) -> load_branch_set kwargs (a scale file sets scale + seeds)."""
    spec = dict(kind=branch) if isinstance(branch, str) else dict(branch)
    f = spec.pop("scale_file", None)
    if f:
        cal = json.loads(Path(f).read_text())
        if cal.get("model_sha256") != model_sha(wm_path):
            raise ValueError(f"{f} was calibrated on another checkpoint")
        spec.update(scale=cal["scale"], seeds=cal["seeds"], calibration=dict(file=str(f), sha256=sha256(f), cap=cal["cap"]))
    return spec


def load_inputs(wm, traces, branch="shared"):
    wm_path = wm.split(":")[0]
    model, contract, branch_desc = load_branch_set(wm_path, **branch_spec(branch, wm_path))
    stats = {k: v.float() for k, v in contract.statistics.items()}
    data = {}
    for name, path in traces:
        with np.load(path, allow_pickle=False) as z:
            meta = validate_trace(z)
            data[name] = dict({k: z[k] for k in z.files if k != "metadata"}, _meta=meta, _sha=sha256(path))
    return model, stats, branch_desc, data


def eligible(traces_sha, manifest):
    if not manifest:
        return {n: True for n in traces_sha}
    from c0_components import manifest_hashes
    used = set().union(*(manifest_hashes(m) for m in str(manifest).split(",") if m))
    return {n: s not in used for n, s in traces_sha.items()}


def policy_for(name, tr, stats, overrides, seed=0):
    import policy_loop
    meta = tr["_meta"]
    pol = policy_loop.resolve_policy(name, meta, overrides)
    builder = policy_loop.ObservationBuilder(policy_loop.env_name_from_meta(meta), stats)
    checks = policy_loop.policy_checks(name, tr, meta, pol, builder, stats, seed=seed)
    return pol, builder, dict(pol.describe(), checks=checks)


def rollout_key(tr, origins, mode, pol, base_key):
    key = dict(base_key, trace=tr["_sha"], rows=hashlib.sha256(np.ascontiguousarray(origins, np.int64).tobytes()).hexdigest(),
               actions=mode, policy=pol[2]["sha256"] if (mode == "policy" and pol) else None)
    if mode == "policy":
        key["command"] = "held at the scoring row"        # new key: policy rollouts before this fix are not reused
    return key


def rollouts(model, stats, tr, name, origins, mode, pol, cache, base_key):
    key = rollout_key(tr, origins, mode, pol, base_key)
    fn = lambda: rollout(model, stats, tr, origins, mode, *(pol[:2] if mode == "policy" else (None, None)))
    ro, hit = cached_rollout(cache, key, fn)
    print(f"[t15] {name}: {len(origins)} rows, {mode} actions, cache {'hit' if hit else 'written'}", flush=True)
    return ro


def _cat_rows(parts):
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]} if parts else {}


def _cat_derived(parts):
    out = {}
    for k in parts[0]:
        if isinstance(parts[0][k], dict):
            out[k] = {c: np.concatenate([p[k][c] for p in parts], -1) for c in parts[0][k]}
        else:
            out[k] = np.concatenate([p[k] for p in parts], 2 if k == "w" else -1)      # the window axis
    return out


def grid_scores(model, stats, data, splits, settings, pols, cache, base_key, fresh_traces=()):
    rows, ds = [], []
    for name, tr in data.items():
        r = grid_rows(tr, name, tr["_sha"], splits, settings["stride"], settings["split_seed"], name in fresh_traces)
        if not len(r["t"]):
            continue
        assert set(np.unique(r["split"])) <= set(splits), "row outside the requested splits"
        o = np.column_stack([r["t"], r["n"]])
        ro = rollouts(model, stats, tr, name, o, settings["actions"], pols.get(name), cache, base_key)
        rows.append(r)
        ds.append(derive(ro, stats, tr["_meta"]["step_dt"], recorded_state=tr["state"][r["t"], r["n"]]))
    return _cat_rows(rows), (_cat_derived(ds) if ds else None)


# ---------------------------------------------------------------- window (pair) readouts, dev only
def pair_readouts(model, stats, data, settings, params, pols, cache, base_key, n_boot, seed):
    out = {}
    for name, tr in data.items():
        pr, (cf, cn) = pair_rows(tr, name, tr["_sha"], settings["split_seed"])
        if not pr:
            out[name] = dict(pairs=0)
            continue
        res = dict(pairs=int(len(cf)), leads={})
        for L, (of, on) in pr.items():
            o = np.concatenate([of, on])
            W = len(of)
            now = tr["state"][o[:, 0], o[:, 1]]
            rec = derive(rollouts(model, stats, tr, f"{name} pairs L{L}", o, "recorded", None, cache, base_key),
                         stats, tr["_meta"]["step_dt"], recorded_state=now)
            warn = rec if settings["actions"] == "recorded" else derive(
                rollouts(model, stats, tr, f"{name} pairs L{L}", o, settings["actions"], pols.get(name), cache, base_key),
                stats, tr["_meta"]["step_dt"], recorded_state=now)
            res["leads"][L] = lead_readout(rec, warn, tr, o, W, stats, params, cf, cn, n_boot, seed)
        out[name] = res
    return out


def errors(d, tr, o, stats):
    """Recorded-action prediction error of the ensemble-mean path vs the recorded next states, per step [H, W]."""
    y = gather(tr["next_state"], o, 0, H).astype(np.float64)                       # [W, H, 45] physical
    return dict(tilt=np.abs(d["tilt"][:, 0] - tilt_deg(y[..., 6:9]).T),
                ang_vel=np.sqrt(((d["w"][:, 0] - y[..., 3:6].transpose(1, 0, 2)) ** 2).mean(-1)))


def lead_readout(rec, warn, tr, o, W, stats, params, cf, cn, n_boot, seed):
    rule = params["rule"]
    f, n = slice(0, W), slice(W, 2 * W)
    strata = np.zeros(W)
    res = dict(votes={}, mean_rule_vs_vote={}, error_vs_disagreement={}, auroc={})
    for h in STEPS:
        v = unstable(warn["tilt"][h - 1, 1:], warn["rate"][h - 1, 1:], rule).sum(0)
        mr = unstable(warn["tilt"][h - 1, 0], warn["rate"][h - 1, 0], rule)
        heads = warn["tilt"].shape[1] - 1
        res["votes"][f"h{h}"] = dict(fall=np.bincount(v[f], minlength=heads + 1).tolist(),
                                     nonfall=np.bincount(v[n], minlength=heads + 1).tolist(),
                                     confident_miss_falls=int((v[f] == 0).sum()), all_unstable_nonfalls=int((v[n] == heads).sum()))
        res["mean_rule_vs_vote"][f"h{h}"] = dict(
            mean_rule_fall=int(mr[f].sum()), mean_rule_nonfall=int(mr[n].sum()),
            falls_mean_stable_majority_unstable=int((~mr[f] & (v[f] > heads / 2)).sum()),
            falls_mean_unstable_majority_stable=int((mr[f] & (v[f] <= heads / 2)).sum()))
    err = errors(rec, tr, o, stats)
    for c in COMPS:
        for h in STEPS:
            e, u = err[c][:h].mean(0), rec["dis_mean"][c][:h].mean(0)
            med_u, p90_e = np.median(u[n]), np.percentile(e[n], 90)
            agree, wrong = u <= med_u, e > p90_e
            cls = lambda s: dict(agree_accurate=float((agree[s] & ~wrong[s]).mean()), agree_wrong=float((agree[s] & wrong[s]).mean()),
                                 disagree=float((~agree[s]).mean()))
            bf, bn = c0.pair_bootstrap(np.column_stack([e[f], u[f]]), np.column_stack([e[n], u[n]]), strata, cf, cn,
                                       n_boot, seed)
            res["error_vs_disagreement"][f"{c}/h{h}"] = dict(
                error_fall=float(e[f].mean()), error_nonfall=float(e[n].mean()), error_diff_ci=ci(bf[:, 0] - bn[:, 0]),
                dis_fall=float(u[f].mean()), dis_nonfall=float(u[n].mean()), dis_diff_ci=ci(bf[:, 1] - bn[:, 1]),
                spearman_fall=c0.spearman(u[f], e[f]), spearman_nonfall=c0.spearman(u[n], e[n]),
                classes_fall=cls(f), classes_nonfall=cls(n), thresholds=dict(dis_nonfall_median=float(med_u),
                                                                              error_nonfall_p90=float(p90_e)))
    sc = all_scores(warn, params)
    for name, s in sc.items():
        res["auroc"][name] = auroc(s[f], s[n])
    return res


# ---------------------------------------------------------------- dev run
def dev_params(rows, d, rate_q, probe_l2):
    dev = rows["split"] == "dev"
    neg = dev & (rows["label"] == 0)
    rates = d["rate_now"][neg]
    if not len(rates) or not np.isfinite(rates).all():
        raise ValueError("rate calibration needs finite recorded tilt rates on dev rows without a fall in the label window")
    rate_deg_s = float(np.quantile(rates, rate_q))
    if rate_deg_s <= 0:
        raise ValueError("the recorded tilt-rate quantile must be positive to scale the cues")
    rule = dict(tilt_deg=TILT_THR, rate_deg_s=rate_deg_s, rate_quantile=rate_q, rate_source=RATE_SOURCE,
                fixed_on="recorded tilt rates on dev grid rows without a fall in the label window")
    params = dict(rule=rule, scales={})
    X, y = probe_features(d), rows["label"]
    params["probe"] = fit_logistic(X[dev], y[dev], probe_l2) if len(np.unique(y[dev])) == 2 else None
    add = additions(d, rule)
    if params["probe"]:
        add["probe"] = logistic(params["probe"], X)
    for name, x in add.items():
        if name == "probe":
            continue
        sx = x[neg].std()
        params["scales"][name] = float(d["stock"][:horizon_of(name)].mean(0)[neg].std() / sx) if sx > 0 else 0.0
    sx = add[CUE][neg].std()
    params["combined_scale"] = dict(
        score=COMBINED, cue=CUE, scale=float(d["penalty_now"][neg].std() / sx) if sx > 0 else 0.0,
        rule="s = sd(penalty_now) / sd(cue/h8) on dev grid rows without a fall in the label window (equal spread); "
             "a policy penalty must use this s with the training penalty weight on the sum")
    cue_now = np.maximum(d["tilt_now"] / rule["tilt_deg"], d["rate_now"] / rule["rate_deg_s"])
    sc = cue_now[neg].std()
    params["control_scale"] = dict(
        score=CONTROL, cue=BASE_CUE, scale=float(d["penalty_now"][neg].std() / sc) if sc > 0 else 0.0,
        rule="s_c = sd(penalty_now) / sd(cue_now) on the same rows (equal spread); control for the combined score")
    return params


def recorded_rate_rule(params):
    rule = params["rule"]
    if rule.get("rate_source") != RATE_SOURCE:
        raise ValueError("rerun dev to calibrate the tilt-rate threshold on recorded states")
    return rule


def episode_content(trace, n, s, e):
    """sha256 of one episode's state, action and next_state rows (as little-endian float32): the same episode in
    another file, under other metadata, another env / episode index or another float dtype has the same hash."""
    h = hashlib.sha256()
    for k in ("state", "action", "next_state"):
        h.update(np.ascontiguousarray(trace[k][s:e + 1, n], "<f4").tobytes())
    return h.hexdigest()


def contents(trace, splits, split_seed, all_fresh=False):
    """Content hashes of the episodes of `trace` in `splits` (one per episode, repeats kept)."""
    return [episode_content(trace, n, s, e) for n, k, s, e, _ in episodes(trace)
            if ("fresh" if all_fresh else split_of(trace["_sha"], n, k, split_seed)) in splits]


def read_record(trace, name, splits, split_seed, all_fresh=False):
    """What a run read from one trace: sha256, splits, content hashes of those episodes."""
    return dict(name=name, sha256=trace["_sha"], splits=sorted(splits),
                episode_content=sorted(set(contents(trace, splits, split_seed, all_fresh))))


def cal_unit_max(scores, rows, names, unit):
    cal = rows["split"] == "cal"
    U = units(dict({k: v[cal] for k, v in rows.items() if isinstance(v, np.ndarray)}, stride=rows.get("stride", 5)), unit)
    return {n: sorted(unit_max(scores[n][cal], U)[~U["pos"]].tolist()) for n in names}


def thresholds(scores, rows, names, unit, target):
    cal = rows["split"] == "cal"
    sub = {k: v[cal] for k, v in rows.items() if isinstance(v, np.ndarray)}
    U = units(dict(sub, stride=rows.get("stride", 5)), unit)
    neg = ~U["pos"]
    if not neg.any():
        raise ValueError("no calibration surviving unit: thresholds cannot be set")
    return {n: threshold_at_fa(unit_max(scores[n][cal], U)[neg], target) for n in names}, int(neg.sum())


def run_dev(wm, traces, out, cache, actions="policy", policies=None, stride=5, unit="episode", target_fa=0.1,
            n_boot=2000, seed=0, split_seed=0, rate_q=0.9, probe_l2=1e-2, branch="shared"):
    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    wm_path, _, manifest = wm.partition(":")
    model, stats, branch_desc, data = load_inputs(wm, traces, branch)
    ok = eligible({n: d["_sha"] for n, d in data.items()}, manifest or None)
    excluded = [n for n, v in ok.items() if not v]
    data = {n: d for n, d in data.items() if ok[n]}
    if not data:
        raise ValueError("no eligible trace (all in the model's fit manifest)")
    pols = {n: policy_for(n, tr, stats, policies or {}, seed) for n, tr in data.items()} if actions == "policy" else {}
    settings = dict(stride=stride, split_seed=split_seed, actions=actions, horizon=H, leads=list(LEADS),
                    lead_zone=[LEAD_MIN, LEAD_MAX], split_frac=list(SPLIT_FRAC))
    base_key = dict(version=CACHE_VERSION, model=model_sha(wm_path), branch=branch_desc, horizon=H, history=HISTORY)
    rows, d = grid_scores(model, stats, data, ("dev", "cal"), settings, pols, cache, base_key)
    rows["stride"] = stride
    rows_sha = hashlib.sha256(np.ascontiguousarray(np.column_stack([rows["t"], rows["n"]]), np.int64).tobytes()
                              + "".join(tr["_sha"] for tr in data.values()).encode()).hexdigest()
    params = dev_params(rows, d, rate_q, probe_l2)
    scores = all_scores(d, params)
    names = sorted(scores)
    thr, n_cal = thresholds(scores, rows, names, unit, target_fa)
    dev = rows["split"] == "dev"
    dev_rows = {k: v[dev] for k, v in rows.items() if isinstance(v, np.ndarray)}
    dev_rows["stride"] = stride
    tab, draws, _ = table({k: v[dev] for k, v in scores.items()}, dev_rows, unit, thr, names, n_boot, seed)
    planned = {src: [dict(candidate=c, baseline=b, fa=[tab[src][c]["fa"], tab[src][b]["fa"]],
                          **{f"{k}_diff": tab[src][c][k] - tab[src][b][k] for k in ("det", "auroc")},
                          **{f"{k}_diff_ci": ci(draws[src, c][k] - draws[src, b][k]) for k in ("det", "auroc")})
                     for c, b in PLANNED if c in scores] for src in tab}
    surv5 = {}
    heads = d["tilt"].shape[1] - 1
    for h in STEPS:
        v = unstable(d["tilt"][h - 1, 1:], d["rate"][h - 1, 1:], params["rule"]).sum(0)
        s = dev & (rows["outcome"] != "fall")
        surv5[f"h{h}"] = {src: int(len(np.unique(rows["episode"][s & (v == heads) & (rows["source"] == src)])))
                          for src in data}
    cal = rows["split"] == "cal"
    probe_cal = None
    if params["probe"]:
        p, y = scores["probe"][cal], rows["label"][cal]
        bins = np.minimum((p * 5).astype(int), 4)
        probe_cal = dict(brier=float(((p - y) ** 2).mean()), prevalence=float(y.mean()),
                         bins=[dict(pred=float(p[bins == b].mean()), obs=float(y[bins == b].mean()), n=int((bins == b).sum()))
                               for b in range(5) if (bins == b).any()])
    pairs = pair_readouts(model, stats, data, settings, params, pols, cache, base_key, n_boot, seed)
    counts = {src: {sp: {o: int(len(np.unique(rows["episode"][(rows["source"] == src) & (rows["split"] == sp) &
                                                              (rows["outcome"] == o)])))
                         for o in ("fall", "timeout", "censored")} for sp in ("dev", "cal")} for src in data}
    rep = dict(kind="t15 dev", settings=settings, unit=unit, target_fa=target_fa, n_boot=n_boot, seed=seed,
               model=dict(path=wm_path, sha256=base_key["model"], manifest=manifest or None, branch=branch_desc),
               traces={n: dict(sha256=tr["_sha"]) for n, tr in data.items()}, excluded_by_manifest=excluded,
               policies={n: p[2] for n, p in pols.items()} or None,
               actions_note=("policy: available at rollout time" if actions == "policy" else
                             "recorded: NOT available at rollout time, diagnostic only"),
               params=params, episodes=counts, calibration_surviving_units=n_cal, thresholds=thr, table=tab, rows_sha256=rows_sha,
               planned_comparisons_dev=planned,
               surviving_episodes_all_heads_unstable=surv5, probe_calibration=probe_cal, pairs=pairs,
               read=[read_record(tr, n, ("dev", "cal"), split_seed) for n, tr in data.items()],
               code_sha256=sha256(__file__), wall_s=round(time.time() - t0, 1))
    np.savez(out / "dev_scores.npz", **{f"score/{k}": v for k, v in scores.items()},
             **{f"row/{k}": v for k, v in rows.items() if isinstance(v, np.ndarray)})
    (out / "replay_dev.json").write_text(json.dumps(_safe(rep), indent=1))
    text = report_text(rep)
    (out / "replay_dev.txt").write_text(text)
    print(text, flush=True)
    return rep


# ---------------------------------------------------------------- freeze and fresh
def merge_read(records):
    """{trace sha256: {names, splits, episode_content}} over every run that read a trace before the fresh read."""
    out = {}
    for r in records:
        e = out.setdefault(r["sha256"], dict(names=[], splits=[], episode_content=[]))
        e["names"] = sorted({*e["names"], r["name"]})
        e["splits"] = sorted({*e["splits"], *r["splits"]})
        e["episode_content"] = sorted({*e["episode_content"], *r["episode_content"]})
    return out


def plan_fresh(sources, read, actors=(), dev_policies=None):
    """--fresh-source NAME=SHA256 | NAME=new:NOTE -> {name: kind, sha256, note, actor_sha256}. The actor (policy
    checkpoint sha256) of a dev trace's fresh split is the dev run's policy; a new recording needs --fresh-actor."""
    plan = {}
    for item in sources:
        name, _, val = item.partition("=")
        if not name or not val or name in plan:
            raise ValueError(f"bad or repeated --fresh-source {item!r}: NAME=SHA256 or NAME=new:NOTE")
        if val.startswith("new:"):
            plan[name] = dict(kind="new recording", sha256=None, note=val[4:])
        elif re.fullmatch(r"[0-9a-f]{64}", val):
            plan[name] = dict(kind="fresh split of a dev trace" if val in read else "new recording", sha256=val, note="")
        else:
            raise ValueError(f"--fresh-source {item!r}: not a sha256 and not new:NOTE")
    if not plan:
        raise ValueError("freeze needs the planned fresh sources (--fresh-source)")
    given = dict(x.split("=", 1) for x in actors)
    if set(given) - set(plan) or any(not re.fullmatch(r"[0-9a-f]{64}", v) for v in given.values()):
        raise ValueError(f"bad --fresh-actor {sorted(given)}: NAME=SHA256 of a planned fresh source")
    by_sha = {v["sha256"]: v["policy"] for v in (dev_policies or {}).values()}
    for name, p in plan.items():
        dev_actor = by_sha.get(p["sha256"]) if p["kind"] == "fresh split of a dev trace" else None
        if dev_actor and given.get(name, dev_actor) != dev_actor:
            raise ValueError(f"{name}: --fresh-actor differs from the dev run's policy of this trace")
        p["actor_sha256"] = given.get(name) or dev_actor
        if not p["actor_sha256"]:
            raise ValueError(f"{name}: no planned actor: pass --fresh-actor {name}=POLICY_SHA256")
    return plan


def freeze(dev_dir, candidates, out, target_fa=0.1, unit="episode", metric="det", margin=0.0, alpha=0.05,
           fresh_sources=(), fa_tolerance=0.02, fa_match_tolerance=None, min_episodes=None, fresh_actors=()):
    dev_dir = Path(dev_dir)
    rep = json.loads((dev_dir / "replay_dev.json").read_text())
    recorded_rate_rule(rep["params"])
    with np.load(dev_dir / "dev_scores.npz", allow_pickle=False) as z:
        scores = {k[6:]: z[k] for k in z.files if k.startswith("score/")}
        rows = {k[4:]: z[k] for k in z.files if k.startswith("row/")}
    rows["stride"] = rep["settings"]["stride"]
    bad = [c for c in candidates if c not in scores or c in BASELINES or c.startswith("stock/")]
    if bad or not candidates:
        raise ValueError(f"not a candidate: {bad or 'none given'}")
    if metric not in ("det", "auroc"):
        raise ValueError("pass metric: det or auroc")
    b = rep["model"]["branch"]
    if b["kind"] == "perturbed" and not b.get("calibration"):
        raise ValueError("perturbed branch set without calibrate-scale (--scale-file): the scale is not frozen by rule")
    if rep["settings"]["actions"] != "policy":
        raise ValueError("recorded actions are future information: freeze needs a dev run with --actions policy")
    if not min_episodes or min(min_episodes) < 1:
        raise ValueError("freeze needs the minimum eligible fall and surviving episodes per fresh source (>= 1 each)")
    if fa_match_tolerance is None or not 0 <= fa_match_tolerance < 1:
        raise ValueError("freeze needs fa_match_tolerance (>= 0): the largest |candidate - baseline| realized fresh FA "
                         "at which the primary comparison is read")
    records = list(rep["read"])
    if b.get("calibration"):
        cal_file = Path(b["calibration"]["file"])
        if sha256(cal_file) != b["calibration"]["sha256"]:
            raise ValueError(f"{cal_file} changed after the dev run")
        records += json.loads(cal_file.read_text())["read"]
    read = merge_read(records)
    dev_pol = {n: dict(sha256=rep["traces"][n]["sha256"], policy=v["sha256"]) for n, v in (rep["policies"] or {}).items()}
    plan = plan_fresh(fresh_sources, read, fresh_actors, dev_pol)
    names = sorted(set(candidates) | {b for c in candidates for b in baselines_of(c)})
    if set(names) - set(scores):
        raise ValueError(f"planned baselines not in this dev report: {sorted(set(names) - set(scores))} (rerun the dev run)")
    thr, n_cal = thresholds(scores, rows, names, unit, target_fa)
    cfg = dict(kind="t15 frozen config", created=time.strftime("%Y-%m-%d %H:%M:%S"), dev_report_sha256=sha256(dev_dir / "replay_dev.json"),
               model=rep["model"], settings=rep["settings"], params=rep["params"], unit=unit, target_fa=target_fa,
               calibration_surviving_units=n_cal, fa_tolerance=fa_tolerance, fa_match_tolerance=fa_match_tolerance,
               read_before_fresh=read,
               min_episodes=dict(fall=int(min_episodes[0]), surviving=int(min_episodes[1])),
               planned_fresh_sources=plan, calibration_unit_max=cal_unit_max(scores, rows, names, unit),
               candidates={c: dict(baselines=baselines_of(c), horizon=horizon_of(c.split("+", 1)[-1]),
                                   scale=(rep["params"]["combined_scale"]["scale"] if c == COMBINED else
                                          rep["params"]["control_scale"]["scale"] if c == CONTROL else
                                          rep["params"]["scales"].get(c.removeprefix("stock+")))) for c in candidates},
               thresholds=thr,
               pass_rule=dict(metric=metric, margin=margin, alpha=alpha,
                              primary="every threshold fixed on the calibration split (above); detection, FA and AUROC "
                                      "read on fresh units at those thresholds; no fresh label moves a threshold",
                              correction="Holm over candidates x baselines x covered sources (primary family)",
                              test="one-sided paired episode-cluster bootstrap, p = (1 + #(diff <= margin)) / (1 + n_boot), "
                                   "candidate and baseline at their frozen thresholds",
                              fa_limit=f"realized fresh FA <= target_fa + fa_tolerance = {target_fa + fa_tolerance} at the "
                                       "frozen threshold: candidate over -> FAIL (calibration transfer); baseline over -> "
                                       "that comparison INCONCLUSIVE",
                              fa_match=f"|realized fresh FA candidate - baseline| <= fa_match_tolerance = {fa_match_tolerance}, "
                                       "else that comparison is INCONCLUSIVE (metric det)",
                              passes="per source: INCONCLUSIVE if coverage < min_episodes; FAIL if the candidate's FA is over "
                                     "the limit or a comparable hypothesis is not rejected with diff > margin; INCONCLUSIVE if "
                                     "a comparison is not comparable; else PASS. Overall: INCONCLUSIVE if any source is, PASS "
                                     "if all pass, else FAIL",
                              secondary="matched rate, reported only (no verdict): per resample, candidate threshold = "
                                        "max(frozen, smallest threshold with resample FA <= min(limit, the baseline's resample "
                                        "FA at its frozen threshold)), chosen again inside every bootstrap resample; Holm "
                                        "within the secondary family"),
               n_boot=rep["n_boot"], seed=rep["seed"], code_sha256=sha256(__file__))
    out = Path(out)
    with out.open("x") as f:
        json.dump(_safe(cfg), f, indent=1)
    h = sha256(out)
    print(f"[t15] frozen config {out}\nsha256 {h}", flush=True)
    return h


FROZEN_KEYS = ("code_sha256", "model", "settings", "params", "unit", "target_fa", "fa_tolerance", "fa_match_tolerance",
               "min_episodes",
               "read_before_fresh", "planned_fresh_sources", "candidates", "thresholds", "pass_rule", "n_boot", "seed")


class Refused(RuntimeError):
    """A fresh read is refused (hash mismatch, settings mismatch, an old or unplanned source, or a repeated read)."""


def check_fresh_sources(cfg, data, fresh_traces):
    """Exactly the planned sources; no trace read before except its hashed fresh split; no copied episode (content
    equal to a dev / cal episode or to another fresh episode of this read). -> the fresh content hashes."""
    plan, read = cfg["planned_fresh_sources"], cfg["read_before_fresh"]
    missing, extra = sorted(set(plan) - set(data)), sorted(set(data) - set(plan))
    if missing or extra:
        raise Refused(f"fresh sources differ from the plan: missing {missing}, extra {extra}")
    seen = {h for r in read.values() for h in r["episode_content"]}
    fresh = []
    for name, tr in data.items():
        p, whole = plan[name], name in fresh_traces
        if p["sha256"] and tr["_sha"] != p["sha256"]:
            raise Refused(f"{name}: sha256 {tr['_sha'][:12]} != planned {p['sha256'][:12]}")
        if tr["_sha"] in read and (whole or p["kind"] != "fresh split of a dev trace"):
            raise Refused(f"{name}: this trace was read by a dev run or calibration ({read[tr['_sha']]['splits']}); "
                          "only its hashed fresh split may be read")
        if p["kind"] == "new recording" and not whole:
            raise Refused(f"{name}: a new recording is read whole: pass --fresh-trace {name}")
        c = contents(tr, ("fresh",), cfg["settings"]["split_seed"], whole)
        dup = set(c) & seen
        if dup:
            raise Refused(f"{name}: {len(dup)} fresh episodes have the same content as dev / calibration episodes")
        fresh += c
    if len(set(fresh)) != len(fresh):
        raise Refused(f"{len(fresh) - len(set(fresh))} fresh episodes have the same content as another fresh episode "
                      "of this read (a repackaged copy)")
    return set(fresh)


def reserve(ledger, config_sha, out, keys, fresh_content):
    """The ledger entry, written before any score: refuses an episode read before, by key or by content."""
    ledger = Path(ledger)
    book = json.loads(ledger.read_text()) if ledger.exists() else []
    seen = {k for e in book for k in e["episode_keys"]}
    if seen & set(keys):
        raise Refused(f"{len(seen & set(keys))} of these fresh episodes were already read (ledger {ledger})")
    same = {h for e in book for h in e.get("episode_content", [])} & set(fresh_content)
    if same:
        raise Refused(f"{len(same)} of these fresh episodes have the content of episodes already read (ledger {ledger})")
    book.append(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), config_sha256=config_sha, out=str(out), episode_keys=keys,
                     episode_content=sorted(fresh_content)))
    ledger.parent.mkdir(parents=True, exist_ok=True)
    ledger.write_text(json.dumps(book, indent=1))


def threshold_at_fa_w(values, weights, target):
    """Weighted threshold_at_fa: the smallest threshold (alarm iff value > thr) whose weighted false-alarm rate is
    <= target; -inf if every value may alarm, nan without weight. Unit weights give threshold_at_fa."""
    v, w = np.asarray(values, float), np.asarray(weights, float)
    v, w = v[w > 0], w[w > 0]
    if not len(v):
        return float("nan")
    if target >= 1:
        return float("-inf")
    u, inv = np.unique(v, return_inverse=True)
    above = w.sum() - np.cumsum(np.bincount(inv, w))                   # weight strictly above u[j]
    return float(u[np.argmax(above <= target * w.sum() + 1e-9)])


def _p(diff, margin):
    return float((1 + np.sum(~(diff > margin))) / (1 + len(diff)))


def matched_rate(m, pos, W, frozen, fa_b, fa_b_draws, det_b, det_b_draws, limit, margin):
    """SECONDARY: candidate detection at the baseline's realized FA. The candidate threshold = max(frozen, smallest
    threshold with FA <= min(limit, baseline FA)) is chosen on the point data and again inside every bootstrap
    resample (with that resample's baseline FA), so the selection is part of the resampled statistic."""
    neg = ~pos

    def at(w, fb):
        thr = max(frozen, threshold_at_fa_w(m[neg], w[neg], min(limit, fb)))
        a = m > thr
        with np.errstate(invalid="ignore", divide="ignore"):
            return thr, (w[neg] * a[neg]).sum() / w[neg].sum(), (w[pos] * a[pos]).sum() / w[pos].sum()

    thr, fa, det = at(np.ones(len(m)), fa_b)
    boot = np.array([at(w, fb) for w, fb in zip(W, fa_b_draws)])
    diff = boot[:, 2] - det_b_draws
    return dict(threshold=thr, fa_candidate=float(fa), det_candidate=float(det), fa_baseline=fa_b, det_baseline=det_b,
                threshold_ci=ci(boot[:, 0]), diff=float(det - det_b), diff_ci=ci(diff), p=_p(diff, margin))


def judge(cfg, scores, tab, draws, aux, sources):
    """PRIMARY: every threshold is the frozen one (calibration split only); detection, FA and AUROC are read on the
    fresh units at it, and the bootstrap holds it fixed. The candidate's realized FA must stay <= target + fa_tolerance
    (calibration transfer; fa_check, else FAIL). A comparison candidate - baseline is comparable only if the baseline's
    FA is within the same limit and (metric det) |FA candidate - FA baseline| <= fa_match_tolerance; else it is
    INCONCLUSIVE. SECONDARY (reported, no verdict): the matched-rate comparison, see matched_rate."""
    rule, limit, tol = cfg["pass_rule"], cfg["target_fa"] + cfg["fa_tolerance"], cfg["fa_match_tolerance"]
    hyp, sec, fa_check = [], [], {}
    for c in cfg["candidates"]:
        fa_check[c] = {}
        for src in sources:
            t, (sel, U, W) = tab[src], aux[src]
            fa_c, thr_c = t[c]["fa"], cfg["thresholds"][c]
            fa_check[c][src] = dict(threshold=thr_c, fa=fa_c, det=t[c]["det"], limit=limit, ok=bool(fa_c <= limit + 1e-12))
            m = unit_max(scores[c][sel], U)
            for b in cfg["candidates"][c]["baselines"]:
                fa_b = t[b]["fa"]
                diff = draws[src, c][rule["metric"]] - draws[src, b][rule["metric"]]
                comparable = fa_b <= limit + 1e-12 and (rule["metric"] != "det" or abs(fa_c - fa_b) <= tol + 1e-12)
                hyp.append(dict(candidate=c, baseline=b, source=src, threshold=thr_c, threshold_baseline=cfg["thresholds"][b],
                                fa_candidate=fa_c, fa_baseline=fa_b, det_candidate=t[c]["det"], det_baseline=t[b]["det"],
                                comparable=bool(comparable), diff=float(t[c][rule["metric"]] - t[b][rule["metric"]]),
                                diff_ci=ci(diff), p=_p(diff, rule["margin"])))
                sec.append(dict(candidate=c, baseline=b, source=src, **matched_rate(
                    m, U["pos"], W, thr_c, fa_b, draws[src, b]["fa"], t[b]["det"], draws[src, b]["det"], limit, rule["margin"])))
    return hyp, sec, fa_check


def coverage(cfg, tab):
    """Every planned source: eligible fall episodes (fall units) and surviving episodes against the frozen minima."""
    mins = cfg["min_episodes"]
    out = {}
    for src in cfg["planned_fresh_sources"]:
        t = tab.get(src, {})
        n_f, n_s = int(t.get("fall_units", 0)), int(t.get("surviving_episodes", 0))
        out[src] = dict(fall_episodes=n_f, surviving_episodes=n_s, min_fall=mins["fall"], min_surviving=mins["surviving"],
                        ok=n_f >= mins["fall"] and n_s >= mins["surviving"])
    return out


def score_fresh(cfg, scores, rows):
    """Table at the frozen thresholds, coverage, primary hypotheses, false-alarm check, verdict; secondary matched-rate
    comparisons (reported only). Per source: INCONCLUSIVE if its coverage is short; FAIL if the candidate's frozen-
    threshold FA is over target + fa_tolerance or a comparable hypothesis is not rejected (Holm over candidates x
    baselines x covered sources) with diff > margin; INCONCLUSIVE if a comparison is not comparable (FA mismatch over
    fa_match_tolerance, or the baseline over the limit); else PASS. Overall: INCONCLUSIVE if any planned source is
    INCONCLUSIVE, else PASS iff every source passes, else FAIL."""
    names = sorted(cfg["thresholds"])
    tab, draws, aux = table(scores, rows, cfg["unit"], cfg["thresholds"], names, cfg["n_boot"], cfg["seed"])
    cov = coverage(cfg, tab)
    covered = [s for s in cov if cov[s]["ok"]]
    hyp, sec, fa_check = judge(cfg, scores, tab, draws, aux, covered)
    rule = cfg["pass_rule"]
    for fam in (hyp, sec):
        for x, r in zip(fam, holm([x["p"] for x in fam], rule["alpha"])):
            x["rejected_holm"] = bool(r)
    for x in hyp:
        x["outcome"] = ("INCONCLUSIVE" if not x["comparable"] else
                        "PASS" if x["rejected_holm"] and x["diff"] > rule["margin"] else "FAIL")
    verdict = {}
    for c in cfg["candidates"]:
        per = {}
        for s in cov:
            out = {x["outcome"] for x in hyp if x["candidate"] == c and x["source"] == s}
            per[s] = ("INCONCLUSIVE" if not cov[s]["ok"] else "FAIL" if not fa_check[c][s]["ok"] or "FAIL" in out else
                      "INCONCLUSIVE" if "INCONCLUSIVE" in out else "PASS")
        overall = ("INCONCLUSIVE" if "INCONCLUSIVE" in per.values() else
                   "PASS" if all(v == "PASS" for v in per.values()) else "FAIL")
        verdict[c] = dict(overall=overall, sources=per)
    return dict(table=tab, coverage=cov, hypotheses=hyp, secondary=sec, fa_check=fa_check, verdict=verdict,
                passed={c: v["overall"] == "PASS" for c, v in verdict.items()})


def run_fresh(wm, traces, out, cache, config, config_sha, ledger, policies=None, fresh_traces=(), branch="shared"):
    config = Path(config)
    if sha256(config) != config_sha:
        raise Refused(f"config sha256 {sha256(config)} != given {config_sha}: not the frozen config")
    cfg = json.loads(config.read_text())
    lacking = [k for k in FROZEN_KEYS if k not in cfg] + [k for k in ("primary", "secondary") if k not in cfg.get("pass_rule", {})]
    if cfg.get("kind") != "t15 frozen config" or lacking:
        raise Refused(f"not a complete frozen config (kind {cfg.get('kind')!r}, lacking {lacking})")
    if cfg["code_sha256"] != sha256(__file__):
        raise Refused(f"code sha256 {sha256(__file__)[:12]} != frozen {cfg['code_sha256'][:12]}: the scorer changed after freeze")
    if any(not p.get("actor_sha256") for p in cfg["planned_fresh_sources"].values()):
        raise Refused("a planned fresh source has no planned actor")
    wm_path = wm.split(":")[0]
    fb = cfg["model"]["branch"]
    if model_sha(wm_path) != cfg["model"]["sha256"] or branch != fb["kind"]:
        raise Refused("model or branch set differs from the frozen config")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    spec = {k: fb[k] for k in ("kind", "scale", "seeds", "calibration") if k in fb}   # the frozen branch set, as frozen
    model, stats, branch_desc, data = load_inputs(wm, traces, spec)
    if _safe(branch_desc) != fb:
        raise Refused("the rebuilt branch set differs from the frozen one")
    st = cfg["settings"]
    fresh_content = check_fresh_sources(cfg, data, fresh_traces)
    import policy_loop
    try:                                              # actors: checksum and reproduction check, before the ledger
        pols = {n: policy_for(n, tr, stats, policies or {}, cfg["seed"]) for n, tr in data.items()} if st["actions"] == "policy" else {}
    except policy_loop.PolicyMismatch as exc:
        raise Refused(f"actor check failed: {exc}") from exc
    for n, p in pols.items():
        if p[2]["sha256"] != cfg["planned_fresh_sources"][n]["actor_sha256"] or not p[2]["checks"]["passed"]:
            raise Refused(f"{n}: actor sha256 {p[2]['sha256'][:12]} != planned "
                          f"{cfg['planned_fresh_sources'][n]['actor_sha256'][:12]} (or its reproduction check failed)")
    keys = sorted({str(k) for name, tr in data.items()
                   for k in grid_rows(tr, name, tr["_sha"], ("fresh",), st["stride"], st["split_seed"],
                                      name in fresh_traces)["episode_key"]})
    if not keys:
        raise Refused("no fresh episode in these traces")
    reserve(ledger, config_sha, out, keys, fresh_content)            # written before any score is computed
    base_key = dict(version=CACHE_VERSION, model=cfg["model"]["sha256"], branch=branch_desc, horizon=H, history=HISTORY)
    rows, d = grid_scores(model, stats, data, ("fresh",), st, pols, cache, base_key, fresh_traces)
    rows["stride"] = st["stride"]
    res = score_fresh(cfg, all_scores(d, cfg["params"]), rows)
    rep = dict(kind="t15 fresh", config=str(config), config_sha256=config_sha, traces={n: dict(sha256=tr["_sha"]) for n, tr in data.items()},
               fresh_episodes=len(keys), **res, settings=st, unit=cfg["unit"],
               target_fa=cfg["target_fa"], thresholds=cfg["thresholds"], code_sha256=sha256(__file__))
    (out / "replay_fresh.json").write_text(json.dumps(_safe(rep), indent=1))
    text = report_text(rep)
    (out / "replay_fresh.txt").write_text(text)
    print(text, flush=True)
    return rep


# ---------------------------------------------------------------- #10 trunk probe: scale, branch check, comparison
SCALE_GRID = (0.0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2)
DRIFT_CAP = 0.25


def calibrate_scale(wm, traces, out, cache, grid=SCALE_GRID, cap=DRIFT_CAP, seeds=None, stride=5, split_seed=0):
    """Pick the perturbation scale on healthy dev rows (see the module docstring). Writes `out` (JSON), returns it."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    wm_path, _, manifest = wm.partition(":")
    shared, stats, _, data = load_inputs(wm, traces, "shared")
    ok = eligible({n: d["_sha"] for n, d in data.items()}, manifest or None)
    data = {n: d for n, d in data.items() if ok[n]}
    msha = model_sha(wm_path)
    rows = {}
    for name, tr in data.items():
        r = grid_rows(tr, name, tr["_sha"], ("dev",), stride, split_seed)
        keep = (r["outcome"] != "fall") | ((r["lead"] >= LEAD_MIN) & (r["lead"] <= LEAD_MAX))
        rows[name] = {k: v[keep] for k, v in r.items()}
    rows = {n: r for n, r in rows.items() if len(r["t"])}
    healthy = np.concatenate([r["outcome"] != "fall" for r in rows.values()])
    if not healthy.any():
        raise ValueError("no healthy (surviving) dev row: the scale cannot be calibrated")

    def run(model, desc):
        key = dict(version=CACHE_VERSION, model=msha, branch=desc, horizon=H, history=HISTORY)
        ds, es = [], []
        for name, r in rows.items():
            tr, o = data[name], np.column_stack([r["t"], r["n"]])
            ds.append(derive(rollouts(model, stats, tr, name, o, "recorded", None, cache, key), stats, tr["_meta"]["step_dt"]))
            es.append(errors(ds[-1], tr, o, stats))
        return _cat_derived(ds), {c: np.concatenate([e[c] for e in es], -1) for c in COMPS}

    d0, e0 = run(shared, dict(kind="shared"))
    base_err = {c: float(e0[c][:, healthy].mean()) for c in COMPS}
    grid = sorted({0.0, *map(float, grid)})
    table_, chosen, still_ok = [], 0.0, True
    for scale in grid:
        model, _, desc = load_branch_set(wm_path, "perturbed", scale, seeds)
        d, e = run(model, desc)
        drift = dict(tilt=float(np.abs(d["tilt"][:, 0] - d0["tilt"][:, 0])[:, healthy].mean()),
                     ang_vel=float(np.sqrt(((d["w"][:, 0] - d0["w"][:, 0]) ** 2).mean(-1))[:, healthy].mean()))
        rel = {c: drift[c] / base_err[c] if base_err[c] > 0 else float("inf") for c in COMPS}
        under = max(rel.values()) <= cap
        still_ok = still_ok and under
        if still_ok:
            chosen = scale
        spread = {"stock/h8": d["stock"].mean(0), "dis_mean/tilt/h8": d["dis_mean"]["tilt"].mean(0),
                  "dis_mean/ang_vel/h8": d["dis_mean"]["ang_vel"].mean(0)}
        table_.append(dict(scale=scale, drift=drift, relative_drift=rel, under_cap=under,
                           error_healthy={c: float(e[c][:, healthy].mean()) for c in COMPS},
                           error_fall_zone={c: float(e[c][:, ~healthy].mean()) if (~healthy).any() else None for c in COMPS},
                           spread_healthy={k: float(v[healthy].mean()) for k, v in spread.items()},
                           spread_fall_zone={k: float(v[~healthy].mean()) if (~healthy).any() else None for k, v in spread.items()},
                           row_auroc_fall_zone_vs_healthy={k: auroc(v[~healthy], v[healthy]) for k, v in spread.items()}))
    rep = dict(kind="t15 trunk-perturbation scale calibration", model_sha256=msha, seeds=desc["seeds"], cap=cap, grid=grid,
               scale=chosen, rule="largest grid scale such that it and every smaller one keep max over (tilt, ang_vel) of "
               "drift / shared error <= cap; drift = mean |perturbed - shared| ensemble-mean-path prediction, steps 1..8, "
               "recorded actions, healthy dev rows (surviving dev episodes)", base_error_healthy=base_err,
               rows=dict(healthy=int(healthy.sum()), fall_zone=int((~healthy).sum())),
               traces={n: data[n]["_sha"] for n in rows}, stride=stride, split_seed=split_seed, table=table_,
               read=[read_record(data[n], n, ("dev",), split_seed) for n in rows],
               note="sensitivity only; a larger spread is never a pass by itself", code_sha256=sha256(__file__))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as f:
        json.dump(_safe(rep), f, indent=1)
    lines = [f"T15 scale calibration: chosen scale {chosen} (cap {cap} on drift / shared error; healthy dev rows "
             f"{rep['rows']['healthy']}, fall-zone rows {rep['rows']['fall_zone']}); shared error tilt "
             f"{_f(base_err['tilt'])} deg, ang_vel {_f(base_err['ang_vel'])} rad/s",
             f"  {'scale':>6s} {'rel drift tilt/angv':>20s} {'err healthy tilt/angv':>22s} {'stock h8 healthy/fall':>22s} "
             f"{'AUROC stock / dis tilt / dis angv':>34s}"]
    for t in table_:
        a = t["row_auroc_fall_zone_vs_healthy"]
        lines.append(f"  {t['scale']:6.3f} {_f(t['relative_drift']['tilt'])}/{_f(t['relative_drift']['ang_vel'])}"
                     f"{'' if t['under_cap'] else ' OVER':>5s}  {_f(t['error_healthy']['tilt'])}/{_f(t['error_healthy']['ang_vel'])}"
                     f"  {_f(t['spread_healthy']['stock/h8'])}/{_f(t['spread_fall_zone']['stock/h8'])}  "
                     f"{_f(a['stock/h8'])} / {_f(a['dis_mean/tilt/h8'])} / {_f(a['dis_mean/ang_vel/h8'])}")
    print("\n".join(lines) + f"\nsha256 {sha256(out)}", flush=True)
    return rep


def forward_cost(model, batch=4096, steps=20):
    """ms per imagination step (one recurrent step, every member) on this CPU."""
    torch.manual_seed(0)
    x, a = torch.randn(batch, 1, 45), torch.randn(batch, 1, 12)
    model.reset()
    c0.forward_all(model, x, a)
    t0 = time.perf_counter()
    for _ in range(steps):
        c0.forward_all(model, x, a)
    model.reset()
    return 1e3 * (time.perf_counter() - t0) / steps


def check_branches(wm, independent, traces, manifests=(), out=None):
    """Can the independently fitted trunks be reused next to the shared checkpoint? (#10)"""
    from analyse_transition_fidelity import load_model
    from c0_components import HEX64, manifest_hashes, normalizer_id
    shared, contract = load_model(Path(wm))
    nid = lambda c: normalizer_id({k: v.numpy() for k, v in c.statistics.items()})
    ref = nid(contract)
    tsha = {n: sha256(p) for n, p in traces}
    given = set().union(*(manifest_hashes(m) for m in manifests)) if manifests else set()
    members = []
    for path in [x for x in independent.split(",") if x]:
        r = dict(path=path)
        try:
            m, c = load_model(Path(path))
            prov = torch.load(path, map_location="cpu", weights_only=False).get("provenance") or {}
        except Exception as exc:                       # report and go on: this is an inventory
            members.append(dict(r, load_error=f"{type(exc).__name__}: {exc}"))
            continue
        side = sorted({f for d in (Path(path).parent, Path(path).parent.parent) for f in d.glob("*.json")})
        hashes = given | set(HEX64.findall(json.dumps(prov, default=str))) | set().union(set(), *(manifest_hashes(f) for f in side))
        members.append(dict(r, sha256=sha256(path), heads=m.ensemble_size, normalizer_matches_shared=nid(c) == ref,
                            provenance={k: prov[k] for k in sorted(prov) if isinstance(prov[k], (int, float, str, bool))},
                            hash_sources=[str(x) for x in (*manifests, *side)], eligibility_known=bool(hashes),
                            trace_in_training={n: s in hashes for n, s in tsha.items()}))
    loaded = [x for x in members if "load_error" not in x]
    res = dict(kind="t15 branch check", shared=dict(path=str(wm), sha256=sha256(wm), heads=shared.ensemble_size),
               members=members, traces=tsha,
               reusable=bool(loaded) and len(loaded) == len(members) and all(x["normalizer_matches_shared"] for x in loaded),
               eligible_traces=[n for n in tsha if loaded and all(x["eligibility_known"] and not x["trace_in_training"][n]
                                                                   for x in loaded)])
    cost = dict(shared_ms=forward_cost(shared))
    if res["reusable"]:
        indep, _, _ = c0.load_models(",".join(x["path"] for x in members))
        cost["independent_ms"] = forward_cost(indep)
        cost["ratio"] = cost["independent_ms"] / cost["shared_ms"]
    res["forward_cost_cpu_batch4096"] = cost
    text = json.dumps(_safe(res), indent=1)
    if out:
        Path(out).write_text(text)
    print(text, flush=True)
    return res


COMPARE_SCORES = ("stock/h1", "stock/h8", "dis_mean/tilt/h8", "dis_paths/tilt/h8", "dis_mean/ang_vel/h8",
                  "dis_paths/ang_vel/h8", "vote/h8", "tilt_now")


def compare(dev_dirs, out=None):
    """Side by side of dev reports (one per branch set) that read identical rows."""
    reps = [json.loads((Path(d) / "replay_dev.json").read_text()) for d in dev_dirs]
    for key in ("rows_sha256", "traces", "settings", "unit", "target_fa"):
        if any(r.get(key) != reps[0].get(key) for r in reps):
            raise ValueError(f"the dev reports differ in {key}: not the same rows / protocol")
    label = lambda r: r["model"]["branch"]["kind"] + (f" s={r['model']['branch']['scale']}" if "scale" in r["model"]["branch"] else "")
    L = [f"T15 branch comparison | unit {reps[0]['unit']} | target FA {reps[0]['target_fa']} | rows {reps[0]['rows_sha256'][:12]}",
         "  sets: " + "; ".join(f"[{i}] {label(r)} ({Path(d).name})" for i, (r, d) in enumerate(zip(reps, dev_dirs)))]
    for src in reps[0]["table"]:
        L.append(f"WINDOWS {src}: recorded-action error | mean-path disagreement, fall / non-fall (dev pairs)")
        for lead in ("10", "25"):
            for k in ("tilt/h1", "tilt/h8", "ang_vel/h1", "ang_vel/h8"):
                cells = []
                for r in reps:
                    e = r["pairs"][src].get("leads", {}).get(lead, {}).get("error_vs_disagreement", {}).get(k)
                    cells.append("n/a" if not e else f"{_f(e['error_fall'])}/{_f(e['error_nonfall'])} | "
                                                     f"{_f(e['dis_fall'])}/{_f(e['dis_nonfall'])}")
                L.append(f"  L{lead} {k:11s} " + "   ".join(f"[{i}] {c}" for i, c in enumerate(cells)))
        L.append(f"PROTOCOL {src}: AUROC [95%] | detection at the matched false-alarm rate (realized FA)")
        for n in COMPARE_SCORES:
            cells = [r["table"][src].get(n) for r in reps]
            L.append(f"  {n:22s} " + "   ".join(
                f"[{i}] " + ("n/a" if not c else f"{_f(c['auroc'])} [{_f(c['auroc_ci'][0])}, {_f(c['auroc_ci'][1])}] | "
                                                 f"{_f(c['det'])} ({_f(c['fa'])})") for i, c in enumerate(cells)))
    text = "\n".join(L) + "\n"
    if out:
        Path(out).write_text(text)
    print(text, flush=True)
    return text


# ---------------------------------------------------------------- output
def _safe(o):
    if isinstance(o, dict):
        return {str(k): _safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_safe(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return _safe(o.tolist())
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def _f(x, nd=3):
    return "nan" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def report_text(rep):
    L = [f"T15 {rep['kind']} | unit {rep['unit']} | target false-alarm rate {rep['target_fa']} | actions {rep['settings']['actions']}"
         f" | stride {rep['settings']['stride']} | zone L {LEAD_MIN}-{LEAD_MAX}"]
    if "actions_note" in rep:
        L.append(f"actions: {rep['actions_note']}; error readout: recorded actions")
        L.append(f"rule: tilt > {rep['params']['rule']['tilt_deg']} deg or tilt rate > "
                 f"{_f(rep['params']['rule']['rate_deg_s'], 1)} deg/s ({rep['params']['rule']['fixed_on']})")
        L.append(f"episodes {json.dumps(rep['episodes'])}; calibration surviving units {rep['calibration_surviving_units']}")
        if rep["excluded_by_manifest"]:
            L.append(f"excluded by the fit manifest: {rep['excluded_by_manifest']}")
    for src, t in rep["table"].items():
        L.append(f"EPISODES {src}: fall units {t['fall_units']}, surviving units {t['surviving_units']} "
                 f"({t['surviving_episodes']} episodes)")
        L.append(f"  {'score':34s} {'AUROC [95%]':22s} {'det [95%]':22s} {'FA [95%]':22s} lead  " +
                 " ".join(f"L{x}" for x in LEADS))
        for name in sorted(k for k in t if isinstance(t[k], dict)):
            r = t[name]
            L.append(f"  {name:34s} {_f(r['auroc'])} [{_f(r['auroc_ci'][0])}, {_f(r['auroc_ci'][1])}] "
                     f"{_f(r['det'])} [{_f(r['det_ci'][0])}, {_f(r['det_ci'][1])}] {_f(r['fa'])} [{_f(r['fa_ci'][0])}, "
                     f"{_f(r['fa_ci'][1])}] {_f(r['lead_median'], 0):>4s}  " + " ".join(_f(r[f'det_L{x}'], 2) for x in LEADS))
    for src, p in (rep.get("pairs") or {}).items():
        L.append(f"PAIRS {src} (dev): {p['pairs']} matched pairs")
        for lead, r in p.get("leads", {}).items():
            for h, v in r["votes"].items():
                mv = r["mean_rule_vs_vote"][h]
                L.append(f"  L{lead} {h} votes 0..5 fall {v['fall']} nonfall {v['nonfall']} | confident misses "
                         f"{v['confident_miss_falls']} | nonfall 5/5 {v['all_unstable_nonfalls']} | mean rule fall/nonfall "
                         f"{mv['mean_rule_fall']}/{mv['mean_rule_nonfall']} | falls mean-stable & majority-unstable "
                         f"{mv['falls_mean_stable_majority_unstable']}, mean-unstable & majority-stable {mv['falls_mean_unstable_majority_stable']}")
            for k, e in r["error_vs_disagreement"].items():
                cf, cn = e["classes_fall"], e["classes_nonfall"]
                L.append(f"  L{lead} {k:12s} error fall|non {_f(e['error_fall'])}|{_f(e['error_nonfall'])} diff CI "
                         f"[{_f(e['error_diff_ci'][0])}, {_f(e['error_diff_ci'][1])}] dis {_f(e['dis_fall'])}|{_f(e['dis_nonfall'])} "
                         f"diff CI [{_f(e['dis_diff_ci'][0])}, {_f(e['dis_diff_ci'][1])}] | agree-acc/agree-wrong/disagree fall "
                         f"{_f(cf['agree_accurate'], 2)}/{_f(cf['agree_wrong'], 2)}/{_f(cf['disagree'], 2)} non "
                         f"{_f(cn['agree_accurate'], 2)}/{_f(cn['agree_wrong'], 2)}/{_f(cn['disagree'], 2)} | rho fall/non "
                         f"{_f(e['spearman_fall'], 2)}/{_f(e['spearman_nonfall'], 2)}")
            top = sorted(r["auroc"].items(), key=lambda kv: -(kv[1] if kv[1] is not None else -1))[:8]
            L.append(f"  L{lead} window AUROC (top 8): " + ", ".join(f"{k} {_f(v)}" for k, v in top))
    for src, cmp in (rep.get("planned_comparisons_dev") or {}).items():
        L.append(f"PLANNED COMPARISONS {src} (dev units, calibration thresholds; (a) earns a policy test, (b) warning only, (c) control: predicted vs current cue in the signal)")
        for x in cmp:
            L.append(f"  {x['candidate']} - {x['baseline']}: det {_f(x['det_diff'])} [{_f(x['det_diff_ci'][0])}, "
                     f"{_f(x['det_diff_ci'][1])}] AUROC {_f(x['auroc_diff'])} [{_f(x['auroc_diff_ci'][0])}, "
                     f"{_f(x['auroc_diff_ci'][1])}] | FA {_f(x['fa'][0])} / {_f(x['fa'][1])}")
    if "surviving_episodes_all_heads_unstable" in rep:
        L.append(f"surviving dev episodes with a 5/5 unstable vote: {json.dumps(rep['surviving_episodes_all_heads_unstable'])}")
    if rep.get("probe_calibration"):
        pc = rep["probe_calibration"]
        L.append(f"probe calibration (cal rows): Brier {_f(pc['brier'])}, prevalence {_f(pc['prevalence'])}, bins " +
                 ", ".join(f"{_f(b['pred'], 2)}->{_f(b['obs'], 2)} (n {b['n']})" for b in pc["bins"]))
    if "hypotheses" in rep:
        for src, v in rep["coverage"].items():
            L.append(f"COVERAGE [{src}]: fall episodes {v['fall_episodes']} (min {v['min_fall']}), surviving episodes "
                     f"{v['surviving_episodes']} (min {v['min_surviving']}) {'ok' if v['ok'] else 'SHORT -> INCONCLUSIVE'}")
        for c, per in rep["fa_check"].items():
            for src, v in per.items():
                L.append(f"FA LIMIT {c} [{src}]: frozen threshold {_f(v['threshold'])}: FA {_f(v['fa'])} (limit "
                         f"{_f(v['limit'])}), detection {_f(v['det'])} {'ok' if v['ok'] else 'OVER -> FAIL'}")
        L.append("PRIMARY (calibration-fixed thresholds; Holm over this family)")
        for x in rep["hypotheses"]:
            L.append(f"HYP {x['candidate']} - {x['baseline']} [{x['source']}]: {_f(x['diff'])} "
                     f"[{_f(x['diff_ci'][0])}, {_f(x['diff_ci'][1])}] p {_f(x['p'], 4)} Holm "
                     f"{'REJECT' if x['rejected_holm'] else 'keep'} | FA {_f(x['fa_candidate'])} / {_f(x['fa_baseline'])}"
                     f"{'' if x['comparable'] else ' NOT COMPARABLE'} -> {x['outcome']}")
        L.append("SECONDARY (matched rate, threshold chosen inside every resample; reported only, no verdict)")
        for x in rep.get("secondary", []):
            L.append(f"  SEC {x['candidate']} - {x['baseline']} [{x['source']}]: det {_f(x['diff'])} "
                     f"[{_f(x['diff_ci'][0])}, {_f(x['diff_ci'][1])}] p {_f(x['p'], 4)} Holm "
                     f"{'REJECT' if x['rejected_holm'] else 'keep'} | threshold {_f(x['threshold'])} "
                     f"[{_f(x['threshold_ci'][0])}, {_f(x['threshold_ci'][1])}] FA {_f(x['fa_candidate'])} / {_f(x['fa_baseline'])}")
        L += [f"VERDICT {c}: {v['overall']} (" + ", ".join(f"{s} {r}" for s, r in v["sources"].items()) + ")"
              for c, v in rep["verdict"].items()]
    return "\n".join(L) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--wm", required=True, help="checkpoint[:fit manifest]")
    r.add_argument("--trace", action="append", required=True, metavar="NAME=PATH")
    r.add_argument("--fresh-trace", action="append", default=[], metavar="NAME", help="every episode of NAME is fresh")
    r.add_argument("--split", choices=("dev", "fresh"), required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--cache", type=Path, required=True)
    r.add_argument("--actions", choices=("policy", "recorded"), default="policy")
    r.add_argument("--policy", action="append", default=[], metavar="NAME=PATH")
    r.add_argument("--branch-set", choices=BRANCH_SETS, default="shared",
                   help="independent: --wm a.pt,b.pt,...[:manifest,...]")
    r.add_argument("--branch-scale", type=float, default=0.0, help="perturbed, exploration only (freeze needs --scale-file)")
    r.add_argument("--branch-seeds", default="", help="perturbed: one seed per head, e.g. 0,1,2,3,4 (default 0..heads-1)")
    r.add_argument("--scale-file", type=Path, help="perturbed: calibrate-scale output (sets scale and seeds)")
    r.add_argument("--stride", type=int, default=5)
    r.add_argument("--unit", choices=("episode", "segment"), default="episode")
    r.add_argument("--target-fa", type=float, default=0.1)
    r.add_argument("--rate-quantile", type=float, default=0.9)
    r.add_argument("--n-boot", type=int, default=2000)
    r.add_argument("--config", type=Path)
    r.add_argument("--config-sha256")
    r.add_argument("--ledger", type=Path)
    f = sub.add_parser("freeze")
    f.add_argument("--dev", type=Path, required=True)
    f.add_argument("--candidate", action="append", required=True)
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--target-fa", type=float, default=0.1)
    f.add_argument("--unit", choices=("episode", "segment"), default="episode")
    f.add_argument("--metric", choices=("det", "auroc"), default="det")
    f.add_argument("--margin", type=float, default=0.0)
    f.add_argument("--alpha", type=float, default=0.05)
    f.add_argument("--fresh-source", action="append", default=[], metavar="NAME=SHA256|NAME=new:NOTE",
                   help="every planned fresh source (required): the fresh split of a dev trace by its sha256, or a new "
                        "recording ('new:policy X, seed Y')")
    f.add_argument("--fa-tolerance", type=float, default=0.02)
    f.add_argument("--fa-match-tolerance", type=float, required=True,
                   help="primary comparability: |candidate - baseline| realized fresh FA <= this, else INCONCLUSIVE")
    f.add_argument("--min-episodes", required=True, metavar="FALL,SURVIVING",
                   help="minimum eligible fall and surviving episodes per fresh source, else INCONCLUSIVE")
    f.add_argument("--fresh-actor", action="append", default=[], metavar="NAME=SHA256",
                   help="planned policy checkpoint sha256 of a fresh source (required for a new recording)")
    c = sub.add_parser("calibrate-scale")
    c.add_argument("--wm", required=True, help="the shared checkpoint[:fit manifest]")
    c.add_argument("--trace", action="append", required=True, metavar="NAME=PATH")
    c.add_argument("--cache", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True, help="scale file (JSON, never overwritten)")
    c.add_argument("--grid", default=",".join(map(str, SCALE_GRID)))
    c.add_argument("--cap", type=float, default=DRIFT_CAP)
    c.add_argument("--branch-seeds", default="")
    c.add_argument("--stride", type=int, default=5)
    k = sub.add_parser("check-branches")
    k.add_argument("--wm", required=True, help="the shared checkpoint")
    k.add_argument("--independent", required=True, help="a.pt,b.pt,... (C1c fits)")
    k.add_argument("--trace", action="append", required=True, metavar="NAME=PATH")
    k.add_argument("--manifest", action="append", default=[], help="fit manifest(s) of the independent fits")
    k.add_argument("--out", type=Path)
    m = sub.add_parser("compare")
    m.add_argument("--dev", action="append", required=True, type=Path)
    m.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    seeds = lambda x: [int(v) for v in x.split(",") if v] or None
    if a.cmd == "calibrate-scale":
        calibrate_scale(a.wm, [tuple(x.split("=", 1)) for x in a.trace], a.out, a.cache,
                        [float(v) for v in a.grid.split(",") if v], a.cap, seeds(a.branch_seeds), a.stride)
        return 0
    if a.cmd == "check-branches":
        check_branches(a.wm, a.independent, [tuple(x.split("=", 1)) for x in a.trace], a.manifest, a.out)
        return 0
    if a.cmd == "compare":
        compare(a.dev, a.out)
        return 0
    if a.cmd == "freeze":
        freeze(a.dev, a.candidate, a.out, a.target_fa, a.unit, a.metric, a.margin, a.alpha, a.fresh_source, a.fa_tolerance,
               a.fa_match_tolerance, [int(v) for v in a.min_episodes.split(",")], a.fresh_actor)
        return 0
    traces = [tuple(s.split("=", 1)) for s in a.trace]
    pols = dict(s.split("=", 1) for s in a.policy)
    if a.split == "dev":
        if a.config or a.fresh_trace:
            p.error("--config / --fresh-trace belong to --split fresh")
        branch = dict(kind=a.branch_set)
        if a.branch_set == "perturbed":
            branch.update(scale=a.branch_scale, seeds=seeds(a.branch_seeds), scale_file=a.scale_file)
        elif a.scale_file or a.branch_scale or a.branch_seeds:
            p.error("--branch-scale / --branch-seeds / --scale-file belong to --branch-set perturbed")
        run_dev(a.wm, traces, a.out, a.cache, a.actions, pols, a.stride, a.unit, a.target_fa, a.n_boot,
                rate_q=a.rate_quantile, branch=branch)
        return 0
    if not (a.config and a.config_sha256 and a.ledger):
        p.error("--split fresh needs --config, --config-sha256 and --ledger")
    try:
        run_fresh(a.wm, traces, a.out, a.cache, a.config, a.config_sha256, a.ledger, pols, a.fresh_trace, a.branch_set)
    except Refused as exc:
        raise SystemExit(f"[t15] REFUSED: {exc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
