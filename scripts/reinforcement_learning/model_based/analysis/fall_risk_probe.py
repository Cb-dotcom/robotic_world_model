#!/usr/bin/env python3
"""#10 learned fall-risk probe, with versus without world-model disagreement (decisions-log 6 Dec 09:36 and 10 Dec).
CPU, numpy (+ torch only through the T15 loaders). DEVELOPMENT DATA ONLY: a screen, never a confirmation.

Question. Does a learned fall-risk signal give useful extra warning time over simple motion controls at comparable
false-alarm rates? Does adding the world model's disagreement as an input add warning time beyond the same probe
without it? A smaller disagreement-ratio gap is not an outcome here; only missed falls, false alarms and lead time are.

DESIGN (fixed 10 Dec 2026, before any result of this probe was read)

Data (development only). The saved ANYmal pre-reset traces batch A and batch C (32 envs x 1000 steps each, seed 202,
ter-ws-3 logs/p2/e1v_fb_1113_1713/batch_{A,C}.npz), the episodes whose T15 split (sha256(0:trace sha256:env:episode),
uncertainty_replay.split_of) is dev or cal. The T15 fresh split (25 % of episodes, the sealed holdout of #15) is never
built, rolled out or read: rows come from uncertainty_replay.grid_rows(..., ("dev", "cal")) and dev_inputs refuses
any other split and any trace the T15 dev run did not read. Rows: the T15 grid (stride 5 rows, 31 recorded history
rows) paired with step t-1 exactly as the #10 fm check (36f368f) pairs them, so the rows must equal the dev report's
rows_sha256 and every rollout is the cached one (policy actions for rollouts, recorded history + applied action for
the one-step error). Models: the released ETH checkpoint (primary; the C0 finding is on it) and the E1-V refit
(secondary), each with its own T15 dev report (shared recorded-rate rule); each gets its own verdict.

Labels. In these rollouts the policy drives imagination, so the recorded fall is a label for risk under the recording
policy, not a forecast target. Row label 1 = a fall episode with lead L = last row - t in WINDOW (10..50 rows, 0.2..1.0 s
at 0.02 s); 0 = a row of an episode without a fall (time-out or trace end) or of a fall episode with L > FAR_ROWS (100).
Rows with 50 < L <= 100 are not used for training (scored only).

Inputs, all known at row t (recorded rows <= t, the action applied at t, and rollouts driven by the frozen policy):
  NOW      tilt, tilt rate, |w|, |roll rate|, |pitch rate| at row t (recorded).
  RECENT   NOW + recorded tilt / tilt rate / |w| at t-1, t-2, t-5, t-10, t-20, t-30; max tilt / tilt rate / |w| over
           t-30..t; tilt(t) - tilt(t-10); body velocity vx, vy, vz at t; mean |v_xy| over t-9..t.
  KIN      RECENT + kinematic projection (gravity turned by the current body rate, T15 fc): tilt at h4 / h8,
           kin_cue/h4, kin_cue/h8, and the kinematic one-step tilt error at t (made at t-1).
  CONTEXT  context-only model: the recorded world-model input window itself (full state + action) at rows t, t-1,
           t-2, t-4, t-8, t-16, t-31; no model, no rollout.
  WM       KIN + world-model forecast WITHOUT disagreement: ensemble-mean path tilt / tilt rate / |w| at steps 1, 4, 8
           (policy actions), cue/h4, cue/h8, and the world model's one-step tilt error at t (mean of heads, made at t-1).
  WMD      WM + disagreement: log of penalty_now (deployed penalty, step 1 on the recorded context), stock/h4, stock/h8,
           dis_mean tilt / ang_vel at h1 / h4 / h8, dis_paths tilt / ang_vel at h4 / h8, cue_sd/h8; vote/h4, vote/h8;
           and the collapse ratios log(stock step 8 / penalty_now), log(stock/h8 / penalty_now) (C0's quantity).
  WMD and WM differ ONLY by the disagreement inputs; WM nests KIN nests RECENT nests NOW.
Learner (the same for every probe). L2 logistic regression, features standardized on the training rows (clipped to
  +-8 sd), class-balanced weights, L2 from L2_GRID by inner episode-level cross-validation (weighted log-loss).
  Correction (10 Dec, after the first run; the rule is otherwise unchanged): the class-balanced weights are computed
  inside every inner and outer fit from that fit's own training rows (the inner log-loss that picks L2 is weighted
  from the outer fit's training rows). The first run computed them once on all rows, so held-out labels moved the
  two weights of every fit. With --previous DIR the report prints that run's verdict and labels beside these.
Splits (episode level). Every development episode (dev or cal split, A and C pooled) gets fold sha256("t10probe:" +
  episode key) mod 5. Outer fold k is scored by a probe fitted on the other four folds. Its alarm threshold, per batch,
  is set on the other four folds' surviving segments of that batch from inner out-of-fold scores (each inner fold
  scored by a probe fitted without it, at the chosen L2), at TARGET_FA. Fixed scores get thresholds from the same
  segments. No episode's own label or row ever sets its score or its threshold.
Controls: cue_now (current tilt + rotation, T15 rule), kin_cue/h8 (kinematic projection cue), probe NOW, probe RECENT
  (recent motion), probe KIN, probe CONTEXT (context-only model). Candidates: probe WM, probe WMD. penalty_now is
  reported as the deployed signal (descriptive).
Readout per batch (A, C), on every development episode, each scored out of fold:
  fall unit   the grid rows of one fall episode with L in WINDOW (9 rows); missed = no alarm there; lead = the largest
              L with an alarm (earliest alarm), in s; WARNING TIME = lead if detected else 0 (mean over fall units).
  false alarm a surviving segment = 9 consecutive grid rows of an episode without a fall (same exposure as a fall
              unit); FA = share of segments with an alarm. Also: share of surviving episodes with any alarm, share
              of fall episodes with an alarm at L > FAR_ROWS (descriptive).
  intervals   95 % episode-cluster bootstrap (B = 2000, seed 0, per batch); every score shares the draws (paired).
              The folds and fitted probes are held fixed: fitting variability is not in the interval.
  secondary   matched-rate (never a verdict): each score thresholded on the batch's own readout segments at TARGET_FA;
              warning time, det, FA (points). AUROC of unit maxima (fall units vs segments).
Reading rule (per model; comparison = candidate c against reference r in batch b):
  COVERAGE    a batch needs >= MIN_FALL_UNITS fall units and >= MIN_SURV_EPISODES surviving episodes, else
              INCONCLUSIVE (coverage).
  comparable  both realized FA <= FA_LIMIT and |FA(c) - FA(r)| <= FA_MATCH, else INCONCLUSIVE (FA).
  GAIN        comparable and warning time(c) - warning time(r) >= MIN_GAIN_S with the interval's lower end > 0.
  NO GAIN     comparable and not GAIN.
  Q1 (each candidate): ADDS LEAD TIME iff GAIN against every control in both batches; NO USEFUL GAIN if any
     comparison is NO GAIN; otherwise INCONCLUSIVE.
  Q2 (disagreement): WMD against WM in both batches: DISAGREEMENT ADDS iff GAIN in both; NO ADDED LEAD TIME if any
     NO GAIN; otherwise INCONCLUSIVE.
  OUTCOME  PASS WITH DISAGREEMENT iff Q1(WMD) adds and Q2 adds; PASS WITHOUT DISAGREEMENT iff Q1(WM) or Q1(WMD) adds
     and Q2 does not; otherwise NO PASS. A PASS proposes a separate control test (not part of this probe) and
     nothing else: the T15 sealed holdout stays unspent either way.
Missed falls, false alarms, lead time and the miss rate are printed for every score and batch whatever the verdict.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import uncertainty_followups as uf  # noqa: E402
import uncertainty_replay as ur  # noqa: E402

WINDOW = (10, 50)            # rows before the fall: 0.2 .. 1.0 s at 0.02 s
FAR_ROWS = 100               # fall-episode rows further than this from the fall are training negatives
RECENT_LAGS = (1, 2, 5, 10, 20, 30)
CONTEXT_LAGS = (0, 1, 2, 4, 8, 16, 31)
N_FOLDS = 5
L2_GRID = (0.1, 1.0, 10.0, 100.0, 1000.0)
CLIP_SD = 8.0
LOG_EPS = 1e-6
TARGET_FA = 0.10
FA_LIMIT = 0.15              # target + 0.05
FA_MATCH = 0.03
MIN_GAIN_S = 0.10            # one grid stride (5 rows): a smaller gain is below the readout's resolution
MIN_FALL_UNITS = 20
MIN_SURV_EPISODES = 5
N_BOOT = 2000
SEED = 0
GROUPS = ("NOW", "RECENT", "KIN", "CONTEXT", "WM", "WMD")
FIXED = ("cue_now", "kin_cue/h8", "penalty_now")
CONTROLS = ("cue_now", "kin_cue/h8", "probe:NOW", "probe:RECENT", "probe:KIN", "probe:CONTEXT")
CANDIDATES = ("probe:WM", "probe:WMD")
Q2_PAIR = ("probe:WMD", "probe:WM")
NESTED = {"NOW": (), "RECENT": ("NOW",), "KIN": ("NOW", "RECENT"), "CONTEXT": (), "WM": ("NOW", "RECENT", "KIN"),
          "WMD": ("NOW", "RECENT", "KIN", "WM")}       # group -> groups whose own blocks it also contains


# ---------------------------------------------------------------- features (pure numpy)
def _motion(S, t, n):
    g, w = S[t, n, 6:9], S[t, n, 3:6]
    return ur.tilt_deg(g), ur.tilt_rate(g, w), np.linalg.norm(w, axis=-1)


def _log(x):
    return np.log(np.asarray(x, np.float64) + LOG_EPS)


def feature_blocks(tr, o, ro, rp, stats, rule, dt):
    """Own feature block of every group {group: {name: [W]}} (a group's inputs = its block + its NESTED blocks) and the
    fixed scores {name: [W]}, on rows o = [(t, env)]. ro: the policy-action rollout from row t; rp: the recorded
    one-step rollout from row t-1. Only rows <= t of the trace are read."""
    S, A = tr["state"].astype(np.float64), tr["action"].astype(np.float64)
    t, n = o[:, 0], o[:, 1]
    if (t - (ur.HISTORY - 1) < 0).any():
        raise ValueError("a row without its 31 history rows")
    now = S[t, n]
    tilt0, rate0, wn0 = _motion(S, t, n)
    B = {"NOW": dict(tilt=tilt0, tilt_rate=rate0, absw=wn0, abs_roll_rate=np.abs(now[:, 3]),
                     abs_pitch_rate=np.abs(now[:, 4]))}
    lag = np.stack([np.stack(_motion(S, t - k, n)) for k in range(31)])           # [31, 3, W]: tilt, rate, |w| at t-k
    rec = {f"{q}_m{k}": lag[k, i] for k in RECENT_LAGS for i, q in enumerate(("tilt", "tilt_rate", "absw"))}
    rec.update({f"{q}_max30": lag[:, i].max(0) for i, q in enumerate(("tilt", "tilt_rate", "absw"))})
    rec.update(tilt_change10=tilt0 - lag[10, 0], vx=now[:, 0], vy=now[:, 1], vz=now[:, 2],
               speed_xy_mean10=np.mean([np.linalg.norm(S[t - k, n, 0:2], axis=-1) for k in range(10)], 0))
    B["RECENT"] = rec
    f = uf.fc_source(tr, o, ro, stats, rule, dt)
    err = uf.one_step_errors(tr, o, rp, stats, dt)
    kin_g = np.stack([uf.kin_gravity(now[:, 6:9], now[:, 3:6], k * dt) for k in (4, 8)])
    B["KIN"] = {"kin_tilt/h4": ur.tilt_deg(kin_g[0]), "kin_tilt/h8": ur.tilt_deg(kin_g[1]),
                "kin_cue/h4": f["scores"]["kin_cue/h4"], "kin_cue/h8": f["scores"]["kin_cue/h8"],
                "err_kin": err["err_kin"]}
    B["CONTEXT"] = {f"{x}{j}_m{k}": v[:, j] for k in CONTEXT_LAGS for x, v in (("s", S[t - k, n]), ("a", A[t - k, n]))
                    for j in range(v.shape[1])}
    d = ur.derive(ro, stats, dt, recorded_state=now)
    add = ur.additions(d, rule)
    wm = {f"{q}_mean_s{h}": d[k][h - 1, 0] for h in ur.STEPS for q, k in (("tilt", "tilt"), ("tilt_rate", "rate"),
                                                                       ("absw", "wn"))}
    wm.update({"cue/h4": add["cue/h4"], "cue/h8": add["cue/h8"], "err_wm": err["err_wm"]})
    B["WM"] = wm
    stock = {h: d["stock"][:h].mean(0) for h in ur.STEPS}
    dis = {"log_penalty_now": _log(d["penalty_now"]), "log_stock/h4": _log(stock[4]), "log_stock/h8": _log(stock[8]),
           "log_cue_sd/h8": _log(f["scores"]["cue_sd/h8"]), "vote/h4": add["vote/h4"], "vote/h8": add["vote/h8"],
           "log_ratio_stock_s8": _log(d["stock"][7]) - _log(d["penalty_now"]),
           "log_ratio_stock_h8": _log(stock[8]) - _log(d["penalty_now"])}
    dis.update({f"log_dis_mean/{c}/h{h}": _log(add[f"dis_mean/{c}/h{h}"]) for c in ur.COMPS for h in ur.STEPS})
    dis.update({f"log_dis_paths/{c}/h{h}": _log(add[f"dis_paths/{c}/h{h}"]) for c in ur.COMPS for h in (4, 8)})
    B["WMD"] = dis
    fixed = {"cue_now": f["scores"]["cue_now"], "kin_cue/h8": f["scores"]["kin_cue/h8"],
             "penalty_now": d["penalty_now"]}
    return B, fixed


def design(blocks, group):
    """Feature matrix [W, F] and names of a group: its NESTED blocks then its own block."""
    names, cols = [], []
    for g in NESTED[group] + (group,):
        for k, v in blocks[g].items():
            names.append(f"{g}:{k}")
            cols.append(np.asarray(v, np.float64))
    X = np.column_stack(cols)
    if not np.isfinite(X).all():
        raise ValueError(f"non-finite feature in {group}: {[nm for nm, c in zip(names, cols) if not np.isfinite(c).all()]}")
    return X, names


# ---------------------------------------------------------------- learner (pure numpy)
def fit_logistic(X, y, w, l2, iters=100):
    """Weighted L2 logistic regression by Newton steps on standardized, clipped features (bias not penalized)."""
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = np.column_stack([np.ones(len(X)), np.clip((X - mu) / sd, -CLIP_SD, CLIP_SD)])
    b, R = np.zeros(Z.shape[1]), np.eye(Z.shape[1]) * l2
    R[0, 0] = 0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(Z @ b, -30, 30)))
        g = Z.T @ (w * (p - y)) + R @ b
        Hs = (Z * (w * p * (1 - p))[:, None]).T @ Z + R + 1e-9 * np.eye(len(b))
        step = np.linalg.solve(Hs, g)
        b -= step
        if np.abs(step).max() < 1e-7:
            break
    return dict(mean=mu, std=sd, w=b, l2=l2)


def predict(m, X):
    Z = np.clip((X - m["mean"]) / m["std"], -CLIP_SD, CLIP_SD)
    return 1 / (1 + np.exp(-np.clip(m["w"][0] + Z @ m["w"][1:], -30, 30)))


def train_labels(rows):
    """Row label and training use; use False = not used for training (fall rows with WINDOW[1] < L <= FAR_ROWS)."""
    fall = rows["outcome"] == "fall"
    pos = fall & (rows["lead"] >= WINDOW[0]) & (rows["lead"] <= WINDOW[1])
    neg = ~fall | (rows["lead"] > FAR_ROWS)
    return pos.astype(float), pos | neg


def balanced_weights(y, rows_in):
    """Class-balanced weights from the rows in rows_in only (one fit's training rows); 0 elsewhere."""
    w = np.zeros(len(y))
    pos, neg = rows_in & (y == 1), rows_in & (y == 0)
    if pos.any() and neg.any():
        n = pos.sum() + neg.sum()
        w[pos], w[neg] = 0.5 * n / pos.sum(), 0.5 * n / neg.sum()
    return w


def fold_of(episode_keys, k=N_FOLDS):
    return np.array([int(hashlib.sha256(f"t10probe:{e}".encode()).hexdigest()[:12], 16) % k for e in episode_keys])


def _logloss(p, y, w):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(-(w * (y * np.log(p) + (1 - y) * np.log(1 - p))).sum() / max(w.sum(), 1e-12))


def cross_fit(X, y, use, fold):
    """Outer out-of-fold scores [R] and, per outer fold k, the inner out-of-fold scores on rows of folds != k (at the
    chosen L2) for its thresholds. Every fit weights its own training rows only (balanced_weights).
    -> test [R], inner {k: [R] (nan on fold k)}, info {k: l2, coef}."""
    use = np.asarray(use, bool)
    test, inner, info = np.full(len(y), np.nan), {}, {}
    for k in np.unique(fold):
        tr_k = fold != k
        oof = {l2: np.full(len(y), np.nan) for l2 in L2_GRID}
        for j in np.unique(fold[tr_k]):
            fit_rows = tr_k & (fold != j) & use
            w = balanced_weights(y, fit_rows)
            for l2 in L2_GRID:
                oof[l2][fold == j] = predict(fit_logistic(X[fit_rows], y[fit_rows], w[fit_rows], l2), X[fold == j])
        fit_k = tr_k & use
        w = balanced_weights(y, fit_k)                                  # the outer fit's own training rows
        loss = {l2: _logloss(oof[l2][fit_k], y[fit_k], w[fit_k]) for l2 in L2_GRID}
        best = min(L2_GRID, key=lambda l2: (loss[l2], -l2))             # ties -> the stronger penalty
        m = fit_logistic(X[fit_k], y[fit_k], w[fit_k], best)
        test[fold == k] = predict(m, X[fold == k])
        inner[k] = oof[best]
        info[int(k)] = dict(l2=best, inner_logloss={str(l2): v for l2, v in loss.items()}, coef=m["w"][1:].tolist())
    return test, inner, info


# ---------------------------------------------------------------- units, thresholds, readout (pure numpy)
def readout_units(rows):
    """Fall units (WINDOW rows of a fall episode) and surviving segments (as many consecutive rows as a full fall
    window) per episode. -> dict(idx, pos, episode, source)."""
    n_win = len(range(WINDOW[0], WINDOW[1] + 1, int(rows.get("stride", 5))))
    idx, pos, ep = [], [], []
    for e in np.unique(rows["episode"]):
        r = np.flatnonzero(rows["episode"] == e)
        r = r[np.argsort(rows["t"][r])]
        if rows["outcome"][r[0]] == "fall":
            z = r[(rows["lead"][r] >= WINDOW[0]) & (rows["lead"][r] <= WINDOW[1])]
            if len(z):
                idx.append(z), pos.append(True), ep.append(e)
        else:
            for i in range(0, len(r) - n_win + 1, n_win):
                idx.append(r[i:i + n_win]), pos.append(False), ep.append(e)
    src = np.array([rows["source"][i[0]] for i in idx]) if idx else np.array([])
    return dict(idx=idx, pos=np.array(pos, bool), episode=np.array(ep), source=src)


def unit_values(alarm, rows, U, dt):
    """Per unit: any alarm, and the earliest alarm's lead in s (0 if none)."""
    hit = np.array([bool(alarm[i].any()) for i in U["idx"]])
    lead = np.array([float(rows["lead"][i][alarm[i]].max()) * dt if alarm[i].any() else 0.0 for i in U["idx"]])
    return hit, lead


def metrics(alarm, rows, U, dt, W=None):
    """Point metrics (and bootstrap draws when W [B, units] is given) of one alarm array."""
    hit, lead = unit_values(alarm, rows, U, dt)
    p, q = U["pos"], ~U["pos"]
    mean = lambda x: float(np.mean(x)) if len(x) else float("nan")   # noqa: E731
    surv_eps = np.unique(U["episode"][q])
    ep_alarm = [bool(alarm[rows["episode"] == e].any()) for e in surv_eps]
    out = dict(fall_units=int(p.sum()), missed=int((~hit[p]).sum()), det=mean(hit[p]), miss_rate=mean(~hit[p]),
               warning_s=mean(lead[p]), lead_median_detected_s=float(np.median(lead[p][hit[p]])) if hit[p].any() else float("nan"),
               surviving_segments=int(q.sum()), false_alarms=int(hit[q].sum()), fa=mean(hit[q]),
               surviving_episodes=int(len(surv_eps)), fa_episode=mean(ep_alarm))
    far = (rows["outcome"] == "fall") & (rows["lead"] > FAR_ROWS)
    far_eps = np.unique(rows["episode"][far])
    out["early_alarm_fall_episodes"] = mean([bool(alarm[far & (rows["episode"] == e)].any()) for e in far_eps])
    if W is None:
        return out, None
    with np.errstate(invalid="ignore", divide="ignore"):
        draws = dict(warning_s=(W[:, p] * lead[p]).sum(1) / W[:, p].sum(1),
                     det=(W[:, p] * hit[p]).sum(1) / W[:, p].sum(1),
                     fa=(W[:, q] * hit[q]).sum(1) / W[:, q].sum(1))
    for k, v in draws.items():
        out[f"{k}_ci"] = ur.ci(v)
    return out, draws


def compare(c, r, mc, mr, dc, dr, coverage_ok):
    """One comparison of candidate c against reference r in one batch (metrics m*, draws d*)."""
    res = dict(candidate=c, reference=r, fa=[mc["fa"], mr["fa"]], warning_s=[mc["warning_s"], mr["warning_s"]],
               det=[mc["det"], mr["det"]], missed=[mc["missed"], mr["missed"]],
               fa_ci=[mc.get("fa_ci"), mr.get("fa_ci")], false_alarms=[mc.get("false_alarms"), mr.get("false_alarms")],
               segments=[mc.get("surviving_segments"), mr.get("surviving_segments")],
               warning_s_ci=[mc.get("warning_s_ci"), mr.get("warning_s_ci")])
    for k in ("warning_s", "det", "fa"):
        res[f"{k}_diff"] = mc[k] - mr[k]
        res[f"{k}_diff_ci"] = ur.ci(dc[k] - dr[k])
    comparable = max(mc["fa"], mr["fa"]) <= FA_LIMIT and abs(mc["fa"] - mr["fa"]) <= FA_MATCH
    if not coverage_ok:
        res["label"] = "INCONCLUSIVE (coverage)"
    elif not comparable:
        res["label"] = "INCONCLUSIVE (FA)"
    elif res["warning_s_diff"] >= MIN_GAIN_S and res["warning_s_diff_ci"][0] > 0:
        res["label"] = "GAIN"
    else:
        res["label"] = "NO GAIN"
    return res


def combine(labels, yes, no):
    if labels and all(x == "GAIN" for x in labels):
        return yes
    return no if any(x == "NO GAIN" for x in labels) else "INCONCLUSIVE"


def verdict(comparisons):
    """comparisons {batch: [compare(...)]} -> Q1 per candidate, Q2, OUTCOME."""
    allc = [c for v in comparisons.values() for c in v]
    q1 = {x: combine([c["label"] for c in allc if c["candidate"] == x and c["reference"] in CONTROLS],
                     "ADDS LEAD TIME", "NO USEFUL GAIN") for x in CANDIDATES}
    q2 = combine([c["label"] for c in allc if (c["candidate"], c["reference"]) == Q2_PAIR],
                 "DISAGREEMENT ADDS", "NO ADDED LEAD TIME")
    wmd, wm = (q1[x] == "ADDS LEAD TIME" for x in Q2_PAIR)
    if wmd and q2 == "DISAGREEMENT ADDS":
        outcome = "PASS WITH DISAGREEMENT"
    elif wm or wmd:
        outcome = "PASS WITHOUT DISAGREEMENT"
    else:
        outcome = "NO PASS"
    return dict(Q1=q1, Q2=q2, OUTCOME=outcome)


def evaluate(rows, scores, fold, inner, dt, n_boot=N_BOOT, seed=SEED):
    """Thresholds per (score, outer fold, batch) from the training folds' surviving segments, alarms, readout,
    comparisons and verdict. scores {name: [R] out-of-fold (learned) or raw (fixed)}; inner {name: {k: [R]}} for the
    learned scores (fixed scores use their raw values)."""
    U_all = readout_units(rows)
    seg_fold = np.array([fold[i[0]] for i in U_all["idx"]])
    thr, alarm = {}, {}
    for name, s in scores.items():
        a = np.zeros(len(s), bool)
        thr[name] = {}
        for k in np.unique(fold):
            src_k = inner[name][k] if name in inner else s
            for b in np.unique(rows["source"]):
                neg = [i for i, p_, f_, sr in zip(U_all["idx"], U_all["pos"], seg_fold, U_all["source"])
                       if not p_ and f_ != k and sr == b]
                t_ = ur.threshold_at_fa(np.array([src_k[i].max() for i in neg]), TARGET_FA) if neg else float("inf")
                thr[name][f"{int(k)}/{b}"] = t_
                m = (fold == k) & (rows["source"] == b)
                a[m] = s[m] > t_
        alarm[name] = a
    table, comps, matched, auc, cov = {}, {}, {}, {}, {}
    for b in np.unique(rows["source"]):
        sel = rows["source"] == b
        sub = dict({k: v[sel] for k, v in rows.items() if isinstance(v, np.ndarray) and len(v) == len(sel)},
                   stride=rows.get("stride", 5))
        U = readout_units(sub)
        W = ur.cluster_weights(U, n_boot, seed)
        table[b], draws = {}, {}
        for name in scores:
            table[b][name], draws[name] = metrics(alarm[name][sel], sub, U, dt, W)
            mx = np.array([scores[name][sel][i].max() for i in U["idx"]])
            auc[name, b] = ur.auroc(mx[U["pos"]], mx[~U["pos"]]) if U["pos"].any() and (~U["pos"]).any() else float("nan")
            t_m = ur.threshold_at_fa(mx[~U["pos"]], TARGET_FA) if (~U["pos"]).any() else float("inf")
            matched[name, b], _ = metrics(scores[name][sel] > t_m, sub, U, dt)
            table[b][name]["auroc"] = auc[name, b]
        n_surv = len(np.unique(U["episode"][~U["pos"]]))
        cov[b] = dict(fall_units=int(U["pos"].sum()), surviving_episodes=int(n_surv),
                      ok=bool(U["pos"].sum() >= MIN_FALL_UNITS and n_surv >= MIN_SURV_EPISODES))
        pairs = [(c, r) for c in CANDIDATES for r in CONTROLS] + [Q2_PAIR]
        comps[b] = [compare(c, r, table[b][c], table[b][r], draws[c], draws[r], cov[b]["ok"]) for c, r in pairs
                    if c in scores and r in scores]
    sec = {b: {f"{c} - {r}": dict(warning_s_diff=matched[c, b]["warning_s"] - matched[r, b]["warning_s"],
                                  det_diff=matched[c, b]["det"] - matched[r, b]["det"],
                                  fa=[matched[c, b]["fa"], matched[r, b]["fa"]])
               for c, r in [(c, r) for c in CANDIDATES for r in CONTROLS] + [Q2_PAIR] if c in scores and r in scores}
           for b in table}
    return dict(thresholds=thr, table=table, coverage=cov, comparisons=comps, matched_rate=sec,
                verdict=verdict(comps)), alarm


# ---------------------------------------------------------------- run (reads the dev data through the T15 guards)
def assemble(wm, traces, dev_dir, cache, policies=None):
    """Rows (dev + cal, paired as fm), feature blocks and fixed scores; every guard of uf.dev_inputs / run_fm."""
    rep, model, stats, desc, data = uf.dev_inputs(wm, traces, dev_dir, "dev")
    rule = ur.recorded_rate_rule(rep["params"])
    cal_read = {r["sha256"] for r in rep["read"] if "cal" in r["splits"]}
    if any(tr["_sha"] not in cal_read for tr in data.values()):
        raise SystemExit("[t10probe] REFUSED: a trace whose calibration split the dev run did not read")
    st, key = rep["settings"], uf.base_key(rep, desc)
    grid = [(name, tr, ur.grid_rows(tr, name, tr["_sha"], ("dev", "cal"), st["stride"], st["split_seed"]))
            for name, tr in data.items()]
    grid = [g for g in grid if len(g[2]["t"])]
    if not grid:
        raise SystemExit("[t10probe] no development row")
    rows_all = ur._cat_rows([r for _, _, r in grid])
    if not set(np.unique(rows_all["split"])) <= {"dev", "cal"}:
        raise SystemExit("[t10probe] REFUSED: a row outside the dev / cal splits")
    rows_sha = hashlib.sha256(np.ascontiguousarray(np.column_stack([rows_all["t"], rows_all["n"]]), np.int64).tobytes()
                              + "".join(tr["_sha"] for tr in data.values()).encode()).hexdigest()
    if rows_sha != rep["rows_sha256"]:
        raise SystemExit("[t10probe] REFUSED: rows differ from the dev run's rows (traces, their order or settings)")
    pols = {n: ur.policy_for(n, tr, stats, policies or {}, rep["seed"]) for n, tr in data.items()} \
        if st["actions"] == "policy" else {}
    parts, pairing, dts = [], {}, set()
    for name, tr, r in grid:
        ok, gap = uf.prev_pairing(tr, name, r)
        if gap > 1e-6:
            raise SystemExit(f"[t10probe] REFUSED: {name}: next_state[t-1] != state[t] on a paired row ({gap})")
        pairing[name] = dict(rows=int(len(ok)), paired=int(ok.sum()), unpaired=int((~ok).sum()))
        r = {k: (v[ok] if isinstance(v, np.ndarray) and len(v) == len(ok) else v) for k, v in r.items()}
        o = np.column_stack([r["t"], r["n"]])
        ro = ur.rollouts(model, stats, tr, name, o, st["actions"], pols.get(name), cache, key)
        rp = ur.rollouts(model, stats, tr, f"{name} previous step", o - [1, 0], "recorded", None, cache, key)
        dt = float(tr["_meta"]["step_dt"])
        dts.add(dt)
        parts.append((r, feature_blocks(tr, o, ro, rp, stats, rule, dt)))
    if len(dts) != 1:
        raise SystemExit(f"[t10probe] traces with different step_dt {sorted(dts)}")
    rows = ur._cat_rows([r for r, _ in parts])
    rows["stride"] = st["stride"]
    blocks = {g: {k: np.concatenate([p[1][0][g][k] for p in parts]) for k in parts[0][1][0][g]} for g in GROUPS}
    fixed = {k: np.concatenate([p[1][1][k] for p in parts]) for k in FIXED}
    meta = dict(rep=rep, rule=rule, rows_sha=rows_sha, pairing=pairing, dt=dts.pop(),
                policies={n: p[2] for n, p in pols.items()} or None,
                traces={n: tr["_sha"] for n, tr in data.items()})
    return rows, blocks, fixed, meta


def run(wm, traces, dev_dir, out, cache, policies=None, n_boot=N_BOOT, previous=None):
    t0 = time.time()
    out = Path(out)
    prev = json.loads((Path(previous) / "probe.json").read_text()) if previous else None
    if out.exists():
        raise SystemExit(f"[t10probe] {out} exists")
    rows, blocks, fixed, meta = assemble(wm, traces, dev_dir, cache, policies)
    y, use = train_labels(rows)
    fold = fold_of(rows["episode_key"])
    scores, inner, fits, names = dict(fixed), {}, {}, {}
    for g in GROUPS:
        X, names[g] = design(blocks, g)
        scores[f"probe:{g}"], inner[f"probe:{g}"], fits[g] = cross_fit(X, y, use, fold)
        print(f"[t10probe] probe {g}: {X.shape[1]} inputs, L2 by fold {[fits[g][k]['l2'] for k in sorted(fits[g])]}",
              flush=True)
    res, alarm = evaluate(rows, scores, fold, inner, meta["dt"], n_boot)
    eps = {b: {o: int(len(np.unique(rows["episode"][(rows["source"] == b) & (rows["outcome"] == o)])))
               for o in ("fall", "timeout", "censored")} for b in np.unique(rows["source"])}
    res.update(kind="t10 fall-risk probe (#10, DEVELOPMENT DATA ONLY: dev + cal splits; the T15 fresh split never built)",
               design=dict(window_rows=list(WINDOW), far_rows=FAR_ROWS, folds=N_FOLDS, l2_grid=list(L2_GRID),
                           target_fa=TARGET_FA, fa_limit=FA_LIMIT, fa_match=FA_MATCH, min_gain_s=MIN_GAIN_S,
                           min_fall_units=MIN_FALL_UNITS, min_surviving_episodes=MIN_SURV_EPISODES, n_boot=n_boot,
                           seed=SEED, controls=list(CONTROLS), candidates=list(CANDIDATES), q2=list(Q2_PAIR)),
               model=meta["rep"]["model"], rule=meta["rule"], traces=meta["traces"], rows_sha256_dev_run=meta["rows_sha"],
               dev_report_sha256=ur.sha256(Path(dev_dir) / "replay_dev.json"), pairing=meta["pairing"], step_dt=meta["dt"],
               episodes=eps, splits_read=sorted(np.unique(rows["split"]).tolist()),
               train_rows=dict(positive=int((y * use).sum()), negative=int(((1 - y) * use).sum()),
                               unused=int((~use).sum())),
               folds={str(k): int(len(np.unique(rows["episode"][fold == k]))) for k in range(N_FOLDS)},
               fits={g: dict(inputs=names[g], folds=fits[g]) for g in GROUPS}, policies=meta["policies"],
               code_sha256=ur.sha256(__file__), wall_s=round(time.time() - t0, 1))
    if prev is not None:
        if prev.get("rows_sha256_dev_run") != res["rows_sha256_dev_run"] or prev.get("model", {}).get("sha256") != res["model"]["sha256"]:
            raise SystemExit("[t10probe] --previous is a run on other rows or another model")
        res["previous"] = dict(dir=str(previous), sha256=ur.sha256(Path(previous) / "probe.json"),
                               code_sha256=prev.get("code_sha256"), verdict=prev["verdict"],
                               labels={b: {f"{c['candidate']} - {c['reference']}": c["label"] for c in v}
                                       for b, v in prev["comparisons"].items()})
    out.mkdir(parents=True)
    np.savez(out / "probe_rows.npz", fold=fold, label=y, train_use=use,
             **{f"row/{k}": v for k, v in rows.items() if isinstance(v, np.ndarray)},
             **{f"score/{k}": v for k, v in scores.items()}, **{f"alarm/{k}": v for k, v in alarm.items()})
    (out / "probe.json").write_text(json.dumps(ur._safe(res), indent=1))
    text = report_text(res)
    (out / "probe.txt").write_text(text)
    print(text, flush=True)
    return res


def report_text(res):
    f = ur._f
    ci = lambda c: f"[{f(c[0])}, {f(c[1])}]"                                      # noqa: E731
    prev = res.get("previous", {}).get("labels")
    L = [f"T10 FALL-RISK PROBE  {res['kind']}", f"model {res['model']['sha256'][:12]}  rows {res['rows_sha256_dev_run'][:12]}"
         f"  splits read {res['splits_read']}  step {res['step_dt']} s  window {res['design']['window_rows']} rows",
         f"episodes {json.dumps(res['episodes'])}  train rows {json.dumps(res['train_rows'])}"]
    for b, tab in res["table"].items():
        cv = res["coverage"][b]
        L.append(f"\n[{b}] fall units {cv['fall_units']}, surviving episodes {cv['surviving_episodes']}"
                 f" (coverage {'ok' if cv['ok'] else 'SHORT'})")
        L.append("  score            missed/falls  det    warning s [95%]           lead med s  FA seg [95%]          "
                 "FA ep   early  AUROC")
        for name, m in tab.items():
            L.append(f"  {name:16s} {m['missed']:3d}/{m['fall_units']:<3d}       {f(m['det'])}  {f(m['warning_s'])} "
                     f"{ci(m['warning_s_ci']):18s} {f(m['lead_median_detected_s'])}       {f(m['fa'])} {ci(m['fa_ci']):18s}"
                     f" {f(m['fa_episode'])}  {f(m['early_alarm_fall_episodes'])}  {f(m['auroc'])}")
        L.append("  comparisons (candidate - reference): d warning s [95%], d det | FA candidate k/n = rate [95%] /"
                 " reference k/n = rate [95%], d FA [95%] -> label" + ("  (previous run's label)" if prev else ""))
        for c in res["comparisons"][b]:
            fa = " / ".join(f"{c['false_alarms'][i]}/{c['segments'][i]} = {f(c['fa'][i])} {ci(c['fa_ci'][i])}"
                            for i in (0, 1))
            old = f"  (was {prev[b].get(c['candidate'] + ' - ' + c['reference'], '-')})" if prev else ""
            L.append(f"    {c['candidate']:12s} - {c['reference']:14s} {f(c['warning_s_diff'])} {ci(c['warning_s_diff_ci'])}"
                     f"  {f(c['det_diff'])} | FA {fa}, d {f(c['fa_diff'])} {ci(c['fa_diff_ci'])} -> {c['label']}{old}")
        L.append("  matched rate (secondary, thresholds on these segments): d warning s / d det")
        for k, v in res["matched_rate"][b].items():
            L.append(f"    {k:30s} {f(v['warning_s_diff'])} / {f(v['det_diff'])}  (FA {f(v['fa'][0])} / {f(v['fa'][1])})")
    v = res["verdict"]
    L.append("")
    for x, lab in v["Q1"].items():
        L.append(f"[t10probe] Q1 {x}: {lab}")
    L.append(f"[t10probe] Q2 disagreement (probe:WMD vs probe:WM): {v['Q2']}")
    if "previous" in res:
        pv = res["previous"]["verdict"]
        L.append(f"[t10probe] previous run {res['previous']['dir']} (weights on all rows): "
                 + "; ".join(f"Q1 {x} {pv['Q1'][x]}" for x in v["Q1"]) + f"; Q2 {pv['Q2']}; OUTCOME {pv['OUTCOME']}")
        L.append(f"[t10probe] OLD -> CORRECTED: OUTCOME {pv['OUTCOME']} -> {v['OUTCOME']}; Q2 {pv['Q2']} -> {v['Q2']}; "
                 + "; ".join(f"Q1 {x} {pv['Q1'][x]} -> {v['Q1'][x]}" for x in v["Q1"]))
    L.append(f"[t10probe] OUTCOME {v['OUTCOME']} (development data only; the T15 sealed holdout is unspent)")
    return "\n".join(L)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--wm", required=True)
    p.add_argument("--trace", action="append", required=True, metavar="NAME=PATH")
    p.add_argument("--dev", type=Path, required=True, help="the T15 dev report folder of this checkpoint")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--policy", action="append", default=[], metavar="NAME=PATH")
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    p.add_argument("--previous", type=Path, help="an earlier probe output folder of this model, for old vs corrected")
    a = p.parse_args(argv)
    traces = [tuple(x.split("=", 1)) for x in a.trace]
    pols = dict(x.split("=", 1) for x in a.policy)
    run(a.wm, traces, a.dev, a.out, a.cache, pols, a.n_boot, a.previous)
    return 0


if __name__ == "__main__":
    sys.exit(main())
