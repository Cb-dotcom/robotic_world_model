#!/usr/bin/env python3
"""T15 (#15) development follow-ups F-a and F-b (scope draft 2 Dec, section 5). Exploratory, DEV SPLIT ONLY.

Both read only traces that a T15 dev run already read (sha256 in its replay_dev.json `read` with split dev), only the
episodes whose hashed split is dev (same seed as that run), and refuse --split other than dev. They never build a
fresh or calibration row, never open a frozen config or a ledger, and never reserve the one-shot fresh read.
Loaders, rollouts and the rollout cache are uncertainty_replay's (same cache key: a rerun loads them).

F-a  signed head errors around command changes (recorded actions: the true next states belong to them).
     Event = a row c where the recorded x / y velocity command changes (differs from row c - 1) inside a dev episode
     (the yaw-rate command is left out: under heading control it changes every step, not only at a resample),
     with 31 history rows before c + min(OFFSETS) and H rows after c + max(OFFSETS). Groups, decided on recorded data:
       fall      the episode ends in a fall (terminated, not timed out) within FOLLOW rows after c;
       near-fall no fall within FOLLOW rows after c, all FOLLOW rows observed, and within rows c .. c + FOLLOW the
                 recorded tilt reaches NEAR_TILT_DEG or the recorded tilt rate reaches NEAR_RATE_DEG_S; split by a
                 return to stable gait within the same observed rows:
         recovered_near_fall   after the last such row, RECOVER_ROWS consecutive rows with tilt < STABLE_TILT_DEG and
                               |tilt rate| < STABLE_RATE_DEG_S;
         unresolved_near_fall  the others (still up FOLLOW rows later, but no sustained stable gait observed);
       nonfall   the other fully observed events; matched_nonfall = for each fall event (random order, seed 0) the
                 unused non-fall event of the same source with the nearest command-change size |delta command|.
     Scoring rows t = c + offset (OFFSETS). Per head-driven path (and the ensemble-mean path), step 1 / 4 / 8, the
     signed error prediction - recorded: tilt (deg); per component (body frame, state 0:6) vx, vy (m/s), roll_rate,
     pitch_rate, yaw_rate (rad/s); v_along = lin vel x/y error projected on the direction of the command change
     (m/s; signed the same way for every event); and the old magnitudes rotation |ang vel|, velocity |lin vel| (a
     direction reversal cancels in them: kept for comparison only).
     Intervals: episode-cluster bootstrap per source (events of one episode are resampled together), for each group
     and for the contrasts CONTRASTS (group a - group b of the signed head-mean error). Near-falls are not matched on
     |delta command|: their contrasts with matched_nonfall are descriptive.
F-b  (EXPLORATORY, development data only; no claim) second-most-unstable of the five head-driven 8-step forecasts. Per path p and row: instability
     u_p = max over steps 1..8 of max(tilt / tilt_deg, tilt rate / rate_deg_s) with the dev run's rule (the cue/h8
     definition). Scores on the same dev grid rows (policy actions as the dev run): second_path/h8 (2nd largest u over
     the head paths), worst_path/h8, mean_of_paths/h8, mean_rule/h8 and cue/h8 (ensemble-mean path), tilt_now,
     stock/h8. Common false-alarm budget: every score is thresholded on the pooled DEV surviving units at the dev
     run's target rate (exploratory: thresholds and readout on the same dev units).
fc   (EXPLORATORY, development data only; no claim) forecast check. The dev run's grid rows (dev + calibration splits,
     the same rows, so the dev run's policy rollouts are loaded from the cache); calibration rows only set the warning
     thresholds (as the dev run does), every readout is on dev rows. Every method starts from the same rows t.
     Methods, horizons h = 1, 4, 8 (state of row t + h):
       persist  the recorded state of row t held (tilt, body rates, vx, vy).
       kin      gravity turned with the recorded body angular velocity of row t held: g_dot = g x w (body frame, the
                rule of ur.tilt_rate), integrated exactly (g turns about -w by |w| h dt; dt = the trace's step_dt, the
                control step); body rates and velocities held (= persist for them).
       wm       wm[policy]: ensemble-mean path of the dev run's rollout (--actions of the dev run, policy; available at
                rollout time).
       wm_recorded  wm[recorded] (--recorded): the same rows rolled out by ur.rollouts(..., "recorded") (the rollout of
                F-a and of the dev run's error readout and pairs): recorded actions of rows t .. t+h-1 (the action at
                t is recorded in both). PRIMARY for Q1 prediction accuracy: the recorded future was produced by these
                actions. Its warning scores (suffix @rec) read future actions: diagnostic only. Computed if missing
                and cached under its own key (actions "recorded", policy None; the policy key differs).
       wm+u     wm with per-component disagreement: std (ddof 1) over the five head-driven paths at step h of tilt,
                roll / pitch / yaw rate, vx, vy (the cache keeps per-head mean-path predictions only for ang vel and
                gravity, so the path spread is used for every component; at h1 it equals the per-head spread); per
                rollout (wm and wm_recorded each with its own paths).
     Q1 prediction: forecast - recorded (signed, absolute) per component on all dev rows, on fall-zone rows (fall within
        LEAD_MAX rows) and on high-tilt rows without a fall within LEAD_MAX rows (recorded tilt >= HIGH_TILT_DEG).
     Q2 uncertainty: strata = FC_STRATA equal-count bins of cue_now (quantiles over the batch's dev rows); in each stratum
        "badly wrong" = |wm error| above its TOP_ERR_Q quantile; AUROC of the disagreement of that component and step;
        pooled within strata (pairs inside a stratum only, weight n_bad x n_ok); null = disagreement shuffled within
        each stratum (seed 0).
     Q3 warning: cue_now, kin_cue/h4, kin_cue/h8 (cue rule on the kinematic path), cue/h4, cue/h8 (wm), cue/h8+u =
        cue/h8 + s_u x cue_sd/h8 (cue_sd = std over the five head paths of each path's cue over steps 1..8; s_u = sd(cue/h8)
        / sd(cue_sd/h8) on dev rows without a fall in the label window, as combined_scale), penalty_now. Thresholds on the
        calibration units at the dev run's target rate; detection, realized FA, AUROC, lead on dev units. Near-falls:
        onset r = a recorded row with tilt >= NEAR_TILT_DEG or tilt rate >= NEAR_RATE_DEG_S and none in the LEAD_MAX rows
        before it, no fall within FOLLOW rows after r, all FOLLOW rows observed; recovered per RECOVERY (strict = F-a's
        rule, loose = 15 deg / 90 deg/s / 15 rows), applied to rows r .. r + FOLLOW as in F-a; a unit = the dev grid rows
        LEAD_MIN..LEAD_MAX rows before r; alarm fraction per score at its calibration threshold.
        With --recorded, Q2 and Q3 are also read for wm[recorded] (cue/h4@rec, cue/h8@rec, cue/h8+u@rec, own s_u).
     Intervals: 95 % episode-cluster bootstrap per batch (Q2: the top-decile labels are held fixed).
     Rows: fc rebuilds the dev run's grid rows and refuses unless their sha256 (rows + trace hashes, as run_dev) equals
        the dev report's rows_sha256. Any checkpoint runs with its own dev report (model sha256 checked against it).
fc-compare  side by side of two or more fc outputs on identical rows (rows_sha256, traces, unit, target FA): Q1 mean
     |err| and signed tilt bias, Q2 pooled AUROC, Q3 FA / det / AUROC, per batch (EXPLORATORY, dev only).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import uncertainty_replay as ur  # noqa: E402
from pre_reset_transitions import gather  # noqa: E402

FOLLOW = 100              # rows after a command change: one ANYmal command period (resampled every 100-120 steps)
OFFSETS = (-8, 0, 8)      # scoring rows relative to the command change
NEAR_TILT_DEG = 20.0      # near-fall: two thirds of the 30 deg instability tilt ...
NEAR_RATE_DEG_S = 120.0   # ... or a recorded tilt rate of 120 deg/s (about 2 rad/s roll / pitch)
STABLE_TILT_DEG = 10.0    # stable gait again: half the near-fall tilt ...
STABLE_RATE_DEG_S = 60.0  # ... and half the near-fall tilt rate (absolute) ...
RECOVER_ROWS = 25         # ... for 25 consecutive rows (0.5 s at the 0.02 s step; the width of the lead zone)
GROUPS = ("fall", "matched_nonfall", "recovered_near_fall", "unresolved_near_fall")
CONTRASTS = (("fall", "matched_nonfall"), ("recovered_near_fall", "matched_nonfall"),
             ("unresolved_near_fall", "matched_nonfall"), ("fall", "recovered_near_fall"),
             ("fall", "unresolved_near_fall"))
ERR_COMPS = ("tilt", "vx", "vy", "v_along", "roll_rate", "pitch_rate", "yaw_rate", "rotation", "velocity")


# ---------------------------------------------------------------- dev-only guard
def dev_inputs(wm, traces, dev_dir, split="dev"):
    """Refuse anything but the dev split of traces the dev run read; -> dev report, model, stats, branch, data."""
    if split != "dev":
        raise SystemExit(f"[t15 follow-up] REFUSED: split {split!r}: the follow-ups read the dev split only")
    rep = json.loads((Path(dev_dir) / "replay_dev.json").read_text())
    if rep.get("kind") != "t15 dev":
        raise SystemExit(f"[t15 follow-up] REFUSED: {dev_dir} is not a T15 dev run")
    wm_path = wm.split(":")[0]
    if ur.model_sha(wm_path) != rep["model"]["sha256"] or rep["model"]["branch"]["kind"] != "shared":
        raise SystemExit("[t15 follow-up] REFUSED: not the dev run's shared checkpoint")
    dev_read = {r["sha256"] for r in rep["read"] if "dev" in r["splits"]}
    model, stats, desc, data = ur.load_inputs(wm, traces, "shared")
    bad = [n for n, tr in data.items() if tr["_sha"] not in dev_read]
    if bad:
        raise SystemExit(f"[t15 follow-up] REFUSED: {bad} not read by this dev run (a new recording stays unread)")
    return rep, model, stats, desc, data


def base_key(rep, desc):
    return dict(version=ur.CACHE_VERSION, model=rep["model"]["sha256"], branch=desc, horizon=ur.H, history=ur.HISTORY)


# ---------------------------------------------------------------- F-a
def fa_events(tr, sha, split_seed=0):
    """Command-change events of dev episodes. -> list of dict(n, c, episode, group, dcmd, peak_tilt, peak_rate)."""
    st = tr["state"]
    tilt, rate = ur.tilt_deg(st[..., 6:9].astype(np.float64)), ur.tilt_rate(st[..., 6:9].astype(np.float64),
                                                                            st[..., 3:6].astype(np.float64))
    out = []
    for n, k, s, e, outcome in ur.episodes(tr):
        if ur.split_of(sha, n, k, split_seed) != "dev":
            continue
        cmd = tr["command"][s:e + 1, n, :2]                     # x / y velocity commands only
        for c in s + 1 + np.flatnonzero((cmd[1:] != cmd[:-1]).any(-1)):
            if c + min(OFFSETS) - (ur.HISTORY - 1) < s or c + max(OFFSETS) + ur.H - 1 > e:
                continue
            if outcome == "fall" and e - c <= FOLLOW:
                group = "fall"
            elif c + FOLLOW <= e:
                w = slice(c, c + FOLLOW + 1)
                hi = (tilt[w, n] >= NEAR_TILT_DEG) | (rate[w, n] >= NEAR_RATE_DEG_S)
                group = (("recovered_near_fall" if recovered(tilt[w, n], rate[w, n], hi) else "unresolved_near_fall")
                         if hi.any() else "nonfall")
            else:
                continue                                                # follow-up not observed
            out.append(dict(n=int(n), c=int(c), episode=f"{n}/{k}", group=group,
                            dcmd=float(np.linalg.norm(tr["command"][c, n, :2] - tr["command"][c - 1, n, :2])),
                            dvec=(tr["command"][c, n, :2] - tr["command"][c - 1, n, :2]).astype(float).tolist(),
                            peak_tilt=float(tilt[c:c + FOLLOW + 1, n].max()), peak_rate=float(rate[c:c + FOLLOW + 1, n].max())))
    return out


def recovered(tilt, rate, hi, stable_tilt=STABLE_TILT_DEG, stable_rate=STABLE_RATE_DEG_S, rows=RECOVER_ROWS):
    """`rows` consecutive stable rows (tilt < stable_tilt, |tilt rate| < stable_rate) after the last near-fall row hi,
    inside the observed window (defaults: F-a's rule)."""
    after = np.flatnonzero(hi)[-1] + 1
    ok = (tilt[after:] < stable_tilt) & (np.abs(rate[after:]) < stable_rate)
    return len(ok) >= rows and np.convolve(ok, np.ones(rows), "valid").max() >= rows


def match_nonfalls(events, seed=0):
    """Each fall event gets the unused non-fall event with the nearest |delta command| (falls in random order)."""
    falls = [i for i, x in enumerate(events) if x["group"] == "fall"]
    pool = [i for i, x in enumerate(events) if x["group"] == "nonfall"]
    for i in np.random.default_rng(seed).permutation(falls):
        if not pool:
            break
        j = min(pool, key=lambda q: abs(events[q]["dcmd"] - events[i]["dcmd"]))
        pool.remove(j)
        events[j] = dict(events[j], group="matched_nonfall", matched_to=events[i]["c"])
    return events


def signed_errors(ro, tr, o, stats, dcmd=None):
    """Signed error prediction - recorded, per path (0: mean, 1 + h: head h), step: {comp: [H, P, W]}. dcmd [W, 2]:
    the command change of each event (v_along = x / y velocity error along it; zero change -> 0)."""
    sm, ss = (np.asarray(stats[k], np.float64) for k in ("state_mean", "state_std"))
    phys = ro["fed"] * ss + sm                                              # [H, P, W, 45]
    y = gather(tr["next_state"], o, 0, ur.H).astype(np.float64).transpose(1, 0, 2)[:, None]   # [H, 1, W, 45]
    e = phys[..., 0:6] - y[..., 0:6]
    u = np.zeros((len(o), 2)) if dcmd is None else np.asarray(dcmd, np.float64)
    u = u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-12)
    return dict(tilt=ur.tilt_deg(phys[..., 6:9]) - ur.tilt_deg(y[..., 6:9]),
                vx=e[..., 0], vy=e[..., 1], v_along=(e[..., 0:2] * u).sum(-1),
                roll_rate=e[..., 3], pitch_rate=e[..., 4], yaw_rate=e[..., 5],
                rotation=np.linalg.norm(phys[..., 3:6], axis=-1) - np.linalg.norm(y[..., 3:6], axis=-1),
                velocity=np.linalg.norm(phys[..., 0:3], axis=-1) - np.linalg.norm(y[..., 0:3], axis=-1))


def episode_counts(episodes, n_boot, seed=0):
    """Episode-cluster bootstrap: per-episode multiplicities [n_boot, episodes] and each item's episode index."""
    eps, inv = np.unique(episodes, return_inverse=True)
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, len(eps), len(eps)), minlength=len(eps)) for _ in range(n_boot)]), inv


def episode_weights(episodes, n_boot, seed=0):
    """Episode-cluster bootstrap multiplicities [n_boot, events]: the events of one episode are resampled together."""
    C, inv = episode_counts(episodes, n_boot, seed)
    return C[:, inv]


def _wmean(W, x, sel):
    with np.errstate(invalid="ignore", divide="ignore"):
        return (W[:, sel] * x[sel]).sum(1) / W[:, sel].sum(1)


def fa_readout(model, stats, data, split_seed, cache, key, n_boot=2000):
    res = {}
    for name, tr in data.items():
        ev = match_nonfalls(fa_events(tr, tr["_sha"], split_seed))
        keep = [x for x in ev if x["group"] in GROUPS]
        res[name] = dict(events={g: sum(x["group"] == g for x in ev) for g in (*GROUPS, "nonfall")}, offsets={})
        if not keep:
            continue
        grp = np.array([x["group"] for x in keep])
        W = episode_weights([x["episode"] for x in keep], n_boot)
        for off in OFFSETS:
            o = np.array([(x["c"] + off, x["n"]) for x in keep], np.int64)
            ro = ur.rollouts(model, stats, tr, f"{name} F-a off {off:+d}", o, "recorded", None, cache, key)
            err = signed_errors(ro, tr, o, stats, [x["dvec"] for x in keep])
            cell, contrast = {}, {}
            for h in ur.STEPS:
                for comp in ERR_COMPS:
                    e = err[comp][h - 1]                                     # [P, events]
                    ev_mean = e[1:].mean(0)                                  # signed head-mean error per event
                    boot = {g: _wmean(W, ev_mean, grp == g) for g in GROUPS if (grp == g).any()}
                    for g in boot:
                        sel = grp == g
                        heads = e[1:, sel]
                        cell[f"{g}/h{h}/{comp}"] = dict(
                            n=int(sel.sum()), episodes=len({keep[i]["episode"] for i in np.flatnonzero(sel)}),
                            signed_head_mean=float(heads.mean()), ci=ur.ci(boot[g]),
                            signed_per_head=heads.mean(1).tolist(), signed_mean_path=float(e[0, sel].mean()),
                            abs_head_mean=float(np.abs(heads).mean()), head_sd=float(heads.std(0, ddof=1).mean()))
                    for a, b in CONTRASTS:
                        if a in boot and b in boot:
                            contrast[f"{a}-{b}/h{h}/{comp}"] = dict(
                                diff=float(ev_mean[grp == a].mean() - ev_mean[grp == b].mean()), ci=ur.ci(boot[a] - boot[b]))
            res[name]["offsets"][off] = cell
            res[name].setdefault("contrasts", {})[off] = contrast
        res[name]["near_fall_rule"] = dict(tilt_deg=NEAR_TILT_DEG, rate_deg_s=NEAR_RATE_DEG_S, follow_rows=FOLLOW,
                                           stable_tilt_deg=STABLE_TILT_DEG, stable_rate_deg_s=STABLE_RATE_DEG_S,
                                           recover_rows=RECOVER_ROWS)
    return res


def run_fa(wm, traces, dev_dir, out, cache, split="dev", n_boot=2000):
    rep, model, stats, desc, data = dev_inputs(wm, traces, dev_dir, split)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    res = dict(kind="t15 F-a (dev only, exploratory)", dev_report_sha256=ur.sha256(Path(dev_dir) / "replay_dev.json"),
               traces={n: tr["_sha"] for n, tr in data.items()}, offsets=list(OFFSETS), follow=FOLLOW,
               near_fall=dict(tilt_deg=NEAR_TILT_DEG, rate_deg_s=NEAR_RATE_DEG_S, stable_tilt_deg=STABLE_TILT_DEG,
                              stable_rate_deg_s=STABLE_RATE_DEG_S, recover_rows=RECOVER_ROWS),
               intervals="episode-cluster bootstrap per source (95 %)",
               sources=fa_readout(model, stats, data, rep["settings"]["split_seed"], cache, base_key(rep, desc), n_boot),
               code_sha256=ur.sha256(__file__))
    (out / "followup_fa.json").write_text(json.dumps(ur._safe(res), indent=1))
    L = [f"T15 F-a EXPLORATORY, development data only: signed head errors around command changes (recorded actions; "
         f"prediction - recorded; 95 % episode-cluster bootstrap) | near-fall: tilt >= {NEAR_TILT_DEG} deg or tilt rate >= "
         f"{NEAR_RATE_DEG_S} deg/s within {FOLLOW} rows, no fall; recovered: then {RECOVER_ROWS} consecutive rows with tilt < "
         f"{STABLE_TILT_DEG} deg and |tilt rate| < {STABLE_RATE_DEG_S} deg/s, else unresolved"]
    for src, r in res["sources"].items():
        L.append(f"{src}: events {json.dumps(r['events'])}")
        for off, cell in r["offsets"].items():
            for k, v in cell.items():
                L.append(f"  off {off:+d} {k:28s} n {v['n']:4d} heads {ur._f(v['signed_head_mean'])} "
                         f"[{ur._f(v['ci'][0])}, {ur._f(v['ci'][1])}] mean path {ur._f(v['signed_mean_path'])} "
                         f"|err| {ur._f(v['abs_head_mean'])} head sd {ur._f(v['head_sd'])} ({v['episodes']} episodes)")
        for off, cell in r.get("contrasts", {}).items():
            for k, v in cell.items():
                L.append(f"  off {off:+d} CONTRAST {k:44s} {ur._f(v['diff'])} [{ur._f(v['ci'][0])}, {ur._f(v['ci'][1])}]")
    text = "\n".join(L) + "\n"
    (out / "followup_fa.txt").write_text(text)
    print(text, flush=True)
    return res


# ---------------------------------------------------------------- F-b
FB_SCORES = ("second_path/h8", "worst_path/h8", "mean_of_paths/h8", "mean_rule/h8", "cue/h8", "tilt_now", "stock/h8")


def fb_scores(d, rule):
    """{score: [W]} on the same rows; see the module docstring."""
    u = np.maximum(d["tilt"][:ur.H] / rule["tilt_deg"], d["rate"][:ur.H] / rule["rate_deg_s"]).max(0)   # [P, W]
    paths = np.sort(u[1:], 0)
    return {"second_path/h8": paths[-2], "worst_path/h8": paths[-1], "mean_of_paths/h8": u[1:].mean(0),
            "mean_rule/h8": ur.unstable(d["tilt"][ur.H - 1, 0], d["rate"][ur.H - 1, 0], rule).astype(float),
            "cue/h8": u[0], "tilt_now": d["tilt_now"], "stock/h8": d["stock"][:ur.H].mean(0)}


def run_fb(wm, traces, dev_dir, out, cache, policies=None, split="dev"):
    rep, model, stats, desc, data = dev_inputs(wm, traces, dev_dir, split)
    rule = ur.recorded_rate_rule(rep["params"])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    st = rep["settings"]
    pols = {n: ur.policy_for(n, tr, stats, policies or {}, rep["seed"]) for n, tr in data.items()} if st["actions"] == "policy" else {}
    rows, d = ur.grid_scores(model, stats, data, ("dev",), st, pols, cache, base_key(rep, desc))
    if d is None:
        raise SystemExit("[t15 follow-up] no dev row")
    assert set(np.unique(rows["split"])) == {"dev"}, "F-b read a row outside the dev split"
    rows["stride"] = st["stride"]
    scores = fb_scores(d, rule)
    U = ur.units(rows, rep["unit"])
    thr = {k: ur.threshold_at_fa(ur.unit_max(v, U)[~U["pos"]], rep["target_fa"]) for k, v in scores.items()}
    tab, _, _ = ur.table(scores, rows, rep["unit"], thr, list(FB_SCORES), rep["n_boot"], rep["seed"])
    rows_sha = hashlib.sha256(np.ascontiguousarray(np.column_stack([rows["t"], rows["n"]]), np.int64).tobytes()).hexdigest()
    res = dict(kind="t15 F-b (dev only, exploratory)", unit=rep["unit"], target_fa=rep["target_fa"], settings=st,
               budget="thresholds on the pooled dev surviving units at the dev run's target rate (same units as the readout)",
               rule=rep["params"]["rule"], thresholds=thr, table=tab, rows_sha256=rows_sha,
               dev_report_sha256=ur.sha256(Path(dev_dir) / "replay_dev.json"),
               policies={n: p[2] for n, p in pols.items()} or None, code_sha256=ur.sha256(__file__))
    (out / "followup_fb.json").write_text(json.dumps(ur._safe(res), indent=1))
    text = ("F-b EXPLORATORY, development data only: thresholds and readout on the same dev units; no claim.\n"
            + ur.report_text(res))
    (out / "followup_fb.txt").write_text(text)
    print(text, flush=True)
    return res


# ---------------------------------------------------------------- fc (forecast check)
FC_COMPS = ("tilt", "roll_rate", "pitch_rate", "yaw_rate", "vx", "vy")
FC_SUBSETS = ("all", "fall_zone", "high_tilt_no_fall")
FC_SCORES = ("cue_now", "kin_cue/h4", "kin_cue/h8", "cue/h4", "cue/h8", "cue/h8+u", "penalty_now")
REC = "@rec"                      # suffix of the scores of the recorded-action rollout (future actions: diagnostic only)
FC_SCORES_REC = tuple(f"{k}{REC}" for k in ("cue/h4", "cue/h8", "cue/h8+u"))
# paired (candidate, baseline) on the same units and bootstrap draws: does a forecast / disagreement add over the controls
FC_PAIRS = (("cue/h8", "cue_now"), ("cue/h8+u", "cue_now"), ("kin_cue/h8", "cue_now"),
            ("cue/h8", "kin_cue/h8"), ("cue/h8+u", "kin_cue/h8"), ("cue/h8+u", "cue/h8"))
FA_FLAG = 0.05                    # |realized FA candidate - baseline| above this: the det difference is partly an FA difference
FC_MODELS = ("wm", "wm_recorded")
HIGH_TILT_DEG = STABLE_TILT_DEG   # high tilt: recorded tilt >= 10 deg, outside the strict "stable gait" band
FC_STRATA = 5                     # equal-count bins of cue_now over the batch's dev rows
TOP_ERR_Q = 0.9                   # badly wrong: |error| above the stratum's 0.9 quantile (top decile)
LOOSE_STABLE_TILT_DEG, LOOSE_STABLE_RATE_DEG_S, LOOSE_RECOVER_ROWS = 15.0, 90.0, 15
RECOVERY = dict(strict=(STABLE_TILT_DEG, STABLE_RATE_DEG_S, RECOVER_ROWS),            # F-a's rule
                loose=(LOOSE_STABLE_TILT_DEG, LOOSE_STABLE_RATE_DEG_S, LOOSE_RECOVER_ROWS))


def kin_gravity(g, w, t):
    """Body-frame gravity after t s of constant body angular velocity w under g_dot = g x w (ur.tilt_rate's rule),
    exact: g turns about -w by |w| t (Rodrigues)."""
    wn = np.linalg.norm(w, axis=-1, keepdims=True)
    k, th = -w / np.maximum(wn, 1e-12), wn * t
    return g * np.cos(th) + np.cross(k, g) * np.sin(th) + k * (k * g).sum(-1, keepdims=True) * (1 - np.cos(th))


def _comps(x):
    """{component: [...]} of physical states [..., 45]: tilt (deg), body rates (rad/s), vx, vy (m/s)."""
    return dict(tilt=ur.tilt_deg(x[..., 6:9]), roll_rate=x[..., 3], pitch_rate=x[..., 4], yaw_rate=x[..., 5],
                vx=x[..., 0], vy=x[..., 1])


def fc_source(tr, o, ro, stats, rule, dt, rec=None):
    """Forecasts of every method on the same rows o, the recorded truth, the head-path disagreement and the warning
    scores. ro: the rollout of the dev run's actions; rec: recorded-action rollout (optional)."""
    sm, ss = (np.asarray(stats[k], np.float64) for k in ("state_mean", "state_std"))
    now = tr["state"][o[:, 0], o[:, 1]].astype(np.float64)                      # [W, 45] row t
    y = gather(tr["next_state"], o, 0, ur.H).astype(np.float64)                  # [W, H, 45]: [:, k-1] = row t + k
    g, w = now[:, 6:9], now[:, 3:6]
    kin_g = np.stack([kin_gravity(g, w, k * dt) for k in range(1, ur.H + 1)])     # [H, W, 3]
    ros = {m: r for m, r in zip(FC_MODELS, (ro, rec)) if r is not None}
    paths = {m: r["fed"] * ss + sm for m, r in ros.items()}                      # [H, P, W, 45]
    persist = _comps(now)
    truth, fc, dis = {}, {m: {} for m in ("persist", "kin", *paths)}, {m: {} for m in paths}
    for h in ur.STEPS:
        truth[h] = _comps(y[:, h - 1])
        fc["persist"][h], fc["kin"][h] = persist, dict(persist, tilt=ur.tilt_deg(kin_g[h - 1]))
        for m, ph in paths.items():
            fc[m][h] = _comps(ph[h - 1, 0])
            dis[m][h] = {c: ur._sd(v, 0) for c, v in _comps(ph[h - 1, 1:]).items()}
    kin_u = np.maximum(ur.tilt_deg(kin_g) / rule["tilt_deg"], ur.tilt_rate(kin_g, w) / rule["rate_deg_s"])    # [H, W]
    scores = {}
    for m, r in ros.items():
        d = ur.derive(r, stats, dt, recorded_state=now)
        sc = ur.all_scores(d, dict(rule=rule))
        u = np.maximum(d["tilt"] / rule["tilt_deg"], d["rate"] / rule["rate_deg_s"]).max(0)                 # [P, W]
        if m == "wm":           # cue_now / penalty_now: row t and model step 1 from the recorded history, same in both
            scores.update({"cue_now": sc["cue_now"], "kin_cue/h4": kin_u[:4].max(0), "kin_cue/h8": kin_u.max(0)})
        x = "" if m == "wm" else REC
        scores.update({f"cue/h4{x}": sc["cue/h4"], f"cue/h8{x}": sc["cue/h8"], f"cue_sd/h8{x}": ur._sd(u[1:], 0)})
        if m == "wm":
            scores["penalty_now"] = sc["penalty_now"]
    return dict(truth=truth, fc=fc, dis=dis, scores=scores, tilt_now=persist["tilt"])


def near_fall_onsets(tr, name, sha, split_seed=0):
    """Recorded near-fall onsets in dev episodes (see the module docstring, fc) with both recovery verdicts."""
    st = tr["state"].astype(np.float64)
    tilt, rate = ur.tilt_deg(st[..., 6:9]), ur.tilt_rate(st[..., 6:9], st[..., 3:6])
    out = []
    for n, k, s, e, outcome in ur.episodes(tr):
        if ur.split_of(sha, n, k, split_seed) != "dev":
            continue
        ti, ra = tilt[s:e + 1, n], rate[s:e + 1, n]
        hi = (ti >= NEAR_TILT_DEG) | (ra >= NEAR_RATE_DEG_S)
        for i in np.flatnonzero(hi):
            if i < ur.LEAD_MAX or hi[i - ur.LEAD_MAX:i].any() or e - (s + i) < FOLLOW + (outcome == "fall"):
                continue
            w = slice(i, i + FOLLOW + 1)
            out.append(dict(n=int(n), r=int(s + i), episode=f"{name}/{n}/{k}",
                            recovered={m: bool(recovered(ti[w], ra[w], hi[w], *v)) for m, v in RECOVERY.items()}))
    return out


def _boot_mean(C, inv, x, sel):
    """Episode-cluster bootstrap draws of the mean of x[sel] (C [n_boot, episodes], inv: episode of each item)."""
    E = C.shape[1]
    with np.errstate(invalid="ignore", divide="ignore"):
        return (C @ np.bincount(inv[sel], x[sel], E)) / (C @ np.bincount(inv[sel], minlength=E))


def _cell(C, inv, x, sel):
    return dict(n=int(sel.sum()), mean=float(x[sel].mean()) if sel.any() else float("nan"), ci=ur.ci(_boot_mean(C, inv, x, sel)))


def strata_of(x, k=FC_STRATA):
    """Equal-count bins 0..k-1 of x (its quantiles)."""
    return np.searchsorted(np.quantile(x, np.linspace(0, 1, k + 1)[1:-1]), x, "right")


def top_error(err, strata, q=TOP_ERR_Q):
    bad = np.zeros(len(err), bool)
    for s in np.unique(strata):
        m = strata == s
        bad[m] = err[m] > np.quantile(err[m], q)
    return bad


def pooled_auroc(score, bad, strata, w=None):
    """Per-stratum AUROC of score for `bad`, and the pooled within-strata AUROC (pairs inside a stratum only)."""
    w = np.ones(len(score)) if w is None else w
    per, num, den = [], 0.0, 0.0
    for s in np.unique(strata):
        p, q = (strata == s) & bad, (strata == s) & ~bad
        a = ur.auroc(score[p], score[q], w[p], w[q])
        per.append(a)
        if np.isfinite(a):
            num, den = num + a * w[p].sum() * w[q].sum(), den + w[p].sum() * w[q].sum()
    return per, num / den if den > 0 else float("nan")


def fc_readout(rows, f, near, thr, C, inv, seed=0):
    """Q1, Q2 and the near-fall part of Q3 for one batch; rows / f / near: its dev rows, fc_source output, onsets."""
    fall_zone = (rows["outcome"] == "fall") & (rows["lead"] >= 0) & (rows["lead"] <= ur.LEAD_MAX)
    subsets = dict(all=np.ones(len(fall_zone), bool), fall_zone=fall_zone,
                   high_tilt_no_fall=(f["tilt_now"] >= HIGH_TILT_DEG) & ~fall_zone)
    q1 = {}
    for m, by_h in f["fc"].items():
        for h, pred in by_h.items():
            for c in FC_COMPS:
                e = pred[c] - f["truth"][h][c]
                q1[f"{m}/h{h}/{c}"] = {k: dict(signed=_cell(C, inv, e, sel), abs=_cell(C, inv, np.abs(e), sel))
                                       for k, sel in subsets.items()}
    strata = strata_of(f["scores"]["cue_now"])
    rng = np.random.default_rng(seed)
    q2 = {m: {} for m in f["dis"]}       # wm first: its null draws are the same with or without wm_recorded
    for m in q2:
        for h in ur.STEPS:
            for c in FC_COMPS:
                err, u = np.abs(f["fc"][m][h][c] - f["truth"][h][c]), f["dis"][m][h][c]
                bad = top_error(err, strata)
                null = u.copy()
                for s in np.unique(strata):
                    null[strata == s] = rng.permutation(u[strata == s])
                cell = {}
                for k, x in (("dis", u), ("null", null)):
                    per, pooled = pooled_auroc(x, bad, strata)
                    boot = [pooled_auroc(x, bad, strata, wb[inv])[1] for wb in C]
                    cell[k] = dict(per_stratum=per, pooled=pooled, ci=ur.ci(boot))
                q2[m][f"{c}/h{h}"] = cell
    groups = {f"{m}_{'recovered' if r else 'unresolved'}": [x for x in near if x["recovered"][m] == r]
              for m in RECOVERY for r in (True, False)}
    units = {g: [np.flatnonzero((rows["episode"] == x["episode"]) & (x["r"] - rows["t"] >= ur.LEAD_MIN) &
                                (x["r"] - rows["t"] <= ur.LEAD_MAX)) for x in xs] for g, xs in groups.items()}
    eps = {e: i for i, e in enumerate(np.unique(rows["episode"]))}
    q3n = {}
    for name in thr:
        q3n[name] = {}
        for g, idx in units.items():
            idx = [i for i in idx if len(i)]
            a = np.array([float((f["scores"][name][i] > thr[name]).any()) for i in idx])
            ui = np.array([eps[rows["episode"][i[0]]] for i in idx], int)
            q3n[name][g] = _cell(C, ui, a, np.ones(len(a), bool))
    counts = {g: dict(onsets=len(xs), with_grid_rows=sum(len(i) > 0 for i in units[g])) for g, xs in groups.items()}
    return dict(rows=int(len(rows["t"])), subsets={k: int(v.sum()) for k, v in subsets.items()}, q1=q1, q2=q2,
                near_fall=dict(counts=counts, alarm=q3n), strata_edges=np.quantile(
                    f["scores"]["cue_now"], np.linspace(0, 1, FC_STRATA + 1)).tolist())


def run_fc(wm, traces, dev_dir, out, cache, policies=None, split="dev", recorded=False):
    rep, model, stats, desc, data = dev_inputs(wm, traces, dev_dir, split)
    rule = ur.recorded_rate_rule(rep["params"])
    cal_read = {r["sha256"] for r in rep["read"] if "cal" in r["splits"]}
    if any(tr["_sha"] not in cal_read for tr in data.values()):
        raise SystemExit("[t15 follow-up] REFUSED: fc sets thresholds on calibration rows the dev run read; not this trace")
    st, key = rep["settings"], base_key(rep, desc)
    grid = [(name, tr, ur.grid_rows(tr, name, tr["_sha"], ("dev", "cal"), st["stride"], st["split_seed"]))
            for name, tr in data.items()]
    grid = [g for g in grid if len(g[2]["t"])]
    if not grid:
        raise SystemExit("[t15 follow-up] no dev row")
    rows = ur._cat_rows([r for _, _, r in grid])
    assert set(np.unique(rows["split"])) <= {"dev", "cal"}, "fc read a row outside dev / cal"
    rows_sha = hashlib.sha256(np.ascontiguousarray(np.column_stack([rows["t"], rows["n"]]), np.int64).tobytes()   # as run_dev
                              + "".join(tr["_sha"] for tr in data.values()).encode()).hexdigest()
    if rows_sha != rep["rows_sha256"]:              # checked before any rollout
        raise SystemExit("[t15 follow-up] REFUSED: fc rows differ from the dev run's rows (traces, their order or settings)")
    rows["stride"] = st["stride"]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    pols = {n: ur.policy_for(n, tr, stats, policies or {}, rep["seed"]) for n, tr in data.items()} if st["actions"] == "policy" else {}
    parts, near, rec_cached = [], {}, {}
    for name, tr, r in grid:                          # the dev run's rows and rollouts (cache), source by source
        o = np.column_stack([r["t"], r["n"]])
        ro = ur.rollouts(model, stats, tr, name, o, st["actions"], pols.get(name), cache, key)
        rec_cached[name] = ur.cache_path(cache, ur.rollout_key(tr, o, "recorded", None, key)).exists()   # before this run
        rec = ur.rollouts(model, stats, tr, f"{name} recorded", o, "recorded", None, cache, key) if recorded else None
        parts.append((r, fc_source(tr, o, ro, stats, rule, tr["_meta"]["step_dt"], rec)))
        near[name] = near_fall_onsets(tr, name, tr["_sha"], st["split_seed"])
    sc = {k: np.concatenate([f["scores"][k] for _, f in parts]) for k in parts[0][1]["scores"]}
    neg = (rows["split"] == "dev") & (rows["label"] == 0)
    s_u = {}
    for x in ("", REC) if recorded else ("",):
        sd_u = sc[f"cue_sd/h8{x}"][neg].std()
        s_u[x] = float(sc[f"cue/h8{x}"][neg].std() / sd_u) if sd_u > 0 else 0.0
        sc[f"cue/h8+u{x}"] = sc[f"cue/h8{x}"] + s_u[x] * sc[f"cue_sd/h8{x}"]
    names = list(FC_SCORES) + (list(FC_SCORES_REC) if recorded else [])
    thr, n_cal = ur.thresholds(sc, rows, names, rep["unit"], rep["target_fa"])
    dev = rows["split"] == "dev"
    dev_rows = dict({k: v[dev] for k, v in rows.items() if isinstance(v, np.ndarray)}, stride=st["stride"])
    tab, draws, _ = ur.table({k: sc[k][dev] for k in names}, dev_rows, rep["unit"], thr, names, rep["n_boot"], rep["seed"])
    paired = {src: [dict(candidate=c, baseline=b, fa=[tab[src][c]["fa"], tab[src][b]["fa"]],
                         fa_flag=bool(abs(tab[src][c]["fa"] - tab[src][b]["fa"]) > FA_FLAG),
                         **{f"{k}_diff": tab[src][c][k] - tab[src][b][k] for k in ("det", "auroc", "fa")},
                         **{f"{k}_diff_ci": ur.ci(draws[src, c][k] - draws[src, b][k]) for k in ("det", "auroc", "fa")})
                    for c, b in FC_PAIRS] for src in tab}
    res = dict(kind="t15 fc forecast check (EXPLORATORY, development data only, no claim)", unit=rep["unit"],
               target_fa=rep["target_fa"], n_boot=rep["n_boot"], rule=rule, settings=st, model=rep["model"],
               traces={n: tr["_sha"] for n, tr in data.items()}, rows_sha256=rows_sha,
               wm_actions=st["actions"], recorded=bool(recorded), recorded_rollouts_in_cache=rec_cached,
               definitions=dict(kin="g_dot = g x w (body frame, ur.tilt_rate), exact rotation over h x step_dt; rates and "
                                    "velocities held", disagreement="std (ddof 1) over the five head-driven paths at step h",
                                strata=f"{FC_STRATA} equal-count bins of cue_now over the batch's dev rows",
                                badly_wrong=f"|wm error| > the stratum's {TOP_ERR_Q} quantile", high_tilt_deg=HIGH_TILT_DEG,
                                combination=dict(score="cue/h8 + s_u x cue_sd/h8", s_u=s_u[""],
                                                 s_u_recorded=s_u.get(REC),
                                                 rule="s_u = sd(cue/h8) / sd(cue_sd/h8) on dev rows without a fall in the label window"),
                                near_fall=dict(tilt_deg=NEAR_TILT_DEG, rate_deg_s=NEAR_RATE_DEG_S, follow_rows=FOLLOW,
                                               calm_rows_before=ur.LEAD_MAX, recovery={m: dict(stable_tilt_deg=v[0],
                                               stable_rate_deg_s=v[1], rows=v[2]) for m, v in RECOVERY.items()})),
               thresholds=thr, calibration_surviving_units=n_cal, table=tab, sources={}, paired=paired, fa_flag=FA_FLAG,
               dev_report_sha256=ur.sha256(Path(dev_dir) / "replay_dev.json"),
               policies={n: p[2] for n, p in pols.items()} or None, code_sha256=ur.sha256(__file__))
    off = 0
    for r, f in parts:                                # Q1, Q2, near-falls: each batch's dev rows (rows are in parts order)
        blk = slice(off, off + len(r["t"]))
        off = blk.stop
        d = dev[blk]
        per_h = lambda by_h: {h: {c: v[d] for c, v in x.items()} for h, x in by_h.items()}
        fd = dict(scores={k: sc[k][blk][d] for k in names}, tilt_now=f["tilt_now"][d], truth=per_h(f["truth"]),
                  fc={m: per_h(by) for m, by in f["fc"].items()}, dis={m: per_h(by) for m, by in f["dis"].items()})
        rd = {k: v[d] for k, v in r.items()}
        C, inv = episode_counts(rd["episode"], rep["n_boot"], rep["seed"])
        res["sources"][r["source"][0]] = fc_readout(rd, fd, near[r["source"][0]], thr, C, inv, rep["seed"])
    (out / "followup_fc.json").write_text(json.dumps(ur._safe(res), indent=1))
    text = fc_text(res)
    (out / "followup_fc.txt").write_text(text)
    print(text, flush=True)
    return res


def fc_text(res):
    f, ci = ur._f, lambda c, nd=3: f"[{ur._f(c[0], nd)}, {ur._f(c[1], nd)}]"
    D = res["definitions"]
    L = ["T15 fc FORECAST CHECK - EXPLORATORY, development data only, no claim (thresholds from the calibration split, "
         "readout on dev rows; 95 % episode-cluster bootstrap)",
         f"model {res['model']['path']} sha256 {res['model']['sha256'][:12]} ({res['model']['branch']['kind']}); rows "
         f"{res['rows_sha256'][:12]} (= the dev run's)",
         f"wm = wm[policy]: rollout under the dev run's actions ({res['wm_actions']}); " + (
             "wm_recorded = wm[recorded]: rollout under the recorded actions t..t+h-1, PRIMARY for Q1 prediction accuracy "
             "(the recorded future was produced by the recorded actions); its warning scores (@rec) read future actions: "
             "diagnostic only" if res["recorded"] else "wm[recorded] not computed (--recorded not given)") +
         f"; recorded-action rollouts in the cache before this run: {json.dumps(res['recorded_rollouts_in_cache'])}",
         f"kin: {D['kin']}; disagreement: {D['disagreement']}; strata: {D['strata']}; badly wrong: {D['badly_wrong']}; "
         f"high tilt: recorded tilt >= {D['high_tilt_deg']} deg, no fall within {ur.LEAD_MAX} rows",
         f"cue/h8+u: {D['combination']['score']}, s_u = {f(D['combination']['s_u'], 4)} (@rec: "
         f"{f(D['combination']['s_u_recorded'], 4)}) ({D['combination']['rule']})",
         f"near-fall onset: tilt >= {D['near_fall']['tilt_deg']} deg or tilt rate >= {D['near_fall']['rate_deg_s']} deg/s after "
         f"{D['near_fall']['calm_rows_before']} calm rows, no fall within {D['near_fall']['follow_rows']} rows; recovered: " +
         "; ".join(f"{m} tilt < {v['stable_tilt_deg']} deg, |rate| < {v['stable_rate_deg_s']} deg/s for {v['rows']} rows"
                   for m, v in D["near_fall"]["recovery"].items())]
    for src, s in res["sources"].items():
        L.append(f"Q1 PREDICTION {src}: forecast - recorded, signed mean [95%] / mean |err| [95%] (tilt deg, rates rad/s, "
                 f"v m/s; kin = persist except tilt) | rows " + ", ".join(f"{k} {v}" for k, v in s["subsets"].items()))
        L.append(f"  {'method/h/comp':22s} " + " | ".join(f"{k:^32s}" for k in FC_SUBSETS))
        for k, cell in s["q1"].items():
            if k.startswith("kin/") and not k.endswith("/tilt"):
                continue
            L.append(f"  {k:22s} " + " | ".join(
                f"{f(cell[g]['signed']['mean'], 2)} {ci(cell[g]['signed']['ci'], 2)} / {f(cell[g]['abs']['mean'], 2)} "
                f"{ci(cell[g]['abs']['ci'], 2)}" for g in FC_SUBSETS))
        L.append(f"Q2 UNCERTAINTY {src}: AUROC of head-path disagreement for a top-decile |wm error| within cue_now strata "
                 f"(edges {', '.join(f(x) for x in s['strata_edges'])}) | per stratum | pooled [95%] | shuffled null [95%]")
        for m, q2 in s["q2"].items():
            for k, cell in q2.items():
                L.append(f"  {m + '/' + k:28s} " + " ".join(f(x, 2) for x in cell["dis"]["per_stratum"]) +
                         f" | {f(cell['dis']['pooled'])} {ci(cell['dis']['ci'])} | {f(cell['null']['pooled'])} {ci(cell['null']['ci'])}")
        t, nf = res["table"][src], s["near_fall"]
        L.append(f"Q3 WARNING {src}: fall units {t['fall_units']}, surviving units {t['surviving_units']} | near-fall onsets "
                 "(with grid rows) " + ", ".join(f"{g} {v['onsets']} ({v['with_grid_rows']})" for g, v in nf["counts"].items()))
        L.append(f"  {'score':12s} {'thr':>8s} {'FA [95%]':>22s} {'det [95%]':>22s} {'AUROC [95%]':>22s} lead | alarm on near-falls: "
                 + " / ".join(nf["counts"]))
        for name in res["thresholds"]:
            r = t[name]
            L.append(f"  {name:12s} {f(res['thresholds'][name]):>8s} {f(r['fa'])} {ci(r['fa_ci'])} {f(r['det'])} "
                     f"{ci(r['det_ci'])} {f(r['auroc'])} {ci(r['auroc_ci'])} {f(r['lead_median'], 0):>4s} | " +
                     " / ".join(f"{f(v['mean'], 2)} {ci(v['ci'], 2)}" for v in nf["alarm"][name].values()))
        L += paired_lines(res, src)
    return "\n".join(L) + "\n"


def paired_lines(res, src, indent="  "):
    f, ci = ur._f, lambda c: f"[{ur._f(c[0])}, {ur._f(c[1])}]"
    L = [f"{indent}PAIRED {src} (candidate - baseline, same units and episode-bootstrap draws; ! = realized FA differ by > "
         f"{res['fa_flag']}, so the det difference is partly an FA difference)"]
    for p in res["paired"][src]:
        L.append(f"{indent}  {p['candidate'] + ' - ' + p['baseline']:24s} det {f(p['det_diff'])} {ci(p['det_diff_ci'])} "
                 f"AUROC {f(p['auroc_diff'])} {ci(p['auroc_diff_ci'])} FA {f(p['fa'][0])} / {f(p['fa'][1])} "
                 f"{'!' if p['fa_flag'] else ' '}")
    return L


def fc_compare(items, out=None):
    """items [(label, fc output dir)]: Q1 / Q2 / Q3 of two or more fc runs side by side (identical rows required)."""
    runs = [(lab, json.loads((Path(d) / "followup_fc.json").read_text())) for lab, d in items]
    if len(runs) < 2:
        raise SystemExit("[t15 fc-compare] give two or more fc outputs")
    r0 = runs[0][1]
    for lab, r in runs:
        if not str(r.get("kind", "")).startswith("t15 fc forecast check") or "rows_sha256" not in r:
            raise SystemExit(f"[t15 fc-compare] REFUSED: {lab} is not an fc output with recorded rows")
        diff = [k for k in ("rows_sha256", "traces", "unit", "target_fa", "n_boot", "settings") if r[k] != r0[k]]
        if diff:
            raise SystemExit(f"[t15 fc-compare] REFUSED: {lab} differs from {runs[0][0]} in {diff} (not on identical rows)")
        if r["rule"].get("rate_source") != ur.RATE_SOURCE or r["rule"] != r0["rule"]:
            raise SystemExit(f"[t15 fc-compare] REFUSED: {lab}: expected a shared recorded tilt-rate rule; rerun dev and fc")
        same = all(v == r0["sources"][src]["q1"][k] for src, x in r["sources"].items() for k, v in x["q1"].items()
                   if k.startswith(("persist/", "kin/")))
        if set(r["sources"]) != set(r0["sources"]) or not same:
            raise SystemExit(f"[t15 fc-compare] REFUSED: {lab}: persist / kin differ from {runs[0][0]} (not on identical rows)")
    f, ci = ur._f, lambda c, nd=2: f"[{ur._f(c[0], nd)}, {ur._f(c[1], nd)}]"
    def g(d, *ks):                                    # nested lookup, None where a run lacks the entry
        for k in ks:
            d = d.get(k) if isinstance(d, dict) else None
        return d

    tag = {"wm": "wm[policy]", "wm_recorded": "wm[recorded]"}
    L = ["T15 fc-compare - EXPLORATORY, development data only, no claim | rows " + r0["rows_sha256"][:12] + " (identical) | " +
         "; ".join(f"{lab}: {r['model']['path']} {r['model']['sha256'][:12]}" for lab, r in runs),
         "wm[recorded] is primary for Q1 (the recorded future was produced by the recorded actions); @rec warning scores "
         "read future actions (diagnostic only). persist / kin do not depend on the model (checked equal). "
         f"Shared warning rule calibrated on recorded states: tilt {f(r0['rule']['tilt_deg'], 1)} deg, "
         f"rate {f(r0['rule']['rate_deg_s'], 1)} deg/s"]
    cols = [(c, h) for c in FC_COMPS for h in ur.STEPS]
    for src in r0["sources"]:
        S = {lab: r["sources"][src] for lab, r in runs}
        methods = [(m, None, m) for m in ("persist", "kin")] + [
            (m, lab, f"{lab} {tag[m]}") for m in ("wm_recorded", "wm") for lab, _ in runs]
        for sub in FC_SUBSETS:
            L.append(f"Q1 {src} {sub} (rows {S[runs[0][0]]['subsets'][sub]}): mean |err| " +
                     " | ".join(f"{c} h{'/'.join(map(str, ur.STEPS))}" for c in FC_COMPS) + " || signed tilt bias h1/h4/h8")
            for m, lab, name in methods:
                q1 = S[lab or runs[0][0]]["q1"]
                v = lambda c, h, k: g(q1, f"{m}/h{h}/{c}", sub, k, "mean")
                L.append(f"  {name:24s} " + " | ".join(" ".join(f"{f(v(c, h, 'abs'), 2):>6s}" for h in ur.STEPS)
                                                    for c in FC_COMPS) +
                         " || " + " ".join(f"{f(v('tilt', h, 'signed'), 2):>6s}" for h in ur.STEPS))
        L.append(f"Q2 {src}: pooled within-strata AUROC [95%] of head-path disagreement for a top-decile |error| (null)")
        keys = [(lab, m) for lab, _ in runs for m in FC_MODELS]
        L.append(f"  {'comp/h':14s} " + " | ".join(f"{lab + ' ' + tag[m]:^26s}" for lab, m in keys))
        for c, h in cols:
            cell = lambda lab, m: g(S[lab], "q2", m, f"{c}/h{h}")
            L.append(f"  {c + '/h' + str(h):14s} " + " | ".join(
                f"{'n/a':^26s}" if cell(lab, m) is None else
                f"{f(cell(lab, m)['dis']['pooled'], 2)} {ci(cell(lab, m)['dis']['ci'])} ({f(cell(lab, m)['null']['pooled'], 2)})"
                for lab, m in keys))
        L.append(f"Q3 {src}: warning at the calibration threshold (target FA {r0['target_fa']}, unit {r0['unit']}) | "
                 "FA [95%] | det [95%] | AUROC [95%]")
        for lab, r in runs:
            t = r["table"][src]
            L.append(f"  {lab}: fall units {t['fall_units']}, surviving units {t['surviving_units']}")
            for name in r["thresholds"]:
                x = t[name]
                L.append(f"    {name:14s} {f(x['fa'], 2)} {ci(x['fa_ci'])} | {f(x['det'], 2)} {ci(x['det_ci'])} | "
                         f"{f(x['auroc'], 2)} {ci(x['auroc_ci'])}")
            L += paired_lines(r, src, "    ")
    text = "\n".join(L) + "\n"
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        with open(out, "x") as fh:                    # never overwritten
            fh.write(text)
    print(text, flush=True)
    return text


# ---------------------------------------------------------------- fm (#10): one-step tilt prediction error
FM_CONTROLS = ("cue_now", "kin_cue/h8")
FM_ERRORS = ("err_wm", "err_kin")
FM_SCORES = FM_CONTROLS + FM_ERRORS + tuple(f"{c}+{e}" for c in FM_CONTROLS for e in FM_ERRORS)
FM_PAIRS = tuple(x for c in FM_CONTROLS for x in ((f"{c}+err_wm", c), (f"{c}+err_kin", c), (f"{c}+err_wm", f"{c}+err_kin")))
FM_EARLY = 20                     # rows: an "early" alarm fires at lead >= 20 rows inside the fall zone (lead 10..25)


def prev_pairing(tr, name, rows):
    """Row t pairs with step t-1 when t-1 has a full model history in the same episode (t - 1 - (HISTORY-1) >= start).
    -> ok [R] bool, max |next_state[t-1] - state[t]| over the paired rows (must be 0: same episode, no reset)."""
    start = {f"{name}/{n}/{k}": s for n, k, s, e, _ in ur.episodes(tr)}
    s0 = np.array([start[e] for e in rows["episode"]])
    ok = rows["t"] - ur.HISTORY >= s0
    t, n = rows["t"][ok], rows["n"][ok]
    gap = float(np.abs(tr["next_state"][t - 1, n].astype(np.float64) - tr["state"][t, n].astype(np.float64)).max()) if ok.any() else 0.0
    return ok, gap


def one_step_errors(tr, o, rp, stats, dt):
    """|tilt| error at row t of the one-step forecasts made at t-1: world model (mean of heads, recorded history and
    the applied action at t-1) and kinematic (rotate g_{t-1} by w_{t-1} over one step). Target: next_state[t-1]."""
    sm, ss = (np.asarray(stats[k], np.float64) for k in ("state_mean", "state_std"))
    prev = tr["state"][o[:, 0] - 1, o[:, 1]].astype(np.float64)
    truth = ur.tilt_deg(tr["next_state"][o[:, 0] - 1, o[:, 1]].astype(np.float64)[:, 6:9])
    wm_g = (rp["fed"][0, 0] * ss + sm)[:, 6:9]
    kin_g = kin_gravity(prev[:, 6:9], prev[:, 3:6], dt)
    return dict(err_wm=np.abs(ur.tilt_deg(wm_g) - truth), err_kin=np.abs(ur.tilt_deg(kin_g) - truth))


def early_draws(score, rows, U, W, thr, early=FM_EARLY):
    """Point and bootstrap draws of the share of fall units with an alarm at lead >= early rows."""
    pos = np.flatnonzero(U["pos"])
    hit = np.array([float(((score[U["idx"][j]] > thr) & (rows["lead"][U["idx"][j]] >= early)).any()) for j in pos])
    Wp = W[:, pos]
    with np.errstate(invalid="ignore", divide="ignore"):
        return float(hit.mean()) if len(hit) else float("nan"), (Wp * hit).sum(1) / Wp.sum(1)


def run_fm(wm, traces, dev_dir, out, cache, policies=None, split="dev"):
    rep, model, stats, desc, data = dev_inputs(wm, traces, dev_dir, split)
    rule = ur.recorded_rate_rule(rep["params"])
    cal_read = {r["sha256"] for r in rep["read"] if "cal" in r["splits"]}
    if any(tr["_sha"] not in cal_read for tr in data.values()):
        raise SystemExit("[t15 follow-up] REFUSED: fm sets thresholds on calibration rows the dev run read; not this trace")
    st, key = rep["settings"], base_key(rep, desc)
    grid = [(name, tr, ur.grid_rows(tr, name, tr["_sha"], ("dev", "cal"), st["stride"], st["split_seed"]))
            for name, tr in data.items()]
    grid = [g for g in grid if len(g[2]["t"])]
    if not grid:
        raise SystemExit("[t15 follow-up] no dev row")
    rows_all = ur._cat_rows([r for _, _, r in grid])
    rows_sha = hashlib.sha256(np.ascontiguousarray(np.column_stack([rows_all["t"], rows_all["n"]]), np.int64).tobytes()
                              + "".join(tr["_sha"] for tr in data.values()).encode()).hexdigest()
    if rows_sha != rep["rows_sha256"]:
        raise SystemExit("[t15 follow-up] REFUSED: fm rows differ from the dev run's rows (traces, their order or settings)")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    pols = {n: ur.policy_for(n, tr, stats, policies or {}, rep["seed"]) for n, tr in data.items()} if st["actions"] == "policy" else {}
    parts, near, pairing = [], {}, {}
    for name, tr, r in grid:
        ok, gap = prev_pairing(tr, name, r)
        dev, fz = r["split"] == "dev", (r["outcome"] == "fall") & (r["lead"] >= ur.LEAD_MIN) & (r["lead"] <= ur.LEAD_MAX)
        pairing[name] = dict(rows=int(len(ok)), paired=int(ok.sum()), unpaired=int((~ok).sum()),
                             unpaired_dev=int((~ok & dev).sum()), unpaired_fall_zone=int((~ok & fz).sum()),
                             max_abs_next_state_vs_state=gap)
        if gap > 1e-6:
            raise SystemExit(f"[t15 follow-up] REFUSED: {name}: next_state[t-1] != state[t] on a paired row ({gap})")
        r = {k: (v[ok] if isinstance(v, np.ndarray) and len(v) == len(ok) else v) for k, v in r.items()}
        o = np.column_stack([r["t"], r["n"]])
        ro = ur.rollouts(model, stats, tr, name, o, st["actions"], pols.get(name), cache, key)
        rp = ur.rollouts(model, stats, tr, f"{name} previous step", o - [1, 0], "recorded", None, cache, key)
        f = fc_source(tr, o, ro, stats, rule, tr["_meta"]["step_dt"])
        sc = {c: f["scores"][c] for c in FM_CONTROLS}
        sc.update(one_step_errors(tr, o, rp, stats, tr["_meta"]["step_dt"]))
        parts.append((r, sc))
        near[name] = near_fall_onsets(tr, name, tr["_sha"], st["split_seed"])
    rows = ur._cat_rows([r for r, _ in parts])
    rows["stride"] = st["stride"]
    sc = {k: np.concatenate([x[k] for _, x in parts]) for k in parts[0][1]}
    neg = (rows["split"] == "dev") & (rows["label"] == 0)
    scales = {}
    for c in FM_CONTROLS:
        for e in FM_ERRORS:
            sd_e = sc[e][neg].std()
            scales[f"{c}+{e}"] = float(sc[c][neg].std() / sd_e) if sd_e > 0 else 0.0
            sc[f"{c}+{e}"] = sc[c] + scales[f"{c}+{e}"] * sc[e]
    names = list(FM_SCORES)
    thr, n_cal = ur.thresholds(sc, rows, names, rep["unit"], rep["target_fa"])
    dev = rows["split"] == "dev"
    dev_rows = dict({k: v[dev] for k, v in rows.items() if isinstance(v, np.ndarray)}, stride=st["stride"])
    dsc = {k: sc[k][dev] for k in names}
    tab, draws, aux = ur.table(dsc, dev_rows, rep["unit"], thr, names, rep["n_boot"], rep["seed"])
    early, paired, strata_auc, recovery = {}, {}, {}, {}
    rng = np.random.default_rng(rep["seed"])
    for src, (sel, U, W) in aux.items():
        sub = {k: v[sel] for k, v in dev_rows.items() if isinstance(v, np.ndarray)}
        e_pt, e_dr = {}, {}
        for k in names:
            e_pt[k], e_dr[k] = early_draws(dsc[k][sel], sub, U, W, thr[k])
        early[src] = {k: dict(point=e_pt[k], ci=ur.ci(e_dr[k])) for k in names}
        paired[src] = [dict(candidate=c, baseline=b, fa=[tab[src][c]["fa"], tab[src][b]["fa"]],
                            fa_flag=bool(abs(tab[src][c]["fa"] - tab[src][b]["fa"]) > FA_FLAG),
                            early_diff=e_pt[c] - e_pt[b], early_diff_ci=ur.ci(e_dr[c] - e_dr[b]),
                            **{f"{k}_diff": tab[src][c][k] - tab[src][b][k] for k in ("det", "auroc", "fa")},
                            **{f"{k}_diff_ci": ur.ci(draws[src, c][k] - draws[src, b][k]) for k in ("det", "auroc", "fa")})
                       for c, b in FM_PAIRS]
        # information beyond the current state: within cue_now strata, does the error rank fall-zone rows higher?
        strata = strata_of(dsc["cue_now"][sel])
        bad = sub["label"] == 1
        C, inv = episode_counts(sub["episode"], rep["n_boot"], rep["seed"])
        strata_auc[src] = {}
        for e in FM_ERRORS:
            x = dsc[e][sel]
            null = x.copy()
            for s_ in np.unique(strata):
                null[strata == s_] = rng.permutation(x[strata == s_])
            cell = {}
            for k, v in ((e, x), ("null", null)):
                per, pooled = pooled_auroc(v, bad, strata)
                cell[k] = dict(per_stratum=per, pooled=pooled, ci=ur.ci([pooled_auroc(v, bad, strata, wb[inv])[1] for wb in C]))
            strata_auc[src][e] = cell
        strata_auc[src]["fall_zone_rows_per_stratum"] = [int((bad & (strata == s_)).sum()) for s_ in range(FC_STRATA)]
        groups = {f"{m}_{'recovered' if rr else 'unresolved'}": [x for x in near[src] if x["recovered"][m] == rr]
                  for m in RECOVERY for rr in (True, False)}
        idx = {g: [np.flatnonzero((sub["episode"] == x["episode"]) & (x["r"] - sub["t"] >= ur.LEAD_MIN) &
                                  (x["r"] - sub["t"] <= ur.LEAD_MAX)) for x in xs] for g, xs in groups.items()}
        recovery[src] = dict(counts={g: dict(onsets=len(xs), with_scored_rows=sum(len(i) > 0 for i in idx[g]))
                                     for g, xs in groups.items()},
                             alarm={k: {g: [bool((dsc[k][sel][i] > thr[k]).any()) for i in ii if len(i)]
                                        for g, ii in idx.items()} for k in names})
    res = dict(kind="t15 fm one-step tilt prediction error (EXPLORATORY, development data only, no claim)",
               unit=rep["unit"], target_fa=rep["target_fa"], n_boot=rep["n_boot"], rule=rule, settings=st,
               model=rep["model"], traces={n: tr["_sha"] for n, tr in data.items()}, rows_sha256_dev_run=rows_sha,
               pairing=pairing, scales=scales, thresholds=thr, calibration_surviving_units=n_cal, table=tab,
               early=early, early_rows=FM_EARLY, paired=paired, fa_flag=FA_FLAG, strata_auroc=strata_auc,
               recovery=recovery, dev_report_sha256=ur.sha256(Path(dev_dir) / "replay_dev.json"),
               definitions=dict(err_wm="|tilt(world-model mean-of-heads prediction of row t, made at t-1 from the recorded "
                                       "history and the applied action at t-1) - tilt(row t)| (deg)",
                                err_kin="|tilt(g_{t-1} rotated by w_{t-1} over one step) - tilt(row t)| (deg)",
                                combination="control + s x error, s = sd(control) / sd(error) on dev rows without a fall "
                                            "in the label window",
                                strata=f"{FC_STRATA} equal-count bins of cue_now over the batch's dev rows; label = fall "
                                       f"zone (lead {ur.LEAD_MIN}..{ur.LEAD_MAX} rows)",
                                early=f"alarm at lead >= {FM_EARLY} rows inside the fall zone"),
               policies={n: p[2] for n, p in pols.items()} or None, code_sha256=ur.sha256(__file__))
    (out / "followup_fm.json").write_text(json.dumps(ur._safe(res), indent=1))
    text = fm_text(res)
    (out / "followup_fm.txt").write_text(text)
    print(text, flush=True)
    return res


def fm_text(res):
    f, ci = ur._f, lambda c: f"[{ur._f(c[0])}, {ur._f(c[1])}]"
    D = res["definitions"]
    L = ["T15 fm ONE-STEP TILT PREDICTION ERROR - EXPLORATORY, development data only, no claim (thresholds from the "
         "calibration split, readout on dev rows; 95 % episode-cluster bootstrap)",
         f"model {res['model']['path']} sha256 {res['model']['sha256'][:12]}; rule tilt {f(res['rule']['tilt_deg'], 1)} deg, "
         f"rate {f(res['rule']['rate_deg_s'], 2)} deg/s ({res['rule'].get('rate_source')})",
         f"err_wm: {D['err_wm']}; err_kin: {D['err_kin']}; {D['combination']}: " +
         ", ".join(f"{k} s={f(v, 4)}" for k, v in res["scales"].items()),
         "PAIRING (row t with step t-1 in the same episode, full history): " + "; ".join(
             f"{n}: {p['paired']} / {p['rows']} rows paired, unpaired {p['unpaired']} (dev {p['unpaired_dev']}, fall zone "
             f"{p['unpaired_fall_zone']}), max |next_state[t-1] - state[t]| {p['max_abs_next_state_vs_state']:.2e}"
             for n, p in res["pairing"].items()) + " (unpaired rows dropped from every score)"]
    for src, t in res["table"].items():
        L.append(f"WARNING {src}: fall units {t['fall_units']}, surviving units {t['surviving_units']} | FA [95%] | det [95%] | "
                 f"early det (lead >= {res['early_rows']} rows) [95%] | AUROC [95%] | median lead | det at lead 10/15/20/25")
        for k in res["thresholds"]:
            x, e = t[k], res["early"][src][k]
            L.append(f"  {k:22s} {f(x['fa'])} {ci(x['fa_ci'])} | {f(x['det'])} {ci(x['det_ci'])} | {f(e['point'])} "
                     f"{ci(e['ci'])} | {f(x['auroc'])} {ci(x['auroc_ci'])} | {f(x['lead_median'], 0)} | " +
                     " ".join(f(x[f'det_L{l}'], 2) for l in ur.LEADS))
        L.append(f"  PAIRED {src} (candidate - baseline; ! = realized FA differ by > {res['fa_flag']}: inconclusive)")
        for p in res["paired"][src]:
            L.append(f"    {p['candidate'] + ' - ' + p['baseline']:34s} det {f(p['det_diff'])} {ci(p['det_diff_ci'])} "
                     f"early {f(p['early_diff'])} {ci(p['early_diff_ci'])} AUROC {f(p['auroc_diff'])} {ci(p['auroc_diff_ci'])} "
                     f"FA {f(p['fa'][0])} / {f(p['fa'][1])} {'!' if p['fa_flag'] else ''}")
        sa = res["strata_auroc"][src]
        L.append(f"  WITHIN cue_now STRATA {src}: pooled AUROC of the error for fall-zone rows [95%] (shuffled null); "
                 f"fall-zone rows per stratum {sa['fall_zone_rows_per_stratum']}")
        for e in FM_ERRORS:
            L.append(f"    {e:8s} {f(sa[e][e]['pooled'])} {ci(sa[e][e]['ci'])} (null {f(sa[e]['null']['pooled'])} "
                     f"{ci(sa[e]['null']['ci'])}) per stratum " + " ".join(f(x, 2) for x in sa[e][e]["per_stratum"]))
        rc = res["recovery"][src]
        L.append(f"  RECOVERY COVERAGE {src}: near-fall onsets (with scored rows 10..25 before onset): " +
                 ", ".join(f"{g} {v['onsets']} ({v['with_scored_rows']})" for g, v in rc["counts"].items()))
        for k in res["thresholds"]:
            L.append(f"    alarm before onset {k:22s} " + ", ".join(
                f"{g} {sum(v)}/{len(v)}" for g, v in rc["alarm"][k].items()))
    return "\n".join(L) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("fa", "fb", "fc", "fm"):
        s = sub.add_parser(name)
        s.add_argument("--wm", required=True, help="the dev run's shared checkpoint")
        s.add_argument("--trace", action="append", required=True, metavar="NAME=PATH")
        s.add_argument("--dev", type=Path, required=True, help="the T15 dev run directory (replay_dev.json)")
        s.add_argument("--out", type=Path, required=True)
        s.add_argument("--cache", type=Path, required=True)
        s.add_argument("--split", default="dev", help="dev only; anything else is refused")
        if name in ("fb", "fc", "fm"):
            s.add_argument("--policy", action="append", default=[], metavar="NAME=PATH")
        if name == "fc":
            s.add_argument("--recorded", action="store_true",
                           help="also roll out the recorded actions on the same rows (computed if not in the cache)")
    s = sub.add_parser("fc-compare")
    s.add_argument("--fc", action="append", required=True, metavar="LABEL=DIR", help="fc output directory (two or more)")
    s.add_argument("--out", type=Path, help="text file (never overwritten)")
    a = p.parse_args(argv)
    if a.cmd == "fc-compare":
        fc_compare([tuple(x.split("=", 1)) for x in a.fc], a.out)
        return 0
    traces = [tuple(x.split("=", 1)) for x in a.trace]
    pols = dict(x.split("=", 1) for x in getattr(a, "policy", []))
    if a.cmd == "fa":
        run_fa(a.wm, traces, a.dev, a.out, a.cache, a.split)
    elif a.cmd == "fb":
        run_fb(a.wm, traces, a.dev, a.out, a.cache, pols, a.split)
    elif a.cmd == "fm":
        run_fm(a.wm, traces, a.dev, a.out, a.cache, pols, a.split)
    else:
        run_fc(a.wm, traces, a.dev, a.out, a.cache, pols, a.split, a.recorded)
    return 0


if __name__ == "__main__":
    sys.exit(main())
