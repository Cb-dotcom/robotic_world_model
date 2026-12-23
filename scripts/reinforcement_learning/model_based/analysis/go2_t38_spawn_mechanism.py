#!/usr/bin/env python3
"""T38: what goes wrong in the first second after spawn for policies trained without the disagreement penalty?
EXPLORATORY / DESCRIPTIVE. No pass/fail rule, no label; every number is a description. CPU only, read only; writes only
--out (a new folder): t38.json, t38.txt. Plan and what each readout would suggest: CoGaR/t38_spawn/PLAN.md.

Finding it describes (project records, not recomputed): in T29 (6 pairs) and the T32 pilot (3 pairs) the extra nominal
falls of OFF (penalty 0.0) over ON (penalty -1.0) are almost all in the first command phase, mostly 0.5-1.0 s after the
episode start; START (H24A) rarely falls there. Hypothesis examined (not tested): imagined episodes start from the T16
startup reset bank, the world model is unreliable on the early transients, and without the penalty PPO learns early
actions that exploit that error. Alternatives: the policies' early actions differ for reasons unrelated to model error;
the physics spawn states differ from the imagined start states.

FIXED ANALYSIS CHOICES (written 22 Dec 2026, before any T38 number exists; nothing below is tuned on data)
Inputs. T32 round 1 manifest lanes_r1.json (18 lanes: ON = U_1,k, OFF = OFF_1,k, F = F_1,k, blocks 1-3, x0.30 / x1.0),
  bound and re-hashed by the frozen t32_optimism.bind; design check = go2_t33_mechanism.check_design (refuses holdout-like
  paths). Models: the block model M_1,k of the lane and H24 (the manifest's single reference). "Own" model = the one the
  policy was trained in: M_1,k for ON / OFF, H24 for F. START group = H24A's nominal recordings of T28
  (record/r1..r3/nominal.npz, recorder checkpoint sha256 prefix c9602925006d), model H24 only (the T29 block models are
  not run on T28 recordings: T28's Mixed refits may have been fitted on them). T16 startup reset bank = reset_states.npz
  (state 45 raw with the torque block at 0 N m, previous action 12 raw), its folder's manifest.json
  (startup_reset_share q) and startup.json + segments/ (first recorded successor of every startup segment). T29: the 12
  trained policies from <t29>/train/<tag>.json (ON2901..ON2906, OFF2901..OFF2906; pair k = ON290k / OFF290k; sha256
  checked; expected file name policy_4597.pt, else a problem) and START (policy_4298.pt, sha256 prefix c9602925006d).
  Every input path is refused if it contains anymal, t15, holdout or sealed (the T15 and ANYmal holdouts are never read).
Episodes. go2_c0_check.episodes_of (finished episodes only). Kept: episodes that began at a physical reset
  (episode_step[first] == 1 and episode_step[last] == L); others are counted and dropped. Row r = next_state of the
  episode's step r + 1, so step s = r + 1 and time after spawn = s x 0.02 s; a fall at the last row is a fall at step L.
  Spawn state = the recorder's pre-action state of step 1 (state[first]) with the torque block set to 0 N m (as the T16
  bank, reset_torque "zero"); previous action = previous_action[first]. Only steps 1..500 are read (the first 10 s
  command phase). Step segments: 1-5, 6-25, 26-50, 51-100, 101-500; summary EARLY = 1-50, LATER = 51-500.
  Survivor sensitivity: episodes with L >= 100 (no fall before step 100).
Statistics. A segment value is the row mean over the lane's episodes (per-episode sums / counts). Intervals: episode
  bootstrap, 2,000 resamples, numpy default_rng(0) fresh per interval; EARLY - LATER within a lane is paired (one draw);
  D = OFF - ON per block is two-sample (OFF drawn before ON). x0.30 and x1.0 always separate; x1.0 is the finding's case.
R1 physics (recordings). Per row: tilt (deg, go2_d2_qualify.tilt_deg of projected gravity), roll rate |w_x|, pitch rate
  |w_y|, |w_xy| (rad/s), |a| (raw action norm), |da| (raw, step 1 against the spawn's previous action), |tau| (N m).
  Falls by step: counts in steps 1-25, 26-50, 51-100, 101-500, > 500 and the hazard falls / episodes alive at the
  segment's first step. Per-step profiles (steps 1..50) in the json.
R2 model on recorded transitions (teacher forced, recorded states and actions). Context "startup" (the imagination's
  startup reset and the fitter's startup windows; go2_d6_startup_check.startup_rollouts recorded arm): zero memory, first
  input (spawn state, a_1) predicts row 0, then (row r-1, a_{r+1}) predicts row r, memory carried, every step 1..500.
  ROWS < 33: T33 needs 32 recorded rows, which do not exist before step 33; here steps 1-32 are predicted only in the
  startup context, with all rows since spawn (fewer than 32) as context and the spawn state as the first row. Context
  "std32" (T33's): 32 recorded rows, zero memory, steps 33, 41, ..., <= 500 (stride 8); reported with the startup values on
  the same rows, to show what the context choice changes. Per row: signed tilt error e = mean over heads of predicted -
  recorded tilt (deg), |e| = mean over heads of |predicted - recorded tilt|, angular-velocity error (mean over heads of
  |w_pred - w_rec|, rad/s), nRMSE = RMS over the 45 normalized dims of the head-mean prediction error, u =
  go2_c0_check.ppo_spread (the penalty signal before its weight), p_stop = mean over heads of sigmoid(stop logit).
R2b closed loop in imagination from the physics spawn (T33-causal's closed_roll, imported unchanged): copy h driven by
  head h, first input (spawn state, recorded a_1), later actions from the lane's own recorded policy on the observation
  rebuilt from the copy's own state, its own previous action and the step-1 command held (no row after the spawn is
  read), 50 steps, under M_1,k and H24. Per copy: imagined tilt per step, u, p_stop; imagined stop = the imagination's
  own rule on the driving head's logit, envs/go2_flat.py:130 torch.sigmoid(x).round().bool() (stop iff p > 0.5; torch
  rounds half to even, so p = 0.5 is no stop), applied at envs/base.py:240 / :280; p15_train.py:34-37 default
  ("selected", 0.5), for which termination_rule.install patches nothing (termination_rule.py:26, :117). Cumulative stop
  1 - prod(1 - p); imagined max tilt >= 20 deg (T32's walking limit). Beside the same episode's physics: tilt gap (imagined
  copy-mean - recorded) on steps where the episode is alive; physics fall by step 50; recorded max tilt >= 20 deg within
  steps 1..min(L, 50). Split: episodes that physically fell by step 50 vs episodes with L > 100. UNTRUNCATED: every copy
  is rolled all 50 steps (the imagination would have reset it at its first stop); MASKED (22 Dec v2): per copy, the steps
  after its first predicted stop are dropped (the stop step is kept), reported separately at copy level, with the first
  stop step counts. Counts are written unrounded with their denominators (copies, episodes). Needs policy_observation,
  previous_action, state, command and a policy passing policy_loop.policy_checks, else "infeasible" (a problem).
R2c pre-fall alignment (22 Dec v2): for every physical fall at step L_f <= 500 and k in 1, 4, 8, the startup-context
  values at step L_f - k (u, |tilt err|, signed tilt err = one-step imagined - real tilt, nRMSE, p_stop; and the closed-loop
  tilt gap where L_f - k <= 50) against the mean over the same lane's episodes still alive after step L_f (age-matched
  surviving starts); pooled per arm and friction. Falls with no control or L_f - k < 1 are counted, not used.
Non-finite (22 Dec v2): a non-finite predicted state, u or stop logit on a valid row (teacher forced: steps 1..min(L,
  500) and every std32 row; closed loop: through each copy's first stop) is a named problem (exit 1); non-finite values
  after a copy's first stop are a separate named problem (they affect only the untruncated projections).
Bank check (22 Dec v2): sha256 prefix and q pinned (PINS); with --t29, every startup_resets_sha256 and
  startup_reset_share in T29's JSON records and in the 12 trainings' run_args.json must equal the bank's; else a problem.
R3 start-state distribution (not coverage: the fitter does train on first transitions, its startup windows begin at a
  physical reset row, go2_startup_prepare.py:19; R3 measures how far the physics spawns and first steps lie from the
  bank's startup examples). Spawn vectors (state 45 with torque 0 + previous action 12) of every kept episode (T32 lanes
  pooled per friction; START) against the bank, in the normalizer's units (state_std, action_std): nearest-neighbour
  distance to the bank vs the bank's leave-one-out nearest-neighbour distances (share above the bank's 99th percentile);
  per dimension the share outside the bank's [min, max] (1e-6 tolerance) and the standardized mean difference; share with
  any dimension outside. Step 1 (row 0 state 45 + a_1 12) against the first successors of the bank's startup segments, the
  same way, when startup.json and segments/ are present.
R4 (SEPARATE from R1-R3: T29 actors open loop, NOT what they experienced in physics; T29 recorded no traces) policy
  replay on START's own recorded observations (T35's design): every kept T28 nominal episode, steps 1..500, the 13
  deterministic actors (policy_loop.Policy, recorder clip) on the recorded policy_observation. START must reproduce its
  recorded actions (max |error| <= 1e-3), else R4 is "infeasible". Per row: |ON_k - OFF_k|, |ON_k - START|,
  |OFF_k - START|, |ON_k|, |OFF_k| (raw action units), and (|OFF_k - START| - |ON_k - START|) paired. Spearman of
  |ON_k - OFF_k| with the H24 startup-context u of the same row (R2 on START), EARLY and LATER separately.
Gates (exit 3, nothing written): (1) the teacher-forced pass started from 32 recorded rows reproduces the pinned
  t31_rekap.roll with cut = last = 16 (head means and u, 1e-5); (2) closed_roll with the recorded actions from the spawn
  reproduces t31_rekap.roll with H = 1, cut 0 (1e-5). Both on the first eligible chunk.
Not re-checked here: fit separation of M_1,k from the T32 traces (T33's --run check covers the same files).

Usage (from /workspace/wt/t32, like T33, so logs/p2 resolves; --code is the library folder of this worktree):
  go2_t38_spawn_mechanism.py --manifest lanes_r1.json --out <new folder> --bank <t16>/prepare/data/reset_states.npz
      [--t28 <T28 study>] [--t29 <T29 study>] [--start policy_4298.pt] [--t32-dir D] [--t31 F] [--code C]
Exit: 0 done; 1 problems (written and listed) or a failure while loading; 2 refused; 3 gate failed (nothing written).
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""                                       # before anything can import torch
import argparse, hashlib, json, sys, time                                     # noqa: E402,E401
from pathlib import Path                                                      # noqa: E402

import numpy as np                                                            # noqa: E402

HERE = Path(__file__).absolute().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import go2_t33_causal_ranking as tc                                           # noqa: E402
t33 = tc.t33

TC_SHA = "249f2db8b8b2bbf12ff407275189cc4069ec051efbb1d57fc8a60b0d29efe035"   # go2_t33_causal_ranking.py at d47814f
PINS = dict(start="c9602925006d", bank="75971b5acca4", q=0.390)              # bank / q: T38 run of 22 Dec
FINAL = "policy_4597.pt"
PAIRS = tuple((f"ON290{k}", f"OFF290{k}") for k in range(1, 7))
FORBIDDEN = ("anymal", "t15", "holdout", "sealed")
MAX_STEP, H_CTX, STD_STRIDE, SURV_MIN, CL_STEPS = 500, 32, 8, 100, 50
SEGS = (("1-5", 1, 5), ("6-25", 6, 25), ("26-50", 26, 50), ("51-100", 51, 100), ("101-500", 101, 500),
        ("early", 1, 50), ("later", 51, 500))
CL_SEGS = SEGS[:3] + (("early", 1, 50),)
FALL_BINS = (("1-25", 1, 25), ("26-50", 26, 50), ("51-100", 51, 100), ("101-500", 101, 500), (">500", 501, None))
JSON_CAP = 5 << 20                                                            # T29 records searched for the bank sha256
MODEL_CHUNK = 128                                                             # episodes per teacher-forced pass (memory)
N_BOOT, SEED, GATE_TOL, ACTION_TOL, TILT_HIGH, NN_Q, RANGE_TOL, Q_TOL = 2000, 0, 1e-5, 1e-3, 20.0, 99, 1e-6, 5e-4
PRE_K = (1, 4, 8)                                                             # steps before a physical fall
TORQUE, GRAV = slice(33, 45), slice(6, 9)
NEED_KEYS = ("state", "previous_action", "episode_step")
PHYS = ("tilt", "roll_rate", "pitch_rate", "wxy", "act", "dact", "tau")
MOD = ("e", "ae", "ang", "nrmse", "u", "p_stop")
DIMS = ([f"v_{c}" for c in "xyz"] + [f"w_{c}" for c in "xyz"] + [f"g_{c}" for c in "xyz"] + [f"q_{i}" for i in range(12)]
        + [f"qd_{i}" for i in range(12)] + [f"tau_{i}" for i in range(12)])
Refuse, Gate, need = t33.Refuse, t33.Gate, t33.need
opt = None


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def allowed(p, what):
    need(not any(w in str(p).lower() for w in FORBIDDEN), f"{what}: holdout-like path refused ({p})")
    return p


# ----------------------------------------------------------------------------- per-episode tables and statistics

class Tab:
    """Per-episode sums and counts per segment for several metrics (rows aligned across metrics: one add per episode)."""

    def __init__(self, segs=SEGS, prof=CL_STEPS):
        self.segs, self.S, self.N, self.prof_len, self.P = segs, {}, {}, prof, {}

    def add(self, metric, v, steps=None):
        """v: per-step values (index 0 = step 1 unless `steps` gives the step of each value); NaN is skipped."""
        v = np.asarray(v, np.float64).reshape(-1)
        st = np.arange(1, len(v) + 1) if steps is None else np.asarray(steps)
        ok = np.isfinite(v)
        s, n = [], []
        for _, lo, hi in self.segs:
            m = ok & (st >= lo) & (st <= (np.inf if hi is None else hi))
            s.append(float(v[m].sum()))
            n.append(float(m.sum()))
        self.S.setdefault(metric, []).append(s)
        self.N.setdefault(metric, []).append(n)
        if steps is None and self.prof_len:                                  # per-step profile of steps 1..prof_len
            p = self.P.setdefault(metric, [np.zeros(self.prof_len), np.zeros(self.prof_len)])
            idx = np.flatnonzero(ok[:self.prof_len])
            p[0][idx] += v[idx]
            p[1][idx] += 1

    def profile(self, metric):
        if metric not in self.P:
            return None
        return [fnum(x) for x in ratio(*self.P[metric])]

    def prof_counts(self):
        """{metric: {sum, n}} per step 1..prof_len: the profile's numerators and denominators (rows with a finite value)."""
        return {m: dict(sum=[float(x) for x in s], n=[int(x) for x in n]) for m, (s, n) in self.P.items()}

    def arrays(self, metric, mask=None):
        S, N = np.asarray(self.S[metric], np.float64), np.asarray(self.N[metric], np.float64)
        return (S, N) if mask is None else (S[mask], N[mask])

    def n_eps(self):
        return len(next(iter(self.S.values()))) if self.S else 0


def counts_draw(n, rng):
    """[N_BOOT, n] resample counts of n episodes."""
    idx = rng.integers(0, n, (N_BOOT, n))
    return np.stack([np.bincount(r, minlength=n) for r in idx]).astype(np.float64)


def ratio(S, N):
    with np.errstate(invalid="ignore", divide="ignore"):
        return S / N


def interval(b):
    b = b[np.isfinite(b)]
    return [float(x) for x in np.percentile(b, [2.5, 97.5])] if len(b) else [None, None]


def fnum(x):
    return None if x is None or not np.isfinite(x) else float(x)


def describe(tab, mask=None, diff=("early", "later")):
    """{metric: {segment means, n rows, early - later with a paired episode interval}}."""
    out, names, C = {}, [s[0] for s in tab.segs], None
    for m in tab.S:
        S, N = tab.arrays(m, mask)
        r = dict(n_episodes=int(len(S)), rows={k: int(v) for k, v in zip(names, N.sum(0))},
                 mean={k: fnum(v) for k, v in zip(names, ratio(S.sum(0), N.sum(0)))})
        if diff and set(diff) <= set(names) and len(S):
            i, j = names.index(diff[0]), names.index(diff[1])
            C = counts_draw(len(S), np.random.default_rng(SEED)) if C is None else C    # the same draw for every metric
            b = ratio(C @ S[:, i], C @ N[:, i]) - ratio(C @ S[:, j], C @ N[:, j])
            pt = ratio(S[:, i].sum(), N[:, i].sum()) - ratio(S[:, j].sum(), N[:, j].sum())
            r["early_minus_later"] = dict(d=fnum(pt), ci=interval(b))
        out[m] = r
    return out


def two_sample(t_off, t_on, metric, seg, m_off=None, m_on=None):
    """D = OFF - ON of a segment mean, two-sample episode bootstrap (OFF drawn before ON)."""
    k = [s[0] for s in t_off.segs].index(seg)
    So, No = t_off.arrays(metric, m_off)
    Sn, Nn = t_on.arrays(metric, m_on)
    if not len(So) or not len(Sn):
        return dict(D=None, ci=[None, None], off=None, on=None)
    rng = np.random.default_rng(SEED)
    Co, Cn = counts_draw(len(So), rng), counts_draw(len(Sn), rng)
    b = ratio(Co @ So[:, k], Co @ No[:, k]) - ratio(Cn @ Sn[:, k], Cn @ Nn[:, k])
    po, pn = ratio(So[:, k].sum(), No[:, k].sum()), ratio(Sn[:, k].sum(), Nn[:, k].sum())
    return dict(D=fnum(po - pn), ci=interval(b), off=fnum(po), on=fnum(pn))


def falls_by_step(L, kind):
    L, fall = np.asarray(L), np.asarray(kind) == "fall"
    out = {}
    for name, lo, hi in FALL_BINS:
        hi = np.inf if hi is None else hi
        n = int((fall & (L >= lo) & (L <= hi)).sum())
        risk = int((L >= lo).sum())
        out[name] = dict(falls=n, at_risk=risk, hazard=n / risk if risk else None)
    out["total"] = dict(falls=int(fall.sum()), episodes=int(len(L)))
    return out


def ranks(x):
    x = np.asarray(x, np.float64)
    r = np.empty(len(x))
    r[np.argsort(x, kind="stable")] = np.arange(len(x))
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    return (np.bincount(inv, r) / cnt)[inv]


def spearman(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3 or a[m].std() == 0 or b[m].std() == 0:
        return None
    return float(np.corrcoef(ranks(a[m]), ranks(b[m]))[0, 1])


def counts(tab, mask=None):
    """{metric: {k, n}} over all rows of a one-segment Tab: unrounded numerator (a count for 0/1 metrics) and denominator."""
    out = {}
    for m in tab.S:
        S, N = tab.arrays(m, mask)
        out[m] = dict(k=float(S.sum()), n=int(N.sum()))
    return out


def stop_rule(lg):
    """The imagination's stop on logits: envs/go2_flat.py:130 torch.sigmoid(x).squeeze(-1).round().bool()."""
    try:
        import torch
    except ImportError:          # shortcut: laptop tests have no torch; float32 sigmoid > 0.5 (torch may differ by 1 ulp at 0.5)
        with np.errstate(over="ignore"):
            return (np.float32(1) / (np.float32(1) + np.exp(-np.asarray(lg, np.float32)))) > np.float32(0.5)
    return torch.sigmoid(torch.from_numpy(np.ascontiguousarray(lg, np.float32))).round().bool().numpy()


def prefall(L, kind, rows, ks=PRE_K):
    """Per k and metric: value at step L_f - k of every physical fall vs the mean at the same step over the episodes still
    alive after step L_f (same lane). rows: {metric: per-episode arrays, index 0 = step 1}. -> pairs [L_f, fall, ctrl, n_ctrl]
    and the falls not used."""
    L, fell = np.asarray(L), np.asarray(kind) == "fall"
    out = {}
    for k in ks:
        out[str(k)] = {}
        for q, vals in rows.items():
            pairs, ex = [], dict(before_spawn=0, beyond_rows=0, no_control=0, nonfinite=0)
            for i in np.flatnonzero(fell):
                s = int(L[i]) - k
                if s < 1:
                    ex["before_spawn"] += 1
                    continue
                if s > len(vals[i]):
                    ex["beyond_rows"] += 1
                    continue
                v = float(vals[i][s - 1])
                if not np.isfinite(v):
                    ex["nonfinite"] += 1
                    continue
                c = [float(vals[j][s - 1]) for j in np.flatnonzero(L > L[i]) if len(vals[j]) >= s and np.isfinite(vals[j][s - 1])]
                if not c:
                    ex["no_control"] += 1
                    continue
                pairs.append([int(L[i]), v, float(np.mean(c)), len(c)])
            out[str(k)][q] = dict(falls=int(fell.sum()), excluded=ex, pairs=pairs)
    return out


def prefall_summary(pairs):
    if not pairs:
        return dict(n=0)
    P = np.asarray(pairs, np.float64)
    return dict(n=len(P), fall_mean=float(P[:, 1].mean()), control_mean=float(P[:, 2].mean()),
                diff_mean=float((P[:, 1] - P[:, 2]).mean()), n_fall_above_control=int((P[:, 1] > P[:, 2]).sum()),
                controls_median=float(np.median(P[:, 3])))


# ----------------------------------------------------------------------------- recordings and episodes

def ep_env_first(ep):
    if hasattr(ep, "env") and hasattr(ep, "first"):
        return int(ep.env), int(ep.first)
    n, s = ep.cluster.rsplit("/", 2)[1:]
    return int(n), int(s)


def spawn_episodes(tr, eps, norm):
    """Keep the episodes that began at a physical reset; attach the spawn state (torque 0) and previous action, raw and
    normalized. -> kept episodes, counts."""
    kept, c = [], dict(finished=len(eps), not_physical_reset=0, step_count_mismatch=0)
    step = tr["episode_step"]
    for ep in eps:
        n, s = ep_env_first(ep)
        if int(step[s, n]) != 1:
            c["not_physical_reset"] += 1
            continue
        if int(step[s + ep.L - 1, n]) != ep.L:
            c["step_count_mismatch"] += 1
            continue
        st = tr["state"][s, n].astype(np.float64).copy()
        st[TORQUE] = 0.0
        ep.spawn_raw, ep.prev_raw = st, tr["previous_action"][s, n].astype(np.float64)
        ep.R = ((st - norm["state_mean"]) / norm["state_std"]).astype(np.float32)
        ep.P = ((ep.prev_raw - norm["action_mean"]) / norm["action_std"]).astype(np.float32)
        kept.append(ep)
    c["kept"] = len(kept)
    return kept, c


def phys_rows(ep, norm, tilt):
    n = min(ep.L, MAX_STEP)
    s = ep.S[:n].astype(np.float64) * norm["state_std"] + norm["state_mean"]
    a = ep.A[:n].astype(np.float64) * norm["action_std"] + norm["action_mean"]
    prev = np.vstack([ep.prev_raw[None], a[:-1]])
    nrm = np.linalg.norm
    return dict(tilt=tilt(s[:, GRAV]), roll_rate=np.abs(s[:, 3]), pitch_rate=np.abs(s[:, 4]), wxy=nrm(s[:, 3:5], axis=1),
                act=nrm(a, axis=1), dact=nrm(a - prev, axis=1), tau=nrm(s[:, TORQUE], axis=1))


class Ext:
    """An episode with its spawn row in front: S' = [spawn, S], A' = [previous action, A], feat' = [feat_0, feat]."""

    def __init__(self, ep, n=None):
        n = ep.L if n is None else n
        self.S = np.vstack([ep.R[None], ep.S[:n]]).astype(np.float32)
        self.A = np.vstack([ep.P[None], ep.A[:n]]).astype(np.float32)
        self.feat = np.vstack([ep.feat[:1], ep.feat[:n]])
        self.L = len(self.S)


def stack(rows, T):
    """Pad per-episode arrays to T rows by repeating the last row."""
    return np.stack([np.vstack([r[:T], np.repeat(r[-1:], max(0, T - len(r)), 0)]) for r in rows])


# ----------------------------------------------------------------------------- model passes

def make_heads(sd, L):
    """heads(xs, xa) -> means [E, B, 45], u [B] (go2_c0_check.ppo_spread), stop logits [E, B]; the library's own forward."""
    import torch

    def heads(xs, xa):
        with torch.no_grad():
            means, logits = L.rp.all_heads(sd, torch.from_numpy(np.ascontiguousarray(xs)),
                                           torch.from_numpy(np.ascontiguousarray(xa)))
            return means.numpy(), L.gc.ppo_spread(means).numpy().astype(np.float64), logits.numpy()
    return heads


def tf_pass(sd, heads, Sx, Ax, h0, steps):
    """Teacher-forced one-step predictions, zero memory at the start, memory carried. Sx [n, >= h0 + steps, 45], Ax same
    rows [.., 12] (normalized; state row k pairs with action row k + 1). First input Sx[:, :h0] with Ax[:, 1:h0 + 1]
    predicts Sx[:, h0]; step m then feeds Sx[:, h0 + m - 1] with Ax[:, h0 + m] and predicts Sx[:, h0 + m].
    -> means [n, E, steps, 45], u [n, steps], logits [n, E, steps]."""
    n = len(Sx)
    sd.reset()
    xs, xa = Sx[:, :h0], Ax[:, 1:h0 + 1]
    M = U = G = None
    for m in range(steps):
        means, u, lg = heads(np.ascontiguousarray(xs), np.ascontiguousarray(xa))
        if M is None:
            E = means.shape[0]
            M, U, G = np.empty((n, E, steps, means.shape[-1]), np.float32), np.empty((n, steps)), np.empty((n, E, steps))
        M[:, :, m], U[:, m], G[:, :, m] = np.moveaxis(means, 0, 1), u, np.asarray(lg).T
        if m + 1 < steps:
            t = h0 + m + 1
            xs, xa = Sx[:, t - 1:t], Ax[:, t:t + 1]
    sd.reset()
    return M, U, G


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))


def errors(M, G, rec, norm, tilt):
    """M [n, E, k, 45] predictions and rec [n, k, 45] recorded (normalized), G logits [n, E, k] -> per-row metrics [n, k]."""
    sm, ss = norm["state_mean"].astype(np.float64), norm["state_std"].astype(np.float64)
    raw = lambda x, sl: x[..., sl].astype(np.float64) * ss[sl] + sm[sl]
    rec = np.asarray(rec)
    d = tilt(raw(M, GRAV)) - tilt(raw(rec, GRAV))[:, None]
    ang = np.linalg.norm(raw(M, slice(3, 6)) - raw(rec, slice(3, 6))[:, None], axis=-1).mean(1)
    return dict(e=d.mean(1), ae=np.abs(d).mean(1), ang=ang,
                nrmse=np.sqrt(((M.mean(1, dtype=np.float64) - rec) ** 2).mean(-1)), p_stop=sigmoid(G).mean(1))


def bad_rows(M, U, G):
    """M [n, E, k, 45], U [n, k], G [n, E, k] -> [n, k] True where the state, u or a stop logit is not finite."""
    return ~(np.isfinite(M).all((1, 3)) & np.isfinite(U) & np.isfinite(G).all(1))


def model_tables(sd, heads, eps, norm, tilt, chunk):
    """R2 for one model on the kept episodes (order kept). -> startup Tab, std32 Tab, startup Tab on the std32 rows,
    per-episode startup rows {metric: arrays}, non-finite valid rows {startup, std32}."""
    T_su, T_std, T_same, ep_rows, bad = Tab(), Tab(), Tab(), {q: [] for q in MOD}, dict(startup=0, std32=0)
    for c0 in range(0, len(eps), chunk):
        ch = eps[c0:c0 + chunk]
        k = max(min(e.L, MAX_STEP) for e in ch)
        X = [Ext(e, min(e.L, MAX_STEP)) for e in ch]
        Sx, Ax = stack([x.S for x in X], k + 1), stack([x.A for x in X], k + 1)
        M, U, G = tf_pass(sd, heads, Sx, Ax, 1, k)
        valid = np.arange(k)[None] < np.array([min(e.L, MAX_STEP) for e in ch])[:, None]   # padded rows are not valid
        bad["startup"] += int((bad_rows(M, U, G) & valid).sum())
        met = errors(M, G, Sx[:, 1:k + 1], norm, tilt)
        met["u"] = U
        for i, e in enumerate(ch):
            n = min(e.L, MAX_STEP)
            for q in MOD:
                T_su.add(q, met[q][i, :n])
                ep_rows[q].append(met[q][i, :n].copy())
            rows = np.arange(H_CTX, n, STD_STRIDE)
            for q in MOD:
                T_same.add(q, met[q][i, rows], steps=rows + 1)
        pairs = [(i, r) for i, e in enumerate(ch) for r in range(H_CTX, min(e.L, MAX_STEP), STD_STRIDE)]
        got = {q: {} for q in MOD}
        for p0 in range(0, len(pairs), 4 * chunk):
            pp = pairs[p0:p0 + 4 * chunk]
            Sw = np.stack([ch[i].S[r - H_CTX:r + 1] for i, r in pp])
            Aw = np.stack([ch[i].A[r - H_CTX:r + 1] for i, r in pp])
            M1, U1, G1 = tf_pass(sd, heads, Sw, Aw, H_CTX, 1)
            bad["std32"] += int(bad_rows(M1, U1, G1).sum())
            m1 = errors(M1, G1, Sw[:, H_CTX:H_CTX + 1], norm, tilt)
            m1["u"] = U1
            for z, (i, r) in enumerate(pp):
                for q in MOD:
                    got[q][i, r] = m1[q][z, 0]
        for i, e in enumerate(ch):
            rows = np.arange(H_CTX, min(e.L, MAX_STEP), STD_STRIDE)
            for q in MOD:
                T_std.add(q, [got[q][i, r] for r in rows], steps=rows + 1)
    return T_su, T_std, T_same, ep_rows, bad


class Stash:
    """closed_roll's heads(xs, xa) -> (means, u), keeping every call's stop logits."""

    def __init__(self, heads):
        self.h, self.logits = heads, []

    def __call__(self, xs, xa):
        means, u, lg = self.h(xs, xa)
        self.logits.append(np.asarray(lg))
        return means, u


def closed_tables(sd, heads, act, eps, norm, tilt, chunk):
    """R2b for one model: closed loop from the physics spawn (T33-causal closed_roll, H = 1, start j = 1 of S').
    -> T (per episode, copy means, untruncated), Tc (per copy / episode shares), Tm (per copy, MASKED after the copy's first
    stop), per-episode untruncated tilt gaps [50], non-finite copy-steps {through_first_stop, after_first_stop}."""
    T, Tc, Tm, gaps = Tab(CL_SEGS), Tab((("all", 1, None),), prof=0), Tab(CL_SEGS), []
    bad = dict(through_first_stop=0, after_first_stop=0)
    sm, ss = norm["state_mean"].astype(np.float64), norm["state_std"].astype(np.float64)
    steps = np.arange(CL_STEPS)
    for c0 in range(0, len(eps), chunk):
        ch = eps[c0:c0 + chunk]
        X = [Ext(e, min(e.L, 2)) for e in ch]                                # nothing after the first recorded row is read
        st = Stash(heads)
        Xp, Up = tc.closed_roll(sd, st, act, X, [(i, 1) for i in range(len(ch))], CL_STEPS, 1)
        n, E = Up.shape[:2]
        drive, cols = np.tile(np.arange(E), n), np.arange(n * E)
        G = np.stack([np.asarray(lg)[drive, cols].reshape(n, E) for lg in st.logits], -1)  # driving-head logits [n, E, steps]
        P, stop = sigmoid(G), stop_rule(G)
        first = np.where(stop.any(-1), stop.argmax(-1), CL_STEPS)            # first stop index per copy (CL_STEPS: none)
        alive = steps <= first[..., None]                                     # the stop step itself is kept
        nonfin = ~(np.isfinite(Xp).all(-1) & np.isfinite(Up) & np.isfinite(G))
        bad["through_first_stop"] += int((nonfin & alive).sum())
        bad["after_first_stop"] += int((nonfin & ~alive).sum())
        it = tilt(Xp[..., GRAV].astype(np.float64) * ss[GRAV] + sm[GRAV])                 # [n, E, steps]
        for i, e in enumerate(ch):
            k = min(e.L, CL_STEPS)
            rt = tilt(e.S[:k, GRAV].astype(np.float64) * ss[GRAV] + sm[GRAV])
            gap = np.full(CL_STEPS, np.nan)
            gap[:k] = it[i].mean(0)[:k] - rt
            gaps.append(gap)
            T.add("tilt_gap", gap)
            T.add("imag_tilt", it[i].mean(0))
            T.add("u_cl", Up[i].mean(0))
            T.add("p_stop_cl", P[i].mean(0))
            Tc.add("stop50", stop[i].any(1).astype(np.float64))
            Tc.add("cum_stop50", 1 - np.prod(1 - P[i], 1))
            Tc.add("imag_max_tilt_ge20", (it[i].max(1) >= TILT_HIGH).astype(np.float64))
            Tc.add("imag_max_tilt_ge20_through_stop", (np.where(alive[i], it[i], -np.inf).max(1) >= TILT_HIGH).astype(np.float64))
            Tc.add("episode_any_copy_stop50", [float(stop[i].any())])
            Tc.add("phys_fall_le50", [float(e.kind == "fall" and e.L <= CL_STEPS)])
            Tc.add("phys_max_tilt_ge20", [float(rt.max() >= TILT_HIGH)])
            for h in range(E):
                a, g = alive[i, h], np.full(CL_STEPS, np.nan)
                g[:k] = it[i, h, :k] - rt
                m = lambda v: np.where(a, v, np.nan)
                Tm.add("imag_tilt", m(it[i, h]))
                Tm.add("u_cl", m(Up[i, h]))
                Tm.add("p_stop_cl", m(P[i, h]))
                Tm.add("tilt_gap", m(g))
                Tm.add("first_stop", m((steps == first[i, h]).astype(np.float64)))   # profile sum = copies first stopping
    return T, Tc, Tm, gaps, bad


# ----------------------------------------------------------------------------- gates

def gate_tf(t31, sd, heads, eps, norm):
    ok = [e for e in eps if e.L >= H_CTX + 16][:opt.CHUNK]
    if not ok:
        return False
    X, _, U, _ = t31.roll(sd, ok, [(i, H_CTX) for i in range(len(ok))], 16, 16, H_CTX, norm)
    M, u, _ = tf_pass(sd, heads, np.stack([e.S[:H_CTX + 16] for e in ok]), np.stack([e.A[:H_CTX + 16] for e in ok]), H_CTX, 16)
    gap = max(float(np.abs(X - M).max()), float(np.abs(U - u[:, None]).max()))
    need(gap <= GATE_TOL, f"the teacher-forced pass differs from t31_rekap.roll (cut 16) by {gap:.2e}", Gate)
    return True


def gate_closed(t31, sd, heads, eps, norm):
    ok = [Ext(e) for e in eps if e.L >= CL_STEPS][:opt.CHUNK]
    if not ok:
        return False
    starts = [(i, 1) for i in range(len(ok))]
    X0, _, U0, _ = t31.roll(sd, ok, starts, 0, CL_STEPS, 1, norm)
    Xr, Ur = tc.closed_roll(sd, Stash(heads), None, ok, starts, CL_STEPS, 1)
    gap = max(float(np.abs(Xr - X0).max()), float(np.abs(Ur - U0).max()))
    need(gap <= GATE_TOL, f"closed_roll from the spawn with recorded actions differs from t31_rekap.roll (H 1) by {gap:.2e}", Gate)
    return True


# ----------------------------------------------------------------------------- lanes

def run_lane(spec, L, model, activation, state, problems):
    """R1, R2 and R2b for one lane (a T32 lane or the START group)."""
    t0, name = time.time(), spec["name"]
    eps_all, counts, spawns, step1, infeasible, acts = [], [], [], [], [], []
    norm = None
    for i, r in enumerate(spec["recordings"]):
        tr, meta = L.q.load(r["path"])
        fr = float((meta.get("friction_shift") or {}).get("factor") or 1.0)
        need(abs(fr - spec["friction"]) < 1e-6, f"{name}: {r['path']} has friction x{fr}, the lane says x{spec['friction']}", opt.Bad)
        norm = model(next(iter(spec["models"].values())))[1]
        eps, has_cmd = L.gc.episodes_of(tr, norm, f"{name}/{i}")
        kept, c = spawn_episodes(tr, eps, norm)
        counts.append(dict(path=r["path"], **c))
        try:
            act, pinfo = tc.make_policy(f"{name}/{i}", tr, meta, norm, has_cmd, activation)
        except tc.Infeasible as e:
            act, pinfo = None, dict(infeasible=str(e))
            infeasible.append(str(e))
        acts.append((act, len(eps_all), len(eps_all) + len(kept)))
        counts[-1]["policy"] = pinfo
        if spec.get("keep_obs"):
            for ep in kept:
                ep.obs_raw_act = ep.A[:min(ep.L, MAX_STEP)].astype(np.float64) * norm["action_std"] + norm["action_mean"]
            spec.setdefault("clip", meta.get("clip_actions"))
        del tr
        eps_all += kept
    for ep in eps_all:
        spawns.append(np.r_[ep.spawn_raw, ep.prev_raw])
        a1 = ep.A[0].astype(np.float64) * norm["action_std"] + norm["action_mean"]
        step1.append(np.r_[ep.S[0].astype(np.float64) * norm["state_std"] + norm["state_mean"], a1])
    out = dict(spec={k: v for k, v in spec.items() if k not in ("recordings",)}, files=counts, n_episodes=len(eps_all),
               L=[int(e.L) for e in eps_all], kind=[e.kind for e in eps_all], spawn=np.array(spawns), step1=np.array(step1),
               infeasible=infeasible)
    if not eps_all:
        problems.append(f"{name}: no episode from a physical reset")
        return out
    P = Tab()
    for ep in eps_all:
        rows = phys_rows(ep, norm, L.q.tilt_deg)
        for q in PHYS:
            P.add(q, rows[q])
    out["phys"] = P
    out["model"], out["closed"] = {}, {}
    for mname, ref in spec["models"].items():
        sd = model(ref)[0]
        heads = make_heads(sd, L)
        if not state["tf"]:
            state["tf"] = gate_tf(state["t31"], sd, heads, eps_all, norm)
        if not state["cl"]:
            state["cl"] = gate_closed(state["t31"], sd, heads, eps_all, norm)
        su, std, same, ep_rows, bad = model_tables(sd, heads, eps_all, norm, L.q.tilt_deg, MODEL_CHUNK)
        out["model"][mname] = dict(startup=su, std32=std, startup_on_std_rows=same, nonfinite=bad)
        problems += [f"{name} {mname}: {v} valid rows with a non-finite predicted state, u or stop logit ({kk} pass)"
                     for kk, v in bad.items() if v]
        if spec.get("keep_obs") and mname == "H24":
            out["u_rows"] = ep_rows["u"]
        if all(act is not None for act, a0, a1 in acts if a1 > a0):           # every recording of the lane, or none
            cl = merge_tabs([closed_tables(sd, heads, act, eps_all[a0:a1], norm, L.q.tilt_deg, opt.CHUNK)
                             for act, a0, a1 in acts if a1 > a0])
            out["closed"][mname] = cl
            ep_rows["tilt_gap_cl"] = cl[3]
            problems += [f"{name} {mname}: closed loop, {v} copy-steps with a non-finite predicted state, u or stop logit "
                         f"{kk.replace('_', ' ')}" + (" (untruncated projections only)" if kk == "after_first_stop" else "")
                         for kk, v in cl[4].items() if v]
        out.setdefault("prefall", {})[mname] = prefall([e.L for e in eps_all], [e.kind for e in eps_all], ep_rows)
        del ep_rows
    if spec.get("keep_obs"):
        out["eps"] = eps_all
    print(f"  {name}: {len(eps_all)} episodes from a physical reset, {time.time() - t0:.0f} s", flush=True)
    return out


def merge_tabs(tabs):
    """closed_tables results of several recordings (in episode order) -> one result."""
    T, Tc, Tm, gaps, bad = Tab(tabs[0][0].segs), Tab(tabs[0][1].segs, prof=0), Tab(tabs[0][2].segs), [], {}
    for a, b, c, g, nb in tabs:
        gaps += g
        for kk, v in nb.items():
            bad[kk] = bad.get(kk, 0) + v
        for dst, src in ((T, a), (Tc, b), (Tm, c)):
            for m in src.S:
                dst.S.setdefault(m, []).extend(src.S[m])
                dst.N.setdefault(m, []).extend(src.N[m])
            for m, (ps, pn) in src.P.items():
                q = dst.P.setdefault(m, [np.zeros(len(ps)), np.zeros(len(pn))])
                q[0] += ps
                q[1] += pn
    return T, Tc, Tm, gaps, bad


# ----------------------------------------------------------------------------- R3 coverage

def nn_dist(A, B, exclude_self=False, chunk=512):
    out = np.empty(len(A))
    b2 = (B ** 2).sum(1)
    for c in range(0, len(A), chunk):
        a = A[c:c + chunk]
        d = np.maximum((a ** 2).sum(1)[:, None] + b2[None] - 2 * a @ B.T, 0.0)
        if exclude_self:
            d[np.arange(len(a)), np.arange(c, c + len(a))] = np.inf
        out[c:c + len(a)] = np.sqrt(d.min(1))
    return out


def coverage(Pr, Br, scale, names):
    """Physics vectors Pr [m, d] against the bank Br [r, d] (raw), standardized by `scale`."""
    if not len(Pr) or not len(Br):
        return dict(insufficient="no physics or no bank vectors")
    sc = np.where(np.asarray(scale, np.float64) > 0, scale, 1.0)
    P, B = Pr / sc, Br / sc
    nn, loo = nn_dist(P, B), (nn_dist(B, B, True) if len(B) > 1 else np.zeros(1))
    ref = float(np.percentile(loo, NN_Q))
    lo, hi = Br.min(0), Br.max(0)
    tol = RANGE_TOL * sc
    outside = (Pr < lo - tol) | (Pr > hi + tol)
    bsd = Br.std(0)
    smd = (Pr.mean(0) - Br.mean(0)) / np.where(bsd > RANGE_TOL * sc, bsd, sc)   # a constant bank dim: normalizer units
    top = np.argsort(-np.abs(smd))[:5]
    q = lambda x: dict(p50=float(np.percentile(x, 50)), p95=float(np.percentile(x, 95)), max=float(x.max()))
    return dict(n_physics=int(len(Pr)), n_bank=int(len(Br)), nn_physics=q(nn), nn_bank_loo=q(loo), bank_loo_p99=ref,
                share_nn_above_bank_p99=float((nn > ref).mean()), share_any_dim_outside=float(outside.any(1).mean()),
                dims_outside={names[j]: float(outside[:, j].mean()) for j in np.flatnonzero(outside.any(0))},
                top_smd={names[j]: float(smd[j]) for j in top},
                bank_range={names[j]: [float(lo[j]), float(hi[j])] for j in range(len(names))})


def bank_step1(folder):
    """First recorded successor (state 45 + action 12, raw) of every startup segment named in startup.json."""
    folder = Path(folder)
    sj, seg = folder / "startup.json", folder / "segments"
    if not sj.is_file() or not seg.is_dir():
        return None, f"no startup.json / segments in {folder}"
    rows, miss = [], 0
    for name in json.loads(sj.read_text())["segments"]:
        p = seg / f"{name}.csv"
        if not p.is_file():
            miss += 1
            continue
        with p.open() as f:
            f.readline()
            line = f.readline()
        if line.strip():
            rows.append(np.array(line.split(","), np.float64)[:57])
    return (np.array(rows) if rows else None), (f"{miss} startup segments missing" if miss else None)


# ----------------------------------------------------------------------------- R4 policy replay

def load_actor(path, clip, activation):
    """obs [n, 48] -> raw actions [n, 12]: policy_loop.Policy's deterministic actor (torch, workstation)."""
    import torch
    from policy_loop import Policy
    p = Policy(path, activation=activation, clip=clip)
    return lambda o: p(torch.from_numpy(np.ascontiguousarray(o, np.float32))).numpy().astype(np.float64)


def worktree_of(folder):
    s = str(Path(folder).absolute())                                         # not resolve(): logs/p2 is a symlink
    need("/logs/" in s, f"{folder}: expected a study folder under <worktree>/logs/...", Refuse)
    return Path(s.split("/logs/")[0])


def t29_policies(folder):
    """tag -> (path, sha256 checked); problems for unexpected file names."""
    folder, root, got, prob = Path(folder), worktree_of(folder), {}, []
    for tag in (t for p in PAIRS for t in p):
        j = folder / "train" / f"{tag}.json"
        need(j.is_file(), f"T29: no {j}", Refuse)
        t = json.loads(j.read_text())
        p = Path(t["policy"]) if Path(t["policy"]).is_absolute() else root / t["policy"]
        allowed(p, tag)
        need(p.is_file() and sha(p) == t["policy_sha256"], f"T29 {tag}: {p} missing or not its recorded sha256", Refuse)
        if p.name != FINAL:
            prob.append(f"T29 {tag}: {p.name} is not the 300-update final {FINAL}")
        got[tag] = p
    return got, prob


def walk(x, path=""):
    """(key path, value) of every key in a JSON object."""
    if isinstance(x, dict):
        for k, v in x.items():
            yield f"{path}/{k}", v
            yield from walk(v, f"{path}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from walk(v, f"{path}[{i}]")


def bank_check(binfo, t29):
    """Pins of the bank sha256 and q, and (with t29) every startup_resets_sha256 / startup_reset_share in T29's JSON
    records and in the 12 trainings' run_args.json against the bank. -> (record, problems)."""
    prob, sha_rec, q_rec, files = [], [], [], []
    if not binfo["sha256"].startswith(PINS["bank"]):
        prob.append(f"bank sha256 {binfo['sha256'][:12]} is not the pinned {PINS['bank']}")
    if binfo["q"] is None or abs(float(binfo["q"]) - PINS["q"]) > Q_TOL:
        prob.append(f"bank startup_reset_share q {binfo['q']} is not the pinned {PINS['q']} (+- {Q_TOL})")
    if t29 is None:
        return dict(pins=dict(PINS), t29="not checked (needs --t29)"), prob
    t29, root = Path(t29), worktree_of(t29)
    files = [p for p in sorted(t29.rglob("*.json")) if p.stat().st_size < JSON_CAP]
    for tag in (t for p in PAIRS for t in p):
        tj = t29 / "train" / f"{tag}.json"
        rd = json.loads(tj.read_text()).get("run_dir") if tj.is_file() else None
        ra = None if rd is None else (Path(rd) if Path(rd).is_absolute() else root / rd) / "run_args.json"
        if ra is None or not ra.is_file():
            prob.append(f"T29 {tag}: no run_args.json ({ra})")
        else:
            files.append(Path(allowed(ra, tag)))
    for p in dict.fromkeys(files):
        try:
            j = json.loads(p.read_text(errors="replace"))
        except ValueError:
            continue
        for k, v in walk(j):
            if k.endswith("/startup_resets_sha256"):
                sha_rec.append((str(p), k, v))
            elif k.endswith("/startup_reset_share"):
                q_rec.append((str(p), k, v))
    bad_sha = [r for r in sha_rec if r[2] != binfo["sha256"]]
    bad_q = [r for r in q_rec if not isinstance(r[2], (int, float)) or binfo["q"] is None or abs(r[2] - float(binfo["q"])) > 1e-12]
    prob += ["T29 records name no startup_resets_sha256"] * (not sha_rec) + ["T29 records name no startup_reset_share"] * (not q_rec)
    prob += [f"T29 record {p} {k} = {v}, not the bank's {binfo['sha256'][:12]}" for p, k, v in bad_sha]
    prob += [f"T29 record {p} {k} = {v}, not the bank's q {binfo['q']}" for p, k, v in bad_q]
    return dict(pins=dict(PINS), json_files=len(files), sha_records=len(sha_rec), q_records=len(q_rec),
                sha_mismatch=bad_sha, q_mismatch=bad_q, q_values=sorted({r[2] for r in q_rec if isinstance(r[2], (int, float))})), prob


def replay(start_lane, pols, start_path, activation, problems):
    """R4 on the START group's kept episodes (their recorded policy observations, steps 1..500)."""
    eps = start_lane.get("eps") or []
    if not eps:
        return dict(infeasible="no START episode")
    if any(getattr(e, "obs", None) is None for e in eps):
        return dict(infeasible="START recordings have no policy_observation")
    clip = start_lane["spec"].get("clip")
    obs = [e.obs[:min(e.L, MAX_STEP)] for e in eps]
    O = np.concatenate(obs)
    a0 = load_actor(start_path, clip, activation)(O)
    rec = np.concatenate([e.obs_raw_act for e in eps])
    err = float(np.abs(a0 - rec).max())
    if not err <= ACTION_TOL:
        problems.append(f"R4: START does not reproduce its recorded actions (max |error| {err:.2e} > {ACTION_TOL})")
        return dict(infeasible=f"START action error {err:.2e}", start_action_err=err)
    A = {tag: load_actor(p, clip, activation)(O) for tag, p in pols.items()}
    cut = np.cumsum([0] + [len(o) for o in obs])
    u_rows = start_lane.get("u_rows")
    uu = np.concatenate(u_rows) if u_rows else None
    steps = np.concatenate([np.arange(1, len(o) + 1) for o in obs])
    out = dict(start_action_err=err, n_episodes=len(eps), n_rows=int(len(O)), pairs={})
    nrm = lambda x: np.linalg.norm(x, axis=1)
    for on, off in PAIRS:
        vals = dict(on_minus_off=nrm(A[on] - A[off]), on_vs_start=nrm(A[on] - a0), off_vs_start=nrm(A[off] - a0),
                    on_mag=nrm(A[on]), off_mag=nrm(A[off]), start_mag=nrm(a0))
        vals["off_minus_on_drift"] = vals["off_vs_start"] - vals["on_vs_start"]
        T = Tab()
        for i in range(len(eps)):
            for k, v in vals.items():
                T.add(k, v[cut[i]:cut[i + 1]])
        prof = {k: [float(v[steps == s].mean()) for s in range(1, CL_STEPS + 1)] for k, v in vals.items()
                if k in ("on_minus_off", "off_minus_on_drift")}
        sp = None
        if uu is not None and len(uu) == len(O):
            sp = {seg: spearman(vals["on_minus_off"][m], uu[m])
                  for seg, m in (("early", steps <= 50), ("later", steps > 50))}
        out["pairs"][f"{on}/{off}"] = dict(stats=describe(T), profile_1_50=prof, spearman_on_minus_off_vs_u_H24=sp)
    return out


# ----------------------------------------------------------------------------- blocks, text, main

def lane_json(x):
    L = np.array(x["L"])
    r = dict(spec=x["spec"], files=x["files"], n_episodes=x["n_episodes"], infeasible=x["infeasible"],
             falls_by_step=falls_by_step(x["L"], x["kind"]) if x["L"] else None)
    if "phys" not in x:
        return r
    m = L >= SURV_MIN
    r["phys"] = dict(all=describe(x["phys"]), survivors=describe(x["phys"], m),
                     profile_1_50={q: x["phys"].profile(q) for q in PHYS}, profile_1_50_counts=x["phys"].prof_counts())
    r["model"] = {k: dict(startup=describe(v["startup"]), startup_survivors=describe(v["startup"], m),
                          profile_1_50={q: v["startup"].profile(q) for q in MOD}, profile_1_50_counts=v["startup"].prof_counts(),
                          std32=describe(v["std32"], diff=None), startup_on_std_rows=describe(v["startup_on_std_rows"], diff=None),
                          nonfinite_valid_rows=v["nonfinite"])
                  for k, v in x["model"].items()}
    r["closed_loop"] = {}
    fell = (np.array(x["kind"]) == "fall") & (L <= CL_STEPS)
    for k, (T, Tc, Tm, _, bad) in x["closed"].items():
        fc = Tm.prof_counts()["first_stop"]
        r["closed_loop"][k] = dict(
            stop_rule="envs/go2_flat.py:130 torch.sigmoid(logit).round().bool() on the driving head (stop iff p > 0.5)",
            per_step=describe(T, diff=None), per_copy=describe(Tc, diff=None),
            counts=dict(all=counts(Tc), phys_fell_le50=counts(Tc, fell), phys_lived_gt100=counts(Tc, L > SURV_MIN)),
            phys_fell_le50=describe(Tc, fell, diff=None), phys_lived_gt100=describe(Tc, L > SURV_MIN, diff=None),
            per_step_phys_fell_le50=describe(T, fell, diff=None),
            profile_1_50={q: T.profile(q) for q in ("imag_tilt", "tilt_gap", "u_cl", "p_stop_cl")},
            profile_1_50_counts=T.prof_counts(),
            masked=dict(note="per copy, steps after its first predicted stop dropped (stop step kept); rows = copy-steps",
                        per_step=describe(Tm, diff=None), profile_1_50={q: Tm.profile(q) for q in Tm.P},
                        profile_1_50_counts=Tm.prof_counts(), first_stop_step_counts=[int(v) for v in fc["sum"]],
                        copies=int(fc["n"][0]), copies_no_stop50=int(fc["n"][0] - sum(fc["sum"]))),
            nonfinite_copy_steps=bad)
    r["prefall"] = {k: {kk: {q: dict(summary=prefall_summary(d["pairs"]), **d) for q, d in v.items()} for kk, v in pf.items()}
                    for k, pf in x.get("prefall", {}).items()}
    return r


def prefall_pool(res):
    """Pre-fall pairs pooled per friction, arm and model over the lanes."""
    out = {}
    for x in res.values():
        sp = x["spec"]
        for mname, pf in x.get("prefall", {}).items():
            for k, v in pf.items():
                for q, d in v.items():
                    g = out.setdefault(f"x{sp['friction']}", {}).setdefault(sp["arm"], {}).setdefault(mname, {}).setdefault(k, {})
                    g.setdefault(q, []).extend(d["pairs"])
    return {f: {a: {m: {k: {q: prefall_summary(p) for q, p in v.items()} for k, v in mk.items()} for m, mk in am.items()}
                for a, am in fa.items()} for f, fa in out.items()}


def own(arm):
    return "H24" if arm in ("F", "START") else "M"


def blocks(res, lanes):
    """Per block and friction: D = OFF - ON (two-sample) of the early means and of the closed-loop shares."""
    by = {(l["block"], l["arm"], l["friction"]): l["name"] for l in lanes}
    out = {}
    for f in opt.FRICTIONS:
        per = {}
        for b in (1, 2, 3):
            on, off = res.get(by.get((b, "ON", f))), res.get(by.get((b, "OFF", f)))
            if not on or not off or "phys" not in on or "phys" not in off:
                per[str(b)] = dict(insufficient="a lane has no episode")
                continue
            r = dict(phys={q: two_sample(off["phys"], on["phys"], q, "early") for q in PHYS},
                     falls={k: dict(off=falls_by_step(off["L"], off["kind"])[k], on=falls_by_step(on["L"], on["kind"])[k])
                            for k in ("1-25", "26-50", "51-100")})
            r["model_early"] = {m: {q: two_sample(off["model"][m]["startup"], on["model"][m]["startup"], q, "early")
                                    for q in ("ae", "u", "p_stop", "nrmse")} for m in ("M", "H24")}
            r["closed_loop"] = {}
            for m in ("M", "H24"):
                if m in off["closed"] and m in on["closed"]:
                    (To, Tco), (Tn, Tcn) = off["closed"][m][:2], on["closed"][m][:2]
                    r["closed_loop"][m] = dict(**{q: two_sample(Tco, Tcn, q, "all") for q in ("stop50", "cum_stop50", "imag_max_tilt_ge20")},
                                               u_cl=two_sample(To, Tn, "u_cl", "early"), tilt_gap=two_sample(To, Tn, "tilt_gap", "early"))
            per[str(b)] = r
        out[str(f)] = per
    return out


def text(r):
    f = lambda v, d=2: "n/a" if v is None else f"{v:+.{d}f}"
    g = lambda v, d=3: "n/a" if v is None else f"{v:.{d}f}"
    c = lambda x, d=2: f"{f(x.get('D', x.get('d')), d)} [{f(x['ci'][0], d)}, {f(x['ci'][1], d)}]"
    L = ["T38 spawn mechanism (EXPLORATORY / DESCRIPTIVE; no rule, no label). Steps after spawn (0.02 s); EARLY = 1-50, "
         "LATER = 51-500. D = OFF - ON per block, 95 % episode bootstrap. Own model: M_1,k for ON / OFF, H24 for F / START.",
         f"gates: teacher-forced vs t31 roll {'passed' if r['gates']['tf'] else 'NOT RUN'}; closed loop vs t31 roll "
         f"{'passed' if r['gates']['closed'] else 'NOT RUN'}; bank {r['bank']['sha256'][:12]} ({r['bank']['n']} reset states, "
         f"q {r['bank'].get('q')}, named in T29 records: {r['bank'].get('in_t29_records')})",
         "bank check: " + (r["bank"]["check"]["t29"] if "t29" in r["bank"]["check"] else
                           f"{r['bank']['check']['sha_records']} sha256 / {r['bank']['check']['q_records']} q records in "
                           f"{r['bank']['check']['json_files']} T29 JSON files, {len(r['bank']['check']['sha_mismatch'])} / "
                           f"{len(r['bank']['check']['q_mismatch'])} mismatches, q values {r['bank']['check']['q_values']}"),
         "######## R1-R3: T32 PILOT PHYSICS (pilot policies U / OFF / F and START, recorded physics traces; not T29's policies)"]
    k_n = lambda d: f"{d['k']:.0f}/{d['n']}"
    for fr in [str(x) for x in opt.FRICTIONS] + ["START"]:
        names = sorted(n for n, x in r["lanes"].items() if (x["spec"]["arm"] == "START") == (fr == "START")
                       and (fr == "START" or str(x["spec"]["friction"]) == fr))
        if not names:
            continue
        L.append(f"== {'x' + fr if fr != 'START' else 'START (T28 nominal recordings, model H24 only)'}")
        L.append("  lane | episodes | falls 1-25 / 26-50 / 51-100 / 101-500 | tilt early / later | |w_xy| early / later | "
                 "|da| early / later | own model |tilt err| early / later | u early / later | p_stop early | closed loop "
                 "(copies; untruncated): stop by 50 | max tilt >= 20 (through first stop) | episodes: phys fall <= 50")
        for n in names:
            x = r["lanes"][n]
            if "phys" not in x:
                L.append(f"  {n}: no episodes")
                continue
            fb, p = x["falls_by_step"], x["phys"]["all"]
            m = x["model"][own(x["spec"]["arm"])]["startup"]
            el = lambda d, q: f"{g(d[q]['mean']['early'], 2)} / {g(d[q]['mean']['later'], 2)}"
            cl = x["closed_loop"].get(own(x["spec"]["arm"]))
            cc = cl["counts"]["all"] if cl else None
            cls = "infeasible" if not cl else (f"{k_n(cc['stop50'])} | {k_n(cc['imag_max_tilt_ge20'])} "
                                              f"({k_n(cc['imag_max_tilt_ge20_through_stop'])}) | {k_n(cc['phys_fall_le50'])}")
            L.append(f"  {n:13s} | {x['n_episodes']} | {fb['1-25']['falls']} / {fb['26-50']['falls']} / {fb['51-100']['falls']} / "
                     f"{fb['101-500']['falls']} | {el(p, 'tilt')} | {el(p, 'wxy')} | {el(p, 'dact')} | {el(m, 'ae')} | "
                     f"{el(m, 'u')} | {g(m['p_stop']['mean']['early'])} | {cls}")
        if fr == "START":
            continue
        for b, x in r["blocks"][fr].items():
            if "insufficient" in x:
                L.append(f"  block {b}: {x['insufficient']}")
                continue
            L.append(f"  block {b} D early (OFF - ON): tilt {c(x['phys']['tilt'])}, |w_xy| {c(x['phys']['wxy'], 3)}, |a| "
                     f"{c(x['phys']['act'])}, |da| {c(x['phys']['dact'])}; M |tilt err| {c(x['model_early']['M']['ae'])}, M u "
                     f"{c(x['model_early']['M']['u'], 3)}, H24 u {c(x['model_early']['H24']['u'], 3)}")
            cl = x["closed_loop"].get("M")
            if cl:
                L.append(f"    closed loop under M: stop50 {c(cl['stop50'])}, max tilt >= 20 {c(cl['imag_max_tilt_ge20'])}, "
                         f"u_cl {c(cl['u_cl'], 3)}, tilt gap {c(cl['tilt_gap'])}")
        for arm, am in sorted(r["prefall"].get("x" + fr, {}).items()):
            mm = am.get(own(arm), {})
            if not any(v["u"]["n"] for v in mm.values()):
                L.append(f"  pre-fall {arm} own model: no fall with an age-matched control")
                continue
            for k, v in mm.items():
                q = lambda m: (lambda x: f"{m} {g(x.get('fall_mean'))} vs {g(x.get('control_mean'))}" if x["n"] else f"{m} n/a")(v[m])
                L.append(f"  pre-fall {arm} own model, {k} step(s) before the fall: {v['u']['n']} falls with controls | "
                         + " | ".join(q(m) for m in ("u", "ae", "e", "nrmse", "p_stop", "tilt_gap_cl") if m in v)
                         + f" (fall vs age-matched survivors; falls above control: u {v['u'].get('n_fall_above_control')})")
    L.append("######## R3: start-state distribution (distribution difference from the bank's startup examples, not missing "
             "coverage: the fitter trains on first transitions)")
    for k, cv in r["coverage"].items():
        if "insufficient" in cv:
            L.append(f"R3 {k}: {cv['insufficient']}")
            continue
        L.append(f"R3 {k}: {cv['n_physics']} physics vs {cv['n_bank']} bank; NN p50 / p95 {cv['nn_physics']['p50']:.2f} / "
                 f"{cv['nn_physics']['p95']:.2f} (bank LOO {cv['nn_bank_loo']['p50']:.2f} / {cv['nn_bank_loo']['p95']:.2f}); "
                 f"share above bank LOO p99 {cv['share_nn_above_bank_p99']:.3f}; any dim outside bank range "
                 f"{cv['share_any_dim_outside']:.3f}; top SMD " + ", ".join(f"{a} {v:+.2f}" for a, v in cv["top_smd"].items()))
    R4 = r["replay"]
    L.append("######## R4: T29 OPEN-LOOP REPLAY (T29 actors on START's observations; NOT what they experienced; separate from R1-R3)")
    if "infeasible" in R4:
        L.append(f"R4: {R4['infeasible']}")
    else:
        L.append(f"R4 (START's nominal observations, {R4['n_episodes']} episodes, START action error {R4['start_action_err']:.1e}): "
                 "pair | |ON - OFF| early / later (early - later) | |OFF - START| - |ON - START| early / later | Spearman with H24 u "
                 "early / later")
        for k, x in R4["pairs"].items():
            s = x["stats"]
            sp = x["spearman_on_minus_off_vs_u_H24"] or {}
            L.append(f"  {k} | {g(s['on_minus_off']['mean']['early'])} / {g(s['on_minus_off']['mean']['later'])} "
                     f"({c(s['on_minus_off']['early_minus_later'], 3)}) | {f(s['off_minus_on_drift']['mean']['early'], 3)} / "
                     f"{f(s['off_minus_on_drift']['mean']['later'], 3)} | {f(sp.get('early'))} / {f(sp.get('later'))}")
    L += [f"PROBLEM: {p}" for p in r["problems"]]
    return "\n".join(L) + "\n"


def precheck(paths, keys):
    for p in paths:
        with np.load(p, allow_pickle=False) as z:
            miss = [k for k in keys if k not in z.files]
        need(not miss, f"{p} lacks {miss}", Refuse)


def main(argv=None):
    global opt
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument("--manifest", required=True, help="T32 round-1 lanes_r1.json")
    pa.add_argument("--out", required=True, help="new folder")
    pa.add_argument("--bank", required=True, help="T16 prepare/data/reset_states.npz")
    pa.add_argument("--t16-data", default=None, help="folder of manifest.json, startup.json, segments/ (default: the bank's)")
    pa.add_argument("--t28", default=None, help="T28 study folder (record/r1..r3/nominal.npz): START group and R4")
    pa.add_argument("--t29", default=None, help="T29 study folder (train/<tag>.json): R4")
    pa.add_argument("--start", default=None, help="START policy_4298.pt: R4")
    pa.add_argument("--t32-dir", default="/workspace/approvals/t32_optimism", help="folder of the frozen t32_optimism.py")
    pa.add_argument("--t31", default="/workspace/approvals/t31_rekap.py", help="the pinned t31_rekap.py")
    pa.add_argument("--code", default="scripts/reinforcement_learning/model_based", help="library folder (as T31)")
    pa.add_argument("--policy-activation", default="elu")
    a = pa.parse_args(argv)
    t0 = time.time()
    try:
        out = Path(a.out)
        need(not out.exists(), f"{out} exists")
        need(sha(tc.__file__) == TC_SHA, f"{tc.__file__} is not go2_t33_causal_ranking.py at d47814f ({TC_SHA[:12]})")
        need(sha(t33.__file__) == tc.T33_SHA, f"{t33.__file__} is not the registered go2_t33_mechanism.py")
        opt = t33.load_opt(a.t32_dir)
        try:
            t31 = opt.load_t31(a.t31)
            need(Path(a.manifest).is_file(), f"no manifest {a.manifest}")
            lanes, norm = opt.bind(json.loads(Path(a.manifest).read_text()))
        except opt.Refuse as e:
            raise Refuse(str(e))
        except ValueError as e:
            raise Refuse(f"not JSON: {e}")
        h24 = t33.check_design(lanes, norm)
        bank_p = Path(allowed(a.bank, "bank"))
        need(bank_p.is_file(), f"no bank {bank_p}")
        with np.load(bank_p) as z:
            need({"state", "previous_action"} <= set(z.files), f"{bank_p} has no state / previous_action")
            bank = np.column_stack([z["state"].astype(np.float64), z["previous_action"].astype(np.float64)])
        t16 = Path(allowed(a.t16_data or bank_p.parent, "t16 data"))
        q = json.loads((t16 / "manifest.json").read_text()).get("startup_reset_share") if (t16 / "manifest.json").is_file() else None
        binfo = dict(path=str(bank_p), sha256=sha(bank_p), n=int(len(bank)), q=q, t16_data=str(t16),
                     torque_block_zero=bool(np.all(bank[:, TORQUE] == 0)) if len(bank) else None)
        specs = [dict(name=l["name"], arm=l["arm"], block=l["block"], friction=l["friction"],
                      recordings=l["recordings"], models=dict(M=l["model"], H24=h24)) for l in lanes]
        pols, pol_problems = {}, []
        if a.t28:
            rec = [Path(allowed(a.t28, "t28")) / "record" / f"r{b}" / "nominal.npz" for b in (1, 2, 3)]
            need(all(p.is_file() for p in rec), f"T28: missing {[str(p) for p in rec if not p.is_file()]}")
            specs.append(dict(name="START@1.0", arm="START", block=0, friction=1.0, recorder_prefix=PINS["start"], keep_obs=True,
                              recordings=[dict(path=str(p), sha256=sha(p)) for p in rec], models=dict(H24=h24)))
        if a.t29 and a.start and a.t28:
            need(Path(allowed(a.start, "start")).is_file() and sha(a.start).startswith(PINS["start"]),
                 f"START {a.start} missing or not {PINS['start']}")
            pols, pol_problems = t29_policies(allowed(a.t29, "t29"))
            binfo["in_t29_records"] = any(binfo["sha256"] in p.read_text(errors="replace")
                                          for p in sorted(Path(a.t29).rglob("*.json")) if p.stat().st_size < JSON_CAP)
        precheck([r["path"] for s in specs for r in s["recordings"]], NEED_KEYS)
        for s in specs:
            for r in s["recordings"] if s.get("recorder_prefix") else ():
                with np.load(r["path"], allow_pickle=False) as z:
                    ck = str(json.loads(str(z["metadata"])).get("checkpoint_sha256") or "")
                need(ck.startswith(s["recorder_prefix"]), f"{r['path']} was not recorded by START ({s['recorder_prefix']})")
        print(f"T38: {len(lanes)} lanes bound; H24 {h24['sha256'][:12]}; bank {binfo['sha256'][:12]} ({binfo['n']} reset states); "
              f"START group {'yes' if a.t28 else 'no'}; R4 {'yes' if pols else 'no'}", flush=True)
        L, models, problems = opt.lib(a.code), {}, list(pol_problems)
        binfo["check"], bprob = bank_check(binfo, allowed(a.t29, "t29") if a.t29 else None)
        problems += bprob
        state = dict(t31=t31, tf=False, cl=False)

        def model(ref):
            if ref["sha256"] not in models:
                sd, H, nm, _ = L.rp.load_model(ref["path"], norm["path"], "cpu")
                models[ref["sha256"]] = (sd, nm)
            return models[ref["sha256"]]
        res = {s["name"]: run_lane(s, L, model, a.policy_activation, state, problems) for s in specs}
        need(state["tf"] and state["cl"], "no episode long enough for the gates", Gate)
        for x in res.values():
            problems += [f"closed loop infeasible: {s}" for s in x["infeasible"]]
        nm = DIMS + [f"prev_a_{i}" for i in range(12)]
        nm1 = DIMS + [f"a1_{i}" for i in range(12)]
        ln = next(iter(models.values()))[1]                                 # the normalizer as the models load it
        scale = np.r_[np.asarray(ln["state_std"], np.float64), np.asarray(ln["action_std"], np.float64)]
        b1, why = bank_step1(t16)
        if why:
            problems.append(f"R3 step 1: {why}")
        cov = {}
        for key, sel in (("x1.0", lambda x: x["spec"]["arm"] != "START" and x["spec"]["friction"] == 1.0),
                         ("x0.30", lambda x: x["spec"]["arm"] != "START" and x["spec"]["friction"] == 0.3),
                         ("START", lambda x: x["spec"]["arm"] == "START")):
            xs = [x for x in res.values() if sel(x) and x["n_episodes"]]
            if not xs:
                continue
            cov[f"spawn {key}"] = coverage(np.vstack([x["spawn"] for x in xs]), bank, scale, nm)
            if b1 is not None:
                cov[f"step1 {key}"] = coverage(np.vstack([x["step1"] for x in xs]), b1, scale, nm1)
        R4 = dict(infeasible="not run (needs --t28, --t29 and --start)")
        if pols and "START@1.0" in res:
            R4 = replay(res["START@1.0"], pols, a.start, a.policy_activation, problems)
        r = dict(label="EXPLORATORY / DESCRIPTIVE: no rule, no label", tool_sha256=sha(__file__), t33_causal_sha256=TC_SHA,
                 t33_sha256=tc.T33_SHA, t32_optimism_sha256=t33.OPT_SHA, t31_sha256=opt.T31_SHA, manifest=a.manifest,
                 manifest_sha256=sha(a.manifest), norm=norm, h24=h24, bank=binfo,
                 gates=dict(tf=state["tf"], closed=state["cl"], tol=GATE_TOL),
                 t29_policies={k: dict(path=str(p), sha256=sha(p)) for k, p in pols.items()},
                 lanes={n: lane_json(x) for n, x in res.items()}, blocks=blocks(res, lanes), prefall=prefall_pool(res),
                 coverage=cov, coverage_note="R3 is a distribution difference from the bank's startup examples, not missing "
                 "coverage: the fitter trains on first transitions (startup windows, go2_startup_prepare.py:19)",
                 replay=R4, replay_note="R4: T29 actors open loop on START's observations; NOT what they experienced; "
                 "separate from the T32 physics evidence (R1-R3)", problems=problems, wall_s=time.time() - t0)
        out.mkdir(parents=True)
        (out / "t38.json").write_text(json.dumps(r, indent=1, default=float))
        t = text(r)
        (out / "t38.txt").write_text(t)
        print(t, end="")
    except Refuse as e:
        print(f"T38: REFUSED: {e}")
        return 2
    except Gate as e:
        print(f"T38: GATE: {e}")
        return 3
    except Exception as e:                                                    # library errors have their own classes
        print(f"T38: FAIL: {type(e).__name__}: {e}")
        return 1
    print(f"T38: {'PROBLEMS (' + str(len(r['problems'])) + ')' if r['problems'] else 'OK'} ({time.time() - t0:.0f} s)")
    return 1 if r["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
