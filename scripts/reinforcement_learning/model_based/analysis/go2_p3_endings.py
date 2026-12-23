#!/usr/bin/env python3
"""P3: the same event, two endings. A robot tips to 20 degrees; in the recording it then falls or recovers. What does the model do from
the same row? CPU, read only; writes only --out (a new folder). DESCRIPTIVE. Every rule below was written on 23 Dec 2026, before any
number of this tool existed on real data (three walker groups, Tips, Healed without the stop output and Kept: added the same evening,
also before any real number). go2_signal_tests.py is imported unchanged (pinned).

GROUPS  by the sha256 of the policy that made the recording (table WALKERS):
          known, simulator only          the s2 line; H24 was trained on other recordings of it
          unknown, simulator only        walkers 7101 and 7102, trained in one night on the laptop. Their hashes come from the report of
                                         that night (--restore) and are compared with the walker file and with every recording
          unknown, trained in the model  START (c9602925006d), UR6001, UR6003
EVENT   the first row with tilt >= 20 deg after 50 rows below 20 deg. Every event of every finished episode counts, not only the first.
        It ends when the tilt has again been below 20 deg for 50 rows (RECOVERY; the next event can begin only then) or when the episode
        ends in a fall first (FALL). If the recording stops the episode by time-out before one of them: UNRESOLVED, counted, not scored.
        FIRST 50 STEPS: a fall within 50 steps after a reset has no 50 calm rows before it. P3 cannot test it; it is only counted.
START   the event row is the last recorded row the model sees (32 rows of history). Then 50 steps (1 s) in the model, twice:
          alone      the recording's own policy acts on the imagined state (first action and command: the recorded ones of the start)
          recorded   the recorded actions, only as long as they exist: for a fall, up to the row of the real fall
MODELS  H24 (main) and the three Mixed models of T28 (after their stop retraining, the files PPO used). Every recording is held out of
        all four (T23's and T28's own records are checked). 7101 and 7102 are scored with H24 only.
POLICY  the one that made the recording, bound by the sha256 in the recording's metadata. No hash, another file or a policy that does
        not repeat the recorded actions: the recording is left out of "alone" (and of goal 2) and is listed as a problem.
WALKING one start in the middle of each time-out episode, if the tilt is below 20 deg for 50 rows on both sides.
FIRST CHECK, on the recordings alone, each floor and group: under 90 % of the real falls (after the first 50 steps) or over 10 % of the
        real recoveries reach 45 deg: a WARNING with the counts stands at the top of the text. The counts are printed in any case.

GOAL 1  measures, for each group and each floor alone. An event counts with the share of the model's 5 copies:
          Tips        the imagined body reaches 45 deg at some step. The stop output is ignored
          Healed      a real fall, but the imagined tilt is under 20 deg at the last step. The stop output is ignored
          between     neither of these two. (A copy can be in both: it tips and comes back.)
          Stop only   the stop output passed 0.5 at some step (imagination's own rule), but the body never reaches 45 deg
          Stops       the stop output passed 0.5. In walking and in recoveries, apart, these are the FALSE STOPS
          Tips on a recovery is a WRONG RECOVERY
          Tilt error (deg) and rotation error (rad/s, RMS of the 3 axes), recorded actions, mean over the copies of the absolute error: for
          a fall 10 steps before it and at it; for a recovery and for walking at steps 40 and 50
        Main rows: falls that end inside the 50 steps, so that model and recording have the same time. Slower falls stand beside them.
        Reading, x0.30 only, "alone", H24, ONLY the group "unknown, simulator only":
          BLIND          healed >= 50 % and the lower 95 % bound > 25 %
          HEALS LITTLE   healed < 25 %
          NOT DECIDED    otherwise, or fewer than 20 episodes with such a fall
        Normal ground is a DESCRIPTION ONLY.
KEPT    share of the real tipping that the model still shows 10 rows before a fall, after 8 and after 40 own steps with the recorded
        actions: 1 + mean(forecast tilt - real tilt) / mean(real tilt change over these steps). Falls with >= 82 recorded rows, any start.
        The recorded context begins 82 rows before the end of the fall. Same definition and numbers as go2_copy_falls.py a1 (a test
        compares them). No stop = the stop output stays below 0.5 in the last 11 of 50 own steps. Errors after 8 own steps beside it.
        Reading (unknown walker or abuse), H24, after 8 own steps, 7101 and 7102 and both floors together, point value:
          under 0.65                     LOSES UNKNOWN WALKERS
          0.80 or more                   CARRIES OVER, LOSS BELONGS TO WALKERS TRAINED IN THE MODEL
          between, or under 20 falls     NOT DECIDED
          one floor under 0.65 and the other 0.80 or more   NOT DECIDED (point value of each floor, whatever its number of falls)
        Speed and tilt before the fall: mean over the rows 2 s to 1 s before it, median over the falls.
GOAL 2  does uncertainty separate the two endings better than motion? Falls (all) against recoveries, each floor alone, "alone" arm.
          uncertainty  PPO's disagreement, mean over the 50 steps and 5 copies. High = fall (fixed direction)
          motion       the better of the single cues and their logistic mix, chosen and fitted on other episodes (5 folds, inner folds for
                       the choice). Cues at the event row: tilt, its change over 4 rows, rotation, joint speed, T15's and T10's cue, command
                       size. Cues in imagination: largest tilt, rotation, joint speed and stop output of the 50 steps
        Two gains in AUROC over motion: "alone" (uncertainty instead of motion, main) and "added" (logistic fit of motion and uncertainty).
          no gain      the upper 95 % bound is below 0.05 (also if the lower one is above 0: too small to matter)
          gain         the lower bound is above 0
          not decided  otherwise, or fewer than 20 episodes with a fall or with a recovery
        Printed without a verdict: falls found at 10 % false alarms ON RECOVERIES (limit from the other folds), the share of WALKING starts
        that this limit alarms on, and the gain when only pairs from the same recording are compared (another walker cannot explain that).
        The same again inside each walker group. The floor's own line (all groups together) stays the main one.
UNKNOWN WALKER, description, no verdict: on the walking starts of one floor, does uncertainty (high = unknown) or motion (chosen on other
        episodes, as in goal 2) tell the known walkers from an unknown group? AUROC. The normal floor has no recording of a known walker.
INTERVALS 95 %, 2,000 resamples of whole episodes.
P3 SAYS NOTHING ABOUT AVERAGING (some robots fall and some recover from one state): that needs many runs from one saved state.

TWO MACHINES. The recordings of 7101 and 7102 are on the laptop, the others on the workstation. Each run writes its rows (rows.npz: one row
per start and per fall, no recorded states) and reads what it has. --merge puts rows files together and scores them again. All rows must come from this same
file, the same H24 and different recordings.
RESTORE RECORDINGS (--restore): only restore_*/x0.30_*/trace.npz and x1.0_*/trace.npz, the recordings made BEFORE the repeats of that test;
the repeats are never saved as recordings. Same recorder and storage files (hashes checked), same columns, order and 0.02 s step as the
other recordings, no pushes, noise on the policy's observation; 13 more columns (sim_*) are not read. So nothing is converted.

OPEN POINTS (simplest reading taken)
  a. "Healed" and "Tips" are read apart, "between" is printed, so that "healed" is not simply "did not tip". b. The orders do not say when a
  recovery is complete: the event's own rule, 50 rows below 20 deg, is used for it. c. They do not say what to do with falls slower than 50
  steps: not in the main rows, printed beside them with the same reading. d. HEALS LITTLE and the reading of Kept have no interval in the
  orders; they use the point value. e. Which uncertainty was not said: PPO's, over the whole second. Steps after an imagined stop stay in,
  for the motion cues too. f. H24 was trained on other recordings of the known walkers. g. The error 10 steps before a fall exists only if
  the event is at least 11 steps before it; the number of falls is printed. h. The orders pool 7101 and 7102 for Kept but do not name the
  floors: both floors together, each floor and each walker printed beside it. i. x0.30 is recorded with 7101 only, so BLIND / HEALS LITTLE
  rest on one walker. j. Walker and recording are the same thing for "unknown walker": a difference between two recordings of
  one walker would look the same.
KNOWN BEFORE THE RUN: the advisor had seen Kept and "walker alone" numbers of the known group (s2) and of START. The reading comes only from
7101 and 7102 and was not changed by them.

Usage (the wrapper go2_p3_endings.sh sets the paths):
  go2_p3_endings.py --tools D --out NEW --run T23RUN --fits T25FITS --nominal T24NOMINAL --t28 T28RUN      (workstation, /workspace/wt/t23)
  go2_p3_endings.py --tools D --out NEW --restore RESTORE_FOLDER --h24 WM.pt --norm NORM.npz [--check]     (laptop; --check only loads)
  go2_p3_endings.py --out NEW --merge ROWS.npz ROWS.npz
Exit: 0 done; 1 problems (written and listed) or a failure; 2 refused; 3 gate failed.
"""
import argparse, json, os, re, sys, time                                      # noqa: E401
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import go2_signal_tests as st                                                 # noqa: E402  (hides the GPU)
t33, need = st.t33, st.need

ST_SHA = "46fc1d09e46437006eb97ba8588a4cdf655f4b90a44302eba4cf31ac465b86d7"   # go2_signal_tests.py, as run
TILT, DOWN, CALM, STEPS, BACK, BEFORE = 20.0, 45.0, 50, 50, 4, 10
BLIND, BLIND_LOW, LITTLE, NO_GAIN = 0.50, 0.25, 0.25, 0.05
REAL_FALLS, REAL_RECOVERIES = 0.90, 0.10                                       # limits of the 45 deg warning, as in go2_fresh_data.py
KEEP, OWN, LAST, LOSES, CARRIES = 82, 8, 11, 0.65, 0.80                       # Kept: a1's numbers (T24's window, H8, LEAD, BAD, GOOD)
KNOWN, NEW, MOD = GROUPS = ("known, simulator only", "unknown, simulator only", "unknown, trained in the model")
WALKERS = {"6841f69c52c7": ("s2 it 50", KNOWN), "80cad978191b": ("s2 it 250", KNOWN), "0e139d2c1b7a": ("s2 it 500", KNOWN),
           "2161925aab24": ("s2 it 1000", KNOWN), "e9a49c3b7ea0": ("s2 it 2000", KNOWN), "bb9d12414f46": ("s2", KNOWN),
           "c9602925006d": ("START", MOD), "02e1f46666f4": ("UR6001", MOD), "e5c700343ccb": ("UR6003", MOD)}
H24_SHA = "7393a4f2b1d69742bb366d256c450c4541ea7496cb15df62386c9fb2a1e67d7e"  # T23's launch manifest
MIXED = {1: "dc8a107b2520", 2: "69cb919649ed", 3: "7814f63c35ce"}                                 # T28 retrain/r<b>M/run/t19u_wm.pt
RECORDER = dict(recorder_sha256="7e2a5d704c6cb54f6543b39ddffd1a0086ac52414db8d90a52e15fe1380a04dc",       # the files that made T23's and
                storage_sha256="6305c57eb23f1cd84ccfaac40b102d74317ddd92e499bea2bf92ab8cf8e877aa")        # T24's recordings
FALL, RECOVERY, WALKING = 1, 0, -1
MEASURES = ("tip", "up", "between", "only", "stop")
ERRORS = ("tilt before", "tilt end", "rotation before", "rotation end")


# ----------------------------------------------------------------------------- events

def events(tilt):
    """[(event row, first row of the 50 calm rows that end it, or None)] of one episode."""
    high, out, free = tilt >= TILT, [], CALM
    for r in np.flatnonzero(high):
        if r < free or high[r - CALM:r].any():
            continue
        end = next((e for e in range(r + 1, len(high) - CALM + 1) if not high[e:e + CALM].any()), None)
        out.append((int(r), end))
        if end is None:
            break
        free = end + CALM
    return out


def pick(eps, norm, tilt):
    """Starts (episode, first imagined row) with their kind, and the counts."""
    s, kind = [], []
    c = dict(falls=0, first_second=0, falls_with_event=0, over_at_start=0, unresolved=0, falls_below_45=0, recoveries_to_45=0)
    for i, e in enumerate(eps):
        t = tilt(st.raw(e.S, norm)[:, 6:9])
        young = e.kind == "fall" and e.fresh and e.L <= CALM
        c["falls"] += e.kind == "fall"
        c["first_second"] += young
        c["falls_below_45"] += e.kind == "fall" and not young and t[-CALM:].max() < DOWN
        for r, end in events(t):
            if end is None and e.kind != "fall":
                c["unresolved"] += 1
                continue
            c["falls_with_event"] += end is None
            c["recoveries_to_45"] += end is not None and t[r:end].max() >= DOWN
            if r + 1 >= e.L:                                                  # the event row is the fall row: nothing to imagine
                c["over_at_start"] += 1
                continue
            s.append((i, r + 1))
            kind.append(FALL if end is None else RECOVERY)
        m = e.L // 2
        if e.kind == "time_out" and m >= CALM and m + STEPS <= e.L and (t[m - CALM:m + STEPS] < TILT).all():
            s.append((i, m))
            kind.append(WALKING)
    kind = np.array(kind, int)
    c.update(used_falls=int((kind == FALL).sum()), recoveries=int((kind == RECOVERY).sum()), walking=int((kind == WALKING).sum()))
    return s, kind, {k: int(v) for k, v in c.items()}


# ----------------------------------------------------------------------------- the model from the event row

def ends(X, LG, k, norm, tilt):
    """Share of the copies per measure of goal 1, over the first k[n] steps."""
    t, seen = tilt(st.raw(X, norm)[..., 6:9]), np.arange(LG.shape[2]) < k[:, None, None]
    stop, tip = ((LG > 0) & seen).any(2), ((t >= DOWN) & seen).any(2)         # logit > 0 is a stop probability > 0.5
    up = t[np.arange(len(k)), :, k - 1] < TILT
    return {n: v.mean(1) for n, v in dict(tip=tip, up=up, between=~tip & ~up, only=stop & ~tip, stop=stop).items()}


def off(X, truth, norm, tilt):
    """X [n, copies, 45] against the recorded rows [n, 45]: signed tilt error (deg) and rotation error (rad/s, RMS of 3 axes) per copy."""
    p, r = st.raw(X, norm), st.raw(truth, norm)[:, None]
    return tilt(p[..., 6:9]) - tilt(r[..., 6:9]), np.sqrt(((p[..., 3:6] - r[..., 3:6]) ** 2).mean(-1))


def errors(X, eps, s, k, norm, tilt):
    """ERRORS per start: 10 steps before step k[n] and at it, mean absolute error over the copies; NaN where that step does not exist."""
    out = {}
    for name, at in (("before", k - 1 - BEFORE), ("end", k - 1)):
        ok = np.flatnonzero(at >= 0)
        v = np.full((2, len(k)), np.nan)
        if len(ok):
            a, b = off(X[ok, :, at[ok]], np.stack([eps[s[n][0]].S[s[n][1] + at[n]] for n in ok]), norm, tilt)
            v[:, ok] = np.abs(a).mean(1), b.mean(1)
        out[f"tilt {name}"], out[f"rotation {name}"] = v
    return out


def padded(eps):
    """The same episodes with 50 repeated last actions; no step after the last recorded action is ever scored."""
    return [SimpleNamespace(S=e.S, A=np.concatenate([e.A, np.repeat(e.A[-1:], STEPS, 0)]), feat=e.feat) for e in eps]


def label(r, n):
    """The columns that name a row of recording r."""
    return {k: np.full(n, getattr(r, k), object) for k in ("name", "group", "walker", "trained")}


def rows_of(r, models, L, t31, norm, state):
    """One recording: a row per start."""
    eps, tilt = r.eps, L.q.tilt_deg
    s, kind, counts = pick(eps, norm, tilt)
    if not s:
        return None, counts
    deg = lambda rows: tilt(st.raw(np.stack([eps[i].S[j] for i, j in rows]), norm)[:, 6:9])
    left = np.array([eps[i].L - j for i, j in s])                             # step of the last recorded row
    full = np.full(len(s), STEPS)
    known = np.where(kind == FALL, np.minimum(left, STEPS), STEPS)
    slow = (kind == FALL) & (left > STEPS)
    d = dict(label(r, len(s)), kind=kind, cluster=np.array([eps[i].cluster for i, _ in s], object), slow=slow, left=left,
             tilt_start=deg([(i, j - 1) for i, j in s]),
             real_up=np.array([left[n] >= STEPS and deg([(i, j + STEPS - 1)])[0] < TILT for n, (i, j) in enumerate(s)]))
    d.update({f"cue_{k}": v for k, v in st.cues_at(eps, s, norm, r.dt, tilt).items()})
    d["cue_tilt_change"] = d["tilt_start"] - deg([(i, j - 1 - BACK) for i, j in s])
    st.gate(t31, models["H24"], L, eps, s, norm, state)
    long = padded(eps)
    for m, sd in models.items():
        X, _, _, LG = st.roll(sd, L, None, long, s, STEPS)
        put = lambda arm, v: d.update({f"{m}|{arm}|{k}": x for k, x in v.items()})
        put("recorded", ends(X, LG, known, norm, tilt))
        put("error", {k: np.where(slow, np.nan, v) for k, v in errors(X, eps, s, known, norm, tilt).items()})     # slow: 50 is not the fall
        if r.act is None:
            continue
        X, U, _, LG = st.roll(sd, L, r.act, eps, s, STEPS)
        put("alone", ends(X, LG, full, norm, tilt))
        put("same time", ends(X, LG, known, norm, tilt))
        f = st.imagined(X, U, LG, eps, s, norm, tilt)
        d[f"{m}|u"] = f["u"]
        d.update({f"{m}|im_{k}": f[k] for k in ("tilt", "rotation", "joint_speed", "stop")})
    return d, counts


def kept_rows(r, models, L, norm):
    """One recording: a row per fall with >= 82 rows. T26's windows: the context starts 82 rows before the end of the fall."""
    eps, tilt = [e for e in r.eps if e.kind == "fall" and e.L >= KEEP], L.q.tilt_deg
    if not eps:
        return None
    n = len(eps)
    T = [tilt(st.raw(e.S, norm)[:, 6:9]) for e in eps]
    row = lambda back: np.stack([e.S[e.L - 1 - back] for e in eps])
    at = lambda back: np.array([t[len(t) - 1 - back] for t in T])
    past = lambda v: float(np.mean(v[max(0, len(v) - 2 * STEPS):len(v) - STEPS]))                    # 2 s to 1 s before the fall
    d = dict(label(r, n), cluster=np.array([e.cluster for e in eps], object), speed=np.array([past(e.feat[:, 3]) for e in eps]),
             tilt=np.array([past(t) for t in T]), D8=at(BEFORE) - at(BEFORE + OWN), D40=at(BEFORE) - at(STEPS))
    for m, sd in models.items():
        X, _, _, LG = st.roll(sd, L, None, eps, [(i, e.L - STEPS) for i, e in enumerate(eps)], STEPS)
        d[f"{m}|e40"] = off(X[:, :, STEPS - BEFORE - 1], row(BEFORE), norm, tilt)[0].mean(1)
        d[f"{m}|no stop"] = 1 - (LG[:, :, -LAST:] > 0).any(2).mean(1)
        heads = st.tc.make_heads(sd, L)
        for name, back in (("before", BEFORE), ("end", 0)):
            s = [(i, e.L - back - OWN) for i, e in enumerate(eps)]
            X = np.concatenate([st.tc.closed_roll(sd, heads, None, eps, s[c:c + st.CHUNK], OWN, KEEP - back - OWN)[0][:, :, -1]
                                for c in range(0, n, st.CHUNK)])
            a, b = off(X, row(back), norm, tilt)
            d[f"{m}|tilt {name}"], d[f"{m}|rotation {name}"] = np.abs(a).mean(1), b.mean(1)
            if back:
                d[f"{m}|e8"] = a.mean(1)
    return d


# ----------------------------------------------------------------------------- goal 1 and Kept

def shares(cols, cl):
    """Mean of every column with an interval from resampled episodes."""
    D, inv = t33.draw(cl, np.random.default_rng(t33.SEED))
    s = lambda x: D @ np.bincount(inv, x, D.shape[1])
    with np.errstate(invalid="ignore", divide="ignore"):
        n = s(np.ones(len(cl)))
        return {k: dict(p=float(v.mean()), ci=t33.ci(s(v.astype(np.float64)) / n)) for k, v in cols.items()}


def outcome(d, m, arm, q):
    if f"{m}|{arm}|tip" not in d:
        return None
    q = q & np.isfinite(d[f"{m}|{arm}|tip"])
    if not q.any():
        return None
    cl = d["cluster"][q]
    return dict(n=int(q.sum()), episodes=len(set(cl)), **shares({k: d[f"{m}|{arm}|{k}"][q] for k in MEASURES}, cl))


def error(d, m, q):
    """{ERRORS: mean, interval, n}, each over the starts that have it."""
    out = {}
    for k in ERRORS:
        v = d.get(f"{m}|error|{k}", np.full(len(q), np.nan))
        ok = q & np.isfinite(v)
        out[k] = dict(n=int(ok.sum()), **shares(dict(x=v[ok]), d["cluster"][ok])["x"]) if ok.any() else None
    return out


def healing(x):
    if x is None or x["episodes"] < st.MIN_POS:
        return f"NOT DECIDED (too few: {0 if x is None else x['episodes']} episodes < {st.MIN_POS})"
    p, lo = x["up"]["p"], x["up"]["ci"][0]
    return "BLIND" if p >= BLIND and lo > BLIND_LOW else "HEALS LITTLE" if p < LITTLE else "NOT DECIDED"


def goal1(d, m, floor):
    k, slow = d["kind"], d["slow"]
    kinds = {"later falls": (k == FALL) & ~slow, "slow later falls": slow, "later falls with the slow ones": k == FALL,
             "recoveries": k == RECOVERY, "walking": k == WALKING}
    out = {g: {n: dict({a: outcome(d, m, a, q & (d["trained"] == g)) for a in ("alone", "same time", "recorded")},
                       error=error(d, m, q & (d["trained"] == g))) for n, q in kinds.items()} for g in GROUPS}
    read = lambda n: healing(out[NEW][n]["alone"]) if floor == "x0.30" else "DESCRIPTION ONLY"
    return dict(groups=out, reading=read("later falls"), reading_with_slow=read("later falls with the slow ones"))


def kept(k, m, q):
    """Kept after 8 and 40 own steps, no stop, errors after 8 own steps, over the falls q."""
    q = q & np.isfinite(k[f"{m}|e8"]) if f"{m}|e8" in k else np.zeros(len(q), bool)
    n = int(q.sum())
    if not n:
        return dict(n=0)
    i, out = np.random.default_rng(0).integers(0, n, (2000, n)), dict(n=n)    # a1's draw
    for h in ("8", "40"):
        e, D = k[f"{m}|e{h}"][q], k[f"D{h}"][q]
        with np.errstate(invalid="ignore", divide="ignore"):
            out[h] = dict(c=float(1 + e.mean() / D.mean()) if D.mean() > 0 else None, ci=t33.ci(1 + e[i].mean(1) / D[i].mean(1)))
    return dict(out, **{c: float(k[f"{m}|{c}"][q].mean()) for c in ("no stop", *ERRORS)})


def kept_reading(x, floors=()):
    if x["n"] < st.MIN_POS:
        return f"NOT DECIDED (too few: {x['n']} falls < {st.MIN_POS})"
    c, by = x["8"]["c"], [f["8"]["c"] for f in floors if f["n"] and f["8"]["c"] is not None]
    if by and min(by) < LOSES and max(by) >= CARRIES:
        return "NOT DECIDED (the two floors disagree)"
    return ("NOT DECIDED" if c is None or LOSES <= c < CARRIES else "LOSES UNKNOWN WALKERS" if c < LOSES
            else "CARRIES OVER, LOSS BELONGS TO WALKERS TRAINED IN THE MODEL")


def kept_table(k, models):
    """{model: {line: kept}}; lines: every group and floor, every new walker, the group of the reading over both floors."""
    lines = {f"{g}, {f}": (k["trained"] == g) & (k["group"] == f) for g in GROUPS for f in ("x0.30", "nominal")}
    lines.update({f"walker {w}, {f}": (k["walker"] == w) & (k["group"] == f) for w, f in sorted(set(zip(k["walker"], k["group"])))})
    lines[f"{NEW}, both floors"] = k["trained"] == NEW
    return {m: {n: kept(k, m, q) for n, q in lines.items()} for m in models}


def before_fall(k):
    """Speed and tilt before the fall for each group and floor: median and quartiles over the falls."""
    out = {}
    for f in ("x0.30", "nominal"):
        for g in GROUPS:
            q = (k["trained"] == g) & (k["group"] == f)
            if q.any():
                out[f"{g}, {f}"] = dict(n=int(q.sum()), **{c: [float(v) for v in np.percentile(k[c][q], [50, 25, 75])] for c in ("speed", "tilt")})
    return out


# ----------------------------------------------------------------------------- goal 2

def auc(v, y, w=None):
    return t33.wauc(*t33.auc_prep(v), y, np.ones(len(v)) if w is None else w)


def linear(C, tr, kind):
    """Logistic fit (T33's, ridge 1) on the rows tr -> its score of every row."""
    mu, sd = C[tr].mean(0), C[tr].std(0)
    sd[sd == 0] = 1.0
    Z = (C - mu) / sd
    return Z @ t33.logit(Z[tr], (kind[tr] == FALL).astype(np.float64))[1:]


def fold_rows(kind, cl):
    """(scored rows, rows to fit on) per episode fold. Walking rows are scored, never fitted."""
    fold = t33.folds_of(cl)
    return fold, [(fold == f, (fold != f) & (kind != WALKING)) for f in np.unique(fold)]


same_scale = lambda v, te, tr: (v[te] - v[tr].mean()) / max(v[tr].std(), 1e-12)


def best_motion(cues, kind, cl):
    """Out-of-fold score of the best single cue or mix (larger = fall) and the choices."""
    (fold, parts), C, out, picks = fold_rows(kind, cl), np.column_stack(list(cues.values())), np.zeros(len(kind)), []
    for te, tr in parts:
        y, inner = kind[tr] == FALL, np.zeros(len(kind))
        for g in np.unique(fold[tr]):
            a, b = tr & (fold != g), tr & (fold == g)
            need(len(set(kind[a])) == 2, "a training fold has one ending only", ValueError)
            inner[b] = linear(C, a, kind)[b]
        cand = {n: (auc(v[tr], y), v) for n, v in cues.items()}
        cand = {n: (a, v) if a >= 0.5 else (1 - a, -v) for n, (a, v) in cand.items()}
        cand["mix"] = (auc(inner[tr], y), linear(C, tr, kind))
        picks.append(max(cand, key=lambda n: cand[n][0]))
        out[te] = same_scale(cand[picks[-1]][1], te, tr)
    return out, picks


def add(motion, u, kind, cl):
    """Out-of-fold score of motion and uncertainty together. Always both, so that "no gain" is never only a choice not to use u."""
    C, out = np.column_stack([motion, np.log(u)]), np.zeros(len(kind))
    for te, tr in fold_rows(kind, cl)[1]:
        out[te] = same_scale(linear(C, tr, kind), te, tr)
    return out


def found(v, kind, cl):
    """Falls found, recoveries and walking starts alarmed; the limit gives 10 % false alarms on the recoveries of the other folds."""
    fold, a = t33.folds_of(cl), np.zeros(len(v), bool)
    for f in np.unique(fold):
        te = fold == f
        a[te] = v[te] > st.t10.threshold(v[~te & (kind == RECOVERY)], st.FA)
    return {n: float(a[kind == k].mean()) if (kind == k).any() else None for n, k in (("falls", FALL), ("recoveries", RECOVERY), ("walking", WALKING))}


def within(v, y, rec):
    """AUROC over the pairs of the same recording."""
    x = [(auc(v[q], y[q]), y[q].sum() * (~y[q]).sum()) for q in (rec == r for r in np.unique(rec)) if y[q].any() and not y[q].all()]
    return float(sum(a * n for a, n in x) / sum(n for _, n in x)) if x else None


def verdict(ci, few):
    if few < st.MIN_POS:
        return f"not decided (too few: {few} episodes)"
    return "no gain" if ci[1] < NO_GAIN else "gain" if ci[0] > 0 else "not decided"


def motion_cues(d, m, q):
    return {k.split("|")[-1]: v[q].astype(np.float64) for k, v in d.items() if k.startswith(("cue_", f"{m}|im_"))}


def unknown(d, m):
    """Walking starts: known walkers against each unknown group. AUROC of uncertainty and of motion, their difference; medians per group."""
    if f"{m}|u" not in d:
        return dict(medians={}, groups={})
    w, u, out = (d["kind"] == WALKING) & np.isfinite(d[f"{m}|u"]), d[f"{m}|u"], dict(medians={}, groups={})
    for g in GROUPS:
        for n, k in (("walking", WALKING), ("recoveries", RECOVERY), ("falls", FALL)):
            q = (d["kind"] == k) & (d["trained"] == g) & np.isfinite(u)
            if q.any():
                out["medians"][f"{g}, {n}"] = dict(n=int(q.sum()), **{c: float(np.median(d[f"{m}|{c}"][q])) for c in ("u", "im_tilt", "im_rotation", "im_joint_speed")})
    for g in (NEW, MOD):
        q = w & np.isin(d["trained"].astype(str), (KNOWN, g))
        y, cl = d["trained"][q] == g, d["cluster"][q].astype(str)
        if not y.any() or y.all():
            out["groups"][g] = dict(insufficient="no walking of both groups on this floor")
            continue
        try:
            mo, picks = best_motion(motion_cues(d, m, q), np.where(y, FALL, RECOVERY), cl)
        except ValueError as e:
            out["groups"][g] = dict(insufficient=str(e))
            continue
        D, inv = t33.draw(cl, np.random.default_rng(t33.SEED))
        S = dict(uncertainty=u[q], motion=mo)
        B = {k: np.array([np.nan if a is None else a for a in (t33.wauc(*p, y, x[inv]) for x in D)], float) for k, p in ((k, t33.auc_prep(v)) for k, v in S.items())}
        A = {k: auc(v, y) for k, v in S.items()}
        out["groups"][g] = dict(known=int((~y).sum()), unknown=int(y.sum()), best_motion=picks, difference=A["uncertainty"] - A["motion"],
                                difference_ci=t33.ci(B["uncertainty"] - B["motion"]), auroc={k: dict(a=A[k], ci=t33.ci(B[k])) for k in S})
    return out


def goal2(d, m):
    if f"{m}|u" not in d:
        return dict(insufficient="no policy could act alone")
    q = np.isfinite(d[f"{m}|u"])
    kind, cl, u = d["kind"][q], d["cluster"][q].astype(str), d[f"{m}|u"][q]
    few = min(len(set(cl[kind == k])) for k in (FALL, RECOVERY))
    if not few:
        return dict(insufficient="no fall or no recovery")
    cues = motion_cues(d, m, q)
    try:
        mo, picks = best_motion(cues, kind, cl)
        ad = add(mo, u, kind, cl)
    except ValueError as e:
        return dict(insufficient=str(e))
    S, e = dict(motion=mo, alone=u, added=ad), kind != WALKING
    y, rec = kind[e] == FALL, d["name"][q][e].astype(str)
    D, inv = t33.draw(cl[e], np.random.default_rng(t33.SEED))
    prep = {k: t33.auc_prep(v[e]) for k, v in S.items()}
    B = {k: np.array([np.nan if a is None else a for a in (t33.wauc(*p, y, w[inv]) for w in D)], float) for k, p in prep.items()}
    A, W = ({k: f(v[e]) for k, v in S.items()} for f in (lambda v: auc(v, y), lambda v: within(v, y, rec)))
    out = dict(falls=int(y.sum()), recoveries=int((~y).sum()), fewest_episodes=few, best_motion=picks, found={k: found(v, kind, cl) for k, v in S.items()},
               auroc={k: dict(a=A[k], ci=t33.ci(B[k])) for k in S})
    for k in ("alone", "added"):
        c = t33.ci(B[k] - B["motion"])
        out[k] = dict(gain=A[k] - A["motion"], ci=c, same_recording=None if W[k] is None else W[k] - W["motion"], verdict=verdict(c, few))
    return out


# ----------------------------------------------------------------------------- text

def first_check(counts):
    """On the recordings alone: how many later falls and recoveries reach 45 deg. [warning lines first, then the plain counts]"""
    out, plain = [], []
    for f in ("x0.30", "nominal"):
        for g in GROUPS:
            c = [x for x in counts.values() if (x["floor"], x["trained"]) == (f, g)]
            t = {k: sum(x[k] for x in c) for k in ("falls", "first_second", "falls_below_45", "recoveries", "recoveries_to_45")}
            later, low, up = t["falls"] - t["first_second"], t["falls_below_45"], t["recoveries_to_45"]
            if later or t["recoveries"]:
                bad = later - low < REAL_FALLS * later or up > REAL_RECOVERIES * t["recoveries"]
                (out if bad else plain).append(("WARNING, 45 deg does not separate the real endings" if bad else "45 deg check") +
                    f" ({f}, {g}): {later - low} of {later} real falls reach 45 deg, {up} of {t['recoveries']} real recoveries do." + (" Read Tips with care." if bad else ""))
    return out + plain


def lines_goal1(m, v, main):
    pc = lambda x: f"{100 * x['p']:.0f} % [{100 * x['ci'][0]:.0f}, {100 * x['ci'][1]:.0f}]"
    er = lambda e, a: " / ".join("-" if e[f"{a} {t}"] is None else f"{e[f'{a} {t}']['p']:.{1 if a == 'tilt' else 2}f} (n {e[f'{a} {t}']['n']})" for t in ("before", "end"))
    T = []
    for g, kinds in v["groups"].items():
        for name, x in kinds.items():
            if name == "later falls with the slow ones" and kinds["slow later falls"]["alone"] is None:
                continue
            fall = "fall" in name
            for a, how in (("alone", "alone"), ("same time", "alone, up to the real fall"), ("recorded", "recorded actions")):
                o = x[a]
                if o is None or (a != "alone" and (m != main or name != "later falls")):
                    continue
                w = ("TIPS", "HEALED", "stops") if fall else ("WRONG RECOVERY" if name == "recoveries" else "tips", "upright", "FALSE STOPS")
                T.append(f"  {m:8s} {g} | {name} ({o['n']} in {o['episodes']} episodes), {how}: {w[0]} {pc(o['tip'])}, {w[1]} {pc(o['up'])}, "
                         f"between {pc(o['between'])}, stop only {pc(o['only'])}, {w[2]} {pc(o['stop'])}")
            if m == main and name in ("later falls", "recoveries", "walking") and x["error"]["tilt end"]:
                T.append(f"           error with recorded actions, {'10 steps before the fall / at the fall' if fall else 'step 40 / 50'}: "
                         f"tilt {er(x['error'], 'tilt')} deg, rotation {er(x['error'], 'rotation')} rad/s")
    return T


def lines_goal2(m, v, name):
    if "insufficient" in v:
        return [f"  GOAL 2 {m} {name}: not decided ({v['insufficient']})"]
    f = lambda k: "/".join("-" if z is None else f"{z:.2f}" for z in v["found"][k].values())
    T = [f"  GOAL 2 {m} {name}: {v['falls']} falls, {v['recoveries']} recoveries | AUROC motion {v['auroc']['motion']['a']:.2f} "
         f"({'/'.join(sorted(set(v['best_motion'])))}), uncertainty {v['auroc']['alone']['a']:.2f} [{v['auroc']['alone']['ci'][0]:.2f}, "
         f"{v['auroc']['alone']['ci'][1]:.2f}], both {v['auroc']['added']['a']:.2f}"]
    for k in ("alone", "added"):
        z = v[k]
        T.append(f"    gain {k:5s} {z['gain']:+.2f} [{z['ci'][0]:+.2f}, {z['ci'][1]:+.2f}], same recording only "
                 f"{'n/a' if z['same_recording'] is None else format(z['same_recording'], '+.2f')} -> {z['verdict']}")
    return T + [f"    alarm share falls/recoveries/walking at 10 % false alarms on recoveries: motion {f('motion')}, uncertainty {f('alone')}, both {f('added')}"]


def lines_kept(res, main):
    num = lambda x: "-" if x["c"] is None else f"{x['c']:.2f} [{x['ci'][0]:.2f}, {x['ci'][1]:.2f}]"
    T = ["== KEPT: share of the real tipping 10 rows before the fall (recorded actions, falls with >= 82 rows)"]
    for m, v in res["kept"].items():
        T += [f"  {m:8s} {n}: {x['n']} falls, after 8 own steps {num(x['8'])}, after 40 {num(x['40'])}, no stop {x['no stop']:.2f} | after 8, 10 rows before / "
              f"at the fall: tilt error {x['tilt before']:.1f} / {x['tilt end']:.1f} deg, rotation {x['rotation before']:.2f} / {x['rotation end']:.2f} rad/s"
              for n, x in v.items() if x["n"] and (m == main or not n.startswith("walker"))]
    q = lambda v, d: f"{v[0]:.{d}f} ({v[1]:.{d}f} to {v[2]:.{d}f})"
    return T + [f"  2 s to 1 s before the fall, median (quartiles), {n}: {x['n']} falls, speed {q(x['speed'], 2)} m/s, tilt {q(x['tilt'], 1)} deg"
                for n, x in res["before_fall"].items()]


def lines_unknown(m, v):
    T = [f"  UNCERTAINTY {m} {n} ({x['n']}): median u {x['u']:.3g} | imagined motion: tilt {x['im_tilt']:.1f} deg, rotation {x['im_rotation']:.2f}, "
         f"joint speed {x['im_joint_speed']:.1f} rad/s" for n, x in v["medians"].items()]
    for g, x in v["groups"].items():
        if "insufficient" in x:
            T.append(f"  UNKNOWN WALKER? {m} known against {g}: n/a ({x['insufficient']})")
            continue
        a = lambda k: f"{x['auroc'][k]['a']:.2f} [{x['auroc'][k]['ci'][0]:.2f}, {x['auroc'][k]['ci'][1]:.2f}]"
        T.append(f"  UNKNOWN WALKER? {m} known ({x['known']} walking starts) against {g} ({x['unknown']}): AUROC uncertainty {a('uncertainty')}, motion "
                 f"{a('motion')} ({'/'.join(sorted(set(x['best_motion'])))}), difference {x['difference']:+.2f} [{x['difference_ci'][0]:+.2f}, "
                 f"{x['difference_ci'][1]:+.2f}] (no verdict)")
    return T


def text(res, counts, main="H24"):
    T = first_check(counts)
    T += ["P3 SAME EVENT, TWO ENDINGS (descriptive; rules fixed before the run: docstring). It says nothing about averaging.",
          "event = tilt passes 20 deg after 50 calm rows; 50 steps in the model from that row; each event counts with the share of its 5 copies",
          "TIPS = imagined body reaches 45 deg; HEALED / upright = tilt under 20 deg at the end; both ignore the stop output"]
    for n, c in counts.items():
        T.append(f"  {n} ({c['floor']}, walker {c['walker']}, {c['trained']}{'' if c['alone'] else ', POLICY NOT BOUND'}): falls {c['used_falls']} of {c['falls']} "
                 f"(in the first 50 steps {c['first_second']}: not tested; other falls without a calm start {c['falls'] - c['first_second'] - c['falls_with_event']}, "
                 f"over at the start {c['over_at_start']}), recoveries {c['recoveries']}, unresolved {c['unresolved']}, walking {c['walking']}")
    for g, r in res["floors"].items():
        x = r["events"]
        T.append(f"== {g}: tilt at the start: falls {x['tilt_falls']:.0f}, recoveries {x['tilt_recoveries']:.0f} deg; the real fall comes after {x['steps_to_fall']:.0f} "
                 f"steps (median); real recoveries upright after 50 steps {100 * x['recoveries_up']:.0f} %")
        for m, v in r["goal1"].items():
            T += lines_goal1(m, v, main)
        for m, v in r["goal2"].items():
            T += lines_goal2(m, v["all"], "all groups")
            for q in GROUPS if m == main else ():
                T += lines_goal2(m, v[q], q)
        T += lines_unknown(main, r["unknown"][main])
    T += lines_kept(res, main)
    for g, r in res["floors"].items():
        for m, v in r["goal1"].items():
            T.append(f"P3 GOAL 1 {g} {m}{' (main)' if m == main and g == 'x0.30' else ''}, {NEW}: {v['reading']} (with the slow falls: {v['reading_with_slow']})")
        for m, v in r["goal2"].items():
            v = v["all"]
            T.append(f"P3 GOAL 2 {g} {m}{' (main)' if m == main else ''}: " + (f"not decided ({v['insufficient']})" if "insufficient" in v else
                     f"uncertainty instead of motion: {v['alone']['verdict']}; added to motion: {v['added']['verdict']}"))
    return T + [f"P3 UNKNOWN WALKER OR ABUSE, {main}, 7101 and 7102, kept after 8 own steps: {res['kept_reading']}"]


# ----------------------------------------------------------------------------- binding and main

def bind_mixed(run28, b, L):
    """{"Mixed 1..3": model}: T28's own record, its refit, H24 and the normalizer agree; no P3 recording is a T28 training file."""
    st.allowed(run28)
    inp, run28 = b.man["inputs"], Path(run28)
    refits, note, src = b.t30.t28_models(run28, inp["h24_model"]["sha256"], inp["t16_norm"]["sha256"], b.man["settings"]["penalty_weight"])
    need(len(refits) == 6 and src, f"T28: {note}")
    need(not src & {h for v in b.data.values() for _, _, h in v}, "a recording of this test is a T28 recording")
    rec = json.loads((run28 / "status" / "retrain.json").read_text())
    need(rec.get("state") == "done", "T28's retrain stage is not done")
    out = {}
    for r, pin in MIXED.items():
        rel = f"retrain/r{r}M/run/t19u_wm.pt"
        h = st.sha(run28 / rel)
        need(h == rec["outputs"].get(rel) and h.startswith(pin), f"T28 {rel} is not the recorded file ({pin})")
        opt = json.loads((run28 / f"retrain/r{r}M/run/option1.json").read_text())
        need(opt["wm_sha256"] == st.sha(refits[f"T28 {r}M"]), f"T28 {rel} does not come from refit r{r}M")
        sd, hist, _, _ = L.rp.load_model(str(run28 / rel), inp["t16_norm"]["path"], "cpu")
        need(hist == st.H, f"Mixed {r}: history {hist}")
        out[f"Mixed {r}"] = sd
        b.paths[f"Mixed {r}"] = str(run28 / rel)
    return out


def label_walker(r, path, problems, new=()):
    """Walker name and group from the policy hash in the metadata; without that hash the policy may not act. new: more WALKERS entries."""
    with np.load(path, allow_pickle=False) as z:
        h = json.loads(str(z["metadata"])).get("checkpoint_sha256") or ""
    if not h:
        r.act, r.why = None, "no policy hash in the metadata"
    r.walker, r.trained = {**WALKERS, **dict(new)}.get(h[:12], (h[:12] or "unknown", "unknown"))
    if r.trained == "unknown":
        problems.append(f"{r.name}: walker {r.walker} is in no group")
    if r.act is None:
        problems.append(f"{r.name}: left out of the 'policy alone' part and of goal 2: {r.why}")


def bind_restore(folder, problems):
    """The night's restore folder -> ({floor: [(name, recording, sha256)]}, WALKERS entries of 7101 / 7102). The walker's hash must be the same in
    the night's report, in its file and in every recording; the recording must be the one its own record names and come from the known recorder."""
    folder = Path(st.allowed(folder))
    line = re.findall(r"^RESTORE start .*walker for x0\.30 ([0-9a-f]{64}) [ *](.+?), for the normal floor ([0-9a-f]{64}) [ *](.+?), stops at",
                      (folder / "report.txt").read_text(), re.M)
    need(len(line) == 1, f"{folder}/report.txt has {len(line)} start lines with both walkers, 1 expected")
    (a, pa, b, pb), new, data = line[0], {}, {}
    for floor, sub, h, p in (("x0.30", "x0.30", a, pa), ("nominal", "x1.0", b, pb)):
        w = re.search(r"_laptop_w(7101|7102)/model_1999\.pt$", p)
        need(w, f"{p} is not walker 7101 or 7102 after 2,000 iterations")
        need(st.sha(st.allowed(p)) == h, f"{p} is not the file of the night's report ({h[:12]})")
        need(h[:12] not in WALKERS, f"walker {w[1]} is a known file: {h[:12]}")
        new[h[:12]] = (w[1], NEW)
        data[floor] = []
        for d in sorted(x for x in folder.glob(f"{sub}_[0-9]*") if x.is_dir()):
            f = d / "trace.npz"
            if not f.with_suffix(".json").is_file():                          # written after the recording: without it the recording is not complete
                problems.append(f"{d.name}: no complete recording, left out")
                continue
            sha = st.sha(f)
            need(sha == json.loads(f.with_suffix(".json").read_text())["trace_sha256"], f"{f} is not the file its record names")
            with np.load(f, allow_pickle=False) as z:
                m = json.loads(str(z["metadata"]))
            bad = [k for k, v in dict(RECORDER, checkpoint_sha256=h, push_enabled=False, policy_noise=True).items() if m.get(k) != v]
            bad += [k for k in ("branch", "side_load", "command_list") if m.get(k)]
            need(not bad, f"{f}: not an ordinary recording of walker {w[1]}: {bad}")
            data[floor].append((f"night {d.name}", f, sha))
    need(any(data.values()), f"{folder}: no recording")
    return data, new


def join(parts):
    """Rows of several recordings; a column that one of them lacks (policy not bound, model not run there) is NaN there."""
    cols = dict.fromkeys(c for p in parts for c in p)
    n = lambda p: len(p["name"])
    return {c: np.concatenate([p[c] if c in p else np.full(n(p), np.nan) for p in parts]) for c in cols}


def save_rows(path, starts, falls, info):
    flat = lambda t, d: {f"{t}/{k}": v.astype(str) if v.dtype == object else v for k, v in d.items()}
    np.savez_compressed(path, info=json.dumps(info, default=float), **flat("starts", starts), **flat("falls", falls))


def load_rows(path):
    with np.load(st.allowed(path), allow_pickle=False) as z:
        t = {k: {c.split("/", 1)[1]: z[c] for c in z.files if c.startswith(k + "/")} for k in ("starts", "falls")}
        return t["starts"], t["falls"], json.loads(str(z["info"]))


def merge(paths):
    """Rows files of several machines -> one. Same tool, same file for each model name, no recording twice."""
    parts = [load_rows(p) for p in paths]
    models, inputs = {}, [x for _, _, i in parts for x in i["inputs"]]
    for p, (_, _, i) in zip(paths, parts):
        need(i["tool_sha256"] == st.sha(__file__), f"{p} was written by another version of this tool")
        for n, m in i["models"].items():
            need(models.setdefault(n, m)["sha256"] == m["sha256"], f"{p}: {n} is another file")
    need(len({x["sha256"] for x in inputs}) == len({x["name"] for x in inputs}) == len(inputs), "a recording is in two rows files")
    info = dict(inputs=inputs, models=models, counts={k: v for _, _, i in parts for k, v in i["counts"].items()}, problems=[x for _, _, i in parts for x in i["problems"]])
    return *(join([p[k] for p in parts if p[k]]) for k in (0, 1)), info


def score(d, models, floor):
    f, r = d["kind"] == FALL, d["kind"] == RECOVERY
    med = lambda v: float(np.median(v)) if len(v) else np.nan
    part = lambda g: {k: v[d["trained"] == g] for k, v in d.items()}
    split = {g: part(g) for g in GROUPS}
    return dict(events=dict(tilt_falls=med(d["tilt_start"][f]), tilt_recoveries=med(d["tilt_start"][r]), steps_to_fall=med(d["left"][f]),
                            recoveries_up=float(d["real_up"][r].mean()) if r.any() else np.nan),
                goal1={m: goal1(d, m, floor) for m in models}, unknown={m: unknown(d, m) for m in models},
                goal2={m: dict(all=goal2(d, m), **{g: goal2(x, m) for g, x in split.items()}) for m in models})


def score_all(starts, falls, models):
    res = {f: score({k: v[starts["group"] == f] for k, v in starts.items()}, models, f) for f in ("x0.30", "nominal") if (starts["group"] == f).any()}
    k = kept_table(falls, models) if falls else {}
    return dict(floors=res, kept=k, before_fall=before_fall(falls) if falls else {},
                kept_reading=kept_reading(k["H24"][f"{NEW}, both floors"], [k["H24"][f"{NEW}, {f}"] for f in ("x0.30", "nominal")]) if k else kept_reading(dict(n=0)))


def main(argv=None):
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k, h in (("tools", "folder with the pinned approvals scripts"), ("run", "T23 run folder"), ("fits", "T25 fits folder"),
                 ("nominal", "T24 nominal recordings folder"), ("t28", "T28 run folder"), ("restore", "laptop: folder of the night's restore test"),
                 ("h24", "laptop: H24's file"), ("norm", "laptop: the normalizer")):
        pa.add_argument(f"--{k}", help=h)
    pa.add_argument("--out", required=True, help="new folder")
    pa.add_argument("--merge", nargs="+", help="rows files of earlier runs")
    pa.add_argument("--check", action="store_true", help="with --restore: load and count the recordings, score nothing, write nothing")
    a = pa.parse_args(argv)
    t0, out, problems, state = time.time(), Path(a.out), [], {}
    try:
        need(not Path(st.allowed(out)).exists(), f"{out} exists")
        for f, h in dict(st.PINS, **{"go2_signal_tests.py": ST_SHA}).items():
            need(st.sha(HERE / f) == h, f"{f} is not the pinned file ({h[:12]})")
        need(a.merge or (a.tools and (all((a.restore, a.h24, a.norm)) if a.restore else all((a.run, a.fits, a.nominal, a.t28)))), "arguments are missing: see the usage")
        need(not (a.check and not a.restore) and not (a.merge and (a.restore or a.run)), "these arguments do not go together")
        if a.merge:
            starts, falls, info = merge(a.merge)
            problems = info["problems"]
        else:
            opt = t33.load_opt(a.tools)
            t31, L = opt.load_t31(str(Path(a.tools) / "t31_rekap.py")), opt.lib(str(HERE.parent))
            import torch
            torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))
            new = {}
            if a.restore:
                need(st.sha(st.allowed(a.h24)) == H24_SHA, f"{a.h24} is not H24")
                need(st.sha(st.allowed(a.norm)).startswith(t33.NORM_PREFIX), f"{a.norm} is not the normalizer")
                data, new = bind_restore(a.restore, problems)
                sd, hist, norm, _ = L.rp.load_model(a.h24, a.norm, "cpu")
                need(hist == st.H, f"H24: history {hist}")
                models, paths = dict(H24=sd), dict(H24=a.h24)
            else:
                b = st.bind_t23(a, L)
                models = dict(H24=b.models["H24"], **bind_mixed(a.t28, b, L))
                data, norm, paths = b.data, b.norm, b.paths
            print(f"inputs bound, {time.time() - t0:.0f} s", flush=True)
            counts, inputs, starts, falls = {}, [], [], []
            for g in ("x0.30", "nominal"):
                for n, p, h in data[g]:
                    r = st.Recording(n, p, g, norm, L)
                    need(abs(r.dt - 0.02) < 1e-9, f"{n}: step {r.dt} s, the limits are written for 0.02 s")
                    label_walker(r, p, problems, new)
                    d, c = (None, pick(r.eps, norm, L.q.tilt_deg)[2]) if a.check else rows_of(r, models, L, t31, norm, state)
                    k = None if a.check else kept_rows(r, models, L, norm)
                    counts[n] = dict(c, floor=g, walker=r.walker, trained=r.trained, alone=r.act is not None)
                    inputs.append(dict(name=n, path=str(p), sha256=h, group=g, policy=r.policy if r.act is not None else r.why))
                    starts += [d] if d else []
                    falls += [k] if k else []
                    print(f"  {n}: walker {r.walker}, {c['used_falls']} falls, {c['recoveries']} recoveries, {c['walking']} walking, "
                          f"{sum(e.kind == 'fall' and e.L >= KEEP for e in r.eps)} falls with 82 rows, {time.time() - t0:.0f} s", flush=True)
            if a.check:
                print("\n".join([f"PROBLEM: {p}" for p in problems] + first_check(counts) + ["LOADING CHECK ONLY: nothing was scored or written"]))
                return 1 if problems else 0
            need(starts, "no event in any recording", ValueError)
            need(state.get("gate"), "no start was long enough for the gate", st.Gate)
            starts, falls = join(starts), join(falls) if falls else {}
            info = dict(counts=counts, inputs=inputs, problems=problems, models={n: dict(path=str(paths[n]), sha256=st.sha(paths[n])) for n in models})
        info["tool_sha256"] = st.sha(__file__)
        res = score_all(starts, falls, list(info["models"]))
        T = text(res, info["counts"]) + [f"PROBLEM: {p}" for p in problems]
        out.mkdir(parents=True)
        save_rows(out / "rows.npz", starts, falls, info)
        (out / "endings.json").write_text(json.dumps(dict(
            label="DESCRIPTIVE", signal_tests_sha256=ST_SHA, **info, wall_s=time.time() - t0, merged=[dict(path=p, sha256=st.sha(p)) for p in a.merge or ()],
            limits=dict(tilt=TILT, down=DOWN, calm=CALM, steps=STEPS, blind=BLIND, blind_low=BLIND_LOW, little=LITTLE, no_gain=NO_GAIN, fa=st.FA,
                        min_episodes=st.MIN_POS, keep_rows=KEEP, loses=LOSES, carries=CARRIES), results=res), indent=1, default=float))
        (out / "endings.txt").write_text("\n".join(T) + "\n")
        print("\n".join(T))
    except Exception as e:                                                    # the pinned tools have their own Refuse / Bad / Gate
        code = {"Refuse": 2, "Gate": 3}.get(type(e).__name__, 1)
        print(f"endings: {'REFUSED' if code == 2 else 'GATE' if code == 3 else 'FAIL: ' + type(e).__name__}: {e}")
        return code
    print(f"endings: {'PROBLEMS (' + str(len(problems)) + ')' if problems else 'OK'} ({time.time() - t0:.0f} s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
