#!/usr/bin/env python3
"""P3: the same event, two endings. A robot tips to 20 degrees; in the recording it then falls or recovers. What does the model do from
the same row? CPU, read only; writes only --out (a new folder). DESCRIPTIVE. Every rule below was written on 23 Dec 2026, before any
number of this tool existed on real data. go2_signal_tests.py is imported unchanged (pinned).

EVENT   the first row with tilt >= 20 deg after 50 rows below 20 deg. Every event of every finished episode counts, not only the first.
        It ends when the tilt has again been below 20 deg for 50 rows (RECOVERY; the next event can begin only then) or when the episode
        ends in a fall first (FALL). If the recording stops the episode by time-out before one of them: UNRESOLVED, counted, not scored.
        Not covered: falls without 50 calm rows before them (young robots). They are counted.
START   the event row is the last recorded row the model sees (32 rows of history). Then 50 steps (1 s) in the model, twice:
          alone      the recording's own policy acts on the imagined state (first action and command: the recorded ones of the start)
          recorded   the recorded actions, only as long as they exist: for a fall, up to the row of the real fall
MODELS  H24 (main) and the three Mixed models of T28 (after their stop retraining, the files PPO used). Every recording is held out of
        all four (T23's and T28's own records are checked).
POLICY  the one that made the recording, bound by the sha256 in the recording's metadata. No hash, another file or a policy that does
        not repeat the recorded actions: the recording is left out of "alone" (and of goal 2) and is listed as a problem.
WALKING one start in the middle of each time-out episode, if the tilt is below 20 deg for 50 rows on both sides.

GOAL 1  each of the model's 5 copies ends in one of three ways; an event counts with the share of its copies:
          fell      the stop output passed 0.5 at some step (imagination's own rule)
          upright   no stop, and tilt < 20 deg at the last step. For a real fall this is "HEALED"
          neither   no stop, still tipped
        Main table: real falls that end inside the 50 steps, so that model and recording have the same time. Slower falls stand beside it.
        Groups: walkers trained only in the simulator / walkers trained in a model (table WALKERS, by policy hash).
        Reading, x0.30 only, "alone", simulator-only group:
          BLIND          healed >= 50 % and the lower 95 % bound > 25 %
          HEALS LITTLE   healed < 25 %
          NOT DECIDED    otherwise, or fewer than 20 episodes with such a fall
        Normal ground is a DESCRIPTION ONLY: its falls come from two walkers.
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
INTERVALS 95 %, 2,000 resamples of whole episodes.
P3 SAYS NOTHING ABOUT AVERAGING (some robots fall and some recover from one state): that needs many runs from one saved state.

OPEN POINTS (simplest reading taken)
  a. The orders do not define "finish" and "heal"; the middle class "neither" is printed, so that "healed" is not simply "no stop".
  b. The orders do not say when a recovery is complete: the event's own rule, 50 rows below 20 deg, is used for it. c. They do not say what
  to do with falls slower than 50 steps: not in the main table, printed beside it with the same reading. d. HEALS LITTLE has no interval in
  the orders; it is applied to the point value. e. Which uncertainty was not said: PPO's, over the whole second. Steps after an imagined
  stop stay in, for the motion cues too. f. H24 was trained on other recordings of the same simulator-only walkers.

Usage (from /workspace/wt/t23; the wrapper go2_p3_endings.sh sets the paths):
  go2_p3_endings.py --tools D --out NEW --run T23RUN --fits T25FITS --nominal T24NOMINAL --t28 T28RUN
Exit: 0 done; 1 problems (written and listed) or a failure; 2 refused; 3 gate failed.
"""
import argparse, json, os, sys, time                                          # noqa: E401
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import go2_signal_tests as st                                                 # noqa: E402  (hides the GPU)
t33, need = st.t33, st.need

ST_SHA = "46fc1d09e46437006eb97ba8588a4cdf655f4b90a44302eba4cf31ac465b86d7"   # go2_signal_tests.py, as run
TILT, CALM, STEPS, BACK = 20.0, 50, 50, 4
BLIND, BLIND_LOW, LITTLE, NO_GAIN = 0.50, 0.25, 0.25, 0.05
SIM, MOD = "simulator only", "trained in a model"
WALKERS = {"6841f69c52c7": ("s2 it 50", SIM), "80cad978191b": ("s2 it 250", SIM), "0e139d2c1b7a": ("s2 it 500", SIM),
           "2161925aab24": ("s2 it 1000", SIM), "e9a49c3b7ea0": ("s2 it 2000", SIM), "bb9d12414f46": ("s2", SIM),
           "c9602925006d": ("H24A", MOD), "02e1f46666f4": ("UR6001", MOD), "e5c700343ccb": ("UR6003", MOD)}
MIXED = {1: "dc8a107b2520", 2: "69cb919649ed", 3: "7814f63c35ce"}                                 # T28 retrain/r<b>M/run/t19u_wm.pt
FALL, RECOVERY, WALKING = 1, 0, -1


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
    s, kind, c = [], [], dict(falls=0, falls_with_event=0, over_at_start=0, unresolved=0)
    for i, e in enumerate(eps):
        t = tilt(st.raw(e.S, norm)[:, 6:9])
        c["falls"] += e.kind == "fall"
        for r, end in events(t):
            if end is None and e.kind != "fall":
                c["unresolved"] += 1
                continue
            c["falls_with_event"] += end is None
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
    return s, kind, c


# ----------------------------------------------------------------------------- the model from the event row

def ends(X, LG, k, norm, tilt):
    """Share of the copies that fell / are upright after k[n] steps."""
    X, step = raw_gravity(X, norm), np.arange(LG.shape[2])
    fell = ((LG > 0) & (step < k[:, None, None])).any(2)                      # logit > 0 is a stop probability > 0.5
    up = ~fell & (tilt(X[np.arange(len(k)), :, k - 1]) < TILT)
    return fell.mean(1), up.mean(1)


def raw_gravity(X, norm):
    return X[..., 6:9].astype(np.float64) * norm["state_std"][6:9] + norm["state_mean"][6:9]


def padded(eps):
    """The same episodes with 50 repeated last actions; no step after the last recorded action is ever scored."""
    return [SimpleNamespace(S=e.S, A=np.concatenate([e.A, np.repeat(e.A[-1:], STEPS, 0)]), feat=e.feat) for e in eps]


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
    d = dict(kind=kind, cluster=np.array([eps[i].cluster for i, _ in s], object), rec=np.full(len(s), r.name, object),
             trained=np.full(len(s), r.trained, object), slow=(kind == FALL) & (left > STEPS), left=left, tilt_start=deg([(i, j - 1) for i, j in s]),
             real_up=np.array([left[n] >= STEPS and deg([(i, j + STEPS - 1)])[0] < TILT for n, (i, j) in enumerate(s)]))
    d.update({f"cue_{k}": v for k, v in st.cues_at(eps, s, norm, r.dt, tilt).items()})
    d["cue_tilt_change"] = d["tilt_start"] - deg([(i, j - 1 - BACK) for i, j in s])
    st.gate(t31, models["H24"], L, eps, s, norm, state)
    long = padded(eps)
    for m, sd in models.items():
        X, _, _, LG = st.roll(sd, L, None, long, s, STEPS)
        d[f"{m}|recorded|fell"], d[f"{m}|recorded|up"] = ends(X, LG, known, norm, tilt)
        if r.act is None:
            continue
        X, U, _, LG = st.roll(sd, L, r.act, eps, s, STEPS)
        d[f"{m}|alone|fell"], d[f"{m}|alone|up"] = ends(X, LG, full, norm, tilt)
        d[f"{m}|same time|fell"], d[f"{m}|same time|up"] = ends(X, LG, known, norm, tilt)
        f = st.imagined(X, U, LG, eps, s, norm, tilt)
        d[f"{m}|u"] = f["u"]
        d.update({f"{m}|im_{k}": f[k] for k in ("tilt", "rotation", "joint_speed", "stop")})
    return d, counts


# ----------------------------------------------------------------------------- goal 1

def share(v, cl):
    """Mean of v with an interval from resampled episodes."""
    if not len(v):
        return None
    D, inv = t33.draw(cl, np.random.default_rng(t33.SEED))
    s = lambda x: D @ np.bincount(inv, x, D.shape[1])
    with np.errstate(invalid="ignore", divide="ignore"):
        return dict(p=float(v.mean()), ci=t33.ci(s(v.astype(np.float64)) / s(np.ones(len(v)))))


def outcome(d, m, arm, q):
    if f"{m}|{arm}|fell" not in d or not q.any():
        return None
    q = q & np.isfinite(d[f"{m}|{arm}|fell"])
    if not q.any():
        return None
    fell, up, cl = d[f"{m}|{arm}|fell"][q], d[f"{m}|{arm}|up"][q], d["cluster"][q]
    return dict(n=int(q.sum()), episodes=len(set(cl)), fell=share(fell, cl), up=share(up, cl), neither=share(1 - fell - up, cl))


def healing(x):
    if x is None or x["episodes"] < st.MIN_POS:
        return f"NOT DECIDED (too few: {0 if x is None else x['episodes']} episodes < {st.MIN_POS})"
    p, lo = x["up"]["p"], x["up"]["ci"][0]
    return "BLIND" if p >= BLIND and lo > BLIND_LOW else "HEALS LITTLE" if p < LITTLE else "NOT DECIDED"


def goal1(d, m, floor):
    k, slow, tr = d["kind"], d["slow"], d["trained"]
    groups = {f"falls, {g}": (k == FALL) & ~slow & (tr == g) for g in (SIM, MOD)}
    groups.update({"slow falls": slow, f"falls with the slow ones, {SIM}": (k == FALL) & (tr == SIM), "recoveries": k == RECOVERY, "walking": k == WALKING})
    out = {g: {a: outcome(d, m, a, q) for a in ("alone", "same time", "recorded")} for g, q in groups.items()}
    read = lambda g: healing(out[g]["alone"]) if floor == "x0.30" else "DESCRIPTION ONLY"
    return dict(groups=out, reading=read(f"falls, {SIM}"), reading_with_slow=read(f"falls with the slow ones, {SIM}"))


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


def goal2(d, m):
    if f"{m}|u" not in d:
        return dict(insufficient="no policy could act alone")
    q = np.isfinite(d[f"{m}|u"])
    kind, cl, u = d["kind"][q], d["cluster"][q].astype(str), d[f"{m}|u"][q]
    few = min(len(set(cl[kind == k])) for k in (FALL, RECOVERY))
    cues = {k.split("|")[-1]: v[q].astype(np.float64) for k, v in d.items() if k.startswith(("cue_", f"{m}|im_"))}
    try:
        mo, picks = best_motion(cues, kind, cl)
        ad = add(mo, u, kind, cl)
    except ValueError as e:
        return dict(insufficient=str(e))
    S, e = dict(motion=mo, alone=u, added=ad), kind != WALKING
    y, rec = kind[e] == FALL, d["rec"][q][e].astype(str)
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

def text(res, counts, main="H24"):
    pc = lambda x: f"{100 * x['p']:.0f} % [{100 * x['ci'][0]:.0f}, {100 * x['ci'][1]:.0f}]"
    T = ["P3 SAME EVENT, TWO ENDINGS (descriptive; rules fixed before the run: docstring). It says nothing about averaging.",
         "event = tilt passes 20 deg after 50 calm rows; 50 steps in the model from that row; each event counts with the share of its 5 copies"]
    for n, c in counts.items():
        T.append(f"  {n} ({c['floor']}, walker {c['walker']}, {c['trained']}{'' if c['alone'] else ', POLICY NOT BOUND'}): falls {c['used_falls']} of {c['falls']} "
                 f"(no calm start {c['falls'] - c['falls_with_event']}, over at the start {c['over_at_start']}), recoveries {c['recoveries']}, "
                 f"unresolved {c['unresolved']}, walking {c['walking']}")
    for g, r in res.items():
        x = r["events"]
        T.append(f"== {g}: tilt at the start: falls {x['tilt_falls']:.0f}, recoveries {x['tilt_recoveries']:.0f} deg; the real fall comes after {x['steps_to_fall']:.0f} "
                 f"steps (median); real recoveries upright after 50 steps {100 * x['recoveries_up']:.0f} %")
        for m, v in r["goal1"].items():
            for name, arms in v["groups"].items():
                for a, o in arms.items():
                    if o is None or (a != "alone" and (m != main or name in ("walking", "slow falls", f"falls with the slow ones, {SIM}"))):
                        continue
                    if (a == "same time" and name == "recoveries") or (name.startswith("falls with") and v["groups"]["slow falls"]["alone"] is None):
                        continue
                    how = {"alone": "policy alone, 50 steps", "same time": "policy alone, up to the real fall", "recorded": "recorded actions"}[a]
                    T.append(f"  GOAL 1 {m:10s} {name} ({o['n']} in {o['episodes']} episodes), {how}: model falls {pc(o['fell'])}, "
                             f"{'HEALED' if 'fall' in name else 'upright'} {pc(o['up'])}, neither {pc(o['neither'])}")
        for m, v in r["goal2"].items():
            if "insufficient" in v:
                T.append(f"  GOAL 2 {m}: not decided ({v['insufficient']})")
                continue
            f = lambda k: "/".join("-" if z is None else f"{z:.2f}" for z in v["found"][k].values())
            T.append(f"  GOAL 2 {m:10s} {v['falls']} falls, {v['recoveries']} recoveries | AUROC motion {v['auroc']['motion']['a']:.2f} "
                     f"({'/'.join(sorted(set(v['best_motion'])))}), uncertainty {v['auroc']['alone']['a']:.2f} [{v['auroc']['alone']['ci'][0]:.2f}, "
                     f"{v['auroc']['alone']['ci'][1]:.2f}], both {v['auroc']['added']['a']:.2f}")
            for k in ("alone", "added"):
                z = v[k]
                T.append(f"    gain {k:5s} {z['gain']:+.2f} [{z['ci'][0]:+.2f}, {z['ci'][1]:+.2f}], same recording only "
                         f"{'n/a' if z['same_recording'] is None else format(z['same_recording'], '+.2f')} -> {z['verdict']}")
            T.append(f"    alarm share falls/recoveries/walking at 10 % false alarms on recoveries: motion {f('motion')}, uncertainty {f('alone')}, both {f('added')}")
    for g, r in res.items():
        for m, v in r["goal1"].items():
            T.append(f"P3 GOAL 1 {g} {m}{' (main)' if m == main and g == 'x0.30' else ''}: {v['reading']} (with the slow falls: {v['reading_with_slow']})")
        for m, v in r["goal2"].items():
            T.append(f"P3 GOAL 2 {g} {m}{' (main)' if m == main else ''}: " + (f"not decided ({v['insufficient']})" if "insufficient" in v else
                     f"uncertainty instead of motion: {v['alone']['verdict']}; added to motion: {v['added']['verdict']}"))
    return T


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


def label_walker(r, path, problems):
    """Walker name and group from the policy hash in the metadata; without that hash the policy may not act."""
    with np.load(path, allow_pickle=False) as z:
        h = json.loads(str(z["metadata"])).get("checkpoint_sha256") or ""
    if not h:
        r.act, r.why = None, "no policy hash in the metadata"
    r.walker, r.trained = WALKERS.get(h[:12], (h[:12] or "unknown", "unknown"))
    if r.trained == "unknown":
        problems.append(f"{r.name}: walker {r.walker} is in no group")
    if r.act is None:
        problems.append(f"{r.name}: left out of the 'policy alone' part and of goal 2: {r.why}")


def join(parts):
    """Rows of several recordings; a column that one of them lacks (policy not bound) is NaN there."""
    cols = dict.fromkeys(c for p in parts for c in p)
    return {c: np.concatenate([p[c] if c in p else np.full(len(p["kind"]), np.nan) for p in parts]) for c in cols}


def score(d, models, floor):
    f, r = d["kind"] == FALL, d["kind"] == RECOVERY
    med = lambda v: float(np.median(v)) if len(v) else np.nan
    return dict(events=dict(tilt_falls=med(d["tilt_start"][f]), tilt_recoveries=med(d["tilt_start"][r]), steps_to_fall=med(d["left"][f]),
                            recoveries_up=float(d["real_up"][r].mean()) if r.any() else np.nan),
                goal1={m: goal1(d, m, floor) for m in models}, goal2={m: goal2(d, m) for m in models})


def main(argv=None):
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k, h in (("tools", "folder with the pinned approvals scripts"), ("out", "new folder"), ("run", "T23 run folder"), ("fits", "T25 fits folder"),
                 ("nominal", "T24 nominal recordings folder"), ("t28", "T28 run folder")):
        pa.add_argument(f"--{k}", required=True, help=h)
    a = pa.parse_args(argv)
    t0, out, problems, state = time.time(), Path(a.out), [], {}
    try:
        need(not Path(st.allowed(out)).exists(), f"{out} exists")
        for f, h in dict(st.PINS, **{"go2_signal_tests.py": ST_SHA}).items():
            need(st.sha(HERE / f) == h, f"{f} is not the pinned file ({h[:12]})")
        opt = t33.load_opt(a.tools)
        t31, L = opt.load_t31(str(Path(a.tools) / "t31_rekap.py")), opt.lib(str(HERE.parent))
        import torch
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))
        b = st.bind_t23(a, L)
        models = dict(H24=b.models["H24"], **bind_mixed(a.t28, b, L))
        print(f"inputs bound, {time.time() - t0:.0f} s", flush=True)
        res, counts, inputs = {}, {}, []
        for g in ("x0.30", "nominal"):
            parts = []
            for n, p, h in b.data[g]:
                r = st.Recording(n, p, g, b.norm, L)
                need(abs(r.dt - 0.02) < 1e-9, f"{n}: step {r.dt} s, the limits are written for 0.02 s")
                label_walker(r, p, problems)
                d, c = rows_of(r, models, L, t31, b.norm, state)
                counts[n] = dict(c, floor=g, walker=r.walker, trained=r.trained, alone=r.act is not None)
                inputs.append(dict(name=n, path=str(p), sha256=h, group=g, policy=r.policy if r.act is not None else r.why))
                parts += [d] if d else []
                print(f"  {n}: {c['used_falls']} falls, {c['recoveries']} recoveries, {time.time() - t0:.0f} s", flush=True)
            if parts:
                res[g] = score(join(parts), models, g)
            else:
                problems.append(f"{g}: no event")
        need(state.get("gate"), "no start was long enough for the gate", st.Gate)
        T = text(res, counts) + [f"PROBLEM: {p}" for p in problems]
        out.mkdir(parents=True)
        (out / "endings.json").write_text(json.dumps(dict(
            label="DESCRIPTIVE", tool_sha256=st.sha(__file__), signal_tests_sha256=ST_SHA, inputs=inputs, counts=counts, problems=problems,
            models={n: dict(path=str(b.paths[n]), sha256=st.sha(b.paths[n])) for n in models}, wall_s=time.time() - t0,
            limits=dict(tilt=TILT, calm=CALM, steps=STEPS, blind=BLIND, blind_low=BLIND_LOW, little=LITTLE, no_gain=NO_GAIN, fa=st.FA, min_episodes=st.MIN_POS),
            results=res), indent=1, default=float))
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
