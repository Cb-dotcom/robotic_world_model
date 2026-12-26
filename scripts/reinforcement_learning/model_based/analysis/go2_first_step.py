#!/usr/bin/env python3
"""Orders 15.8 (row 30) and 17.12 (order 1): how much of the real tipping do 13 world models show, at the first own step and after a few?
CPU, read only; writes only --out (a new folder). DESCRIPTIVE: no pass, no fail. The questions, and H24 on a few recordings, were
looked at before this tool existed.

MODELS   the 13 of go2_fresh_data.bind (unchanged, every file against its run's own records): H24, Old 1-6, Mixed 1-6.
WALKERS  START x0.30 (the recordings that no model used, go2_fresh_data.recordings), s2 x0.30 (recordings 913 and 914), UR6001 and
         UR6003 on the normal floor. "Trained on" is read from each model's pool manifest by sha256, and for other recordings of the same
         walker by the policy hash in it.
INPUT    always 32 recorded rows (state, action) and then recorded actions; row 0 of an episode is the reset state. Five copies, one per head.
TARGETS  fall      10 rows before the fall row; finished falls with >= 82 rows
         recovery  a wobble as in go2_p3_endings.events (first row >= 20 deg after 50 calm rows, 50 calm rows follow later):
                   "to the top" = the row with the largest tilt; "from 20" = 8 rows after the first row >= 20 deg; "after the top" = 8 rows after it
         walking   the middle of a time-out episode with 50 rows < 20 deg on both sides (go2_p3_endings.pick)
OWN STEPS 1, 4, 8, 16 before the target.
  kept      1 + mean(predicted - real tilt at the target) / mean(real change of the tilt over the own steps). 1 = all of it, 0 = none.
  kept, own rotation   the same, but in every step the gravity direction comes from turning it by the model's own rotation speed.
  speed     mean size of the predicted roll and pitch speed / the real one, at the target.
  error     signed: mean(predicted - real tilt), + = the model tips more; rmse: per copy over the starts, then the mean of the copies.
FIRST STEP  one step from recorded rows; slope of the predicted on the real change (least squares through the means).
  rows      all rows with 10 <= tilt < 45 deg, chosen by the INPUT row only, whatever follows, unfinished episodes too; at most 6,000 per
            walker, drawn once. Controls: such rows inside recoveries, and 5 rows of each calm walking stretch.
  tilt      change of the tilt (mean of the copies). geometry: the recorded gravity turned by the recorded rotation speed, no model.
  speed     change of the roll and the pitch speed, both axes together.
  lean      mean of (model - real change of the tilt), degrees per step, for input tilt 10-20 and 20-30 deg. Tipping / coming back is read from the
            input row only: does its own rotation speed raise the tilt? The model is the tilt of the mean of the copies (all other numbers: mean of the tilts).
  back      the second direction: slope of the real on the predicted change (above 1 = the model shows too little; plain scatter lowers it). explained share = 1 - squared
            error / squared distance of the real change from its mean, per column.
INTERVALS 95 %, 2,000 resamples of whole episodes, the same for every model. "Old" and "Mixed" are means of six models.

LIMITS   Walker, floor and recording go together (UR: normal floor, one recording each). The intervals hold for the choice of episodes, not
         for chance in training. "To the top" picks the largest tilt afterwards, falls are picked by their end: compare walkers and models,
         do not read the distance to 1 alone. In walking the tilt hardly changes, so "kept" is not printed there. The stop output is not read.
OPEN POINTS (simplest reading taken)
  a. The order does not say where "kept" is read on a recovery: the three targets above. b. 32 rows of history for all; go2_copy_falls
  used longer ones for falls, so its kept can differ a little. c. H24 is taken as trained on T16's pool
  only: its file names that pool and no earlier model, but not the data of its last 300 updates.

Usage (the wrapper go2_first_step.sh sets the paths): go2_first_step.py --out NEW
Exit: 0 done; 1 a failure; 2 refused. Nothing is written unless it is 0.
"""
import argparse, json, os, sys, time                                          # noqa: E401
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import go2_fresh_data as fd                                                   # noqa: E402  (hides the GPU)
st, p3, t33, need = fd.st, fd.p3, fd.t33, fd.need

T23 = "/workspace/wt/t23/logs/p2/t23_restored_1209_1136"
UR = "/workspace/wt/t23/logs/p2/t24_nominal_rec_1210_1103"
WALKERS = {"START": (fd.START, 0.3), "s2": ("bb9d12414f46", 0.3), "UR6001": ("02e1f46666f4", 1.0), "UR6003": ("e5c700343ccb", 1.0)}
UR_FILES = {"UR6001": ("UR6001_f1.0_s951/rec.npz", "5a09bb0d904d"), "UR6003": ("UR6003_f1.0_s952/rec.npz", "35a6a766ebcd")}
H, DT, STEPS, MAX_STEPS, CAP, MIN_FALL, LEAD = 32, 0.02, (1, 4, 8, 16), 16, 6000, 82, 10
LOW, HIGH = 10.0, 45.0
ROWS, TARGETS = ("all", "recovery", "walking"), ("fall", "top", "from20", "after", "walking")
LEAN = [(lo, lo + 10, way) for lo in (10, 20) for way in ("tipping", "coming back")]
SIX = {"Old": [f"Old {b}" for b in fd.BLOCKS], "Mixed": [f"Mixed {b}" for b in fd.BLOCKS]}


def tilt(s):
    g = np.asarray(s, np.float64)[..., 6:9]
    return np.degrees(np.arccos(np.clip(-g[..., 2] / np.maximum(np.linalg.norm(g, axis=-1), 1e-9), -1, 1)))


def turn(g, w):
    """Gravity direction g in the body after one step with rotation speed w."""
    q = g + np.cross(g, w) * DT
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


# ----------------------------------------------------------------------------- windows

def episodes(tr, name):
    """Every episode, also the unfinished last one: S = reset state + next states [L + 1, 45], A[k] = the action that led to S[k]."""
    import go2_round0_prepare as prep
    for n, a, b, finished in prep.episodes(tr["done"]):
        kind = "open" if not finished else "fall" if tr["terminated"][b, n] and not tr["time_out"][b, n] else "time_out"
        yield SimpleNamespace(S=np.vstack([tr["state"][a, n][None], tr["next_state"][a:b + 1, n]]), kind=kind, L=b - a + 1, cluster=f"{name}/{n}/{a}",
                              A=np.vstack([np.zeros((1, 12), np.float32), tr["action"][a:b + 1, n]]))


class Windows:
    """Pieces of the recordings of one walker, each ending at its target row."""

    def __init__(self):
        self.rows, self.targets = ({k: [] for k in ks} for ks in (ROWS, TARGETS))
        self.counts = dict(falls=0, short_falls=0, recoveries=0, walking=0)

    def add(self, eps, min_fall=MIN_FALL):
        for e in eps:
            t = tilt(e.S)
            cut = lambda k, n: (e.S[k - n + 1:k + 1].copy(), e.A[k - n + 1:k + 1].copy(), e.cluster)     # a view would keep the whole episode
            row = lambda kind, ks: self.rows[kind].extend(cut(k, H + 1) for k in ks)
            to = lambda kind, k: self.targets[kind].append(cut(k, H + MAX_STEPS))
            r = np.flatnonzero((t[:-1] >= LOW) & (t[:-1] < HIGH))             # the input row; the target is the next one
            r = r[r >= H - 1] if e.L >= H + 2 else r[:0]
            row("all", r + 1)
            if e.kind == "open":
                continue
            if e.kind == "fall":
                self.counts["falls"] += 1
                self.counts["short_falls"] += e.L < min_fall
                if e.L >= min_fall:
                    to("fall", e.L - LEAD)
            one = SimpleNamespace(S=e.S[1:], L=e.L, kind=e.kind, fresh=True)  # p3 counts from the first next state: + 1 here; fresh: only its counts
            start, kind, _ = p3.pick([one], dict(state_mean=0.0, state_std=1.0), lambda g: tilt(np.pad(g, ((0, 0), (6, 0)))))
            ends = dict(p3.events(t[1:]))
            for (_, j), k in zip(start, kind):
                if k == p3.RECOVERY:
                    first, end = j, ends[j - 1] + 1
                    top = first + int(np.argmax(t[first:end]))
                    for name, at in (("top", top), ("from20", first + 8), ("after", top + 8)):
                        to(name, at)
                    row("recovery", r[(r >= first) & (r < end)] + 1)
                    self.counts["recoveries"] += 1
                elif k == p3.WALKING:
                    to("walking", j + 1)
                    row("walking", range(j + 1, j + 50, 10))
                    self.counts["walking"] += 1

    def pack(self):
        """{('rows' | 'target', kind): (S, A, episodes)}, raw units, at most CAP pieces each."""
        out = {}
        for what, d in (("rows", self.rows), ("target", self.targets)):
            for k, x in d.items():
                if x:
                    i = np.random.default_rng(0).permutation(len(x))[:CAP]
                    out[what, k] = np.stack([x[j][0] for j in i]).astype(np.float32), np.stack([x[j][1] for j in i]).astype(np.float32), np.array([x[j][2] for j in i])
        self.rows = self.targets = None
        return out


# ----------------------------------------------------------------------------- the model

def make_heads(sd, norm, own_rotation=False):
    """closed_roll's heads(xs, xa) -> (means [E, B, 45], unused), the state branch of go2_g0_replay.all_heads."""
    import torch
    m, s = norm["state_mean"], norm["state_std"]

    def heads(xs, xa):
        with torch.no_grad():
            x, a = (torch.from_numpy(np.ascontiguousarray(v)) for v in (xs, xa))
            base = sd.state_base(x, a)
            P = torch.stack([h(base, x)[0] for h in sd.state_heads]).numpy()
        if own_rotation:
            old, new = xs[:, -1] * s + m, P * s + m
            P = P.copy()
            P[..., 6:9] = (turn(old[None, :, 6:9], (old[None, :, 3:6] + new[..., 3:6]) / 2) - m[6:9]) / s[6:9]
        return P, np.zeros(P.shape[1])
    return heads


def scaled(S, A, norm):
    return ((S - norm["state_mean"]) / norm["state_std"]).astype(np.float32), ((A - norm["action_mean"]) / norm["action_std"]).astype(np.float32)


def roll(sd, S, A, steps, norm, own_rotation=False):
    """Prediction of the last row of each piece after `steps` own steps [n, copies, 45], raw units."""
    heads, out = make_heads(sd, norm, own_rotation), []
    for c in range(0, len(S), 1024):
        s, a = scaled(S[c:c + 1024], A[c:c + 1024], norm)
        j = s.shape[1] - steps
        if steps == 1 and not own_rotation:                                   # one pass gives all copies
            sd.reset()
            X = heads(s[:, j - H:j], a[:, j - H + 1:j + 1])[0].transpose(1, 0, 2)
            sd.reset()
        else:
            eps = [SimpleNamespace(S=x, A=y, feat=np.zeros((len(x), 4))) for x, y in zip(s, a)]
            X = st.tc.closed_roll(sd, heads, None, eps, [(i, j) for i in range(len(eps))], steps, H)[0][:, :, -1]
        out.append(X * norm["state_std"] + norm["state_mean"])
    X = np.concatenate(out)
    need(np.isfinite(X).all(), "non-finite prediction", ValueError)
    return X


# ----------------------------------------------------------------------------- numbers: every one is (value, resamples)

class Boot:
    def __init__(self, ep):
        self.D, self.inv = t33.draw(ep, np.random.default_rng(t33.SEED))
        self.n = len(ep)

    def sums(self, *v):
        """Each column summed over the pieces, for the data (first entry) and for every resample."""
        out = []
        for x in v:
            c = np.bincount(self.inv, np.broadcast_to(x, self.n).astype(np.float64), self.D.shape[1])
            out.append(np.r_[c.sum(), self.D @ c])
        return out

    def ratio(self, a, b):
        a, b = self.sums(a, b)
        with np.errstate(invalid="ignore", divide="ignore"):
            return a / b

    def slope(self, p, t):
        """Slope of p on t [n, columns], the columns pooled with one intercept."""
        n, st_, sp, stt, stp = self.sums(t.shape[1], t.sum(1), p.sum(1), (t * t).sum(1), (t * p).sum(1))
        with np.errstate(invalid="ignore", divide="ignore"):
            return (n * stp - st_ * sp) / (n * stt - st_ * st_)

    def explained(self, p, t):
        """1 - squared error / squared distance of t [n, columns] from the mean of its column."""
        off = sum(q - s * s / n for q, s, n in (self.sums(x * x, x, 1.0) for x in t.T))
        with np.errstate(invalid="ignore", divide="ignore"):
            return 1 - self.sums(((p - t) ** 2).sum(1))[0] / off


def geometry(S, A, ep):
    a, b = S[:, -2].astype(np.float64), S[:, -1].astype(np.float64)
    q = np.zeros_like(a)
    q[:, 6:9] = turn(a[:, 6:9], (a[:, 3:6] + b[:, 3:6]) / 2)
    return Boot(ep).slope((tilt(q) - tilt(a))[:, None], (tilt(b) - tilt(a))[:, None])


def first_step(sd, S, A, ep, norm, boot):
    a, b, P = S[:, -2].astype(np.float64), S[:, -1].astype(np.float64), roll(sd, S, A, 1, norm)
    t0, real, out = tilt(a), (tilt(b) - tilt(a))[:, None], {}
    for q, p, t in (("tilt", (tilt(P).mean(1) - t0)[:, None], real), ("speed", P.mean(1)[:, 3:5] - a[:, 3:5], b[:, 3:5] - a[:, 3:5])):
        out.update({q: boot.slope(p, t), f"{q}_back": boot.slope(t, p), f"{q}_explained": boot.explained(p, t)})
    g = a.copy()
    g[:, 6:9] = turn(a[:, 6:9], a[:, 3:6])
    up, e = tilt(g) > t0, tilt(P.mean(1)) - t0 - real[:, 0]
    for lo, hi, way in LEAN:
        m = (t0 >= lo) & (t0 < hi) & (up == (way == "tipping"))
        if m.any():
            out["lean", lo, way], out["lean rows", lo, way] = boot.ratio(e * m, m), boot.sums(m)[0]
    return out


def before_target(sd, S, A, ep, norm, boot, steps=STEPS):
    """{measure: {own steps: numbers}} at the last row of the pieces."""
    real, out = tilt(S[:, -1]), {k: {} for k in ("kept", "kept_own", "speed", "error", "rmse")}
    size = lambda s: np.linalg.norm(s[..., 3:5], axis=-1)
    for h in steps:
        P, Q, D = roll(sd, S, A, h, norm), roll(sd, S, A, h, norm, True), real - tilt(S[:, -1 - h])
        e = tilt(P) - real[:, None]
        out["kept"][h] = 1 + boot.ratio(e.mean(1), D)
        out["kept_own"][h] = 1 + boot.ratio(tilt(Q).mean(1) - real, D)
        out["speed"][h] = boot.ratio(size(P).mean(1), size(S[:, -1].astype(np.float64)))
        out["error"][h] = boot.ratio(e.mean(1), 1.0)
        out["rmse"][h] = np.mean([np.sqrt(boot.ratio(e[:, k] ** 2, 1.0)) for k in range(e.shape[1])], 0)
    return out


def score(sd, data, boots, norm):
    out = {}
    for (what, kind), (S, A, ep) in data.items():
        r = first_step(sd, S, A, ep, norm, boots[what, kind]) if what == "rows" else before_target(sd, S, A, ep, norm, boots[what, kind])
        out.update({(what, kind, k): v for k, v in r.items()} if what == "rows" else {(what, kind, k, h): v for k, d in r.items() for h, v in d.items()})
    return out


# ----------------------------------------------------------------------------- binding

def s2_and_ur(inp):
    """[(walker, name, path, sha256)] from T23's launch manifest and T24's two nominal recordings."""
    man = fd.read(Path(T23) / "launch_manifest.json")["inputs"]
    need({k: man[k]["sha256"] for k in inp} == {k: h for k, (_, h) in inp.items()}, "T23 started from other files")
    out = [("s2", k, fd.rooted(T23, man[k]["path"]), man[k]["sha256"]) for k in ("probe_913", "calibration_914")]
    return out + [(w, f"{w} nominal", Path(st.allowed(Path(UR) / p)), h) for w, (p, h) in UR_FILES.items()]


def use(models, h, policy):
    """Which models trained on this recording, set their stop output on it, or trained on another recording of its policy."""
    return dict(trained=[n for n, m in models.items() if h in m["trained"]], stop=[n for n, m in models.items() if h == m["stop_set_on"]],
                policy=[n for n, m in models.items() if any(str(s["checkpoint_sha256"]).startswith(policy) for s in m["manifest"]["sources"].values())])


def bind():
    models, inp = fd.bind()
    todo = [("START", x["name"], Path(x["path"]), x["sha256"]) for x in fd.recordings(models) if not x["left_out"]]     # hashed there
    for w, name, p, h in s2_and_ur(inp):
        need(p.is_file() and (full := st.sha(p)).startswith(h), f"{p} is not the recorded file")
        todo.append((w, name, p, full))
    return models, inp, [dict(walker=w, name=n, path=str(p), sha256=h, **use(models, h, WALKERS[w][0])) for w, n, p, h in todo]


def load(x, L, extra=()):
    """One recording, checked against its walker, floor and step. extra: more keys, if the recording has them."""
    tr, meta = L.q.load(st.allowed(x["path"]))
    policy, floor = WALKERS[x["walker"]]
    fs = meta.get("friction_shift") or {}
    need(str(meta.get("checkpoint_sha256")).startswith(policy), f"{x['name']}: not the policy of {x['walker']}")
    need(abs(float(fs.get("factor") or 1.0) - floor) < 1e-6 and abs(float(meta["step_dt"]) - DT) < 1e-9, f"{x['name']}: another floor or step")
    return {k: tr[k] for k in ("state", "next_state", "action", "contact", "done", "terminated", "time_out", *(k for k in extra if k in tr))}


# ----------------------------------------------------------------------------- text

def names(xs):
    """['Old 1', ..., 'Old 6'] -> 'Old 1-6'."""
    out = list(xs)
    for g, six in SIX.items():
        if set(six) <= set(out):
            out = [f"{g} 1-6"] + [x for x in out if x not in six]
    return ", ".join(sorted(out)) or "none"


num = lambda v: f"{v[0]:5.2f}"
iv = lambda v: "{:5.2f} [{:.2f}, {:.2f}]".format(v[0], *(np.nan if c is None else c for c in t33.ci(v[1:])))


def text(R, geo, count, recs):
    """R {walker: {model: {key: numbers}}}, models and the means 'Old' and 'Mixed'."""
    three, order = ("H24", "Old", "Mixed"), ["H24", *SIX["Old"], *SIX["Mixed"]]
    T = ["FIRST STEP AND KEPT, 13 models (orders 15.8 row 30, 17.12). DESCRIPTIVE. Old, Mixed = mean of six models; [95 %, episodes]",
         "RECORDINGS: models that trained on it | set their stop output on it (not read here; H24: not known) | trained on other recordings of this walker"]
    for w in R:
        x = [r for r in recs if r["walker"] == w]
        for key in sorted({tuple(names(r[k]) for k in ("trained", "stop", "policy")) for r in x}):
            same = [r for r in x if tuple(names(r[k]) for k in ("trained", "stop", "policy")) == key]
            T.append(f"  {w:6s} x{WALKERS[w][1]:.2f} " + (", ".join(f"{r['name']} {r['sha256'][:12]}" for r in same) if len(same) < 3 else f"{len(same)} recordings") +
                     f": {' | '.join(key)}")
    T.append(f"COUNTS: falls, of them with >= {MIN_FALL} rows (used) | recoveries | walking")
    T += [f"  {w:6s} {c['falls']}, {c['falls'] - c['short_falls']} | {c['recoveries']} | {c['walking']}" for w, c in count.items()]
    T.append("A. RECOVERIES, 8 own steps (deg). FALL 10 rows before: kept, rmse | TO THE TOP: kept, error, rmse | FROM 20 deg: error, rmse | AFTER THE TOP: error, rmse")
    for w in ("START", "s2"):
        T.append(f"  {w}")
        for m in (*order, "Old", "Mixed"):
            r = R[w][m]
            if any(("target", k, "kept", 8) not in r for k in ("fall", "top")):
                T.append("    no fall or no recovery")
                break
            g = lambda k, q: r["target", k, q, 8]
            T.append(f"    {m:7s} {iv(g('fall', 'kept'))} {g('fall', 'rmse')[0]:4.1f} | {iv(g('top', 'kept'))} {g('top', 'error')[0]:+5.1f} {g('top', 'rmse')[0]:4.1f} | " +
                     " | ".join(f"{g(k, 'error')[0]:+5.1f} {g(k, 'rmse')[0]:4.1f}" for k in ("from20", "after")))
    T.append("B1. FIRST STEP, share of the real change [95 %]. Rows 10-45 deg, whatever follows (all); in recoveries; calm walking. geo = geometry, no model")
    for q, name in (("tilt", "TILT CHANGE"), ("speed", "CHANGE OF ROLL AND PITCH SPEED")):
        T.append(f"  {name}: rows/episodes | " + ("geo | " if q == "tilt" else "") + " | ".join(three))
        for k in ROWS:
            for w in R:
                if ("rows", k, q) in R[w]["H24"]:
                    n, e, v = geo[w, k]
                    T.append(f"    {k:8s} {w:6s} {n:4d}/{e:<4d} | " + (f"{v[0]:.2f} | " if q == "tilt" else "") + " | ".join(iv(R[w][m]["rows", k, q]) for m in three))
    T.append("B2. AFTER 1 / 4 / 8 / 16 OWN STEPS [95 % at 8]: " + " | ".join(three))
    for k, name, qs in (("fall", "10 ROWS BEFORE A FALL", ("kept", "kept_own", "speed")), ("top", "TOP OF A RECOVERY", ("kept", "kept_own", "speed")), ("walking", "WALKING", ("speed",))):
        T.append(f"  {name}")
        for w in R:
            for q in qs:
                if ("target", k, q, 8) in R[w]["H24"]:
                    T.append(f"    {w:6s} {q:8s} " + " | ".join(" ".join((iv if h == 8 else num)(R[w][m]["target", k, q, h]) for h in STEPS) for m in three))
    T.append("B3. EVERY MODEL: " + " ".join(f"{m.replace('Old ', 'O').replace('Mixed ', 'M'):>5s}" for m in order))
    for name, key in (("first step, tilt", ("rows", "all", "tilt")), ("kept 8, falls", ("target", "fall", "kept", 8)), ("speed 8, falls", ("target", "fall", "speed", 8))):
        T += [f"  {name:16s} {w:6s} " + " ".join(num(R[w][m][key]) for m in order) for w in R if key in R[w]["H24"]]
    T.append("C1. LEAN, first step: model minus real change of the tilt, degrees per step [95 %]. Rows of B1 'all', split by the input row only: rows | " + " | ".join(three))
    lean = lambda w, m, lo, way: R[w][m].get(("rows", "all", ("lean", lo, way)))
    f = lambda v: "{:+5.2f} [{:+.2f}, {:+.2f}]".format(v[0], *(np.nan if c is None else c for c in t33.ci(v[1:])))
    for lo, hi, way in LEAN:
        T += [f"  {lo}-{hi} {way:11s} {w:6s} {R[w]['H24']['rows', 'all', ('lean rows', lo, way)][0]:4.0f} | " + " | ".join(f(lean(w, m, lo, way)) for m in three) for w in R if lean(w, "H24", lo, way) is not None]
    T.append("    every model:            " + " ".join(f"{m.replace('Old ', 'O').replace('Mixed ', 'M'):>5s}" for m in order))
    T += [f"  {lo}-{hi} {way:11s} {w:6s} " + " ".join(f"{lean(w, m, lo, way)[0]:+5.2f}" for m in order) for lo, hi, way in LEAN if way == "tipping" for w in R if lean(w, "H24", lo, way) is not None]
    for lo in (10, 20):
        x = [lean("START", m, lo, "tipping") for m in three]
        if x[0] is not None:
            T.append(f"  START tipping {lo}-{lo + 10}: Old keeps {x[1][0] / x[0][0]:.2f} of H24's lean, Mixed {x[2][0] / x[0][0]:.2f}")
    T.append("  Rule 17.13 C1: Old near H24 and Mixed at half or less = the fresh data did it. Old also at half = the extra updates did it. ('near' has no number)")
    T.append("C2. FIRST STEP, SECOND DIRECTION, rows 'all': slope real on model [95 %]; explained share")
    for q, name in (("tilt", "TILT CHANGE"), ("speed", "CHANGE OF ROLL AND PITCH SPEED")):
        T += [f"  {name}"] + [f"    {w:6s} " + " | ".join(f"{iv(R[w][m]['rows', 'all', q + '_back'])}; {R[w][m]['rows', 'all', q + '_explained'][0]:.2f}" for m in three) for w in R if ("rows", "all", q) in R[w]["H24"]]
    return T


def main(argv=None):
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument("--out", required=True, help="new folder")
    a = pa.parse_args(argv)
    t0, out = time.time(), Path(a.out)
    try:
        import torch
        import go2_d2_qualify, go2_g0_replay                                  # noqa: E401
        L = SimpleNamespace(q=go2_d2_qualify, rp=go2_g0_replay)
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))
        need(not Path(st.allowed(out)).exists(), f"{out} exists")
        models, inp, recs = bind()
        ck = torch.load(models["H24"]["path"], map_location="cpu", weights_only=False)["provenance"]["args"]
        need(str(ck["data"]).endswith("t16_1203/prepare/data/segments") and not ck["warm_start"] and not ck["reference_wm"], "H24's own record names another pool or an earlier model")
        print(f"13 models and {len(recs)} recordings bound, {time.time() - t0:.0f} s", flush=True)
        data, count = {}, {}
        for w in WALKERS:
            win = Windows()
            for x in (x for x in recs if x["walker"] == w):
                win.add(episodes(load(x, L), x["name"]))
            data[w], count[w] = win.pack(), win.counts
            print(f"  {w}: {count[w]}, {time.time() - t0:.0f} s", flush=True)
        boots = {w: {k: Boot(v[2]) for k, v in d.items()} for w, d in data.items()}
        geo = {(w, k[1]): (len(v[2]), len(set(v[2])), geometry(*v)) for w, d in data.items() for k, v in d.items() if k[0] == "rows"}
        R = {w: {} for w in WALKERS}
        for n, m in models.items():
            sd, h, norm, _ = L.rp.load_model(m["path"], str(inp["t16_norm"][0]), "cpu")
            need(h == H, f"{n}: history {h}")
            for w in WALKERS:
                R[w][n] = score(sd, data[w], boots[w], norm)
            print(f"  {n}: done, {time.time() - t0:.0f} s", flush=True)
        for r in R.values():
            r.update({g: {k: np.mean([r[n][k] for n in six], 0) for k in r["H24"]} for g, six in SIX.items()})
        T = text(R, geo, count, recs)
        out.mkdir(parents=True)
        pair = lambda v: [float(v[0]), *t33.ci(v[1:])]
        (out / "first_step.json").write_text(json.dumps(dict(
            label="DESCRIPTIVE", tool_sha256=st.sha(__file__), recordings=recs, counts=count, wall_s=time.time() - t0,
            geometry={f"{w}|{k}": dict(rows=n, episodes=e, slope=pair(v)) for (w, k), (n, e, v) in geo.items()},
            results={w: {m: {"|".join(" ".join(map(str, x)) if isinstance(x, tuple) else str(x) for x in k): pair(v) for k, v in r.items()} for m, r in d.items()} for w, d in R.items()},
            models={n: {k: v for k, v in m.items() if k != "manifest"} for n, m in models.items()}), indent=1))
        (out / "first_step.txt").write_text("\n".join(T) + "\n")
        print("\n".join(T))
    except Exception as e:                                                    # the pinned tools have their own Refuse / Bad / Gate
        code = 2 if type(e).__name__ in ("Refuse", "Bad", "Gate") else 1
        print(f"first step: {'REFUSED' if code == 2 else 'FAIL: ' + type(e).__name__}: {e}")
        return code
    print(f"first step: OK ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
