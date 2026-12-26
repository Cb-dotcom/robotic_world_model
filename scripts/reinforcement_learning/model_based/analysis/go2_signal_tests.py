#!/usr/bin/env python3
"""Sprint tests A4 and A6: is uncertainty a useful signal inside imagination, and which signal is best? CPU, read only;
writes only --out (a new folder). No fit of a world model, no PPO. DESCRIPTIVE: a "yes" here does not close goal 2 or 3.
All definitions and limits below were written on 23 Dec 2026, before any number of this tool existed on real data.

A4  THE POLICY ACTS ALONE. The model starts from recorded rows k = 8, 16 or 24 steps before a fall. Then the recording's own
    policy acts on the imagined state (go2_t33_causal_ranking.closed_roll, unchanged; the command of the start is held; no
    row after the start is read), up to the step of the real fall.
  Falls     finished episodes that began at a physical reset and end in a fall, with >= 8 recorded rows before the start.
            History = the last 32 recorded rows, or all of them when the robot is younger (zero memory before them).
  Walkers   up to 10 per fall: time-out episodes of the SAME recording at the SAME age (same row since the reset) that stay
            alive >= 25 rows after the window, nearest in command and speed at the start. No episode is used twice. A fall
            with fewer than 3 walkers is counted and dropped. "Set" = one fall with its walkers.
  Signals   uncertainty = PPO's disagreement (go2_c0_check.ppo_spread), mean over steps 1..k and the 5 copies.
            Simple signals that imagination has: tilt, rotation speed, joint speed (each the maximum over the start row and
            the imagined steps, so the start tilt is included) and the stop output (maximum logit); mean over the 5 copies.
  Q1 HIGHER      fall / walkers ratio of uncertainty (geometric mean over sets) >= 1.25 in every recording that has >= 3 falls,
                 with >= 2 such recordings, and the lower 95 % bound of the pooled ratio > 1.
  Q2 FINDS MORE  simple signals + uncertainty against the best simple signal: >= 10 more of 100 falls, lower bound > 0, and
                 its false alarms are not more than 2 points above. Fewer than 20 falls: TOO FEW, nothing is claimed.
  Main reading: k = 16, normal ground, model H24, T24's two nominal recordings (43 falls). Everything else is secondary, also
  the T32 traces with each lane's own model: they hold only about 32 falls in 18 lanes, so Q2 will say TOO FEW there.

A6  WHICH SIGNAL. Windows: T30's (T24's fall / walking / recovery windows, 50 rows). Start points inside each window: rows 0, 8,
    16, 24, 32, 40, only where the recorded tilt is < 20 deg. Every signal is known at the start point (the policy acts
    alone for 8 steps; T10 used the recorded future actions instead).
  heads     disagreement of the five heads, mean over the 8 steps and copies
  noise     T10's fixed perturbation of the state GRU (go2_t10_perturb_check.perturbed): spread of the 5 perturbed models at step
            8. Its size is chosen by T10's own rule on H24 and T23's normal walking windows, which are not scored for detection,
            and stays the same after the update.
  distance  mean distance of the start state and action to the 10 nearest rows of the model's own training data
            (normalized units; the same share of episodes from both pools)
  sigma     the model's own predicted spread (the library's aleatoric_uncertainty), mean over the 8 steps and copies
  Large error = H24's error 8 steps ahead on the RECORDED actions: tilt or horizontal speed above the 90th percentile (T10).
  Simple cues: tilt, rotation speed, joint speed, T15's cue, T10's kinematic cue, command size.
  D1 FINDS MORE  the signal alone against the best simple cue: >= 5 more of 100 large errors, lower bound > 0, false alarms not
                 more than 2 points above; at least 20 episodes with a large error.
  D2 DROPS       friction x0.30 walking windows, H24 -> T23 refits 1-3. Where the tilt error 8 steps ahead fell by 20 % or
                 more (upper bound < 1), the signal must also fall by 20 % or more (upper bound < 1), in >= 2 refits. If fewer
                 than 2 refits improve at 8 steps, the error at 50 steps (T30's horizon) decides, and the text says so.
                 "DROPS EVERYWHERE" = it falls by 20 % or more on normal-ground walking too: then it does not point at new data.
  PASS = D1 on x0.30 AND "DROPS". Normal ground is printed as a second reading.

BOTH TESTS
  Best simple signal = the best one on the training rows, among the single signals and their logistic mix (T33's, ridge 1).
  Every weight, choice, error limit and alarm threshold comes from OTHER episodes (5 episode folds, T33's); thresholds give
  10 % false alarms there. "Other recording" = the same with whole recordings held out, printed beside it, no verdict.
  Intervals: 95 %, 2,000 resamples of whole episodes (A4: of whole sets), seed 0.
KNOWN BEFORE THIS TOOL (it must agree, and a PASS does not change them)
  T30: the head spread moves only about -5 to +5 % after a refit. A6 repeats T30's six numbers on the same windows and says if
  they agree. T17: choosing old data by the noise signal did not beat random choice (gain 0.005, limit 0.10).
GATES (exit 3, nothing written): the closed loop with recorded actions equals the pinned t31_rekap.roll (1e-5).
Sealed data: every path that contains anymal, t15, holdout or sealed is refused.

Usage (CPU; the wrapper go2_signal_tests.sh sets the paths):
  go2_signal_tests.py a4 --tools D --out NEW --run T23RUN --fits T25FITS --nominal T24NOMINAL      (from /workspace/wt/t23)
  go2_signal_tests.py a4 --tools D --out NEW --manifest lanes_r1.json                              (from /workspace/wt/t32)
  go2_signal_tests.py a6 --tools D --out NEW --run T23RUN --fits T25FITS --nominal T24NOMINAL      (from /workspace/wt/t23)
Exit: 0 done; 1 problems (written and listed) or a failure; 2 refused; 3 gate failed.
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""                                       # before anything can import torch
import argparse, importlib.util, json, sys, time, zlib                        # noqa: E402,E401
from itertools import chain                                                   # noqa: E402
from pathlib import Path                                                      # noqa: E402
from types import SimpleNamespace                                             # noqa: E402

import numpy as np                                                            # noqa: E402

HERE = Path(__file__).resolve().parent
LIB = [str(HERE), str(HERE.parent)]
sys.path[:0] = LIB
import go2_t10_perturb_check as t10                                           # noqa: E402
import go2_t33_causal_ranking as tc                                           # noqa: E402
t33, sel = tc.t33, t10.sel
Refuse, Gate, need = t33.Refuse, t33.Gate, t33.need

PINS = {"go2_t33_causal_ranking.py": "249f2db8b8b2bbf12ff407275189cc4069ec051efbb1d57fc8a60b0d29efe035",   # d47814f
        "go2_t33_mechanism.py": tc.T33_SHA,
        "go2_t10_perturb_check.py": "bc04ed8f52da76f6d5e6d19b4c79585cf760b03e35248f79ed9970f7fda9aa15"}    # run-log 5 Dec
T30_SHA = "26b1f3b73bd33e947360ab5724af89104b8cc72fb0002e02f52e47d61ac06358"  # approvals/t30_uncertainty.sh
H, CHUNK, FA, FA_MATCH, MIN_POS, TILT_MAX = 32, 256, 0.10, 0.02, 20, 20.0
A4 = dict(k=(8, 16, 24), main=16, min_hist=8, survive=25, walkers=10, min_walkers=3, ratio=1.25, min_falls=3, gain=0.10)
A6 = dict(origins=(0, 8, 16, 24, 32, 40), h=8, q=0.90, gain=0.05, drop=0.80, refits=2, near=10, pool_rows=150_000)
T30_KNOWN = {"x0.30": (0.997, 0.956, 0.975), "nominal": (1.018, 0.999, 1.033)}  # refits 1-3, run-log 17 Dec (T30)
T30_TOL = 0.0015
KINDS = ("fall", "walking", "recovery")
SIGNALS = ("heads", "noise", "distance", "sigma")


def sha(p):
    return t10.sha256(p)


def allowed(p):
    p = str(p)
    need(not any(w in x.lower() for w in t33.FORBIDDEN for x in (p, str(Path(p).resolve()))), f"sealed or holdout path refused: {p}")
    return p


# ----------------------------------------------------------------------------- statistics (numpy only)

def crossfit(cues, sigs, fold, label):
    """cues, sigs: {name: [n]}, sigs > 0. label(train mask) -> [n] bool with limits from the training rows only. Returns y [n]
    and alarms {name: [n] bool}: 'simple' (best single cue or logistic mix on the training rows), every signal alone, and
    'simple+<signal>' (the mix fitted again with log signal). Every threshold comes from the training negatives."""
    n, y = len(fold), np.zeros(len(fold), bool)
    names = ["simple", *sigs, *(f"simple+{s}" for s in sigs)]
    alarm, picks = {k: np.zeros(n, bool) for k in names}, []
    C = np.column_stack(list(cues.values()))
    for f in np.unique(fold):
        tr, te = fold != f, fold == f
        yy = label(tr)
        y[te], ytr = yy[te], yy[tr]
        need(ytr.any() and not ytr.all(), "a training fold has one class only", ValueError)

        def mix(F):
            mu, sd = F[tr].mean(0), F[tr].std(0)
            sd[sd == 0] = 1.0
            Z = (F - mu) / sd
            return Z @ t33.logit(Z[tr], ytr.astype(np.float64))[1:]

        thr = lambda v: t10.threshold(v[tr][~ytr], FA)
        cand = {**cues, "mix": mix(C)}
        best = max(cand, key=lambda k: float((cand[k][tr][ytr] > thr(cand[k])).mean()))
        picks.append(best)
        score = {"simple": cand[best], **sigs, **{f"simple+{s}": mix(np.column_stack([C, np.log(v)])) for s, v in sigs.items()}}
        for k, v in score.items():
            alarm[k][te] = v[te] > thr(v)
    return y, alarm, picks


def compare(a, b, y, cl):
    """Alarms a against alarms b on the same rows; interval of the gain from resampled clusters."""
    D, inv = t33.draw(cl, np.random.default_rng(t33.SEED))
    cnt = lambda m: D @ np.bincount(inv, m.astype(np.float64), D.shape[1])
    pos = cnt(y)
    with np.errstate(invalid="ignore", divide="ignore"):
        gain = np.where(pos > 0, (cnt(a & y) - cnt(b & y)) / pos, np.nan)
    m = y & ~b
    return dict(n_pos=int(y.sum()), n_pos_clusters=len(set(inv[y])), n_neg=int((~y).sum()), det=float(a[y].mean()),
                det_simple=float(b[y].mean()), fa=float(a[~y].mean()), fa_simple=float(b[~y].mean()),
                gain=float(a[y].mean() - b[y].mean()), ci=t33.ci(gain), missed_by_simple=int(m.sum()), of_these_found=int((a & m).sum()))


def finds_more(r, min_gain):
    if r["n_pos_clusters"] < MIN_POS:
        return f"TOO FEW ({r['n_pos_clusters']} < {MIN_POS})"
    if r["fa"] - r["fa_simple"] > FA_MATCH + 1e-9:
        return "FALSE ALARMS NOT EQUAL"
    return "FINDS MORE" if r["gain"] >= min_gain - 1e-9 and r["ci"][0] > 0 else "NOT SHOWN"


def detection(cues, sigs, cl, rec, label, main):
    """main: which alarm carries the verdict, e.g. '{}' (signal alone) or 'simple+{}'. The other form is printed too."""
    out = {}
    for name, fold in (("episodes", t33.folds_of(cl)), ("recordings", rec)):
        if len(np.unique(fold)) < 2:
            out[name] = dict(insufficient="one recording only")
            continue
        try:
            y, al, picks = crossfit(cues, sigs, fold, label)
        except ValueError as e:
            out[name] = dict(insufficient=str(e))
            continue
        out[name] = dict(best_simple=picks, signals={s: dict(main=compare(al[main.format(s)], al["simple"], y, cl),
                                                             alone=compare(al[s], al["simple"], y, cl),
                                                             added=compare(al[f"simple+{s}"], al["simple"], y, cl)) for s in sigs})
    return out


def ratio_of_means(a, b, cl):
    """mean(a) / mean(b) on the same rows with a cluster interval."""
    D, inv = t33.draw(cl, np.random.default_rng(t33.SEED))
    s = lambda v: D @ np.bincount(inv, v, D.shape[1])
    return dict(r=float(a.mean() / b.mean()), ci=t33.ci(s(a) / s(b)), before=float(b.mean()), after=float(a.mean()), n=len(a))


def drops(r, limit=A6["drop"]):
    return r["r"] <= limit and r["ci"][1] is not None and r["ci"][1] < 1.0


# ----------------------------------------------------------------------------- model passes

class Heads:
    """closed_roll's heads(xs, xa) -> (means, u); keeps the predicted spread and the stop logits of every step."""

    def __init__(self, sd, L):
        self.sd, self.L, self.sigma, self.logits = sd, L, [], []

    def __call__(self, xs, xa):
        import torch
        sd = self.sd
        with torch.no_grad():
            s, a = (torch.from_numpy(np.ascontiguousarray(v)) for v in (xs, xa))
            base, aux = sd.state_base(s, a), sd.auxiliary_base(s, a)
            means, std = (torch.stack(v) for v in zip(*[h(base, s) for h in sd.state_heads]))
            self.logits.append(torch.stack([h(aux, s)[2] for h in sd.auxiliary_heads]).squeeze(-1).numpy())
            self.sigma.append(std.mean(0).sum(-1).numpy())
            u = self.L.gc.ppo_spread(means) if len(means) > 1 else means.new_zeros(means.shape[1])
            return means.numpy(), u.numpy()


def roll(sd, L, act, eps, starts, last):
    """closed_roll in chunks, history min(32, j) rows. -> X [n, E, last, 45], U, sigma, stop logit of the driving head [n, E, last]."""
    n, E = len(starts), len(sd.state_heads)
    X = np.empty((n, E, last, 45), np.float32)
    U, SG, LG = (np.empty((n, E, last)) for _ in range(3))
    hist = np.array([min(H, j) for _, j in starts])
    for h in np.unique(hist):
        ix = np.flatnonzero(hist == h)
        for c in range(0, len(ix), CHUNK):
            s = ix[c:c + CHUNK]
            heads = Heads(sd, L)
            X[s], U[s] = tc.closed_roll(sd, heads, act, eps, [starts[i] for i in s], last, int(h))
            drive, cols = np.tile(np.arange(E), len(s)), np.arange(len(s) * E)
            SG[s] = np.stack(heads.sigma, -1).reshape(len(s), E, last)
            LG[s] = np.stack([g[drive, cols] for g in heads.logits], -1).reshape(len(s), E, last)
    need(np.isfinite(X).all() and np.isfinite(U).all(), "non-finite prediction", ValueError)
    return X, U, SG, LG


def gate(t31, sd, L, eps, starts, norm, state):
    """Once per run: my loop on the recorded actions equals the pinned t31_rekap.roll."""
    st = [(i, j) for i, j in starts if j >= H and eps[i].L >= j + 8][:32]
    if state.get("gate") or not st:
        return
    X0, _, U0, _ = t31.roll(sd, eps, st, 0, 8, H, norm)
    X, U, _, _ = roll(sd, L, None, eps, st, 8)
    gap = max(float(np.abs(X - X0).max()), float(np.abs(U - U0).max()))
    need(gap <= t33.GATE_TOL, f"the loop with recorded actions differs from t31_rekap.roll by {gap:.2e}", Gate)
    state["gate"] = True


def raw(S, norm):
    return S.astype(np.float64) * norm["state_std"] + norm["state_mean"]


class Recording:
    """One recording: finished episodes, its own policy, friction."""

    def __init__(self, name, path, group, norm, L):
        tr, meta = L.q.load(allowed(path))
        self.name, self.group, self.dt = name, group, float(meta["step_dt"])
        self.friction = float((meta.get("friction_shift") or {}).get("factor") or 1.0)
        need(abs(self.friction - (0.3 if group == "x0.30" else 1.0)) < 1e-6, f"{name}: friction x{self.friction} in group {group}")
        self.eps, has_cmd = L.gc.episodes_of(tr, norm, name)
        step = tr.get("episode_step")
        for ep in self.eps:
            ep.fresh = step is not None and int(step[ep.first, ep.env]) == 1
        self.act, self.why = None, None
        try:
            allowed(meta.get("checkpoint") or "")
            self.act, self.policy = tc.make_policy(name, tr, meta, norm, has_cmd, "elu")
        except tc.Infeasible as e:
            self.why = str(e)


# ----------------------------------------------------------------------------- A4

def match_sets(eps, k):
    """[(fall episode, start row j, [walker episodes])] and counts. Row j is the first imagined row; j + k - 1 is the fall row."""
    falls = [i for i, e in enumerate(eps) if e.kind == "fall" and e.fresh]
    use = [i for i in falls if eps[i].L - k >= A4["min_hist"]]
    free = {i for i, e in enumerate(eps) if e.kind == "time_out" and e.fresh}
    got = {i: [] for i in use}
    row = lambda i, j: np.r_[eps[i].feat[j, :3], eps[i].feat[j - 1, 3]]       # command of the start action, speed before it
    scale = np.concatenate([e.feat for e in eps]).std(0) if eps else np.ones(4)
    scale[scale == 0] = 1.0
    order = np.random.default_rng(t33.SEED).permutation(len(use))
    for _ in range(A4["walkers"]):                                            # one walker per fall and round, so falls share fairly
        for i in (use[o] for o in order):
            j = eps[i].L - k
            pool = [c for c in sorted(free) if eps[c].L >= j + k + A4["survive"]]
            if pool:
                d = [np.linalg.norm((row(c, j) - row(i, j)) / scale) for c in pool]
                got[i].append(pool[int(np.argmin(d))])
                free.discard(got[i][-1])
    sets = [(i, eps[i].L - k, got[i]) for i in use if len(got[i]) >= A4["min_walkers"]]
    return sets, dict(falls=sum(e.kind == "fall" for e in eps), not_from_reset=sum(e.kind == "fall" and not e.fresh for e in eps),
                      too_early=len(falls) - len(use), too_few_walkers=len(use) - len(sets), used=len(sets),
                      walkers=sum(len(s[2]) for s in sets))


def imagined(X, U, LG, eps, starts, norm, tilt):
    """Per start, mean over the copies: the simple signals (maximum over the recorded start row and the imagined steps), u, and
    what is printed beside them."""
    start = raw(np.stack([eps[i].S[j - 1] for i, j in starts]), norm)[:, None, None]
    P = np.concatenate([np.broadcast_to(start, X[:, :, :1].shape), raw(X, norm)], 2)
    top = lambda v: v.max(2).mean(1)
    t = tilt(P[..., 6:9])
    return dict(tilt=top(t), rotation=top(np.linalg.norm(P[..., 3:6], axis=-1)), joint_speed=top(np.linalg.norm(P[..., 21:33], axis=-1)),
                stop=top(LG), u=U.mean((1, 2)), u_first=U[:, :, 0].mean(1), u_last=U[:, :, -1].mean(1), tilt_start=t[:, 0, 0],
                tilt_end=t[:, :, -1].mean(1))


def run_a4(recs, L, t31, norm, state, problems):
    """recs: iterable of (Recording, {model name: model}); rows of every set, per group, model and k."""
    rows, counts = {}, {}
    for r, sds in recs:
        t0 = time.time()
        if r.act is None:
            problems.append(f"{r.name}: the policy cannot act alone: {r.why}")
            continue
        for k in A4["k"]:
            sets, counts.setdefault(r.name, dict(group=r.group))[str(k)] = match_sets(r.eps, k)
            starts = [(e, j) for i, j, ws in sets for e in (i, *ws)]
            if not starts:
                continue
            for name, sd in sds.items():
                gate(t31, sd, L, r.eps, starts, norm, state)
                X, U, _, LG = roll(sd, L, r.act, r.eps, starts, k)
                f = imagined(X, U, LG, r.eps, starts, norm, L.q.tilt_deg)
                f.update(fall=np.array([e == i for i, _, ws in sets for e in (i, *ws)]), rec=np.full(len(starts), r.name, object),
                         set=np.array([f"{r.name}/{i}" for i, _, ws in sets for _ in (i, *ws)], object),
                         tilt_real_end=np.array([L.q.tilt_deg(raw(r.eps[i].S[j + k - 1], norm)[6:9]) for i, j in starts]))
                rows.setdefault((r.group, name, k), []).append(f)
        print(f"  {r.name}: {counts[r.name][str(A4['main'])]['used']} falls at k {A4['main']}, {time.time() - t0:.0f} s", flush=True)
        r.eps = None                                                          # keep one recording in memory
    return {q: {c: np.concatenate([g[c] for g in v]) for c in v[0]} for q, v in rows.items()}, counts


def set_ratio(v, w):
    """Fall / mean of its walkers per set; geometric mean pooled and per recording."""
    ids, inv = np.unique(w["set"].astype(str), return_inverse=True)
    lr = np.log(np.bincount(inv, v * w["fall"])) - np.log(np.bincount(inv, v * ~w["fall"]) / np.bincount(inv, ~w["fall"]))
    rec = np.array([s.rsplit("/", 1)[0] for s in ids])
    b = np.exp(lr[np.random.default_rng(t33.SEED).integers(0, len(lr), (t33.N_BOOT, len(lr)))].mean(1))
    return dict(r=float(np.exp(lr.mean())), ci=t33.ci(b),
                recordings={x: dict(r=float(np.exp(lr[rec == x].mean())), falls=int((rec == x).sum())) for x in np.unique(rec)})


def higher(r):
    big = [x["r"] for x in r["recordings"].values() if x["falls"] >= A4["min_falls"]]
    if len(big) < 2:
        return f"TOO FEW ({len(big)} recordings with >= {A4['min_falls']} falls)"
    return "HIGHER" if min(big) >= A4["ratio"] and r["ci"][0] > 1 else "NOT SHOWN"


def score_a4(rows):
    out = {}
    for (g, m, k), w in rows.items():
        f = w["fall"]
        d = detection({c: w[c] for c in ("tilt", "rotation", "joint_speed", "stop")}, dict(u=w["u"]), w["set"],
                      np.unique(w["rec"].astype(str), return_inverse=True)[1], lambda tr: f, "simple+{}")
        q = {c: set_ratio(w[c], w) for c in ("u", "u_first", "u_last")}
        e = d["episodes"]
        out.setdefault(g, {}).setdefault(m, {})[str(k)] = dict(
            falls=int(f.sum()), walkers=int((~f).sum()), ratio=q, detection=d, q1=higher(q["u"]),
            q2=finds_more(e["signals"]["u"]["main"], A4["gain"]) if "signals" in e else f"TOO FEW ({e['insufficient']})",
            means={c: [float(w[c][f].mean()), float(w[c][~f].mean())] for c in ("tilt_start", "tilt_end", "tilt_real_end")})
    return out


def text_a4(res, counts, main_model):
    L = ["A4 THE POLICY ACTS ALONE IN THE MODEL (descriptive; limits fixed before the run: docstring)",
         f"falls used at k {A4['main']} / all (walkers): " + "; ".join(
             f"{n} {c[str(A4['main'])]['used']}/{c[str(A4['main'])]['falls']} ({c[str(A4['main'])]['walkers']})" for n, c in counts.items()),
         "u = uncertainty; ratio = falls / same-age walkers [95 %], first step -> last step; found = falls found at the same 10 % alarm limit",
         "(simple = tilt, rotation, joint speed, stop); FA = real false alarms; other rec. = gain when whole recordings are held out"]
    for g, ms in res.items():
        for m, ks in ms.items():
            for k, x in ks.items():
                if m != main_model and int(k) != A4["main"]:
                    continue
                r, d, v = x["ratio"], x["detection"], x["means"]
                L.append(f"{g} {m} k={k}: {x['falls']} falls, {x['walkers']} walkers | u ratio {r['u']['r']:.2f} [{r['u']['ci'][0]:.2f}, "
                         f"{r['u']['ci'][1]:.2f}], {r['u_first']['r']:.2f} -> {r['u_last']['r']:.2f} | tilt of falls: start "
                         f"{v['tilt_start'][0]:.0f}, imagined end {v['tilt_end'][0]:.0f}, real end {v['tilt_real_end'][0]:.0f} deg | Q1 {x['q1']}")
                if "signals" in d["episodes"]:
                    a, b = (d["episodes"]["signals"]["u"][q] for q in ("main", "alone"))
                    o = d["recordings"]
                    o = f"{o['signals']['u']['main']['gain']:+.2f}" if "signals" in o else "n/a"
                    L.append(f"    found: simple {a['det_simple']:.2f}, u alone {b['det']:.2f}, both {a['det']:.2f} (FA {a['fa_simple']:.2f} / "
                             f"{b['fa']:.2f} / {a['fa']:.2f}); gain {a['gain']:+.2f} [{a['ci'][0]:+.2f}, {a['ci'][1]:+.2f}]; other rec. {o}; "
                             f"u alone finds {b['of_these_found']} of {b['missed_by_simple']} that simple misses | Q2 {x['q2']}")
                else:
                    L.append(f"    Q2 {x['q2']}")
    return L


def head_a4(res, main_model):
    x = res.get("nominal", {}).get(main_model, {}).get(str(A4["main"]))
    return f"A4 {'MAIN' if main_model == 'H24' else 'SECOND'} READING (normal ground, {main_model}, {A4['main']} steps before the fall): " + (
        f"Q1 {x['q1']}; Q2 {x['q2']}" if x else "NO DATA")


# ----------------------------------------------------------------------------- A6

def pool_rows(seg, share, norm):
    """Model inputs (state r - 1, action r) of a fixed share of the episodes of one training pool. The share is taken by a hash of
    the segment name: T23's pools repeat T16's segments under the same names, so the larger pool contains the same rows."""
    out = []
    for name, _, _, envs in manifest_rows(seg):
        if zlib.crc32(name.encode()) / 2 ** 32 >= share:
            continue
        need(int(envs) == 1, f"{seg}/{name}: {envs} robots in one segment")
        d = np.loadtxt(Path(seg) / f"{name}.csv", delimiter=",", dtype=np.float32, ndmin=2)
        out.append(np.hstack([(d[:-1, :45] - norm["state_mean"]) / norm["state_std"], (d[1:, 45:57] - norm["action_mean"]) / norm["action_std"]]))
    need(out, f"{seg}: no segment selected")
    return np.concatenate(out).astype(np.float32)


def manifest_rows(seg):
    lines = (Path(seg) / "manifest.csv").read_text().split("\n")
    need(lines[0] == "name,steps,rows,num_envs", f"{seg}: unexpected segment manifest")
    return [x.split(",") for x in lines[1:] if x]


def near(Q, P, k=A6["near"]):
    """Mean distance of every query row to its k nearest pool rows."""
    import torch
    P = torch.from_numpy(P)
    return np.concatenate([torch.cdist(torch.from_numpy(Q[c:c + CHUNK]), P).topk(min(k, len(P)), largest=False)[0].mean(1).numpy()
                           for c in range(0, len(Q), CHUNK)]).astype(np.float64)


def noisy(sd, L, act, eps, starts, last, scale):
    """[n, 5, 45]: member m = the model with T10's fixed noise m on its state GRU, alone on copy m, at the last step."""
    import torch
    out = []
    for m in range(len(sd.state_heads)):
        p = t10.perturbed(sd, scale, m, t10.RULE["member_seed"])
        p.state_heads, p.auxiliary_heads = (torch.nn.ModuleList([h[m]]) for h in (p.state_heads, p.auxiliary_heads))
        out.append(roll(p, L, act, eps, starts, last)[0][:, 0, -1])
    return np.stack(out, 1)


def errors(X, eps, starts, norm, tilt, h):
    """|tilt error| (deg) and horizontal speed error (m/s) of the mean of the copies at step h, as T10."""
    p, t = raw(X[:, :, h - 1].mean(1), norm), raw(np.stack([eps[i].S[j + h - 1] for i, j in starts]), norm)
    return np.abs(tilt(p[:, 6:9]) - tilt(t[:, 6:9])), np.linalg.norm(p[:, :2] - t[:, :2], axis=-1)


def cues_at(eps, starts, norm, dt, tilt):
    """Simple cues on the last recorded row before the start (command: the one the start action is chosen with)."""
    now = raw(np.stack([eps[i].S[j - 1] for i, j in starts]), norm)
    g, w = now[:, 6:9], now[:, 3:6]
    kg = np.stack([sel.kin_gravity(g, w, q * dt) for q in range(1, A6["h"] + 1)], 1)                # as go2_t10_perturb_check.start_table
    kin = np.maximum(sel.tilt_deg(kg) / sel.TILT_DEG, np.abs(sel.tilt_rate(kg, np.broadcast_to(w[:, None], kg.shape))) / sel.RATE_DEG_S).max(1)
    return dict(tilt=tilt(g), rotation=np.linalg.norm(w, axis=-1), joint_speed=np.linalg.norm(now[:, 21:33], axis=-1), cue_now=sel.cue(now),
                kinematic=kin, command=np.array([np.linalg.norm(eps[i].feat[j, :3]) for i, j in starts], np.float64))


def pick_scale(sd, L, eps, starts, norm):
    """T10's rule: the largest noise whose healthy drift stays below 0.25 x the model's own healthy error at step 8."""
    X = roll(sd, L, None, eps, starts, A6["h"])[0][:, :, -1]
    truth = np.stack([eps[i].S[j + A6["h"] - 1] for i, j in starts])[:, None]
    err, ok = float(((X - truth) ** 2).mean()), np.ones(len(starts), bool)
    drift = [t10.healthy_drift(noisy(sd, L, None, eps, starts, A6["h"], s), X, ok) for s in t10.RULE["grid"]]
    return t10.choose_scale(t10.RULE["grid"], drift, err, t10.RULE["cap"]), dict(healthy_error=err, drift=drift, grid=t10.RULE["grid"])


def run_a6(recs, models, walk, pools, L, t24, t31, norm, state, problems):
    """recs: iterable of Recordings; walk: T23's normal walking windows (scale of the noise, 'elsewhere' region); pools: {model: rows}."""
    scale, info = pick_scale(models["H24"], L, walk.eps, [(i, T - t24.W + 1) for i, T in walk.ends["t23_walking"]], norm)
    if scale is None:
        problems.append("noise: no size passes T10's rule; this signal is left out")
    print(f"  noise size {scale} (healthy error {info['healthy_error']:.3g})", flush=True)
    parts, full = [], []
    for r in recs:
        t0 = time.time()
        if not hasattr(r, "ends"):
            r.ends = t24.window_ends(r.eps, norm)[0]
        W0 = [(i, T - t24.W + 1, k) for k, e in r.ends.items() for i, T in e]
        if not W0:
            continue
        st0 = [x[:2] for x in W0]
        lab = lambda v: dict(kind=np.array([x[2] for x in v]), cluster=np.array([r.eps[x[0]].cluster for x in v], object),
                             rec=np.full(len(v), r.name, object), group=np.full(len(v), r.group, object))
        w = lab(W0)
        for m, sd in models.items():                                          # T30's own arm: the same windows, 50 steps
            X, U, _, _ = roll(sd, L, None, r.eps, st0, t24.W)
            w[f"{m}|u50"], w[f"{m}|tilt50"] = U.sum(-1).mean(1), errors(X, r.eps, st0, norm, L.q.tilt_deg, t24.W)[0]
        full.append(w)
        if r.act is None:
            problems.append(f"{r.name}: only in the T30 check: the policy cannot act alone: {r.why}")
            continue
        pts = [(i, j + m, k) for i, j, k in W0 for m in A6["origins"] if L.q.tilt_deg(raw(r.eps[i].S[j + m - 1], norm)[6:9]) < TILT_MAX]
        if not pts:
            continue
        starts, d = [p[:2] for p in pts], lab(pts)
        d.update({f"cue_{c}": v for c, v in cues_at(r.eps, starts, norm, r.dt, L.q.tilt_deg).items()})
        Q = np.stack([np.r_[r.eps[i].S[j - 1], r.eps[i].A[j]] for i, j in starts]).astype(np.float32)
        gate(t31, models["H24"], L, r.eps, starts, norm, state)
        for m, sd in models.items():
            d[f"{m}|tilt"], d[f"{m}|vxy"] = errors(roll(sd, L, None, r.eps, starts, A6["h"])[0], r.eps, starts, norm, L.q.tilt_deg, A6["h"])
            _, U, SG, _ = roll(sd, L, r.act, r.eps, starts, A6["h"])
            d[f"{m}|heads"], d[f"{m}|sigma"], d[f"{m}|distance"] = U.mean((1, 2)), SG.mean((1, 2)), near(Q, pools[m])
            if scale is not None:
                d[f"{m}|noise"] = noisy(sd, L, r.act, r.eps, starts, A6["h"], scale).std(1, ddof=1).mean(-1).astype(np.float64)
        parts.append(d)
        print(f"  {r.name}: {len(W0)} windows, {len(pts)} start points, {time.time() - t0:.0f} s", flush=True)
        r.eps = None
    cat = lambda v: {c: np.concatenate([x[c] for x in v]) for c in v[0]}
    need(parts, "no recording can be scored", ValueError)
    return cat(parts), cat(full), dict(info, scale=scale)


def score_a6(d, w, t30, scale):
    sigs = [s for s in SIGNALS if s != "noise" or scale is not None]
    after = [m for m in ("refit 1", "refit 2", "refit 3")]
    out = dict(detection={}, drop={}, t30={}, signals={})
    for g in ("x0.30", "nominal"):
        m = (d["group"] == g) & (d["kind"] != "t23_walking")
        te, ve = d["H24|tilt"][m], d["H24|vxy"][m]
        label = lambda tr: (te > np.quantile(te[tr], A6["q"])) | (ve > np.quantile(ve[tr], A6["q"]))
        out["detection"][g] = dict(points=int(m.sum()), **(detection(
            {c[4:]: d[c][m].astype(np.float64) for c in d if c.startswith("cue_")}, {s: d[f"H24|{s}"][m] for s in sigs}, d["cluster"][m],
            np.unique(d["rec"][m].astype(str), return_inverse=True)[1], label, "{}") if m.any() else dict(episodes=dict(insufficient="no point"))))
        q = w["group"] == g
        for r, known in zip(after, T30_KNOWN[g]):
            v = t30.ratio(w[f"{r}|u50"][q], w["H24|u50"][q])
            out["t30"].setdefault(g, {})[r] = dict(here=v and v["median"], logged=known, agrees=bool(v) and abs(v["median"] - known) <= T30_TOL)
    for region in (("x0.30", "walking"), ("x0.30", "recovery"), ("x0.30", "fall"), ("nominal", "t23_walking"), ("nominal", "walking"),
                   ("nominal", "recovery"), ("nominal", "fall")):
        a, b = ((v["group"] == region[0]) & (v["kind"] == region[1]) for v in (d, w))
        if a.any():
            out["drop"]["|".join(region)] = {r: dict(
                error8=ratio_of_means(d[f"{r}|tilt"][a], d["H24|tilt"][a], d["cluster"][a]),
                error50=ratio_of_means(w[f"{r}|tilt50"][b], w["H24|tilt50"][b], w["cluster"][b]),
                **{s: ratio_of_means(d[f"{r}|{s}"][a], d[f"H24|{s}"][a], d["cluster"][a]) for s in sigs}) for r in after}
    main, else_ = out["drop"].get("x0.30|walking", {}), out["drop"].get("nominal|t23_walking", {})
    for hz in ("error8", "error50"):                                           # the second only if the first cannot be read
        better = [r for r in after if r in main and drops(main[r][hz])]
        if len(better) >= A6["refits"]:
            break
    out["improved"] = dict(horizon=hz, refits=better)
    for s in sigs:
        det = {g: finds_more(x["episodes"]["signals"][s]["main"], A6["gain"]) if "signals" in x["episodes"]
               else f"TOO FEW ({x['episodes']['insufficient']})" for g, x in out["detection"].items()}
        if len(better) < A6["refits"]:
            d2 = f"NOT READABLE (the error fell in {len(better)} refits)"
        elif sum(drops(main[r][s]) for r in better) < A6["refits"]:
            d2 = "DOES NOT DROP"
        else:
            d2 = "DROPS EVERYWHERE" if else_ and sum(drops(else_[r][s]) for r in better) >= A6["refits"] else "DROPS"
        out["signals"][s] = dict(finds=det, drop=d2, verdict="PASS" if det["x0.30"] == "FINDS MORE" and d2 == "DROPS" else "NO PASS")
    return out


def text_a6(r, info):
    L = ["A6 WHICH SIGNAL (descriptive; limits fixed before the run: docstring)",
         f"noise size {info['scale']}; error that fell by >= 20 % on x0.30 walking: {r['improved']['horizon']} in {r['improved']['refits'] or 'no refit'}"]
    for g, x in r["detection"].items():
        e, o = x["episodes"], x.get("recordings", {})
        if "signals" not in e:
            L.append(f"{g}: {e['insufficient']}")
            continue
        c = next(iter(e["signals"].values()))["main"]
        L.append(f"{g}: {x['points']} start points, {c['n_pos']} large errors in {c['n_pos_clusters']} episodes; best simple cue "
                 f"({'/'.join(sorted(set(e['best_simple'])))}) finds {c['det_simple']:.2f}, FA {c['fa_simple']:.2f}")
        for s, v in e["signals"].items():
            a, b = v["main"], v["added"]
            ot = f"{o['signals'][s]['main']['gain']:+.2f}" if "signals" in o else "n/a"
            L.append(f"  {s:8s} finds {a['det']:.2f} (FA {a['fa']:.2f}), gain {a['gain']:+.2f} [{a['ci'][0]:+.2f}, {a['ci'][1]:+.2f}], other rec. "
                     f"{ot} | added to the simple cues {b['gain']:+.2f} [{b['ci'][0]:+.2f}, {b['ci'][1]:+.2f}] (FA {b['fa']:.2f}) | "
                     f"{r['signals'][s]['finds'][g]}")
    L.append("after / before the update (refits 1, 2, 3):")
    for n in ("x0.30|walking", "nominal|t23_walking"):
        if n in r["drop"]:
            L.append(f"  {n}: " + "; ".join(f"{q} " + "/".join(f"{v[q]['r']:.2f}" for v in r["drop"][n].values()) for q in next(iter(r["drop"][n].values()))))
    bad = [f"{g} {m} {x['here'] if x['here'] is None else round(x['here'], 3)} (log {x['logged']})" for g, v in r["t30"].items() for m, x in v.items() if not x["agrees"]]
    L.append("T30 check (head spread, 50 steps): " + ("all 6 logged numbers agree" if not bad else "DIFFERENT: " + ", ".join(bad)))
    L += [f"A6 {s:8s} finds: x0.30 {v['finds']['x0.30']}, normal {v['finds']['nominal']}; after new data: {v['drop']} -> {v['verdict']}"
          for s, v in r["signals"].items()]
    L.append("Known (T17): choosing OLD data by the noise signal did not beat random choice. A PASS here does not change that.")
    return L


# ----------------------------------------------------------------------------- binding and main

def load_t30(tools):
    p = Path(tools) / "t30_uncertainty_diag.py"
    need(p.is_file() and sha(p) == T30_SHA, f"{p} is not the pinned t30_uncertainty_diag.py ({T30_SHA[:12]})")
    spec = importlib.util.spec_from_file_location("t30_uncertainty_diag", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def bind_t23(a, L):
    """T30's own binding (every file against the hash its stage recorded, held-out checks): models H24 and refits 1-3, recordings."""
    for p in (a.run, a.fits, a.nominal):
        need(p and Path(allowed(p)).is_dir(), f"no folder {p} (--run, --fits and --nominal are needed)")
    t30 = load_t30(a.tools)
    sc = t30.load_scorer(a.tools)
    t24, t23 = sc.load_tool(a.tools, "t24_fall_replay.py"), sc.load_tool(a.tools, "t23_replay.py")
    sys.path[:0] = LIB                                                        # t24 puts the current folder's library first
    paths, man, _, _, pool25, src28 = t30.bind(a.run, a.fits, None, sc, t24)
    data = t30.data_groups(a.run, man, a.nominal, sc, t24, pool25, src28)
    norm = man["inputs"]["t16_norm"]
    need(sha(norm["path"]) == norm["sha256"], "input t16_norm changed")
    models = {}
    for n in ("H24", "refit 1", "refit 2", "refit 3"):
        models[n], h, nm, _ = L.rp.load_model(allowed(paths[n]), norm["path"], "cpu")
        need(h == H, f"{n}: history {h}")
    return SimpleNamespace(t30=t30, t24=t24, t23=t23, man=man, data=data, norm=nm, models=models, paths={n: str(paths[n]) for n in models})


def bind_pools(run, man, norm):
    """{model: rows}: H24's training data (T16's prepare folder) and refit r's (T23's prepare/r<r>/data), each manifest re-hashed."""
    t16 = man["inputs"]["t16_prepare_manifest"]["path"]
    seg = {"H24": (Path(t16).parent / "segments", json.loads(Path(t16).read_text())["outputs"]["segments_manifest_sha256"])}
    st = json.loads((Path(run) / "status" / "prepare.json").read_text())["outputs"]
    for r in (1, 2, 3):
        rel = f"prepare/r{r}/data/segments"
        seg[f"refit {r}"] = (Path(run) / rel, st.get(f"{rel}/manifest.csv"))
    for n, (p, h) in seg.items():
        need(Path(allowed(p)).is_dir() and h == sha(p / "manifest.csv"), f"{n}: {p}/manifest.csv is not the file its stage recorded")
    share = A6["pool_rows"] / max(sum(int(x[2]) for x in manifest_rows(seg["H24"][0])), 1)
    out = {n: pool_rows(p, share, norm) for n, (p, _) in seg.items()}
    print("  training rows for the distance: " + ", ".join(f"{n} {len(v)}" for n, v in out.items()), flush=True)
    return out


def walk_recording(b, L):
    """T23's normal walking windows as a Recording (T30's own episodes, with their command rows added)."""
    p = b.man["inputs"]["round0"]["path"]
    r = Recording("round 0", p, "nominal", b.norm, L)
    eps, ends = b.t30.t23_walking(b.man, b.norm, b.t23, b.t24)
    tr = L.q.load(p)[0]
    for e in eps:
        s = slice(e.first, e.first + e.L)
        e.cluster = f"round 0/{e.env}/{e.first}"
        e.feat = np.column_stack([tr["command"][s, e.env, :3], np.linalg.norm(tr["next_state"][s, e.env, :2], axis=-1)]).astype(np.float64)
    r.eps, r.ends = eps, dict(t23_walking=ends)
    return r


def main(argv=None):
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument("test", choices=("a4", "a6"))
    pa.add_argument("--tools", required=True, help="folder with the pinned approvals scripts")
    pa.add_argument("--out", required=True, help="new folder")
    pa.add_argument("--run", help="T23 run folder")
    pa.add_argument("--fits", help="T25 fits folder (T30's binding reads it)")
    pa.add_argument("--nominal", help="T24 nominal recordings folder")
    pa.add_argument("--manifest", help="a4 only: T32 lanes_r1.json instead of the T23 folders")
    a = pa.parse_args(argv)
    t0, out, problems, state = time.time(), Path(a.out), [], {}
    try:
        need(not out.exists(), f"{out} exists")
        need(not (a.manifest and a.test == "a6"), "a6 reads T30's windows, not a T32 manifest")
        for f, h in PINS.items():
            need(sha(HERE / f) == h, f"{f} is not the pinned file ({h[:12]})")
        opt = t33.load_opt(a.tools)
        t31 = opt.load_t31(str(Path(a.tools) / "t31_rekap.py"))
        L = opt.lib(str(HERE.parent))
        import torch
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))
        inputs = {}
        if a.manifest:
            lanes, nref = opt.bind(json.loads(Path(allowed(a.manifest)).read_text()))
            t33.check_design(lanes, nref)
            sds, main_model = {}, "own model"
            for l in lanes:
                if l["model"]["sha256"] not in sds:
                    sds[l["model"]["sha256"]], h, norm, _ = L.rp.load_model(l["model"]["path"], nref["path"], "cpu")
                    need(h == H, f"{l['name']}: history {h}")
            inputs = {l["name"]: dict(model=l["model"], recordings=l["recordings"]) for l in lanes}
            recs = ((Recording(f"{l['name']}#{i}", x["path"], "x0.30" if l["friction"] == 0.3 else "nominal", norm, L),
                     {main_model: sds[l["model"]["sha256"]]}) for l in lanes for i, x in enumerate(l["recordings"]))
        else:
            b, main_model = bind_t23(a, L), "H24"
            norm = b.norm
            inputs = dict(models={n: dict(path=p, sha256=sha(p)) for n, p in b.paths.items()},
                          recordings={n: dict(path=str(p), sha256=h, group=g) for g, v in b.data.items() for n, p, h in v})
            recs = ((Recording(n, p, g, norm, L), b.models) for g in ("nominal", "x0.30") for n, p, _ in b.data[g])
        print(f"{a.test}: inputs bound, {time.time() - t0:.0f} s", flush=True)
        if a.test == "a4":
            rows, counts = run_a4(recs, L, t31, norm, state, problems)
            res = score_a4(rows)
            r, T = dict(limits=A4, counts=counts, results=res), text_a4(res, counts, main_model) + [head_a4(res, main_model)]
        else:
            pools, walk = bind_pools(a.run, b.man, norm), walk_recording(b, L)
            d, w, info = run_a6(chain([walk], (x for x, _ in recs)), b.models, walk, pools, L, b.t24, t31, norm, state, problems)
            res = score_a6(d, w, b.t30, info["scale"])
            if not all(x["agrees"] for v in res["t30"].values() for x in v.values()):
                problems.append("the head spread does not repeat T30's logged numbers: do not read A6 before this is explained")
            r, T = dict(limits=A6, noise=info, results=res), text_a6(res, info)
        need(state.get("gate"), "no start was long enough for the gate", Gate)
        T += [f"PROBLEM: {p}" for p in problems]
        out.mkdir(parents=True)
        (out / f"{a.test}.json").write_text(json.dumps(dict(
            label="DESCRIPTIVE", tool_sha256=sha(__file__), common=dict(fa=FA, fa_match=FA_MATCH, min_pos=MIN_POS, history=H, tilt_max=TILT_MAX),
            inputs=inputs, problems=problems, wall_s=time.time() - t0, **r), indent=1, default=float))
        (out / f"{a.test}.txt").write_text("\n".join(T) + "\n")
        print("\n".join(T))
    except Gate as e:
        print(f"{a.test}: GATE: {e}")
        return 3
    except Exception as e:                                                    # the pinned tools have their own Refuse / Bad / Gate
        code = {"Refuse": 2, "Gate": 3}.get(type(e).__name__, 1)
        print(f"{a.test}: {'REFUSED' if code == 2 else 'GATE' if code == 3 else 'FAIL: ' + type(e).__name__}: {e}")
        return code
    print(f"{a.test}: {'PROBLEMS (' + str(len(problems)) + ')' if problems else 'OK'} ({time.time() - t0:.0f} s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
