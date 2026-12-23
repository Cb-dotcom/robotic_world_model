#!/usr/bin/env python3
"""Sprint orders C2, C3 and C4, an addition to go2_signal_tests.py (imported UNCHANGED, pinned). Run it AFTER that tool. CPU, read
only; writes only --out (a new folder). DESCRIPTIVE. Everything below was written on 23 Dec 2026, before any real number of it.

SIGNALS (every one is known when the decision before row j is taken; j = rows recorded since the reset)
  motion    T15's cue on the newest state = "motion" of the live collector.
  unsure    PPO's disagreement one step ahead = "unsure" of the live collector (u1).
  change    C2. The policy acts alone in the model for 8 steps (closed loop of the present tool), twice from the same start: with
            the present command and with the next one. Mean disagreement (steps, copies) with the next minus with the present.
            The first action is asked from the policy again in both runs, so equal commands give exactly 0. Can be negative.
  residual  C3. log(unsure) minus its mean, divided by its spread, among rows with a similar motion (20 equal bins of motion).
            Bins, means and spreads come from OTHER episodes (5 episode folds of the present tool), per friction group.
  heads, noise, distance, sigma   as in test A6 of the present tool. C4 only.
ROWS  T24's nominal recordings and the x0.30 probes, model H24, finished episodes that began at a physical reset. Grid: every 10
  steps from row 10 = the collector's distance between checks (motion, unsure, residual), every 30 steps (the others). On
  the grid the next command of "change" is a seeded draw from the collector's 12. History = 32 rows, or all of them when the robot is younger (as test A4).
FIRE  the highest 10 % of the rows of each recording (the present tool's alarm rate; the collector's too: 0.5 per window over 5
  checks). So all signals have exactly the same number of alarms.

C2  At every recorded command change (tilt < 20 deg, 8 rows before and after): old command = the row before, next = the new one.
  "Large error", folds, 10 % alarms and the limits are those of A6 D1: >= 5 more of 100 large errors than the best simple cue, lower
  bound > 0, false alarms not more than 2 points above, >= 20 episodes with a large error. One simple cue is ADDED, which makes the
  test harder: the size of the command change. "unsure" and "residual" stand beside it, with the action before the change.
  A6 D2 (drops by 20 %) CANNOT be applied: a difference has no ratio. The mean before and after the refits is printed, no verdict.
C3  overlap = share of the "unsure" alarms with a "motion" alarm of the same robot within 0.5 s (25 steps), rows from 1.0 s on (the
  collector's first check). chance = the same share for alarms at random rows of the same recording. Rule of the order: overlap
  above 0.5 -> arm "unsure" uses "residual". Main reading: normal ground. The overlap of "residual" is printed beside it.
  WEAKNESS of that rule: with 10 % alarms, scattered independent alarms already overlap 0.41 (5 checks within +-0.5 s). So read the
  share against chance; where the lower bound is not above chance the text says so. The rule itself is applied as ordered.
C4  share of the rows that fire, by time since the start and since the last command change (the start counts as one). 0.10 in every
  bin = the signal does not depend on time. No limit was ordered, so no verdict. The first two bins are never seen by the collector.

PLUG-IN for go2_live_arms.make_signals; the interface is signal(states, actions, command, next_command) -> [n], physical units:
  unsure=make_change(model, normalizer, policy, clip)     or     unsure=make_residual(table, make_unsure(...))
  table = fit_residual(unsure values, motion values), e.g. of the collector's development log. The table in command.json belongs to
  model H24 and these recordings only.

OPEN POINTS (simplest reading taken)
  a. The orders name no horizon for "change": 8 steps, as in A6. b. "More than half" is the share of the unsure alarms; the other
  direction is printed. c. A command change = forward or side command differs, or the turn command jumps by more than 0.1 rad/s: a
  heading controller moves the turn command a little at every step. d. The collector ranks within command, window and check; the
  recordings have continuous commands, so this overlap is without that ranking. Repeat it on the collector's development log.

Usage (from /workspace/wt/t23; the wrapper go2_signal_command.sh sets the paths):
  go2_signal_command.py --tools D --out NEW --run T23RUN --fits T25FITS --nominal T24NOMINAL
Exit: 0 done; 1 problems (written and listed) or a failure; 2 refused; 3 gate failed.
"""
import argparse, json, os, sys, time                                          # noqa: E401
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import go2_signal_tests as st                                                 # noqa: E402  (hides the GPU)
t33, need, H = st.t33, st.need, st.H

ST_SHA = "46fc1d09e46437006eb97ba8588a4cdf655f4b90a44302eba4cf31ac465b86d7"   # go2_signal_tests.py, runs first
COMMANDS = np.array([(f, 0.0, w) for f in (0.0, 0.30, 0.45, 0.60) for w in (-0.4, 0.0, 0.4)], np.float32)   # go2_live_arms.py
STEPS, FIRST, FINE, COARSE, NEAR, LIVE_FIRST, TURN_JUMP, NBIN, BATCH = st.A6["h"], 10, 10, 30, 25, 50, 0.1, 20, 2048
BINS = (0.0, 0.5, 1.0, 2.0, 5.0, 10.0, np.inf)                                # seconds
ORDER = ("motion", "unsure", "residual", "change", *st.SIGNALS)


# ----------------------------------------------------------------------------- signals

def imagine(sd, L, act, hist, cmd):
    """hist: [(states [h, 45], the h - 1 actions between them)] normalized; the policy acts under cmd [n, 3] from now on.
    -> disagreement [n, STEPS], mean over the copies."""
    cmd = np.asarray(cmd, np.float32)
    now = act(np.stack([s[-1] for s, _ in hist]), np.stack([a[-1] for _, a in hist]), cmd)
    eps = [SimpleNamespace(S=s, A=np.concatenate([a[:1], a, now[i:i + 1]]), feat=np.tile(cmd[i], (len(s) + 1, 1)))   # row 0 is never read
           for i, (s, a) in enumerate(hist)]
    return st.roll(sd, L, act, eps, [(i, len(s)) for i, (s, _) in enumerate(hist)], STEPS)[1].mean(1)


def command_change(sd, L, act, hist, present, nxt):
    """(uncertainty with the next command minus with the present one, one-step uncertainty with the present one)."""
    out = []
    for c in range(0, len(hist), BATCH):
        s = slice(c, c + BATCH)
        a, b = (imagine(sd, L, act, hist[s], v[s]) for v in (present, nxt))
        out.append((b.mean(1) - a.mean(1), a[:, 0]))
    return tuple(np.concatenate(v) for v in zip(*out))


def history(eps, starts):
    """The rows before each start and nothing else."""
    return [(eps[i].S[j - h:j], eps[i].A[j - h + 1:j]) for i, j in starts for h in (min(H, j),)]


def make_change(model, normalizer, policy, clip=None, activation="elu"):
    """C2 for the live collector. CPU. policy: the walker's checkpoint; clip: its clip_actions."""
    import torch
    import go2_c0_check as gc
    import go2_g0_replay as rp
    import policy_loop as pl
    sd, h, norm, _ = rp.load_model(st.allowed(model), st.allowed(normalizer), "cpu")
    need(h == H, f"{model}: history {h}, expected {H}")
    pol, build, L = pl.Policy(st.allowed(policy), activation, clip=clip), pl.ObservationBuilder("go2_flat", norm), SimpleNamespace(gc=gc)
    n = lambda v, k: ((np.asarray(v) - norm[f"{k}_mean"]) / norm[f"{k}_std"]).astype(np.float32)

    def act(state, prev, cmd):
        with torch.no_grad():
            return n(pol(build(*(torch.from_numpy(np.ascontiguousarray(v)) for v in (state, prev, cmd)))).numpy(), "action")

    def change(states, actions, command, next_command):
        S, A = n(states, "state"), n(actions, "action")[:, :-1]               # the action taken now is asked again, per command
        return command_change(sd, L, act, list(zip(S, A)), command, next_command)[0]
    return change


def fit_residual(u, m):
    """Table: what motion m explains of the uncertainty u."""
    edges = np.quantile(m, np.arange(1, NBIN) / NBIN)
    b, v = np.searchsorted(edges, m, side="right"), np.log(u)
    need(np.bincount(b, minlength=NBIN).min() >= 5, "too few rows to fit the residual", ValueError)
    return dict(edges=edges.tolist(), mean=[float(v[b == k].mean()) for k in range(NBIN)], std=[float(v[b == k].std()) for k in range(NBIN)])


def residual(t, u, m):
    b = np.searchsorted(t["edges"], m, side="right")
    return (np.log(u) - np.array(t["mean"])[b]) / np.maximum(np.array(t["std"])[b], 1e-12)


def make_residual(table, unsure):
    """C3 for the live collector; unsure: its present signal (go2_live_arms.make_unsure)."""
    return lambda states, actions, command=None, next_command=None: residual(
        table, unsure(states, actions, command, next_command), st.sel.cue(np.asarray(states)[:, -1]))


# ----------------------------------------------------------------------------- statistics

def fire(v, rec):
    """Alarms: the highest 10 % of the rows of each recording, the same number for every signal."""
    out = np.zeros(len(v), bool)
    for r in np.unique(rec):
        ix = np.flatnonzero(rec == r)
        out[ix[np.argsort(v[ix], kind="stable")[len(ix) - round(st.FA * len(ix)):]]] = True
    return out


def near(b, ep, step, d=NEAR):
    """For each row: is there an alarm b of the same episode within d steps?"""
    p = ep * 1_000_000 + step
    q = np.sort(p[b])
    return np.searchsorted(q, p + d, side="right") > np.searchsorted(q, p - d, side="left")


def overlap(u, m, cl, rec, step):
    """Alarms of u against alarms of m on the same rows."""
    ep, a, b = np.unique(cl, return_inverse=True)[1], fire(u, rec), fire(m, rec)
    nb, D = near(b, ep, step), t33.draw(cl, np.random.default_rng(t33.SEED))[0]
    s = lambda v: D @ np.bincount(ep, v, D.shape[1])
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = s(a & nb) / s(a)
    chance = sum(nb[rec == r].mean() * a[rec == r].sum() for r in np.unique(rec)) / a.sum()
    return dict(alarms=[int(a.sum()), int(b.sum())], share=float(nb[a].mean()), ci=t33.ci(boot), chance=float(chance),
                other_way=float(near(a, ep, step)[b].mean()), same_row=float(b[a].mean()))


def by_time(v, d, dt):
    """Share of the rows that fire per time bin; all episodes, and time-outs only (no fall can raise it there)."""
    f, out = fire(v, d["rec"]), {}
    for axis in ("age", "since"):
        b = np.searchsorted(BINS, d[axis] * dt + 1e-9, side="right") - 1
        out[axis] = [dict(rows=int((b == k).sum()), episodes=len(np.unique(d["cluster"][b == k])),
                          **{n: float(f[m].mean()) if m.any() else None for n, m in (("fires", b == k), ("fires_time_outs", (b == k) & ~d["fall"]))})
                     for k in range(len(BINS) - 1)]
    return out


def positive(v):
    """The present tool's statistics want signals > 0 and use their logarithm: same order, log = v / max|v|."""
    return np.exp(v / max(float(np.abs(v).max()), 1e-300))


# ----------------------------------------------------------------------------- rows

def command_times(cmd):
    """(rows where the command changed, steps since the last change) of one episode; its start counts for the second."""
    d = np.abs(np.diff(cmd, axis=0))
    ch = np.r_[False, (d[:, :2] > 1e-6).any(1) | (d[:, 2] > TURN_JUMP)]
    k = np.arange(len(cmd))
    return np.flatnonzero(ch), k - np.maximum.accumulate(np.where(ch, k, 0))


def rows_of(r, models, pool, L, t31, norm, state, scale, rng):
    """(grid rows, command-change rows) of one recording."""
    sd, eps, tilt = models["H24"], r.eps, L.q.tilt_deg
    times = {i: command_times(e.feat[:, :3]) for i, e in enumerate(eps) if e.fresh}
    now = lambda s: st.raw(np.stack([eps[i].S[j - 1] for i, j in s]), norm)
    feat = lambda s, back=0: np.stack([eps[i].feat[j - back, :3] for i, j in s])

    def base(s):
        return dict(cluster=np.array([eps[i].cluster for i, _ in s], object), rec=np.full(len(s), r.name, object), group=np.full(len(s), r.group, object),
                    fall=np.array([eps[i].kind == "fall" for i, _ in s]), age=np.array([j for _, j in s]), since=np.array([times[i][1][j] for i, j in s]),
                    motion=st.sel.cue(now(s)))

    def batches(f, s):
        return np.concatenate([f(s[c:c + BATCH]) for c in range(0, len(s), BATCH)])
    g = [(i, j) for i in times for j in range(FIRST, eps[i].L, FINE)]
    need(g, f"{r.name}: no row", ValueError)
    st.gate(t31, sd, L, eps, g, norm, state)
    d = base(g)
    d["unsure"] = batches(lambda s: st.roll(sd, L, None, eps, s, 1)[1][:, 0, 0], g)
    at = np.flatnonzero((d["age"] - FIRST) % COARSE == 0)
    c = [g[k] for k in at]
    present = feat(c, 1)
    pick = rng.integers(0, len(COMMANDS), len(c))
    same = np.abs(COMMANDS[pick] - present).max(1) < 1e-6
    pick[same] = (pick[same] + 1) % len(COMMANDS)
    col = dict(change=command_change(sd, L, r.act, history(eps, c), present, COMMANDS[pick])[0])

    def two(s):
        _, U, SG, _ = st.roll(sd, L, r.act, eps, s, STEPS)
        return np.column_stack([U.mean((1, 2)), SG.mean((1, 2))])
    col["heads"], col["sigma"] = batches(two, c).T
    col["distance"] = batches(lambda s: st.near(np.stack([np.r_[eps[i].S[j - 1], eps[i].A[j]] for i, j in s]).astype(np.float32), pool), c)
    if scale is not None:
        col["noise"] = batches(lambda s: st.noisy(sd, L, r.act, eps, s, STEPS, scale).std(1, ddof=1).mean(-1), c)
    for k, v in col.items():
        d[k] = np.full(len(g), np.nan)
        d[k][at] = v

    x = [(i, int(j)) for i, (ch, _) in times.items() for j in ch if st.A4["min_hist"] <= j <= eps[i].L - STEPS]
    x = [s for s, t in zip(x, tilt(now(x)[:, 6:9])) if t < st.TILT_MAX] if x else x
    if not x:
        return d, None
    e = base(x)
    e.update({f"cue_{k}": v for k, v in st.cues_at(eps, x, norm, r.dt, tilt).items()}, cue_command_step=np.linalg.norm(feat(x) - feat(x, 1), axis=1))
    for m, model in models.items():
        e[f"{m}|change"], u = command_change(model, L, r.act, history(eps, x), feat(x, 1), feat(x))
        if m == "H24":
            e["unsure"] = u
            e["tilt"], e["vxy"] = st.errors(st.roll(model, L, None, eps, x, STEPS)[0], eps, x, norm, tilt, STEPS)
    return d, e


# ----------------------------------------------------------------------------- results

def score(d, e, dt):
    """d: grid rows, e: command-change rows, both of ONE friction group."""
    cl = d["cluster"].astype(str)
    fold = t33.folds_of(cl)
    of = dict(zip(cl, fold))
    d["residual"], out = np.full(len(cl), np.nan), {}
    if e is not None:
        fe, e["residual"] = np.array([of[c] for c in e["cluster"].astype(str)]), np.full(len(e["age"]), np.nan)
    for f in np.unique(fold):
        t = fit_residual(d["unsure"][fold != f], d["motion"][fold != f])
        for x, k in ((d, fold == f), *(((e, fe == f),) if e is not None else ())):
            x["residual"][k] = residual(t, x["unsure"][k], x["motion"][k])
    out["residual_table"] = fit_residual(d["unsure"], d["motion"])
    live = d["age"] >= LIVE_FIRST
    out["overlap"] = {s: overlap(d[s][live], d["motion"][live], cl[live], d["rec"][live].astype(str), d["age"][live]) for s in ("unsure", "residual")}
    out["arm_unsure_uses"] = "residual" if out["overlap"]["unsure"]["share"] > 0.5 else "unsure"
    out["time"] = {}
    for s in ORDER:
        if s in d:
            m = np.isfinite(d[s])
            out["time"][s] = by_time(d[s][m], {k: d[k][m] for k in ("rec", "cluster", "age", "since", "fall")}, dt)
    if e is None:
        out["detection"] = dict(episodes=dict(insufficient="no command change"))
        return out
    q = lambda v, tr: v > np.quantile(v[tr], st.A6["q"])
    out["detection"] = st.detection({k[4:]: e[k].astype(np.float64) for k in e if k.startswith("cue_")},
                                    dict(change=positive(e["H24|change"]), unsure=e["unsure"], residual=positive(e["residual"])), e["cluster"],
                                    np.unique(e["rec"].astype(str), return_inverse=True)[1], lambda tr: q(e["tilt"], tr) | q(e["vxy"], tr), "{}")
    out["changes"], out["change_mean"] = len(e["age"]), {k[:-7]: float(e[k].mean()) for k in e if k.endswith("|change")}
    return out


def verdicts(r):
    x = r["detection"]["episodes"]
    return {s: st.finds_more(v["main"], st.A6["gain"]) for s, v in x["signals"].items()} if "signals" in x else {"change": f"TOO FEW ({x['insufficient']})"}


def text(res):
    f = lambda v: " -  " if v is None else f"{v:.2f}"
    names = [f"{a:g}-{b:g}" if np.isfinite(b) else f"{a:g}+" for a, b in zip(BINS, BINS[1:])]
    T = ["C2 C3 C4 (descriptive; limits fixed before the run: docstring). Fire = highest 10 % of the rows of each recording."]
    for g, r in res.items():
        T.append(f"== {g}")
        x, o = r["detection"]["episodes"], r["detection"].get("recordings", {})
        if "signals" in x:
            a = x["signals"]["change"]["main"]
            T.append(f"C2 {r['changes']} command changes, {a['n_pos']} large errors in {a['n_pos_clusters']} episodes; best simple cue "
                     f"({'/'.join(sorted(set(x['best_simple'])))}) finds {a['det_simple']:.2f}, FA {a['fa_simple']:.2f}")
            for s, v in x["signals"].items():
                a, b = v["main"], v["added"]
                ot = f"{o['signals'][s]['main']['gain']:+.2f}" if "signals" in o else "n/a"
                T.append(f"  {s:8s} finds {a['det']:.2f} (FA {a['fa']:.2f}), gain {a['gain']:+.2f} [{a['ci'][0]:+.2f}, {a['ci'][1]:+.2f}], other rec. {ot} | "
                         f"added to the simple cues {b['gain']:+.2f} [{b['ci'][0]:+.2f}, {b['ci'][1]:+.2f}] (FA {b['fa']:.2f})")
        if "change_mean" in r:
            T.append("  mean of change (no verdict): " + ", ".join(f"{m} {v:+.4g}" for m, v in r["change_mean"].items()))
        for s, v in r["overlap"].items():
            T.append(f"C3 {s:8s} with motion within 0.5 s: {v['share']:.2f} [{v['ci'][0]:.2f}, {v['ci'][1]:.2f}], chance {v['chance']:.2f}; same row "
                     f"{v['same_row']:.2f}; motion with {s} {v['other_way']:.2f}; alarms {v['alarms'][0]} and {v['alarms'][1]}")
        for axis, title in (("age", "the start"), ("since", "the last command change")):
            T += [f"C4 share of rows that fire by seconds since {title} (0.10 = no dependence; in brackets: time-out episodes only)",
                  "  " + " " * 9 + "".join(f"{n:>13s}" for n in names)]
            T += [f"  {s:9s}" + "".join(f"{f(b['fires']):>6s} ({f(b['fires_time_outs'])})" for b in v[axis]) for s, v in r["time"].items()]
            T += [f"  {k:9s}" + "".join(f"{b[k]:>13d}" for b in r["time"][w][axis]) for k, w in (("rows", "unsure"), ("episodes", "unsure"))]
    for g, r in res.items():
        T.append(f"C2 {g}: " + "; ".join(f"{s} {v}" for s, v in verdicts(r).items()))
        T.append(f"C3 {g}{' (main)' if g == 'nominal' else ''}: overlap {r['overlap']['unsure']['share']:.2f}, chance {r['overlap']['unsure']['chance']:.2f} -> "
                 f"arm \"unsure\" uses {r['arm_unsure_uses']}"
                 f"{' (WARNING: the lower bound is not above chance)' if r['overlap']['unsure']['ci'][0] <= r['overlap']['unsure']['chance'] else ''}")
    return T


def main(argv=None):
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k, h in (("tools", "folder with the pinned approvals scripts"), ("out", "new folder"), ("run", "T23 run folder"), ("fits", "T25 fits folder"),
                 ("nominal", "T24 nominal recordings folder")):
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
        pool, walk, W = st.bind_pools(a.run, b.man, b.norm)["H24"], st.walk_recording(b, L), b.t24.W
        scale, _ = st.pick_scale(b.models["H24"], L, walk.eps, [(i, T - W + 1) for i, T in walk.ends["t23_walking"]], b.norm)
        if scale is None:
            problems.append("noise: no size passes T10's rule; this signal is left out")
        print(f"inputs bound, noise size {scale}, {time.time() - t0:.0f} s", flush=True)
        rng, res, inputs = np.random.default_rng(t33.SEED), {}, []
        cat = lambda v: {c: np.concatenate([x[c] for x in v]) for c in v[0]} if v else None
        for g in ("nominal", "x0.30"):
            got = []
            for n, p, h in b.data[g]:
                r = st.Recording(n, p, g, b.norm, L)
                fresh = sum(e.fresh for e in r.eps)
                inputs.append(dict(name=n, path=str(p), sha256=h, group=g, episodes=len(r.eps), from_reset=fresh, dt=r.dt))
                if r.act is None or not fresh:
                    problems.append(f"{n}: left out: {r.why or 'no episode began at a recorded reset'}")
                    continue
                need(abs(r.dt - 0.02) < 1e-9, f"{n}: step {r.dt} s, the limits are written for 0.02 s")
                got.append(rows_of(r, b.models, pool, L, t31, b.norm, state, scale, rng))
                print(f"  {n}: {len(got[-1][0]['age'])} rows, {0 if got[-1][1] is None else len(got[-1][1]['age'])} command changes, "
                      f"{time.time() - t0:.0f} s", flush=True)
            if got:
                res[g] = score(cat([x for x, _ in got]), cat([y for _, y in got if y is not None]), 0.02)
            else:
                problems.append(f"{g}: no recording can be scored")
        need(state.get("gate"), "no start was long enough for the gate", st.Gate)
        T = text(res) + [f"PROBLEM: {p}" for p in problems]
        out.mkdir(parents=True)
        (out / "command.json").write_text(json.dumps(dict(
            label="DESCRIPTIVE", tool_sha256=st.sha(__file__), signal_tests_sha256=ST_SHA, noise_scale=scale, inputs=inputs, problems=problems,
            models={n: dict(path=p, sha256=st.sha(p)) for n, p in b.paths.items()}, wall_s=time.time() - t0,
            limits=dict(fire=st.FA, steps=STEPS, near=NEAR, first=LIVE_FIRST, bins=BINS[:-1], turn_jump=TURN_JUMP, a6=st.A6),
            results={g: dict(r, verdicts=verdicts(r)) for g, r in res.items()}), indent=1, default=float))
        (out / "command.txt").write_text("\n".join(T) + "\n")
        print("\n".join(T))
    except Exception as e:                                                    # the pinned tools have their own Refuse / Bad / Gate
        code = {"Refuse": 2, "Gate": 3}.get(type(e).__name__, 1)
        print(f"command: {'REFUSED' if code == 2 else 'GATE' if code == 3 else 'FAIL: ' + type(e).__name__}: {e}")
        return code
    print(f"command: {'PROBLEMS (' + str(len(problems)) + ')' if problems else 'OK'} ({time.time() - t0:.0f} s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
