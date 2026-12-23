#!/usr/bin/env python3
"""EXPLORATORY: written on 23 Dec 2026 AFTER test A6 and table C4 were seen on the real recordings. Do the signals still find large
errors in the moments where the live collector may act? CPU, read only; writes only --out (a new folder). Uses go2_signal_tests.py
and go2_signal_command.py UNCHANGED (pinned). The rule below was fixed before any number of this tool was read.

WHY  C4: "distance" fires in 0.83 / 0.81 of the rows 0-0.5 s after a start (nominal / x0.30) and often just after a command change.
  Its A6 result on x0.30 may only mean "just started" or "command just changed".
ROWS  finished episodes from a physical reset, tilt < 20 deg, 8 more recorded rows for the error, every 30 steps from row 10 (the
  coarse grid of go2_signal_command.py; the signal values come from its own code).
  inside   at least 50 steps after the start AND at least 110 steps after the last command change. The start is not a change here:
           with no change yet, only the 50 steps count.
  outside  the opposite rows (younger than 50 steps, or closer than 110 steps to a change). Printed WITHOUT a verdict.
SIGNALS  distance, heads, noise, unsure, residual. sigma and change are left out: both found no more than chance before.
SIMPLE CUES  A6's, plus time since the start and time since the last command change.
LARGE ERROR, FOLDS, ALARMS, LIMITS  exactly A6 D1, computed on the rows of each table: model H24's error 8 steps ahead on the recorded
  actions above the 90th percentile; 5 episode folds; 10 % false alarms on the other folds; FINDS MORE = >= 5 more of 100 large errors
  than the best simple cue, lower bound > 0, false alarms at most 2 points above, >= 20 episodes with a large error.
MAIN READING  x0.30, inside. Normal ground is printed beside it.

OPEN POINTS (simplest reading taken)
  a. An alarm means "high", but "just started" is a LOW time. So both times enter as cues in both directions; this can only make the
  test harder. b. Before the first change, the cue "time since the last change" is the time since the start. c. Five signals are read
  without a correction for five tries. d. A signal that depends on time in a way that rises and falls again is not fully covered by
  the time cues. e. The residual's table is fitted on the whole grid of the other episodes, as in C3.

Usage (from /workspace/wt/t23; the wrapper go2_signal_window.sh sets the paths):
  go2_signal_window.py --tools D --out NEW --run T23RUN --fits T25FITS --nominal T24NOMINAL
Exit: 0 done; 1 problems (written and listed) or a failure; 2 refused; 3 gate failed.
"""
import argparse, json, os, sys, time                                          # noqa: E401
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import go2_signal_command as sc                                               # noqa: E402  (hides the GPU)
st, t33, need = sc.st, sc.t33, sc.need

SC_SHA = "a7ad364b5886c9bd3f2ef25718911ead2d56fa3e77f20406b46f3c84c708e78e"   # go2_signal_command.py, as run
AFTER_START, AFTER_CHANGE = 50, 110                                           # steps; the collector's first check and shortest wait
SIGNALS = ("distance", "heads", "noise", "unsure", "residual")


def rows_of(r, sd, pool, L, t31, norm, state, scale):
    """go2_signal_command's grid rows; the coarse ones with 8 more recorded rows also get the A6 error and the cues (others NaN)."""
    d, _ = sc.rows_of(r, dict(H24=sd), pool, L, t31, norm, state, scale, np.random.default_rng(t33.SEED))
    ix = {e.cluster: i for i, e in enumerate(r.eps)}
    s = [(ix[c], int(j)) for c, j in zip(d["cluster"], d["age"])]
    at = np.array([k for k in np.flatnonzero(np.isfinite(d["heads"])) if s[k][1] + sc.STEPS <= r.eps[s[k][0]].L], int)
    need(len(at), f"{r.name}: no row", ValueError)
    s, tilt = [s[k] for k in at], L.q.tilt_deg
    col = {f"cue_{k}": v for k, v in st.cues_at(r.eps, s, norm, r.dt, tilt).items()}
    err = [st.errors(st.roll(sd, L, None, r.eps, x, sc.STEPS)[0], r.eps, x, norm, tilt, sc.STEPS) for x in
           (s[c:c + sc.BATCH] for c in range(0, len(s), sc.BATCH))]
    col["err_tilt"], col["err_vxy"] = (np.concatenate(v) for v in zip(*err))
    for k, v in col.items():
        d[k] = np.full(len(d["age"]), np.nan)
        d[k][at] = v
    return d


def split(d):
    """{"inside", "outside"}: masks of the scored rows."""
    ok = np.isfinite(d["err_tilt"]) & (d["cue_tilt"] < st.TILT_MAX)           # NaN compares False
    no_change = d["since"] == d["age"]                                        # there the start counts as the last change
    live = (d["age"] >= AFTER_START) & (no_change | (d["since"] >= AFTER_CHANGE))
    return dict(inside=ok & live, outside=ok & ~live)


def add_residual(d):
    """As go2_signal_command.score: every episode's table comes from the other folds."""
    fold, d["residual"] = t33.folds_of(d["cluster"]), np.full(len(d["age"]), np.nan)
    for f in np.unique(fold):
        t, k = sc.fit_residual(d["unsure"][fold != f], d["motion"][fold != f]), fold == f
        d["residual"][k] = sc.residual(t, d["unsure"][k], d["motion"][k])


def score(d):
    """d: rows of ONE friction group."""
    add_residual(d)
    out = {}
    for name, m in split(d).items():
        if not m.any():
            out[name] = dict(rows=0, detection=dict(episodes=dict(insufficient="no row")))
            continue
        e = {k: v[m] for k, v in d.items()}
        cues = {k[4:]: e[k].astype(np.float64) for k in e if k.startswith("cue_")}
        for k, n in (("age", "time_since_start"), ("since", "time_since_change")):
            cues[n], cues[f"{n}_short"] = e[k].astype(np.float64), -e[k].astype(np.float64)
        q = lambda v, tr: v > np.quantile(v[tr], st.A6["q"])
        sigs = {s: sc.positive(e[s]) if s == "residual" else e[s] for s in SIGNALS if s in e}
        out[name] = dict(rows=int(m.sum()), episodes=len(np.unique(e["cluster"].astype(str))), detection=st.detection(
            cues, sigs, e["cluster"], np.unique(e["rec"].astype(str), return_inverse=True)[1],
            lambda tr: q(e["err_tilt"], tr) | q(e["err_vxy"], tr), "{}"))
    x = out["inside"]["detection"]["episodes"]
    out["verdicts"] = {s: st.finds_more(v["main"], st.A6["gain"]) for s, v in x["signals"].items()} if "signals" in x else {
        "all": f"TOO FEW ({x['insufficient']})"}
    return out


def text(res):
    T = ["SIGNALS WHERE THE COLLECTOR MAY ACT (EXPLORATORY: written after A6 and C4 were seen; rule fixed before this run: docstring)",
         f"inside = >= {AFTER_START} steps after the start and >= {AFTER_CHANGE} after a command change; outside = the opposite rows, no verdict"]
    for g, r in res.items():
        for name in ("inside", "outside"):
            x = r[name]["detection"]["episodes"]
            if "signals" not in x:
                T.append(f"== {g} {name}: {r[name]['rows']} rows: {x['insufficient']}")
                continue
            o, c = r[name]["detection"]["recordings"], next(iter(x["signals"].values()))["main"]
            T.append(f"== {g} {name}: {r[name]['rows']} rows, {r[name]['episodes']} episodes, {c['n_pos']} large errors in {c['n_pos_clusters']} episodes; "
                     f"best simple cue ({'/'.join(sorted(set(x['best_simple'])))}) finds {c['det_simple']:.2f}, FA {c['fa_simple']:.2f}")
            for s, v in x["signals"].items():
                a, b = v["main"], v["added"]
                ot = f"{o['signals'][s]['main']['gain']:+.2f}" if "signals" in o else "n/a"
                T.append(f"  {s:8s} finds {a['det']:.2f} (FA {a['fa']:.2f}), gain {a['gain']:+.2f} [{a['ci'][0]:+.2f}, {a['ci'][1]:+.2f}], other rec. {ot} | "
                         f"added to the simple cues {b['gain']:+.2f} [{b['ci'][0]:+.2f}, {b['ci'][1]:+.2f}] (FA {b['fa']:.2f})")
    return T + [f"WINDOW {g}{' (main)' if g == 'x0.30' else ''}: " + "; ".join(f"{s} {v}" for s, v in r["verdicts"].items()) for g, r in res.items()]


def main(argv=None):
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("tools", "out", "run", "fits", "nominal"):
        pa.add_argument(f"--{k}", required=True, help="as go2_signal_command.py")
    a = pa.parse_args(argv)
    t0, out, problems, state = time.time(), Path(a.out), [], {}
    try:
        need(not Path(st.allowed(out)).exists(), f"{out} exists")
        for f, h in dict(st.PINS, **{"go2_signal_tests.py": sc.ST_SHA, "go2_signal_command.py": SC_SHA}).items():
            need(st.sha(HERE / f) == h, f"{f} is not the pinned file ({h[:12]})")
        opt = t33.load_opt(a.tools)
        t31, L = opt.load_t31(str(Path(a.tools) / "t31_rekap.py")), opt.lib(str(HERE.parent))
        import torch
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))
        b = st.bind_t23(a, L)
        sd, pool, walk, W = b.models["H24"], st.bind_pools(a.run, b.man, b.norm)["H24"], st.walk_recording(b, L), b.t24.W
        scale, _ = st.pick_scale(sd, L, walk.eps, [(i, T - W + 1) for i, T in walk.ends["t23_walking"]], b.norm)
        if scale is None:
            problems.append("noise: no size passes T10's rule; this signal is left out")
        print(f"inputs bound, noise size {scale}, {time.time() - t0:.0f} s", flush=True)
        res, inputs = {}, []
        for g in ("x0.30", "nominal"):
            got = []
            for n, p, h in b.data[g]:
                r = st.Recording(n, p, g, b.norm, L)
                fresh = sum(e.fresh for e in r.eps)
                inputs.append(dict(name=n, path=str(p), sha256=h, group=g, episodes=len(r.eps), from_reset=fresh))
                if r.act is None or not fresh:
                    problems.append(f"{n}: left out: {r.why or 'no episode began at a recorded reset'}")
                    continue
                need(abs(r.dt - 0.02) < 1e-9, f"{n}: step {r.dt} s, the limits are written for 0.02 s")
                got.append(rows_of(r, sd, pool, L, t31, b.norm, state, scale))
                print(f"  {n}: " + ", ".join(f"{k} {int(m.sum())}" for k, m in split(got[-1]).items()) + f" rows, {time.time() - t0:.0f} s", flush=True)
            if got:
                res[g] = score({c: np.concatenate([x[c] for x in got]) for c in got[0]})
            else:
                problems.append(f"{g}: no recording can be scored")
        need(state.get("gate"), "no start was long enough for the gate", st.Gate)
        T = text(res) + [f"PROBLEM: {p}" for p in problems]
        out.mkdir(parents=True)
        (out / "window.json").write_text(json.dumps(dict(
            label="EXPLORATORY: written after A6 and C4 were seen", tool_sha256=st.sha(__file__), signal_command_sha256=SC_SHA, noise_scale=scale,
            model=dict(path=b.paths["H24"], sha256=st.sha(b.paths["H24"])), inputs=inputs, problems=problems, wall_s=time.time() - t0,
            limits=dict(after_start=AFTER_START, after_change=AFTER_CHANGE, a6=st.A6, fa=st.FA, fa_match=st.FA_MATCH, min_pos=st.MIN_POS),
            results=res), indent=1, default=float))
        (out / "window.txt").write_text("\n".join(T) + "\n")
        print("\n".join(T))
    except Exception as e:                                                    # the pinned tools have their own Refuse / Bad / Gate
        code = {"Refuse": 2, "Gate": 3}.get(type(e).__name__, 1)
        print(f"window: {'REFUSED' if code == 2 else 'GATE' if code == 3 else 'FAIL: ' + type(e).__name__}: {e}")
        return code
    print(f"window: {'PROBLEMS (' + str(len(problems)) + ')' if problems else 'OK'} ({time.time() - t0:.0f} s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
