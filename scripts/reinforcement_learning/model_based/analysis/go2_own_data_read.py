#!/usr/bin/env python3
"""Own-data test (orders 17.14 C): the readout of the fits of step_c_fits.sh own0 / own1 / own2. CPU only; writes only --out (a new folder).

Question: does the model show a walker's falls when it has enough tilted data of that walker?
MODELS   H24 and every <arm>_s<seed>/stop/wm_stop.pt in --fits (state layers of the fit, calibrated stop layers).
kept     sum of the tilt change that the model shows in 8 own steps up to 10 rows before the fall / sum of the real change (32 recorded rows, then
         recorded actions; mean of the heads). Falls with 52 rows or more. On the test falls and on the falls of the training pools.
error    tilt after 8 own steps, rmse of every head, then the mean. Recovery: at the largest tilt, 8 rows after the first row of 20 degrees and 8 rows
         after the largest tilt (events of go2_p3_endings.py). Walking: the middle of an episode without a fall, under 20 degrees for 50 rows on both sides.
stops    the model's own stop output on recorded rows (go2_stop_retrain.score): detection = falls stopped in the last 11 rows, false = time-out
         episodes with a stop. s2's test recording is the one that set the stop output of every model.
alone    go2_same_moments.py score, unchanged, on the saved simulator runs: falls within 50 steps from the same moments, before a fall, on x0.30.
         7101 is there the recording's own walker.
upright  go2_upright_pull.py.
INTERVALS 95 %, 2,000 resamples of whole episodes; the same draw for every model.

READING (17.14 C, bar of 17.17 C), fixed before any fit. Numbers of arm 2 are means of the seeds:
  bar = s2's kept on its test falls in the same model minus 0.05; "at the bar" = START and 7101, each apart
  (recovery error: all recovery pieces of START and 7101 together; 7101 has only few)
  test at the bar, s2 0.84 or more, both walkers within 10 points of the simulator, recovery error at most 10 % above H24   missing own tilted data is the cause
  training falls at the bar, test lower                     still data: more different falls
  training falls under 0.75 (mean of the two)               the model does not take them in: network or training
  test 0.75 or more (mean of the two), not at the bar       data are a part; the training versions run on top of arm 2
  The old bar of 0.90 is printed beside, without a verdict. START's simulator line is read on its own falls (--start-own-falls), 0.5 s before;
  without that folder it is not decided. 7101's stays on --same-moments.
  Every line that holds is printed. Arm 2 minus arm 1 (test): +0.15 on average and higher in 3 of 3.
  Both lines are read only with three seeds or more (17.15 A). With one or two the numbers are printed and "no verdict yet, 3 seeds needed".
--more-test: another walker on x0.30 (START's sisters, 17.15 B). Printed beside the others in every table, never part of the reading.

--dose DIR: the folder of go2_own_data_dose.py; --fits then also holds own25_s<seed> / own50_s<seed> (arm 2 with a part of the own falls, orders 17.18 E).
         Instead of the reading: 0, 25, 50 and 100 % of the own falls side by side, START and 7101 apart. One seed, description only, no verdict.
--fits may be a folder of links <arm>_s<seed> into several fits folders.

Usage: go2_own_data_read.py --fits DIR --pools DIR --h24 PT --norm NPZ --out NEW [--same-moments DIR --tools DIR] [--start-own-falls DIR --tools DIR] [--more-pull NAME=FILES] [--more-test NAME=NPZ[,NPZ]] [--dose DIR]
Exit: 0 done, 1 error.
"""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import go2_own_data_pool as P  # noqa: E402
import go2_p3_endings as p3  # noqa: E402
import go2_upright_pull as up  # noqa: E402

H, OWN, LEAD, MIN_FALL = 32, 8, 10, 52
WALKERS = ("START", "7101")                       # the two of the reading; s2 is printed beside them
KINDS = ("fall", "recovery", "walking")
DOSE = ("own25", "own50")


# ----------------------------------------------------------------------------- windows

def windows(S, A, N, fall):
    """[(kind, target row)] of one episode on Z = first state + next states: Z[L] is the last row."""
    L, t = len(S), up.tilt(np.vstack([S[:1], N]))
    out = [("fall", L - LEAD)] if fall and L >= MIN_FALL else []
    for r, end in p3.events(t[1:]):
        if end is not None:
            first, end = r + 1, end + 1
            top = first + int(np.argmax(t[first:end]))
            out += [("recovery", k) for k in (top, first + OWN, top + OWN)]
    m = L // 2 + OWN
    if not fall and m >= 50 and m + 50 <= L and (t[m - 50:m + 50] < p3.TILT).all():
        out.append(("walking", m))
    return [(kind, k) for kind, k in out if H + OWN - 1 <= k <= L]


class Set:
    """The pieces of one walker: 32 recorded states, the actions, the real target state, the episode."""

    def __init__(self):
        self.x = {k: [] for k in KINDS}

    def add(self, eps, name, kinds=KINDS):
        for n, (S, A, N, fall) in enumerate(eps):
            Z = np.vstack([S[:1], N])
            for kind, k in windows(S, A, N, fall):
                if kind in kinds:
                    j = k - OWN                                                        # the last recorded row
                    self.x[kind].append((Z[j - H + 1:j + 1].copy(), A[j - H + 1:j + OWN].copy(), Z[k].copy(), f"{name}/{n}"))

    def pack(self):
        out = {}
        for kind, x in self.x.items():
            if x:
                S, A, T, ep = zip(*x)
                inv = np.unique(ep, return_inverse=True)[1]
                draws = np.random.default_rng(0).multinomial(n := inv.max() + 1, np.full(n, 1 / n), 2000)
                out[kind] = dict(S=np.stack(S), A=np.stack(A), T=np.stack(T), w=np.vstack([np.ones(len(inv)), draws[:, inv]]), episodes=int(n))
        self.x = None
        return out


def score(sd, norm, d):
    """{kept | recovery | walking: values [1 + resamples]} of one walker."""
    out = {}
    for kind, x in d.items():
        real, before = up.tilt(x["T"]), up.tilt(x["S"][:, -1])
        t = up.tilt(up.roll(sd, norm, x["S"], x["A"], OWN)[:, :, -1])                   # [heads, n]
        with np.errstate(invalid="ignore", divide="ignore"):
            if kind == "fall":
                out["kept"] = (x["w"] @ (t.mean(0) - before)) / (x["w"] @ (real - before))
            else:
                out[kind] = np.sqrt((x["w"] @ ((t - real) ** 2).T) / x["w"].sum(1, keepdims=True)).mean(1)
    return out


def stops(sd, norm, path, sr, probe_episodes):
    with np.load(path, allow_pickle=False) as z:
        tr = {k: z[k] for k in ("next_state", "action", "termination_observation", "done", "terminated", "time_out")}
    eps = probe_episodes(tr, norm)
    r = sr.score([h.termination_layers for h in sd.auxiliary_heads], eps, sd, "cpu")
    return np.array([r["detection"] * r["falls"], r["falls"], r["false_stop"] * r["surviving"], r["surviving"]])


def same_moments(paths, folder, tools, norm, out):
    """{model: {walker: {sim, model, gap}}}: go2_same_moments.py score for every model on the same simulator runs."""
    import go2_same_moments as sm
    res, h24 = {}, sm.p3.H24_SHA
    for n, path in paths.items():
        sm.p3.H24_SHA = sm.st.sha(path)                                                # the frozen tool scores one model, named by this constant
        try:
            sm.score(SimpleNamespace(pick=f"{folder}/pick", sim=f"{folder}/sim", tools=tools, h24=path, norm=norm, out=str(out / f"same_moments_{n}")))
        finally:
            sm.p3.H24_SHA = h24
        t = json.loads((out / f"same_moments_{n}/same_moments.json").read_text())["table"]["x0.30, before a fall"]
        res[n] = {w: {c: t[c][k] for c in ("sim", "model", "gap")} for w, k in (("START", "START"), ("7101", "own"), ("s2", "s2"))}
    return res


def start_own(paths, folder, tools, norm, out):
    """{model: START's {sim, model, gap}} on its own falls, 0.5 s before: go2_start_own_falls.py score for every model on the same simulator runs."""
    import go2_start_own_falls as so
    res, p3_ = {}, so.sm.p3
    for n, path in paths.items():
        new, h24 = out / f"start_own_falls_{n}", p3_.H24_SHA
        p3_.H24_SHA = so.st.sha(path)                                                  # as in same_moments()
        try:
            with contextlib.redirect_stdout(io.StringIO()) as said:                    # its text calls every model H24
                rc = so.main(["score", "--pick", f"{folder}/pick", "--sim", f"{folder}/sim", "--tools", tools, "--h24", path, "--norm", norm, "--out", str(new)])
        finally:
            p3_.H24_SHA = h24
        if rc:
            raise SystemExit(f"START's own falls, {n}: {said.getvalue().strip().splitlines()[-1]}")
        t = json.loads((new / "same_moments.json").read_text())["table"][so.KINDS[0]]
        res[n] = {c: t[c]["own"] for c in ("sim", "model", "gap")}
    return res


# ----------------------------------------------------------------------------- reading (numbers in, text out)

def reading(test, train, recovery, gap):
    """test, train: {arm: {walker: {seed: kept}}} (test also s2); recovery: arm 2's error / H24's; gap: {walker: model minus simulator or None} of arm 2."""
    mean = lambda d: float(np.mean(list(d.values())))
    pair = lambda x: {s: float(np.mean([x[w][s] for w in WALKERS])) for s in x[WALKERS[0]]}
    one, two = pair(test["own1"]), pair(test["own2"])
    diff = {s: two[s] - one[s] for s in sorted(set(one) & set(two))}
    T, F = ({w: mean(v) for w, v in x["own2"].items()} for x in (test, train))
    a, b, s2, out, early = mean(two), mean(pair(train["own2"])), T["s2"], [], "no verdict yet, 3 seeds needed"
    bar = s2 - 0.05
    at = lambda x: all(x[w] >= bar - 1e-9 for w in WALKERS)
    few = lambda d: len(d) < 3
    if at(T):
        why = [f"{w} has no simulator share" if g is None else f"{w} is {100 * g:+.0f} points from the simulator" for w, g in gap.items() if g is None or abs(g) > 0.10]
        why += [f"s2 itself is {s2:.2f}, under 0.84"] * (s2 < 0.84 - 1e-9) + [f"the recovery error is {recovery:.2f} times that of H24"] * bool(recovery > 1.10)
        out.append("Missing own tilted data is the cause" if not why else "NOT DECIDED: the test falls are kept, but " + " and ".join(why))
    if at(F) and not at(T):
        out.append("Still data: more different falls")
    if b < 0.75:
        out.append("The model does not take them in: network or training")
    if a >= 0.75 and not at(T):
        out.append("Data are a part. The training versions run on top of arm 2")
    each = lambda x: " and ".join(f"{w} {x[w]:.2f}" for w in WALKERS)
    out = [f"arm 2: test falls {each(T)}, training falls {each(F)}, bar {bar:.2f} (s2 {s2:.2f} minus 0.05) -> "
           + (early if few(two) else " | ".join(out) or "NOT DECIDED: no line of the table holds")]
    if diff:
        m, up_ = mean(diff), sum(v > 0 for v in diff.values())
        text = f"arm 2 minus arm 1 on test falls: {m:+.2f} (" + ", ".join(f"seed {s} {v:+.2f}" for s, v in diff.items()) + ") -> "
        if few(diff):
            text += early
        else:
            text += ("OWN TILTED DATA HELP: +0.15 on average and higher in every seed. Next: arm 2 with natural drawing" if m >= 0.15 and up_ == len(diff)
                     else f"NOT SHOWN: needs +0.15 on average and higher in {len(diff)} of {len(diff)}, higher in {up_}")
        out.append(text)
    said = lambda v: "reached" if v >= 0.90 else "not reached"
    return out + [f"old bar 0.90, no verdict: test falls {a:.2f} {said(a)}, training falls {b:.2f} {said(b)}"]


def own_falls(pools, new):
    """{walker: falls of START and 7101} in the list new.json of one arm; the last number of an episode is its fall label."""
    last = lambda n: float((pools / "parts/tilted_own" / f"{n}.csv").read_text().rstrip().rsplit(",", 1)[1])
    names = json.loads(new.read_text())["tilted"]
    return {w: sum(last(n) > 0.5 for n in names if n.startswith(f"{w}s")) for w in WALKERS}


def dose_table(seed, falls, R, stop, alone, start, pulls, iv, points):
    """0, 25, 50 and 100 % of the own falls side by side; falls {arm: own_falls()}. Numbers only."""
    T = [f"HOW MUCH OWN DATA, seed {seed}: test numbers as above. One seed, description only, no verdict"]
    for w in WALKERS:
        T.append(f"  {w}: its own falls in the new data | kept | recovery error / H24 | walking error / H24 | falls detected, false stops | "
                 + ("alone from its own falls, 0.5 s before" if w == "START" else "alone from the same moments") + ": simulator / model / difference | upright pull at step 1, recoveries (deg/s)")
        for arm in ("H24", "own1", *DOSE, "own2"):
            n = arm if arm == "H24" else f"{arm}_s{seed}"
            if n not in R:
                continue
            x, v = R[n]["test", w], stop[n, w]
            one = start.get(n) if w == "START" else alone.get(n, {}).get(w)
            pull = pulls[w][n].get("recovery")
            T.append(f"  {n:12s} {falls.get(arm, {}).get(w, 0):3d} | {iv(x['kept'])} | " + " | ".join(iv(x[k] / R["H24"]["test", w][k]) if k in x else "none" for k in ("recovery", "walking"))
                     + f" | {v[0] / max(v[1], 1):.2f}, {v[2] / max(v[3], 1):.3f} | {points(one) if one else 'not given'} | "
                     + ("{:+.1f} [{:+.1f}, {:+.1f}]".format(*pull["steps"][min(pull["steps"])]) if pull else "none"))
    return T


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("--fits", "--pools", "--h24", "--norm", "--out"):
        p.add_argument(x, required=True)
    p.add_argument("--same-moments", default=None, help="folder of the finished same-moments test (pick, sim)")
    p.add_argument("--tools", default=None, help="folder of t31_rekap.py, for --same-moments")
    p.add_argument("--start-own-falls", default=None, help="folder of the finished test from START's own falls (pick, sim)")
    p.add_argument("--more-pull", action="append", default=[], help="another walker for the upright table only: name=recordings")
    p.add_argument("--more-test", action="append", default=[], help="another walker in every test table: name=recordings (npz, x0.30, test only)")
    p.add_argument("--dose", default=None, help="folder of go2_own_data_dose.py, for the arms own25 and own50")
    a = p.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists")
    if (a.same_moments or a.start_own_falls) and not a.tools:
        raise SystemExit("--same-moments and --start-own-falls need --tools")
    import torch
    import go2_g0_replay as rp
    import go2_stop_retrain as sr
    from go2_d2_qualify import probe_episodes
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 3)))
    pools = json.loads((Path(a.pools) / "pools.json").read_text())
    more = {w: [P.identity(f) for f in src.split(",")] for w, src in (x.split("=", 1) for x in a.more_test)}
    if set(more) & set(P.WALKERS):
        raise SystemExit("--more-test: START, 7101 and s2 come from the pools")
    P.separate(sum(pools["train"].values(), []), pools["test"] + sum(more.values(), []))
    if a.dose and json.loads((Path(a.dose) / "dose.json").read_text())["pools_sha256"] != P.sha256(Path(a.pools) / "pools.json"):
        raise SystemExit("--dose was not made from these pools")
    paths = {"H24": a.h24}
    for f in sorted(Path(a.fits).glob("own*_s*/stop/reload_ok")):
        d, rec = f.parents[1], json.loads((f.parents[1] / "wm.pt.pilot.json").read_text())
        arm = d.name.split("_s")[0]
        if arm in DOSE and not a.dose:
            raise SystemExit(f"{d.name} needs --dose")
        new = Path(a.dose) / f"arm{arm[3:]}/new.json" if arm in DOSE else Path(a.pools) / f"arm{arm[3]}/new.json"
        if rec["new_segments_sha256"] not in (None, P.sha256(new)) or rec["draws_only"]:
            raise SystemExit(f"{d.name} was not fitted on these pools")
        paths[d.name] = str(d / "stop/wm_stop.pt")
    arms = {arm: [n for n in paths if n.split("_s")[0] == arm] for arm in ("own0", "own1", "own2", "own2n")}
    if not (arms["own1"] and arms["own2"]):
        raise SystemExit("arm 1 and arm 2 are needed")
    seeds = sorted({n.split("_s")[1] for n in paths if n.split("_s")[0] in DOSE})
    if any(f"{arm}_s{s}" not in paths for s in seeds for arm in ("own1", "own2")):
        raise SystemExit("arm 1 and arm 2 of the same seed are needed beside own25 and own50")
    models = {}
    for n, path in paths.items():
        sd, hist, norm, _ = rp.load_model(path, a.norm, "cpu")
        if hist != H:
            raise SystemExit(f"{path}: history {hist}")
        models[n] = sd, norm

    data, pull, stop, count = {}, {}, {}, {}
    who = {h: w for w, h in P.WALKERS.items()}
    floor = lambda r: abs(r["floor"] - P.FLOOR) < 1e-6
    if not all(floor(r) for r in sum(more.values(), [])):
        raise SystemExit(f"--more-test: only recordings on x{P.FLOOR}")
    walkers = [*P.WALKERS, *more]
    for w, r in [(who.get(r["checkpoint_sha256"][:12]), r) for r in pools["test"]] + [(w, r) for w, rs in more.items() for r in rs]:      # one recording in memory at a time
        if w is None or not floor(r):
            continue
        if P.sha256(r["path"]) != r["sha256"]:
            raise SystemExit(f"{r['path']} changed")
        eps = up.episodes(r["path"])
        data.setdefault(("test", w), Set()).add(eps, r["sha256"][:12])
        pull.setdefault(w, []).append(up.starts(eps))
        del eps
        for n, (sd, norm) in models.items():
            stop[n, w] = stop.get((n, w), 0) + stops(sd, norm, r["path"], sr, probe_episodes)
    for w in P.WALKERS:                                                                # the training falls
        f = Path(a.pools) / "parts" / ("tilted_s2" if w == "s2" else "tilted_own") / f"{w}s*.csv"
        data.setdefault(("training", w), Set()).add(up.episodes(str(f)), "pool", ("fall",))
    missing = [w for w in WALKERS if ("test", w) not in data]
    if missing:
        raise SystemExit(f"no test recording of {missing}")
    for x in a.more_pull:
        w, src = x.split("=", 1)
        pull[w] = [up.starts(up.episodes(src))]
    pull = {w: {k: tuple(np.concatenate(c) for c in zip(*(x[k] for x in xs if k in x))) for k in ("recovery", "fall") if any(k in x for x in xs)} for w, xs in pull.items()}
    data = {k: v.pack() for k, v in data.items()}
    if any("fall" not in data.get((part, w), {}) for part in ("test", "training") for w in P.WALKERS):
        raise SystemExit("a walker has no usable fall")
    R = {n: {k: score(sd, norm, d) for k, d in data.items()} for n, (sd, norm) in models.items()}

    alone = same_moments(paths, a.same_moments, a.tools, a.norm, out) if a.same_moments else {}
    start = start_own(paths, a.start_own_falls, a.tools, a.norm, out) if a.start_own_falls else {}

    iv = lambda v: "{:.2f} [{:.2f}, {:.2f}]".format(v[0], *np.nanpercentile(v[1:], [2.5, 97.5]))
    group = lambda arm, f: np.mean([f(n) for n in arms[arm]], 0)
    both = lambda part, k: lambda n: np.mean([R[n][part, w][k] for w in WALKERS], 0)
    T = ["OWN-DATA TEST. Models: " + ", ".join(f"{n} {P.sha256(x)[:12]}" for n, x in paths.items())]
    for part in ("test", "training"):
        T.append(f"KEPT ON {part.upper()} FALLS, 8 own steps [95 %, whole episodes]" + (" (arm 2 trained on START and 7101 of them, arms 0 and 1 on s2" + (", own25 and own50 on a part of both" if seeds else "") + ")" if part == "training" else ""))
        show = [w for w in walkers if "fall" in data.get((part, w), {})]
        T.append("  falls: " + ", ".join(f"{w} {len(data[part, w]['fall']['S'])}" for w in show))
        T += [f"  {n:12s} mean of START and 7101 {iv(both(part, 'kept')(n))} | " + " | ".join(f"{w} {iv(R[n][part, w]['kept'])}" for w in show) for n in paths]
    for k in ("recovery", "walking"):
        show = [w for w in walkers if k in data.get(("test", w), {})]
        T.append(f"{k.upper()}: tilt error after 8 own steps (deg) and its ratio to H24. Pieces / episodes: "
                 + ", ".join(f"{w} {len(data['test', w][k]['S'])}/{data['test', w][k]['episodes']}" for w in show))
        T += [f"  {n:12s} " + " | ".join(f"{w} {iv(v := R[n]['test', w][k])}, x {iv(v / R['H24']['test', w][k])}" for w in show) for n in paths]
    T.append("STOP OUTPUT on recorded test rows: falls detected, false stops")
    T += [f"  {n:12s} " + " | ".join(f"{w} {v[0] / max(v[1], 1):.2f}, {v[2] / max(v[3], 1):.3f}" for w in walkers if (v := stop.get((n, w))) is not None) for n in paths]
    if alone:
        T.append("ALONE FROM THE SAME MOMENTS, x0.30, before a fall: falls in the simulator / in the model / difference (points)")
        T += [f"  {n:12s} " + " | ".join(f"{w} {100 * v['sim']['p']:.0f} / {100 * v['model']['p']:.0f} / {100 * v['gap']['p']:+.0f} [{100 * v['gap']['ci'][0]:+.0f}, {100 * v['gap']['ci'][1]:+.0f}]"
                                         for w, v in x.items()) for n, x in alone.items()]
    else:
        T.append("ALONE FROM THE SAME MOMENTS: not given")
    points = lambda v: f"{100 * v['sim']['p']:.0f} / {100 * v['model']['p']:.0f} / {100 * v['gap']['p']:+.0f} [{100 * v['gap']['ci'][0]:+.0f}, {100 * v['gap']['ci'][1]:+.0f}]"
    T.append("START ALONE FROM ITS OWN FALLS, 0.5 s before" + ("" if seeds else " (this line enters the reading)") + ("" if start else ": not given"))
    T += [f"  {n:12s} START {points(v)}" for n, v in start.items()]
    with contextlib.redirect_stdout(io.StringIO()) as said:
        pulls = up.print_table(pull, models)
    T += said.getvalue().splitlines()
    per_seed = lambda part: {arm: {w: {n.split("_s")[1]: float(R[n][part, w]["kept"][0]) for n in arms[arm]} for w in P.WALKERS} for arm in ("own1", "own2")}
    rec = [w for w in WALKERS if "recovery" in data["test", w]]
    if not rec:
        raise SystemExit("no recovery in the test recordings of START and 7101")
    size = np.array([len(data["test", w]["recovery"]["S"]) for w in rec])
    pooled = lambda n: float(np.sqrt(sum(size * [R[n]["test", w]["recovery"][0] ** 2 for w in rec]) / size.sum()))
    ratio = float(group("own2", pooled)) / pooled("H24")
    gap = {"START": float(np.mean([start[n]["gap"]["p"] for n in arms["own2"]])) if start else None,
           "7101": float(np.mean([alone[n]["7101"]["gap"]["p"] for n in arms["own2"]])) if alone else None}
    d = group("own2", both("test", "kept")) - group("own1", both("test", "kept"))
    E = [f"arm 2 minus arm 1, test falls: {iv(d)}; recovery error of arm 2 / H24 (all pieces of {' and '.join(rec)} together): {ratio:.2f}", *("READING " + x for x in reading(per_seed("test"), per_seed("training"), ratio, gap))]
    if seeds:                                                                          # the reading belongs to the three-seed test alone
        falls = {arm: own_falls(Path(a.pools), (Path(a.dose) / f"arm{arm[3:]}" if arm in DOSE else Path(a.pools) / f"arm{arm[3]}") / "new.json") for arm in ("own1", *DOSE, "own2")}
        E = [t for s in seeds for t in dose_table(s, falls, R, stop, alone, start, pulls, iv, points)]
    print("\n".join(T + E))
    out.mkdir(parents=True, exist_ok=True)
    num = lambda v: [float(v[0]), *(float(x) for x in np.nanpercentile(v[1:], [2.5, 97.5]))]
    (out / "own_data.json").write_text(json.dumps(dict(models={n: dict(path=x, sha256=P.sha256(x)) for n, x in paths.items()}, reading=E, alone=alone, start_own_falls=start, upright=pulls,
        numbers={n: {"|".join(k): {q: num(v) for q, v in d.items()} for k, d in x.items()} for n, x in R.items()}, stops={f"{n}|{w}": v.tolist() for (n, w), v in stop.items()},
        pools_sha256=P.sha256(Path(a.pools) / "pools.json"), tool_sha256=P.sha256(__file__)), indent=1))
    (out / "own_data.txt").write_text("\n".join(T + E) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
