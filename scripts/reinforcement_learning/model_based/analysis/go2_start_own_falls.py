#!/usr/bin/env python3
"""Same moments from START's own falls (orders 17.17 B). CPU only; writes only --out. go2_same_moments.py does the work: the simulator part, the
model part, the fall, the noise and the checks are its own; this file changes the moments, the walkers and the reading.

moments   every fall of START's six TEST recordings (x0.30, seeds 7307-7312) with one command from 0.5 s before on and 32 rows before that.
          Starts: 0.5 s before (step 25 is the fall) and 9 rows before (step 10). Left out and counted: a start whose command or episode would end
          within its 50 steps, because the test holds the command.
walkers   START ("own"), s2, 7102, 7104, from zero without penalty. 16 runs of 50 steps.
READING   0.5 s before, number 1 = share in the model minus share in the simulator (points), number 2 = model / simulator:
            REAL GAP            START at most -15, interval below 0
            STRONG SUPPORT      real gap, and START at least 15 points lower than 7102 AND 7104, both intervals below 0, number 2 lower than both
            ANY UNKNOWN WALKER  real gap, and START within 5 points of both
            NOT DECIDED         otherwise, or under 20 episodes
Usage: go2_start_own_falls.py pick --recordings DIR --s2 PT --w7102 PT --w7104 PT --free PT --out NEW [--use training: dry run, never for the reading]
       go2_start_own_falls.py score --pick DIR --sim DIR --tools DIR --h24 PT --norm NPZ --out NEW          Exit: as go2_same_moments.py
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import go2_same_moments as sm  # noqa: E402
st, p3, t33, need = sm.st, sm.p3, sm.t33, sm.need

SM_SHA = "e3bf341b9bb6"
START = "c9602925006d"
GIVEN = {"s2": ("s2", "bb9d12414f46"), "7102": ("w7102", "0c745bb6a358"), "7104": ("w7104", "24f4910621f8"), "zero, no penalty": ("free", "228974308ac0")}
WALKERS, UNKNOWN = ("own", *GIVEN), ("7102", "7104")
KINDS = ("0.5 s before", "9 rows before")
SEEDS = dict(test=range(7307, 7313), training=range(7301, 7307))
title = lambda w: "START" if w == "own" else w


def select(z, dt):
    """([(kind, robot, row of the start, first row of the history)], counts)."""
    done, fall, left, age = z["done"], z["terminated"] & ~z["time_out"], z["sim_time_left"], z["sim_episode_length"]
    picks, n = [], dict(falls=int(fall.sum()), no_history=0, new_command=0, ends_too_soon=0, used=0)
    for t, e in zip(*np.nonzero(fall)):
        s = t - 24
        if s < sm.H or done[max(s - sm.H - 1, 0):t, e].any():
            n["no_history"] += 1
        elif (np.diff(left[s - 1:t + 1, e]) > 1e-6).any():
            n["new_command"] += 1
        else:
            ok = [(k, int(e), int(r), int(s - sm.H)) for k, r in zip(KINDS, (s, t - 9))
                  if left[r, e] > (sm.STEPS + 1) * dt and age[r, e] + sm.STEPS < sm.EPISODE]
            n["ends_too_soon"] += len(ok) < 2
            n["used"] += len(ok) == 2
            picks += ok if len(ok) == 2 else []
    return picks, n


def pick(a):
    st.allowed(a.recordings)
    given = {}
    for name, (arg, h) in GIVEN.items():
        path = getattr(a, arg)
        given[name] = dict(path=str(Path(st.allowed(path)).resolve()), sha256=st.sha(path))
        need(given[name]["sha256"].startswith(h), f"{path} is not {name} ({h})")
    out, files, table, total = Path(a.out), [], [], {}
    out.mkdir(parents=True)
    for seed in SEEDS[a.use]:
        name = f"START_x0.30_seed{seed}_{a.use}"
        d = Path(a.recordings) / name
        sha = st.sha(d / "trace.npz")
        need(sha == json.loads((d / "trace.json").read_text())["trace_sha256"], f"{d} is not the file its record names")
        need(json.loads((d / "summary.json").read_text())["use"] == a.use, f"{d} is not marked {a.use}")
        with np.load(d / "trace.npz", allow_pickle=False) as z:
            meta = json.loads(str(z["metadata"]))
            need(meta["checkpoint_sha256"].startswith(START) and meta["seed"] == seed and abs(float(meta["step_dt"]) - 0.02) < 1e-9
                 and abs(((meta.get("friction_shift") or {}).get("factor") or 1) - 0.3) < 1e-6 and meta["policy_noise"] and not meta["push_enabled"]
                 and not any(meta.get(k) for k in ("side_load", "command_list", "branch")), f"{d}: not an ordinary START recording on x0.30")
            picks, n = select(z, 0.02)
            rows = sm.rows_of(z, picks, name) if picks else None
        total = {k: total.get(k, 0) + v for k, v in n.items()}
        print(f"  {name}: {n}")
        if not picks:
            continue
        with np.load(d / "constants.npz", allow_pickle=False) as z:
            rows.update({c: z[c] for c in sm.CONSTANTS})
        own = dict(name="START", path=meta["checkpoint"], sha256=meta["checkpoint_sha256"])
        meta["moments"] = dict(name=name, floor="x0.30", trace_sha256=sha, steps=sm.STEPS, runs=sm.RUNS, seed=None, walkers=dict(own=own, **given))
        f = out / f"{name}.npz"
        np.savez_compressed(f, **rows, metadata=json.dumps(meta))
        busiest = int(np.unique(rows["env"], return_counts=True)[1].max())
        files.append(dict(name=name, file=f.name, sha256=st.sha(f), trace_sha256=sha, floor="x0.30", falls=n["used"], moments=len(picks),
                          sim_steps=len(WALKERS) * sm.RUNS * busiest * sm.STEPS, counts=n))
        table += [dict(id=str(i), kind=str(k)) for i, k in zip(rows["moment_id"], rows["group"])]
    need(files, "no usable fall", ValueError)
    (out / "moments.json").write_text(json.dumps(dict(use=a.use, runs=sm.RUNS, steps=sm.STEPS, files=files, moments=table, counts=total,
        tool_sha256=st.sha(sm.__file__), own_tool_sha256=st.sha(__file__)), indent=1))
    print(f"MOMENTS {len(table)} from {total['used']} of {total['falls']} falls in {len(files)} recordings ({a.use}), {total}, "
          f"sha256 {st.sha(out / 'moments.json')[:12]}; {sum(f['sim_steps'] for f in files)} simulator steps")
    return 0


def compare(d, q):
    """Shares and the two numbers of every walker on the rows q, and START minus each other walker, whole episodes resampled in pairs."""
    cl = d["episode"][q]
    D, inv = t33.draw(cl, np.random.default_rng(t33.SEED))
    total = lambda v: D @ np.bincount(inv, v, D.shape[1])
    cols, ratio = {}, {}
    with np.errstate(invalid="ignore", divide="ignore"):
        for k, w in enumerate(WALKERS):
            cols.update({f"{c}|{w}": d[c][k, q] for c in ("sim", "model", "sim45", "model45", "low")})
            for c in ("", "45"):
                cols[f"gap{c}|{w}"] = cols[f"model{c}|{w}"] - cols[f"sim{c}|{w}"]
            a, b = cols[f"model|{w}"], cols[f"sim|{w}"]
            ratio[w] = np.float64(a.sum()) / b.sum(), total(a) / total(b)
        cols.update({f"lower|{w}": cols["gap|own"] - cols[f"gap|{w}"] for w in WALKERS[1:]})
    out = dict(moments=int(q.sum()), episodes=len(set(cl)))
    for k, v in p3.shares(cols, cl).items():
        c, w = k.split("|")
        out.setdefault(c, {})[w] = v
    num = lambda p, b: dict(p=float(p), ci=t33.ci(b))
    out["ratio"] = {w: num(*v) for w, v in ratio.items()}
    out["lower ratio"] = {w: num(ratio["own"][0] - ratio[w][0], ratio["own"][1] - ratio[w][1]) for w in WALKERS[1:]}
    return out


def reading(x):
    if x["episodes"] < st.MIN_POS:
        few = f"NOT DECIDED (too few: {x['episodes']} episodes < {st.MIN_POS})"
        return dict(gap=few, cause=few)
    g, d, r = x["gap"]["own"], [x["lower"][w] for w in UNKNOWN], [x["lower ratio"][w]["p"] for w in UNKNOWN]
    if not (g["p"] <= -sm.STRONG + 1e-9 and g["ci"][1] < 0):
        return dict(gap="NOT SHOWN", cause="NOT DECIDED (no gap of 15 points on START's own falls)")
    cause = "NOT DECIDED"
    if all(v["p"] <= -sm.STRONG + 1e-9 and v["ci"][1] < 0 for v in d) and all(v < 0 for v in r):
        cause = "STRONG SUPPORT: practice in the model, not 'unknown walker'"
    elif all(abs(v["p"]) <= sm.LITTLE + 1e-9 for v in d):
        cause = "ANY UNKNOWN WALKER DOES IT"
    return dict(gap="REAL GAP", cause=cause)


def results(d):
    table = {k: compare(d, d["kind"] == k) for k in KINDS}
    return dict(table=table, reading=reading(table[KINDS[0]]))


def text(res):
    f = lambda v: f"{100 * v['p']:4.0f} [{100 * v['ci'][0]:.0f}, {100 * v['ci'][1]:.0f}]"
    g = lambda v: f"{v['p']:.2f} [{v['ci'][0]:.2f}, {v['ci'][1]:.2f}]" if v["ci"][0] is not None else "no falls in the simulator"
    T = ["START'S OWN FALLS. Fall within 50 steps: model = tilt over 60 deg or its own stop; simulator = its own rule. % [95 %, whole episodes]",
         "start | walker | simulator | model H24 | number 1, points | number 2, model / simulator || tilt reaches 45 deg: simulator, model, difference "
         "|| simulator falls by height or contact, never over 60 deg"]
    for k, x in res["table"].items():
        T += [f"{k} ({x['moments']}, {x['episodes']} episodes) | {title(w)} | {f(x['sim'][w])} | {f(x['model'][w])} | {f(x['gap'][w])} | {g(x['ratio'][w])} || "
              f"{f(x['sim45'][w])} | {f(x['model45'][w])} | {f(x['gap45'][w])} || {f(x['low'][w])}" for w in WALKERS]
        T += [f"{k} | START minus {w} | number 1 {f(x['lower'][w])} | number 2 {g(x['lower ratio'][w])}" for w in WALKERS[1:]]
    x = res["table"][KINDS[0]]
    return T + [f"Number 1 of START cannot be below {-100 * x['sim']['own']['p']:.0f} points (its falls in the simulator)",
                f"READING, START's gap on its own falls: {res['reading']['gap']}", f"READING, why: {res['reading']['cause']}"]


def score(a):
    listed = json.loads((Path(st.allowed(a.pick)) / "moments.json").read_text())
    need(listed["own_tool_sha256"] == st.sha(__file__), "the moments were picked by another version of this file")
    rc = sm.score(a)
    if listed["use"] != "test":
        print("DRY RUN ON TRAINING RECORDINGS: no reading")
    return rc


def main(argv=None):
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = pa.add_subparsers(dest="mode", required=True)
    for mode, names in (("pick", ("recordings", *(arg for arg, _ in GIVEN.values()))), ("score", ("pick", "sim", "tools", "h24", "norm"))):
        s = sub.add_parser(mode)
        for n in (*names, "out"):
            s.add_argument(f"--{n}", required=True)
        if mode == "pick":
            s.add_argument("--use", choices=SEEDS, default="test")
    a = pa.parse_args(argv)
    keep = {k: getattr(sm, k) for k in ("WALKERS", "BEFORE", "KINDS", "results", "text")}
    vars(sm).update(WALKERS=WALKERS, BEFORE=KINDS, KINDS=KINDS, results=results, text=text)
    try:
        need(st.sha(sm.__file__).startswith(SM_SHA), f"go2_same_moments.py is not {SM_SHA}")
        need(not Path(st.allowed(a.out)).exists(), f"{a.out} exists")
        return dict(pick=pick, score=score)[a.mode](a)
    except Exception as e:                                                    # as go2_same_moments.main()
        code = {"Refuse": 2, "Gate": 3}.get(type(e).__name__, 1)
        print(f"START's own falls: {'REFUSED' if code == 2 else 'GATE' if code == 3 else 'FAIL: ' + type(e).__name__}: {e}")
        return code
    finally:
        vars(sm).update(keep)


if __name__ == "__main__":
    sys.exit(main())
