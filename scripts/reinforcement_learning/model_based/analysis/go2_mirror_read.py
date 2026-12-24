#!/usr/bin/env python3
"""Readout of the mirror test (orders 17.13 B, RULE-mirror.md). CPU, read only; prints, writes only --out.

  go2_mirror_read.py --fits DIR [DIR DIR] --recordings DIR --restore-7101 trace.npz --h24 wm.pt --norm go2_norm.npz --out NEW.json
--fits: one folder per seed with a/closed_s<seed>/ (old files) and b/closed_s<seed>/ (old files and their mirror copies).
Models: H24, and per seed a and b (stop/wm_stop.pt; if the stop calibration failed, wm.pt with H24's stop layers, and this is said).

WALKERS  main: 7103 and 7104, last versions; second line: 7101 (the restore recording), 7102 (last version), START (the six recordings
         marked "training": no arm trained on them, and the ones marked "test" stay closed for the own-data test). All on x0.30.
Numbers of go2_first_step.py, unchanged: 32 recorded rows of history, recorded actions, five copies, targets and intervals as there.
  kept      share of the real tilt change that the model shows after 8 own steps, 10 rows before a fall; all, left and right falls
            (side: sign of the gravity direction's y at the target row, + = the left side is down)
  recovery  tilt error (rmse, deg) after 8 own steps at the top of a real recovery;   walking: the same in calm walking
  lean      mean of (model - real change of the tilt), degrees per step, first step, input tilt 10-20 and 20-30 deg; tipping or coming back
            is read from the input row only: does its own rotation speed raise the tilt? The model's tilt is that of the mean of the copies
  stops     go2_stop_retrain.score: share of (surviving episode, copy) with a stop = false stops; falls found in the last 11 rows
READING  first seed: gain of kept (b - a), mean of 7103 and 7104, >= +0.05, and walking error (mean of both) at most 10 % higher: two more seeds.
         Otherwise stop. Three seeds: mean gain >= +0.10 and above 0 in 3 of 3: mirror copies repair a part; mean under +0.05: they do not; else not decided.
Exit: 0 done, 1 failure, 2 refused.
"""
import argparse, json, os, sys                                                # noqa: E401
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import go2_first_step as fs                                                   # noqa: E402  (hides the GPU)
need, st = fs.need, fs.st

MAIN, OWN = ("7103", "7104"), 8
NEW = {"7103": ["7103_x0.30_last"], "7104": ["7104_x0.30_last"], "7102": ["7102_x0.30_last"],
       "START": [f"START_x0.30_seed{s}_training" for s in range(7301, 7307)]}
POLICY = {"7101": "def203b9c0c8", "START": fs.fd.START}
KEYS = ("state", "next_state", "action", "done", "terminated", "time_out", "termination_observation")
SIDES = ("all", "left", "right")


def lean(S, P):
    """{(lowest input tilt, tipping?): mask}, and per row the model's minus the real change of the tilt. P [n, copies, 45]."""
    a, b = S[:, -2].astype(np.float64), S[:, -1].astype(np.float64)
    q, t = a.copy(), fs.tilt(a)
    q[:, 6:9] = fs.turn(a[:, 6:9], a[:, 3:6])
    up = fs.tilt(q) > t
    return {(lo, way): (t >= lo) & (t < lo + 10) & (up == way) for lo in (10, 20) for way in (True, False)}, fs.tilt(P.mean(1)) - fs.tilt(b)


def side(S):
    """Which side is down at the last row: 'left' if the gravity direction points to +y."""
    return np.where(S[:, -1, 7] > 0, "left", "right")


def measure(sd, data, norm):
    """{key: numbers (value, resamples)} of one model on one walker's windows."""
    out = {}
    if ("target", "fall") in data:
        S, A, ep = data["target", "fall"]
        for k in SIDES:
            m = np.ones(len(S), bool) if k == "all" else side(S) == k
            if m.any():
                out["kept", k] = fs.before_target(sd, S[m], A[m], ep[m], norm, fs.Boot(ep[m]), (OWN,))["kept"][OWN]
    for name, kind in (("recovery", "top"), ("walking", "walking")):
        if ("target", kind) in data:
            S, A, ep = data["target", kind]
            out[name,] = fs.before_target(sd, S, A, ep, norm, fs.Boot(ep), (OWN,))["rmse"][OWN]
    if ("rows", "all") in data:
        S, A, ep = data["rows", "all"]
        masks, e = lean(S, fs.roll(sd, S, A, 1, norm))
        boot = fs.Boot(ep)
        out.update({("lean", *k): boot.ratio(e * m, m) for k, m in masks.items() if m.any()})
    return out


def reading(gains, walking):
    """The fixed reading of 17.13 B. gains: b - a per seed; walking: error of b / error of a per seed."""
    mean = float(np.mean(gains))
    if len(gains) == 1:
        go = mean >= 0.05 and walking[0] <= 1.10
        return f"FIRST SEED: gain {mean:+.3f} (needed +0.05), walking error x{walking[0]:.2f} (allowed x1.10): " + ("RUN TWO MORE SEEDS" if go else "STOP")
    if len(gains) != 3:
        return f"{len(gains)} SEEDS: no reading was fixed for this number"
    text = "MIRROR COPIES REPAIR A PART" if mean >= 0.10 and min(gains) > 0 else "MIRROR COPIES DO NOT REPAIR" if mean < 0.05 else "NOT DECIDED"
    return f"THREE SEEDS: mean gain {mean:+.3f}, higher in {sum(g > 0 for g in gains)} of 3: {text}"


def recordings(root, restore):
    """[(walker, name, path, policy sha256)]; a new recording counts only with its summary.json."""
    root, out = Path(root), [("7101", "restore", Path(restore), POLICY["7101"])]
    listed = {r["name"]: r for r in json.loads((root / "list.json").read_text())["recordings"]}
    for w, names in NEW.items():
        for n in names:
            if not (root / n / "summary.json").is_file():
                print(f"missing: {n}")
                continue
            r, p = listed[n], root / n / "trace.npz"
            need(r["walker"] == w and len(r["versions"]) == 1, f"{n}: list.json says {r['walker']}, {len(r['versions'])} versions")
            need(st.sha(p) == json.loads((root / n / "summary.json").read_text())["trace_sha256"], f"{p} is not the recorded file")
            need(r["versions"][0]["sha256"].startswith(POLICY.get(w, "")), f"{n}: another policy")
            out.append((w, n, p, r["versions"][0]["sha256"]))
    return out


def load(path, name, policy):
    from pre_reset_transitions import validate_trace
    with np.load(st.allowed(path), allow_pickle=False) as z:
        meta, tr = validate_trace(z), {k: z[k] for k in KEYS}
    need(str(meta["checkpoint_sha256"]).startswith(policy), f"{name}: not its policy")
    need(abs(float((meta.get("friction_shift") or {}).get("factor") or 1) - 0.3) < 1e-6 and abs(float(meta["step_dt"]) - fs.DT) < 1e-9, f"{name}: another floor or step")
    return tr


def models_of(fits, h24):
    """{name: file}; every pair of fits must be one recipe with the same draws."""
    import go2_mirror
    out, note = {"H24": Path(h24)}, []
    for d in fits:
        rec = {arm: sorted(Path(d).glob(f"{arm}/closed_s*/wm.pt.pilot.json")) for arm in "ab"}
        need(all(len(r) == 1 for r in rec.values()), f"{d}: not one fit per arm")
        go2_mirror.pair(rec["a"][0], rec["b"][0])
        s = rec["a"][0].parent.name.split("_s")[1]
        need(f"a {s}" not in out, f"seed {s} twice")
        for arm, (r,) in rec.items():
            p = r.parent / "stop/wm_stop.pt"
            if not p.is_file():
                p = r.parent / "wm.pt"
                note.append(f"{arm} {s}: no stop calibration; its stops are those of H24's stop layers")
            out[f"{arm} {s}"] = p
    return out, note


def stops(sd, eps):
    """(false stops, surviving episodes, found falls, falls) of the model's own stop layers, each episode a mean over the copies."""
    import go2_stop_retrain as sr
    kinds = {k: [e for e in eps if e.kind == k and e.L >= 2] for k in ("time_out", "fall")}
    if not kinds["time_out"] or not kinds["fall"]:
        return np.zeros(4)
    r = sr.score([h.termination_layers for h in sd.auxiliary_heads], eps, sd, "cpu")
    return np.array([r["false_stop"] * r["surviving"], r["surviving"], r["detection"] * r["falls"], r["falls"]])


iv = lambda v: "{:+5.2f} [{:+.2f}, {:+.2f}]".format(v[0], *(np.nan if c is None else c for c in fs.t33.ci(v[1:])))


def text(R, stop, count, sides, seeds):
    """The tables and the reading. R {walker: {model: {key: numbers}}}; stop {(walker, model): 4 sums}."""
    T, res, names = [], {}, ["H24"] + [f"{arm} {s}" for s in seeds for arm in "ab"]
    T.append("MIRROR TEST. a = old files, b = old files and their mirror copies. x0.30, 8 own steps; [95 %, episodes]")
    for w in R:
        T.append(f"{w}{' (main)' if w in MAIN else ''}: falls {count[w]['falls']}, used {sum(sides[w].values())} (left {sides[w]['left']}, right {sides[w]['right']}), "
                 f"recoveries {count[w]['recoveries']}, walking {count[w]['walking']}")
        for m in names:
            r, s = R[w][m], stop[w, m]
            f = lambda *k: iv(r[k]) if k in r else "none"
            T.append(f"  {m:7s} kept {f('kept', 'all')} | left {f('kept', 'left')} | right {f('kept', 'right')} | recovery error {f('recovery')} | walking error {f('walking')}")
            T.append(f"          lean tipping 10-20 {f('lean', 10, True)}, 20-30 {f('lean', 20, True)} | coming back {f('lean', 10, False)}, {f('lean', 20, False)} | "
                     + (f"false stops {s[0] / s[1]:.3f} of {s[1]:.0f}, falls found {s[2] / s[3]:.2f} of {s[3]:.0f}" if s[1] else "stops: none"))
        for s in seeds:
            for k in SIDES:
                if ("kept", k) in R[w]["H24"]:
                    T.append(f"  gain b - a, seed {s}, {k}: {iv(R[w][f'b {s}']['kept', k] - R[w][f'a {s}']['kept', k])}")
    if any(w not in R or ("kept", "all") not in R[w]["H24"] or ("walking",) not in R[w]["H24"] for w in MAIN):
        return T + ["READING: none. 7103 or 7104 has no recording, no fall or no walking"], res
    mean = lambda m, *k: np.mean([R[w][m][k] for w in MAIN], 0)
    res = dict(gains=[float((mean(f"b {s}", "kept", "all") - mean(f"a {s}", "kept", "all"))[0]) for s in seeds],
               walking=[float(mean(f"b {s}", "walking")[0] / mean(f"a {s}", "walking")[0]) for s in seeds])
    for s in seeds:
        T.append(f"MAIN, mean of 7103 and 7104, seed {s}: kept H24 {iv(mean('H24', 'kept', 'all'))} | a {iv(mean(f'a {s}', 'kept', 'all'))} | b {iv(mean(f'b {s}', 'kept', 'all'))} | "
                 f"gain {iv(mean(f'b {s}', 'kept', 'all') - mean(f'a {s}', 'kept', 'all'))}")
    res["reading"] = reading(res["gains"], res["walking"])
    return T + ["READING, " + res["reading"]], res


def run(a):
    import torch
    import go2_d2_qualify as q, go2_g0_replay as rp                           # noqa: E401
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 3)))
    out = Path(a.out)
    need(not out.exists(), f"{out} exists")
    need(st.sha(a.h24).startswith(fs.fd.H24) and st.sha(a.norm).startswith(fs.fd.NORM), "not H24 or not its normalizer")
    files, note = models_of(a.fits, a.h24)
    M = {}
    for n, p in files.items():
        M[n], h, norm, _ = rp.load_model(p, a.norm, "cpu")
        need(h == fs.H, f"{n}: history {h}")
    recs = recordings(a.recordings, a.restore_7101)
    R, stop, count, sides = {}, {}, {}, {}
    for w in ("7103", "7104", "7101", "7102", "START"):
        mine = [r for r in recs if r[0] == w]
        if not mine:
            continue
        win = fs.Windows()
        for _, name, path, policy in mine:
            tr = load(path, name, policy)
            win.add(fs.episodes(tr, name))
            eps = q.probe_episodes(tr, norm)
            for m, sd in M.items():
                stop[w, m] = stop.get((w, m), 0) + stops(sd, eps)
            del tr, eps
        count[w], data = win.counts, win.pack()
        f = side(data["target", "fall"][0]) if ("target", "fall") in data else np.array([])
        sides[w] = {k: int((f == k).sum()) for k in ("left", "right")}
        R[w] = {m: measure(sd, data, norm) for m, sd in M.items()}
        print(f"  {w}: read", flush=True)
    T, res = text(R, stop, count, sides, [n[2:] for n in M if n.startswith("a ")])
    print("\n".join(note + T))
    pair = lambda v: [float(v[0]), *fs.t33.ci(v[1:])]
    out.write_text(json.dumps(dict(
        tool_sha256=st.sha(__file__), first_step_sha256=st.sha(fs.__file__), models={n: dict(path=str(p), sha256=st.sha(p)) for n, p in files.items()},
        recordings=[dict(walker=w, name=n, path=str(p)) for w, n, p, _ in recs], counts=count, sides=sides, stops={f"{w}|{m}": list(map(float, v)) for (w, m), v in stop.items()},
        results={w: {m: {"|".join(map(str, k)): pair(v) for k, v in r.items()} for m, r in d.items()} for w, d in R.items()}, notes=note, **res), indent=1))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fits", nargs="+", required=True)
    for k in ("--recordings", "--restore-7101", "--h24", "--norm", "--out"):
        p.add_argument(k, required=True)
    try:
        run(p.parse_args(argv))
    except Exception as e:                                                    # the reused tools have their own Refuse / Bad / Gate
        code = 2 if type(e).__name__ in ("Refuse", "Bad", "Gate") else 1
        print(f"mirror read: {'REFUSED' if code == 2 else 'FAIL: ' + type(e).__name__}: {e}")
        return code
    print("mirror read: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
