#!/usr/bin/env python3
"""P2: known ground against new ground, with old files. The same episodes, two models: do the signals find large errors better than motion
in the model that does not know these walkers? CPU, read only; writes only --out (a new folder). go2_signal_window.py, go2_signal_command.py
and go2_signal_tests.py are imported unchanged (pinned).

PREDICTION, written before the run: the gain over motion is larger in D6b than in H24.
  If it holds: uncertainty works on new ground, and the side load is the right test.
  If no signal wins in D6b either: these signals are out, and a real ensemble (separately trained models) becomes the main road.

EPISODES  the withheld episodes of T16's twelve recordings (six walkers, normal floor and x0.30). Neither model was fitted on them.
MODELS    H24 was trained on other episodes of these walkers. D6b (with its own normalizer) was trained on two older recordings only.
ROWS      go2_signal_window.py's: "inside" = where the live collector may act, "outside" = the rest. The same rows for both models.
SIGNALS   heads, noise, distance. Each model has its own noise size (T10's rule on the same walking windows) and its own training rows.
SIMPLE CUES  go2_signal_window.py's (A6's motion cues, time since the start, time since the last command change) plus the WALKER (one 0/1
          column per walker).
SCORE     as go2_signal_window.py: large error = this model's own error 8 steps ahead above its 90th percentile; 5 episode folds; 10 % false
          alarms; FINDS MORE = at least 5 more of 100 large errors than the best simple cue, lower bound > 0, equal false alarms.
D6b - H24 difference of the two gains, 2,000 resamples of whole episodes, the same resamples for both models:
          LARGER lower bound > 0; SMALLER upper bound < 0; NOT SHOWN otherwise; NOT COMPARABLE if one model has too few errors or its false
          alarms are not equal.
MAIN READING  x0.30, inside, all six walkers. The other tables are printed beside it.

OPEN POINTS (simplest reading taken)
  a. Each model is scored on its OWN large errors, so the two models are asked about different rows; the share of common ones is printed.
  b. The prediction does not say how many of the three signals must be larger: each is read alone, without a correction for three tries.
  c. "Larger" can also mean "loses less": a signal counts as working on new ground only if it also FINDS MORE in D6b.
  d. A walker that recorded D6b's own training data is NOT new to D6b. So every inside table is printed a second time without those walkers
  (found by the policy hash in D6b's data manifest). e. Episodes cut by the end of a recording are kept, as in the withheld lists.
  f. The models also differ in age, data size and training length; "new ground" is not the only difference.

Usage (from /workspace/wt/t23; the wrapper go2_p2_new_ground.sh sets the paths):
  go2_p2_new_ground.py --tools D --out NEW --run T23RUN --fits T25FITS --nominal T24NOMINAL --d6b D6bRUN --d6b-norm NPZ
Exit: 0 done; 1 problems (written and listed) or a failure; 2 refused; 3 gate failed.
"""
import argparse, json, os, sys, time                                          # noqa: E401
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import go2_signal_window as win                                               # noqa: E402  (hides the GPU)
sc, st, t33, need = win.sc, win.st, win.t33, win.need

WIN_SHA = "f3176d365d2f40e75ccd2f7dd23f84643b7e4551b2dae923b47a347adab05aea"  # go2_signal_window.py, as run
D6B = dict(model="542083726dcc4f5a163cc5e7ba769e28488036de75cc5c9c58b2d0d17264fc4a", data="73ed93f53e61", norm="a3a5c954")
SIGNALS = ("heads", "noise", "distance")
MODELS = ("H24", "D6b")


def alarms(d, m):
    """One model on the rows m: (large errors, {alarm name: rows}, best simple cue per fold)."""
    e = {k: v[m] for k, v in d.items()}
    f = lambda v: v.astype(np.float64)
    cues = {k[4:]: f(e[k]) for k in e if k.startswith("cue_")}
    for k, n in (("age", "time_since_start"), ("since", "time_since_change")):
        cues[n], cues[f"{n}_short"] = f(e[k]), -f(e[k])
    cues.update({f"walker {w}": f(e["walker"] == w) for w in np.unique(e["walker"])})
    q = lambda v, tr: v > np.quantile(v[tr], st.A6["q"])
    return st.crossfit(cues, {s: e[s] for s in SIGNALS if s in e}, t33.folds_of(e["cluster"]), lambda tr: q(e["err_tilt"], tr) | q(e["err_vxy"], tr))


def boot_gain(a, b, y, D, inv):
    s = lambda v: D @ np.bincount(inv, v.astype(np.float64), D.shape[1])
    with np.errstate(invalid="ignore", divide="ignore"):
        return (s(a & y) - s(b & y)) / s(y)


def table(ds, m):
    """ds: {model: rows of one floor}; m: the rows of this table."""
    cl, out = ds["H24"]["cluster"][m], dict(rows=int(m.sum()), episodes=len(set(ds["H24"]["cluster"][m])))
    try:
        need(m.any(), "no row", ValueError)
        got = {n: alarms(d, m) for n, d in ds.items()}
    except ValueError as e:
        return dict(out, insufficient=str(e))
    D, inv = t33.draw(cl, np.random.default_rng(t33.SEED))
    y = {n: g[0] for n, g in got.items()}
    out["common"] = {n: float((y["H24"] & y["D6b"]).sum() / max(y[n].sum(), 1)) for n in MODELS}
    out["models"] = {n: dict(best_simple=picks, error=[float(np.median(ds[n][k][m])) for k in ("err_tilt", "err_vxy")], signals={
        s: {f: st.compare(al[k], al["simple"], y[n], cl) for f, k in (("alone", s), ("added", f"simple+{s}"))} for s in SIGNALS if s in al})
        for n, (_, al, picks) in got.items()}
    out["verdicts"] = {n: {s: st.finds_more(v["alone"], st.A6["gain"]) for s, v in x["signals"].items()} for n, x in out["models"].items()}
    out["difference"] = {}
    for s in SIGNALS:
        if any(s not in out["verdicts"][n] for n in MODELS):
            continue
        r = {}
        for f, k in (("alone", s), ("added", f"simple+{s}")):
            c = t33.ci(np.subtract(*(boot_gain(got[n][1][k], got[n][1]["simple"], y[n], D, inv) for n in ("D6b", "H24"))))
            x = [out["models"][n]["signals"][s][f] for n in MODELS]
            r[f] = dict(gain=x[1]["gain"] - x[0]["gain"], ci=c, verdict="NOT COMPARABLE" if any(
                st.finds_more(v, st.A6["gain"]).startswith(("TOO FEW", "FALSE")) for v in x) else
                "LARGER" if c[0] > 0 else "SMALLER" if c[1] < 0 else "NOT SHOWN")
        out["difference"][s] = r
    return out


def score(ds, known):
    """ds: {model: rows of one floor}, same rows in both; known: walkers that recorded D6b's training data."""
    a, b = (ds[n] for n in MODELS)
    need(all(np.array_equal(a[k], b[k]) for k in ("cluster", "age", "since")), "the two models have different rows", ValueError)
    m, new = win.split(a), ~np.isin(a["walker"], sorted(known))
    return {"inside": table(ds, m["inside"]), "inside, new walkers only": table(ds, m["inside"] & new), "outside": table(ds, m["outside"])}


def text(res, known):
    T = ["P2 KNOWN GROUND (H24) AGAINST NEW GROUND (D6b), the same withheld episodes",
         "prediction, written before the run: the gain over motion is larger in D6b than in H24",
         f"walkers that recorded D6b's own training data (not new to it): {', '.join(sorted(known)) or 'none'}"]
    ci = lambda x: f"{x['gain']:+.2f} [{x['ci'][0]:+.2f}, {x['ci'][1]:+.2f}]"
    for g, r in res.items():
        for name, x in r.items():
            T.append(f"== {g}, {name}: {x['rows']} rows, {x['episodes']} episodes" + (f": {x['insufficient']}" if "insufficient" in x else
                     f"; large errors shared by both models: {x['common']['H24']:.2f} of H24's, {x['common']['D6b']:.2f} of D6b's"))
            for n, v in x.get("models", {}).items():
                c = next(iter(v["signals"].values()))["alone"]
                T.append(f"  {n}: median error {v['error'][0]:.1f} deg, {v['error'][1]:.2f} m/s; {c['n_pos']} large errors in {c['n_pos_clusters']} episodes; "
                         f"best simple cue ({'/'.join(sorted(set(v['best_simple'])))}) finds {c['det_simple']:.2f}, FA {c['fa_simple']:.2f}")
                for s, w in v["signals"].items():
                    T.append(f"    {s:8s} finds {w['alone']['det']:.2f} (FA {w['alone']['fa']:.2f}), gain {ci(w['alone'])} {x['verdicts'][n][s]} | "
                             f"added to the simple cues {ci(w['added'])} (FA {w['added']['fa']:.2f})")
            for s, w in x.get("difference", {}).items():
                T.append(f"  D6b - H24 {s:8s} gain {ci(w['alone'])} {w['alone']['verdict']} | added {ci(w['added'])} {w['added']['verdict']}")
    for g, r in res.items():
        for name, x in r.items():
            if name == "outside":
                continue
            T.append(f"P2 {g}, {name}{' (main)' if (g, name) == ('x0.30', 'inside') else ''}: " + (f"NOT DECIDED ({x['insufficient']})" if "insufficient" in x else
                     "; ".join(f"{s}: gain in D6b {w['alone']['verdict']}, D6b {x['verdicts']['D6b'][s]}, H24 {x['verdicts']['H24'][s]}" for s, w in x["difference"].items())))
    return T


# ----------------------------------------------------------------------------- binding and main

def bind_t16(man):
    """{floor: [(tag, recording, sha256, withheld list)]}: every file against T16's prepare manifest."""
    inp = man["inputs"]["t16_prepare_manifest"]
    p = Path(st.allowed(inp["path"]))
    need(st.sha(p) == inp["sha256"], f"{p} is not the file T23 recorded")
    m, out = json.loads(p.read_text()), {"x0.30": [], "nominal": []}
    for s in m["source_order"]:
        rec, held = m["sources"][s["tag"]], p.parent / s["sub"] / "withheld.json"
        need(st.sha(st.allowed(rec["path"])) == rec["sha256"], f"{rec['path']} is not the recorded file")
        need(st.sha(held) == m["outputs"][f"{s['sub']}_withheld_sha256"], f"{held} is not the recorded file")
        out["x0.30" if s["tag"].startswith("f030") else "nominal"].append((s["tag"], rec["path"], rec["sha256"], held))   # Recording checks the friction
    return out


def bind_d6b(run, norm, data, L):
    """D6b, its normalizer, its training rows, and the policies that recorded its training data."""
    run = Path(st.allowed(run))
    wm, mp, seg = run / "option1/run/d6s_wm_seed2.pt", run / "data/manifest.json", run / "data/segments"
    for p, h in ((wm, D6B["model"]), (mp, D6B["data"]), (Path(st.allowed(norm)), D6B["norm"])):
        need(p.is_file() and st.sha(p).startswith(h), f"{p} is not the logged file ({h[:12]})")
    m = json.loads(mp.read_text())
    need(st.sha(seg / "manifest.csv") == m["outputs"]["segments_manifest_sha256"], f"{seg}/manifest.csv is not the recorded file")
    need(not {s["sha256"] for s in m["sources"].values()} & {h for v in data.values() for _, _, h, _ in v}, "a recording of this test is D6b training data")
    known = {s["checkpoint_sha256"] for s in m["sources"].values()}
    need(None not in known, "D6b's data manifest does not name the policies of its recordings")
    sd, hist, nm, _ = L.rp.load_model(str(wm), str(norm), "cpu")
    need(hist == st.H, f"D6b: history {hist}")
    share = st.A6["pool_rows"] / max(sum(int(x[2]) for x in st.manifest_rows(seg)), 1)
    return SimpleNamespace(sd=sd, norm=nm, pool=st.pool_rows(seg, share, nm), path=str(wm), known={h[:12] for h in known})


def withheld(r, path, held, norm, L):
    """The recording's episodes become its withheld ones (the list is checked against the rule that made it)."""
    tr = L.q.load(path)[0]
    r.eps = [L.rp.Episode(tr, h, norm) for h in L.rp.heldout(tr, held, 0.1, 101)]
    for e in r.eps:
        s = slice(e.first, e.first + e.L)
        e.cluster, e.fresh = f"{r.name}/{e.env}/{e.first}", int(tr["episode_step"][e.first, e.env]) == 1
        e.feat = np.column_stack([tr["command"][s, e.env, :3], np.linalg.norm(tr["next_state"][s, e.env, :2], axis=-1)]).astype(np.float64)
    return r


def main(argv=None):
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("tools", "out", "run", "fits", "nominal", "d6b", "d6b-norm"):
        pa.add_argument(f"--{k}", required=True)
    a = pa.parse_args(argv)
    t0, out, problems = time.time(), Path(a.out), []
    try:
        need(not Path(st.allowed(out)).exists(), f"{out} exists")
        for f, h in dict(st.PINS, **{"go2_signal_tests.py": sc.ST_SHA, "go2_signal_command.py": win.SC_SHA, "go2_signal_window.py": WIN_SHA}).items():
            need(st.sha(HERE / f) == h, f"{f} is not the pinned file ({h[:12]})")
        opt = t33.load_opt(a.tools)
        t31, L = opt.load_t31(str(Path(a.tools) / "t31_rekap.py")), opt.lib(str(HERE.parent))
        import torch
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))
        b = st.bind_t23(a, L)
        data = bind_t16(b.man)
        d6 = bind_d6b(a.d6b, a.d6b_norm, data, L)
        M = dict(H24=SimpleNamespace(sd=b.models["H24"], norm=b.norm, pool=st.bind_pools(a.run, b.man, b.norm)["H24"], path=b.paths["H24"]), D6b=d6)
        for n, m in M.items():
            m.state, walk = {}, st.walk_recording(SimpleNamespace(**dict(vars(b), norm=m.norm)), L)
            m.scale, _ = st.pick_scale(m.sd, L, walk.eps, [(i, T - b.t24.W + 1) for i, T in walk.ends["t23_walking"]], m.norm)
            if m.scale is None:
                problems.append(f"{n}: noise: no size passes T10's rule; this signal is left out")
            print(f"{n}: noise size {m.scale}, {len(m.pool)} training rows, {time.time() - t0:.0f} s", flush=True)
        res, inputs = {}, []
        for g, recs in data.items():
            got = {n: [] for n in MODELS}
            for tag, p, h, held in recs:
                for n, m in M.items():
                    r = withheld(st.Recording(tag, p, g, m.norm, L), p, held, m.norm, L)
                    if r.act is None or not any(e.fresh for e in r.eps):      # the same for both models
                        problems.append(f"{tag} ({n}): left out: {r.why or 'no episode began at a recorded reset'}")
                        continue
                    need(abs(r.dt - 0.02) < 1e-9, f"{tag}: step {r.dt} s, the limits are written for 0.02 s")
                    d = win.rows_of(r, m.sd, m.pool, L, t31, m.norm, m.state, m.scale)
                    with np.load(p, allow_pickle=False) as z:
                        walker = (json.loads(str(z["metadata"])).get("checkpoint_sha256") or "unknown")[:12]
                    got[n].append(dict(d, walker=np.full(len(d["age"]), walker, object)))
                    need(m.state.get("gate"), f"{n}: no start was long enough for the gate", st.Gate)
                inputs.append(dict(name=tag, path=str(p), sha256=h, group=g, episodes=len(r.eps), falls=sum(e.kind == "fall" for e in r.eps),
                                   from_reset=sum(e.fresh for e in r.eps)))
                print(f"  {tag}: {inputs[-1]['episodes']} withheld episodes, {inputs[-1]['falls']} falls, {time.time() - t0:.0f} s", flush=True)
            if all(got.values()):
                res[g] = score({n: {c: np.concatenate([x[c] for x in v]) for c in v[0]} for n, v in got.items()}, d6.known)
            else:
                problems.append(f"{g}: no recording can be scored")
        T = text(res, d6.known) + [f"PROBLEM: {p}" for p in problems]
        out.mkdir(parents=True)
        (out / "new_ground.json").write_text(json.dumps(dict(
            tool_sha256=st.sha(__file__), signal_window_sha256=WIN_SHA, inputs=inputs, problems=problems, wall_s=time.time() - t0, known_walkers=sorted(d6.known),
            models={n: dict(path=str(m.path), sha256=st.sha(m.path), noise_scale=m.scale, training_rows=len(m.pool)) for n, m in M.items()},
            limits=dict(after_start=win.AFTER_START, after_change=win.AFTER_CHANGE, a6=st.A6, fa=st.FA, fa_match=st.FA_MATCH, min_pos=st.MIN_POS),
            results=res), indent=1, default=float))
        (out / "new_ground.txt").write_text("\n".join(T) + "\n")
        print("\n".join(T))
    except Exception as e:                                                    # the pinned tools have their own Refuse / Bad / Gate
        code = {"Refuse": 2, "Gate": 3}.get(type(e).__name__, 1)
        print(f"new ground: {'REFUSED' if code == 2 else 'GATE' if code == 3 else 'FAIL: ' + type(e).__name__}: {e}")
        return code
    print(f"new ground: {'PROBLEMS (' + str(len(problems)) + ')' if problems else 'OK'} ({time.time() - t0:.0f} s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
