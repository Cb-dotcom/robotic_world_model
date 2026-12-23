#!/usr/bin/env python3
"""Order 14.4: does fresh data of the present walker repair its falls? CPU, read only; writes only --out (a new folder). EXPLORATORY.
Every rule below was written on 23 Dec 2026, before any number of this tool existed on real data.

MODELS   H24, and per block b = 1..6 a pair of refits of H24 with the same seed, updates and fit settings (checked in their records):
           Mixed b   T16's pool + fresh data of START (blocks 1-3: T28 refits r1M-r3M; 4-6: T32 round 1, r1M-r3M)
           Old b     T16's pool only. T28 and T32 made no such model. The six come from the refit stage of the old-data control run of
                     22 Dec, which is still going: only its prepare, refit and retrain folders are read, never its evaluation.
         Each file: the retrain stage's sha256; option1.json names the refit; the refit's record names H24, the normalizer and the
         startup.json of the pool; the pool's manifest has the prepare stage's sha256. Fewer than six pairs: refused, and the text says so.
FALLS    START = policy c9602925006d, x0.30 floor. All recordings that the record stages of T18, T19, T23, T28 and T32 round 1 list.
         A recording is used only if NO model of this test trained on it or set its stop output with it, by sha256 against each model's
         own pool. T28 and T32 trained on slices (half of the robots) of a recording: the whole recording is out. The same recordings
         are used for all six blocks.
KEPT     T26's c(h), computed by the unchanged go2_copy_falls.replay / cell and T26's own script (pinned): falls with >= 82 recorded rows;
         recorded actions; the target row is 10 rows before the fall row; the model sees recorded states until h rows before the target,
         then only its own predictions. kept(h) = 1 + mean(forecast - recorded tilt) / mean(recorded change of the tilt over the h rows).
         h = 8 and 40. err8 = RMSE of the tilt / RMSE of "the tilt stays as it was". kept is a ratio of means: a model that tips the wrong
         falls can also reach a high value, so read err8 beside it. no stop = T24's missed_last11 (recorded actions).
ALONE    START acts alone in the model for 50 steps after 32 recorded rows (go2_signal_tests.roll); the stop output is ignored.
           falls       the 50th step is the fall row (same falls as KEPT)
           recoveries  from the first row with tilt >= 20 deg after 50 calm rows, if 50 calm rows follow later (go2_p3_endings.pick)
           walking     the middle of each time-out episode, if the tilt is below 20 deg for 50 rows on both sides (go2_p3_endings.pick)
         Tips = the imagined tilt reaches 45 deg (on a recovery: a wrong recovery). Healed = a real fall, imagined tilt < 20 deg at step 50.
         Stops = the stop output fires in the 50 steps (on recoveries and walking: false stops). Stop only = it fires, but no 45 deg.
         Each start counts with the share of the model's 5 copies. Tilt error: RMSE (deg) with the recorded actions, steps 40 and 50.
INTERVALS 95 %, 2,000 resamples of whole episodes, the same resamples for every model.

READING  d(b) = kept(8) of Mixed b - kept(8) of Old b; mean over the six blocks.
           fewer than 20 usable falls                                          -> NOT DECIDED
           mean >= +0.15, d(b) > 0 in all six blocks, interval of the mean > 0   -> FRESH DATA REPAIRS PART OF ITS FALLS
           mean < +0.05                                                        -> NOT THE DATA
           anything else                                                       -> NOT DECIDED
         If fewer than 90 % of the real falls or more than 10 % of the real recoveries reach 45 deg in the scored 50 rows, the text
         starts with a warning: then Tips and wrong recoveries do not mean what their names say. KEPT does not depend on it.

LIMITS   Both groups start from H24 and are scored on the same recordings: the interval covers the choice of falls, not chance in
         training. The six Old models also share one pool. Mixed pools add START's walking AND its falls: this test cannot separate them.
         The stop output was set on another recording in each Mixed model (START's) than in the Old ones (s2's): stops are not a fair
         comparison, kept and Tips are. Known before: the advisor's preview (H24 0.30, Mixed 0.59 to 0.72 on 11 START falls).

OPEN POINTS (simplest reading taken)
  a. Tips starts 50 rows before the fall row; falls with < 82 rows have no 32 rows of history there and are only counted.
  b. Recoveries start at the 20 deg row and not 50 rows earlier: otherwise the imagined second ends before the real wobble.
  c. The limits of the 45 deg warning (90 % and 10 %) are not in the orders. d. A recording that only set a stop output is out too.
  e. "START walking rows" = rows of the training episodes without a fall, also those cut by the end of the recording. f. Rotation error (13.3) is not printed.

Usage (the wrapper go2_fresh_data.sh sets the paths): go2_fresh_data.py --tools D --out NEW
Exit: 0 done; 1 a failure; 2 refused; 3 gate failed. Nothing is written unless it is 0.
"""
import argparse, json, os, sys, time                                          # noqa: E401
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import go2_signal_tests as st                                                 # noqa: E402  (hides the GPU)
import go2_copy_falls as cf                                                   # noqa: E402
import go2_p3_endings as p3                                                   # noqa: E402
t33, need = st.t33, st.need

PINS = dict(st.PINS, **{"go2_signal_tests.py": p3.ST_SHA, "go2_copy_falls.py": "e22c64e5773edd1efe25fe06383a639790f973932d0c864fae565205a843a996",
                        "go2_p3_endings.py": "f79b643f966f88ded9b1882e6ff5a52e4b434c3c9400f3a3f2d4cda752b303ac"})
START, H24, NORM = "c9602925006d", "7393a4f2b1d6", "379d11fc16f5"
T28, T32 = "/workspace/wt/t28/logs/p2/t28_retention_1215_1733", "/workspace/wt/t32/logs/p2/t32_repeated_1218_1531/r1"
OLD = "/workspace/wt/t34/logs/p2/t34_control_1222_1226"                       # never on a command line: waiting scripts search for its name
RECORDED = {"T18": "/workspace/wt/t18/logs/p2/t18_dryrun_1205_2357", "T19": "/workspace/wt/t19/logs/p2/t19_replication_1207_0905",
            "T23": "/workspace/wt/t23/logs/p2/t23_restored_1209_1136", "T28": T28, "T32 r1": T32}
BLOCKS = range(1, 7)
FIT_KEYS = ("eligible_forecast", "startup_forecast", "num_mini_batches", "mini_batch_size", "max_grad_norm", "script_sha256", "event_weight",
            "init_sha256", "norm_sha256", "forecast", "iterations", "lr", "seed")                 # what the old-data run itself compared
STEPS, FELL, UP = 50, 45.0, 20.0
GAIN, NONE, MIN_FALLS, REAL_FALLS, REAL_RECOVERIES = 0.15, 0.05, 20, 0.90, 0.10
FALL, RECOVERY, WALKING = p3.FALL, p3.RECOVERY, p3.WALKING


# ----------------------------------------------------------------------------- binding

def read(p):
    return json.loads(Path(st.allowed(p)).read_text())


def done(run, stage):
    """Recorded outputs {relative path: sha256} of a finished stage."""
    p = Path(run) / "status" / f"{stage}.json"
    need(p.is_file(), f"no {p}")
    j = read(p)
    need(j.get("state") == "done", f"{p}: the stage is {j.get('state')}")
    return j["outputs"]


def recorded(run, outs, rel):
    p = Path(st.allowed(Path(run) / rel))
    need(p.is_file() and outs.get(rel) == st.sha(p), f"{p} is not the file its stage recorded")
    return p


def rooted(run, p):
    """Recorded paths are relative to the worktree the run was started in; an absolute one stays."""
    return Path(st.allowed(Path(str(run).split("/logs/p2/")[0]) / p))


def shared(run):
    """{input: (path, sha256)} that every run of this test must share, re-hashed."""
    inp = read(Path(run) / "launch_manifest.json")["inputs"]
    out = {k: (rooted(run, inp[k]["path"]), inp[k]["sha256"]) for k in ("start_policy", "h24_model", "t16_norm", "t16_prepare_manifest")}
    for k, (p, h) in out.items():
        need(p.is_file() and st.sha(p) == h, f"{run}: input {k} changed")
    for k, want in (("start_policy", START), ("h24_model", H24), ("t16_norm", NORM)):
        need(out[k][1].startswith(want), f"{run}: {k} is {out[k][1][:12]}, not {want}")
    return out


def bind_model(run, r, pool, inp):
    """One refit from its run's own records, with the recordings it was fitted on: dict(path, sha256, fit, trained, stop_set_on, manifest)."""
    run = Path(run)
    refit, retrain = done(run, "refit"), done(run, "retrain")
    wm = recorded(run, retrain, f"retrain/r{r}/run/t19u_wm.pt")
    opt = read(recorded(run, retrain, f"retrain/r{r}/run/option1.json"))
    recorded(run, refit, f"refit/r{r}/wm.pt")
    pilot = read(recorded(run, refit, f"refit/r{r}/wm.pt.pilot.json"))
    need(opt["wm_sha256"] == refit[f"refit/r{r}/wm.pt"] and opt.get("chosen_w") is not None, f"{wm} does not come from refit r{r}, or has no stop weight")
    need((pilot["init_sha256"], pilot["norm_sha256"]) == (inp["h24_model"][1], inp["t16_norm"][1]), f"refit r{r} of {run}: not from H24 and T16's normalizer")
    man = read(recorded(run, done(run, "prepare"), f"{pool}/manifest.json"))
    need(pilot["startup_segments_sha256"] == man["outputs"]["startup_json_sha256"], f"refit r{r} of {run} was not fitted on {pool}")
    trained = {s["sha256"]: tag for tag, s in man["sources"].items()}
    if r.endswith("M"):                                                       # the pool names slices; add the recordings they were cut from
        for x in read(recorded(run, done(run, "split"), f"split/r{r[:-1]}/provenance.json"))["slices"].values():
            if x["sha256"] in trained:
                trained[x["source_sha256"]] = trained[x["sha256"]]
    return dict(path=str(wm), sha256=st.sha(wm), fit={k: pilot.get(k) for k in FIT_KEYS}, trained=trained, stop_set_on=opt["calibration_sha256"],
                manifest=man, run=str(run), pool=str(run / pool))


def bind():
    """({name: bound model}, shared inputs). H24 first, then Old 1..6 and Mixed 1..6."""
    inp = shared(T28)
    for run in (T32, OLD):
        need({k: h for k, (_, h) in shared(run).items()} == {k: h for k, (_, h) in inp.items()}, f"{run} started from other files than T28")
    t16 = read(inp["t16_prepare_manifest"][0])
    first = {s["sha256"] for s in t16["sources"].values()}
    out, why = dict(H24=dict(path=str(inp["h24_model"][0]), sha256=inp["h24_model"][1], trained={s["sha256"]: t for t, s in t16["sources"].items()},
                             stop_set_on=None, manifest=t16)), []
    for b in BLOCKS:
        try:
            out[f"Old {b}"] = bind_model(OLD, f"{b}B", "prepare/pool/data", inp)
        except (st.Refuse, KeyError) as e:
            why.append(f"block {b}: {e}")
    need(not why, f"ONLY {len(BLOCKS) - len(why)} OF 6 COMPARABLE OLD-DATA MODELS EXIST, no comparison is made: " + "; ".join(why))
    for b in BLOCKS:
        run, k = (T28, b) if b <= 3 else (T32, b - 3)
        m, o = out.setdefault(f"Mixed {b}", bind_model(run, f"{k}M", f"prepare/r{k}M/data", inp)), out[f"Old {b}"]
        need(m["fit"] == o["fit"], f"block {b}: the two refits differ in their fit settings: {m['fit']} / {o['fit']}")
        need(set(o["trained"]) == first and first < set(m["trained"]), f"block {b}: Old is not T16's pool alone, or Mixed does not contain it")
        need(not start_sources(o["manifest"]) and start_sources(m["manifest"]), f"block {b}: START data in the Old pool, or none in the Mixed pool")
    need(len({m["sha256"] for m in out.values()}) == 13, "two models are the same file")
    return out, inp


def start_sources(man):
    return [t for t, s in man["sources"].items() if str(s["checkpoint_sha256"]).startswith(START)]


# ----------------------------------------------------------------------------- recordings

def recordings(models):
    """Every recording of the record stages with its falls and why it is left out (None = used)."""
    out = []
    for launch, run in RECORDED.items():
        outs = done(run, "record")
        for rel in (x for x in outs if x.endswith(".npz")):
            p, h = recorded(run, outs, rel), outs[rel]
            with np.load(p, allow_pickle=False) as z:
                meta, falls = json.loads(str(z["metadata"])), int((z["terminated"].astype(bool) & ~z["time_out"].astype(bool)).sum())
            fs = meta.get("friction_shift") or {}
            floor = float(fs.get("factor") or 1.0)
            by = {k: [n for n, m in models.items() if v(m)] for k, v in (("trained", lambda m: h in m["trained"]), ("stop", lambda m: h == m["stop_set_on"]))}
            why = (f"training data of {', '.join(by['trained'])}" if by["trained"] else f"set the stop output of {', '.join(by['stop'])}" if by["stop"] else
                   "not START's policy" if not str(meta.get("checkpoint_sha256")).startswith(START) else
                   f"floor x{floor:g}, not a verified x0.30" if floor != 0.3 or not fs.get("verified") else None)
            out.append(dict(name=f"{launch} {rel[len('record/'):-4]}", path=str(p), sha256=h, seed=meta.get("seed"), floor=floor, falls=falls, left_out=why))
    for n, m in models.items():                                               # or a training recording could pass as unused
        got = [x for x in out if x["sha256"] in m["trained"]], [x for x in out if x["sha256"] == m["stop_set_on"]]
        need([len(v) for v in got] == ([2, 1] if n.startswith("Mixed") else [0, 0]), f"{n}: its training recordings are not found in the record stages ({[len(v) for v in got]})")
    need(len({x["sha256"] for x in out}) == len({(x["seed"], x["floor"]) for x in out}) == len(out), "two recordings share a file or a seed on one floor")
    return out


def fresh_counts(m, norm):
    """START's training episodes in one pool, per floor: falls (all, >= 56 and >= 82 segment rows) and episodes without a fall."""
    out = {}
    for tag in start_sources(m["manifest"]):
        s = m["manifest"]["sources"][tag]
        w = Path(m["pool"]) / tag / "withheld.json"
        need(st.sha(w) == m["manifest"]["outputs"][f"{tag}_withheld_sha256"] and st.sha(rooted(m["run"], s["path"])) == s["sha256"], f"{w} or its recording changed")
        eps, floor, _ = cf.load_source(dict(path=str(rooted(m["run"], s["path"])), tag=tag, counts=s["counts"], reset_torque=m["manifest"]["reset_torque"],
                                            withheld={(e["env"], e["first"], e["last"]) for e in read(w)}), norm)
        fall, c0 = [e.rows for e in eps if not e.held and e.kind == "fall"], s["counts"]
        c = out.setdefault(floor, dict(falls=0, falls_56=0, falls_82=0, walking_episodes=0, walking_rows=0))
        for k, v in dict(falls=len(fall), falls_56=sum(r >= 56 for r in fall), falls_82=sum(r >= 82 for r in fall), walking_episodes=c0["training"] - len(fall),
                         walking_rows=c0["segment_rows"] - sum(fall)).items():
            c[k] += v
    return out


# ----------------------------------------------------------------------------- one recording

def outcomes(tilt, LG):
    """tilt (deg) and stop logits [n, copies, 50] of the walker alone -> shares of the copies."""
    tips, stop = (tilt >= FELL).any(-1), (LG > 0).any(-1)                     # logit > 0 = stop probability > 0.5
    return dict(tips=tips.mean(1), healed=(tilt[..., -1] < UP).mean(1), stops=stop.mean(1), stop_only=(stop & ~tips).mean(1))


def score_recording(name, eps, act, sds, norm, L, t24, hr, t31, state):
    """({'kind', 'cluster', 'real'}, {model: columns}), a row per start: falls first (in cf.replay's order), then recoveries and walking."""
    tilt = lambda X: L.q.tilt_deg(st.raw(X, norm)[..., 6:9])
    ends = [(i, e.L - 1) for i, e in enumerate(eps) if e.kind == "fall" and e.L >= t24.H + t24.W]
    s, kind, _ = p3.pick(eps, norm, L.q.tilt_deg)
    keep = [n for n, k in enumerate(kind) if k != FALL]
    starts = [(i, T - STEPS + 1) for i, T in ends] + [s[n] for n in keep]
    if not starts:
        return None
    nf, real = len(ends), tilt(np.stack([eps[i].S[j:j + STEPS] for i, j in starts]))
    base = dict(kind=np.r_[np.full(nf, FALL), kind[keep]].astype(int), cluster=np.array([eps[i].cluster for i, _ in starts], object), real=real.max(1))
    st.gate(t31, sds["H24"], L, eps, starts, norm, state)
    cols = {}
    for m, sd in sds.items():
        d = cf.replay(sd, eps, ends, norm, t24, hr)
        X, _, _, LG = st.roll(sd, L, act, eps, starts, STEPS)
        c = outcomes(tilt(X), LG)
        rec = tilt(st.roll(sd, L, None, eps, starts, STEPS)[0])
        c.update({f"err_{t}": rec[:, :, t - 1] - real[:, t - 1][:, None] for t in (40, 50)})
        nan = lambda v: np.concatenate([v, np.full((len(starts) - nf, *v.shape[1:]), np.nan)])
        if nf:
            true = d["tilt"]
            c.update({f"e{h}": nan(d[f"tilt_40_{h}"] - true[:, 40][:, None]) for h in (8, 40)}, missed=nan(d["missed"].mean(1)))
            base.update({f"D{h}": nan(true[:, 40] - true[:, 40 - h]) for h in (8, 40)})
            cols.setdefault("cell", {})[m] = d
        cols[m] = c
    return base, cols


def join(parts):
    """All recordings: base columns, {model: columns}, {model: cf.replay arrays}. A recording without a fall has no fall columns."""
    base, models = [p[0] for p in parts], [m for m in parts[0][1] if m != "cell"]

    def cat(rows):
        keys = {k: v.shape[1:] for r in rows for k, v in r.items()}
        return {k: np.concatenate([r[k] if k in r else np.full((len(next(iter(r.values()))), *shape), np.nan) for r in rows]) for k, shape in keys.items()}
    return cat(base), {m: cat([p[1][m] for p in parts]) for m in models}, {m: [p[1]["cell"][m] for p in parts if "cell" in p[1]] for m in models}


# ----------------------------------------------------------------------------- numbers

def score(base, cols, cells, hr):
    """Per model the readouts of falls, recoveries and walking; the six block differences and their mean with an interval."""
    D, inv = t33.draw(base["cluster"], np.random.default_rng(t33.SEED))
    total = lambda v, q: D @ np.bincount(inv[q], v[q], D.shape[1])
    fall = base["kind"] == FALL
    n = {k: int((base["kind"] == v).sum()) for k, v in (("falls", FALL), ("recoveries", RECOVERY), ("walking", WALKING))}
    out, boots = {}, {}
    for m, c in cols.items():
        r = out[m] = {}
        for g, q in (("falls", fall), ("recoveries", base["kind"] == RECOVERY), ("walking", base["kind"] == WALKING)):
            if not q.any():
                continue
            with np.errstate(invalid="ignore", divide="ignore"):
                mean = lambda v: dict(v=float(v[q].mean()), ci=t33.ci(total(v, q) / total(np.ones(len(v)), q)))
                r[g] = {k: mean(c[k].astype(float)) for k in ("tips", "healed", "stops", "stop_only")}
                r[g].update({f"tilt_error_{t}": float(np.sqrt((c[f"err_{t}"][q] ** 2).mean(0)).mean()) for t in (40, 50)})      # T26's rmse
                if g == "falls":
                    for h in (8, 40):
                        e = c[f"e{h}"].mean(1)
                        boots[m, h] = 1 + total(e, q) / total(base[f"D{h}"], q)
                        r[g][f"kept{h}"] = dict(v=float(1 + e[q].mean() / base[f"D{h}"][q].mean()), ci=t33.ci(boots[m, h]))
        if fall.any():
            x = cf.cell(cells[m], hr)                                         # the existing definition, on the same falls
            need(x["n"] == n["falls"] and all(abs(x["kept"][cf.T][h] - r["falls"][f"kept{h}"]["v"]) < 1e-6 for h in (8, 40)), f"{m}: kept is not go2_copy_falls' kept", st.Gate)
            r["falls"].update(err8=x["err8"], no_stop=x["missed"])
    res = dict(n=n, episodes=len(set(base["cluster"][fall])), models=out)
    if fall.any():
        d = np.array([out[f"Mixed {b}"]["falls"]["kept8"]["v"] - out[f"Old {b}"]["falls"]["kept8"]["v"] for b in BLOCKS])
        ci = t33.ci(np.mean([boots[f"Mixed {b}", 8] - boots[f"Old {b}", 8] for b in BLOCKS], 0))
        res.update(blocks=d.tolist(), mean=float(d.mean()), ci=ci)
    res["reading"] = reading(res.get("blocks"), res.get("ci"), n["falls"])
    reach = lambda k: float((base["real"][base["kind"] == k] >= FELL).mean()) if (base["kind"] == k).any() else None
    res["reach_45"] = dict(falls=reach(FALL), recoveries=reach(RECOVERY))
    return res


def reading(blocks, ci, n):
    if n < MIN_FALLS:
        return f"NOT DECIDED (only {n} usable falls, {MIN_FALLS} needed)"
    mean = round(float(np.mean(blocks)), 9)                                   # a mean of exactly 0.05 or 0.15 must not fall on the wrong side
    if mean >= GAIN and min(blocks) > 0 and ci[0] > 0:
        return "FRESH DATA REPAIRS PART OF ITS FALLS"
    return "NOT THE DATA" if mean < NONE else "NOT DECIDED"


# ----------------------------------------------------------------------------- text

def warning(r):
    f, c = r["falls"], r["recoveries"]
    bad = ([f"only {100 * f:.0f} % of the real falls reach 45 deg"] if f is not None and f < REAL_FALLS else []) + \
          ([f"{100 * c:.0f} % of the real recoveries reach 45 deg"] if c is not None and c > REAL_RECOVERIES else [])
    return [f"WARNING: {' and '.join(bad)} in the scored 50 rows. Do not read Tips, Stop only or wrong recoveries."] if bad else []


def text(res, recs, pools):
    p = lambda x: "   -" if x is None else f"{100 * x:4.0f}"
    iv = lambda x, f="{:.2f}": (f + " [" + f + ", " + f + "]").format(x["v"], *x["ci"])
    pc = lambda x: f"{100 * x['v']:3.0f} [{100 * x['ci'][0]:.0f}, {100 * x['ci'][1]:.0f}]"
    n, r45, used = res["n"], res["reach_45"], [x for x in recs if not x["left_out"]]
    T = warning(res["reach_45"]) + [
        "FRESH DATA TEST (order 14.4), EXPLORATORY; rules fixed before the run (docstring). START's falls on x0.30.",
        f"real falls that reach 45 deg: {p(r45['falls'])} % of {n['falls']}; real recoveries that do: {p(r45['recoveries'])} % of {n['recoveries']}",
        f"USED {len(used)} recordings, {sum(x['falls'] for x in used)} falls, {n['falls']} of them with >= 82 rows; {n['recoveries']} recoveries, {n['walking']} walking starts",
        "RECORDINGS (name, seed, floor, falls, sha256)"]
    T += [f"  {x['name']:22s} {x['seed']!s:>5s} x{x['floor']:.2f} {x['falls']:4d} {x['sha256'][:12]} " + (f"LEFT OUT: {x['left_out']}" if x["left_out"] else "used") for x in recs]
    T.append("START DATA IN THE POOLS (training episodes; rows of the training segments)")
    T += ["  Old 1-6  no START data (one shared pool)"] if not any(pools[f"Old {b}"] for b in BLOCKS) else []
    for m, floors in pools.items():
        if floors:
            T.append(f"  {m:8s} " + "; ".join(
                f"{f}: {c['falls']} falls ({c['falls_56']} >= 56 rows, {c['falls_82']} >= 82), walking {c['walking_episodes']} episodes, {c['walking_rows']} rows" for f, c in floors.items()))
    order = ["H24", *(f"{g} {b}" for g in ("Old", "Mixed") for b in BLOCKS)]
    if n["falls"]:
        T += [f"FALLS ({n['falls']}). kept after 8 / 40 own steps [95 %] | err8 | tilt error (deg) 10 rows before the fall / at the fall | no stop %"]
        for m in order:
            x = res["models"][m]["falls"]
            T.append(f"  {m:8s} {iv(x['kept8'])} / {iv(x['kept40'])} | {x['err8']:.2f} | {x['tilt_error_40']:4.1f} / {x['tilt_error_50']:4.1f} | {100 * x['no_stop']:3.0f}")
        T.append("FALLS, walker alone, % [95 %]: Tips | Healed | Stop only | stops")
        T += [f"  {m:8s} " + " | ".join(pc(res["models"][m]["falls"][k]) for k in ("tips", "healed", "stop_only", "stops")) for m in order]
    for g, name in (("recoveries", "RECOVERIES, walker alone, %: wrong recoveries"), ("walking", "WALKING, walker alone, %: tips over")):
        if n[g]:
            T.append(f"{name} | false stops | tilt error (deg) at step 50, recorded actions ({n[g]} starts)")
            T += [f"  {m:8s} {pc(x['tips'])} | {pc(x['stops'])} | {x['tilt_error_50']:4.1f}" for m in order for x in [res["models"][m][g]]]
    if n["falls"]:
        T += ["MIXED - OLD, kept after 8 own steps, blocks 1 to 6: " + "  ".join(f"{d:+.2f}" for d in res["blocks"]),
              f"  mean {iv(dict(v=res['mean'], ci=res['ci']), '{:+.2f}')} on {n['falls']} falls in {res['episodes']} episodes; higher in {sum(d > 0 for d in res['blocks'])} of 6 blocks"]
    T += ["LIMIT: both groups start from H24 and use the same recordings. The interval covers the choice of falls, not chance in training.",
          "LIMIT: Mixed adds START's walking and its falls together. Stops are not a fair comparison (set on other recordings).",
          f"FRESH DATA READING (EXPLORATORY): {res['reading']} ({n['falls']} usable falls)"]
    return T


# ----------------------------------------------------------------------------- main

def main(argv=None):
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument("--tools", required=True, help="folder with the pinned approvals scripts")
    pa.add_argument("--out", required=True, help="new folder")
    a = pa.parse_args(argv)
    t0, out, state = time.time(), Path(a.out), {}
    try:
        need(not Path(st.allowed(out)).exists(), f"{out} exists")
        for f, h in PINS.items():
            need(st.sha(HERE / f) == h, f"{f} is not the pinned file ({h[:12]})")
        opt = t33.load_opt(a.tools)
        t31, L = opt.load_t31(str(Path(a.tools) / "t31_rekap.py")), opt.lib(str(HERE.parent))
        hr, _, t24 = cf.old_tools(a.tools)
        sys.path[:0] = st.LIB                                                 # t24 puts the current folder's library first
        import torch
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))
        models, inp = bind()
        print(f"13 models bound, {time.time() - t0:.0f} s", flush=True)
        recs = recordings(models)
        print(f"{len(recs)} recordings bound, {sum(not x['left_out'] for x in recs)} used, {time.time() - t0:.0f} s", flush=True)
        sds = {}
        for n, m in models.items():
            sds[n], h, norm, _ = L.rp.load_model(m["path"], str(inp["t16_norm"][0]), "cpu")
            need(h == st.H, f"{n}: history {h}")
        pools = {n: fresh_counts(m, norm) for n, m in models.items() if n != "H24"}
        parts = []
        for x in (x for x in recs if not x["left_out"]):
            tr, meta = L.q.load(st.allowed(x["path"]))
            need(abs(float(meta["step_dt"]) - 0.02) < 1e-9, f"{x['name']}: step {meta['step_dt']} s, the limits are written for 0.02 s")
            eps, has_cmd = L.gc.episodes_of(tr, norm, x["name"])
            act, _ = st.tc.make_policy(x["name"], tr, dict(meta, checkpoint=str(inp["start_policy"][0])), norm, has_cmd, "elu")
            del tr
            need(sum(e.kind == "fall" for e in eps) == x["falls"], f"{x['name']}: other falls than in the recording")
            d = score_recording(x["name"], eps, act, sds, norm, L, t24, hr, t31, state)
            parts += [d] if d else []
            print(f"  {x['name']}: done, {time.time() - t0:.0f} s", flush=True)
        need(parts, "no recording can be used")
        need(state.get("gate"), "no start was long enough for the gate", st.Gate)
        res = score(*join(parts), hr)
        T = text(res, recs, pools)
        out.mkdir(parents=True)
        (out / "fresh_data.json").write_text(json.dumps(dict(
            label="EXPLORATORY", tool_sha256=st.sha(__file__), pins=PINS, recordings=recs, pools=pools, results=res, wall_s=time.time() - t0,
            models={n: {k: v for k, v in m.items() if k != "manifest"} for n, m in models.items()},
            limits=dict(gain=GAIN, none=NONE, min_falls=MIN_FALLS, fell=FELL, up=UP, steps=STEPS, real_falls=REAL_FALLS, real_recoveries=REAL_RECOVERIES)), indent=1, default=float))
        (out / "fresh_data.txt").write_text("\n".join(T) + "\n")
        print("\n".join(T))
    except Exception as e:                                                    # the pinned tools have their own Refuse / Bad / Gate
        code = {"Refuse": 2, "Bad": 2, "Gate": 3}.get(type(e).__name__, 1)
        print(f"fresh data: {'REFUSED' if code == 2 else 'GATE' if code == 3 else 'FAIL: ' + type(e).__name__}: {e}")
        return code
    print(f"fresh data: OK ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
