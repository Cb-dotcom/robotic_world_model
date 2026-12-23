#!/usr/bin/env python3
"""A1 / A2a / A3 (#23, 23 Dec 2026): can the models copy the falls they were trained on? CPU, read only; writes only --out.
Run through go2_copy_falls.sh (cwd = the T23 worktree, where the relative paths of T16-T26 resolve). Limits below are
proposals of 23 Dec 2026, written before any result.

Pool: T23's block-1 pool (<run>/prepare/r1/data): T16's 12 recordings (six stages of the s2 walker, each on nominal and
x0.30 floor) + block 1's H24A batch at x0.30. In every recording 10 % of the episodes were withheld from every fit
(withheld.json). Every model below was trained on T16's 12 recordings; only T23 refit 1 and the T25 fits also on the batch.

a3      falls of the pool by episode length: < 40, 40-55, 56-81, >= 82 rows, per walker and floor. Rows are training-segment
        rows (a reset row in front counts), as in t25_coverage.py. Must give T25's totals, else exit 3. "hidden" = the
        fall row is a target of no training window of the 24-step refits (standard 32 + 24 rows; startup windows, history
        <= 31 + forecast 8, end at row 39): 40-55 rows, or < 40 rows without a reset row.
a1      1. SELF-CHECK, else exit 3 and no result: T26's own code on T26's windows gives T25's errors (T26's gate), every
           number of T26's horizon.json (1e-4), the H24 row of the run log, and T25's missed falls.
        2. The same replay (t26 window_arrays / stats, t24 replay_kind; fall windows of 82 recorded rows, 32 history + 50) on
           the pool's training falls and on the withheld falls of the same recordings.
        kept(h) = T26's c(h): share of the recorded tipping over h own steps that the forecast shows. Target row 40 (10 rows
        before the fall; primary) and 50 (the fall row). missed = T24's missed_last11 on own predictions (rec = on recorded
        states). "all" pools only T16's recordings, so every model is read on the same windows and was trained on them.
        READING (nominal training falls, row 40, h = 8): kept >= 0.80 KNOWS ITS FALLS (with withheld < 0.65: NEEDS OTHER
        FALLS); < 0.65 CANNOT COPY ITS OWN FALLS; between: UNCLEAR. kept is a ratio of means, so a model that tips too much
        or tips the wrong falls can also reach 0.80: then T26's own limits for a good short forecast (kept <= 1.20 and err <=
        0.5, err = RMSE of the tilt / RMSE of "the tilt stays as it was") decide, else TIPS, BUT NOT LIKE THE RECORDING.
        A failure here does not say why: see memory.
        A2a, DESCRIPTION ONLY: rows T16, H8, H24. No cause can be read from them. T16 -> H24 is also 300 more iterations.
        H8 used H24's starts but read 8 forecast rows, so it never had the last 16 rows of a window as a target. Recorded
        training input ends 24 rows before the fall in H8 and H24, 8 rows before it in T16. A tilt that shrinks is also
        right when the robot recovers. A2b (same small tilt in simulator and model) needs the branch tool; A2c (one fair
        pair, 8/8 against 24/24, same start and data) needs the GPU.
pool    the memory test's data: --falls nominal training falls (>= 82 recorded rows, drawn with --seed), each cut to its last
        82 rows, so every 32 + 24 window lies in the tested rows. The fitter needs one startup segment: the shortest
        chosen fall with a reset row stays whole. The fit is go2_t16_horizon_pilot.py, unchanged, from H24.
memory  kept(h) of H24 and of the memory model on those falls (same falls = the test), on the other nominal training falls and
        on the withheld ones. READING (row 40, h = 8, same falls): >= 0.80 and inside T26's limits as above: MODEL TYPE CAN
        COPY FALLS (repair the data and the training rule); < 0.65 TRAINING RULE FIRST, THEN THE MODEL TYPE; else UNCLEAR.
        Without a "can", NOT FINISHED if the loss still fell by more than 10 % over the last quarter. With forecast 24 the
        recorded input of a training window ends 24 rows before the fall, in this test 18 rows before it; so a bad reading
        needs the second fit with forecast 8 before the model type is blamed. miss there = the unchanged stop branch
        (the fit freezes it) on the new forecasts.
Every path that names a sealed holdout (T15, ANYmal) is refused. Exit 0 ok, 1 bad input, 3 a check against old numbers failed.
"""
import argparse, contextlib, importlib.util, io, json, os, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), str(HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from pre_reset_transitions import sha256  # noqa: E402

PINS = {"t26_horizon_replay.py": "3c0d4d243afe096742281b83e066353495a3e3a357fd15d24bd83fc96e99c200",
        "t25_coverage.py": "0059c3b1496c279b1811417c5826c31db3721a81fbb17183a26ca1b5d6e8da12"}
FORBIDDEN = ("anymal", "t15", "holdout", "sealed", "e1v_fb")          # e1v_fb*: the folder of T15's batch_A / batch_C
NOMINAL_SHA = {"UR6001_nominal": "5a09bb0d904d", "UR6003_nominal": "35a6a766ebcd"}
# run log, 5 Dec (T16, H8) and go2_t34_launch.C_BLOCKS (the six Mixed models; bound to their retrain stage's hashes)
OLD = {"T16": ("logs/p2/t16_1203/retrain/run/t16s_wm_seed2.pt", "440558653bac"),
       "H8": ("logs/p2/t16_horizon_1205_1533/h8/wm.pt", "179a3310228c")}
MIXED = [(f"Mixed {3 * j + k}", run, k) for j, run in enumerate(("/workspace/wt/t28/logs/p2/t28_retention_1215_1733",
                                                                 "/workspace/wt/t32/logs/p2/t32_repeated_1218_1531/r1")) for k in (1, 2, 3)]
FALLS = {"nominal": (282, 164), "x0.30": (578, 346)}                 # run log, 10 Dec: pool falls, and those >= 82 rows
LOGGED_H24 = ("UR6001_nominal", {"1": 0.87, "4": 0.74, "8": 0.46, "40": 0.14}, -18.7)      # run log, 14 Dec: c(h), e(40)
SHOW, T, H8, GOOD, BAD = (1, 4, 8, 24), 40, 8, 0.80, 0.65
HIGH, ERR = 1.20, 0.5                                                # T26's HIGH and PERS
BINS = ((0, 39, "<40"), (40, 55, "40-55"), (56, 81, "56-81"), (82, 10 ** 9, ">=82"))
RTOL, KEEP = 1e-4, 82


class Bad(Exception):
    pass


class Gate(Exception):
    pass


def need(ok, text, err=Bad):
    if not ok:
        raise err(text)


def safe(p):
    for s in (str(p), str(Path(p).resolve())):
        hit = [w for w in FORBIDDEN if w in s.lower()]
        need(not hit, f"refused: {s} names a sealed holdout ({', '.join(hit)})")
    return Path(p)


def read_json(p):
    return json.loads(safe(p).read_text())


def bound(p, want, what):
    need(safe(p).is_file(), f"{what}: no file {p}")
    need(bool(want) and sha256(p).startswith(want), f"{what}: {p} is not the recorded file ({str(want)[:12]})")
    return Path(p)


def load_tool(tools, name):
    p = bound(Path(tools) / name, PINS[name], "pinned tool")
    spec = importlib.util.spec_from_file_location(name[:-3], p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def floor(factor):
    return "nominal" if factor == 1.0 else f"x{factor:.2f}"


def walker(meta):
    return f"{Path(str(meta.get('checkpoint', 'unknown'))).stem} {str(meta.get('checkpoint_sha256'))[:6]}"


# ----------------------------------------------------------------------------- A3

def bin_of(rows):
    return next(name for lo, hi, name in BINS if lo <= rows <= hi)


def hidden(rows, has_reset_row):
    """The fall row (last row) is a target of no window of a 24-step refit (startup forecast 8)."""
    return rows < 56 and not (has_reset_row and rows <= 39)


def lengths(pool, cov):
    """[{floor, walker, bins, falls, hidden}] per source of the pool, from the fitter's own reader."""
    import fit_world_model_go2_pilot_segments as F
    man, startup = read_json(pool / "manifest.json"), set(read_json(pool / "startup.json")["segments"])
    out = {}
    for tag, s in man["sources"].items():
        safe(s["path"])
        with np.load(s["path"], allow_pickle=False) as z:
            meta = json.loads(str(z["metadata"]))
        out[tag] = dict(floor=floor(cov.friction_of(s["path"])), walker=walker(meta), falls=0, hidden=0, **{b[2]: 0 for b in BINS})
    with contextlib.redirect_stdout(io.StringIO()):
        segs = F.read_segments(pool / "segments", 45, 12, 0, 8, 1)[0]
    for name, rows, data, _ in segs:
        if data[-1, -1] > 0.5:
            c = out[name.split("_env")[0]]
            c["falls"] += 1
            c[bin_of(rows)] += 1
            c["hidden"] += hidden(rows, name in startup)
    return list(out.values())


def run_a3(a):
    cov = load_tool(a.tools, "t25_coverage.py")
    note = cov.bind_pool(a.pool, a.run)
    per = lengths(a.pool, cov)
    keys = ["falls"] + [b[2] for b in BINS] + ["hidden"]
    tot = {f: {k: sum(c[k] for c in per if c["floor"] == f) for k in keys} for f in FALLS}
    for f, (n, long_) in FALLS.items():
        need((tot[f]["falls"], tot[f][">=82"]) == (n, long_), f"{f}: {tot[f]['falls']} falls, {tot[f]['>=82']} of >= 82 rows; "
             f"T25 counted {n} and {long_}", Gate)
    share = sum(t["40-55"] for t in tot.values()) / sum(t["falls"] for t in tot.values())
    row = lambda name, c: f"  {name:32s}" + "".join(f"{c[k]:>8d}" for k in keys)
    L = [f"A3 falls of the training pool by episode length in rows ({note})", f"  {'floor, walker':32s}" + "".join(f"{k:>8s}" for k in keys)]
    L += [row(f"{c['floor']}, {c['walker']}", c) for c in sorted(per, key=lambda c: c["floor"])] + [row(f"{f}, ALL", t) for f, t in tot.items()]
    L += ["  totals equal T25's: 282 (164 of >= 82 rows) and 578 (346)",
          f"  40-55 rows: {share:.1%} of all falls -> hole 2 is {'IMPORTANT' if share >= 0.05 else 'small'} (limit 5 %)"]
    return dict(sources=per, totals=tot, share_40_55=share), "\n".join(L) + "\n"


# ----------------------------------------------------------------------------- data

def pool_sources(pool):
    """The pool's recordings with their withheld episodes; every file bound to the manifest's hashes."""
    man = read_json(pool / "manifest.json")
    out = []
    for x in man["source_order"]:
        s, w = man["sources"][x["tag"]], pool / x["sub"] / "withheld.json"
        bound(s["path"], s["sha256"], f"source {x['tag']}")
        bound(w, man["outputs"][f"{x['sub']}_withheld_sha256"], "withheld list")
        out.append(dict(tag=x["tag"], path=s["path"], sha256=s["sha256"], counts=s["counts"],
                        withheld={(e["env"], e["first"], e["last"]) for e in read_json(w)}))
    return out


def load_source(x, norm):
    """Finished episodes with .held and .rows (segment rows), floor, walker."""
    import go2_c0_check as g
    import go2_d2_qualify as q
    tr, meta = q.load(x["path"])
    eps = g.episodes_of(tr, norm, x["tag"])[0]
    for ep in eps:
        ep.held = (ep.env, ep.first, ep.first + ep.L - 1) in x["withheld"]
        ep.rows = ep.L + int(tr["episode_step"][ep.first, ep.env] == 1)
    n = {h: sum(ep.kind == "fall" and ep.held == h for ep in eps) for h in (False, True)}
    need((n[False], n[True]) == (x["counts"]["training_falls"], x["counts"]["withheld_falls"]),
         f"{x['tag']}: {n[False]} training and {n[True]} withheld falls; the pool's manifest says {x['counts']}")
    return eps, floor(float((meta.get("friction_shift") or {}).get("factor") or 1.0)), walker(meta)


def fall_ends(eps, held, t24):
    return [(i, ep.L - 1) for i, ep in enumerate(eps) if ep.kind == "fall" and ep.held == held and ep.L >= t24.H + t24.W]


def segment_name(tag, ep):
    return f"{tag}_env{ep.env:03d}_r{ep.first:05d}"                       # go2_startup_prepare.prepare_source


# ----------------------------------------------------------------------------- replay

def replay(sd, eps, ends, norm, t24, hr):
    """T26's window arrays plus T24's missed falls per window and head, or None without a window."""
    if not ends:
        return None
    d = hr.window_arrays(sd, eps, ends, norm, t24)
    for key, arm in (("missed", "own"), ("missed_rec", "recorded")):
        d[key] = np.concatenate([~(t24.replay_kind(sd, eps, ends[k:k + t24.CHUNK], norm, "cpu")[arm]["P"][..., t24.W - t24.LEAD:] > 0.5).any(-1)
                                 for k in range(0, len(ends), t24.CHUNK)])
    return d


def cell(parts, hr):
    """Pooled readout of some windows: n, kept[row][h], its interval at the read point, missed falls."""
    parts = [p for p in parts if p is not None]
    if not parts:
        return dict(n=0)
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    s = hr.stats(d)
    r = s[T]["h"][H8]
    e, D = (d[f"tilt_{T}_{H8}"] - d["tilt"][:, T][:, None]).mean(1), d["tilt"][:, T] - d["tilt"][:, T - H8]
    i = np.random.default_rng(0).integers(0, len(e), (2000, len(e)))
    return dict(n=s["n"], kept={t: {h: s[t]["h"][h]["c"] for h in hr.HS} for t in hr.TARGETS},
                error={t: {h: s[t]["h"][h]["e"] for h in hr.HS} for t in hr.TARGETS}, recorded_tilt={t: s[t]["tilt"] for t in hr.TARGETS},
                err8=r["rmse"] / r["pers"], kept8_ci=[float(v) for v in np.percentile(1 + e[i].mean(1) / D[i].mean(1), [2.5, 97.5])],
                missed=float(d["missed"].mean()), missed_rec=float(d["missed_rec"].mean()))


def kept8(c):
    return c["kept"][T][H8] if c["n"] else None


def copies(c):
    return kept8(c) >= GOOD and kept8(c) <= HIGH and c["err8"] <= ERR


def reading(train, held):
    if not train["n"]:
        return "NO FALLS"
    if copies(train):
        return "KNOWS ITS FALLS" + (", NEEDS OTHER FALLS" if held["n"] and kept8(held) < BAD else "")
    if kept8(train) >= GOOD:
        return "TIPS, BUT NOT LIKE THE RECORDING"
    return "CANNOT COPY ITS OWN FALLS" if kept8(train) < BAD else "UNCLEAR"


def load_models(paths, norm_path, t24):
    import go2_g0_replay as rp
    sds, norm = {}, None
    for n, p in paths.items():
        sds[n], h, norm, _ = rp.load_model(str(p), norm_path, "cpu")
        need(h == t24.H, f"{n}: history {h}")
    return sds, norm


# ----------------------------------------------------------------------------- binding and self-check

def old_tools(tools):
    hr = load_tool(tools, "t26_horizon_replay.py")
    sc = hr.load_scorer(tools)
    return hr, sc, sc.load_tool(tools, "t24_fall_replay.py")


def bind(a, sc):
    """T25's models (sc.bind_fits), the T23 manifest, the normalizer."""
    man = read_json(a.run / "launch_manifest.json")
    paths = sc.bind_fits(a.run, man, a.fits)[0]
    norm = man["inputs"]["t16_norm"]
    bound(norm["path"], norm["sha256"], "normalizer")
    return man, {n: safe(p) for n, p in paths.items()}, norm["path"]


def all_models(man, t25, pool):
    """{name: path} of every model read here and {name: {sha256 of a training recording: sha256 of its withheld list}}."""
    srcs = lambda m: {m["sources"][x["tag"]]["sha256"]: m["outputs"][f"{x['sub']}_withheld_sha256"] for x in m["source_order"]}
    t16 = man["inputs"]["t16_prepare_manifest"]
    bound(t16["path"], t16["sha256"], "T16 prepare manifest")
    first = srcs(read_json(t16["path"]))
    paths = {n: bound(p, h, n) for n, (p, h) in OLD.items()}
    seen = {n: first for n in (*OLD, "H24")}
    paths.update(t25)
    seen.update({n: srcs(read_json(pool / "manifest.json")) for n in t25 if n != "H24"})
    for name, run, k in MIXED:
        rel, prep = f"retrain/r{k}M/run/t19u_wm.pt", f"prepare/r{k}M/data/manifest.json"
        out = {st: read_json(Path(run) / "status" / f"{st}.json") for st in ("retrain", "prepare")}
        need(all(x.get("state") == "done" for x in out.values()), f"{name}: retrain or prepare is not done in {run}")
        paths[name] = bound(Path(run) / rel, out["retrain"]["outputs"].get(rel), name)
        seen[name] = srcs(read_json(bound(Path(run) / prep, out["prepare"]["outputs"].get(prep), f"{name} data")))
    bad = [n for n, s in seen.items() if not first.items() <= s.items()]
    need(not bad, f"not trained on T16's recordings with the same withheld episodes: {bad}")
    return paths, seen, first


def worst_gap(new, old, at=""):
    """Largest relative gap between two JSON trees (absolute below 1); any missing or extra key is a failure."""
    if isinstance(old, dict) or isinstance(new, dict):
        need(isinstance(old, dict) and isinstance(new, dict) and set(new) == set(old), f"self-check: other entries at {at}", Gate)
        return max([worst_gap(new[k], old[k], f"{at}/{k}") for k in old] or [(0.0, at)])
    if isinstance(old, list):
        return max([worst_gap(x, y, at) for x, y in zip(new, old, strict=True)] or [(0.0, at)])
    if old is None or new is None:
        need(old is new, f"self-check: {at} is {new}, T26 had {old}", Gate)
        return 0.0, at
    return abs(new - old) / max(1.0, abs(old)), at


def self_check(a, man, t25, norm_path, hr, sc, t24):
    """T26 again with T26's code, windows and models; stops (Gate) unless the old numbers come back."""
    score, old = read_json(a.score), read_json(a.t26)
    need(old["tool_sha256"] == PINS["t26_horizon_replay.py"], f"{a.t26} was not written by the pinned T26 tool")
    group, c, e40 = LOGGED_H24
    row = old["results"]["H24"][group]["fall"]["40"]["h"]
    need(all(abs(row[h]["c"] - v) <= 0.0051 for h, v in c.items()) and abs(row["40"]["e"] - e40) <= 0.051,
         f"{a.t26}: H24 on {group} is not the row in the run log", Gate)
    for n, p in t25.items():
        need(score["model_sha256"][n] == sha256(p), f"{n} is not the model T25 scored")
    nom = t24.datasets(a.run, man, [f"{n}={safe(a.nominal / p)}" for n, p in sc.NOMINAL], only=True)[0]
    for n, _, h in nom:
        need(h.startswith(NOMINAL_SHA[n]), f"{n} is not the T24 recording")
    data = {"nominal": nom, "x0.30": t24.datasets(a.run, man)[0]}
    for ds in data.values():
        for _, p, _ in ds:
            safe(p)
    four = {n: t25[n] for n in old["models"]}
    arr = hr.analyse(four, {**{x[0]: [x] for x in nom}, "x0.30": data["x0.30"]}, norm_path, t24)[0]
    try:
        hr.gate_t25(arr, score, {"nominal": [x[0] for x in nom], "x0.30": ["x0.30"]})
    except hr.Gate as e:
        raise Gate(f"self-check against T25: {e}") from e
    res = {n: {g: {k: hr.stats(d) for k, d in ks.items()} for g, ks in gs.items()} for n, gs in arr.items()}
    gap, at = worst_gap(json.loads(json.dumps(res, default=float)), old["results"])
    need(gap <= RTOL, f"self-check: {at} is {gap:.1e} away from T26 (limit {RTOL:g})", Gate)
    for g, ds in data.items():
        got = t24.replay(t25, ds, norm_path)[1]
        for n in t25:
            m, want = sc.t24_metrics(got[n]["pooled"]["own"]), score["metrics"][n][g]
            need(abs(m["missed"] - want["missed"]) <= 1.01 / (5 * want["n_fall"]),            # one window and head
                 f"self-check: {n} misses {m['missed']:.3f} of the {g} falls, T25 had {want['missed']:.3f}", Gate)
    return dict(ok=True, worst_gap=gap, worst_at=at, falls={g: score["metrics"]["H24"][g]["n_fall"] for g in data})


# ----------------------------------------------------------------------------- A1

def fmt(v):
    return "  - " if v is None else f"{v:4.2f}"


HEAD = "   n " + "".join(f"{'h' + str(h):>6s}" for h in SHOW) + "   err  miss"


def line(c):
    vals = [*(c["kept"][T][h] for h in SHOW), c["err8"], c["missed"]] if c["n"] else [None] * 6
    return f"{c['n']:>4d} " + "".join(f"  {fmt(v)}" for v in vals)


def run_a1(a):
    hr, sc, t24 = old_tools(a.tools)
    man, t25, norm_path = bind(a, sc)
    sources = pool_sources(a.pool)
    paths, seen, common = all_models(man, t25, a.pool)
    t0 = time.time()
    check = self_check(a, man, t25, norm_path, hr, sc, t24)
    print(f"SELF-CHECK OK: T26's numbers are back (worst gap {check['worst_gap']:.1e}), {time.time() - t0:.0f} s", flush=True)
    sds, norm = load_models(paths, norm_path, t24)
    got, totals = {}, {f: [0, 0] for f in FALLS}
    for x in sources:
        eps, f, w = load_source(x, norm)
        train = [ep for ep in eps if ep.kind == "fall" and not ep.held]
        totals[f][0] += len(train)
        totals[f][1] += sum(ep.rows >= 82 for ep in train)
        for held in (False, True):
            ends = fall_ends(eps, held, t24)
            for n, sd in sds.items():
                got.setdefault(n, []).append(dict(floor=f, walker=w, split="withheld" if held else "training", sha256=x["sha256"],
                                                  d=replay(sd, eps, ends, norm, t24, hr)))
        print(f"  {x['tag']} ({f}, {w}): done, {time.time() - t0:.0f} s", flush=True)
    need({f: tuple(v) for f, v in totals.items()} == FALLS, f"the pool holds {totals} falls (all, >= 82 rows), T25 counted {FALLS}", Gate)
    res = {}
    for n, rows in got.items():
        for f in FALLS:
            for split in ("training", "withheld"):
                pick = [r for r in rows if (r["floor"], r["split"]) == (f, split)]
                res.setdefault(n, {}).setdefault(f, {})[split] = dict(
                    all=cell([r["d"] for r in pick if r["sha256"] in common], hr),
                    walkers={r["walker"]: dict(cell([r["d"]], hr), trained_on=r["sha256"] in seen[n]) for r in pick})
    read = {n: reading(*(res[n]["nominal"][s]["all"] for s in ("training", "withheld"))) for n in res if n not in OLD}
    out = dict(self_check=check, models={n: dict(path=str(p), sha256=sha256(p)) for n, p in paths.items()}, results=res, readings=read,
               limits=dict(row=T, h=H8, good=GOOD, bad=BAD, high=HIGH, err=ERR))
    return out, text_a1(res, read, check)


def text_a1(res, read, check):
    """The first block fits one screen; the walkers follow after the marker line."""
    L = ["A1 share of the tipping kept after h own steps, 10 rows before the fall. err = tilt error at h8 / error of 'nothing changes'. "
         "miss = falls without a stop",
         f"self-check ok: T26 reproduced on {check['falls']['nominal']} + {check['falls']['x0.30']} falls, worst gap {check['worst_gap']:.1e}"]
    for f in FALLS:
        L += [f"{f + ' floor':13s} | {'training falls':41s} | withheld falls", f"{'':13s} | {HEAD} | {HEAD} |"]
        for n in res:
            t, w = (res[n][f][s]["all"] for s in ("training", "withheld"))
            L.append(f"  {n:11s} | {line(t)} | {line(w)} | " + (("A2a: description only" if n in OLD else read[n]) if f == "nominal" else ""))
    ci = lambda c: "n/a" if not c["n"] else f"{fmt(kept8(c))} [{c['kept8_ci'][0]:.2f}, {c['kept8_ci'][1]:.2f}]"
    r, ws = res["H24"]["nominal"], res["H24"]["nominal"]["training"]["walkers"]
    L += [f"{'kept at h8, nominal training falls':34s}   n" + "".join(f"{n.replace('Mixed ', 'Mix').replace('T23 refit 1', 'T23r1'):>6s}" for n in res)]
    L += [f"  {w:32s}{c['n']:>4d}" + "".join(f"  {fmt(kept8(res[n]['nominal']['training']['walkers'][w]))}" for n in res) for w, c in ws.items()]
    L += [f"H24 nominal, h8 with 95 % interval: training {ci(r['training']['all'])}, withheld {ci(r['withheld']['all'])}",
          "A1 READING: " + "; ".join(f"{sum(v == k for v in read.values())} of {len(read)} {k}" for k in dict.fromkeys(read.values())),
          "---- per walker (training | withheld); * = this model was not trained on this walker's recording"]
    for f in FALLS:
        for n in res:
            tr, wh = res[n][f]["training"]["walkers"], res[n][f]["withheld"]["walkers"]
            L.append(f"{f} {n}")
            L += [f"  {w:22s}{' ' if tr[w]['trained_on'] else '*'} | {line(tr[w])} | {line(wh[w])}" for w in tr]
        L.append("")
    L.append("at the fall row (50), pooled: kept at h " + "/".join(map(str, SHOW)) + ", training | withheld; missed on recorded states")
    for f in FALLS:
        for n in res:
            t, w = (res[n][f][s]["all"] for s in ("training", "withheld"))
            k = lambda c: " ".join(fmt(c["kept"][50][h]) for h in SHOW) + f" ({c['missed_rec']:.2f})" if c["n"] else "-"
            L.append(f"  {f} {n:11s} {k(t)} | {k(w)}")
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------- memory test

def nominal_falls(a, norm, t24):
    """[(name, tag, episodes, index, held, walker, rows)] of the nominal falls with >= 82 recorded rows."""
    out = []
    for x in pool_sources(a.pool):
        eps, f, w = load_source(x, norm)
        if f == "nominal":
            out += [dict(name=segment_name(x["tag"], ep), eps=eps, end=end, held=ep.held, walker=w, rows=ep.rows)
                    for held in (False, True) for end in fall_ends(eps, held, t24) for ep in (eps[end[0]],)]
    return out


def raw_norm(path):
    with np.load(safe(path)) as z:
        return {k: np.asarray(z[k], np.float32).reshape(-1) for k in ("state_mean", "state_std", "action_mean", "action_std")}


def run_pool(a):
    """Writes <out>/segments, startup.json; the returned record becomes pool.json."""
    hr, sc, t24 = old_tools(a.tools)
    man, _, norm_path = bind(a, sc)
    startup = set(read_json(a.pool / "startup.json")["segments"])
    cand = [x for x in nominal_falls(a, raw_norm(norm_path), t24) if not x["held"]]
    need(len(cand) >= a.falls, f"only {len(cand)} nominal training falls of >= 82 recorded rows, {a.falls} asked")
    pick = [cand[i] for i in sorted(np.random.default_rng(a.seed).choice(len(cand), a.falls, replace=False))]
    whole = min((x for x in pick if x["name"] in startup), key=lambda x: x["rows"], default=None)
    need(whole is not None, "no chosen fall starts at a reset row; take another --seed")
    seg = a.out / "segments"
    seg.mkdir(parents=True)
    lines = ["name,steps,rows,num_envs"]
    for x in pick:
        rows = (a.pool / "segments" / f"{x['name']}.csv").read_text().splitlines()
        need(len(rows) == x["rows"], f"{x['name']}: {len(rows)} rows, the recording gives {x['rows']}")
        rows = rows if x is whole else rows[-KEEP:]
        (seg / f"{x['name']}.csv").write_text("\n".join(rows) + "\n")
        lines.append(f"{x['name']},{len(rows)},{len(rows)},1")
    (seg / "manifest.csv").write_text("\n".join(lines) + "\n")
    (a.out / "startup.json").write_text(json.dumps(dict(segments=[whole["name"]])))
    h24 = man["inputs"]["h24_model"]
    per = {w: sum(x["walker"] == w for x in pick) for w in sorted({x["walker"] for x in cand})}
    return dict(names=[x["name"] for x in pick], seed=a.seed, keep_rows=KEEP, whole=whole["name"], walkers=per, candidates=len(cand),
                h24=h24["path"], h24_sha256=h24["sha256"], norm=norm_path, norm_sha256=man["inputs"]["t16_norm"]["sha256"]), \
        f"memory pool: {len(pick)} of {len(cand)} nominal training falls, last {KEEP} rows each; per walker {per}\n"


def memory_reading(c, log):
    """log: the fitter's loss log. Still falling = the last loss is more than 10 % below the one at three quarters."""
    if copies(c):
        return "MODEL TYPE CAN COPY FALLS: repair the data and the training rule"
    v = [x["state_loss"] for x in log]
    if v[-1] < 0.9 * v[max(0, round(0.75 * len(v)) - 1)]:
        return "NOT FINISHED: the loss still falls; train longer before reading"
    return "TRAINING RULE FIRST, THEN THE MODEL TYPE" if kept8(c) < BAD else "UNCLEAR"


def run_memory(a):
    hr, sc, t24 = old_tools(a.tools)
    rec, pilot = read_json(a.memory / "pool.json"), read_json(str(a.wm) + ".pilot.json")
    paths = {"H24": bound(rec["h24"], rec["h24_sha256"], "H24"), "memory": safe(a.wm)}
    names = set(rec["names"])
    need(pilot["init_sha256"] == rec["h24_sha256"] and pilot["norm_sha256"] == rec["norm_sha256"] and
         pilot["event_falls"] == len(names), f"{a.wm} was not trained from H24 on this memory pool")
    sds, norm = load_models(paths, bound(rec["norm"], rec["norm_sha256"], "normalizer"), t24)
    falls = nominal_falls(a, norm, t24)
    need(names <= {x["name"] for x in falls if not x["held"]}, "the memory pool's falls are not in --pool")
    groups = {"same falls": [x for x in falls if x["name"] in names], "other training falls": [x for x in falls if not x["held"] and x["name"] not in names],
              "withheld falls": [x for x in falls if x["held"]]}
    res = {}
    for n, sd in sds.items():
        for g, xs in groups.items():
            by = {}
            for x in xs:
                by.setdefault(id(x["eps"]), (x["eps"], []))[1].append(x["end"])
            res.setdefault(n, {})[g] = cell([replay(sd, eps, ends, norm, t24, hr) for eps, ends in by.values()], hr)
    same, log = res["memory"]["same falls"], pilot["log"]
    verdict = memory_reading(same, log)
    updates = pilot["iterations"] * pilot["num_mini_batches"]
    q = [log[max(0, round(f * len(log)) - 1)]["state_loss"] for f in (0, .25, .5, .75, 1)]
    L = [f"A1 memory test: H24 trained {updates} more updates on {len(names)} nominal falls only (batch {pilot['mini_batch_size']}, forecast "
         f"{pilot['forecast']}, lr {pilot['lr']:g}, {pilot['wall_s'] / 60:.0f} min on {pilot['device']})",
         "loss at the first log entry, 1/4, 1/2, 3/4, end: " + " ".join(f"{v:.3f}" for v in q),
         f"{'share of the tipping kept':34s}{HEAD}"]
    L += [f"  {n:7s} {g:24s} {line(c)}" for g in groups for n, c in ((n, res[n][g]) for n in res)]
    L.append(f"MEMORY READING (same falls, h8 = {kept8(same):.2f}, err {same['err8']:.2f}; limits {GOOD:.2f} / {BAD:.2f}): {verdict}")
    return dict(results=res, reading=verdict, pilot=pilot, wm_sha256=sha256(a.wm)), "\n".join(L) + "\n"


# ----------------------------------------------------------------------------- main

def main(argv=None):
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument("what", choices=("a3", "a1", "pool", "memory"))
    pa.add_argument("--run", type=Path, default=Path("logs/p2/t23_restored_1209_1136"))
    pa.add_argument("--pool", type=Path, default=None, help="default <run>/prepare/r1/data")
    pa.add_argument("--fits", type=Path, default=Path("logs/p2/t25_fitpair_1210_1423"))
    pa.add_argument("--score", type=Path, default=None, help="T25's score.json (default <fits>/score_1210_1638/score.json)")
    pa.add_argument("--nominal", type=Path, default=Path("logs/p2/t24_nominal_rec_1210_1103"))
    pa.add_argument("--t26", type=Path, help="a1: T26's horizon.json")
    pa.add_argument("--tools", type=Path, required=True, help="folder with the pinned T24-T26 tools")
    pa.add_argument("--falls", type=int, default=128, help="pool: number of falls")
    pa.add_argument("--seed", type=int, default=0, help="pool: draw of the falls")
    pa.add_argument("--memory", type=Path, help="memory: the folder that pool wrote")
    pa.add_argument("--wm", type=Path, help="memory: the fitted model")
    pa.add_argument("--out", type=Path, required=True, help="new folder")
    a = pa.parse_args(argv)
    t0 = time.time()
    try:
        need(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "set CUDA_VISIBLE_DEVICES= (empty): this tool never uses the GPU")
        a.pool, a.score = a.pool or a.run / "prepare/r1/data", a.score or a.fits / "score_1210_1638/score.json"
        for p in (a.run, a.pool, a.fits, a.score, a.nominal, a.tools, a.out, *(x for x in (a.t26, a.memory, a.wm) if x)):
            safe(p)
        need(not a.out.exists(), f"{a.out} exists")
        need(a.what != "a1" or a.t26, "a1 needs --t26")
        need(a.what != "memory" or (a.memory and a.wm), "memory needs --memory and --wm")
        res, text = dict(a3=run_a3, a1=run_a1, pool=run_pool, memory=run_memory)[a.what](a)
        a.out.mkdir(parents=True, exist_ok=a.what == "pool")
        res.update(tool_sha256=sha256(__file__), wall_s=time.time() - t0)
        (a.out / f"{a.what}.json").write_text(json.dumps(res, indent=1, default=float))
        (a.out / f"{a.what}.txt").write_text(text)
        print(text.split("---- per walker")[0], end="")
    except Gate as e:
        print(f"{a.what.upper()} STOP, no result: {e}")
        return 3
    except Exception as e:                                       # the old tools raise their own Bad classes
        print(f"{a.what.upper()} FAIL: {type(e).__name__}: {e}")
        return 1
    print(f"{a.what.upper()} OK ({time.time() - t0:.0f} s) -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
