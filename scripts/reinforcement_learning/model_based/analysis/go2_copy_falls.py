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
        Order B3: falls with fewer than 82 recorded rows are replayed separately (short_arrays): zero memory and all real rows
        from the reset row to the start of the forecast, the same readout. A fall needs 18 steps to be read 10 rows before the
        fall; falls that began in the middle of an episode need 32 recorded rows before the forecast. The rest is counted.
steps   Order B2, part of a3: falls by steps after the start: 1-25, 26-38, 39-50, 51-54, 55-81, 82 and more (the recorded
        episode_step at the fall). Per walker and floor: recorded in training episodes, withheld, and per recipe the falls that are
        a target of at least one window (possible) and that the sampler drew at least once (drawn), from the trainer's own
        --draws-only run at the seed of T23's refit 1. The draws of that refit must come back (sha256), else exit 3.
pool    the copy test's data (order B1). SELF-CHECK as in a1 first. --falls nominal training falls, drawn with --seed, and --other
        falls of the same walkers that are not in the pool (training or withheld; H24 has seen the training ones).
        long: falls of >= 82 recorded rows, cut to the last 82, so every 32 + 24 window lies in the tested rows; the fitter needs one
        startup segment, so the shortest chosen fall with a reset row stays whole. short (order B3): falls below 82 rows, whole.
copy    The versions, both trained from H24 on that pool by go2_t16_horizon_pilot.py with step_c_fits.sh's options: today = today's
        windows, closed = closed holes. Kept(h) on the same falls, on the other falls, and on all withheld falls. How to read B1
        is RULE below. "Keeps 80 %" also needs T26's limits as above; a version that passes 0.80 but not those limits gives no
        conclusion. The limits are proposals of the orders. The rule is written for the long falls; for short it is printed only.
        A loss that still fell by more than 10 % over the last quarter gives a warning. miss = the unchanged stop branch.
        A model whose record says gaussian_nll (the chance version, order A6) is scored on drawn states, see draw_states.
Open points: which 40 other falls (drawn at random from all that are left, not only withheld ones, because few withheld falls are
long); the number of short falls (60 + 40, because only about 118 exist); short falls in the rule (left out).
Every path that names a sealed holdout (T15, ANYmal) is refused. Exit 0 ok, 1 bad input, 3 a check against old numbers failed.
"""
import argparse, contextlib, importlib.util, io, json, os, subprocess, sys, time
from pathlib import Path
from types import SimpleNamespace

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
STEP_BINS = ((1, 25, "1-25"), (26, 38, "26-38"), (39, 50, "39-50"), (51, 54, "51-54"), (55, 81, "55-81"), (82, 10 ** 9, ">=82"))
BACK, SHORT_HS = 10, (1, 4, 8)
RULE = """How to read B1 (written before the run; kept after 8 own steps, 10 rows before the fall):
  1. Neither version keeps 65 % of the tipping: STOP. Models 4 and 5 need chance before job 4 starts.
  2. Only the closed version keeps 80 %: the holes are the cause. Continue with job 4.
  3. Both keep 80 % on the 100 falls, but not on the 40 others: we need different falls. Job 3 is the main step.
  4. Anything else: no conclusion. Continue as planned."""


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

def bin_of(rows, bins=BINS):
    return next(name for lo, hi, name in bins if lo <= rows <= hi)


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
        out[tag] = dict(floor=floor(cov.friction_of(s["path"])), walker=walker(meta), falls=0, hidden=0, rows={}, **{b[2]: 0 for b in BINS})
    with contextlib.redirect_stdout(io.StringIO()):
        segs = F.read_segments(pool / "segments", 45, 12, 0, 8, 1)[0]
    for name, rows, data, _ in segs:
        if data[-1, -1] > 0.5:
            c = out[name.split("_env")[0]]
            c["falls"] += 1
            c["rows"][name] = rows
            c[bin_of(rows)] += 1
            c["hidden"] += hidden(rows, name in startup)
    return list(out.values())


def options(arm):
    """The options of an arm, from the launcher of the step C fits."""
    return subprocess.run(["bash", str(HERE.parent / "step_c_fits.sh"), "options", arm], capture_output=True, text=True, check=True).stdout.split()


def draws(a, ref, arm, inputs, folder):
    """(record, {fall name: (windows that have it as a target, times drawn)}) of the trainer's sampler on the real pool; no training."""
    import go2_t16_horizon_pilot as hp
    out, argv = Path(folder) / arm / "wm.pt", sys.argv
    sys.argv = ["go2_t16_horizon_pilot.py", "--data", str(a.pool / "segments"), "--startup-segments", str(a.pool / "startup.json"), "--output", str(out),
                "--device", "cpu", "--draws-only", "--forecast", "24", "--log-interval", "1000", *inputs, *(options(arm) if arm != "T23 refit 1" else []),
                *(x for k in ("iterations", "num_mini_batches", "mini_batch_size", "seed", "lr") for x in ("--" + k.replace("_", "-"), str(ref[k])))]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            hp.main()
    except SystemExit as e:
        raise Bad(f"draws of {arm}: {e}") from e
    finally:
        sys.argv = argv
    import pandas as pd
    t = pd.read_csv(str(out) + ".falls.csv")
    total = lambda what: t[[c for c in t if c.startswith(what)]].sum(axis=1)
    return read_json(str(out) + ".pilot.json"), {n: (int(w), int(d)) for n, w, d in zip(t["name"], total("windows_"), total("drawn_"))}


def steps_table(a, per):
    """Order B2: {(floor, walker, bin): counts} and the trainer records."""
    man, ref = read_json(a.run / "launch_manifest.json"), read_json(a.run / "refit/r1/wm.pt.pilot.json")
    h24, norm = (man["inputs"][k] for k in ("h24_model", "t16_norm"))
    inputs = ["--init", str(bound(h24["path"], h24["sha256"], "H24")), "--norm", str(bound(norm["path"], norm["sha256"], "normalizer"))]
    fits, folder = {}, a.out / "draws"
    for arm in ("T23 refit 1", "today", "closed", "3w"):
        fits[arm] = draws(a, ref, arm, inputs, folder)
    need(fits["T23 refit 1"][0]["draws_sha256"] == ref["draws_sha256"], "the draws of T23's refit 1 do not come back", Gate)
    startup, table = set(read_json(a.pool / "startup.json")["segments"]), {}
    counts = lambda: dict(recorded=0, withheld=0, **{arm: [0, 0, 0] for arm in fits})
    for x, src in zip(pool_sources(a.pool), per, strict=True):
        with np.load(x["path"], allow_pickle=False) as z:
            step = z["episode_step"]
        cells = {b[2]: counts() for b in STEP_BINS}
        for name in (n for n in fits["today"][1] if n.split("_env")[0] == x["tag"]):
            env, first = (int(v) for v in name.split("_env")[1].split("_r"))
            c = cells[bin_of(int(step[first + src["rows"][name] - (name in startup) - 1, env]), STEP_BINS)]
            c["recorded"] += 1
            for arm, (_, f) in fits.items():
                c[arm][0] += f[name][0] > 0
                c[arm][1] += f[name][1] > 0
                c[arm][2] += f[name][1]
        for e in x["held_falls"]:
            cells[bin_of(int(step[e["last"], e["env"]]), STEP_BINS)]["withheld"] += 1
        need((sum(c["recorded"] for c in cells.values()), sum(c["withheld"] for c in cells.values())) ==
             (x["counts"]["training_falls"], x["counts"]["withheld_falls"]), f"{x['tag']}: the counts by step do not add up to the manifest", Gate)
        need(sum(c["recorded"] - c["T23 refit 1"][0] for c in cells.values()) == src["hidden"], f"{x['tag']}: hidden falls differ", Gate)
        table[f"{src['floor']}, {src['walker']}"] = cells
    for arm, (j, f) in fits.items():
        need(sum(v[1] for v in f.values()) == sum(g["fall_rows"] for g in j["groups"].values()), f"{arm}: the draws do not add up", Gate)
    for f in FALLS:
        rows = [c for k, c in table.items() if k.startswith(f + ",")]
        table[f"{f}, ALL"] = {b[2]: {k: [sum(c[b[2]][k][i] for c in rows) for i in range(3)] if isinstance(v, list) else sum(c[b[2]][k] for c in rows)
                                     for k, v in counts().items()} for b in STEP_BINS}
    return table, {arm: dict(draws_sha256=j["draws_sha256"], fall_share_expected=j["fall_share_expected"], groups=j["groups"]) for arm, (j, _) in fits.items()}


def steps_text(table, fits):
    head = "  steps      recorded withheld " + "".join(f"| {arm + ': possible drawn times':34s}" for arm in fits)
    def block(name):
        out = [f" {name}"]
        for b, c in table[name].items():
            out.append(f"  {b:9s} {c['recorded']:9d} {c['withheld']:8d} " + "".join(f"| {'':12s}{c[k][0]:8d} {c[k][1]:5d} {c[k][2]:7d}" for k in fits))
        return out
    whole = [n for n in table if n.endswith(", ALL")]
    top = ["B2 falls by steps after the start. possible = a target of at least one window; drawn = drawn at least once; times = all draws in one fit",
           "the draws of T23's refit 1 came back (same sha256)", head] + [x for n in whole for x in block(n)]
    top.append("  share of fall windows in the standard draws: " + ", ".join(f"{k} {v['fall_share_expected']:.4f}" for k, v in fits.items()))
    return top, [head] + [x for n in table if n not in whole for x in block(n)]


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
    table, fits = steps_table(a, per)
    top, rest = steps_text(table, fits)
    return dict(sources=per, totals=tot, share_40_55=share, steps=table, fits=fits), "\n".join(L + top + ["---- per walker"] + rest) + "\n"


# ----------------------------------------------------------------------------- data

def pool_sources(pool):
    """The pool's recordings with their withheld episodes; every file bound to the manifest's hashes."""
    man = read_json(pool / "manifest.json")
    out = []
    for x in man["source_order"]:
        s, w = man["sources"][x["tag"]], pool / x["sub"] / "withheld.json"
        bound(s["path"], s["sha256"], f"source {x['tag']}")
        bound(w, man["outputs"][f"{x['sub']}_withheld_sha256"], "withheld list")
        out.append(dict(held_falls=[e for e in read_json(w) if e["kind"] == "fall"], reset_torque=man.get("reset_torque", "zero"), tag=x["tag"], path=s["path"], sha256=s["sha256"], counts=s["counts"],
                        withheld={(e["env"], e["first"], e["last"]) for e in read_json(w)}))
    return out


def load_source(x, norm):
    """Finished episodes with .held and .rows (segment rows), floor, walker."""
    import go2_c0_check as g
    import go2_d2_qualify as q
    import go2_startup_prepare as sp
    tr, meta = q.load(x["path"])
    eps = g.episodes_of(tr, norm, x["tag"])[0]
    for ep in eps:
        ep.held = (ep.env, ep.first, ep.first + ep.L - 1) in x["withheld"]
        ep.step = int(tr["episode_step"][ep.first + ep.L - 1, ep.env])
        ep.front = int(tr["episode_step"][ep.first, ep.env] == 1)
        ep.rows = ep.L + ep.front
        if ep.kind == "fall" and ep.L < KEEP:                              # the reset row in front, as in the training segments
            z = lambda v, k: ((v - norm[f"{k}_mean"]) / norm[f"{k}_std"]).astype(np.float32)
            st, act = sp.reset_state(tr, ep.env, ep.first, x["reset_torque"]), tr["previous_action"][ep.first, ep.env]
            ep.full = SimpleNamespace(S=np.vstack([z(st, "state")[None], ep.S]) if ep.front else ep.S,
                                      A=np.vstack([z(act, "action")[None], ep.A]) if ep.front else ep.A)
    n = {h: sum(ep.kind == "fall" and ep.held == h for ep in eps) for h in (False, True)}
    need((n[False], n[True]) == (x["counts"]["training_falls"], x["counts"]["withheld_falls"]),
         f"{x['tag']}: {n[False]} training and {n[True]} withheld falls; the pool's manifest says {x['counts']}")
    return eps, floor(float((meta.get("friction_shift") or {}).get("factor") or 1.0)), walker(meta)


def fall_ends(eps, held, t24):
    return [(i, ep.L - 1) for i, ep in enumerate(eps) if ep.kind == "fall" and ep.held == held and ep.L >= t24.H + t24.W]


def short_ends(eps, held):
    """Falls below 82 recorded rows that can be read BACK rows before the fall after 8 own steps, and how many cannot."""
    pick = [ep for ep in eps if ep.kind == "fall" and ep.held == held and ep.L < KEEP]
    ok = [ep for ep in pick if ep.rows - BACK - max(SHORT_HS) >= (1 if ep.front else 32)]
    return ok, len(pick) - len(ok)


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


def short_arrays(sd, eps, norm, hr):
    """Order B3: per short fall the tilt error (deg) of a free forecast of h steps that ends at target row 40 (BACK rows before the
    fall) or 50 (the fall row); history = every real row before it, zero memory."""
    import go2_d2_qualify as q
    if not eps:
        return None
    raw = lambda X: q.tilt_deg((X * norm["state_std"] + norm["state_mean"])[..., 6:9])
    true, n = [raw(ep.full.S) for ep in eps], np.array([ep.rows for ep in eps])
    d = dict(step=np.array([ep.step for ep in eps]))
    for t, back in ((T, BACK), (50, 0)):
        for h in SHORT_HS:
            at = n - 1 - back
            err = np.empty((len(eps), len(sd.state_heads)))
            for j in sorted(set(at - h + 1)):                              # one history length at a time: no padding
                idx = np.flatnonzero(at - h + 1 == j)
                X = hr.rollout(sd, [eps[i].full for i in idx], [(k, int(j)) for k in range(len(idx))], 0, h, int(j))
                err[idx] = raw(X[:, :, h - 1]) - np.array([true[i][at[i]] for i in idx])[:, None]
            d[f"e_{t}_{h}"], d[f"D_{t}_{h}"] = err, np.array([true[i][at[i]] - true[i][at[i] - h] for i in range(len(eps))])
    return d


def short_cell(parts, lo=0, hi=10 ** 9):
    """The readout of `cell` for short falls with lo <= steps after the start <= hi."""
    parts = [p for p in parts if p is not None]
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]} if parts else dict(step=np.empty(0))
    m = (d["step"] >= lo) & (d["step"] <= hi)
    if not m.any():
        return dict(n=0)
    e, D = (lambda t, h: d[f"e_{t}_{h}"][m]), (lambda t, h: d[f"D_{t}_{h}"][m])
    c = lambda t, h: float(1 + e(t, h).mean() / D(t, h).mean()) if D(t, h).mean() else None
    i = np.random.default_rng(0).integers(0, m.sum(), (2000, m.sum()))
    pers = float(np.sqrt((D(T, H8) ** 2).mean()))
    return dict(n=int(m.sum()), kept={t: {h: c(t, h) if h in SHORT_HS else None for h in SHOW} for t in (T, 50)},
                err8=float(np.sqrt((e(T, H8) ** 2).mean(0)).mean()) / pers if pers else None, missed=None, missed_rec=None,
                kept8_ci=[float(v) for v in np.percentile(1 + e(T, H8).mean(1)[i].mean(1) / D(T, H8)[i].mean(1), [2.5, 97.5])])


def draw_states(sd, seed=0):
    """Order A6: from now on every state head returns a draw (mean + predicted spread x noise), so each scorer that feeds a head's
    output back follows a drawn future. The noise restarts at sd.reset(): T26's gate (same start of every rollout) still holds."""
    import torch
    gen = torch.Generator().manual_seed(seed)
    reset = sd.reset

    def restart():
        gen.manual_seed(seed)
        reset()
    sd.reset = restart
    for head in sd.state_heads:
        head.register_forward_hook(lambda _m, _x, out: (out[0] + out[1] * torch.randn(out[0].shape, generator=gen), *out[1:]))
    return sd


def kept8(c):
    return c["kept"][T][H8] if c["n"] else None


def copies(c):
    return kept8(c) is not None and GOOD <= kept8(c) <= HIGH and c["err8"] <= ERR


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
    got, short, lost, totals = {}, {}, {}, {f: [0, 0] for f in FALLS}
    for x in sources:
        eps, f, w = load_source(x, norm)
        train = [ep for ep in eps if ep.kind == "fall" and not ep.held]
        totals[f][0] += len(train)
        totals[f][1] += sum(ep.rows >= 82 for ep in train)
        for held in (False, True):
            ends = fall_ends(eps, held, t24)
            split = "withheld" if held else "training"
            early, skipped = short_ends(eps, held)
            if x["sha256"] in common:
                lost[f, split] = lost.get((f, split), 0) + skipped
                for n, sd in sds.items():
                    short.setdefault((n, f, split), []).append(short_arrays(sd, early, norm, hr))
            for n, sd in sds.items():
                got.setdefault(n, []).append(dict(floor=f, walker=w, split=split, sha256=x["sha256"],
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
    early = {n: {f: {s: dict(all=short_cell(short[n, f, s]), too_short=lost[f, s], steps={b[2]: short_cell(short[n, f, s], *b[:2]) for b in STEP_BINS[:-1]})
                     for s in ("training", "withheld")} for f in FALLS} for n in sds}
    out = dict(self_check=check, models={n: dict(path=str(p), sha256=sha256(p)) for n, p in paths.items()}, results=res, short=early, readings=read,
               limits=dict(row=T, h=H8, good=GOOD, bad=BAD, high=HIGH, err=ERR))
    return out, text_a1(res, read, check, early)


def short_text(early, f, s):
    """Order B3: one row per model, one column per steps-after-start bin."""
    first = next(iter(early.values()))[f][s]
    L = [f"B3 short episodes, {f} floor, {s} falls below 82 rows: kept at h8, 10 rows before the fall (n; {first['too_short']} more are too short to read)",
         f"  {'steps':11s}" + "".join(f"{b + ' (' + str(c['n']) + ')':>12s}" for b, c in first["steps"].items()) + f"{'all (' + str(first['all']['n']) + ')':>12s}   err | at the fall row"]
    for n, r in early.items():
        c = r[f][s]
        L.append(f"  {n:11s}" + "".join(f"{fmt(kept8(v)):>12s}" for v in (*c["steps"].values(), c["all"])) +
                 (f"  {fmt(c['all']['err8'])} | {fmt(c['all']['kept'][50][H8])}" if c["all"]["n"] else ""))
    return L


def text_a1(res, read, check, early):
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
    L += short_text(early, "nominal", "training")
    L += [f"H24 nominal, h8 with 95 % interval: training {ci(r['training']['all'])}, withheld {ci(r['withheld']['all'])}",
          "A1 READING: " + "; ".join(f"{sum(v == k for v in read.values())} of {len(read)} {k}" for k in dict.fromkeys(read.values())),
          "---- per walker (training | withheld); * = this model was not trained on this walker's recording"]
    for f in FALLS:
        for n in res:
            tr, wh = res[n][f]["training"]["walkers"], res[n][f]["withheld"]["walkers"]
            L.append(f"{f} {n}")
            L += [f"  {w:22s}{' ' if tr[w]['trained_on'] else '*'} | {line(tr[w])} | {line(wh[w])}" for w in tr]
        L.append("")
    for f, s in (("nominal", "withheld"), ("x0.30", "training"), ("x0.30", "withheld")):
        L += short_text(early, f, s) + [""]
    L.append("at the fall row (50), pooled: kept at h " + "/".join(map(str, SHOW)) + ", training | withheld; missed on recorded states")
    for f in FALLS:
        for n in res:
            t, w = (res[n][f][s]["all"] for s in ("training", "withheld"))
            k = lambda c: " ".join(fmt(c["kept"][50][h]) for h in SHOW) + f" ({c['missed_rec']:.2f})" if c["n"] else "-"
            L.append(f"  {f} {n:11s} {k(t)} | {k(w)}")
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------- copy test (order B1)

def nominal_falls(a, norm, t24, kind):
    """The nominal falls of the pool that the copy test can use. long: >= 82 recorded rows (T24's window ends); short: below."""
    out = []
    for x in pool_sources(a.pool):
        eps, f, w = load_source(x, norm)
        if f == "nominal":
            for held in (False, True):
                pick = short_ends(eps, held)[0] if kind == "short" else [eps[i] for i, _ in fall_ends(eps, held, t24)]
                out += [dict(name=segment_name(x["tag"], ep), ep=ep, held=held, walker=w, rows=ep.rows) for ep in pick]
    return out


def score_falls(sd, xs, kind, norm, t24, hr):
    eps = [x["ep"] for x in xs]
    if kind == "short":
        return short_cell([short_arrays(sd, eps, norm, hr)])
    return cell([replay(sd, eps, [(i, ep.L - 1) for i, ep in enumerate(eps)], norm, t24, hr)], hr)


def raw_norm(path):
    with np.load(safe(path)) as z:
        return {k: np.asarray(z[k], np.float32).reshape(-1) for k in ("state_mean", "state_std", "action_mean", "action_std")}


def run_pool(a):
    """Writes <out>/segments, startup.json; the returned record becomes pool.json."""
    hr, sc, t24 = old_tools(a.tools)
    man, t25, norm_path = bind(a, sc)
    check = self_check(a, man, t25, norm_path, hr, sc, t24)
    print(f"SELF-CHECK OK: T26's numbers are back (worst gap {check['worst_gap']:.1e})", flush=True)
    startup = set(read_json(a.pool / "startup.json")["segments"])
    falls, rng = nominal_falls(a, raw_norm(norm_path), t24, a.kind), np.random.default_rng(a.seed)
    cand = [x for x in falls if not x["held"]]
    need(len(cand) >= a.falls, f"only {len(cand)} nominal training falls of this kind ({a.kind}), {a.falls} asked")
    pick = [cand[i] for i in sorted(rng.choice(len(cand), a.falls, replace=False))]
    names, walkers = {x["name"] for x in pick}, {x["walker"] for x in pick}
    left = [x for x in falls if x["name"] not in names and x["walker"] in walkers]
    need(len(left) >= a.other, f"only {len(left)} other falls of the same walkers ({a.kind}), {a.other} asked")
    other = [left[i] for i in sorted(rng.choice(len(left), a.other, replace=False))]
    whole = min((x for x in pick if x["name"] in startup), key=lambda x: x["rows"], default=None)
    need(whole is not None, "no chosen fall starts at a reset row; take another --seed")
    seg = a.out / "segments"
    seg.mkdir(parents=True)
    lines = ["name,steps,rows,num_envs"]
    for x in pick:
        rows = (a.pool / "segments" / f"{x['name']}.csv").read_text().splitlines()
        need(len(rows) == x["rows"], f"{x['name']}: {len(rows)} rows, the recording gives {x['rows']}")
        rows = rows if a.kind == "short" or x is whole else rows[-KEEP:]
        (seg / f"{x['name']}.csv").write_text("\n".join(rows) + "\n")
        lines.append(f"{x['name']},{len(rows)},{len(rows)},1")
    (seg / "manifest.csv").write_text("\n".join(lines) + "\n")
    (a.out / "startup.json").write_text(json.dumps(dict(segments=[x["name"] for x in pick if x["name"] in startup] if a.kind == "short" else [whole["name"]])))
    h24 = man["inputs"]["h24_model"]
    per = {w: sum(x["walker"] == w for x in pick) for w in sorted({x["walker"] for x in cand})}
    return dict(kind=a.kind, self_check=check, other=[x["name"] for x in other], names=[x["name"] for x in pick], seed=a.seed, keep_rows=KEEP, whole=whole["name"], walkers=per, candidates=len(cand),
                h24=h24["path"], h24_sha256=h24["sha256"], norm=norm_path, norm_sha256=man["inputs"]["t16_norm"]["sha256"]), \
        (f"copy pool ({a.kind}): {len(pick)} of {len(cand)} nominal training falls, {'whole' if a.kind == 'short' else f'last {KEEP} rows each'}; per walker {per}\n"
         f"other falls: {len(other)} of {len(left)} of the same walkers, {sum(x['held'] for x in other)} of them withheld from every fit\n")


def b1_reading(same, other):
    """RULE on the cells of the versions `today` and `closed` (same falls, other falls)."""
    cells = [same["today"], same["closed"]]
    if any(kept8(c) is None for c in cells):
        return "4. NO CONCLUSION: continue as planned"
    if all(kept8(c) < BAD for c in cells):
        return "1. STOP: models 4 and 5 need chance before job 4 starts"
    odd = [c for c in (*cells, *other.values()) if kept8(c) is not None and kept8(c) >= GOOD and not copies(c)]
    if odd:
        return "4. NO CONCLUSION: a version passes 80 % but tips too much or on the wrong falls"
    today, closed = (kept8(c) >= GOOD for c in cells)
    if closed and not today:
        return "2. THE HOLES ARE THE CAUSE: continue with job 4"
    if closed and today and all(other[k]["n"] and kept8(other[k]) is not None and kept8(other[k]) < GOOD for k in ("today", "closed")):
        return "3. WE NEED DIFFERENT FALLS: job 3 is the main step"
    return "4. NO CONCLUSION: continue as planned"


def still_falling(log):
    v = [x["state_loss"] for x in log]
    return v[-1] < 0.9 * v[max(0, round(0.75 * len(v)) - 1)]


def run_copy(a):
    hr, sc, t24 = old_tools(a.tools)
    rec = read_json(a.copy_pool / "pool.json")
    wms = dict(x.split("=", 1) for x in a.wm)
    need({"today", "closed"} <= set(wms) and "H24" not in wms, "--wm needs today=PATH and closed=PATH")
    pilots = {n: read_json(p + ".pilot.json") for n, p in wms.items()}
    base = pilots["today"]
    for n, p in pilots.items():
        need(p["init_sha256"] == rec["h24_sha256"] and p["norm_sha256"] == rec["norm_sha256"] and p["pool_falls"] == len(rec["names"]) and
             p["pool_rows"] == base["pool_rows"], f"{n} was not trained from H24 on this copy pool")
        need(all(p[k] == base[k] for k in ("script_sha256", "seed", "lr", "iterations", "num_mini_batches", "mini_batch_size", "startup_forecast",
                                           "startup_minibatches", "aux_sha256")), f"{n} and today do not have the same settings")
    windows = {n: (p["forecast_groups"], p["reach_fall"], p["startup_forecast"], p["event_weight"], p["match_target_rows"]) for n, p in pilots.items()}
    need(windows["today"] == ([24], False, 8, None, None) and windows["closed"] == ([1, 4, 8, 24], True, 8, None, None), f"not the two versions of order B1: {windows}")
    sds, norm = load_models({"H24": bound(rec["h24"], rec["h24_sha256"], "H24"), **{n: safe(p) for n, p in wms.items()}},
                            bound(rec["norm"], rec["norm_sha256"], "normalizer"), t24)
    for n, p in pilots.items():
        if p["state_loss"] == "gaussian_nll":
            draw_states(sds[n])
    falls = nominal_falls(a, norm, t24, rec["kind"])
    names, other = set(rec["names"]), set(rec["other"])
    need(names <= {x["name"] for x in falls if not x["held"]} and other <= {x["name"] for x in falls} - names, "the copy pool's falls are not in --pool")
    groups = {"same falls": [x for x in falls if x["name"] in names], "other falls": [x for x in falls if x["name"] in other],
              "all withheld falls": [x for x in falls if x["held"]]}
    res = {g: {n: score_falls(sd, xs, rec["kind"], norm, t24, hr) for n, sd in sds.items()} for g, xs in groups.items()}
    verdict = b1_reading(res["same falls"], res["other falls"])
    L = [f"B1 copy test, {rec['kind']} falls: H24 trained {base['iterations'] * base['num_mini_batches']} more updates on {len(names)} nominal falls only "
         f"(batch {base['mini_batch_size']}, lr {base['lr']:g}, {base['device']}). T26's numbers came back first (worst gap {rec['self_check']['worst_gap']:.1e})"]
    for n, p in pilots.items():
        log = p["log"]
        L.append(f"  {n}: loss at the first entry, 1/4, 1/2, 3/4, end " + " ".join(f"{log[max(0, round(f * len(log)) - 1)]['state_loss']:.3f}" for f in (0, .25, .5, .75, 1)) +
                 f"; {p['wall_s'] / 60:.0f} min; different falls drawn {p['different_falls']} of {p['pool_falls']}" +
                 (" | WARNING: the loss still falls, longer training could change the reading" if still_falling(log) else "") +
                 (" | scored on drawn states" if p["state_loss"] == "gaussian_nll" else ""))
    L.append(f"{'share of the tipping kept':34s}{HEAD}  h8 with 95 % interval")
    for g, r in res.items():
        L += [f"  {g:20s} {n:10s} {line(c)}" + (f"  [{c['kept8_ci'][0]:.2f}, {c['kept8_ci'][1]:.2f}]" if c["n"] else "") for n, c in r.items()]
    L += [RULE, f"B1 READING: {verdict}" if rec["kind"] == "long" else f"SHORT FALLS, description only (the rule is written for the long falls; it would say: {verdict})"]
    return dict(results=res, reading=verdict, rule=RULE, kind=rec["kind"], pilots=pilots, wm_sha256={n: sha256(p) for n, p in wms.items()}), "\n".join(L) + "\n"


# ----------------------------------------------------------------------------- main

def main(argv=None):
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument("what", choices=("a3", "a1", "pool", "copy"))
    pa.add_argument("--run", type=Path, default=Path("logs/p2/t23_restored_1209_1136"))
    pa.add_argument("--pool", type=Path, default=None, help="default <run>/prepare/r1/data")
    pa.add_argument("--fits", type=Path, default=Path("logs/p2/t25_fitpair_1210_1423"))
    pa.add_argument("--score", type=Path, default=None, help="T25's score.json (default <fits>/score_1210_1638/score.json)")
    pa.add_argument("--nominal", type=Path, default=Path("logs/p2/t24_nominal_rec_1210_1103"))
    pa.add_argument("--t26", type=Path, help="a1, pool: T26's horizon.json")
    pa.add_argument("--tools", type=Path, required=True, help="folder with the pinned T24-T26 tools")
    pa.add_argument("--falls", type=int, default=100, help="pool: number of falls")
    pa.add_argument("--other", type=int, default=40, help="pool: number of other falls of the same walkers")
    pa.add_argument("--kind", choices=("long", "short"), default="long", help="pool: falls of >= 82 recorded rows, or below")
    pa.add_argument("--seed", type=int, default=0, help="pool: draw of the falls")
    pa.add_argument("--copy-pool", type=Path, help="copy: the folder that pool wrote")
    pa.add_argument("--wm", nargs="+", default=[], metavar="NAME=PATH", help="copy: the fitted versions, today and closed")
    pa.add_argument("--out", type=Path, required=True, help="new folder")
    a = pa.parse_args(argv)
    t0 = time.time()
    try:
        need(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "set CUDA_VISIBLE_DEVICES= (empty): this tool never uses the GPU")
        a.pool, a.score = a.pool or a.run / "prepare/r1/data", a.score or a.fits / "score_1210_1638/score.json"
        for p in (a.run, a.pool, a.fits, a.score, a.nominal, a.tools, a.out, *(x for x in (a.t26, a.copy_pool) if x), *(x.split("=", 1)[-1] for x in a.wm)):
            safe(p)
        need(not a.out.exists(), f"{a.out} exists")
        need(a.what not in ("a1", "pool") or a.t26, "a1 and pool need --t26")
        need(a.what != "copy" or (a.copy_pool and a.wm), "copy needs --copy-pool and --wm")
        res, text = dict(a3=run_a3, a1=run_a1, pool=run_pool, copy=run_copy)[a.what](a)
        a.out.mkdir(parents=True, exist_ok=a.what in ("pool", "a3"))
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
