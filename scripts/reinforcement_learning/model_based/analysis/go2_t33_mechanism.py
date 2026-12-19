#!/usr/bin/env python3
"""T33: imagination gap and uncertainty mechanism on the 18 T32 round-1 trace lanes (ON = U_1,k, OFF = OFF_1,k, F = F_1,k
x blocks 1-3 x x0.30 / x1.0). Descriptive, CPU only, read only; writes only --out (a new folder): t33.json, t33.txt.
Pre-registration: CoGaR/t33_mechanism/PREREG.md (sha256 PREREG_SHA below; --prereg checks a copy). Analyses (1)-(7)
and the H1-H5 decision rules are the ones registered there; nothing here may differ from it.

Reused unchanged, pinned by sha256: t32_optimism.py (manifest binding and re-hashing, episodes, windows, movement,
bootstrap helpers, library loader) and, through it, t31_rekap.roll (the forecast: recorded actions, head h drives copy h).

Usage (from a worktree root, so the library path resolves):
  go2_t33_mechanism.py --manifest lanes_r1.json --out <new folder> [--t32-dir /workspace/approvals/t32_optimism]
      [--t31 /workspace/approvals/t31_rekap.py] [--run <T32 run folder>] [--t32-json <T32 optimism.json>] [--prereg P]
Exit: 0 done; 1 problems (written and listed) or a failure while loading; 2 refused; 3 gate failed (nothing written).
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""                                       # before anything can import torch
import argparse, hashlib, json, sys, time                                     # noqa: E402
from pathlib import Path                                                      # noqa: E402

import numpy as np                                                            # noqa: E402

PREREG_SHA = "1c913d16ff95a2e12f148d37b8c8bb68f24637b75ff69f61ae4a1be11cab572e"  # CoGaR/t33_mechanism/PREREG.md, 19 Dec 2026
OPT_SHA = "6be723b24e1e95a6a18ac1633627a82f5117cbe907513afbcac8bfc0cd985647"  # t32_optimism.py, frozen 18 Dec
TILT_ENDPOINT_SHA = "7a5d6228879ec1af861d879520eb4bd8a3c8b3e99b8ee346535b18d6ead02fbf"
NORM_PREFIX, FORBIDDEN = "379d11fc16f5", ("anymal", "t15", "holdout", "sealed")
HS, MAIN, LONG = (4, 8, 16, 32), 16, 32
HI = {h: i for i, h in enumerate(HS)}
N_BOOT, SEED, CELLS = 2000, 0, 4_000_000                                      # CELLS: bootstrap weights held per chunk
MIN_W, MIN_EP, MIN_FA, ST_W, ST_EP, COVER = 30, 10, 20, 20, 5, 0.6
TILT_E, WXY_E, CXY_E, TURN, NEAR = (5, 10, 20), (0.5, 1.5), (0.1, 0.5), 0.25, 25
NS = 4 * 3 * 3 * 2
LOW_Q, HIGH_Q, NFOLD, RIDGE = 50, 90, 5, 1.0
GATE_TOL = 1e-5
STATS = ("bias", "mae", "rmse", "p95", "ext5", "ext10")
GRAV = slice(6, 9)
OCC = dict(tilt_ge10=lambda r: r["tilt"] >= 10, tilt_ge20=lambda r: r["tilt"] >= 20, wxy_ge1=lambda r: r["wxy"] >= 1,
           w_ge2=lambda r: r["w"] >= 2, speed=lambda r: r["v"], cmd_speed=lambda r: r["cxy"],
           turn_cmd=lambda r: r["cwz"] >= TURN, near_change=lambda r: r["since"] <= NEAR, act=lambda r: r["act"],
           dact=lambda r: r["dact"])
QUANT = ("tilt", "wxy", "act", "dact")
HIST = dict(tilt=(5, 10, 15, 20, 30, 45), wxy=(0.25, 0.5, 1, 1.5, 2, 3))
B_COLS = ("tilt0", "w0", "wxy0", "v0", "cxy", "cwz", "dtilt4", "kin16", "since", "chg_fwd")
opt = None                                                                    # t32_optimism, set by load_opt


class Refuse(Exception):
    pass


class Gate(Exception):
    pass


def need(ok, text, exc=Refuse):
    if not ok:
        raise exc(text)


def load_opt(d):
    global opt
    p = (Path(d) / "t32_optimism.py").resolve()
    need(p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() == OPT_SHA,
         f"{p} is not the frozen t32_optimism.py ({OPT_SHA[:12]})")
    sys.path.insert(0, str(p.parent))
    import t32_optimism
    opt = t32_optimism
    need(Path(opt.__file__).resolve() == p, f"another t32_optimism.py is already loaded ({opt.__file__})")
    need(opt.endpoint_sha() == TILT_ENDPOINT_SHA, "the T32 tilt endpoint changed")
    return opt


# ----------------------------------------------------------------------------- binding and checks

def check_design(lanes, norm):
    need(norm["sha256"].startswith(NORM_PREFIX), f"normalizer sha256 {norm['sha256'][:12]}, registered {NORM_PREFIX}")
    keys = sorted((l["block"], l["arm"], l["friction"]) for l in lanes)
    want = sorted((b, a, f) for b in (1, 2, 3) for a in opt.ARMS for f in opt.FRICTIONS)
    need(keys == want, f"lanes are not 3 blocks x {opt.ARMS} x {opt.FRICTIONS}: {keys}")
    refs = {l["reference_model"]["sha256"]: l["reference_model"] for l in lanes if l["reference_model"]}
    need(len(refs) == 1 and all(l["reference_model"] for l in lanes if l["arm"] == "F"), "wants exactly one H24 reference")
    h24 = next(iter(refs.values()))
    paths = [norm["path"], h24["path"]] + [l["model"]["path"] for l in lanes] + [r["path"] for l in lanes for r in l["recordings"]]
    bad = [p for p in paths if any(w in p.lower() for w in FORBIDDEN)]
    need(not bad, f"holdout-like input paths refused: {bad}")
    need(all(l["model"]["sha256"] != h24["sha256"] for l in lanes), "a block model is H24 itself")
    return h24


def fit_separation(run, lanes, h24):
    """(a) every trace is newer than its block model and H24; (b) no fit-stage JSON of the round-1 launch (<run>/r1, where
    M_1,k was prepared, split, refitted and recalibrated) names a trace sha256 or r1_traces."""
    if not run:
        return dict(checked=False, ok=False, problems=["fit separation not verified (no --run)"])
    run, P = Path(run), []
    need(run.is_dir(), f"no run folder {run}")
    for l in lanes:
        for r in l["recordings"]:
            t = os.path.getmtime(r["path"])
            P += [f"{r['path']} is not newer than {m['path']}" for m in (l["model"], h24) if os.path.getmtime(m["path"]) >= t]
    shas, n = {r["sha256"] for l in lanes for r in l["recordings"]}, 0
    for p in sorted((run / "r1").rglob("*.json")):
        if not {"prepare", "split", "refit", "retrain"} & set(p.relative_to(run / "r1").parts[:-1]):
            continue
        n += 1
        s = p.read_text(errors="replace")
        hit = [x[:12] for x in sorted(shas) if x in s] + (["r1_traces"] if "r1_traces" in s else [])
        if hit:
            P.append(f"{p} names trace(s) {hit}")
    if not n:
        P.append(f"no JSON under prepare/split/refit/retrain in {run / 'r1'}")
    return dict(checked=True, ok=not P, n_fit_json=n, problems=P)


# ----------------------------------------------------------------------------- rows, windows, forecasts

def rows_since(ch):
    last = np.maximum.accumulate(np.where(ch, np.arange(len(ch)), -1))
    return np.where(last >= 0, np.arange(len(ch)) - last, np.inf)


def episode_rows(ep, norm, tilt):
    """Raw per-row quantities of one episode."""
    s = ep.S[:, :9].astype(np.float64) * norm["state_std"][:9] + norm["state_mean"][:9]
    a = ep.A.astype(np.float64) * norm["action_std"] + norm["action_mean"]
    c = np.asarray(ep.feat[:, :3], np.float64)
    ch = np.r_[False, (np.abs(np.diff(c, axis=0)) > 1e-6).any(1)]
    nrm = np.linalg.norm
    return dict(tilt=tilt(s[:, GRAV]), wxy=nrm(s[:, 3:5], axis=1), w=nrm(s[:, 3:6], axis=1), v=nrm(s[:, 0:2], axis=1),
                cxy=nrm(c[:, :2], axis=1), cwz=np.abs(c[:, 2]), act=nrm(a, axis=1),
                dact=np.r_[np.nan, nrm(np.diff(a, axis=0), axis=1)], change=ch, since=rows_since(ch))


def stratum(tilt0, wxy0, cxy, cwz):
    tb, wb, cb = (np.searchsorted(e, x, side="right") for e, x in ((TILT_E, tilt0), (WXY_E, wxy0), (CXY_E, cxy)))
    return ((tb * 3 + wb) * 3 + cb) * 2 + (cwz >= TURN)


def window_feats(R, starts):
    """Origin-row features of every window (origin t = j - 1); R = per-episode rows."""
    g = lambda k, d=0: np.array([R[i][k][j - 1 - d] for i, j in starts], np.float64)
    tilt0, d4 = g("tilt"), g("tilt") - g("tilt", 4)
    chg_fwd = np.array([R[i]["change"][j:j + MAIN].any() for i, j in starts])
    steady = np.array([not R[i]["change"][j - opt.H_CTX + 1:j + MAIN].any() for i, j in starts])
    f = dict(tilt0=tilt0, w0=g("w"), wxy0=g("wxy"), v0=g("v"), cxy=g("cxy"), cwz=g("cwz"), dtilt4=d4, kin16=tilt0 + 4 * d4,
             since=np.minimum(g("since"), 50.0), chg_fwd=chg_fwd.astype(np.float64), steady=steady)
    f["stratum"] = stratum(f["tilt0"], f["wxy0"], f["cxy"], f["cwz"])
    return f


def forecast(t31, sd, eps, starts, norm, tilt, ctx=False):
    """Per window: signed tilt e, orientation / angular / linear errors and u per copy at HS [n, E, 4] (NaN at h 32 for
    short windows), trajectory spread s [n, 4], u1, u16m; with ctx also log(u_imag / u_ctx) [n, E, 3] at h 4, 8, 16."""
    sm, ss = norm["state_mean"][:9].astype(np.float64), norm["state_std"][:9].astype(np.float64)
    n, out, gated = len(starts), {}, False
    long = np.array([eps[i].L >= j + LONG for i, j in starts], bool)
    for last, sel in ((LONG, np.flatnonzero(long)), (MAIN, np.flatnonzero(~long))):
        for c in range(0, len(sel), opt.CHUNK):
            ix = sel[c:c + opt.CHUNK]
            st = [starts[k] for k in ix]
            X, _, U, _ = t31.roll(sd, eps, st, 0, last, opt.H_CTX, norm)
            if last == LONG and not gated:                                  # gate: a longer roll keeps its first 16 rows
                X16, _, U16, _ = t31.roll(sd, eps, st, 0, MAIN, opt.H_CTX, norm)
                gap = max(float(np.abs(X[:, :, :MAIN] - X16).max()), float(np.abs(U[:, :, :MAIN] - U16).max()))
                need(gap <= GATE_TOL, f"rows 1..16 of the 32-row roll differ from the 16-row roll by {gap:.2e}", Gate)
                gated = True
            E = X.shape[1]
            if not out:
                out = {k: np.full((n, E, len(HS)), np.nan, np.float32) for k in ("e", "ori", "ang", "lin", "u")}
                out.update(s=np.full((n, len(HS)), np.nan), u1=np.empty(n), u16m=np.empty(n))
                if ctx:
                    out["lr"] = np.full((n, E, 3), np.nan)
            rec = np.stack([eps[i].S[j:j + last, :9] for i, j in st]).astype(np.float64) * ss + sm
            pr = X[..., :9].astype(np.float64) * ss + sm
            for h in HS:
                if h > last:
                    continue
                k, p, r = HI[h], pr[:, :, h - 1], rec[:, None, h - 1]
                tp = tilt(p[..., GRAV])
                out["e"][ix, :, k] = tp - tilt(r[..., GRAV])
                cos = (p[..., GRAV] * r[..., GRAV]).sum(-1) / np.maximum(
                    np.linalg.norm(p[..., GRAV], axis=-1) * np.linalg.norm(r[..., GRAV], axis=-1), 1e-12)
                out["ori"][ix, :, k] = np.degrees(np.arccos(np.clip(cos, -1, 1)))
                out["ang"][ix, :, k] = np.linalg.norm(p[..., 3:6] - r[..., 3:6], axis=-1)
                out["lin"][ix, :, k] = np.linalg.norm(p[..., 0:3] - r[..., 0:3], axis=-1)
                out["u"][ix, :, k] = U[:, :, h - 1]
                out["s"][ix, k] = tp.std(1)
            out["u1"][ix], out["u16m"][ix] = U[:, :, 0].mean(1), U[:, :, :MAIN].mean((1, 2))
            if ctx:                                                         # every input recorded, memory carried
                Uc = t31.roll(sd, eps, st, MAIN, MAIN, opt.H_CTX, norm)[2]
                rel = float(np.abs(Uc[:, :, 0] - U[:, :, 0]).max() / max(float(np.abs(U[:, :, 0]).max()), 1e-12))
                need(rel <= GATE_TOL, f"step-1 disagreement differs between the imagined and context rolls ({rel:.2e})", Gate)
                for q, h in enumerate((4, 8, 16)):
                    out["lr"][ix, :, q] = np.log(U[:, :, h - 1]) - np.log(Uc[:, :, h - 1])
    out["long"] = long
    return out


# ----------------------------------------------------------------------------- statistics

def draw(cl, rng):
    """Episode resample counts [N_BOOT, clusters] (the draw of t32_optimism.cluster_boot) and window -> cluster index."""
    _, inv = np.unique(np.asarray(cl).astype(str), return_inverse=True)
    nc = int(inv.max()) + 1
    idx = rng.integers(0, nc, (N_BOOT, nc))
    return np.stack([np.bincount(r, minlength=nc) for r in idx]).astype(np.float64), inv


def chunks(n):
    step = max(1, CELLS // max(n, 1))
    return [(b, min(b + step, N_BOOT)) for b in range(0, N_BOOT, step)]


def wstats(v, W):
    """v [n] signed window errors, W [B, n] weights -> {stat: [B]}."""
    a, S = np.abs(v), W.sum(1)
    o = np.argsort(a, kind="stable")
    k = (np.cumsum(W[:, o], 1) < 0.95 * S[:, None]).sum(1)
    return dict(bias=W @ v / S, mae=W @ a / S, rmse=np.sqrt(W @ (v * v) / S), p95=a[o][np.minimum(k, len(a) - 1)],
                ext5=W @ (a > 5.0) / S, ext10=W @ (a > 10.0) / S)


def point(v, w=None):
    return {k: float(x[0]) for k, x in wstats(v, (np.ones(len(v)) if w is None else w)[None]).items()}


def boot(vs, cl, w, rng):
    """vs: one array or a list of arrays on the same windows (paired); one episode draw -> [{stat: [N_BOOT]}]."""
    vs = vs if isinstance(vs, list) else [vs]
    C, inv = draw(cl, rng)
    w = np.ones(len(inv)) if w is None else w
    out = [{k: np.empty(N_BOOT) for k in STATS} for _ in vs]
    for b0, b1 in chunks(len(inv)):
        W = C[b0:b1][:, inv] * w
        for o, v in zip(out, vs):
            for k, x in wstats(v, W).items():
                o[k][b0:b1] = x
    return out


def ci(b):
    b = b[np.isfinite(b)]
    return [float(x) for x in np.percentile(b, [2.5, 97.5])] if len(b) else [None, None]


def werr(w, model, h=MAIN):
    return w[model]["e"][:, :, HI[h]].astype(np.float64).mean(1)


def supported(m, cl, n_min=MIN_W, ep_min=MIN_EP):
    return int(m.sum()) >= n_min and len(set(cl[m])) >= ep_min


def two_sample(off, on, model, mo, mn, wo=None, wn=None):
    """D = stat(OFF) - stat(ON) at h 16 with the two-sample episode bootstrap (OFF drawn before ON)."""
    vo, vn = werr(off, model)[mo], werr(on, model)[mn]
    rng = np.random.default_rng(SEED)
    bo = boot(vo, off["cluster"][mo], None if wo is None else wo[mo], rng)[0]
    bn = boot(vn, on["cluster"][mn], None if wn is None else wn[mn], rng)[0]
    po, pn = point(vo, None if wo is None else wo[mo]), point(vn, None if wn is None else wn[mn])
    return {k: dict(D=po[k] - pn[k], ci=ci(bo[k] - bn[k]), off=po[k], on=pn[k]) for k in STATS}


def strata_weights(off, on, mo, mn):
    """Supported strata, coverage and direct-standardization weights (0 outside support) for OFF and ON windows."""
    def tab(w, m):
        s, cl = w["stratum"][m], w["cluster"][m]
        return np.bincount(s, minlength=NS), np.array([len(set(cl[s == k])) for k in range(NS)])
    (no, eo), (nn, en) = tab(off, mo), tab(on, mn)
    sup = (no >= ST_W) & (eo >= ST_EP) & (nn >= ST_W) & (en >= ST_EP)
    info = dict(n_supported=int(sup.sum()), coverage_off=float(no[sup].sum() / max(no.sum(), 1)),
                coverage_on=float(nn[sup].sum() / max(nn.sum(), 1)))
    info["outside_off"], info["outside_on"] = 1 - info["coverage_off"], 1 - info["coverage_on"]
    info["adequate"] = bool(sup.any() and min(info["coverage_off"], info["coverage_on"]) >= COVER)
    if not sup.any():
        return None, None, info
    ref = (no + nn) * sup / (no + nn)[sup].sum()

    def wt(w, n):
        s = w["stratum"]
        return np.where(sup[s], ref[s] / np.maximum(n[s] / n[sup].sum(), 1e-300), 0.0)
    return wt(off, no), wt(on, nn), info


def wauc(rank, n_u, y, w):
    wp, wn = np.bincount(rank, w * y, n_u), np.bincount(rank, w * ~y, n_u)
    den = wp.sum() * wn.sum()
    return float((wp * (np.cumsum(wn) - wn + 0.5 * wn)).sum() / den) if den else None


def auc_prep(s):
    u, r = np.unique(s, return_inverse=True)
    return r, len(u)


def logit(X, y):
    X1 = np.column_stack([np.ones(len(X)), X])
    w, P = np.zeros(X1.shape[1]), np.eye(X1.shape[1]) * RIDGE
    P[0, 0] = 0.0
    for _ in range(50):
        p = 1 / (1 + np.exp(-np.clip(X1 @ w, -30, 30)))
        step = np.linalg.solve((X1 * (p * (1 - p))[:, None]).T @ X1 + P + 1e-9 * np.eye(len(w)), X1.T @ (p - y) + P @ w)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def folds_of(cl):
    names, inv = np.unique(np.asarray(cl).astype(str), return_inverse=True)
    f = np.empty(len(names), int)
    f[np.random.default_rng(SEED).permutation(len(names))] = np.arange(len(names)) % NFOLD
    return f[inv]


def oof(F, sets, cl, err=None, y=None):
    """Out-of-fold linear scores per feature set; y from the training folds' 90th percentile of err unless given."""
    fold, n = folds_of(cl), len(F)
    yy, S = np.zeros(n, bool) if y is None else y, {k: np.zeros(n) for k in sets}
    for f in range(NFOLD):
        tr, te = fold != f, fold == f
        if not te.any() or not tr.any():
            continue
        if y is None:
            thr = np.percentile(err[tr], HIGH_Q)
            yy[te] = err[te] > thr
            ytr = err[tr] > thr
        else:
            ytr = y[tr]
        for k, cols in sets.items():
            X = F[:, cols]
            mu, sd = X[tr].mean(0), X[tr].std(0)
            sd[sd == 0] = 1.0
            S[k][te] = np.column_stack([np.ones(te.sum()), (X[te] - mu) / sd]) @ logit((X[tr] - mu) / sd, ytr.astype(np.float64))
    return yy, S


def spearman(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return None
    ra, rb = (np.argsort(np.argsort(x[m])).astype(np.float64) for x in (a, b))
    return float(np.corrcoef(ra, rb)[0, 1])


# ----------------------------------------------------------------------------- per lane

def occupancy(parts, dt_rows):
    """parts: per recording (per-episode rows R, cluster offset). Means with per-episode sums; quantiles, histograms."""
    rows = [r for R, _ in parts for r in R]
    cl = np.concatenate([np.full(len(r["tilt"]), off + i) for R, off in parts for i, r in enumerate(R)])
    cat = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    sums = {}
    for k, fn in OCC.items():
        v = np.asarray(fn(cat), np.float64)
        m = np.isfinite(v)
        _, inv = np.unique(cl[m], return_inverse=True)
        sums[k] = (np.bincount(inv, v[m]), np.bincount(inv).astype(np.float64))
    out = dict(rows=int(len(cl)), episodes=len(rows), means={k: float(s.sum() / n.sum()) for k, (s, n) in sums.items()},
               changes_per_1000s=float(cat["change"].sum() / dt_rows * 1000.0),
               quantiles={k: dict(p95=float(np.nanpercentile(cat[k], 95)), p99=float(np.nanpercentile(cat[k], 99))) for k in QUANT},
               hist={k: dict(edges=list(e), share=(np.bincount(np.searchsorted(e, cat[k], side="right"), minlength=len(e) + 1)
                                                    / len(cl)).tolist()) for k, e in HIST.items()})
    return out, sums


def occ_D(so, sn):
    """Two-sample episode bootstrap of a row mean from per-episode sums (OFF drawn before ON)."""
    rng = np.random.default_rng(SEED)

    def b(s, n):
        idx = rng.integers(0, len(s), (N_BOOT, len(s)))
        return s[idx].sum(1) / n[idx].sum(1)
    bo, bn = b(*so), b(*sn)
    po, pn = so[0].sum() / so[1].sum(), sn[0].sum() / sn[1].sum()
    return dict(D=float(po - pn), ci=ci(bo - bn), off=float(po), on=float(pn))


def lane_errors(w, model):
    out = {}
    for kind in opt.KINDS:
        r = {}
        for h in HS:
            m = opt.mask(w, kind) & np.isfinite(w[model]["e"][:, 0, HI[h]])
            x = dict(n=int(m.sum()), n_episodes=len(set(w["cluster"][m])))
            if supported(m, w["cluster"]):
                x.update(point(werr(w, model, h)[m]), **{c: float(np.nanmean(w[model][c][m, :, HI[h]])) for c in ("ori", "ang", "lin")})
            else:
                x["insufficient"] = "insufficient support"
            r[str(h)] = x
        out[kind] = r
    return out


def attenuation(w):
    out = {}
    for kind in opt.KINDS:
        m = opt.mask(w, kind)
        r = dict(n=int(m.sum()), n_episodes=len(set(w["cluster"][m])))
        if not supported(m, w["cluster"]):
            out[kind] = dict(r, insufficient="insufficient support")
            continue
        for q, h in enumerate((4, 8, 16)):
            lr = w["M"]["lr"][m, :, q].mean(1)
            lo, hi = ci(opt.cluster_boot(lr, w["cluster"][m], np.random.default_rng(SEED)))
            r[str(h)] = dict(gm_ratio=float(np.exp(lr.mean())), ci=[float(np.exp(lo)), float(np.exp(hi))],
                             log_u_imag=float(np.log(w["M"]["u"][m, :, HI[h]]).mean()),
                             log_u_ctx=float((np.log(w["M"]["u"][m, :, HI[h]]) - w["M"]["lr"][m, :, q]).mean()))
        lr16 = w["M"]["lr"][m, :, 2].mean(1)
        r.update(spearman_o16=spearman(lr16, -werr(w, "M")[m]), spearman_tilt0=spearman(lr16, w["tilt0"][m]))
        out[kind] = r
    return out


def run_lane(lane, t31, L, model, h24, problems):
    t0 = time.time()
    sdM, norm = model(lane["model"])
    sdH = model(h24)[0]
    got, parts, mv, files, off, dt_rows = [], [], [], [], 0, 0.0
    for i, r in enumerate(lane["recordings"]):
        tr, meta = L.q.load(r["path"])
        fr = float((meta.get("friction_shift") or {}).get("factor") or 1.0)
        need(abs(fr - lane["friction"]) < 1e-6, f"{lane['name']}: {r['path']} has friction x{fr}, the lane says x{lane['friction']}",
             opt.Bad)
        mv.append(opt.trace_stats(tr, meta))
        eps, has_cmd = L.gc.episodes_of(tr, norm, f"{lane['name']}/{i}")
        del tr
        if not has_cmd:
            problems.append(f"{lane['name']}: {r['path']} has no command field (regimes use the measured velocity)")
        R = [episode_rows(ep, norm, L.q.tilt_deg) for ep in eps]
        parts.append((R, off))
        off += len(R)
        dt_rows += sum(len(x["tilt"]) for x in R) * float(meta["step_dt"])
        W, counts = opt.build_windows(eps, norm, L.q.tilt_deg)
        files.append(dict(path=r["path"], sha256=r["sha256"], friction=fr, counts=counts))
        if not W["starts"]:
            continue
        f = window_feats(R, W["starts"])
        got.append(dict(cluster=W["cluster"], walking=W["walking"], fall_approach=W["fall_approach"], **f,
                        M=forecast(t31, sdM, eps, W["starts"], norm, L.q.tilt_deg, ctx=True),
                        H24=forecast(t31, sdH, eps, W["starts"], norm, L.q.tilt_deg)))
        del eps, R
    occ, sums = occupancy(parts, dt_rows) if any(R for R, _ in parts) else (None, None)
    if not got:
        problems.append(f"{lane['name']}: no window")
        return dict(lane=lane, files=files, movement=opt.movement(mv), occ=occ, sums=sums, w=None)
    w = {k: (np.concatenate([g[k] for g in got]) if not isinstance(got[0][k], dict)
             else {q: np.concatenate([g[k][q] for g in got]) for q in got[0][k]}) for k in got[0]}
    print(f"  {lane['name']}: {len(w['cluster'])} windows, {time.time() - t0:.0f} s", flush=True)
    return dict(lane=lane, files=files, movement=opt.movement(mv), occ=occ, sums=sums, w=w)


# ----------------------------------------------------------------------------- block analyses

def cw_block(ws):
    """(5) Confidently wrong: rows = window x copy at h 16 under M, pooled over the block's lanes; low u and high error
    are defined within each lane (its median u, its 90th-percentile error), so lane composition cannot drive the share."""
    k16 = HI[MAIN]
    E = ws[0]["M"]["u"].shape[1]
    rep = lambda a: np.repeat(a, E)
    u = np.concatenate([w["M"]["u"][:, :, k16].ravel() for w in ws]).astype(np.float64)
    s = np.concatenate([rep(w["M"]["s"][:, k16]) for w in ws])
    cl = np.concatenate([rep(w["cluster"]) for w in ws])
    lane = np.concatenate([np.full(w["M"]["u"][:, :, 0].size, i) for i, w in enumerate(ws)])
    copy = np.concatenate([np.tile(np.arange(E), len(w["cluster"])) for w in ws])
    comps = dict(tilt=lambda w: np.abs(w["M"]["e"][:, :, k16]), ori=lambda w: w["M"]["ori"][:, :, k16],
                 ang=lambda w: w["M"]["ang"][:, :, k16], lin=lambda w: w["M"]["lin"][:, :, k16])
    cut = lambda v, q: np.concatenate([np.full((lane == i).sum(), np.percentile(v[lane == i], q)) for i in range(len(ws))])
    low, low_s = u < cut(u, LOW_Q), s < cut(s, LOW_Q)
    ru = auc_prep(u)
    C, inv = draw(cl, np.random.default_rng(SEED))
    out = {}
    for c, fn in comps.items():
        e = np.concatenate([np.asarray(fn(w), np.float64).ravel() for w in ws])
        hi = e > cut(e, HIGH_Q)
        if not hi.any():
            out[c] = dict(insufficient="no error above the 90th percentile (ties)")
            continue
        share = lambda m: float((m & hi).sum() / hi.sum())
        bs = np.empty(N_BOOT)
        for b0, b1 in chunks(len(inv)):
            W = C[b0:b1][:, inv]
            bs[b0:b1] = W @ (low & hi) / (W @ hi)
        out[c] = dict(cw_share=share(low), ci=ci(bs), p_high_given_low=float((low & hi).sum() / low.sum()),
                      auroc_u=wauc(*ru, hi, np.ones(len(u))), cw_share_spread=share(low_s),
                      per_lane=[float((low & hi & (lane == i)).sum() / max((hi & (lane == i)).sum(), 1)) for i in range(len(ws))],
                      per_copy=[float((low & hi & (copy == h)).sum() / max((hi & (copy == h)).sum(), 1)) for h in range(E)])
    return out


def ranking_block(ws):
    """(6) Out-of-fold AUROC of B, B + log u1, B + log u16m for large h-16 errors (and fall approach if supported)."""
    lane = np.concatenate([np.full(len(w["cluster"]), i) for i, w in enumerate(ws)])
    F = np.column_stack([np.concatenate([w[c] for w in ws]) for c in B_COLS] + [(lane == i).astype(np.float64) for i in (1, 2)] +
                        [np.log(np.concatenate([w["M"][c] for w in ws])) for c in ("u1", "u16m")])
    nb = len(B_COLS) + 2                                                      # + lane indicators (policy identity)
    sets = dict(B=list(range(nb)), B_u1=list(range(nb + 1)), B_u16m=list(range(nb)) + [nb + 1])
    cl = np.concatenate([w["cluster"] for w in ws])
    targets = dict(tilt=np.abs(np.concatenate([werr(w, "M") for w in ws])),
                   ang=np.concatenate([w["M"]["ang"][:, :, HI[MAIN]].mean(1) for w in ws]).astype(np.float64))
    fa = np.concatenate([w["fall_approach"] for w in ws])
    out = {}
    for name in ("tilt", "ang", "fall_approach"):
        if name == "fall_approach":
            if fa.sum() < MIN_FA:
                out[name] = dict(n_pos=int(fa.sum()), insufficient="insufficient evidence")
                continue
            y, S = oof(F, sets, cl, y=fa)
        else:
            y, S = oof(F, sets, cl, err=targets[name])
        if y.all() or not y.any():
            out[name] = dict(n_pos=int(y.sum()), insufficient="one class only")
            continue
        S["u16m_alone"] = F[:, nb + 1]
        prep = {k: auc_prep(v) for k, v in S.items()}
        one = np.ones(len(y))
        r = dict(n=int(len(y)), n_pos=int(y.sum()), auroc={k: wauc(*p, y, one) for k, p in prep.items()})
        C, inv = draw(cl, np.random.default_rng(SEED))
        bd = {k: np.empty(N_BOOT) for k in ("B_u1", "B_u16m")}
        for b in range(N_BOOT):
            wb = C[b, inv]
            base = wauc(*prep["B"], y, wb)
            for k in bd:
                v = wauc(*prep[k], y, wb)
                bd[k][b] = np.nan if v is None or base is None else v - base
        r["delta"] = {k: dict(d=r["auroc"][k] - r["auroc"]["B"], ci=ci(bd[k])) for k in bd}
        out[name] = r
    return out


def block_results(res, lanes_by):
    out = {}
    for f in opt.FRICTIONS:
        per = {}
        for b in (1, 2, 3):
            x = {a: res[lanes_by[b, a, f]] for a in opt.ARMS}
            if any(v["w"] is None for v in x.values()):
                per[str(b)] = dict(insufficient="a lane has no window")
                continue
            on, off = x["ON"]["w"], x["OFF"]["w"]
            r = dict(occupancy={k: occ_D(x["OFF"]["sums"][k], x["ON"]["sums"][k]) for k in OCC})
            r["occupancy"].update({f"{q}_{m}": dict(off=float(off[m][q].mean()), on=float(on[m][q].mean()),
                                                    D=float(off[m][q].mean() - on[m][q].mean()))
                                   for m in ("M", "H24") for q in ("u1", "u16m")})
            r["errors"], r["strata"] = {}, {}
            for m in ("M", "H24"):
                r["errors"][m] = {}
                for kind in ("all", "walking"):
                    mo, mn = opt.mask(off, kind), opt.mask(on, kind)
                    ok = supported(mo, off["cluster"]) and supported(mn, on["cluster"])
                    r["errors"][m][kind] = two_sample(off, on, m, mo, mn) if ok else dict(insufficient="insufficient support")
                r["strata"][m] = {}
                for sub, key in (("all", None), ("steady", "steady")):
                    mo = np.ones(len(off["cluster"]), bool) if key is None else off[key]
                    mn = np.ones(len(on["cluster"]), bool) if key is None else on[key]
                    wo, wn, info = strata_weights(off, on, mo, mn)
                    if wo is None:
                        r["strata"][m][sub] = dict(info, insufficient="no supported stratum")
                        continue
                    std = two_sample(off, on, m, mo & (wo > 0), mn & (wn > 0), wo, wn)
                    po, pn = point(werr(off, m)[mo]), point(werr(on, m)[mn])
                    r["strata"][m][sub] = dict(info, standardized=std, raw={k: po[k] - pn[k] for k in STATS},
                                               occupancy_part={k: po[k] - pn[k] - std[k]["D"] for k in STATS})
            r["same_trajectory"] = {}
            for a, v in x.items():
                w = v["w"]
                fin = np.isfinite(w["M"]["e"][:, 0, HI[MAIN]])
                vh, vm = werr(w, "H24")[fin], werr(w, "M")[fin]
                bh, bm = boot([vh, vm], w["cluster"][fin], None, np.random.default_rng(SEED))
                ph, pm = point(vh), point(vm)
                d = {k: dict(H24=ph[k], M=pm[k], delta=ph[k] - pm[k], ci=ci(bh[k] - bm[k])) for k in STATS}
                d["abs_bias"] = dict(H24=abs(ph["bias"]), M=abs(pm["bias"]), delta=abs(ph["bias"]) - abs(pm["bias"]),
                                     ci=ci(np.abs(bh["bias"]) - np.abs(bm["bias"])))
                d["points"] = {str(h): {k: point(werr(w, "H24", h)[q])[k] - point(werr(w, "M", h)[q])[k] for k in ("mae", "p95")}
                               for h in HS for q in [np.isfinite(w["M"]["e"][:, 0, HI[h]])] if q.sum()}
                r["same_trajectory"][a] = d
            ws = [x[a]["w"] for a in opt.ARMS]
            r["confidently_wrong"] = cw_block(ws)
            r["ranking"] = ranking_block(ws)
            r["n_fall_approach"] = int(sum(w["fall_approach"].sum() for w in ws))
            per[str(b)] = r
        out[str(f)] = per
    return out


# ----------------------------------------------------------------------------- decisions (PREREG.md section 3)

def label(sup, weak):
    return "supports" if sup else "weakens" if weak else "insufficient evidence"


def decide(blocks, lanes_res, lanes_by, sep):
    out = {}
    for f in opt.FRICTIONS:
        P = blocks[str(f)]
        B = [P[b] for b in ("1", "2", "3") if "insufficient" not in P[b]]
        if len(B) < 3:
            out[str(f)] = dict(note="fewer than 3 blocks analysable", **{h: "insufficient evidence" for h in ("H1", "H2", "H3", "H4", "H5")})
            continue
        raw = lambda m: [b["errors"][m]["all"]["mae"]["D"] for b in B]
        rM, rH = raw("M"), raw("H24")
        ad = [s for s in (b["strata"]["M"]["all"] for b in B) if s.get("adequate") and "standardized" in s]
        std_pairs = [(s["standardized"]["mae"]["D"], s["raw"]["mae"]) for s in ad]
        raw_none = sum(d <= 0 for d in rM) >= 2
        h1s = all(d > 0 for d in rM) and len(ad) >= 2 and sum(sd <= 0.5 * rd for sd, rd in std_pairs) >= 2
        h1w = raw_none or sum(rd > 0 and sd >= 0.8 * rd for sd, rd in std_pairs) >= 2
        h1 = label(h1s, h1w and not h1s) if len(ad) >= 2 or raw_none else "insufficient evidence"
        p95 = [b["errors"]["M"]["all"]["p95"] for b in B]
        bias = [b["errors"]["M"]["all"]["bias"]["ci"] for b in B]
        zero_in = [c[0] is not None and c[0] <= 0 <= c[1] for c in bias]
        one_sign = all(c[0] is not None and c[0] > 0 for c in bias) or all(c[1] is not None and c[1] < 0 for c in bias)
        h2s = all(x["D"] > 0 for x in p95) and sum(x["ci"][0] is not None and x["ci"][0] > 0 for x in p95) >= 2 and sum(zero_in) >= 2
        h2w = sum(x["D"] <= 0 for x in p95) >= 2 or one_sign
        arms = {a: [b["same_trajectory"][a]["mae"] for b in B] for a in opt.ARMS}
        h3s = all(all(x["delta"] > 0 for x in v) and sum(x["ci"][0] is not None and x["ci"][0] > 0 for x in v) >= 2 for v in arms.values())
        h3w = sum(sum(x["delta"] <= 0 for x in v) >= 2 for v in arms.values()) >= 2
        h3 = label(h3s, h3w and not h3s) if sep["ok"] else "insufficient evidence"
        cw = [b["confidently_wrong"]["tilt"].get("cw_share") for b in B]
        h4 = label(sum(c is not None and c >= 0.35 for c in cw) >= 2, sum(c is not None and c <= 0.15 for c in cw) >= 2)
        rk = [(b["ranking"]["tilt"].get("delta") or {}).get("B_u16m") or dict(d=None, ci=[None, None]) for b in B]
        adds = sum(x["d"] is not None and x["d"] >= 0.02 and x["ci"][0] is not None and x["ci"][0] > 0 for x in rk) >= 2
        none = sum(x["d"] is not None and (x["d"] < 0.02 or x["ci"][0] is None or x["ci"][0] <= 0) for x in rk) >= 2
        dact = [b["occupancy"]["dact"]["D"] for b in B]                           # OFF - ON > 0 means ON < OFF
        h5s = all(d > 0 for d in dact) and all(d > 0 for d in rH) and none
        h5w = sum(d <= 0 for d in dact) >= 2 or (sum(d <= 0 for d in rH) >= 2 and sum(d > 0 for d in rM) >= 2)
        att = {a: [] for a in ("ON", "OFF")}
        for b in (1, 2, 3):
            for a in att:
                x = (lanes_res[lanes_by[b, a, f]].get("attenuation") or {}).get("walking") or {}
                att[a].append(x.get("16"))
        gen = all(x is not None and x["gm_ratio"] < 0.8 and x["ci"][1] < 1 for v in att.values() for x in v)
        absent = all(sum(x is not None and x["gm_ratio"] >= 0.95 for x in v) >= 2 for v in att.values())
        fa = [b["n_fall_approach"] for b in B]
        out[str(f)] = dict(
            H1=h1, H2=label(h2s, h2w and not h2s), H3=h3, H4=h4, H5=label(h5s, h5w and not h5s),
            ranking="adds" if adds else "none" if none else "insufficient evidence",
            attenuation_walking="generic" if gen else "absent" if absent else "insufficient evidence",
            attenuation_fall_approach="insufficient evidence" if min(fa) < MIN_FA else "see lanes",
            fall_approach_claims="insufficient evidence" if min(fa) < MIN_FA else "supported by counts",
            inputs=dict(raw_D_mae_M=rM, raw_D_mae_H24=rH, std_vs_raw_mae=std_pairs, n_adequate_overlap=len(ad),
                        D_p95=[x["D"] for x in p95], D_bias_ci=bias, same_traj_mae_delta={a: [x["delta"] for x in v] for a, v in arms.items()},
                        cw_share_tilt=cw, dAUROC_B_u16m=[x["d"] for x in rk], D_dact=dact, n_fall_approach=fa,
                        fit_separation_ok=sep["ok"]))
    return out


# ----------------------------------------------------------------------------- run, text, main

def cross_check(t32j, res):
    for name, x in res.items():
        s = (t32j["lanes"].get(name) or {}).get("stats")
        if x["w"] is None or s is None:
            need(x["w"] is None and s is None, f"{name}: windows here and in the T32 json disagree", Gate)
            continue
        a = s["kinds"]["all"]
        o16 = float(-werr(x["w"], "M").mean())
        need(a["n"] == len(x["w"]["cluster"]) and abs(a["o16"] - o16) <= 1e-3,
             f"{name}: T32 n {a['n']} o16 {a['o16']:+.4f}, here n {len(x['w']['cluster'])} o16 {o16:+.4f}", Gate)


def score(lanes, norm_path, h24, t31, L, t32j):
    problems, models = [], {}

    def model(ref):
        if ref["sha256"] not in models:
            sd, H, norm, _ = L.rp.load_model(ref["path"], norm_path, "cpu")
            need(H == opt.H_CTX, f"{ref['path']}: history {H}, T31 uses {opt.H_CTX}", opt.Bad)
            models[ref["sha256"]] = (sd, norm)
        return models[ref["sha256"]]
    res = {l["name"]: run_lane(l, t31, L, model, h24, problems) for l in lanes}
    if t32j is not None:
        cross_check(t32j, res)
    for x in res.values():
        if x["w"] is not None:
            x["errors"] = {m: lane_errors(x["w"], m) for m in ("M", "H24")}
            x["attenuation"] = attenuation(x["w"])
    lanes_by = {(l["block"], l["arm"], l["friction"]): l["name"] for l in lanes}
    return res, block_results(res, lanes_by), lanes_by, problems


def text(r):
    f = lambda v, d=2: "n/a" if v is None else f"{v:+.{d}f}"
    c = lambda x, d=2: f"{f(x.get('D', x.get('d')), d)} [{f(x['ci'][0], d)}, {f(x['ci'][1], d)}]"
    L = [f"T33 imagination gap and uncertainty mechanism (descriptive; PREREG sha256 {r['prereg_sha256']}). h 16, recorded "
         "actions, M = block model M_1,k, H24 = reference. D = OFF - ON per block; intervals: 95 % episode bootstrap.",
         f"fit separation: {'verified' if r['fit_separation']['ok'] else 'NOT verified'} ({'; '.join(r['fit_separation']['problems'][:3]) or 'ok'})"]
    for fr in opt.FRICTIONS:
        P = r["blocks"][str(fr)]
        L.append(f"== x{fr:.2f}")
        for b, x in P.items():
            if "insufficient" in x:
                L.append(f"  block {b}: {x['insufficient']}")
                continue
            o = x["occupancy"]
            L.append(f"  block {b} occupancy D: tilt>=10 {c(o['tilt_ge10'], 3)}, wxy>=1 {c(o['wxy_ge1'], 3)}, |a| {c(o['act'])}, "
                     f"|da| {c(o['dact'], 3)}, near cmd change {c(o['near_change'], 3)}, u1(M) {f(o['u1_M']['D'], 3)}")
            for m in ("M", "H24"):
                e = x["errors"][m]["all"]
                if "insufficient" in e:
                    continue
                s = x["strata"][m]["all"]
                L.append(f"    {m:3s} raw D: mae {c(e['mae'])} rmse {c(e['rmse'])} p95 {c(e['p95'])} bias {c(e['bias'])} ext10 "
                         f"{c(e['ext10'], 3)} | standardized mae {c(s['standardized']['mae']) if 'standardized' in s else 'n/a'} "
                         f"(coverage OFF {s['coverage_off']:.2f} / ON {s['coverage_on']:.2f}, {s['n_supported']} strata)")
            L.append("    same trajectory H24 - M mae: " + "; ".join(f"{a} {f(d['mae']['delta'])} [{f(d['mae']['ci'][0])}, "
                                                                     f"{f(d['mae']['ci'][1])}]" for a, d in x["same_trajectory"].items()))
            cw = x["confidently_wrong"]
            L.append("    confidently wrong P(low u | top-10 % error): " + ", ".join(
                f"{k} {v['cw_share']:.2f} [{f(v['ci'][0])}, {f(v['ci'][1])}] (AUROC u {v['auroc_u']:.2f})" if "cw_share" in v
                else f"{k} {v['insufficient']}" for k, v in cw.items()))
            rk = x["ranking"]["tilt"]
            if "insufficient" in rk:
                L.append(f"    ranking (tilt): {rk['insufficient']}")
                continue
            L.append(f"    ranking (tilt, out-of-fold AUROC): B {rk['auroc']['B']:.3f}, +u1 {rk['auroc']['B_u1']:.3f}, +u16m "
                     f"{rk['auroc']['B_u16m']:.3f} (d {c(rk['delta']['B_u16m'], 3)}), u16m alone {rk['auroc']['u16m_alone']:.3f}; "
                     f"fall-approach windows {x['n_fall_approach']}")
        for n, lx in sorted(r["lanes"].items()):
            if lx["block"] and lx["friction"] == fr and lx.get("attenuation"):
                a = lx["attenuation"]
                g = lambda k: "n/a" if "16" not in a[k] else f"{a[k]['16']['gm_ratio']:.2f} [{a[k]['16']['ci'][0]:.2f}, {a[k]['16']['ci'][1]:.2f}]"
                L.append(f"  {n:22s} u_imag/u_ctx h16: walking {g('walking')}, all {g('all')}, fall-approach {g('fall_approach')}")
        d = r["decisions"][str(fr)]
        L.append("  DECISIONS: " + ", ".join(f"{k} {d[k]}" for k in ("H1", "H2", "H3", "H4", "H5", "ranking", "attenuation_walking",
                                                                     "attenuation_fall_approach")))
    L += [f"PROBLEM: {p}" for p in r["problems"]]
    return "\n".join(L) + "\n"


def lane_out(x):
    l = x["lane"]
    w = x["w"]
    return dict(block=l["block"], arm=l["arm"], friction=l["friction"], model=l["model"], files=x["files"], movement=x["movement"],
                occupancy=x["occ"], n_windows=0 if w is None else int(len(w["cluster"])),
                n_long=0 if w is None else int(w["M"]["long"].sum()),
                errors=x.get("errors"), attenuation=x.get("attenuation"),
                u={m: dict(u1=float(w[m]["u1"].mean()), u1_p95=float(np.percentile(w[m]["u1"], 95)), u16m=float(w[m]["u16m"].mean()))
                   for m in ("M", "H24")} if w is not None else None,
                strata_share=None if w is None else (np.bincount(w["stratum"], minlength=NS) / len(w["stratum"])).tolist())


def main(argv=None):
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument("--manifest", required=True)
    pa.add_argument("--out", required=True, help="new folder")
    pa.add_argument("--t32-dir", default="/workspace/approvals/t32_optimism", help="folder of the frozen t32_optimism.py")
    pa.add_argument("--t31", default="/workspace/approvals/t31_rekap.py", help="the pinned t31_rekap.py")
    pa.add_argument("--code", default="scripts/reinforcement_learning/model_based", help="library folder (as T31)")
    pa.add_argument("--run", default=None, help="the T32 run folder (fit-separation check)")
    pa.add_argument("--t32-json", default=None, help="T32 optimism.json of the same manifest (cross-check gate)")
    pa.add_argument("--prereg", default=None, help="a copy of PREREG.md to check against PREREG_SHA")
    a = pa.parse_args(argv)
    t0 = time.time()
    try:
        out = Path(a.out)
        need(not out.exists(), f"{out} exists")
        if a.prereg:
            need(Path(a.prereg).is_file() and hashlib.sha256(Path(a.prereg).read_bytes()).hexdigest() == PREREG_SHA,
                 f"{a.prereg} is not the registered PREREG.md ({PREREG_SHA[:12]})")
        load_opt(a.t32_dir)
        try:
            t31 = opt.load_t31(a.t31)
            need(Path(a.manifest).is_file(), f"no manifest {a.manifest}")
            man = json.loads(Path(a.manifest).read_text())
            lanes, norm = opt.bind(man)
            t32j = None
            if a.t32_json:
                t32j = json.loads(Path(a.t32_json).read_text())
                need(t32j.get("manifest_sha256") == opt.sha(a.manifest), f"{a.t32_json} was not made from this manifest")
        except opt.Refuse as e:
            raise Refuse(str(e))
        except ValueError as e:
            raise Refuse(f"not JSON: {e}")
        h24 = check_design(lanes, norm)
        sep = fit_separation(a.run, lanes, h24)
        print(f"T33: {len(lanes)} lanes bound; H24 {h24['sha256'][:12]}; fit separation "
              f"{'verified' if sep['ok'] else 'NOT verified'}", flush=True)
        res, blocks, lanes_by, problems = score(lanes, norm["path"], h24, t31, opt.lib(a.code), t32j)
        if sep["checked"] and not sep["ok"]:
            problems += sep["problems"]
        r = dict(prereg_sha256=PREREG_SHA, tool_sha256=opt.sha(__file__), t32_optimism_sha256=OPT_SHA, t31_sha256=opt.T31_SHA,
                 manifest=a.manifest, manifest_sha256=opt.sha(a.manifest), norm=norm, h24=h24, fit_separation=sep,
                 t32_cross_check=None if not a.t32_json else dict(path=a.t32_json, sha256=opt.sha(a.t32_json), passed=True),
                 lanes={n: lane_out(x) for n, x in res.items()}, blocks=blocks,
                 decisions=decide(blocks, res, lanes_by, sep), problems=problems, wall_s=time.time() - t0)
        out.mkdir(parents=True)
        (out / "t33.json").write_text(json.dumps(r, indent=1, default=float))
        t = text(r)
        (out / "t33.txt").write_text(t)
        print(t, end="")
    except Refuse as e:
        print(f"T33: REFUSED: {e}")
        return 2
    except Gate as e:
        print(f"T33: GATE: {e}")
        return 3
    except Exception as e:                                                    # library errors have their own classes
        print(f"T33: FAIL: {type(e).__name__}: {e}")
        return 1
    print(f"T33: {'PROBLEMS (' + str(len(r['problems'])) + ')' if r['problems'] else 'OK'} ({time.time() - t0:.0f} s)")
    return 1 if r["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
