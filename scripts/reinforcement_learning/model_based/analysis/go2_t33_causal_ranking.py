#!/usr/bin/env python3
"""T33 follow-up: STRICTLY CAUSAL error ranking. EXPLORATORY / DESCRIPTIVE, outside the registered T33 rule (PREREG.md
section 3 is not applied here and no T33 label changes). Plan: CoGaR/t33_causal/PLAN.md. CPU only, read only; writes only
--out (a new folder): causal.json, causal.txt.

Why: the registered T33 ranking (6) is retrospective. Its base set B contains chg_fwd (a command change in the window's
own rows j..j+15) and B + log u16m uses disagreement along a 16-step rollout driven by the RECORDED FUTURE actions. Neither
is known at the prediction origin t = j - 1 on a robot.

Same eligible windows, same high-error labels (window |tilt error| at h 16 under M_1,k > the training folds' 90th
percentile), same 5 episode folds, logistic ridge 1.0, out-of-fold AUROC, one episode-bootstrap draw (2,000, seed 0) per
block and friction, exactly as go2_t33_mechanism.ranking_block (imported, pinned by sha256, not edited). Feature sets:
  (1) registered  B, B + log u1, B + log u16m       reproduced; gate: equal to ranking_block here AND to the registered
                                                    t33.json (--t33-json) on the same inputs, else exit 3
  (2) C           B without chg_fwd                 every remaining column reads rows <= the origin (PLAN.md audit)
  (3) C + log u1  one-step disagreement at the origin: rows j-32..j-1 recorded and the action A[j] taken AT the origin
                                                    (the policy's decision-time output; see PLAN.md)
  (4) C + log ucl_h, h = 4, 16: mean disagreement over steps 1..h and the 5 copies of a CLOSED-LOOP imagined rollout from
      the origin: step 1 as (3); from step 2 each copy's action is the lane's recorded policy (the checkpoint named in the
      recording metadata, sha256 checked) applied to the observation rebuilt from that copy's own imagined state, its own
      previous imagined action and the origin command held constant (policy_loop.ObservationBuilder, no noise). Nothing
      after the origin is read. Needs per recording: policy_observation, previous_action, state, command and a policy that
      passes policy_loop.policy_checks; otherwise (4) is "infeasible" for that block (listed as a problem, exit 1) and
      (1)-(3) are still written.
  diagnostic  C + log u16m (NOT causal): how much of the registered gain needs the recorded future actions.
Readout: dAUROC vs C with the paired episode-bootstrap interval; also B - C (what chg_fwd adds), the registered deltas vs
B, and ucl_h - u1 (does imagination add beyond the one-step signal).

Usage (from a worktree; --code is the library folder as for T33):
  go2_t33_causal_ranking.py --manifest lanes_r1.json --out <new folder> --t33-json <registered t33.json>
      [--t32-dir /workspace/approvals] [--t31 /workspace/approvals/t31_rekap.py] [--code <model_based>]
Exit: 0 done; 1 problems (written and listed, e.g. (4) infeasible); 2 refused; 3 gate failed (nothing written).
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""                                       # before anything can import torch
import argparse, hashlib, json, sys, time                                     # noqa: E402
from pathlib import Path                                                      # noqa: E402

import numpy as np                                                            # noqa: E402

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import go2_t33_mechanism as t33                                               # noqa: E402

T33_SHA = "9b1689aa5965e8c3096e137042fdfcac07e2c561fa18b927fb2c48c1e5383487"  # go2_t33_mechanism.py at 2450b0a (registered)
C_COLS = tuple(c for c in t33.B_COLS if c != "chg_fwd")                       # the causal state set (PLAN.md audit)
CL_HS, CL_LAST = (4, 16), 16
EXTRA = ("u1", "u16m", "ucl4m", "ucl16m")
REPRO_TOL, MIN_CORR = 1e-6, 0.5                                               # MIN_CORR: noisy obs blocks, layout check
NEED_KEYS = ("policy_observation", "previous_action", "state", "command")
Refuse, Gate, need = t33.Refuse, t33.Gate, t33.need


class Infeasible(Exception):
    pass


# ----------------------------------------------------------------------------- variant 4: closed loop in imagination

def closed_roll(sd, heads, act, eps, starts, last, H):
    """Disagreement along a `last`-step imagined rollout from the origin t = j - 1 (head h drives copy h, memory carried,
    as t31_rekap.roll with cut 0). Inputs of step 1: recorded rows j-H..j-1 and actions j-H+1..j (A[j] = the action taken
    at the origin). Later steps: the copy's own prediction and, with `act`, act(state, previous action, origin command),
    all normalized, so no row after the origin is read; act=None replays the recorded actions (= t31_rekap.roll, the gate).
    heads(xs, xa) -> (means [E, B, 45], u [B]) as go2_g0_replay.all_heads + go2_c0_check.ppo_spread.
    -> X [n, E, last, 45] predictions, U [n, E, last]."""
    E, n = len(sd.state_heads), len(starts)
    rep = lambda a: np.repeat(np.asarray(a, np.float32), E, axis=0)
    drive, cols = np.tile(np.arange(E), n), np.arange(n * E)
    xs = rep(np.stack([eps[i].S[j - H:j] for i, j in starts]))
    xa = rep(np.stack([eps[i].A[j - H + 1:j + 1] for i, j in starts]))
    cmd = rep(np.stack([eps[i].feat[j, :3] for i, j in starts]))              # the command the origin action was chosen with
    prev = xa[:, -1]
    X, U = np.empty((n, E, last, xs.shape[-1]), np.float32), np.empty((n, E, last))
    sd.reset()
    for m in range(last):                                                     # predicts window row m + 1
        means, u = heads(xs, xa)
        pred = np.asarray(means)[drive, cols]
        X[:, :, m], U[:, :, m] = pred.reshape(n, E, -1), np.asarray(u).reshape(n, E)
        if m + 1 < last:
            a = rep(np.stack([eps[i].A[j + m + 1] for i, j in starts])) if act is None else act(pred, prev, cmd)
            xs, xa, prev = pred[:, None], a[:, None], a
    sd.reset()
    return X, U


def make_heads(sd, L):
    """The library's own forward and disagreement (torch, workstation)."""
    import torch

    def heads(xs, xa):
        with torch.no_grad():
            means, _ = L.rp.all_heads(sd, torch.from_numpy(xs), torch.from_numpy(xa))
            return means.numpy(), L.gc.ppo_spread(means).numpy()
    return heads


def make_policy(name, tr, meta, norm, has_cmd, activation):
    """act() for one recording from its own policy checkpoint, or Infeasible with the reason."""
    miss = [k for k in NEED_KEYS if k not in tr]
    need(not miss and has_cmd, f"{name}: the recording lacks {miss or ['command']}", Infeasible)
    import torch
    import policy_loop as pl
    env = pl.env_name_from_meta(meta)
    need(env == "go2_flat", f"{name}: task {meta.get('task')} is not go2_flat", Infeasible)
    try:
        pol = pl.resolve_policy(name, meta, {}, activation)
        build = pl.ObservationBuilder(env, norm)
        chk = pl.policy_checks(name, tr, meta, pol, build, norm)
    except Exception as e:                                                    # PolicyMismatch, missing file, bad checkpoint
        raise Infeasible(f"{name}: {type(e).__name__}: {e}")
    if chk["recorded_policy_noise"]:                                          # noisy blocks: only a layout check
        low = {k: c for k, c in chk["obs_corr"].items() if not c >= MIN_CORR}
        need(not low, f"{name}: rebuilt observation blocks barely correlate with the recorded ones {low}", Infeasible)
    am, asd = (np.asarray(norm[k], np.float32) for k in ("action_mean", "action_std"))

    def act(state_n, prev_n, cmd):
        with torch.no_grad():
            o = build(torch.from_numpy(np.ascontiguousarray(state_n)), torch.from_numpy(np.ascontiguousarray(prev_n)),
                      torch.from_numpy(np.ascontiguousarray(cmd)).float())
            return ((pol(o).numpy() - am) / asd).astype(np.float32)
    return act, dict(pol.describe(), checks=chk)


# ----------------------------------------------------------------------------- lanes

def run_lane(lane, t31, L, model, activation, state):
    """Windows, origin features and M forecasts exactly as go2_t33_mechanism.run_lane (same probe names, so the same
    clusters and folds), plus the closed-loop disagreement when the recording allows it."""
    opt, t0 = t33.opt, time.time()
    sd, norm = model(lane["model"])
    heads = make_heads(sd, L)
    got, files, why = [], [], []
    for i, r in enumerate(lane["recordings"]):
        tr, meta = L.q.load(r["path"])
        fr = float((meta.get("friction_shift") or {}).get("factor") or 1.0)
        need(abs(fr - lane["friction"]) < 1e-6, f"{lane['name']}: {r['path']} has friction x{fr}, the lane says x{lane['friction']}",
             opt.Bad)
        eps, has_cmd = L.gc.episodes_of(tr, norm, f"{lane['name']}/{i}")
        try:
            act, pinfo = make_policy(f"{lane['name']}/{i}", tr, meta, norm, has_cmd, activation)
        except Infeasible as e:
            act, pinfo = None, dict(infeasible=str(e))
            why.append(str(e))
        del tr
        R = [t33.episode_rows(ep, norm, L.q.tilt_deg) for ep in eps]
        W, counts = opt.build_windows(eps, norm, L.q.tilt_deg)
        files.append(dict(path=r["path"], sha256=r["sha256"], friction=fr, counts=counts, policy=pinfo))
        if not W["starts"]:
            continue
        f = t33.window_feats(R, W["starts"])
        fc = t33.forecast(t31, sd, eps, W["starts"], norm, L.q.tilt_deg)
        w = dict(cluster=W["cluster"], fall_approach=W["fall_approach"], **{c: f[c] for c in t33.B_COLS},
                 M={k: fc[k] for k in ("e", "ang", "u1", "u16m")})
        n = len(W["starts"])
        w["M"]["ucl4m"], w["M"]["ucl16m"] = np.full(n, np.nan), np.full(n, np.nan)
        if act is not None:
            for c in range(0, n, opt.CHUNK):
                st = W["starts"][c:c + opt.CHUNK]
                if not state["replay_gated"]:                                 # my loop == the pinned roll on recorded actions
                    X0, _, U0, _ = t31.roll(sd, eps, st, 0, CL_LAST, opt.H_CTX, norm)
                    Xr, Ur = closed_roll(sd, heads, None, eps, st, CL_LAST, opt.H_CTX)
                    gap = max(float(np.abs(Xr - X0).max()), float(np.abs(Ur - U0).max()))
                    need(gap <= t33.GATE_TOL, f"closed_roll with recorded actions differs from t31_rekap.roll by {gap:.2e}", Gate)
                    state["replay_gated"] = True
                _, Uc = closed_roll(sd, heads, act, eps, st, CL_LAST, opt.H_CTX)
                u1 = w["M"]["u1"][c:c + len(st)]
                rel = float(np.abs(Uc[:, :, 0].mean(1) - u1).max() / max(float(np.abs(u1).max()), 1e-12))
                need(rel <= t33.GATE_TOL, f"{lane['name']}: closed-loop step-1 disagreement differs from u1 ({rel:.2e})", Gate)
                need(np.isfinite(Uc).all() and (Uc > 0).all(), f"{lane['name']}: non-finite or zero closed-loop disagreement", Gate)
                for h in CL_HS:
                    w["M"][f"ucl{h}m"][c:c + len(st)] = Uc[:, :, :h].mean((1, 2))
        got.append(w)
        del eps, R
    if not got:
        return dict(lane=lane, files=files, w=None, infeasible=why)
    w = {k: (np.concatenate([g[k] for g in got]) if not isinstance(got[0][k], dict)
             else {q: np.concatenate([g[k][q] for g in got]) for q in got[0][k]}) for k in got[0]}
    print(f"  {lane['name']}: {len(w['cluster'])} windows, closed loop {'ok' if not why else 'INFEASIBLE'}, "
          f"{time.time() - t0:.0f} s", flush=True)
    return dict(lane=lane, files=files, w=w, infeasible=why)


# ----------------------------------------------------------------------------- ranking

def ranking(ws):
    """Registered sets plus the causal ones on the same windows, labels, folds and bootstrap draw as ranking_block."""
    lane = np.concatenate([np.full(len(w["cluster"]), i) for i, w in enumerate(ws)])
    nb = len(t33.B_COLS) + 2
    F = np.column_stack([np.concatenate([w[c] for w in ws]) for c in t33.B_COLS] + [(lane == i).astype(np.float64) for i in (1, 2)] +
                        [np.log(np.concatenate([w["M"][c] for w in ws])) for c in EXTRA])
    with_cl = bool(np.isfinite(F[:, nb + 2:]).all())
    if not with_cl:
        F[:, nb + 2:] = 0.0                                                   # unused columns; keeps the fits finite
    B = list(range(nb))
    C = [k for k in B if k != t33.B_COLS.index("chg_fwd")]
    x = {c: nb + k for k, c in enumerate(EXTRA)}
    sets = dict(B=B, B_u1=B + [x["u1"]], B_u16m=B + [x["u16m"]], C=C, C_u1=C + [x["u1"]], C_u16m=C + [x["u16m"]])
    if with_cl:
        sets.update(C_ucl4m=C + [x["ucl4m"]], C_ucl16m=C + [x["ucl16m"]])
    cl = np.concatenate([w["cluster"] for w in ws])
    y, S = t33.oof(F, sets, cl, err=np.abs(np.concatenate([t33.werr(w, "M") for w in ws])))
    if y.all() or not y.any():
        return dict(n_pos=int(y.sum()), insufficient="one class only")
    prep = {k: t33.auc_prep(v) for k, v in S.items()}
    one = np.ones(len(y))
    r = dict(n=int(len(y)), n_pos=int(y.sum()), n_episodes=len(set(cl)), closed_loop=with_cl,
             auroc={k: t33.wauc(*p, y, one) for k, p in prep.items()})
    pairs = [("B_u1", "B"), ("B_u16m", "B"), ("B", "C"), ("C_u1", "C"), ("C_u16m", "C")]
    if with_cl:
        pairs += [("C_ucl4m", "C"), ("C_ucl16m", "C"), ("C_ucl4m", "C_u1"), ("C_ucl16m", "C_u1")]
    D, inv = t33.draw(cl, np.random.default_rng(t33.SEED))
    bd = {p: np.empty(t33.N_BOOT) for p in pairs}
    for b in range(t33.N_BOOT):
        wb = D[b, inv]
        a = {k: t33.wauc(*prep[k], y, wb) for k in {q for p in pairs for q in p}}
        for k, ref in pairs:
            bd[k, ref][b] = np.nan if a[k] is None or a[ref] is None else a[k] - a[ref]
    r["delta"] = {f"{k}-{ref}": dict(d=r["auroc"][k] - r["auroc"][ref], ci=t33.ci(bd[k, ref])) for k, ref in pairs}
    return r


def same(a, b, tol=REPRO_TOL):
    if isinstance(a, dict):
        return set(a) <= set(b) and all(same(v, b[k], tol) for k, v in a.items())
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(u, v, tol) for u, v in zip(a, b))
    return (a is None and b is None) or (a is not None and b is not None and abs(a - b) <= tol)


def registered_view(rb):
    """The registered tilt ranking numbers that must be reproduced."""
    return dict(n=rb["n"], n_pos=rb["n_pos"], auroc={k: rb["auroc"][k] for k in ("B", "B_u1", "B_u16m")},
                delta={k: dict(d=rb["delta"][k]["d"], ci=rb["delta"][k]["ci"]) for k in ("B_u1", "B_u16m")})


def blocks(res, lanes_by, t33j):
    opt, out = t33.opt, {}
    for f in opt.FRICTIONS:
        per = {}
        for b in (1, 2, 3):
            x = [res[lanes_by[b, a, f]] for a in opt.ARMS]
            if any(v["w"] is None for v in x):
                per[str(b)] = dict(insufficient="a lane has no window")
                continue
            ws = [v["w"] for v in x]
            rb = t33.ranking_block(ws)["tilt"]                                # the registered code itself
            r = ranking(ws)
            if "insufficient" not in rb:
                mine = dict(auroc={k: r["auroc"][k] for k in ("B", "B_u1", "B_u16m")},
                            delta={k: r["delta"][f"{k}-B"] for k in ("B_u1", "B_u16m")})
                need("insufficient" not in r and same(mine, rb, 1e-12), f"x{f} block {b}: ranking() differs from ranking_block", Gate)
                reg = ((t33j["blocks"].get(str(f)) or {}).get(str(b)) or {}).get("ranking", {}).get("tilt", {})
                need("auroc" in reg and same(registered_view(rb), reg),
                     f"x{f} block {b}: not the registered t33.json numbers (here {registered_view(rb)}, registered "
                     f"{ {k: reg.get(k) for k in ('auroc', 'delta')} })", Gate)
            r["registered"] = rb
            r["closed_loop_infeasible"] = [s for v in x for s in v["infeasible"]]
            per[str(b)] = r
        out[str(f)] = per
    return out


def summary(B):
    """Exploratory count per comparison: blocks with d >= 0.02 and lower bound > 0 (the registered rule's shape; NOT a
    T33 label), and blocks with d < 0.02 or lower bound <= 0."""
    keys = sorted({k for r in B.values() if "delta" in r for k in r["delta"]})
    out = {}
    for k in keys:
        xs = [r["delta"][k] for r in B.values() if "delta" in r and k in r["delta"]]
        out[k] = dict(n_blocks=len(xs), up=sum(x["d"] >= 0.02 and x["ci"][0] is not None and x["ci"][0] > 0 for x in xs),
                      not_up=sum(x["d"] < 0.02 or x["ci"][0] is None or x["ci"][0] <= 0 for x in xs))
    return out


# ----------------------------------------------------------------------------- text, main

def text(r):
    f = lambda v, d=3: "n/a" if v is None else f"{v:+.{d}f}"
    c = lambda x: f"{f(x['d'])} [{f(x['ci'][0])}, {f(x['ci'][1])}]"
    L = ["T33-causal ranking (EXPLORATORY, descriptive, outside the registered T33 rule). Target: h-16 |tilt error| under "
         "M_1,k > training-fold p90; out-of-fold AUROC; d = AUROC difference, 95 % episode bootstrap.",
         "  B = registered base (has chg_fwd: future command changes); C = B without chg_fwd (causal); u1 = one-step "
         "disagreement at the origin; u16m = 16-step, RECORDED FUTURE actions (not causal); ucl_h = closed loop, policy in "
         "imagination (causal)."]
    for fr in t33.opt.FRICTIONS:
        L.append(f"== x{fr:.2f}")
        for b, x in r["blocks"][str(fr)].items():
            if "insufficient" in x:
                L.append(f"  block {b}: {x['insufficient']}")
                continue
            a, d = x["auroc"], x["delta"]
            L.append(f"  block {b} ({x['n']} windows, {x['n_pos']} positive, {x['n_episodes']} episodes): registered B "
                     f"{a['B']:.3f} +u1 {a['B_u1']:.3f} +u16m {a['B_u16m']:.3f} (d {c(d['B_u16m-B'])}) | causal C {a['C']:.3f}")
            L.append(f"    vs C: B (+chg_fwd) {c(d['B-C'])}; C+u1 {c(d['C_u1-C'])}; C+u16m (non-causal) {c(d['C_u16m-C'])}")
            if x["closed_loop"]:
                L.append(f"    vs C: C+ucl4 {c(d['C_ucl4m-C'])}; C+ucl16 {c(d['C_ucl16m-C'])} | vs C+u1: ucl4 "
                         f"{c(d['C_ucl4m-C_u1'])}; ucl16 {c(d['C_ucl16m-C_u1'])}")
            else:
                L.append(f"    closed loop: INFEASIBLE ({'; '.join(x['closed_loop_infeasible'][:2]) or 'no closed-loop values'})")
        s = r["summary"][str(fr)]
        L.append("  exploratory count (d >= 0.02 with lower > 0 / d < 0.02 or lower <= 0) of the blocks: " +
                 ", ".join(f"{k} {v['up']}/{v['not_up']} of {v['n_blocks']}" for k, v in s.items()))
    L += [f"PROBLEM: {p}" for p in r["problems"]]
    return "\n".join(L) + "\n"


def main(argv=None):
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument("--manifest", required=True)
    pa.add_argument("--out", required=True, help="new folder")
    pa.add_argument("--t33-json", required=True, help="the registered T33 t33.json of the same manifest")
    pa.add_argument("--t32-dir", default="/workspace/approvals/t32_optimism", help="folder of the frozen t32_optimism.py")
    pa.add_argument("--t31", default="/workspace/approvals/t31_rekap.py", help="the pinned t31_rekap.py")
    pa.add_argument("--code", default="scripts/reinforcement_learning/model_based", help="library folder (as T31)")
    pa.add_argument("--policy-activation", default="elu", help="actor activation of the recorded policies")
    a = pa.parse_args(argv)
    t0 = time.time()
    try:
        out = Path(a.out)
        need(not out.exists(), f"{out} exists")
        need(hashlib.sha256(Path(t33.__file__).read_bytes()).hexdigest() == T33_SHA,
             f"{t33.__file__} is not the registered go2_t33_mechanism.py ({T33_SHA[:12]})")
        opt = t33.load_opt(a.t32_dir)
        try:
            t31 = opt.load_t31(a.t31)
            need(Path(a.manifest).is_file(), f"no manifest {a.manifest}")
            lanes, norm = opt.bind(json.loads(Path(a.manifest).read_text()))
            t33j = json.loads(Path(a.t33_json).read_text())
        except opt.Refuse as e:
            raise Refuse(str(e))
        except (ValueError, OSError) as e:
            raise Refuse(f"inputs: {e}")
        need(t33j.get("manifest_sha256") == opt.sha(a.manifest), f"{a.t33_json} was not made from this manifest")
        need(t33j.get("tool_sha256") == T33_SHA, f"{a.t33_json} was not written by the registered go2_t33_mechanism.py")
        h24 = t33.check_design(lanes, norm)
        print(f"T33-causal (exploratory): {len(lanes)} lanes bound; registered T33 {T33_SHA[:12]}; t33.json "
              f"{opt.sha(a.t33_json)[:12]}", flush=True)
        L, models, problems, state = opt.lib(a.code), {}, [], dict(replay_gated=False)

        def model(ref):
            if ref["sha256"] not in models:
                sd, H, nm, _ = L.rp.load_model(ref["path"], norm["path"], "cpu")
                need(H == opt.H_CTX, f"{ref['path']}: history {H}, T31 uses {opt.H_CTX}", opt.Bad)
                models[ref["sha256"]] = (sd, nm)
            return models[ref["sha256"]]
        res = {l["name"]: run_lane(l, t31, L, model, a.policy_activation, state) for l in lanes}
        for n, x in res.items():
            got = 0 if x["w"] is None else len(x["w"]["cluster"])
            need(got == (t33j["lanes"].get(n) or {}).get("n_windows"), f"{n}: {got} windows, the registered run had "
                 f"{(t33j['lanes'].get(n) or {}).get('n_windows')}", Gate)
            problems += [f"closed loop infeasible: {s}" for s in x["infeasible"]]
        lanes_by = {(l["block"], l["arm"], l["friction"]): l["name"] for l in lanes}
        B = blocks(res, lanes_by, t33j)
        r = dict(label="EXPLORATORY / DESCRIPTIVE: outside the registered T33 rule; no T33 label changes",
                 tool_sha256=opt.sha(__file__), t33_sha256=T33_SHA, t33_json=dict(path=a.t33_json, sha256=opt.sha(a.t33_json)),
                 t32_optimism_sha256=t33.OPT_SHA, t31_sha256=opt.T31_SHA, manifest=a.manifest, manifest_sha256=opt.sha(a.manifest),
                 h24=h24, causal_columns=list(C_COLS), dropped_columns=["chg_fwd"], closed_loop_horizons=list(CL_HS),
                 replay_gate_passed=state["replay_gated"], blocks=B, summary={k: summary(v) for k, v in B.items()},
                 lanes={n: dict(n_windows=0 if x["w"] is None else int(len(x["w"]["cluster"])), files=x["files"])
                        for n, x in res.items()},
                 problems=problems, wall_s=time.time() - t0)
        out.mkdir(parents=True)
        (out / "causal.json").write_text(json.dumps(r, indent=1, default=float))
        t = text(r)
        (out / "causal.txt").write_text(t)
        print(t, end="")
    except Refuse as e:
        print(f"T33-causal: REFUSED: {e}")
        return 2
    except Gate as e:
        print(f"T33-causal: GATE: {e}")
        return 3
    except Exception as e:                                                    # library errors have their own classes
        print(f"T33-causal: FAIL: {type(e).__name__}: {e}")
        return 1
    print(f"T33-causal: {'PROBLEMS (' + str(len(r['problems'])) + ')' if r['problems'] else 'OK'} ({time.time() - t0:.0f} s)")
    return 1 if r["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
