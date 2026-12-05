#!/usr/bin/env python3
"""T17 (#17) scorer: prediction quality of a fitted Go2 model on the untouched #17 scoring episodes. CPU, read-only.

Scoring episodes: the E22 withheld episodes (10 %, seed 101; the rule is re-checked) of the T16 fit recordings after
the pool check PASS. Nominal = friction x1.0 recordings, shifted = x0.30; always reported separately.
Rollouts as the D2 qualifier (go2_d2_qualify / go2_g0_replay): warm start with 32 recorded rows of zero-memory
context, then own predictions with the RECORDED actions for K = 100 steps; starts every 50 rows from row 32 while
100 rows remain; head h drives its own rollout; raw units; pooled over starts and heads unless 'per head'.
Endpoints per condition:
  vxy_rmse_{25,50,100}   base-velocity xy RMSE (m/s)                      (primary candidate: vxy_rmse_25, shifted)
  angvel_rmse_{..}        base angular-velocity RMSE (rad/s, 3 axes)
  tilt_rmse_{..}          tilt RMSE (deg)
  per_head               angvel / tilt RMSE per head at steps 25 / 50 / 100
  components             RMSE per state component (lin_vel, ang_vel, gravity, joint_pos, joint_vel, torque) at 1/8/25/50
  survival_100           share of warm rollouts with no stop to step 100 (stop: sigmoid > 0.5), per head
  missed_stops           Q2 rule on the falls: a head misses a fall without p > 0.5 at the end row or the 10 rows before
  false_stops            Q3 rule on the time-out episodes: p > 0.5 on any row (memory from the episode start)
  by_stage               per T16 stage: episodes, rollout starts (an episode needs >= 132 rows), missed / false stops
  disagreement           stock head spread (mean over dims of the std over heads), teacher forced from the episode start:
                         mean over time-out rows and over the 25 rows before each fall
Subcommands: score (torch; one model) and verdict (paired differences per seed against the frozen bar).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

AN = Path(__file__).resolve().parent
for p in (str(AN.parent), str(AN)):
    if p not in sys.path:
        sys.path.insert(0, p)

import go2_t17_select as sel  # noqa: E402
from pre_reset_transitions import sha256  # noqa: E402

K, START_EVERY = 100, 50
STEPS = (1, 8, 25, 50, 100)
POOLED = (25, 50, 100)
COMPONENT_STEPS = (1, 8, 25, 50)
COMPONENTS = dict(lin_vel=slice(0, 3), ang_vel=slice(3, 6), gravity=slice(6, 9), joint_pos=slice(9, 21),
                  joint_vel=slice(21, 33), torque=slice(33, 45))
CONDITIONS = dict(nominal=lambda f: f == 1.0, shifted=lambda f: f < 1.0)
CONTROLS = ("uniform", "curriculum")


# ---------------------------------------------------------------- episodes
def scoring_episodes(t16_out, pool_check):
    """{condition: [(tag, trace, h)]}: the withheld episodes of the fit recordings (h = env, first, last, kind)."""
    out = {c: [] for c in CONDITIONS}
    for tag, _, f, path, held in sel.pool_recordings(t16_out, pool_check):
        tr = sel.load_trace(path)
        sel.check_e22(tr, held)
        hs = json.loads((Path(t16_out) / "prepare" / "data" / tag / "withheld.json").read_text())
        cond = next(c for c, ok in CONDITIONS.items() if ok(f))
        out[cond] += [(tag, tr, h) for h in hs]
    return out


# ---------------------------------------------------------------- metrics (numpy)
def rmse(x):
    return float(np.sqrt(np.mean(x)))


def rollout_metrics(kept, truth):
    """kept {step: [n, E, 45]} physical predictions; truth {step: [n, 45]} recorded rows."""
    r, per_head, comp = {}, {}, {}
    for m, pred in kept.items():
        y = truth[m][:, None, :]
        dv = np.sum((pred[..., 0:2] - y[..., 0:2]) ** 2, -1)                 # [n, E]
        dw = np.sum((pred[..., 3:6] - y[..., 3:6]) ** 2, -1)
        dt = (sel.tilt_deg(pred[..., 6:9]) - sel.tilt_deg(y[..., 6:9])) ** 2
        if m in POOLED:
            r[f"vxy_rmse_{m}"], r[f"angvel_rmse_{m}"], r[f"tilt_rmse_{m}"] = rmse(dv), rmse(dw), rmse(dt)
            per_head[str(m)] = dict(angvel_rmse=[rmse(dw[:, e]) for e in range(dw.shape[1])],
                                    tilt_rmse=[rmse(dt[:, e]) for e in range(dt.shape[1])])
        if m in COMPONENT_STEPS:
            comp[str(m)] = {c: rmse((pred[..., s] - y[..., s]) ** 2) for c, s in COMPONENTS.items()}
    return dict(r, per_head=per_head, components=comp)


def stop_metrics(P, kinds):
    """P: [E, L] stop probabilities per episode (NaN at row 0); Q2 / Q3 rules, head-averaged shares."""
    det, fs = [], []
    for p, kind in zip(P, kinds):
        p = np.nan_to_num(p, nan=0.0)
        if kind == "fall":
            det.append(p[:, max(1, p.shape[1] - 11):].max(1) > 0.5)
        elif kind == "time_out":
            fs.append(p[:, 1:].max(1) > 0.5)
    return dict(falls=len(det), time_outs=len(fs),
                missed_stops=float(1 - np.mean(det)) if det else float("nan"),
                false_stops=float(np.mean(fs)) if fs else float("nan"))


def by_stage(stages, kinds, P, starts):
    """Per T16 stage: episodes, rollout starts, and the Q2 / Q3 stop endpoints (the nominal falls sit mostly in stage 1)."""
    out = {}
    for k in sorted(set(stages)):
        ix = [i for i, st in enumerate(stages) if st == k]
        out[str(k)] = dict(episodes=len(ix), starts=sum(1 for i, _ in starts if stages[i] == k),
                           **stop_metrics([P[i] for i in ix], [kinds[i] for i in ix]))
    return out


def spread_metrics(spreads, kinds):
    to = [s[1:] for s, k in zip(spreads, kinds) if k == "time_out"]
    pre = [s[max(1, len(s) - 25):] for s, k in zip(spreads, kinds) if k == "fall"]
    m = lambda v: float(np.mean(np.concatenate(v))) if v else float("nan")      # noqa: E731
    return dict(disagreement_time_out_rows=m(to), disagreement_pre_fall_25=m(pre))


# ---------------------------------------------------------------- model passes (torch)
def score_model(wm, norm_path, episodes, device="cpu"):
    import go2_g0_replay as rp
    sd, H, norm, diff = rp.load_model(wm, norm_path, device)
    sd.eval()
    res = {}
    for cond, items in episodes.items():
        eps = [rp.Episode(tr, h, norm) for _, tr, h in items]
        starts = [(i, j) for i, ep in enumerate(eps) for j in range(H, ep.L - K + 1, START_EVERY)]
        P, _, kept = rp.rollouts(sd, eps, starts, K, H, "warm", device, keep=STEPS)
        raw = lambda a: a * norm["state_std"] + norm["state_mean"]              # noqa: E731
        truth = {m: raw(np.stack([eps[i].S[j + m - 1] for i, j in starts])) if starts else np.zeros((0, 45))
                 for m in STEPS}
        r = rollout_metrics({m: raw(v) for m, v in kept.items()}, truth) if starts else {}
        Pe, Se = [], []
        for ep in eps:
            p, s = episode_pass(sd, ep, device)
            Pe.append(p)
            Se.append(s)
        kinds = [h["kind"] for _, _, h in items]
        stages = [int(tag.rsplit("k", 1)[1]) for tag, _, _ in items]
        res[cond] = dict(episodes=len(eps), starts=len(starts), **r, by_stage=by_stage(stages, kinds, Pe, starts),
                         survival_100=rp.survival(P > 0.5, (100,)).get("100") if starts else None,
                         **stop_metrics(Pe, kinds), **spread_metrics(Se, kinds))
    return res, dict(wm=str(wm), wm_sha256=sha256(wm), norm_sha256=sha256(norm_path), normalizer_max_diff=diff)


def episode_pass(sd, ep, device):
    """Teacher forced from the episode start: stop probabilities [E, L] and head spread [L] (NaN at row 0)."""
    import torch
    E = len(sd.state_heads)
    P, spread = np.full((E, ep.L), np.nan, np.float32), np.full(ep.L, np.nan, np.float32)
    if ep.L < 2:
        return P, spread
    with torch.no_grad():
        means = sel.head_means(sd, ep.S[None], ep.A[None], device)[:, 0]          # [E, L - 1, 45]
        xs = torch.from_numpy(ep.S[:-1]).to(device)
        x = torch.cat([xs, torch.from_numpy(ep.A[1:]).to(device)], dim=-1).unsqueeze(0)
        aux, _ = sd.auxiliary_base.memory.rnn(x)
        logits = torch.stack([h(aux[0], xs.unsqueeze(1))[2] for h in sd.auxiliary_heads]).squeeze(-1)
    P[:, 1:] = torch.sigmoid(logits).cpu().numpy()
    spread[1:] = means.std(axis=0, ddof=1).mean(-1)
    return P, spread


# ---------------------------------------------------------------- verdict (pure)
def verdict(scores, bar, jaccard_cu=None):
    """scores {arm: {seed: {condition: endpoints}}}; bar = dict(metric, condition, gain, guard_mean, guard_each,
    separability). Lower metric = better. r_C = 1 - unc / C per paired seed."""
    m, cond = bar["metric"], bar.get("condition", "shifted")
    seeds = sorted(set.intersection(*(set(scores[a]) for a in ("uncertainty", *CONTROLS))), key=int)
    if len(seeds) != len(scores["uncertainty"]):
        raise ValueError(f"unpaired seeds: {[sorted(scores[a]) for a in scores]}")
    v = lambda a, s, c=cond: float(scores[a][s][c][m])                       # noqa: E731
    r = {c: [1 - v("uncertainty", s) / v(c, s) for s in seeds] for c in CONTROLS}
    gain = {c: dict(per_seed=r[c], mean=float(np.mean(r[c])), all_positive=bool(all(x > 0 for x in r[c])),
                    met=bool(np.mean(r[c]) >= bar["gain"] and all(x > 0 for x in r[c]))) for c in CONTROLS}
    ratio = [v("uncertainty", s, "nominal") / v("uniform", s, "nominal") for s in seeds]
    guard = dict(per_seed=ratio, mean=float(np.mean(ratio)), max=float(np.max(ratio)),
                 met=bool(np.mean(ratio) <= bar["guard_mean"] and np.max(ratio) <= bar["guard_each"]))
    separable = jaccard_cu is None or jaccard_cu < bar["separability"]
    against = CONTROLS if separable else ("uniform",)
    if not guard["met"] or any(gain[c]["mean"] <= 0 for c in against):
        out = "NEGATIVE"
    elif separable and all(gain[c]["met"] for c in CONTROLS):
        out = "POSITIVE"
    else:
        out = "INCONCLUSIVE"
    return dict(verdict=out, metric=m, condition=cond, seeds=seeds, gain=gain, guard=guard, separable=separable,
                jaccard_curriculum_uncertainty=jaccard_cu, bar=bar)


def paired_table(scores):
    """{condition: {endpoint: {control: [unc - control per seed]}}} for every scalar endpoint."""
    seeds = sorted(scores["uncertainty"], key=int)
    out = {}
    for cond in CONDITIONS:
        keys = [k for k, x in scores["uncertainty"][seeds[0]][cond].items() if isinstance(x, (int, float))]
        out[cond] = {k: {c: [float(scores["uncertainty"][s][cond][k]) - float(scores[c][s][cond][k]) for s in seeds]
                         for c in CONTROLS} for k in keys}
    return out


# ---------------------------------------------------------------- CLI
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--wm", type=Path, required=True)
    s.add_argument("--norm", type=Path, required=True)
    s.add_argument("--t16-out", type=Path, required=True)
    s.add_argument("--pool-check", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    v = sub.add_parser("verdict")
    v.add_argument("--scores", type=Path, required=True, help="folder with <arm>_s<seed>/score.json")
    v.add_argument("--bar", type=Path, required=True, help="JSON: metric, condition, gain, guard_mean, guard_each, separability")
    v.add_argument("--compare", type=Path, default=None, help="go2_t17_select compare output (Jaccard)")
    v.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    if a.out.exists():
        print(f"t17score: ERROR: {a.out} exists")
        return 2
    if a.cmd == "score":
        eps = scoring_episodes(a.t16_out, a.pool_check)
        res, info = score_model(a.wm, a.norm, eps)
        a.out.mkdir(parents=True)
        rep = dict(protocol="T17 (#17) scorer", **info, pool_check_sha256=sha256(a.pool_check),
                   code_sha256=sha256(__file__), results=res)
        (a.out / "score.json").write_text(json.dumps(rep, indent=1, default=float))
        for cond, r in res.items():
            print(f"t17score: {cond:8s} episodes {r['episodes']} starts {r['starts']} vxy25 {r.get('vxy_rmse_25', float('nan')):.4f} "
                  f"angvel25 {r.get('angvel_rmse_25', float('nan')):.4f} tilt50 {r.get('tilt_rmse_50', float('nan')):.3f} "
                  f"missed {r['missed_stops']:.3f} false {r['false_stops']:.3f}")
        return 0
    bar = json.loads(a.bar.read_text())
    scores = {}
    for f in sorted(a.scores.glob("*_s*/score.json")):
        arm, seed = f.parent.name.rsplit("_s", 1)
        if arm in sel.ARMS:
            scores.setdefault(arm, {})[seed] = json.loads(f.read_text())["results"]
    jc = None
    if a.compare:
        J = json.loads(a.compare.read_text())["jaccard"]
        jc = max((x for k, x in J.items() if "curriculum" in k and "uncertainty" in k), default=None)
    res = dict(verdict(scores, bar, jc), paired=paired_table(scores))
    a.out.mkdir(parents=True)
    (a.out / "verdict.json").write_text(json.dumps(res, indent=1))
    g = res["gain"]
    print(f"t17score: {res['metric']} ({res['condition']}): r_uniform {g['uniform']['mean']:+.3f} {g['uniform']['per_seed']}, "
          f"r_curriculum {g['curriculum']['mean']:+.3f} {g['curriculum']['per_seed']}; nominal guard {res['guard']['mean']:.3f} "
          f"(max {res['guard']['max']:.3f}); separable {res['separable']}")
    print(f"t17score: VERDICT {res['verdict']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
