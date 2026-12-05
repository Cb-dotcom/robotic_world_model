#!/usr/bin/env python3
"""#10 check (decisions-log 4 Dec 10:37 item 3): does a FIXED trunk perturbation of D6b flag large Go2 prediction
errors beyond the simple controls, at matched false alarms, while ordinary predictions stay accurate? CPU, read-only.
If it adds value it may replace stock disagreement as the #17 uncertainty score (Charbel decides; never after the #17
freeze). Rule written before any scoring (5 Dec 2026, proposal; numbers marked (P) are Charbel's to set):

Episodes (development only). From the E22 TRAINING episodes of the 12 T16 fit recordings (the #17 pool; D6b never
trained on them), finished episodes with >= 40 rows, chosen by hash: u = sha256("t10dev:<recording sha256>:<env>:
<first>") / 16^12 < 0.05 (P) -> dev; the next hex digit even -> cal, odd -> eval. Proven separate in code
(`episodes`): none is a #17 scoring episode (the recordings' withheld lists, by identity and by row content), no row
is in the round-0 withheld episodes, no (state, action) row is in the T15 fresh-holdout source files, cal and eval
disjoint. The #17 scoring episodes, round-0 withheld and T15's fresh split are never read.

Perturbation (as the T15 trunk probe, t15-replay 47c1b26): member m = D6b with every weight matrix of the state
trunk's GRU shifted by s * std(W) * N(0, 1) (torch generator seed 1000 + m, fixed for the whole rollout); member m
drives head m. Scale: the largest s in the grid (P: 0.0025, 0.005, 0.01, 0.02, 0.04) whose healthy drift (mean
squared normalized difference between member m and stock head m at rollout step 8, cal starts in time-out episodes)
is <= 0.25 (P) x the stock model's own healthy error (mean squared normalized error of head m at step 8, same starts).

Starts: rows j >= 32 with j + 8 <= L, every 10 rows; warm 32-row context, 8 own-prediction steps, recorded actions.
Target: a LARGE ERROR start = the stock ensemble-mean step-8 tilt error > the cal 90th percentile OR the vxy error >
the cal 90th percentile (P). Scores, all known at the start: controls cue_now (T15 current tilt + rotation, on the
last recorded state), kin_cue (T15 kinematic tilt path over 8 steps), cmd (|command| of the first predicted row);
stock spread and perturbed spread (std over heads / members at step 8, normalized, mean over dims).
Reading at FA 0.10 (P): thresholds on cal non-target starts; the best control = the control with the highest cal
detection; combined(X) = max(ECDF_cal(best control), ECDF_cal(X)), its threshold re-set on cal to FA 0.10.
PASS (perturbation adopted for #17) iff, on eval: det(combined(perturbed)) - det(best control) >= 0.05 (P), its
episode-bootstrap 95 % interval (2000 resamples) is above 0, the realized FAs differ by <= 0.02, and
det(combined(perturbed)) >= det(combined(stock)). FA mismatch -> INCONCLUSIVE. No admissible scale -> NO_SCALE.
Otherwise KEEP_STOCK (stock disagreement stays the #17 default).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

AN = Path(__file__).resolve().parent
for p in (str(AN.parent), str(AN)):
    if p not in sys.path:
        sys.path.insert(0, p)

import go2_d8_prepare as d8p  # noqa: E402
import go2_round0_prepare as prep  # noqa: E402
import go2_t17_select as sel  # noqa: E402
from pre_reset_transitions import sha256  # noqa: E402

RULE = dict(dev_frac=0.05, min_rows=40, stride=10, horizon=8, grid=[0.0025, 0.005, 0.01, 0.02, 0.04], cap=0.25,
            target_q=0.90, fa=0.10, min_gain=0.05, fa_match=0.02, n_boot=2000, boot_seed=0, member_seed=1000)


# ---------------------------------------------------------------- episodes and the separation proof
def dev_split(rec_sha, env, first, frac):
    h = hashlib.sha256(f"t10dev:{rec_sha}:{env}:{first}".encode()).hexdigest()
    if int(h[:12], 16) / 16 ** 12 >= frac:
        return None
    return "cal" if int(h[12], 16) % 2 == 0 else "eval"


def dev_episodes(t16_out, pool_check, round0=None, r0_withheld=None, forbid=(), rule=RULE):
    eps, dev_keys, dev_raw, held_keys, held_default, dev_default = [], set(), set(), set(), False, False
    identity_overlap = 0
    for tag, k, f, path, held in sel.pool_recordings(t16_out, pool_check):
        tr = sel.load_trace(path)
        sel.check_e22(tr, held)
        rsha = sha256(path)
        with np.load(path, allow_pickle=False) as z:
            dt = float(json.loads(str(z["metadata"]))["step_dt"])
        mine = []
        for n, s, e, fall in sel.training_episodes(tr, held):
            finished = bool(tr["done"][e, n])
            split = dev_split(rsha, n, s, rule["dev_frac"]) if finished and e - s + 1 >= rule["min_rows"] else None
            if split:
                mine.append((n, s, e))
                eps.append(dict(tag=tag, path=str(path), sha256=rsha, stage=k, friction=f, step_dt=dt, env=int(n),
                                first=int(s), last=int(e), kind="fall" if fall else "time_out", split=split))
        identity_overlap += len(set(mine) & set(held))
        dev_keys |= d8p.excluded_keys(tr, mine)
        dev_default |= any(d8p.DEFAULT_RESET_KEY in d8p._keys(prep.rows_of(tr, n, s, e)) for n, s, e in mine)
        dev_raw |= {kk for n, s, e in mine for kk in d8p._keys(np.concatenate(
            [tr["state"][s:e + 1, n], tr["action"][s:e + 1, n]], axis=1))}
        held_keys |= d8p.excluded_keys(tr, held)
        held_default |= any(d8p.DEFAULT_RESET_KEY in d8p._keys(prep.rows_of(tr, n, s, e)) for n, s, e in held)
    exempt = lambda a, b: set() if (a or b) else {d8p.DEFAULT_RESET_KEY}          # noqa: E731
    proof = dict(scoring_identity=identity_overlap,
                 scoring_rows=len((dev_keys & held_keys) - exempt(dev_default, held_default)))
    if round0:
        r0 = d8p.load(round0)
        r0_eps = d8p.withheld_episodes(r0_withheld)
        r0_default = any(d8p.DEFAULT_RESET_KEY in d8p._keys(prep.rows_of(r0, n, s, e)) for n, s, e in r0_eps)
        proof["round0_withheld_rows"] = len((dev_keys & d8p.excluded_keys(r0, r0_eps)) - exempt(dev_default, r0_default))
    for label, fp in forbid:
        with np.load(fp, allow_pickle=False) as z:
            fk = d8p._keys(np.concatenate([z["state"].reshape(-1, z["state"].shape[-1]),
                                           z["action"].reshape(-1, z["action"].shape[-1])], axis=1)) \
                if z["state"].shape[-1] == prep.STATE and z["action"].shape[-1] == prep.ACTION else set()
        proof[f"forbid_{label}_rows"] = len(fk & dev_raw)
    ids = lambda sp_: {(e["tag"], e["env"], e["first"]) for e in eps if e["split"] == sp_}  # noqa: E731
    proof["cal_eval_overlap"] = len(ids("cal") & ids("eval"))
    proof["ok"] = all(v == 0 for v in proof.values())
    return eps, proof


# ---------------------------------------------------------------- reading (pure)
def threshold(neg_scores, fa):
    """Alarm when score > threshold; realized FA on these negatives <= fa."""
    s = np.sort(np.asarray(neg_scores, np.float64))
    return float(s[int(np.ceil((1 - fa) * (len(s) - 1)))])              # numpy's "higher" quantile, any numpy version


def ecdf(neg_scores):
    s = np.sort(np.asarray(neg_scores, np.float64))
    return lambda x: np.searchsorted(s, np.asarray(x, np.float64), side="right") / len(s)


def rates(score, target, thr):
    alarm = np.asarray(score) > thr
    return float(alarm[target].mean()) if target.any() else float("nan"), \
        float(alarm[~target].mean()) if (~target).any() else float("nan")


def choose_scale(grid, drift, healthy_err, cap):
    ok = [s for s, d in zip(grid, drift) if d <= cap * healthy_err]
    return max(ok) if ok else None


def healthy_drift(members, stock, healthy):
    """Mean over healthy starts and members of the mean squared normalized difference member m vs stock head m."""
    return float(((members - stock) ** 2).mean(-1)[healthy].mean())


def boot_diff(a_alarm, b_alarm, target, episode, n, seed):
    """Episode bootstrap of det(a) - det(b) on the target starts: (2.5 %, 97.5 %)."""
    ue = np.unique(episode)
    rng = np.random.default_rng(seed)
    pos = {e: np.flatnonzero((episode == e) & target) for e in ue}
    out = []
    for _ in range(n):
        idx = np.concatenate([pos[e] for e in rng.choice(ue, len(ue))])
        if len(idx):
            out.append(a_alarm[idx].mean() - b_alarm[idx].mean())
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def read(cal, ev, rule=RULE):
    """cal / ev: dict of arrays per start: tilt_err, vxy_err, episode, and the scores cue_now, kin_cue, cmd, stock,
    perturbed. Returns the reading and the decision."""
    q = rule["target_q"]
    lim = dict(tilt=float(np.quantile(cal["tilt_err"], q)), vxy=float(np.quantile(cal["vxy_err"], q)))
    tgt = lambda d: (d["tilt_err"] > lim["tilt"]) | (d["vxy_err"] > lim["vxy"])        # noqa: E731
    tc, te = tgt(cal), tgt(ev)
    fa = rule["fa"]
    res = dict(target_limits=lim, cal_targets=int(tc.sum()), eval_targets=int(te.sum()), eval_starts=int(len(te)), scores={})
    thr = {}
    for name in ("cue_now", "kin_cue", "cmd", "stock", "perturbed"):
        thr[name] = threshold(cal[name][~tc], fa)
        det_c, _ = rates(cal[name], tc, thr[name])
        det, far = rates(ev[name], te, thr[name])
        res["scores"][name] = dict(cal_detection=det_c, eval_detection=det, eval_fa=far)
    best = max(("cue_now", "kin_cue", "cmd"), key=lambda c: res["scores"][c]["cal_detection"])
    F = {n_: ecdf(cal[n_][~tc]) for n_ in (best, "stock", "perturbed")}
    comb = {}
    for x in ("stock", "perturbed"):
        cc, ce = np.maximum(F[best](cal[best]), F[x](cal[x])), np.maximum(F[best](ev[best]), F[x](ev[x]))
        t = threshold(cc[~tc], fa)
        det, far = rates(ce, te, t)
        comb[x] = dict(alarm=ce > t, eval_detection=det, eval_fa=far)
        res["scores"][f"{best}+{x}"] = dict(eval_detection=det, eval_fa=far)
    b_alarm = ev[best] > thr[best]
    gain = comb["perturbed"]["eval_detection"] - res["scores"][best]["eval_detection"]
    lo, hi = boot_diff(comb["perturbed"]["alarm"], b_alarm, te, ev["episode"], rule["n_boot"], rule["boot_seed"])
    fa_gap = abs(comb["perturbed"]["eval_fa"] - res["scores"][best]["eval_fa"])
    res.update(best_control=best, gain_over_best_control=gain, gain_ci95=[lo, hi], fa_gap=fa_gap)
    if fa_gap > rule["fa_match"]:
        res["decision"] = "INCONCLUSIVE"
    elif gain >= rule["min_gain"] and lo > 0 and comb["perturbed"]["eval_detection"] >= comb["stock"]["eval_detection"]:
        res["decision"] = "PASS"
    else:
        res["decision"] = "KEEP_STOCK"
    return res


# ---------------------------------------------------------------- model passes (torch)
def perturbed(sd, s, m, seed_base):
    import torch
    p = copy.deepcopy(sd)
    g = torch.Generator().manual_seed(seed_base + m)
    with torch.no_grad():
        for name, w in p.state_base.memory.rnn.named_parameters():
            if "weight" in name:
                w.add_(s * w.std() * torch.randn(w.shape, generator=g).to(w.device))
    return p.eval()


def start_table(items, norm, H, rule):
    """Episodes, starts and the start-time controls (physical units)."""
    import go2_g0_replay as rp
    eps, starts, rows = [], [], []
    cur, tr = None, None
    for i, e in enumerate(items):                       # items come grouped by recording: one trace in memory
        if e["path"] != cur:
            cur, tr = e["path"], sel.load_trace(e["path"])
        eps.append(rp.Episode(tr, dict(env=e["env"], first=e["first"], last=e["last"], kind=e["kind"]), norm))
        for j in range(H, eps[-1].L - rule["horizon"] + 1, rule["stride"]):
            now = eps[-1].S[j - 1] * norm["state_std"] + norm["state_mean"]
            g, w = now[6:9].astype(np.float64), now[3:6].astype(np.float64)
            kg = np.stack([sel.kin_gravity(g, w, k * e["step_dt"]) for k in range(1, rule["horizon"] + 1)])
            kin = np.maximum(sel.tilt_deg(kg) / sel.TILT_DEG, np.abs(sel.tilt_rate(kg, np.broadcast_to(w, kg.shape))) /
                             sel.RATE_DEG_S).max()
            cmd = float(np.linalg.norm(tr["command"][e["first"] + j, e["env"]]))
            starts.append((i, j))
            rows.append((i, float(sel.cue(now)), float(kin), cmd))
    a = np.array(rows, np.float64).reshape(-1, 4)
    return eps, starts, dict(episode=a[:, 0].astype(int), cue_now=a[:, 1], kin_cue=a[:, 2], cmd=a[:, 3])


def run(episodes_json, wm, norm_path, rule=RULE, device="cpu"):
    import go2_g0_replay as rp
    doc = json.loads(Path(episodes_json).read_text())
    if not doc["proof"]["ok"]:
        raise ValueError("the dev episodes failed the separation proof")
    sd, H, norm, _ = rp.load_model(wm, norm_path, device)
    sd.eval()
    E, h = len(sd.state_heads), rule["horizon"]
    out, members = {}, {}
    for split in ("cal", "eval"):
        items = [e for e in doc["episodes"] if e["split"] == split]
        eps, starts, d = start_table(items, norm, H, rule)
        _, _, kept = rp.rollouts(sd, eps, starts, h, H, "warm", device, keep=(h,))
        stock = kept[h]                                                            # [n, E, 45] normalized
        truth = np.stack([eps[i].S[j + h - 1] for i, j in starts])
        phys = lambda x: x * norm["state_std"] + norm["state_mean"]               # noqa: E731
        mean_p, true_p = phys(stock.mean(1)), phys(truth)
        d.update(tilt_err=np.abs(sel.tilt_deg(mean_p[:, 6:9]) - sel.tilt_deg(true_p[:, 6:9])),
                 vxy_err=np.linalg.norm(mean_p[:, :2] - true_p[:, :2], axis=-1),
                 stock=stock.std(1, ddof=1).mean(-1),
                 healthy=np.array([eps[i].kind == "time_out" for i, _ in starts]))
        d["head_err"], d["_stock"] = ((stock - truth[:, None]) ** 2).mean(-1), stock     # [n, E]; [n, E, 45]
        for s in rule["grid"]:
            mem = []
            for m in range(E):
                _, _, km = rp.rollouts(perturbed(sd, s, m, rule["member_seed"]), eps, starts, h, H, "warm", device, keep=(h,))
                mem.append(km[h][:, m])
            members[(split, s)] = np.stack(mem, 1)                                  # [n, E, 45]
        out[split] = d
    cal = out["cal"]
    healthy_err = float(cal["head_err"][cal["healthy"]].mean())
    drift = [healthy_drift(members[("cal", s)], cal["_stock"], cal["healthy"]) for s in rule["grid"]]
    s_star = choose_scale(rule["grid"], drift, healthy_err, rule["cap"])
    res = dict(rule=rule, healthy_error=healthy_err, drift=dict(zip(map(str, rule["grid"]), drift)), scale=s_star,
               eval_starts=int(len(out["eval"]["cmd"])), cal_starts=int(len(cal["cmd"])))
    if s_star is None:
        res["decision"] = "NO_SCALE"
        return res
    for split in ("cal", "eval"):
        out[split]["perturbed"] = members[(split, s_star)].std(1, ddof=1).mean(-1)
    res.update(read(out["cal"], out["eval"], rule))
    res["sensitivity"] = {str(s): dict(drift=dr, eval_perturbed_mean=float(members[("eval", s)].std(1, ddof=1).mean()))
                          for s, dr in zip(rule["grid"], drift)}
    return res


# ---------------------------------------------------------------- CLI
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("episodes")
    e.add_argument("--t16-out", type=Path, required=True)
    e.add_argument("--pool-check", type=Path, required=True)
    e.add_argument("--round0", type=Path, required=True)
    e.add_argument("--r0-withheld", type=Path, required=True)
    e.add_argument("--forbid", action="append", default=[], metavar="LABEL=PATH")
    e.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("run")
    r.add_argument("--episodes", type=Path, required=True)
    r.add_argument("--wm", type=Path, required=True)
    r.add_argument("--norm", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    if a.out.exists():
        print(f"t10perturb: ERROR: {a.out} exists")
        return 2
    if a.cmd == "episodes":
        forbid = [tuple(x.split("=", 1)) for x in a.forbid]
        eps, proof = dev_episodes(a.t16_out, a.pool_check, a.round0, a.r0_withheld, forbid)
        a.out.mkdir(parents=True)
        (a.out / "dev_episodes.json").write_text(json.dumps(dict(
            rule=RULE, pool_check_sha256=sha256(a.pool_check), code_sha256=sha256(__file__), proof=proof, episodes=eps), indent=1))
        n = {s: sum(x["split"] == s for x in eps) for s in ("cal", "eval")}
        print(f"t10perturb: dev episodes cal {n['cal']} eval {n['eval']} (falls {sum(x['kind'] == 'fall' for x in eps)}); "
              f"separation {json.dumps(proof)}")
        print(f"t10perturb: SEPARATION {'OK' if proof['ok'] else 'FAILED'}")
        return 0 if proof["ok"] else 1
    res = run(a.episodes, a.wm, a.norm)
    a.out.mkdir(parents=True)
    res.update(episodes_sha256=sha256(a.episodes), wm_sha256=sha256(a.wm), norm_sha256=sha256(a.norm),
               code_sha256=sha256(__file__))
    (a.out / "perturb_check.json").write_text(json.dumps(res, indent=1, default=float))
    print(f"t10perturb: scale {res['scale']} (drift {res['drift']}, healthy error {res['healthy_error']:.4g})")
    if res.get("scores"):
        print(f"t10perturb: best control {res['best_control']}; gain {res['gain_over_best_control']:+.3f} "
              f"CI {res['gain_ci95']}; FA gap {res['fa_gap']:.3f}; {json.dumps(res['scores'])}")
    print(f"t10perturb: DECISION {res['decision']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
