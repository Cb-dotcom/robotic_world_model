#!/usr/bin/env python3
"""T35 (uncertainty-method feasibility), candidate 4 "hold where unsure": CPU kill test. Read only; writes only --out.

Question. Is the policy change that comes with lost nominal retention concentrated on the states where H24's heads
disagree? If not, an anchor to START placed by disagreement has nothing specific to hold, and the candidate closes
before any GPU (archived proposal: review-2026-12-18 round2-agents.json, ideate:safe-offline-rl idea 1; never run).

Policies: the 15 restored-optimizer 300-update continuations from H24A (T23 FR/UR 6001-6003, T28 F/S/M 8001-8003),
read from each study's train/<arm>.json (policy path + sha256). Labels (vault run-log, verified results): nominal falls
over 12,800 s against the study's bar (T23 6.75, T28 8). Damaged: UR6001, UR6003, F8001, F8002, S8003 (5 of 15).
States: H24A's own nominal recordings in T28 (record/r1..r3/nominal.npz, 10 s commands, recorder policy = START, checked),
finished episodes, obs rows t = 33, 38, ... (stride 5). x0.30: T28 record/r1..r3/batch.npz (START), selectivity only.
Gate signal of obs row t: u = go2_c0_check.recorded_u at row t-1 (H24, 32 recorded rows): the PPO penalty signal of the
model step that produced the state. Baseline gate: z(tilt) + z(|omega_xy|) at the same state (T15's current-state cue).
Drift of policy pi at a row: |pi(o) - pi_START(o)|^2 on the recorded policy observation o.
D_hi = mean drift on the top-20 % u rows; D_all = all rows (uniform anchor); D_lo = the other 80 % (inverse gate);
D_cue = top-20 % cue rows.

Kill rule, fixed before any data (RULE): PASS needs all of
  P1 AUROC(D_hi; damaged vs kept) >= 0.80
  P2 AUROC(D_hi) - AUROC(D_all) >= 0.10          (placement by u beats a uniform anchor)
  P3 AUROC(D_hi) - AUROC(D_cue) >= 0.05          (u beats the current-state cue)
  P4 within-arm concordance >= 14 of 17 pairs    (Frozen 2 x 4, Shift-only 3 x 3: damaged D_hi > kept D_hi)
  C1 share of START x0.30 rows with u above the nominal top-20 % threshold <= 0.50   (over-conservatism)
Else KILL with the failed criteria named. Exit 0 = verdict written (PASS or KILL); 2 = input refused; 1 = error.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""                                       # CPU only, before torch can load
import argparse, hashlib, itertools, json, sys                               # noqa: E402,E401
from pathlib import Path                                                      # noqa: E402

import numpy as np                                                            # noqa: E402

HERE = Path(__file__).resolve().parent
for p in (str(HERE), str(HERE.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

PINS = dict(start="c9602925006d", h24="7393a4f2b1d6", norm="379d11fc16f5")
FINAL = "policy_4597.pt"                    # H24A is iteration 4298; 300 updates end at 4597 (T32 realcheck, 17 Dec)
BAR = dict(t23=6.75, t28=8.0)
# lane: (arm family, nominal falls, x0.30 falls), 12,800 s per friction, eval seeds 70/71 (T23) and 80/81 (T28)
LANES = dict(
    t23=dict(FR6001=("frozen", 3, 4), FR6002=("frozen", 3, 4), FR6003=("frozen", 3, 7),
             UR6001=("shift", 20, 0), UR6002=("shift", 2, 0), UR6003=("shift", 20, 1)),
    t28=dict(F8001=("frozen", 12, 7), F8002=("frozen", 9, 13), F8003=("frozen", 3, 8),
             S8001=("shift", 0, 0), S8002=("shift", 3, 1), S8003=("shift", 12, 1),
             M8001=("mixed", 2, 1), M8002=("mixed", 3, 1), M8003=("mixed", 1, 0)))
Q, ROW0, STRIDE = 0.20, 33, 5
RULE = dict(P1=0.80, P2=0.10, P3=0.05, P4=14, C1=0.50)
TOL = 1e-9    # AUROC steps are 1 / (2 x 5 x 10) = 0.005: a margin exactly at a threshold (0.7 - 0.6 = 0.0999...) qualifies


class Refused(Exception):
    pass


def need(ok, text):
    if not ok:
        raise Refused(text)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def labels():
    """name -> dict(study, arm, nominal, x030, damaged)."""
    return {n: dict(study=s, arm=a, nominal=nf, x030=xf, damaged=nf > BAR[s])
            for s, lanes in LANES.items() for n, (a, nf, xf) in lanes.items()}


# ----------------------------------------------------------------------------- statistics (pure numpy)

def auroc(pos, neg):
    pos, neg = np.asarray(pos, float)[:, None], np.asarray(neg, float)[None, :]
    return float((pos > neg).mean() + 0.5 * (pos == neg).mean())


def ranks(x):
    x = np.asarray(x, float)
    r = np.empty(len(x))
    r[np.argsort(x, kind="stable")] = np.arange(len(x))
    for v in np.unique(x):                                                     # average ranks for ties
        r[x == v] = r[x == v].mean()
    return r


def spearman(a, b):
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def concordance(v, dmg, arm):
    """Pairs (damaged, kept) inside the same arm family with the damaged value larger (ties 0.5); and the pair count."""
    c = n = 0.0
    for i, j in itertools.product(range(len(v)), repeat=2):
        if dmg[i] and not dmg[j] and arm[i] == arm[j]:
            n += 1
            c += 1.0 if v[i] > v[j] else 0.5 if v[i] == v[j] else 0.0
    return c, int(n)


def null_auroc(v, dmg):
    """Exact share of label assignments (same number damaged) with AUROC >= the observed one."""
    v, k = np.asarray(v, float), int(np.sum(dmg))
    obs = auroc(v[dmg], v[~dmg])
    hits = tot = 0
    for idx in itertools.combinations(range(len(v)), k):
        m = np.zeros(len(v), bool)
        m[list(idx)] = True
        hits += auroc(v[m], v[~m]) >= obs - 1e-12
        tot += 1
    return hits / tot


def null_concordance(v, dmg, arm):
    """Exact share of within-arm relabellings (same damaged count per arm) with concordance >= the observed one."""
    arm = np.asarray(arm)
    obs = concordance(v, dmg, arm)[0]
    groups = [np.flatnonzero(arm == a) for a in sorted(set(arm))]
    choices = [list(itertools.combinations(g, int(np.sum(np.asarray(dmg)[g])))) for g in groups]
    hits = tot = 0
    for pick in itertools.product(*choices):
        m = np.zeros(len(v), bool)
        for c in pick:
            m[list(c)] = True
        hits += concordance(v, m, arm)[0] >= obs - 1e-12
        tot += 1
    return hits / tot


def gate_means(drift, u, cue, q=Q):
    """drift [P, R] per policy and row; u, cue [R] -> D_hi, D_lo, D_all, D_cue [P]; thresholds over the common rows."""
    hi, top = u >= np.quantile(u, 1 - q), cue >= np.quantile(cue, 1 - q)
    return dict(D_hi=drift[:, hi].mean(1), D_lo=drift[:, ~hi].mean(1), D_all=drift.mean(1), D_cue=drift[:, top].mean(1))


def criteria(a, conc, sel_share):
    """The registered rule on the AUROCs a, the within-arm concordance and the x0.30 share (threshold ties qualify)."""
    return dict(P1=a["D_hi"] >= RULE["P1"] - TOL, P2=a["D_hi"] - a["D_all"] >= RULE["P2"] - TOL,
                P3=a["D_hi"] - a["D_cue"] >= RULE["P3"] - TOL, P4=conc >= RULE["P4"], C1=sel_share <= RULE["C1"] + TOL)


def exploratory(names, D, lab, drift, u, q=Q):
    """Not part of the rule; never changes the verdict. (a) the inverse gate as candidates.md describes it, the bottom
    20 % u rows (the registered D_lo is the remaining 80 %); (b) damaged > kept concordance of D_hi only inside a study
    (T23 and T28 differ in eval seeds and bar), and inside study and arm; (c) POST-HOC (19 Dec, after the registered
    KILL, from the printed table): the share of drift on high-u rows, D_hi / D_lo, with its exact null."""
    dmg = np.array([lab[n]["damaged"] for n in names])
    study, arm = [lab[n]["study"] for n in names], [lab[n]["arm"] for n in names]
    bot = drift[:, u <= np.quantile(u, q)].mean(1)
    ratio = D["D_hi"] / D["D_lo"]
    within = lambda v, key: concordance(v, dmg, key)
    sa = [f"{s}/{x}" for s, x in zip(study, arm)]
    return dict(D_bot=bot.tolist(), auroc_D_bot=auroc(bot[dmg], bot[~dmg]), auroc_D_lo_registered=auroc(D["D_lo"][dmg], D["D_lo"][~dmg]),
                within_study=dict(zip(("concordance", "pairs"), within(D["D_hi"], study))),
                within_study_arm=dict(zip(("concordance", "pairs"), within(D["D_hi"], sa))),
                posthoc_ratio=dict(values=ratio.tolist(), auroc=auroc(ratio[dmg], ratio[~dmg]), null_p=null_auroc(ratio, dmg),
                                   within_arm=dict(zip(("concordance", "pairs"), within(ratio, arm))),
                                   within_study=dict(zip(("concordance", "pairs"), within(ratio, study)))))


def decide(names, D, lab, sel_share):
    """Fixed rule on the per-policy gate means D (dict of arrays aligned with names) and the x0.30 selectivity share."""
    dmg = np.array([lab[n]["damaged"] for n in names])
    arm = [lab[n]["arm"] for n in names]
    a = {k: auroc(v[dmg], v[~dmg]) for k, v in D.items()}
    conc, pairs = concordance(D["D_hi"], dmg, arm)
    crit = criteria(a, conc, sel_share)
    nom = [lab[n]["nominal"] for n in names]
    x30 = [lab[n]["x030"] for n in names]
    return dict(verdict="PASS" if all(crit.values()) else "KILL", failed=[k for k, ok in crit.items() if not ok],
                criteria={k: bool(v) for k, v in crit.items()}, auroc=a, concordance=conc, pairs=pairs,
                null_p=dict(P1=null_auroc(D["D_hi"], dmg), P4=null_concordance(D["D_hi"], dmg, arm)),
                selectivity_share=float(sel_share), n_damaged=int(dmg.sum()), n_kept=int((~dmg).sum()),
                descriptive=dict(spearman_Dhi_nominal=spearman(D["D_hi"], nom), spearman_Dhi_x030=spearman(D["D_hi"], x30),
                                 spearman_Dall_nominal=spearman(D["D_all"], nom)))


# ----------------------------------------------------------------------------- inputs (torch from here on)

def worktree_of(out):
    s = str(Path(out).absolute())                        # not resolve(): <worktree>/logs/p2 is a symlink to the main clone
    need("/logs/" in s, f"{out}: expected a study folder under <worktree>/logs/...")
    return Path(s.split("/logs/")[0])


def policies(study, out):
    out, root, lab = Path(out), worktree_of(out), LANES[study]
    got = {}
    for name in lab:
        j = out / "train" / f"{name}.json"
        need(j.is_file(), f"{study}: no {j}")
        t = json.loads(j.read_text())
        p = Path(t["policy"]) if Path(t["policy"]).is_absolute() else root / t["policy"]
        need(p.name == FINAL, f"{name}: {p.name} is not the 300-update final {FINAL}")
        need(p.is_file() and sha(p) == t["policy_sha256"], f"{name}: {p} missing or not its recorded sha256")
        got[name] = p
    return got


def rows_of(path, sd, norm):
    """One START recording -> u, cue parts, recorded policy observation and action per obs row."""
    import go2_c0_check as gc
    import go2_d2_qualify as q
    tr, meta = q.load(path)
    need(str(meta.get("checkpoint_sha256") or "").startswith(PINS["start"]), f"{path}: recorder policy is not START")
    need("policy_observation" in tr, f"{path}: no policy_observation field")
    eps = gc.episodes_of(tr, norm, Path(path).parent.name)[0]
    del tr
    rows = [(i, t) for i, ep in enumerate(eps) for t in range(ROW0, ep.L, STRIDE)]
    need(rows, f"{path}: no eligible rows")
    u = gc.recorded_u(sd, eps, [(i, t - 1) for i, t in rows], "cpu")
    st = np.stack([eps[i].S[t - 1] for i, t in rows]) * norm["state_std"] + norm["state_mean"]   # raw state at row t
    return dict(u=u, tilt=q.tilt_deg(st[:, 6:9]), rate=np.linalg.norm(st[:, 3:5], axis=1),
                obs=np.stack([eps[i].obs[t] for i, t in rows]),
                act=np.stack([eps[i].A[t] for i, t in rows]) * norm["action_std"] + norm["action_mean"],
                clip=meta.get("clip_actions"), friction=float((meta.get("friction_shift") or {}).get("factor") or 1.0))


def run(a):
    out = Path(a.out)
    need(not out.exists(), f"{out} exists; give a fresh folder")
    for k, p in (("start", a.start), ("h24", a.h24), ("norm", a.norm)):
        need(Path(p).is_file() and sha(p).startswith(PINS[k]), f"{k}: {p} missing or not {PINS[k]}")
    pols = {**policies("t23", a.t23), **policies("t28", a.t28)}
    import torch
    import go2_g0_replay as rp
    from policy_loop import ACTION_TOL, Policy
    sd, H, norm, _ = rp.load_model(a.h24, a.norm, "cpu")
    need(H == 32, f"H24 history {H}, expected 32")
    rec = [Path(a.t28) / "record" / f"r{b}" / k for b in (1, 2, 3) for k in ("nominal.npz", "batch.npz")]
    nom = [rows_of(p, sd, norm) for p in rec[0::2]]
    x30 = [rows_of(p, sd, norm) for p in rec[1::2]]
    need(all(r["friction"] == 1.0 for r in nom) and all(abs(r["friction"] - 0.3) < 1e-6 for r in x30), "recording frictions")
    cat = lambda k: np.concatenate([r[k] for r in nom])
    u, obs, act = cat("u"), torch.from_numpy(cat("obs")).float(), cat("act")
    z = lambda x: (x - x.mean()) / (x.std() or 1.0)
    cue = z(cat("tilt")) + z(cat("rate"))
    pi0 = Policy(a.start, clip=nom[0]["clip"])
    a0 = pi0(obs).numpy()
    err = float(np.abs(a0 - act).max())
    need(err <= ACTION_TOL, f"START does not reproduce its recorded actions (max {err:.2e} > {ACTION_TOL})")
    names = list(pols)
    drift = np.stack([((Policy(pols[n], clip=nom[0]["clip"])(obs).numpy() - a0) ** 2).sum(1) for n in names])
    D = gate_means(drift, u, cue)
    sel = float((np.concatenate([r["u"] for r in x30]) >= np.quantile(u, 1 - Q)).mean())
    res = decide(names, D, labels(), sel)
    res["exploratory"] = exploratory(names, D, labels(), drift, u)
    res.update(rule=RULE, q=Q, rows_nominal=int(len(u)), rows_x030=int(sum(len(r["u"]) for r in x30)),
               start_action_err=err, u_quantiles_nominal=np.quantile(u, [.5, .8, .95]).tolist(),
               policies={n: dict(path=str(pols[n]), **labels()[n], **{k: float(v[i]) for k, v in D.items()})
                         for i, n in enumerate(names)},
               inputs=dict(start=a.start, h24=a.h24, norm=a.norm, recordings=[str(p) for p in rec]))
    out.mkdir(parents=True)
    (out / "anchor.json").write_text(json.dumps(res, indent=1, default=float))
    lines = [f"T35 anchor kill test: {res['verdict']}" + (f" (failed {', '.join(res['failed'])})" if res["failed"] else ""),
             f"AUROC D_hi {res['auroc']['D_hi']:.3f} | D_all {res['auroc']['D_all']:.3f} | D_lo {res['auroc']['D_lo']:.3f} | "
             f"D_cue {res['auroc']['D_cue']:.3f}; within-arm {res['concordance']:.1f}/{res['pairs']}; exact null p "
             f"P1 {res['null_p']['P1']:.3f}, P4 {res['null_p']['P4']:.3f}; x0.30 share above the gate {sel:.3f}",
             "policy | damaged | nominal | x0.30 | D_hi | D_lo | D_all | D_cue"]
    lines += [f"{n} | {p['damaged']} | {p['nominal']} | {p['x030']} | {p['D_hi']:.4g} | {p['D_lo']:.4g} | {p['D_all']:.4g} | "
              f"{p['D_cue']:.4g}" for n, p in res["policies"].items()]
    e = res["exploratory"]
    lines += [f"EXPLORATORY (not the rule): AUROC D_lo (registered inverse, other 80 %) {e['auroc_D_lo_registered']:.3f} | "
              f"D_bot (bottom 20 %) {e['auroc_D_bot']:.3f}; D_hi within study {e['within_study']['concordance']:.1f}/"
              f"{e['within_study']['pairs']}, within study and arm {e['within_study_arm']['concordance']:.1f}/{e['within_study_arm']['pairs']}",
              f"POST-HOC (after the KILL): D_hi/D_lo AUROC {e['posthoc_ratio']['auroc']:.3f}, exact null p "
              f"{e['posthoc_ratio']['null_p']:.4f}, within arm {e['posthoc_ratio']['within_arm']['concordance']:.1f}/"
              f"{e['posthoc_ratio']['within_arm']['pairs']}, within study {e['posthoc_ratio']['within_study']['concordance']:.1f}/"
              f"{e['posthoc_ratio']['within_study']['pairs']}; a hypothesis for a fresh set, not evidence"]
    (out / "anchor.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--t23", required=True, help="T23 study folder, e.g. /workspace/wt/t23/logs/p2/t23_restored_1209_1136")
    ap.add_argument("--t28", required=True, help="T28 study folder, e.g. /workspace/wt/t28/logs/p2/t28_retention_1215_1733")
    ap.add_argument("--start", required=True, help="H24A policy_4298.pt")
    ap.add_argument("--h24", required=True, help="H24 wm.pt")
    ap.add_argument("--norm", required=True, help="T16 go2_norm.npz")
    ap.add_argument("--out", required=True, help="fresh output folder")
    try:
        run(ap.parse_args(argv))
    except Refused as e:
        print(f"T35 REFUSED: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
