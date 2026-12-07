#!/usr/bin/env python3
"""T20 (#20) donor-control CPU check: is the donor penalty matched to the lambda 1 penalty? NumPy only, read-only.

Two uses, one rule (go2_t20_rule.json, section "donor_match"):
  --traces DIR            pre-launch simulation on one lambda 1 run's traces (t20_penalty.TraceWriter): even recorded
                          envs are the donor bank, odd ones the recipients. The donor sampler (t20_penalty.DonorSampler,
                          the code the donor arm runs) gives each recipient step a donor value; the recipient's own
                          disagreement on the same steps is the reference ("own").
  --own DIR --donor DIR   after the donor arm: the lambda 1 arm's realized dose (its u) against the donor arm's
                          realized dose (its pen); the donor arm's own u gives the residual correlation.

"Matched": the per-type checks (dose, per step, timing) gate only the reset types in types_required (history, startup);
each needs min_complete_episodes_per_type complete episodes on both sides, else INSUFFICIENT. Any other type (initial:
one episode per env, so few and noisy) gets the same numbers and checks in the output, marked "gated": false, and never
changes the verdict (decision 2026-12-07). Structure and other state are computed on the whole trace, every type:
  structure    donor reset type = recipient's, donor age = recipient's, donor env != recipient env (zero violations)
               and the share of env-steps served by a fallback block <= max_fallback_share;
  dose         mean penalty sum per complete episode, donor / own in dose_mean_ratio; and its quantiles in
               dose_quantile_ratio (median and q90 only: low quantiles are short episodes, where the own penalty
               carries the rise before an imagined stop; that link to the recipient's fate is what the donor removes,
               so it is reported, not required: "stop_dose_ratio" = donor / own dose on episodes that ended before
               max_episode_length, "timeout_dose_ratio" on those that reached it);
  per step     quantiles of the per-step value, donor / own in step_quantile_ratio (the pooled histogram);
  timing       mean per-step value in each age bin with >= min_bin_steps on both sides, donor / own in age_bin_ratio;
               the share of the dose given in the first early_steps steps of an episode, |donor - own| <=
               early_share_abs_diff;
  other state  after subtracting the mean of each (reset type, exact age, training block) cell, |Pearson r| between
               the donor value and the recipient's own disagreement <= max_abs_residual_corr.
PASS = every per-type check holds for every required type, and structure and other state hold. Exit 0 PASS, 1 FAIL or INSUFFICIENT, 3 bad input.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import t20_penalty as tp  # noqa: E402

RULE_FILE = HERE / "go2_t20_rule.json"


def load_rule(path=RULE_FILE):
    return json.loads(Path(path).read_text())["donor_match"]


def _age_bin(age, edges):
    return np.digitize(age, edges[1:-1])


def side_stats(u, age, rtype, rule):
    """Per reset type: complete-episode doses, per-step values, age-bin sums / counts, dose share in early steps."""
    ep = tp.episodes(age, rtype)
    U, A, R = (np.asarray(x).T.ravel() for x in (u, age, rtype))
    cs = np.concatenate([[0.0], np.cumsum(U, dtype=np.float64)])
    dose = cs[ep["offset"] + ep["length"]] - cs[ep["offset"]]
    edges = rule["age_bin_edges"]
    nb = len(edges) - 1
    out = {}
    for r in np.unique(ep["rtype"]).tolist():
        m = R == r
        b = _age_bin(A[m], edges)
        keep = (ep["rtype"] == r) & ~ep["censored"]
        out[tp.RESET_TYPES[r]] = dict(
            episodes=int(keep.sum()), dose=dose[keep], step=U[m],
            stopped=ep["length"][keep] < rule["max_episode_length"],
            bin_sum=np.bincount(b, weights=U[m], minlength=nb), bin_n=np.bincount(b, minlength=nb),
            early_share=float(U[m][A[m] < rule["early_steps"]].sum() / U[m].sum()) if U[m].sum() > 0 else float("nan"))
    return out


def residual_corr(x, y, age, rtype, steps_per_iteration, rule):
    """Pearson r of x and y after removing each (reset type, exact age, training block) cell's mean."""
    T = np.asarray(age).shape[0]
    blk = (np.arange(T) // (rule["block_iterations"] * steps_per_iteration))[:, None] * np.ones_like(age)
    cell = (np.asarray(rtype, np.int64) * 100000 + np.asarray(age, np.int64)) * 100000 + blk
    _, inv = np.unique(cell.ravel(), return_inverse=True)
    out = []
    for v in (np.asarray(x, np.float64).ravel(), np.asarray(y, np.float64).ravel()):
        mean = np.bincount(inv, weights=v) / np.bincount(inv)
        out.append(v - mean[inv])
    rx, ry = out
    den = np.sqrt((rx * rx).sum() * (ry * ry).sum())
    return float((rx * ry).sum() / den) if den > 0 else 0.0


def _within(x, lohi):
    return bool(np.isfinite(x) and lohi[0] <= x <= lohi[1])


def compare(own, donor, rule, corr=None, structure=None):
    """own, donor: side_stats(...). corr: residual r (or None). structure: dict(type_mismatch, age_mismatch,
    self_donor, fallback_share) (None = not available). Only rule["types_required"] gate the verdict; the other types
    are reported with gated=False."""
    per = {}
    qualifying = []
    for t, o in own.items():
        d = donor.get(t)
        enough = d is not None and min(o["episodes"], d["episodes"]) >= rule["min_complete_episodes_per_type"]
        gated = t in rule["types_required"]
        rec = dict(episodes_own=o["episodes"], episodes_donor=None if d is None else d["episodes"], qualifies=enough, gated=gated)
        if d is None or not o["episodes"] or not d["episodes"]:
            per[t] = rec
            continue
        dq, sq = rule["dose_quantiles"], rule["step_quantiles"]
        rec["dose_mean_ratio"] = float(d["dose"].mean() / o["dose"].mean())
        rec["dose_quantile_ratio"] = (np.quantile(d["dose"], dq) / np.quantile(o["dose"], dq)).tolist()
        rec["step_quantile_ratio"] = (np.quantile(d["step"], sq) / np.quantile(o["step"], sq)).tolist()
        ok_bins = (o["bin_n"] >= rule["min_bin_steps"]) & (d["bin_n"] >= rule["min_bin_steps"])
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = (d["bin_sum"] / d["bin_n"]) / (o["bin_sum"] / o["bin_n"])
        rec["age_bin_ratio"] = [float(x) if k else None for x, k in zip(ratio, ok_bins)]
        if len(o["dose"]) == len(d["dose"]) and np.array_equal(o["stopped"], d["stopped"]):   # same episodes (simulation)
            for name, m in (("stop_dose_ratio", o["stopped"]), ("timeout_dose_ratio", ~o["stopped"])):
                rec[name] = float(d["dose"][m].mean() / o["dose"][m].mean()) if m.any() else None
        rec["early_share"] = dict(own=o["early_share"], donor=d["early_share"])
        rec["checks"] = dict(
            dose_mean=_within(rec["dose_mean_ratio"], rule["dose_mean_ratio"]),
            dose_quantiles=all(_within(x, rule["dose_quantile_ratio"]) for x in rec["dose_quantile_ratio"]),
            step_quantiles=all(_within(x, rule["step_quantile_ratio"]) for x in rec["step_quantile_ratio"]),
            timing_bins=bool(ok_bins.any()) and all(_within(x, rule["age_bin_ratio"]) for x in ratio[ok_bins]),
            timing_early=bool(abs(d["early_share"] - o["early_share"]) <= rule["early_share_abs_diff"]))
        if enough and gated:
            qualifying.append(t)
        per[t] = rec
    glob = {}
    if corr is not None:
        glob["residual_corr"] = corr
        glob["other_state"] = bool(abs(corr) <= rule["max_abs_residual_corr"])
    if structure is not None:
        glob.update(structure)
        glob["structure"] = bool(structure.get("type_mismatch", 0) == 0 and structure.get("age_mismatch", 0) == 0
                                 and structure.get("self_donor", 0) == 0
                                 and structure["fallback_share"] <= rule["max_fallback_share"])
    missing = [t for t in rule["types_required"] if t not in qualifying]
    ok = all(all(per[t]["checks"].values()) for t in qualifying) and all(
        glob[k] for k in ("other_state", "structure") if k in glob)
    verdict = "INSUFFICIENT" if missing else ("PASS" if ok else "FAIL")
    return dict(verdict=verdict, missing_types=missing, qualifying_types=qualifying, per_type=per, overall=glob)


def simulate(tr, rule, seed=0, sampler=None):
    """Parity split of one lambda 1 trace: even columns = donor bank, odd columns = recipients. sampler(bank, n, seed)
    builds the sampler (default t20_penalty.DonorSampler); tests pass deliberately wrong ones."""
    S = int(tr["meta"]["steps_per_iteration"])
    u, age, rt = tr["u"], tr["age"], tr["rtype"]
    n = u.shape[1]
    don_cols, rec_cols = np.arange(0, n, 2), np.arange(1, n, 2)
    ep = tp.episodes(age[:, don_cols], rt[:, don_cols], env_ids=don_cols)
    bank = tp.DonorBank(ep, u[:, don_cols].T.ravel(), rule["block_iterations"] * S)
    smp = (sampler or (lambda b, k, s: tp.DonorSampler(b, k, s, env_ids=rec_cols)))(bank, len(rec_cols), seed)
    T = u.shape[0]
    v = np.empty((T, len(rec_cols)), np.float32)
    denv = np.empty((T, len(rec_cols)), np.int64)
    dtype = np.empty_like(denv)
    dage = np.empty_like(denv)
    for g in range(T):
        v[g], denv[g], dtype[g], dage[g] = smp.step(g, age[g, rec_cols], rt[g, rec_cols])
    ra, rr = age[:, rec_cols], rt[:, rec_cols]
    c = getattr(smp, "counters", {})
    structure = dict(type_mismatch=int((dtype != rr).sum()), age_mismatch=int((dage != ra).sum()),
                     self_donor=int((denv == rec_cols[None, :]).sum()),
                     fallback_share=c.get("fallback_env_steps", 0) / max(c.get("env_steps", 0), 1))
    own, don = side_stats(u[:, rec_cols], ra, rr, rule), side_stats(v, ra, rr, rule)
    corr = residual_corr(u[:, rec_cols], v, ra, rr, S, rule)
    res = compare(own, don, rule, corr=corr, structure=structure)
    res["sampler_counters"] = c
    return res


def post_run(own_tr, don_tr, rule):
    """Realized doses: lambda 1 arm (its u) vs donor arm (its pen); residual r of the donor arm's pen and own u."""
    S = int(don_tr["meta"]["steps_per_iteration"])
    own = side_stats(own_tr["u"], own_tr["age"], own_tr["rtype"], rule)
    don = side_stats(don_tr["pen"], don_tr["age"], don_tr["rtype"], rule)
    corr = residual_corr(don_tr["u"], don_tr["pen"], don_tr["age"], don_tr["rtype"], S, rule)
    c = don_tr.get("counters") or {}
    n = don_tr["donor_env"].shape[1]
    structure = dict(self_donor=int((don_tr["donor_env"] == np.arange(n)[None, :]).sum()),
                     age_mismatch=int(c.get("held_env_steps", 0)),
                     no_donor=int((don_tr["donor_env"] < 0).sum()),
                     fallback_share=c.get("fallback_env_steps", 0) / max(c.get("env_steps", 0), 1))
    structure["self_donor"] += structure.pop("no_donor")       # a step without a donor is a structural failure too
    return compare(own, don, rule, corr=corr, structure=structure)


def main(argv=None):
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument("--traces", type=Path, help="pre-launch: one lambda 1 run's trace folder")
    pa.add_argument("--own", type=Path, help="post-run: the lambda 1 arm's trace folder")
    pa.add_argument("--donor", type=Path, help="post-run: the donor arm's trace folder")
    pa.add_argument("--rule", type=Path, default=RULE_FILE)
    pa.add_argument("--seed", type=int, default=0)
    pa.add_argument("--out", type=Path, required=True)
    a = pa.parse_args(argv)
    rule = load_rule(a.rule)
    try:
        if a.traces and not (a.own or a.donor):
            res = simulate(tp.read_traces(a.traces), rule, a.seed)
            inputs = dict(mode="simulation", traces=str(a.traces), traces_sha256=tp.trace_digest(a.traces))
        elif a.own and a.donor and not a.traces:
            res = post_run(tp.read_traces(a.own), tp.read_traces(a.donor), rule)
            inputs = dict(mode="post-run", own=str(a.own), own_sha256=tp.trace_digest(a.own), donor=str(a.donor),
                          donor_sha256=tp.trace_digest(a.donor))
        else:
            pa.error("give --traces, or --own and --donor")
    except (ValueError, KeyError, OSError) as e:
        print(f"[t20-donor] BAD INPUT: {e}", flush=True)
        return 3
    res.update(inputs=inputs, rule=rule, rule_sha256=hashlib.sha256(Path(a.rule).read_bytes()).hexdigest(),
               analysis_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               sampler_sha256=hashlib.sha256(Path(tp.__file__).read_bytes()).hexdigest())
    with a.out.open("x") as f:
        json.dump(res, f, indent=1, default=float)
    for t, r in res["per_type"].items():
        print(f"[t20-donor] {t}{'' if r['gated'] else ' (reported, not gated)'}: episodes {r['episodes_own']}/{r['episodes_donor']}; "
              + (f"dose ratio {r['dose_mean_ratio']:.3f}; early share {r['early_share']['own']:.3f} vs "
                 f"{r['early_share']['donor']:.3f}; checks {r.get('checks')}" if "checks" in r else "no comparison"))
    print(f"[t20-donor] overall {res['overall']}")
    print(f"DONOR MATCH: {res['verdict']}" + (f" (missing {res['missing_types']})" if res["missing_types"] else ""))
    return 0 if res["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
