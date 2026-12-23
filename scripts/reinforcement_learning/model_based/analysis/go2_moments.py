#!/usr/bin/env python3
"""600 start moments (goal 2 inside imagination): does uncertainty find falls that motion, predicted tilt and the stop output
miss? CPU only; starts no simulator; writes only --out (a new folder).

select   picks the moments from recordings of go2_branch_record.py (they hold the full state) and writes one file per recording
score    reads what the simulator returned (16 runs of 1 s per moment, the policy acting), lets the policy act in the world
         model from the same moments for 1 s, and compares a fixed baseline with the same baseline plus uncertainty

MOMENTS. t0 = the row whose state is the start; the start is the state BEFORE step t0. At most one moment per episode, so no
group shares an episode with another. All rows are inside one episode.
  fall      an episode that ends by termination, not time-out (go2_c0_check). The recorded fall is step number --before (24, the
            default of go2_branch_record.py) after the start.
  recovery  a time-out episode with T24's recovery (go2_t16_horizon_pilot.recovery_row: first row with tilt >= 20 deg after 50 rows
            below it, and 25 more rows). That row is step number --before after the start.
  walking   a time-out episode without such a recovery: tilt below 20 deg from the first history row until 25 rows after the
            second that is simulated (C0 / T24 survival rule), one start by seed.
  All: --min-history (32) recorded rows before the start, no new command and no time-out within the simulated second.
BALANCE. Every policy (by checkpoint sha256) has the same quota per group; a remainder goes to policies drawn by seed. A policy that
cannot fill its quota leaves a SHORTFALL. Nobody else fills it.
SEPARATION. A recording or policy named in the "sources" of a --trained-on manifest is refused. A manifest
that names no policies is refused too: then give the json files beside its training recordings.

TO THE SIMULATOR: OUT/<name>.npz, one file per recording, M rows (field names and layouts of the recorder's trace.npz)
  moment_id, group, env (robot index), start_row, episode_first_row, event_row (-1 for walking), history_rows
  FULL = every sim_* field, previous_action, command, 4 foot timers, state, action, policy_observation: the row at t0
  hist_state [M, 32, 45] = states before the start, the last one is the start; hist_action [M, 33, 12]: the last one is the recorded
  action at the start; hist_command [M, 33, 3]. Shorter histories are filled with zeros in front.
  masses, coms, materials = the recorded process's constants, all robots (constants.npz)
  metadata = the recording's metadata + moments: trace sha256, steps 50, runs 16
FROM THE SIMULATOR: write_runs() below. moment_id [M]; fall_step [M, 16] (1..50, 0 = no fall); start_gap [M, 16] = largest difference
  between the restored and the asked state (45 numbers); metadata: moments_sha256, checkpoint_sha256, constants_equal,
  variation = what makes the 16 runs differ, in words and numbers. Not returned moments are refused, not skipped.

SCORE. The unit is the start moment, never the run: 16 runs of one start are one row. A moment is a fall if at least half of its
runs fall. Second reading: every moment counts as falls and non-falls by its share of runs.
  baseline  tilt, change of tilt over 4 rows, roll/pitch rate, rotation, speed, joint speed; command speed and turn; age, time since
            the last command; kinematic tilt (tilt + 4 x change, T33); largest imagined tilt and stop output over the second
  +u        exactly these and log disagreement (go2_c0_check.ppo_spread, mean over the 50 steps and all copies)
Half of the policies (whole --family groups together, by seed) fit both logistic mixes (T33's, ridge 1), their scaling and their
thresholds: 10 % false alarms there. The other half is only read. Printed: detections and REALISED false alarms at these thresholds;
and the detections when both have exactly 10 % false alarms on the test half (ties: linear interpolation).
PASS: at the matched rate +u finds at least 10 more of 100 falls. "BY POINT ONLY" if an interval includes 0. Two intervals:
2,000 resamples of whole test policies, and of starts; seed 0; the fit is held fixed. Below 20 fall moments in the test
half, or below 2 policies in a half: TOO FEW.

Open points (the orders leave them open; simplest reading taken):
  - WHY 16 RUNS DIFFER. Policy and motors are deterministic. In the recorder's task the policy's observation noise is on, so the runs
    differ only by that noise and by GPU summation order. Without the noise 16 runs are nearly 16 copies. The orders do not say
    if this is enough, or if a start error, action noise or other friction is wanted. The score prints how many moments have mixed
    endings, and says so if all runs are copies.
  - 24 steps before the fall, "at least half of the runs", 10 % false alarms and the 20 falls are choices of this file.
  - Falls younger than 56 steps cannot be used with 32 rows of history; they are counted ("too_early").
  - The imagined policy sees no observation noise (as T33 / T38). --sample works as in go2_alone_score.py.

Usage: go2_moments.py select --recording NAME=DIR/trace.npz ... --trained-on manifest.json ... --out NEW
       go2_moments.py score --moments DIR --runs runs_NAME.npz ... --norm go2_norm.npz --model NAME=wm.pt ... --trained-on manifest.json ...
                            --out NEW [--family A,B ...] [--sample NAME ...] [--draws 8] [--policy NAME=policy.pt ...]
  (--family takes recording names whose policies have one training line, for example D7 and U8)
Exit: 0 done; 1 failure; 2 refused.
"""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import go2_alone_score as al  # noqa: E402  (hides the GPU before torch is loaded)
t38, tc, t33 = al.t38, al.tc, al.t33
Refuse, need = t33.Refuse, t33.need

GROUPS, STEPS, RUNS, H, EPISODE = ("fall", "recovery", "walking"), 50, 16, 32, 1000
TIMERS = ("current_air_time", "last_air_time", "current_contact_time", "last_contact_time")
SIM = tuple(f"sim_{k}" for k in ("root_pose", "root_vel", "joint_pos", "joint_vel", "joint_vel_target", "torque", "foot_height",
            "episode_length", "heading_target", "is_heading_env", "is_standing_env", "time_left", "command_counter"))
FULL = (*SIM, "previous_action", "command", *TIMERS, "state", "action", "policy_observation")
CONSTANTS = ("masses", "coms", "materials")
FA, GAIN, MIN_POS, RESTORE_TOL = 0.10, 0.10, 20, 1e-5
BASE = ("tilt", "dtilt4", "wxy", "w", "speed", "joint_speed", "cxy", "cwz", "age", "since", "kinematic", "imagined_tilt", "imagined_stop")


# ----------------------------------------------------------------------------- select

def candidates(tr, dt, before, min_history, rng):
    """{group: [(env, t0, first row, event row)]} of one recording and what was left out; at most one moment per episode."""
    from go2_d2_qualify import tilt_deg
    from go2_round0_prepare import episodes
    from go2_t16_horizon_pilot import recovery_row
    out = {g: [] for g in GROUPS}
    n = dict(falls=0, recoveries=0, time_outs=0, too_early=0, time_out_near=0, new_command=0)
    for env, s, e, finished in episodes(tr["done"]):
        if not finished:
            continue
        def why_not(t0):
            if t0 - s < min_history:
                return "too_early"
            if tr["sim_episode_length"][t0, env] + STEPS >= EPISODE:
                return "time_out_near"
            return "new_command" if tr["sim_time_left"][t0, env] <= (STEPS + 1) * dt else None
        fall = tr["terminated"][e, env] and not tr["time_out"][e, env]
        tilt = tilt_deg(tr["next_state"][s:e + 1, env, 6:9])
        R = None if fall else recovery_row(tilt)
        if fall or R is not None:
            event = e if fall else s + R
            n["falls" if fall else "recoveries"] += 1
            bad = why_not(event + 1 - before)
            if bad:
                n[bad] += 1
            else:
                out["fall" if fall else "recovery"].append((env, event + 1 - before, s, event))
            continue
        n["time_outs"] += 1
        good = [j for j in range(min_history, len(tilt) - STEPS - al.SURVIVE + 1, al.STRIDE)
                if (tilt[j - min_history:j + STEPS + al.SURVIVE] < al.TILT_CALM).all() and why_not(s + j) is None]
        if good:
            out["walking"].append((env, s + int(rng.choice(good)), s, -1))
    return out, n


def quotas(policies, total, rng):
    """The same number for every policy; a remainder goes to policies drawn by seed."""
    q, rest = divmod(total, len(policies))
    extra = set(rng.permutation(len(policies))[:rest])
    return {p: q + (i in extra) for i, p in enumerate(policies)}


def rows_of(tr, picks, name):
    """The arrays of the moments file for [(group, env, t0, first, event)]."""
    out = dict(moment_id=np.array([f"{name}/{env}/{t0}" for _, env, t0, _, _ in picks]), group=np.array([p[0] for p in picks]),
               env=np.array([p[1] for p in picks]), start_row=np.array([p[2] for p in picks]),
               episode_first_row=np.array([p[3] for p in picks]), event_row=np.array([p[4] for p in picks]),
               history_rows=np.array([min(H, p[2] - p[3]) for p in picks]))
    out.update({k: np.stack([tr[k][t0, env] for _, env, t0, _, _ in picks]) for k in FULL})
    M = len(picks)
    hs, ha, hc = np.zeros((M, H, 45), np.float32), np.zeros((M, H + 1, 12), np.float32), np.zeros((M, H + 1, 3), np.float32)
    for i, (_, env, t0, _, _) in enumerate(picks):
        h = out["history_rows"][i]
        hs[i, H - h:] = tr["next_state"][t0 - h:t0, env]
        ha[i, H - h:], hc[i, H - h:] = tr["action"][t0 - h:t0 + 1, env], tr["command"][t0 - h:t0 + 1, env, :3]
    return dict(out, hist_state=hs, hist_action=ha, hist_command=hc)


def select(a):
    from go2_d2_qualify import load
    rec, trained = al.pairs(a.recording, "recording"), al.trained_text(a.trained_on, policies=True)
    need(1 <= a.before <= STEPS and a.min_history >= 5, "--before must be 1..50 and --min-history 5 or more")
    info, cand = {}, []
    for name, path in rec.items():
        with np.load(path, allow_pickle=False) as z:                          # headers first: a plain recording is refused fast
            miss = [k for k in FULL if k not in z.files]
        const = Path(path).parent / "constants.npz"
        need(not miss and const.is_file(), f"{name}: no full state ({', '.join(miss) or 'constants.npz'} missing); record it with "
                                           "go2_branch_record.py")
        tr, meta = load(path)
        sha, psha = t38.sha(path), meta["checkpoint_sha256"]
        need(meta.get("push_enabled") is False, f"{name}: the recording has pushes, or does not say")
        need(sha not in trained and psha not in trained, f"{name}: a scored model was trained on this recording or policy")
        need(sha not in {x["sha256"] for x in info.values()}, f"{name}: the same recording was given twice")
        t_out = tr["episode_step"][tr["time_out"]]
        need((t_out == EPISODE).all(), f"{name}: time-outs at {sorted(set(t_out.tolist()))[:3]}, this file expects {EPISODE}")
        got, left = candidates(tr, float(meta["step_dt"]), a.before, a.min_history, np.random.default_rng([a.seed, int(sha[:8], 16)]))
        info[name] = dict(path=path, sha256=sha, policy=psha, friction=float((meta.get("friction_shift") or {}).get("factor") or 1.0),
                          available={g: len(v) for g, v in got.items()}, counts=left)
        cand += [(psha, sha, g, name, *c) for g, v in got.items() for c in v]
    pol = sorted({x["policy"] for x in info.values()})
    chosen, table = {n: [] for n in rec}, {}
    for k, g in enumerate(GROUPS):
        rng = np.random.default_rng([a.seed, k])
        want = quotas(pol, a.per_group, rng)
        for p in pol:
            c = sorted(x for x in cand if x[0] == p and x[2] == g)            # by content, so the order on the command line has no effect
            take = sorted(rng.choice(len(c), min(want[p], len(c)), replace=False)) if c else []
            for i in take:
                chosen[c[i][3]].append((g, *c[i][4:]))
            table.setdefault(p[:12], {})[g] = dict(asked=want[p], available=len(c), taken=len(take), shortfall=want[p] - len(take))
    a.out.mkdir(parents=True)
    for name, picks in chosen.items():
        if not picks:
            continue
        tr, meta = load(info[name]["path"])
        with np.load(Path(info[name]["path"]).parent / "constants.npz") as z:
            const = {k: z[k] for k in CONSTANTS}
        meta["moments"] = dict(name=name, trace_sha256=info[name]["sha256"], steps=STEPS, runs=RUNS, before=a.before, seed=a.seed,
                               min_history=a.min_history)
        f = a.out / f"{name}.npz"
        np.savez_compressed(f, **rows_of(tr, sorted(picks, key=lambda x: (x[2], x[1])), name), **const, metadata=json.dumps(meta))
        info[name].update(file=f.name, file_sha256=t38.sha(f), moments=len(picks))
    total = {g: sum(t[g]["taken"] for t in table.values()) for g in GROUPS}
    out = dict(total=total, asked=a.per_group, by_policy=table, recordings=info, before=a.before, min_history=a.min_history, seed=a.seed,
               tool_sha256=t38.sha(__file__))
    (a.out / "moments.json").write_text(json.dumps(out, indent=1, default=int))
    print(f"MOMENTS from {len(pol)} policies, {len(rec)} recordings: " + ", ".join(
        f"{g} {total[g]} of {a.per_group}" + (f" (SHORTFALL {a.per_group - total[g]})" if total[g] < a.per_group else "") for g in GROUPS))
    for p, t in table.items():
        print(f"  {p}: " + ", ".join(f"{g} {x['taken']}/{x['asked']} (of {x['available']})" for g, x in t.items()))
    for name, x in info.items():
        print(f"  {name}: friction x{x['friction']:g}, taken {x.get('moments', 0)}; {x['counts']}")
    return 0


# ----------------------------------------------------------------------------- the returned file

def write_runs(path, moments_file, fall_step, start_gap, constants_equal, variation):
    """For the simulator side: one row per moment of `moments_file`, in its order."""
    with np.load(moments_file, allow_pickle=False) as z:
        ids, meta = z["moment_id"], json.loads(str(z["metadata"]))
    with Path(path).open("xb") as f:
        np.savez_compressed(f, moment_id=ids, fall_step=np.asarray(fall_step, np.int64), start_gap=np.asarray(start_gap, np.float64),
                            metadata=json.dumps(dict(moments_sha256=t38.sha(moments_file), checkpoint_sha256=meta["checkpoint_sha256"],
                                                     constants_equal=bool(constants_equal), variation=variation)))


def load_runs(files, moments):
    """{recording: (fall_step, variation)}, checked against the moments files {name: (path, arrays, meta)}."""
    by, out = {t38.sha(p): n for n, (p, _, _) in moments.items()}, {}
    for f in files:
        with np.load(al.allowed(f), allow_pickle=False) as z:
            ids, fs, gap, meta = z["moment_id"], z["fall_step"], z["start_gap"], json.loads(str(z["metadata"]))
        name = by.get(meta["moments_sha256"])
        need(name is not None and name not in out, f"{f}: not made from one of these moments files, or given twice")
        _, m, mm = moments[name]
        need(np.array_equal(ids, m["moment_id"]) and fs.shape == gap.shape == (len(ids), RUNS), f"{f}: wants {len(m['moment_id'])} moments x {RUNS} runs")
        need(((fs >= 0) & (fs <= STEPS)).all(), f"{f}: fall steps outside 0..{STEPS}")
        need(meta["checkpoint_sha256"] == mm["checkpoint_sha256"], f"{f}: another policy acted")
        need(meta["constants_equal"] is True, f"{f}: mass, centre of mass or friction were not those of the recording")
        need(np.isfinite(gap).all() and (gap <= RESTORE_TOL).all(), f"{f}: a start was not restored (largest difference {np.max(gap):.2e})")
        out[name] = (fs, meta["variation"])
    need(set(out) == set(moments), f"no returned runs for {sorted(set(moments) - set(out))}")
    return out


# ----------------------------------------------------------------------------- score

def features(m, meta, models, norm, policy, draws, seed):
    """{model: {column: [M]}} of one moments file. Reads rows up to the start only."""
    import torch
    from go2_d2_qualify import tilt_deg
    one = {k: m[k][None] for k in ("policy_observation", "action", "state", "previous_action", "command")}
    meta = dict(meta, checkpoint=al.allowed(policy or meta["checkpoint"]))
    act, _ = tc.make_policy(meta["moments"]["name"], one, meta, norm, True, "elu")
    eps, hist = [], m["history_rows"]
    for i, h in enumerate(hist):
        S, A, C = m["hist_state"][i, H - h:], m["hist_action"][i, H - h:], m["hist_command"][i, H - h:]
        eps.append(SimpleNamespace(S=((S - norm["state_mean"]) / norm["state_std"]).astype(np.float32),
                                   A=((A - norm["action_mean"]) / norm["action_std"]).astype(np.float32), feat=C.astype(np.float64)))
    s, c = m["state"].astype(np.float64), m["command"].astype(np.float64)
    nrm = lambda v: np.linalg.norm(v, axis=1)
    tilt, before = tilt_deg(s[:, 6:9]), tilt_deg(m["hist_state"][:, -5, 6:9])
    f = dict(tilt=tilt, dtilt4=tilt - before, wxy=nrm(s[:, 3:5]), w=nrm(s[:, 3:6]), speed=nrm(s[:, :2]), joint_speed=nrm(s[:, 21:33]),
             cxy=nrm(c[:, :2]), cwz=np.abs(c[:, 2]), age=m["sim_episode_length"].reshape(len(s)).astype(np.float64),
             since=meta["command_resampling_s"][1] - m["sim_time_left"].reshape(len(s)).astype(np.float64), kinematic=tilt + 4 * (tilt - before))
    out = {}
    for name, (sd, draw) in models.items():
        gen = torch.Generator().manual_seed(seed) if draw else None
        T, U, G = (np.empty(len(s)) for _ in range(3))
        for h in np.unique(hist):
            ix = np.flatnonzero(hist == h)
            t, u, g = al.roll(sd, act, eps, [(i, int(h)) for i in ix], STEPS, norm, int(h), gen, draws)
            T[ix], U[ix], G[ix] = t.max(2).mean(1), u.mean((1, 2)), g.max(2).mean(1)
        need(all(np.isfinite(v).all() for v in (T, U, G)) and (U > 0).all(), f"{name}: non-finite prediction or zero disagreement")
        out[name] = dict(f, imagined_tilt=T, imagined_stop=G, u=U)
    return out


def split(units, rng):
    """Half of the units (policies or families) for fitting."""
    names = sorted(set(units))
    fit = {names[i] for i in rng.permutation(len(names))[:len(names) // 2]}
    return np.array([u in fit for u in units])


def threshold(s, w):
    """Smallest score with at most FA of the weight w above it."""
    o = np.argsort(-s, kind="stable")
    above = np.cumsum(w[o]) / w.sum()                                         # weight at or above each score, from the top
    k = int(np.searchsorted(above, FA + 1e-12, side="right"))
    return s[o][min(k, len(s) - 1)]


def found_at(s, pos, neg):
    """Share of the falls found when exactly FA of the non-falls alarm; ties are cut by linear interpolation."""
    _, inv = np.unique(-s, return_inverse=True)
    tp, fp = np.cumsum(np.bincount(inv, pos)), np.cumsum(np.bincount(inv, neg))
    return float(np.interp(FA, np.r_[0, fp / fp[-1]], np.r_[0, tp / tp[-1]])) if tp[-1] > 0 and fp[-1] > 0 else np.nan


def compare(F, y, fit, policy, start):
    """F [n, columns], the last one is log u; y [n] in 0..1 = how much of each moment is a fall."""
    te = ~fit
    r = dict(fit=dict(moments=int(fit.sum()), falls=float(y[fit].sum())), test=dict(moments=int(te.sum()), falls=float(y[te].sum())))
    if min(len(set(policy[fit])), len(set(policy[te]))) < 2 or y[te].sum() < MIN_POS or not 0 < y[fit].sum() < fit.sum():
        return dict(r, verdict=f"TOO FEW ({y[te].sum():.0f} fall moments of {MIN_POS} in the test half, "
                               f"{len(set(policy[fit]))} + {len(set(policy[te]))} policies)")
    mu, sd = F[fit].mean(0), F[fit].std(0)
    sd[sd == 0] = 1.0
    Z, S, alarm = (F - mu) / sd, {}, {}
    for k, cols in (("baseline", slice(0, -1)), ("plus_u", slice(None))):
        S[k] = Z[:, cols] @ t33.logit(Z[fit][:, cols], y[fit])[1:]
    S["u_alone"] = F[:, -1]
    P, N = y[te], 1 - y[te]
    for k, s in S.items():
        a = alarm[k] = s[te] > threshold(s[fit], 1 - y[fit])
        r[k] = dict(found=float(P @ a / P.sum()), false_alarms=float(N @ a / N.sum()), found_matched=found_at(s[te], P, N))
    b, u = alarm["baseline"], alarm["plus_u"]
    r["falls_missed_by_baseline"], r["of_these_found"], r["falls_lost"] = float(P @ ~b), float(P @ (u & ~b)), float(P @ (b & ~u))
    r["gain"] = r["plus_u"]["found_matched"] - r["baseline"]["found_matched"]
    for unit, cl in (("policies", policy[te]), ("starts", start[te])):
        D, inv = t33.draw(cl, np.random.default_rng(t33.SEED))
        r[f"ci_{unit}"] = t33.ci(np.array([found_at(S["plus_u"][te], P * w, N * w) - found_at(S["baseline"][te], P * w, N * w)
                                           for w in (d[inv] for d in D)]))
    sure = all(r[c][0] is not None and r[c][0] > 0 for c in ("ci_policies", "ci_starts"))      # few policies can give a too narrow one
    r["verdict"] = "NOT SHOWN" if r["gain"] < GAIN - 1e-9 else "PASS" if sure else "PASS BY POINT ONLY"
    return dict(r, test_alarm=alarm)


def score(a):
    pol, trained = al.pairs(a.policy, "policy"), al.trained_text(a.trained_on, policies=True)
    moments = {}
    for f in sorted(Path(al.allowed(a.moments)).glob("*.npz")):
        with np.load(f, allow_pickle=False) as z:
            m = {k: z[k] for k in z.files if k != "metadata"}
            meta = json.loads(str(z["metadata"]))
        need(f.stem == meta["moments"]["name"], f"{f} was renamed")
        need(meta["moments"]["trace_sha256"] not in trained and meta["checkpoint_sha256"] not in trained,
             f"{f.stem}: a scored model was trained on this recording or policy")
        moments[f.stem] = (f, m, meta)
    need(moments and set(pol) <= set(moments), "no moments file, or --policy names one that is not there")
    runs = load_runs(a.runs, moments)
    models, norm = al.load_models(a.model, a.norm, a.sample)
    unit = {n: meta["checkpoint_sha256"][:12] for n, (_, _, meta) in moments.items()}
    for fam in a.family:
        names = fam.split(",")
        need(set(names) <= set(unit), f"--family {fam}: not recording names")
        same = {unit[n] for n in names}
        unit = {n: "+".join(sorted(same)) if u in same else u for n, u in unit.items()}
    cols, fs, group, units, start = {n: [] for n in models}, [], [], [], []
    for name, (_, m, meta) in moments.items():
        f = features(m, meta, models, norm, pol.get(name), a.draws, a.seed)
        for n in models:
            cols[n].append(np.column_stack([f[n][c] for c in BASE] + [np.log(f[n]["u"])]))
        fs.append(runs[name][0])
        group += list(m["group"])
        start += list(m["moment_id"])
        units += [unit[name]] * len(m["group"])
    fs, group, units, start = np.concatenate(fs), np.array(group), np.array(units, object), np.array(start)
    share = (fs > 0).mean(1)
    fit = split(units, np.random.default_rng(a.seed))
    copies = (fs == fs[:, :1]).all(1)
    outcome = {g: dict(moments=int(q.sum()), falls=int((share[q] >= .5).sum()), never=int((share[q] == 0).sum()), always=int((share[q] == 1).sum()),
                       mixed=int(((share[q] > 0) & (share[q] < 1)).sum())) for g in GROUPS for q in [group == g]}
    res = {}
    for n in models:
        F = np.concatenate(cols[n])
        res[n] = {}
        for reading, y in (("majority", (share >= 0.5).astype(np.float64)), ("by_share", share)):
            r = compare(F, y, fit, units, start)
            al_ = r.pop("test_alarm", None)
            if al_:                                                           # which kind of moment gives the false alarms
                g, no = group[~fit], y[~fit] < 0.5
                r["false_alarms_by_group"] = {q: {k: float(al_[k][(g == q) & no].mean()) if ((g == q) & no).any() else None
                                                  for k in ("baseline", "plus_u")} for q in GROUPS}
            res[n][reading] = r
    out = dict(results=res, outcome=outcome, identical_runs=int(copies.sum()), moments=len(share), fit_policies=sorted(set(units[fit])),
               test_policies=sorted(set(units[~fit])), variation={n: v for n, (_, v) in runs.items()},
               models={n: dict(path=p, sha256=t38.sha(p), sampled=models[n][1]) for n, p in al.pairs(a.model, "model").items()},
               moments_files={n: t38.sha(p) for n, (p, _, _) in moments.items()}, baseline=list(BASE), seed=a.seed, tool_sha256=t38.sha(__file__))
    t = text(out)
    a.out.mkdir(parents=True)
    (a.out / "moments_score.json").write_text(json.dumps(out, indent=1, default=float))
    (a.out / "moments_score.txt").write_text(t)
    print(t, end="")
    return 0


def text(o):
    L = [f"UNCERTAINTY AS A FALL SIGNAL FROM {o['moments']} START MOMENTS (the unit is the start, not the run; limits: docstring)",
         f"policies: fit {len(o['fit_policies'])}, test {len(o['test_policies'])}; the 16 runs differ by: "
         + "; ".join(sorted({json.dumps(v) for v in o["variation"].values()}))]
    for g, x in o["outcome"].items():
        L.append(f"  {g:8s} {x['moments']} starts: {x['falls']} fall in at least half of the runs; never {x['never']}, always {x['always']}, mixed {x['mixed']}")
    if o["identical_runs"] == o["moments"]:
        L.append("  WARNING: all 16 runs of every start are the same. They are copies: 16 runs say no more than one.")
    else:
        L.append(f"  all 16 runs the same (also the fall step): {o['identical_runs']} of {o['moments']} starts")
    for n, two in o["results"].items():
        for reading, r in two.items():
            L.append(f"== {n}, {'MAIN: a start is a fall if half of its runs fall' if reading == 'majority' else 'second reading: by share of runs'}: "
                     f"{r['test']['falls']:.1f} falls in {r['test']['moments']} test starts -> {r['verdict']}")
            if "gain" not in r:
                continue
            b, u, z = r["baseline"], r["plus_u"], r["u_alone"]
            L += [f"  threshold from the fit half: found {b['found']:.0%} -> {u['found']:.0%} with uncertainty (alone {z['found']:.0%}); realised false alarms "
                  f"{b['false_alarms']:.1%} / {u['false_alarms']:.1%} / {z['false_alarms']:.1%} (asked 10 %)",
                  f"  both at exactly 10 % false alarms: {b['found_matched']:.0%} -> {u['found_matched']:.0%} (alone {z['found_matched']:.0%}); gain "
                  f"{100 * r['gain']:+.0f} of 100 falls [{100 * r['ci_policies'][0]:+.0f}, {100 * r['ci_policies'][1]:+.0f}] over policies, "
                  f"[{100 * r['ci_starts'][0]:+.0f}, {100 * r['ci_starts'][1]:+.0f}] over starts",
                  f"  of {r['falls_missed_by_baseline']:.1f} falls that the baseline misses, {r['of_these_found']:.1f} are found; {r['falls_lost']:.1f} are lost",
                  "  false alarms by kind of start: " + "; ".join(f"{g} " + (" / ".join(f"{v:.0%}" for v in x.values()) if None not in x.values() else "n/a")
                                                                  for g, x in r["false_alarms_by_group"].items())]
    return "\n".join(L) + "\n"


def main(argv=None):
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    sub = pa.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select", allow_abbrev=False)
    s.add_argument("--recording", action="append", required=True, metavar="NAME=TRACE")
    s.add_argument("--per-group", type=int, default=200)
    s.add_argument("--before", type=int, default=24)
    s.add_argument("--min-history", type=int, default=H)
    c = sub.add_parser("score", allow_abbrev=False)
    c.add_argument("--moments", required=True)
    c.add_argument("--runs", nargs="+", required=True)
    c.add_argument("--norm", required=True)
    c.add_argument("--model", action="append", required=True, metavar="NAME=PATH")
    c.add_argument("--policy", action="append", default=[], metavar="NAME=PATH")
    c.add_argument("--family", action="append", default=[], metavar="NAME,NAME")
    c.add_argument("--sample", nargs="+", default=[], metavar="NAME")
    c.add_argument("--draws", type=int, default=8)
    for x in (s, c):
        x.add_argument("--trained-on", nargs="+", required=True)
        x.add_argument("--seed", type=int, default=0)
        x.add_argument("--out", type=Path, required=True)
    a = pa.parse_args(argv)
    try:
        need(not a.out.exists(), f"{a.out} exists")
        al.allowed(a.out)
        return (select if a.cmd == "select" else score)(a)
    except (Refuse, tc.Infeasible) as e:
        print(f"MOMENTS: REFUSED: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
