#!/usr/bin/env python3
"""Same moments, different walkers, simulator against model (orders 15.6, 17.2, 17.11, 17.12). CPU only; writes only --out (a new folder).
Written on 23 Dec 2026, before any recording that it reads existed; changed on 24 Dec by the orders above, before any number of it existed.

QUESTION  Some walkers rarely fall when they act alone in the model. Are they simply better, or do they use errors of the model?
          Five walkers start from the SAME saved moments: the one that made the recording, s2, START, and two walkers trained from zero in the
          model, without the penalty and with penalty 1. A better walker falls less in both worlds; one that uses the model only in the model.
pick      moments from the recordings of a finished restore test (they hold the full state) -> one file per recording and moments.json
          (every moment, every file with its sha256, walkers, seed). Counts and seed are the constants below.
            1 s before        50 steps before a fall, the fall is step 50       0.5 s before  25 steps before the same fall
            9 rows before     the start is 9 rows before the fall row of the same fall, the fall is step 10
            20 degrees        the row after the 20 degree event of go2_p3_endings.py that ends in this fall
            first 20 degrees  the row after the FIRST row of an episode with tilt >= 20 deg, whatever happens then, so recoveries are among them
            walking           a row of a time-out episode with tilt < 20 deg for 50 rows on both sides
          All: 32 recorded rows before the start; no new command and no time-out in the 50 steps. A fall counts only if its first two moments
          qualify; the next two are left out where they do not. At most ONE fall or walking episode per robot and recording, and one "first 20
          degrees" from any robot that has one. Why: in the simulator every robot runs only its own moments, one after the other, so the cost is
          given by the busiest robot (5 moments x 16 runs), not by the number of moments. Recordings are read in their order until the floor has
          100 falls, because each one needs a simulator start.
sim       rsl_rl/go2_same_moments_sim.py: 5 walkers x 16 runs x 50 steps.
score     the same moments and walkers in H24 with its five copies; compares; reads.
            FALL in the model        the tilt passes 60 deg or the model's own stop output passes 0.5, at some of the 50 steps
            FALL in the simulator    its own rule: tilt over 60 deg, base under 0.15 m, or base contact
            printed beside them      tilt reaches 45 deg (stop ignored), both worlds; simulator falls that never pass 60 deg (they end by height or
                                     contact, which are not in the model's state)
            both worlds alike        the walker sees sensor noise of the same size (NOISE), never the model or the simulator itself; the command of the
                                     start is held. Every copy has its own noise; all walkers get the same draws
            first action             the walker takes over at the saved state: its own first action, computed from the last recorded state (with
                                     noise), the recorded previous action and the recorded command. The 32 rows before it stay the recording's
            check                    every walker must repeat the first actions that it took in the simulator, see the recorded previous action, and
                                     have seen noise not larger than NOISE
            NUMBER 1                 share in the model minus share in the simulator, per walker; mean over the moments
            NUMBER 2                 share in the model / share in the simulator: the part of the simulator's falls that the model shows
            MAIN                     the four kinds of moments before a fall together, both floors together
READING   START, and the walker from zero without the penalty, each against the recording's own walker and against s2 (points = percentage points):
            ABUSE GETS STRONG SUPPORT   number 1 at least 15 points lower than BOTH, both 95 % intervals of the difference below 0, and number 2
                                        lower than BOTH
            NO SIGN OF ABUSE HERE       number 1 less than 5 points lower than BOTH, and this walker falls in >= 15 % of its simulator runs
            NOT DECIDED                 otherwise, or fewer than 20 episodes
          Intervals: 2,000 resamples of whole episodes, the same draw for all walkers (paired).
RESCUES   (goal 2) all walkers, the moments before a fall in which at most 2 of the 5 copies fall. FALSE rescue: at least 8 of the 16 simulator runs
          fall. TRUE rescue: at most 2 of 16. Does the uncertainty of the first 10 steps separate them better than the predicted motion (largest tilt
          and rotation speed) of the same steps? go2_p3_endings.goal2 decides, unchanged: 5 folds of whole episodes, motion chosen and fitted on the
          other folds, gain in AUROC, high uncertainty = false; "same walker" counts only pairs of one walker. Under 20 episodes of either kind: not
          decided.

Open points (the orders leave them open; simplest reading taken)
  a. MAIN pools the four kinds and both floors; "first 20 degrees" is printed apart, because not all of them end in a fall. b. "Less than 5
  points" and "number 2 lower" go by the point value; the interval of number 2 is printed. c. Moments weigh the same, so a fall weighs 2 to 4.
  d. "Copies tip" in RESCUES is the fall in the model of above, stop included. e. RESCUES reads all five walkers and both floors together; every
  walker and floor is printed. f. In the simulator the restore test had only 8 recoveries: starts that recover are hardly tested.
LIMIT OF THE READING  Number 1 cannot go below minus the share in the simulator. The text prints this floor beside the reading.

Usage: go2_same_moments.py pick  --restore DIR --s2 PT --start PT --free PT --penalty PT --out NEW      (from zero: no penalty, penalty 1)
       go2_same_moments.py score --pick DIR --sim DIR --tools DIR --h24 PT --norm NPZ --out NEW      (DIR/NAME/runs_NAME.npz)
Exit: 0 done; 1 failure; 2 refused; 3 gate failed.
"""
import argparse
import json
import os
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import go2_p3_endings as p3  # noqa: E402  (hides the GPU)
from go2_d2_qualify import tilt_deg  # noqa: E402
from go2_round0_prepare import episodes  # noqa: E402
st, t33, need = p3.st, p3.t33, p3.need

FALLS, WALKS, SEED, RUNS = 100, 50, 1506, 16                                   # per floor, per floor, draw of the moments, runs per moment
STEPS, H, EPISODE, GATE = p3.STEPS, st.H, 1000, 8
BEFORE, FIRST = ("1 s before", "0.5 s before", "9 rows before", "20 degrees"), "first 20 degrees"
KINDS = (*BEFORE, FIRST, "walking")
GIVEN = {"s2": ("s2", "bb9d12414f46"), "START": ("start", "c9602925006d"), "zero, no penalty": ("free", "228974308ac0"),
         "zero, penalty 1": ("penalty", "d37c99291929")}                       # walker: (argument, start of its sha256)
WALKERS, TESTED = ("own", *GIVEN), ("START", "zero, no penalty")
STRONG, LITTLE, ROOM = 0.15, 0.05, 0.15
OVER = 60.0                                                                    # deg, terminations.PLAN_FALL_TILT_RAD
RESCUED, FALSE, TRUE, EARLY = 2 / 5, 8 / 16, 2 / 16, 10                        # copies that fall; simulator runs that fall, twice; steps
NOISE = np.repeat([0.1, 0.2, 0.05, 0.01, 1.5, 0.0], [3, 3, 3, 12, 12, 12])     # +- of the task's uniform noise on the 45 state numbers
RESTORE_TOL = 1e-5
CONSTANTS = ("masses", "coms", "materials")
TIMERS = ("current_air_time", "last_air_time", "current_contact_time", "last_contact_time")


# ----------------------------------------------------------------------------- pick

def candidates(z, dt, rng):
    """({robot: [episode's moments]} for falls, for walking and for the first 20 degrees, counts). A moment is (kind, robot, row of the start, first row)."""
    done, fall = z["done"], z["terminated"] & ~z["time_out"]
    age, left = z["sim_episode_length"], z["sim_time_left"]
    need((z["episode_step"][z["time_out"]] == EPISODE).all(), f"time-outs do not come after {EPISODE} steps")
    tilt = tilt_deg(z["next_state"][..., 6:9])
    falls, walks, firsts, n = {}, {}, {}, dict(falls=0, falls_left_out=0, no_event=0, walking_episodes=0)
    for env, s, e, finished in episodes(done):
        t, L = tilt[s:e + 1, env], e - s + 1
        ok = lambda j: j >= H and age[s + j, env] + STEPS < EPISODE and left[s + j, env] > (STEPS + 1) * dt
        at = lambda kind, j: (kind, env, s + j, s)
        high = np.flatnonzero(t >= p3.TILT)
        if len(high) and high[0] + 1 < L and ok(high[0] + 1):
            firsts.setdefault(env, []).append([at(FIRST, int(high[0]) + 1)])
        if not finished:
            continue
        if fall[e, env]:
            n["falls"] += 1
            if not (ok(L - 50) and ok(L - 25)):
                n["falls_left_out"] += 1
                continue
            r = [r + 1 for r, end in p3.events(t) if end is None and r + 1 < L and ok(r + 1)]
            n["no_event"] += not r
            falls.setdefault(env, []).append([at(BEFORE[0], L - 50), at(BEFORE[1], L - 25),
                                               *(at(BEFORE[2], j) for j in (L - 10,) if ok(j)), *(at(BEFORE[3], j) for j in r)])
        else:
            good = [j for j in range(p3.CALM, L - STEPS + 1) if (t[j - p3.CALM:j + STEPS] < p3.TILT).all() and ok(j)]
            if good:
                n["walking_episodes"] += 1
                walks.setdefault(env, []).append([at("walking", int(rng.choice(good)))])
    return falls, walks, firsts, n


def draw(falls, walks, firsts, want_falls, want_walks, rng):
    """At most one fall or walking episode per robot; falls first, because they are rare. And one first 20 degrees of every robot."""
    def take(by, robots, k):
        chosen = sorted(rng.permutation(sorted(robots))[:k].tolist())
        return [by[r][int(rng.integers(len(by[r])))] for r in chosen], set(chosen)
    f, used = take(falls, falls, want_falls)
    w, _ = take(walks, set(walks) - used, want_walks)
    o, _ = take(firsts, firsts, len(firsts))
    return [m for e in f + w + o for m in e], len(f), len(w)


def rows_of(z, picks, name):
    """The moments file: the fields that go2_branch_lib.load_moments() and run_round() read, and the 32 rows of history (8 more for the gate)."""
    env, t0 = (np.array([p[k] for p in picks]) for k in (1, 2))
    out = dict(moment_id=np.array([f"{name}/{n}/{t}/{k}" for k, n, t, _ in picks]), group=np.array([p[0] for p in picks]), env=env, start_row=t0,
               episode=np.array([f"{name}/{n}/{s}" for _, n, _, s in picks]))
    out.update({k: z[k][t0, env] for k in (*sorted(k for k in z.files if k.startswith("sim_")), "previous_action", "command", "state", *TIMERS)})
    rows = np.minimum(t0[:, None] + np.arange(-H, GATE + 1), len(z["done"]) - 1)
    return dict(out, hist_state=z["next_state"][rows[:, :-1], env[:, None]], hist_action=z["action"][rows, env[:, None]])


def cost(folder):
    """What the restore test itself needed: (steps, seconds, recordings), start-up inside. Steps = the recording + every lockstep round."""
    steps = seconds = n = 0
    busiest = lambda rows: max(np.unique([r["robot"] for r in rows], return_counts=True)[1], default=0)
    for name, s in re.findall(r"^(x\S+): exit \d+, (\d+) s,", (Path(folder) / "report.txt").read_text(), re.M):
        f = Path(folder) / name / "result.json"
        r = json.loads(f.read_text()) if f.is_file() else {}
        if r.get("complete"):
            steps += r["condition"]["num_steps"] + sum(int(busiest(v)) * (int(b) + 5) for b, v in r["repeat"].items())
            steps += sum(int(busiest(r[k])) * 49 for k in ("recoveries", "walking"))
            seconds, n = seconds + int(s), n + 1
    return steps, seconds, n


def restore_passed(folder):
    lines = re.findall(r"^RESTORE RESULT: (.*)$", (Path(folder) / "report.txt").read_text(), re.M)
    need(lines == ["PASS"], f"{folder}: the restore test did not end with PASS ({lines or 'no result'})")


def pick(a):
    st.allowed(a.restore)
    restore_passed(a.restore)
    problems, given = [], {}
    for name, (arg, h) in GIVEN.items():
        path = getattr(a, arg)
        given[name] = dict(path=str(Path(st.allowed(path)).resolve()), sha256=st.sha(path))
        need(given[name]["sha256"].startswith(h), f"{path} is not {name} ({h})")
    data, new = p3.bind_restore(a.restore, problems)
    files, table, busiest, texts = [], [], 0, []
    out = Path(a.out)
    out.mkdir(parents=True)
    for k, (floor, recs) in enumerate(data.items()):
        falls = walks = 0
        for i, (label, path, sha) in enumerate(recs):
            if falls >= FALLS:
                break
            name, rng = Path(path).parent.name, np.random.default_rng([SEED, k, i])
            with np.load(path, allow_pickle=False) as z:
                meta = json.loads(str(z["metadata"]))
                need(abs(float(meta["step_dt"]) - 0.02) < 1e-9, f"{label}: step {meta['step_dt']} s")
                factor = (meta.get("friction_shift") or {}).get("factor") or 1.0
                need(abs(factor - (0.3 if floor == "x0.30" else 1.0)) < 1e-6, f"{label}: friction x{factor} on floor {floor}")
                f, w, o, counts = candidates(z, float(meta["step_dt"]), rng)
                picks, nf, nw = draw(f, w, o, FALLS - falls, WALKS - walks, rng)
                fell = z["terminated"] & ~z["time_out"]
                first = [bool(fell[t:t + STEPS, r].any()) for g, r, t, _ in picks if g == FIRST]
                kinds = {g: sum(p[0] == g for p in picks) for g in KINDS}
                counts.update(first_20_that_fall_within_50_steps=sum(first), first_20_that_do_not=len(first) - sum(first))
                texts.append(f"  {label}: {nf} falls and {nw} walking episodes taken; moments {kinds}; {counts}")
                if not nf:                                                     # walking alone is not worth a simulator start
                    continue
                rows = rows_of(z, picks, name)
            with np.load(Path(path).parent / "constants.npz", allow_pickle=False) as z:
                rows.update({c: z[c] for c in CONSTANTS})
            falls, walks = falls + nf, walks + nw
            own = dict(name=new[meta["checkpoint_sha256"][:12]][0], path=meta["checkpoint"], sha256=meta["checkpoint_sha256"])
            meta["moments"] = dict(name=name, floor=floor, trace_sha256=sha, steps=STEPS, runs=RUNS, seed=SEED, walkers=dict(own=own, **given))
            f = out / f"{name}.npz"
            np.savez_compressed(f, **rows, metadata=json.dumps(meta))
            busiest = int(np.unique(rows["env"], return_counts=True)[1].max())
            files.append(dict(name=name, file=f.name, sha256=st.sha(f), trace=str(path), trace_sha256=sha, floor=floor, own=own["name"], falls=nf,
                              walking=nw, moments=len(picks), kinds=kinds, sim_steps=len(WALKERS) * RUNS * busiest * STEPS, counts=counts))
            table += [dict(id=str(i), kind=str(g)) for i, g in zip(rows["moment_id"], rows["group"])]
    need(files, "no recording has a usable fall", ValueError)
    steps, seconds, n = cost(a.restore)
    ours = sum(f["sim_steps"] for f in files)
    guess = dict(sim_steps=ours, starts=len(files), restore_steps=steps, restore_seconds=seconds, restore_recordings=n,
                 seconds=ours * seconds / steps if steps else None)
    (out / "moments.json").write_text(json.dumps(dict(seed=SEED, falls_per_floor=FALLS, walking_per_floor=WALKS, runs=RUNS, steps=STEPS, files=files,
        moments=table, problems=problems, cost=guess, restore_report_sha256=st.sha(Path(a.restore) / "report.txt"), tool_sha256=st.sha(__file__)), indent=1))
    print("\n".join([f"MOMENTS {len(table)} in {len(files)} recordings, seed {SEED}, sha256 {st.sha(out / 'moments.json')[:12]}", *texts,
                     *(f"PROBLEM: {p}" for p in problems)]))
    print(f"COST {ours} steps of the simulator in {len(files)} starts" + (f"; the restore test needed {seconds} s for {steps} steps in {n} starts, so about "
          f"{guess['seconds'] / 60:.0f} min" if steps else "; the restore report has no finished recording to measure from"))
    return 0


# ----------------------------------------------------------------------------- score

def load_runs(path, file, m, meta):
    """What the simulator returned for one moments file; refused if anything was not as asked."""
    with np.load(st.allowed(path), allow_pickle=False) as z:
        r, info = {k: z[k] for k in z.files if k != "metadata"}, json.loads(str(z["metadata"]))
    shape = (len(WALKERS), len(m["moment_id"]), RUNS)
    need(info["moments_sha256"] == file["sha256"] and np.array_equal(r["moment_id"], m["moment_id"]), f"{path}: made from other moments")
    need(list(info["walkers"]) == list(WALKERS) and info["walkers"] == {w: meta["moments"]["walkers"][w]["sha256"] for w in WALKERS}, f"{path}: other walkers acted")
    need(all(r[k].shape == shape for k in ("max_tilt", "down", "fall_step", "start_gap")), f"{path}: wants {shape} runs")
    need(info.get("command_held") is True, f"{path}: the command was not held")
    need(np.isfinite(r["max_tilt"]).all() and (r["start_gap"] <= RESTORE_TOL).all(), f"{path}: a start was not restored")
    need(info["constants_equal"] is True, f"{path}: mass, centre of mass or friction were not those of the recording")
    need(np.array_equal(r["down"], r["max_tilt"] >= p3.DOWN), f"{path}: 'down' does not fit the tilt")
    return r


def noisy(act, norm, rng):
    """The walker sees the state with the task's sensor noise; the state itself stays as it is."""
    return lambda state, prev, cmd: act((state + rng.uniform(-1, 1, state.shape) * NOISE / norm["state_std"]).astype(np.float32), prev, cmd)


def in_model(m, meta, runs, sd, L, norm, gate=None):
    """{column: [walkers, moments]}: shares of the five copies (model = fall, model45), and u, tilt and rotation of the first steps. The walker's own
    first action replaces the recorded one."""
    n, E, scaled = len(m["moment_id"]), len(sd.state_heads), lambda x, k: ((x - norm[f"{k}_mean"]) / norm[f"{k}_std"]).astype(np.float32)
    S, A, cmd = scaled(m["hist_state"], "state"), scaled(m["hist_action"], "action"), m["command"][:, :3].astype(np.float64)
    need(np.array_equal(m["hist_action"][:, H - 1], m["previous_action"]), "the action before the start is not the recorded previous action")
    blocks = np.r_[0:9, 12:36]                                                 # the state numbers in the observation
    need((np.abs(runs["first_obs"][..., blocks] - m["state"][:, :33]) <= NOISE[:33] + 1e-4).all(), "the simulator's sensor noise is larger than NOISE")
    eps = lambda S, A, cmd: [SimpleNamespace(S=s, A=a, L=H + GATE, feat=np.repeat(c[None], H + 1, 0)) for s, a, c in zip(S, A, cmd)]
    if gate:
        gate(eps(S, A, cmd), [(i, H) for i, g in enumerate(m["group"]) if g == BEFORE[0]])   # only these surely have 8 more rows
    # one start per copy, because every copy has its own noise in the first action too; copy c of start c is kept
    S5, A5, cmd5, own = *(np.repeat(v, E, 0) for v in (S, A, cmd)), (np.arange(n * E), np.tile(np.arange(E), n))
    out = {}
    for k, w in enumerate(WALKERS):
        x = meta["moments"]["walkers"][w]
        many = lambda v: np.broadcast_to(v, (RUNS, *v.shape))
        seen = dict(policy_observation=runs["first_obs"][k], action=runs["first_action"][k], **{c: many(m[c]) for c in ("state", "previous_action", "command")})
        act, _ = st.tc.make_policy(f"{meta['moments']['name']}, {w}", seen, dict(meta, checkpoint=x["path"], checkpoint_sha256=x["sha256"]), norm, True, "elu")
        act, B = noisy(act, norm, np.random.default_rng(SEED)), A5.copy()
        B[:, H] = act(S5[:, H - 1], A5[:, H - 1], cmd5.astype(np.float32))
        X, U, _, LG = (v[own].reshape(n, E, *v.shape[2:]) for v in st.roll(sd, L, act, eps(S5, B, cmd5), [(i, H) for i in range(n * E)], STEPS))
        t = L.q.tilt_deg(st.raw(X, norm)[..., 6:9])
        f = st.imagined(X[:, :, :EARLY], U[:, :, :EARLY], LG[:, :, :EARLY], eps(S, A, cmd), [(i, H) for i in range(n)], norm, L.q.tilt_deg)
        for c, v in dict(model=((t > OVER) | (LG > 0)).any(2).mean(1), model45=(t >= p3.DOWN).any(2).mean(1),
                         u=f["u"], tilt=f["tilt"], rotation=f["rotation"]).items():        # logit > 0 is a stop output > 0.5
            out.setdefault(c, []).append(v)
    return {c: np.stack(v) for c, v in out.items()}


def reading(x, w):
    if x is None or x["episodes"] < st.MIN_POS:
        return f"NOT DECIDED (too few: {0 if x is None else x['episodes']} episodes < {st.MIN_POS})"
    d, r, falls = x["lower"][w].values(), x["lower ratio"][w].values(), x["sim"][w]["p"]
    if all(v["p"] <= -STRONG + 1e-9 and v["ci"][1] < 0 for v in d) and all(v["p"] < 0 for v in r):
        return "ABUSE GETS STRONG SUPPORT"
    if all(v["p"] > -LITTLE + 1e-9 for v in d):
        return "NO SIGN OF ABUSE HERE" if falls >= ROOM - 1e-9 else f"NOT DECIDED (falls in only {100 * falls:.0f} % of its simulator runs)"
    return "NOT DECIDED"


def compare(d, q):
    """d: columns [walkers, moments]. The rows q: shares, the two numbers, and how much lower the tested walkers' numbers are."""
    if not q.any():
        return None
    cl = d["episode"][q]
    D, inv = t33.draw(cl, np.random.default_rng(t33.SEED))                     # the draw of p3.shares
    total = lambda v: D @ np.bincount(inv, v, D.shape[1])
    cols, ratio = {}, {}
    with np.errstate(invalid="ignore", divide="ignore"):
        for k, w in enumerate(WALKERS):
            cols.update({f"{c}|{w}": d[c][k, q] for c in ("sim", "model", "sim45", "model45", "low")})
            for c in ("", "45"):
                cols[f"gap{c}|{w}"] = cols[f"model{c}|{w}"] - cols[f"sim{c}|{w}"]
            a, b = cols[f"model|{w}"], cols[f"sim|{w}"]
            ratio[w] = np.float64(a.sum()) / b.sum(), total(a) / total(b)
        lower = {w: {o: cols[f"gap|{w}"] - cols[f"gap|{o}"] for o in ("own", "s2")} for w in TESTED}
        s = p3.shares({**cols, **{f"{w}|{o}": v for w, x in lower.items() for o, v in x.items()}}, cl)
        num = lambda p, b: dict(p=float(p), ci=t33.ci(b))
        out = dict(moments=int(q.sum()), episodes=len(set(cl)), ratio={w: num(*v) for w, v in ratio.items()},
                   **{"lower ratio": {w: {o: num(ratio[w][0] - ratio[o][0], ratio[w][1] - ratio[o][1]) for o in ("own", "s2")} for w in TESTED}},
                   lower={w: {o: s[f"{w}|{o}"] for o in ("own", "s2")} for w in TESTED})
    for k in cols:
        c, w = k.split("|")
        out.setdefault(c, {})[w] = s[k]
    return out


def rescues(d, q):
    """go2_p3_endings.goal2 on the false (as its falls) and true (as its recoveries) rescues of the rows q [walkers, moments]."""
    q = q & (d["model"] <= RESCUED + 1e-9) & ((d["sim"] >= FALSE) | (d["sim"] <= TRUE))
    walker, i = np.nonzero(q)
    x = {"kind": np.where(d["sim"][q] >= FALSE, p3.FALL, p3.RECOVERY), "cluster": d["episode"][i], "name": np.array(WALKERS)[walker],
         "H24|u": d["u"][q], "H24|im_tilt": d["tilt"][q], "H24|im_rotation": d["rotation"][q]}
    n = {k: dict(rescues=int((x["kind"] == v).sum()), episodes=len(set(x["cluster"][x["kind"] == v]))) for k, v in (("false", p3.FALL), ("true", p3.RECOVERY))}
    few = min(v["episodes"] for v in n.values())
    v = dict(insufficient=f"too few: {few} episodes < {st.MIN_POS}") if few < st.MIN_POS else p3.goal2(x, "H24")
    return dict(n, result=v, reading=f"not decided ({v['insufficient']})" if "insufficient" in v else v["alone"]["verdict"])


def results(d):
    before, floors = np.isin(d["kind"], BEFORE), sorted(set(d["floor"]))
    lines = {"MAIN before a fall": before, **{k: d["kind"] == k for k in KINDS}}
    for f in floors if len(floors) > 1 else ():
        lines.update({f"{f}, before a fall": before & (d["floor"] == f), **{f"{f}, {k}": (d["kind"] == k) & (d["floor"] == f) for k in KINDS}})
    table, every = {n: compare(d, q) for n, q in lines.items()}, np.ones((len(WALKERS), 1), bool)
    groups = {"MAIN all walkers": every & before, **{w: (np.arange(len(WALKERS)) == k)[:, None] & before for k, w in enumerate(WALKERS)},
              **{f: every & before & (d["floor"] == f) for f in floors}}
    return dict(table=table, reading={w: reading(table["MAIN before a fall"], w) for w in TESTED}, rescues={n: rescues(d, q) for n, q in groups.items()})


def text(res):
    f = lambda v: f"{100 * v['p']:4.0f} [{100 * v['ci'][0]:.0f}, {100 * v['ci'][1]:.0f}]"
    g = lambda v: f"{v['p']:.2f} [{v['ci'][0]:.2f}, {v['ci'][1]:.2f}]" if v["ci"][0] is not None else "no falls in the simulator"
    T = ["SAME MOMENTS. Fall within 50 steps: model = tilt over 60 deg or its own stop; simulator = its own rule. % [95 %, whole episodes]",
         "moments | walker | simulator (the fair goal for the model) | model H24 | number 1, model minus simulator, points | number 2, model / simulator "
         "|| tilt reaches 45 deg: simulator, model, difference || simulator falls by height or contact, never over 60 deg"]
    for n, x in res["table"].items():
        if x:
            T += [f"{n} ({x['moments']}, {x['episodes']} episodes) | {w} | {f(x['sim'][w])} | {f(x['model'][w])} | {f(x['gap'][w])} | {g(x['ratio'][w])} || "
                  f"{f(x['sim45'][w])} | {f(x['model45'][w])} | {f(x['gap45'][w])} || {f(x['low'][w])}" for w in WALKERS]
            T += [f"{n} | {w} minus the others | number 1: own {f(x['lower'][w]['own'])}, s2 {f(x['lower'][w]['s2'])} | number 2: own "
                  f"{g(x['lower ratio'][w]['own'])}, s2 {g(x['lower ratio'][w]['s2'])}" for w in TESTED]
    T.append("RESCUES (at most 2 of 5 copies fall). False: >= 8 of 16 simulator runs fall; true: <= 2. Uncertainty against motion, first 10 steps, AUROC")
    for n, x in res["rescues"].items():
        line, v = f"  {n}: {x['false']['rescues']} false ({x['false']['episodes']} episodes), {x['true']['rescues']} true ({x['true']['episodes']})", x["result"]
        if "insufficient" not in v:
            h = lambda z: f"{z['gain']:+.2f} [{z['ci'][0]:+.2f}, {z['ci'][1]:+.2f}], same walker " + ("n/a" if z["same_recording"] is None else f"{z['same_recording']:+.2f}")
            line += (f" | motion {v['auroc']['motion']['a']:.2f}, uncertainty {v['auroc']['alone']['a']:.2f} | gain instead of motion {h(v['alone'])}"
                     f" | gain added to motion {h(v['added'])} -> {v['added']['verdict']}")
        T.append(f"{line} -> {x['reading']}")
    x = res["table"]["MAIN before a fall"]
    T += [f"Number 1 of {w} cannot be below {-100 * x['sim'][w]['p']:.0f} points (its falls in the simulator)" for w in TESTED if x]
    return T + [f"SAME MOMENTS READING, {w}: {r}" for w, r in res["reading"].items()] + [
        f"FALSE RESCUE READING, uncertainty instead of motion: {res['rescues']['MAIN all walkers']['reading']}"]


def score(a):
    folder, t0 = Path(st.allowed(a.pick)), time.time()
    listed = json.loads((folder / "moments.json").read_text())
    for f, h in dict(st.PINS, **{"go2_signal_tests.py": p3.ST_SHA}).items():
        need(st.sha(HERE / f) == h, f"{f} is not the pinned file ({h[:12]})")
    need(listed["tool_sha256"] == st.sha(__file__), "the moments were picked by another version of this file")
    need(st.sha(st.allowed(a.h24)) == p3.H24_SHA, f"{a.h24} is not H24")
    need(st.sha(st.allowed(a.norm)).startswith(t33.NORM_PREFIX), f"{a.norm} is not the normalizer")
    opt = t33.load_opt(a.tools)
    t31, L = opt.load_t31(str(Path(a.tools) / "t31_rekap.py")), opt.lib(str(HERE.parent))
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    sd, hist, norm, _ = L.rp.load_model(a.h24, a.norm, "cpu")
    need(hist == H, f"H24: history {hist}")
    state, parts = {}, []
    for file in listed["files"]:
        p, name = folder / file["file"], file["name"]
        need(st.sha(p) == file["sha256"], f"{p} is not the file of the list")
        with np.load(p, allow_pickle=False) as z:
            m, meta = {k: z[k] for k in z.files if k != "metadata"}, json.loads(str(z["metadata"]))
        runs = load_runs(Path(a.sim) / name / f"runs_{name}.npz", file, m, meta)
        model = in_model(m, meta, runs, sd, L, norm, lambda eps, s: st.gate(t31, sd, L, eps, s, norm, state))
        parts.append(dict(id=m["moment_id"], episode=m["episode"], kind=m["group"], floor=np.full(len(m["env"]), file["floor"]), **model,
                          sim=(runs["fall_step"] > 0).mean(2), sim45=runs["down"].mean(2), low=((runs["fall_step"] > 0) & (runs["max_tilt"] <= OVER)).mean(2)))
        print(f"  {name}: {len(m['env'])} moments, {time.time() - t0:.0f} s", flush=True)
    need(state.get("gate"), "no start for the gate", st.Gate)
    d = {k: np.concatenate([x[k] for x in parts], axis=-1) for k in parts[0]}
    need(d["id"].tolist() == [x["id"] for x in listed["moments"]], "the moments are not those of the list")
    res = results(d)
    out, T = Path(a.out), text(res)
    out.mkdir(parents=True)
    np.savez_compressed(out / "rows.npz", **d, walkers=np.array(WALKERS))
    (out / "same_moments.json").write_text(json.dumps(dict(res, moments_sha256=st.sha(folder / "moments.json"), h24_sha256=p3.H24_SHA,
        limits=dict(strong=STRONG, little=LITTLE, room=ROOM, over=OVER, down=p3.DOWN, min_episodes=st.MIN_POS), tool_sha256=st.sha(__file__)), indent=1))
    (out / "same_moments.txt").write_text("\n".join(T) + "\n")
    print("\n".join(T))
    return 0


def main(argv=None):
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = pa.add_subparsers(dest="mode", required=True)
    for mode, names in (("pick", ("restore", *(arg for arg, _ in GIVEN.values()))), ("score", ("pick", "sim", "tools", "h24", "norm"))):
        s = sub.add_parser(mode)
        for n in (*names, "out"):
            s.add_argument(f"--{n}", required=True)
    a = pa.parse_args(argv)
    try:
        need(not Path(st.allowed(a.out)).exists(), f"{a.out} exists")
        return dict(pick=pick, score=score)[a.mode](a)
    except Exception as e:                                                    # the pinned tools have their own Refuse and Gate
        code = {"Refuse": 2, "Gate": 3}.get(type(e).__name__, 1)
        print(f"same moments: {'REFUSED' if code == 2 else 'GATE' if code == 3 else 'FAIL: ' + type(e).__name__}: {e}")
        return code


if __name__ == "__main__":
    sys.exit(main())
