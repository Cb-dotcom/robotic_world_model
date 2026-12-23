#!/usr/bin/env python3
"""Same moments, different walkers, simulator against model (order 15.6). CPU only; writes only --out (a new folder).
Written on 23 Dec 2026, before any recording that it reads existed.

QUESTION  START rarely falls when it acts alone in the model. Is START simply the better walker, or does it use errors of the model?
          Three walkers start from the SAME saved moments: the one that made the recording, s2 and START. Each has a share of falls in the
          simulator and one in the model. A better walker falls less in both; a walker that uses the model falls less only in the model.
pick      moments from the recordings of a finished restore test (they hold the full state) -> one file per recording and moments.json
          (every moment, every file with its sha256, walkers, seed). Counts and seed are the constants below.
            1 s before    50 steps before a fall, the fall is step 50           0.5 s before  25 steps before the same fall
            20 degrees    the row after the 20 degree event of go2_p3_endings.py that ends in this fall (left out if there is none)
            walking       a row of a time-out episode with tilt < 20 deg for 50 rows on both sides
          All: 32 recorded rows before the start; no new command and no time-out in the 50 steps. A fall counts only if its first two
          moments qualify. At most ONE episode per robot and recording. Why: in the simulator every robot runs only its own moments, one after
          the other, so the cost is given by the busiest robot (3 moments x 16 runs), not by the number of moments. Hence 100 falls per floor
          cost as much as 10. Recordings are read in their order until the floor has 100 falls, because each one needs a simulator start.
sim       rsl_rl/go2_same_moments_sim.py: 3 walkers x 16 runs x 50 steps.
score     the same moments and walkers in H24 with its five copies; compares; reads.
            FALL, both sides   the tilt reaches 45 deg at some of the 50 steps. The model's stop output is ignored. Second reading, simulator only:
                               45 deg or terminated
            first action       the walker takes over at the saved state: its own first action, computed from the last recorded state, the recorded
                               previous action and the recorded command. Same in both. The 32 rows before it stay those of the recording
            check              every walker must repeat the first actions that it took in the simulator, and see the recorded previous action
            NUMBER             share in the model minus share in the simulator, per walker; mean over the moments
            MAIN               the three kinds of moments before a fall together, both floors together
READING   START's number against the recording's own walker and against s2, same moments (points = percentage points):
            ABUSE GETS STRONG SUPPORT   at least 15 points lower than BOTH, and both 95 % intervals of the difference below 0
            NO SIGN OF ABUSE HERE       less than 5 points lower than BOTH
            NOT DECIDED                 otherwise, or fewer than 20 episodes
          Intervals: 2,000 resamples of whole episodes, the same draw for all walkers (paired).

Open points (the orders leave them open; simplest reading taken)
  a. MAIN pools the three kinds and both floors; every kind and floor is printed beside it, without a reading. b. "Less than 5 points"
  must hold against both walkers, by the point value. c. Moments weigh the same, so a fall with a 20 degree moment weighs 3 and one without 2.
  d. Moments at 20 degrees come only from events that end in the fall; recoveries are not used. e. 45 deg on both sides, not termination.
  f. The model's walker sees no observation noise and keeps the command of the start; in the simulator there is noise and the heading
  controller moves the turn command a little. All three walkers have the same difference.
LIMIT OF THE READING  The number cannot go below minus the share in the simulator. If START falls in under 15 % of its simulator runs, 15 points
  lower is only possible if the others are above 0. The text prints this floor beside the reading.

Usage: go2_same_moments.py pick  --restore DIR --s2 PT --start PT --out NEW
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
BEFORE = ("1 s before", "0.5 s before", "20 degrees")
KINDS = (*BEFORE, "walking")
S2, START = "bb9d12414f46", "c9602925006d"
WALKERS = ("own", "s2", "START")
STRONG, LITTLE = 0.15, 0.05
RESTORE_TOL = 1e-5
CONSTANTS = ("masses", "coms", "materials")
TIMERS = ("current_air_time", "last_air_time", "current_contact_time", "last_contact_time")


# ----------------------------------------------------------------------------- pick

def candidates(z, dt, rng):
    """({robot: [episode's moments]} for falls, the same for walking, counts). A moment is (kind, robot, row of the start, first row)."""
    done, fall = z["done"], z["terminated"] & ~z["time_out"]
    age, left = z["sim_episode_length"], z["sim_time_left"]
    need((z["episode_step"][z["time_out"]] == EPISODE).all(), f"time-outs do not come after {EPISODE} steps")
    tilt = tilt_deg(z["next_state"][..., 6:9])
    falls, walks, n = {}, {}, dict(falls=0, falls_left_out=0, no_event=0, walking_episodes=0)
    for env, s, e, finished in episodes(done):
        if not finished:
            continue
        t, L = tilt[s:e + 1, env], e - s + 1
        ok = lambda j: j >= H and age[s + j, env] + STEPS < EPISODE and left[s + j, env] > (STEPS + 1) * dt
        at = lambda kind, j: (kind, env, s + j, s)
        if fall[e, env]:
            n["falls"] += 1
            if not (ok(L - 50) and ok(L - 25)):
                n["falls_left_out"] += 1
                continue
            r = [r + 1 for r, end in p3.events(t) if end is None and r + 1 < L and ok(r + 1)]
            n["no_event"] += not r
            falls.setdefault(env, []).append([at(BEFORE[0], L - 50), at(BEFORE[1], L - 25), *(at(BEFORE[2], j) for j in r)])
        else:
            good = [j for j in range(p3.CALM, L - STEPS + 1) if (t[j - p3.CALM:j + STEPS] < p3.TILT).all() and ok(j)]
            if good:
                n["walking_episodes"] += 1
                walks.setdefault(env, []).append([at("walking", int(rng.choice(good)))])
    return falls, walks, n


def draw(falls, walks, want_falls, want_walks, rng):
    """At most one episode per robot; falls first, because they are rare."""
    def take(by, robots, k):
        chosen = sorted(rng.permutation(sorted(robots))[:k].tolist())
        return [by[r][int(rng.integers(len(by[r])))] for r in chosen], set(chosen)
    f, used = take(falls, falls, want_falls)
    w, _ = take(walks, set(walks) - used, want_walks)
    return [m for e in f + w for m in e], len(f), len(w)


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
    for name, path, h in (("s2", a.s2, S2), ("START", a.start, START)):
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
                f, w, counts = candidates(z, float(meta["step_dt"]), rng)
                picks, nf, nw = draw(f, w, FALLS - falls, WALKS - walks, rng)
                texts.append(f"  {label}: {nf} falls and {nw} walking episodes taken; {counts}")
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
                              walking=nw, moments=len(picks), sim_steps=3 * RUNS * busiest * STEPS, counts=counts))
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
    need(np.isfinite(r["max_tilt"]).all() and (r["start_gap"] <= RESTORE_TOL).all(), f"{path}: a start was not restored")
    need(info["constants_equal"] is True, f"{path}: mass, centre of mass or friction were not those of the recording")
    need(np.array_equal(r["down"], r["max_tilt"] >= p3.DOWN), f"{path}: 'down' does not fit the tilt")
    return r


def in_model(m, meta, runs, sd, L, norm, gate=None):
    """[walkers, moments]: share of the five copies that reach 45 deg. The walker's own first action replaces the recorded one."""
    n, scaled = len(m["moment_id"]), lambda x, k: ((x - norm[f"{k}_mean"]) / norm[f"{k}_std"]).astype(np.float32)
    S, A, cmd = scaled(m["hist_state"], "state"), scaled(m["hist_action"], "action"), m["command"][:, :3].astype(np.float64)
    need(np.array_equal(m["hist_action"][:, H - 1], m["previous_action"]), "the action before the start is not the recorded previous action")
    eps = lambda A: [SimpleNamespace(S=S[i], A=A[i], L=H + GATE, feat=np.repeat(cmd[i:i + 1], H + 1, 0)) for i in range(n)]
    starts, out = [(i, H) for i in range(n)], []
    if gate:
        gate(eps(A), [s for s, g in zip(starts, m["group"]) if g == BEFORE[0]])   # only these surely have 8 more rows
    for k, w in enumerate(WALKERS):
        x = meta["moments"]["walkers"][w]
        many = lambda v: np.broadcast_to(v, (RUNS, *v.shape))
        seen = dict(policy_observation=runs["first_obs"][k], action=runs["first_action"][k], **{c: many(m[c]) for c in ("state", "previous_action", "command")})
        act, _ = st.tc.make_policy(f"{meta['moments']['name']}, {w}", seen, dict(meta, checkpoint=x["path"], checkpoint_sha256=x["sha256"]), norm, True, "elu")
        B = A.copy()
        B[:, H] = act(S[:, H - 1], A[:, H - 1], cmd.astype(np.float32))
        X, _, _, LG = st.roll(sd, L, act, eps(B), starts, STEPS)
        out.append(p3.ends(X, LG, np.full(n, STEPS), norm, L.q.tilt_deg)["tip"])
    return np.stack(out)


def reading(x):
    if x is None or x["episodes"] < st.MIN_POS:
        return f"NOT DECIDED (too few: {0 if x is None else x['episodes']} episodes < {st.MIN_POS})"
    d = [x["lower"][w] for w in ("own", "s2")]
    if all(v["p"] <= -STRONG + 1e-9 and v["ci"][1] < 0 for v in d):
        return "ABUSE GETS STRONG SUPPORT"
    return "NO SIGN OF ABUSE HERE" if all(v["p"] > -LITTLE + 1e-9 for v in d) else "NOT DECIDED"


def compare(d, q):
    """d: columns per moment, sim / either / model [walkers, moments]. The rows q: shares, numbers and START's differences."""
    if not q.any():
        return None
    cols = {}
    for k, w in enumerate(WALKERS):
        cols.update({f"sim|{w}": d["sim"][k, q], f"either|{w}": d["either"][k, q], f"model|{w}": d["model"][k, q], f"gap|{w}": (d["model"] - d["sim"])[k, q]})
    cols.update({f"lower|{w}": cols["gap|START"] - cols[f"gap|{w}"] for w in ("own", "s2")})
    s, out = p3.shares(cols, d["episode"][q]), dict(moments=int(q.sum()), episodes=len(set(d["episode"][q])))
    for k, v in s.items():
        a, w = k.split("|")
        out.setdefault(a, {})[w] = v
    return out


def results(d):
    before, floors = np.isin(d["kind"], BEFORE), sorted(set(d["floor"]))
    lines = {"MAIN before a fall": before, **{k: d["kind"] == k for k in KINDS}}
    for f in floors if len(floors) > 1 else ():
        lines.update({f"{f}, before a fall": before & (d["floor"] == f), **{f"{f}, {k}": (d["kind"] == k) & (d["floor"] == f) for k in KINDS}})
    table = {n: compare(d, q) for n, q in lines.items()}
    return dict(table=table, reading=reading(table["MAIN before a fall"]))


def text(res):
    f = lambda v: f"{100 * v['p']:4.0f} [{100 * v['ci'][0]:.0f}, {100 * v['ci'][1]:.0f}]"
    T = ["SAME MOMENTS. Fall = tilt reaches 45 deg within 50 steps. % [95 %, whole episodes]. Number = model minus simulator, in points",
         "moments | walker | simulator (the fair goal for the model) | simulator, 45 deg or terminated | model H24 | number"]
    for n, x in res["table"].items():
        if x:
            T += [f"{n} ({x['moments']}, {x['episodes']} episodes) | {w} | {f(x['sim'][w])} | {f(x['either'][w])} | {f(x['model'][w])} | {f(x['gap'][w])}" for w in WALKERS]
            T.append(f"{n} | START's number minus the others' | own {f(x['lower']['own'])} | s2 {f(x['lower']['s2'])}")
    x = res["table"]["MAIN before a fall"]
    if x:
        T.append(f"START's number cannot be below {-100 * x['sim']['START']['p']:.0f} points (its falls in the simulator)"
                 + (f"; so {100 * STRONG:.0f} points lower needs others above 0: a missing sign is weak evidence" if x["sim"]["START"]["p"] < STRONG else ""))
    return T + [f"SAME MOMENTS READING: {res['reading']}"]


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
        tips = in_model(m, meta, runs, sd, L, norm, lambda eps, s: st.gate(t31, sd, L, eps, s, norm, state))
        parts.append(dict(id=m["moment_id"], episode=m["episode"], kind=m["group"], floor=np.full(len(m["env"]), file["floor"]), model=tips,
                          sim=runs["down"].mean(2), either=(runs["down"] | (runs["fall_step"] > 0)).mean(2)))
        print(f"  {name}: {len(m['env'])} moments, {time.time() - t0:.0f} s", flush=True)
    need(state.get("gate"), "no start for the gate", st.Gate)
    d = {k: np.concatenate([x[k] for x in parts], axis=-1) for k in parts[0]}
    need(d["id"].tolist() == [x["id"] for x in listed["moments"]], "the moments are not those of the list")
    res = results(d)
    out, T = Path(a.out), text(res)
    out.mkdir(parents=True)
    np.savez_compressed(out / "rows.npz", **d, walkers=np.array(WALKERS))
    (out / "same_moments.json").write_text(json.dumps(dict(res, moments_sha256=st.sha(folder / "moments.json"), h24_sha256=p3.H24_SHA,
        limits=dict(strong=STRONG, little=LITTLE, down=p3.DOWN, min_episodes=st.MIN_POS), tool_sha256=st.sha(__file__)), indent=1))
    (out / "same_moments.txt").write_text("\n".join(T) + "\n")
    print("\n".join(T))
    return 0


def main(argv=None):
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = pa.add_subparsers(dest="mode", required=True)
    for mode, names in (("pick", ("restore", "s2", "start")), ("score", ("pick", "sim", "tools", "h24", "norm"))):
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
