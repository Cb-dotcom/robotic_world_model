#!/usr/bin/env python3
"""Sprint E4: four arms that differ ONLY in WHEN a speed command changes. Simulator-free part: arm logic, signals, dev
calibration and the match table. The simulator entry is rsl_rl/go2_live_collector.py.

ARMS  none (no change), random, motion, unsure.
DESIGN (one schedule, fixed before the run, the same for all arms)
  Commands   12 = forward {0, 0.30, 0.45, 0.60} m/s x turn {-0.4, 0, 0.4} rad/s. Robot n in its episode e has a fixed order:
             a seeded permutation of the 12. Entry 0 is the start command, entry k+1 belongs to window k. All arms of a block
             use the same seed, so the same order. A window without a change skips its entry; two commands in a row always differ.
  Hard list  (orders 17.20 C, schedule["commands"] = "hard") 12 commands with forward, sideways and turn from -1 to 1, START's
             training range: 8 on a circle of 1 m/s, 4 corners. A robot's fixed order takes each command at least 1.2 m/s (forward,
             sideways) from the one before. Here a window without a change skips NOTHING: the next change takes the next entry, or
             two commands in a row could be close. So the arms share the order, not the window of an entry. SIMULATOR ONLY: the
             list above ("gentle") is the only one that may ever go near the robot.
  Windows    6 per 20 s episode, on episode age (steps since the reset): window k opens at 50 + 150 k and has 5 checks, 10
             steps apart. At most one change per window. So two changes are always >= 110 steps (2.2 s) apart, and the first
             change needs >= 50 steps, more than the 32 rows of history the model reads.
  Trigger    at a check, a robot not yet changed in this window changes when its arm's signal is above the threshold of
             (window, check). Thresholds are quantiles of a DEVELOPMENT recording, such that every arm changes with the same
             probability at every (window, check): fire_prob (0.25) per window, spread evenly over the 5 checks. "random" is
             the same rule with a uniform random number as signal; its thresholds are exact and need no recording.
             So a signal that is only high just after the start gets a high threshold there and wins nothing.
             The signal is first ranked among development values with the SAME CURRENT COMMAND (share of values below it).
             Without this, "unsure" leaves the hard commands quickly and stays long in the easy ones: the time since the last
             change and the commands in use then differ between the arms (test_ranking_within_the_command_is_needed).
  Quota      a fixed number of changes per arm, 0.9 x the number expected from the development recording. An arm that reaches it
             changes nothing more; an arm that does not reports the shortfall. Nothing is filled up at the end. If more robots
             trigger in one step than are left, a fixed seeded order decides, never the score.
  Causality  a check at step t reads states up to t, actions up to t - 1 and the action the policy would take now under the
             OLD command. The line with the values is written and flushed to disk BEFORE the command changes.
WEAKNESSES
  1. Thresholds come from walks where changes happened at RANDOM moments. Changes chosen by a signal can shift the signal
     later, so counts and times are equal only approximately. The match table is the judge, not this argument.
  2. An arm that triggers faster reaches the quota earlier; its last part has no changes. The table prints that step.
  3. "Unsure" and "motion" mean high FOR THIS COMMAND, WINDOW AND CHECK, not high overall. "This command is always hard" is
     removed on purpose, because the command list must stay equal between the arms.
  4. Checks are 0.2 s apart: a shorter peak between two checks is missed.
  5. A fall cuts windows. An arm with more falls has more young robots; the table shows falls and ages.
  6. fire_prob 0.25 takes about the upper quarter of the windows: one change every 12 s on average.

OPEN POINTS (simplest reading taken)
  a. The start command is a new command: time since the last change counts from it. The first change can come 1.0 s after a
     start, later ones >= 2.2 s after a change. Starts are not counted as changes and are the same in all arms.
  b. Ranking within the present command (above) is a choice of this tool, not of the orders.
  c. Limits of the match table: counts 2 %; largest distance between the cumulative distributions of time since start and of
     time since the last change 0.10; share of changes that go to another command 0.10. With under about 400 changes per arm
     chance alone can exceed 0.10. Commands that were LEFT, and falls, are shown and not judged.
  d. The live motion and model values are logged in all four arms, so every arm does the same computing.

SIGNAL INTERFACE  signal(states [n, 32, 45], actions [n, 32, 12], command [n, 3], next_command [n, 3]) -> [n], physical units
  (numpy). states: the last 32 rows, newest last. actions: aligned as the model reads them, the last one is the action taken
  now. The same callable runs live and on a recording (offline_signal). To replace a signal, change make_signals only.
  motion  T15's cue_now (go2_t17_select.cue): max(tilt / 30 deg, |tilt rate| / 17.47 deg/s), newest state only.
  unsure  PPO's epistemic penalty: std over the 5 heads of the predicted next state (normalized), summed over 45 values,
          32 recorded rows, zero memory before them. This is u1 of go2_t33_causal_ranking.py.

COMMANDS (CPU)
  go2_live_arms.py calibrate --dev DEV.npz --num-envs 64 --num-steps 5000 --out plan.json
  go2_live_arms.py match A.npz B.npz ... [--model wm.pt --normalizer norm.npz] [--out match.json]
      Every recording needs its trigger log X.triggers.jsonl beside it.
Exit: 0 written / EQUAL; 1 NOT EQUAL; 2 refused.
"""
import argparse, json, os, sys                                                # noqa: E401
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), str(HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from pre_reset_transitions import sha256, validate_trace                      # noqa: E402

ARMS, SIGNALS = ("none", "random", "motion", "unsure"), ("motion", "unsure")
COMMANDS = np.array([(f, 0.0, w) for f in (0.0, 0.30, 0.45, 0.60) for w in (-0.4, 0.0, 0.4)], np.float32)
_C = np.sqrt(0.5)
HARD = np.array([(1, 0, 0), (_C, _C, 1), (0, 1, -1), (-_C, _C, 0), (-1, 0, 1), (-_C, -_C, -1), (0, -1, 0), (_C, -_C, 1),
                 (1, 1, -1), (-1, 1, 1), (-1, -1, 0), (1, -1, -1)], np.float32)
LISTS, JUMP = dict(gentle=COMMANDS, hard=HARD), 1.2                           # JUMP: m/s in the plane between two commands in a row, hard list
H = 32
SCHEDULE = dict(first=50, period=150, windows=6, checks=5, every=10, fire_prob=0.25, commands="gentle")
QUOTA_SHARE, MIN_EVENTS = 0.9, 3                                              # MIN_EVENTS: development values above each threshold
TILT_DEG, RATE_DEG_S = 30.0, 17.47                                            # go2_t17_select (T15)
FORBIDDEN = ("anymal", "t15", "holdout", "sealed")
TOL = dict(count=0.02, age=0.10, since=0.10, commands=0.10, replay=1e-3)


class Refuse(Exception):
    pass


def need(ok, text):
    if not ok:
        raise Refuse(text)


def allowed(path):
    need(not any(w in s.lower() for w in FORBIDDEN for s in (str(path), str(Path(path).resolve()))), f"sealed path refused: {path}")
    return Path(path)


def log_path(trace):
    return Path(trace).with_suffix(".triggers.jsonl")


# ----------------------------------------------------------------------------- signals

def motion(states, actions=None, command=None, next_command=None):
    g, w = np.asarray(states, np.float64)[:, -1, 6:9], np.asarray(states, np.float64)[:, -1, 3:6]
    tilt = lambda v: np.degrees(np.arctan2(np.linalg.norm(v[:, :2], axis=1), -v[:, 2]))
    rate = (tilt(g + 1e-3 * np.cross(g, w)) - tilt(g)) / 1e-3
    return np.maximum(tilt(g) / TILT_DEG, np.abs(rate) / RATE_DEG_S)


def make_unsure(model, normalizer, device="cpu"):
    import torch
    from go2_c0_check import ppo_spread
    from go2_g0_replay import all_heads, load_model
    sd, h, norm, _ = load_model(str(model), str(normalizer), device)
    need(h == H, f"{model}: history {h}, expected {H}")

    def unsure(states, actions, command=None, next_command=None):
        x = lambda v, k: torch.from_numpy(((v - norm[f"{k}_mean"]) / norm[f"{k}_std"]).astype(np.float32)).to(device)
        out = []
        with torch.no_grad():
            for b in range(0, len(states), 2048):
                sd.reset()
                out.append(ppo_spread(all_heads(sd, x(states[b:b + 2048], "state"), x(actions[b:b + 2048], "action"))[0]).cpu().numpy())
        sd.reset()
        return np.concatenate(out).astype(np.float64)
    return unsure


def make_signals(model=None, normalizer=None, device="cpu"):
    """The one place where a signal is chosen or replaced."""
    return dict(motion=motion, **(dict(unsure=make_unsure(model, normalizer, device)) if model else {}))


def offline_signal(trace, signal, rows, last_action=None, next_command=None):
    """The live value at rows [(t, env)]: decision before row t, inputs = 32 rows before t of the same episode."""
    t, n = np.asarray(rows, int).reshape(-1, 2).T
    need((t >= H).all() and not any(trace["done"][a - H:a, b].any() for a, b in zip(t, n)), "a row has fewer than 32 rows of history")
    S = np.stack([trace["next_state"][a - H:a, b] for a, b in zip(t, n)])
    A = np.stack([trace["action"][a - H + 1:a + 1, b] for a, b in zip(t, n)])
    if last_action is not None:                                               # changed rows: the recorded action follows the NEW command
        A[:, -1] = last_action
    old = trace["command"][t - 1, n, :3]
    return signal(S, A, old, old if next_command is None else next_command)


# ----------------------------------------------------------------------------- schedule and arm logic

def hazard(s):
    """Chance to change at check m, given no change yet in this window: every check gets fire_prob / checks overall."""
    p = s["fire_prob"] / s["checks"]
    return p / (1.0 - p * np.arange(s["checks"]))


def check_schedule(s):
    wait = s["period"] - (s["checks"] - 1) * s["every"]
    need(s["first"] >= H and wait > 0 and 0 < s["fire_prob"] < 1 and s["windows"] < len(COMMANDS) and name_of(s) in LISTS, f"bad schedule {s}")
    return wait


def name_of(s):
    return s.get("commands", "gentle")                                        # plans written before the hard list have no name


def order(seed, env, episode, windows, commands="gentle"):
    g, C = np.random.default_rng([seed, env, episode]), LISTS[commands]
    if commands == "gentle":
        return g.permutation(len(C))[:windows + 1]
    out = [int(g.integers(len(C)))]
    while len(out) <= windows:
        out.append(int(g.choice(np.flatnonzero(np.linalg.norm(C[:, :2] - C[out[-1], :2], axis=1) >= JUMP))))
    return np.array(out)


def rank_in(ref, value, cmd):
    """Share of the development values of the same command that are below the value; ref: 12 sorted lists."""
    return np.array([np.searchsorted(ref[c], v, side="right") / len(ref[c]) for v, c in zip(value, cmd)])


class Collector:
    """observe() after every step, then decide(); `command` [N, 3] is what the robots must follow now. `save(dict)` must have
    stored the line when it returns: the command changes only after it."""

    def __init__(self, arm, plan, seed, num_envs, signals, save):
        need(arm in ARMS, f"unknown arm {arm}")
        s = self.s = plan["schedule"]
        self.wait = check_schedule(s)
        if arm in SIGNALS:
            need(arm in signals and arm in (plan.get("thresholds") or {}) and plan.get("quota"), f"arm {arm} needs its signal and a calibrated plan")
            self.ref, self.thr = plan["ranks"][arm], np.array(plan["thresholds"][arm], float)
        else:
            self.ref, self.thr = None, np.tile(1.0 - hazard(s), (s["windows"], 1)) if arm == "random" else np.full((s["windows"], s["checks"]), np.inf)
        self.arm, self.seed, self.N, self.signals, self.save = arm, seed, num_envs, signals, save
        self.quota, self.made, self.reached, self.t = plan.get("quota"), 0, None, 0
        self.rng = np.random.default_rng([seed, 1_000_003])
        self.priority = np.random.default_rng([seed, 1_000_004]).permutation(num_envs)
        self.S, self.A = np.zeros((num_envs, H, 45), np.float32), np.zeros((num_envs, H, 12), np.float32)
        self.age, self.episode = np.zeros(num_envs, int), np.zeros(num_envs, int)
        self.changed, self.since = np.full(num_envs, -1), np.zeros(num_envs, int)     # last window with a change; steps on this command
        self.list, self.used = LISTS[name_of(s)], np.zeros(num_envs, int)     # used: changes in this episode
        self.orders = np.stack([order(seed, n, 0, s["windows"], name_of(s)) for n in range(num_envs)])
        self.cmd = self.orders[:, 0].copy()

    @property
    def command(self):
        return self.list[self.cmd]

    def observe(self, state, action, done):
        """The state after the step (reset robots: ignored), the action that was applied, and the reset flags."""
        state, action, done = np.asarray(state), np.asarray(action), np.asarray(done).astype(bool)
        self.t += 1
        self.S[:, :-1], self.A[:, :-1] = self.S[:, 1:].copy(), self.A[:, 1:].copy()
        self.S[:, -1], self.A[:, -1] = state, action
        self.age += 1
        self.since += 1
        for n in np.flatnonzero(done):
            self.episode[n] += 1
            self.orders[n] = order(self.seed, n, self.episode[n], self.s["windows"], name_of(self.s))
            self.cmd[n], self.age[n], self.since[n], self.changed[n], self.used[n] = self.orders[n, 0], 0, 0, -1, 0

    def due(self):
        """[(env, window, check)] of the robots at a check that have not changed in this window."""
        s, a = self.s, self.age - self.s["first"]
        k, r = np.divmod(a, s["period"])
        ok = (a >= 0) & (k < s["windows"]) & (r % s["every"] == 0) & (r // s["every"] < s["checks"]) & (self.changed < k)
        n = np.flatnonzero(ok)
        return n, k[n], r[n] // s["every"]

    def decide(self, action):
        """action [N, 12]: what the policy would do now under the present command. Returns the robots whose command changed."""
        draw = self.rng.random(self.N)                                        # drawn every step, so it never depends on the walk
        n, k, m = self.due()
        if not len(n):
            return n
        entry = k + 1 if name_of(self.s) == "gentle" else self.used[n] + 1
        old, new = self.cmd[n], self.orders[n, entry]
        xa = np.concatenate([self.A[n, 1:], np.asarray(action, np.float32)[n, None]], 1)
        val = {q: np.asarray(f(self.S[n], xa, self.list[old], self.list[new]), float) for q, f in self.signals.items()}
        need(all(v.shape == n.shape and np.isfinite(v).all() for v in val.values()), "a signal is not finite")
        score = draw[n] if self.ref is None else rank_in(self.ref, val[self.arm], old)
        thr = self.thr[k, m]
        fire = score > thr
        left = len(n) if self.quota is None else self.quota - self.made
        if fire.sum() > left:
            hit = np.flatnonzero(fire)
            fire[hit[np.argsort(self.priority[n[hit]])][left:]] = False
        rnd = lambda v: [float(x) for x in v]
        self.save(dict(t=self.t, utc=datetime.now(timezone.utc).isoformat(), env=n.tolist(), episode=self.episode[n].tolist(),
                       age=self.age[n].tolist(), since=self.since[n].tolist(), window=k.tolist(), check=m.tolist(), old=old.tolist(),
                       next=new.tolist(), entry=entry.tolist(), random=rnd(draw[n]), **{q: rnd(v) for q, v in val.items()}, score=rnd(score),
                       threshold=[None if np.isinf(x) else float(x) for x in thr], fired=fire.tolist(),
                       action=np.asarray(action, np.float32)[n[fire]].tolist()))
        f = n[fire]
        need((self.since[f] >= np.where(self.changed[f] < 0, self.s["first"], self.wait)).all(), "waiting time broken")
        self.cmd[f], self.changed[f], self.since[f] = new[fire], k[fire], 0
        self.used[f] += 1
        self.made += len(f)
        if self.quota is not None and self.made >= self.quota and self.reached is None:
            self.reached = self.t
        return f

    def end(self):
        return dict(end=True, steps=self.t, changes=self.made, quota=self.quota, reached_at_step=self.reached,
                    shortfall=0 if self.quota is None or self.arm == "none" else self.quota - self.made)


# ----------------------------------------------------------------------------- logs

def writer(path, header):
    """Append-only log; every line is on disk when save() returns."""
    f = Path(path).open("x")

    def save(line):
        f.write(json.dumps(line, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    save(dict(header=True, **header))
    return save


def read_log(path):
    """(header, end line, checks as arrays, pre-change actions of the changes in the same order)."""
    lines = [json.loads(x) for x in allowed(path).read_text().splitlines()]
    need(lines and lines[0].get("header") and lines[-1].get("end"), f"{path}: no header or no end line, the run did not finish")
    body = lines[1:-1]
    keys = [k for k in (body[0] if body else {}) if k not in ("t", "utc", "action")]
    c = {k: np.array([v if v is not None else np.inf for x in body for v in x[k]]) for k in keys}
    c["t"] = np.array([x["t"] for x in body for _ in x["env"]], int)
    return lines[0], lines[-1], c, np.array([a for x in body for a in x["action"]], np.float32).reshape(-1, 12)


# ----------------------------------------------------------------------------- development calibration

def calibrate(header, end, c, num_envs, num_steps):
    """Plan for the scored arms from ONE development run of the arm "random" without a quota."""
    need(header["arm"] == "random" and end["quota"] is None, "the development run must be the arm random without a plan")
    s = header["plan"]["schedule"]
    check_schedule(s)
    h, ranks, thresholds = hazard(s), {}, {}
    K, M = s["windows"], s["checks"]
    win = np.unique(np.stack([c["env"], c["episode"], c["window"]], 1), axis=0, return_inverse=True)[1].reshape(-1)
    for q in SIGNALS:
        need(q in c, f"the development log has no signal {q}")
        ref = [np.sort(c[q][c["old"] == i]) for i in range(len(COMMANDS))]
        need(min(map(len, ref)) >= 100, "fewer than 100 development checks for a command: record more")
        r, thr = rank_in(ref, c[q], c["old"]), np.empty((K, M))
        hit = np.zeros(win.max() + 1, bool)                                   # windows where this arm would already have changed
        for k in range(K):
            for m in range(M):
                at = np.flatnonzero((c["window"] == k) & (c["check"] == m) & ~hit[win])
                need(len(at) * h[m] >= MIN_EVENTS, f"window {k} check {m}: only {len(at)} development values: record more")
                thr[k, m] = np.quantile(r[at], 1.0 - h[m])
                hit[win[at[r[at] > thr[k, m]]]] = True
        ranks[q], thresholds[q] = [x.tolist() for x in ref], thr.tolist()
    quota = int(QUOTA_SHARE * end["changes"] / (header["num_envs"] * end["steps"]) * num_envs * num_steps)
    need(quota >= 1, "the quota is zero")
    return dict(schedule=s, quota=quota, num_envs=num_envs, num_steps=num_steps, ranks=ranks, thresholds=thresholds,
                development={k: header[k] for k in ("seed", "policy_sha256", "model_sha256", "normalizer_sha256", "condition")})


def plan_problems(plan, header):
    """A calibrated plan fits only the same policy, model, normalizer and condition, the planned size, and a NEW seed."""
    d = plan["development"]
    p = [f"{k} differs from the development recording" for k in ("policy_sha256", "model_sha256", "normalizer_sha256", "condition") if d[k] != header[k]]
    p += [f"{k} {header[k]}, planned {plan[k]}" for k in ("num_envs", "num_steps") if header[k] != plan[k]]
    return p + (["the seed is the development seed"] if d["seed"] == header["seed"] else [])


# ----------------------------------------------------------------------------- match table

def cdf_gap(a, b):
    """Largest distance between two cumulative distributions (0 = equal, 1 = no overlap)."""
    if not len(a) or not len(b):
        return 1.0
    x = np.union1d(a, b)
    cdf = lambda v: np.searchsorted(np.sort(v), x, side="right") / len(v)
    return float(np.abs(cdf(a) - cdf(b)).max())


def match(runs):
    """runs [(header, end, checks)] -> (rows, problems). The three active arms are compared in pairs; "none" must have no change."""
    problems, rows, act = [], {}, {}
    arms = [h["arm"] for h, _, _ in runs]
    need(len(set(arms)) == len(arms), f"one recording per arm, got {arms}")
    problems += [f"arm {a} is missing" for a in ARMS if a not in arms]
    for k in ("seed", "plan_sha256", "policy_sha256", "model_sha256", "normalizer_sha256", "condition", "num_envs", "num_steps"):
        if any(h[k] != runs[0][0][k] for h, _, _ in runs):
            problems.append(f"{k} differs between the arms")
    for h, e, c in runs:
        f = c["fired"].astype(bool)
        use = np.bincount(c["next"][f].astype(int), minlength=len(COMMANDS))
        r = rows[h["arm"]] = dict(changes=int(f.sum()), quota=e["quota"], shortfall=e["shortfall"], reached_at_step=e["reached_at_step"],
                                  age_mean_s=float(c["age"][f].mean() * 0.02) if f.any() else None,
                                  since_mean_s=float(c["since"][f].mean() * 0.02) if f.any() else None,
                                  since_min_s=float(c["since"][f].min() * 0.02) if f.any() else None,
                                  per_window=np.bincount(c["window"][f].astype(int), minlength=h["plan"]["schedule"]["windows"]).tolist(),
                                  new_command_use=use.tolist(),
                                  old_command_use=np.bincount(c["old"][f].astype(int), minlength=len(COMMANDS)).tolist())
        if r["changes"] != e["changes"]:
            problems.append(f"{h['arm']}: the log holds {r['changes']} changes, the end line {e['changes']}")
        s, (n, ep, k) = h["plan"]["schedule"], (c[q][f].astype(int) for q in ("env", "episode", "window"))
        if name_of(s) == "gentle":
            entry = k + 1
        else:                                                                 # the log is in the order of time: 1, 2, ... in each episode
            seen, entry = {}, []
            for key in zip(n, ep):
                seen[key] = seen.get(key, 0) + 1
                entry.append(seen[key])
        seq = [order(h["seed"], a, b, s["windows"], name_of(s))[e] for a, b, e in zip(n, ep, entry)]
        if (np.array(seq, int) != c["next"][f]).any():
            problems.append(f"{h['arm']}: a command is not the one of the fixed order")
        if (c["since"][f] < np.where(c["since"][f] == c["age"][f], s["first"], check_schedule(s))).any():
            problems.append(f"{h['arm']}: a waiting time is too short")
        if e["shortfall"]:
            problems.append(f"{h['arm']}: SHORTFALL {e['shortfall']} of {e['quota']} changes")
        if h["arm"] == "none":
            if f.any():
                problems.append("none: the arm changed a command")
        else:
            act[h["arm"]] = dict(n=r["changes"], age=c["age"][f], since=c["since"][f], use=use / max(use.sum(), 1),
                                 old=np.array(r["old_command_use"]) / max(use.sum(), 1))
    gaps, names = {}, list(act)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            x, y = act[a], act[b]
            g = gaps[f"{a} vs {b}"] = dict(count=abs(x["n"] - y["n"]) / max(x["n"], y["n"], 1), age=cdf_gap(x["age"], y["age"]),
                                           since=cdf_gap(x["since"], y["since"]), commands=float(np.abs(x["use"] - y["use"]).sum() / 2),
                                           old_commands=float(np.abs(x["old"] - y["old"]).sum() / 2))
            for k in ("count", "age", "since", "commands"):
                if g[k] > TOL[k]:
                    problems.append(f"{a} vs {b}: {k} gap {g[k]:.3f} > {TOL[k]}")
    return dict(rows=rows, gaps=gaps, commands=name_of(runs[0][0]["plan"]["schedule"]), **shared(runs)), problems


def shared(runs):
    """Two numbers beside the table, not judged (orders 11.4). rank: mean rank of each signal at the changes of an arm, among the checks of
    the arm random with the same present command (0.5 = nothing special). overlap: share of an arm's changed windows (robot, episode,
    window) that the other arm changed too, and the share expected if the other arm had chosen its windows by chance."""
    by, rank, both = {h["arm"]: c for h, _, c in runs if h["arm"] != "none"}, {}, {}
    if "random" in by:
        r = by["random"]
        ref = {q: [np.sort(r[q][r["old"] == i]) for i in range(len(COMMANDS))] for q in SIGNALS if q in r}
        for a, c in by.items():
            f = c["fired"].astype(bool) & np.isin(c["old"], np.unique(r["old"]))
            rank[a] = {q: float(rank_in(v, c[q][f], c["old"][f].astype(int)).mean()) if f.any() else None for q, v in ref.items()}
    keys = lambda c, m: set(zip(*(c[q][m].astype(int).tolist() for q in ("env", "episode", "window"))))
    hit = {a: keys(c, c["fired"].astype(bool)) for a, c in by.items()}
    seen = {a: keys(c, np.ones(len(c["t"]), bool)) for a, c in by.items()}
    count = lambda x: np.bincount([w[2] for w in x], minlength=99)
    for a in by:
        for b in by:
            if a != b and hit[a]:
                rate = count(hit[b]) / np.maximum(count(seen[b]), 1)
                both[f"{a} in {b}"] = dict(share=len(hit[a] & hit[b]) / len(hit[a]), chance=float(np.mean([rate[w[2]] for w in hit[a]])))
    return dict(rank=rank, overlap=both)


def check_trace(path, header, end, c, action, signals):
    """The recording against its log: same file, same policy, no command change that is not in the log, and every logged value
    equal to the one recomputed from the recording. Returns (falls, largest relative difference per signal, problems)."""
    p = []
    if sha256(allowed(path)) != end.get("trace_sha256"):
        p.append("the recording is not the one of this log")
    with np.load(path, allow_pickle=False) as z:
        meta = validate_trace(z)
        tr = {k: z[k] for k in ("next_state", "action", "command", "done", "time_out")}
        tr["command"] = z["sim_asked_command"] if "sim_asked_command" in z.files else tr["command"]      # with --command-ramp the log holds the asked command
    if meta["checkpoint_sha256"] != header["policy_sha256"] or meta["seed"] != header["seed"]:
        p.append("policy or seed of the recording differ from the log")
    f, t, n, C = c["fired"].astype(bool), c["t"], c["env"].astype(int), LISTS[name_of(header["plan"]["schedule"])]
    cmd = tr["command"][..., :3]
    seen = np.argwhere((np.abs(np.diff(cmd, axis=0)) > 1e-6).any(-1) & ~tr["done"][:-1]) + [1, 0]
    if set(map(tuple, seen.tolist())) != set(zip(t[f].tolist(), n[f].tolist())):
        p.append(f"{len(seen)} command changes in the recording, {int(f.sum())} in the log, or at other steps")
    elif not (np.array_equal(cmd[t, n], C[np.where(f, c["next"], c["old"]).astype(int)])
              and np.array_equal(cmd[t - 1, n], C[c["old"].astype(int)])):
        p.append("the commands of the recording differ from the log")
    last = tr["action"][t, n].copy()
    last[f] = action
    diff = {}
    for q, fn in signals.items():
        again = offline_signal(tr, fn, np.stack([t, n], 1), last, C[c["next"].astype(int)])
        diff[q] = float(np.abs(again - c[q]).max() / np.median(np.abs(c[q])))
        if diff[q] > TOL["replay"]:
            p.append(f"{q}: the live values differ from the recording by {diff[q]:.1e}")
    return int((tr["done"] & ~tr["time_out"]).sum()), diff, p


# ----------------------------------------------------------------------------- live adapter (torch, no simulator import)

class Ramp:
    """Around a Collector: the robot gets a forward and sideways command that moves to the asked one by at most `rate` m/s in each second and starts every episode at zero.
    The turn command comes at once, as in go2_branch_lib.command_ramp(from_start). The draws are the collector's own: the same seed asks for the same commands until the first difference in a reset."""

    def __init__(self, collector, rate, dt, steps):
        need(rate > 0 and collector.arm == "random", "the ramp is only for the arm random")
        self.c, self.step, self.given = collector, rate * dt, np.zeros((collector.N, 2))
        self.asked = np.full((steps, collector.N, 3), np.nan, np.float32)

    def __getattr__(self, name):
        return getattr(self.c, name)

    @property
    def command(self):
        return np.concatenate([self.given, self.c.command[:, 2:]], 1).astype(np.float32)

    def observe(self, state, action, done):
        self.c.observe(state, action, done)
        self.given[np.asarray(done).astype(bool)] = 0

    def decide(self, action):
        self.c.decide(action)
        self.asked[self.c.t] = self.c.command
        self.given = ramp_step(self.given, self.c.command[:, :2], self.step)
        return np.arange(self.c.N)                                            # every command is written again


def ramp_step(given, goal, step):
    d = goal - given
    return given + d * np.minimum(1, step / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9))


def live_env(Base, collector, steps):
    """Base = the RSL-RL wrapper. The subclass sets every command and gives back observations that already hold it, so the
    pinned recorder's loop runs unchanged. `policy` is set by the entry script; before that nothing is touched."""
    import torch

    class LiveEnv(Base):
        policy = None

        def _write(self, obs):
            cmd = torch.as_tensor(collector.command, device=obs["policy"].device)
            self.unwrapped.command_manager.get_term("base_velocity").vel_command_b[:] = cmd
            obs["policy"][:, 9:12] = cmd

        def _decide(self, obs):
            with torch.inference_mode():
                now = self.unwrapped.command_manager.get_command("base_velocity")
                need(obs["policy"].shape[1] == 48 and torch.equal(obs["policy"][:, 9:12], now), "columns 9:12 of the policy input are not the command")
                self._write(obs)                                              # start commands after a reset
                if collector.t < steps:                                       # after the last step nothing would be recorded
                    a = self.policy(obs)
                    a = a if self.clip_actions is None else a.clamp(-self.clip_actions, self.clip_actions)
                    if len(collector.decide(a.cpu().numpy())):
                        self._write(obs)
            return obs

        def get_observations(self):
            obs = super().get_observations()
            return obs if self.policy is None else self._decide(obs)

        def step(self, actions):
            obs, rew, done, extras = super().step(actions)
            collector.observe(obs["system_state"].cpu().numpy(), self.unwrapped.action_manager.action.cpu().numpy(), done.cpu().numpy())
            return self._decide(obs), rew, done, extras

    return LiveEnv


# ----------------------------------------------------------------------------- command line

def text(res, falls, diff, problems):
    L = ["arm      changes  quota  short  quota at step  since start (s)  since last change (s, mean / min)  falls  changes per window"]
    f = lambda v: "-" if v is None else f"{v:.2f}"
    for a, r in res["rows"].items():
        L.append(f"{a:8s} {r['changes']:7d} {str(r['quota']):>6s} {r['shortfall']:6d}  {str(r['reached_at_step']):>13s}  {f(r['age_mean_s']):>15s}  "
                 f"{f(r['since_mean_s']):>26s} / {f(r['since_min_s'])}  {falls[a]:5d}  {r['per_window']}")
    names = " ".join(f"{x:.2g}/{y:.2g}/{w:+.2g}" for x, y, w in LISTS[res["commands"]])
    L += [f"commands, list {res['commands']} (forward m/s / sideways m/s / turn rad/s): {names}"]
    for a, r in res["rows"].items():
        L.append(f"  {a:8s} new {r['new_command_use']}  left {r['old_command_use']}")
    L.append(f"gaps (0 = equal; limits: {', '.join(f'{k} {TOL[k]}' for k in ('count', 'age', 'since', 'commands'))}; old_commands is shown, not judged)")
    L += [f"  {k}: " + ", ".join(f"{q} {v:.3f}" for q, v in g.items()) for k, g in res["gaps"].items()]
    L += [f"  rank of the signal at the change (0.5 = chance), {a}: " + ", ".join(f"{q} {f(v)}" for q, v in r.items()) for a, r in res["rank"].items()]
    L += [f"  changed windows of {k}: {v['share']:.2f} shared, {v['chance']:.2f} by chance" for k, v in res["overlap"].items()]
    L += [f"  live value against the recording, {a}: " + ", ".join(f"{q} {v:.1e}" for q, v in d.items()) for a, d in diff.items()]
    return "\n".join(L + [f"  PROBLEM: {p}" for p in problems] + ["MATCH TABLE: " + ("NOT EQUAL" if problems else "EQUAL")])


def main(argv=None):
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = pa.add_subparsers(dest="do", required=True)
    a = sub.add_parser("calibrate")
    a.add_argument("--dev", type=Path, required=True)
    a.add_argument("--num-envs", type=int, required=True)
    a.add_argument("--num-steps", type=int, required=True)
    a.add_argument("--out", type=Path, required=True)
    a = sub.add_parser("match")
    a.add_argument("traces", type=Path, nargs="+")
    a.add_argument("--model", type=Path)
    a.add_argument("--normalizer", type=Path)
    a.add_argument("--out", type=Path)
    a = pa.parse_args(argv)
    try:
        need(a.out is None or not a.out.exists(), f"{a.out} exists")
        if a.do == "calibrate":
            header, end, c, _ = read_log(log_path(a.dev))
            need(sha256(allowed(a.dev)) == end["trace_sha256"], f"{a.dev} is not the recording of its log")
            plan = calibrate(header, end, c, a.num_envs, a.num_steps)
            plan["development"]["trace_sha256"] = end["trace_sha256"]
            a.out.write_text(json.dumps(plan))
            print(f"PLAN {a.out} sha256 {sha256(a.out)}: quota {plan['quota']} changes per arm for {a.num_envs} robots x {a.num_steps} steps")
            return 0
        need((a.model is None) == (a.normalizer is None), "--model needs --normalizer")
        runs, falls, diff, bad = [], {}, {}, []
        signals = make_signals(a.model and allowed(a.model), a.normalizer and allowed(a.normalizer))
        for path in a.traces:
            header, end, c, act = read_log(log_path(path))
            for k in ("model", "normalizer"):
                need(getattr(a, k) is None or sha256(getattr(a, k)) == header[f"{k}_sha256"], f"--{k} is not the one of {path}")
            falls[header["arm"]], diff[header["arm"]], p = check_trace(path, header, end, c, act, signals)
            bad += [f"{header['arm']}: {x}" for x in p]
            runs.append((header, end, c))
        res, p = match(runs)
        print(text(res, falls, diff, bad + p))
        if a.out:
            a.out.write_text(json.dumps(dict(res, falls=falls, replay=diff, limits=TOL, problems=bad + p, equal=not (bad + p)), indent=1))
        return 1 if bad + p else 0
    except (Refuse, ValueError, KeyError, OSError) as e:
        print(f"REFUSED: {type(e).__name__}: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
