#!/usr/bin/env python3
"""Live run, new design (orders 17.31 B1, RULE-live-run.md): the arms choose WHICH command comes, not when. Simulator-free part. The simulator entry is
rsl_rl/go2_live_collector.py --choose ARM; it uses the loop, the log and the recorder of go2_live_arms.py unchanged.

WHEN    fixed: 2, 6, 10, 14 and 18 s after the start of an episode, for every arm. The start command is a seeded draw, the same for all arms.
WHICH   from all commands of the hard list at least 1.2 m/s (forward, sideways) from the present one: 7 or 8, never "no change". They depend only on the present command.
ARMS    random  the highest of seeded numbers for (robot, episode, change, command), the same in all arms; they also decide equal scores
        the others: by chance one of the THREE highest scores (orders 17.32 B 159), with one seeded number for (robot, episode, change), the same in all arms.
        The plain highest jump would go back and forth on two diagonals.
        jump    change of the command, m/s
        tilt    highest imagined tilt             } the walker acts alone in the model for 1.5 s under each command: 32 recorded rows, then own states and
        spread  highest head spread               } actions, highest value of each head's path, mean of the heads. The sensor noise is drawn for each head, the same for all commands of a robot.
LOG     all scores of all allowed commands, in every arm, on disk before the command changes (-1 = not allowed).

  go2_live_choice.py ARM.npz ... --out NEW.json       table of 1 to 4 arms of one seed (each with its .triggers.jsonl). CPU, counts only, no verdict.
Exit: 0 written; 1 a recording does not fit its log, or the arms do not belong together.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import go2_live_arms as L  # noqa: E402
from go2_d2_qualify import tilt_deg  # noqa: E402

ARMS, TOP, AFTER, H = ("random", "jump", "tilt", "spread"), 3, 75, L.H
TIMES = (100, 300, 500, 700, 900)
SCHEDULE = dict(L.SCHEDULE, commands="hard", times=list(TIMES))
FAR = np.linalg.norm(L.HARD[:, None, :2] - L.HARD[None, :, :2], axis=-1)
ALLOWED = FAR >= L.JUMP


def make_imagine(model, normalizer, policy, device="cpu"):
    """imagine(states [n, 32, 45], actions [n, 32, 12], commands [p, 3], robot [p] -> row of states, seed) -> highest tilt [p], highest spread [p].
    policy: observation [k, 48] on the device -> action as the robot gets it."""
    import torch
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES")                                # the next files hide the GPU when they are imported; the simulator runs in here
    import go2_t33_causal_ranking as tc
    import policy_loop as pl
    from go2_c0_check import ppo_spread
    from go2_g0_replay import all_heads, load_model
    from go2_same_moments import NOISE
    os.environ.pop("CUDA_VISIBLE_DEVICES", None) if gpu is None else os.environ.update(CUDA_VISIBLE_DEVICES=gpu)
    sd, h, norm, _ = load_model(str(model), str(normalizer), device)
    L.need(h == H, f"{model}: history {h}, expected {H}")
    build, E = pl.ObservationBuilder("go2_flat", norm), len(sd.state_heads)
    sc = lambda x, k: ((x - norm[f"{k}_mean"]) / norm[f"{k}_std"]).astype(np.float32)
    ten = lambda x: torch.from_numpy(np.ascontiguousarray(x))

    def heads(xs, xa):
        with torch.inference_mode():
            means = all_heads(sd, ten(xs).to(device), ten(xa).to(device))[0]
            return means.cpu().numpy(), ppo_spread(means).cpu().numpy()

    def imagine(states, actions, commands, robot, seed):
        rng = np.random.default_rng(seed)

        def act(state, prev, cmd):
            row = (robot, 0) if len(state) == len(robot) else (np.repeat(robot, E), np.tile(np.arange(E), len(robot)))      # the first action has no head yet
            noise = rng.uniform(-1, 1, (len(states), E, 45))[row] * NOISE / norm["state_std"]
            with torch.inference_mode():
                obs = build(ten((state + noise).astype(np.float32)), ten(prev), ten(cmd))
                return sc(policy(obs.to(device)).cpu().numpy(), "action")
        S, C = sc(states, "state")[robot], np.asarray(commands, np.float32)
        A = sc(actions, "action")[robot]
        A = np.concatenate([A, act(S[:, -1], A[:, -1], C)[:, None]], 1)
        eps = [SimpleNamespace(S=s, A=a, feat=np.repeat(c[None], H + 1, 0)) for s, a, c in zip(S, A, C)]
        X, U = tc.closed_roll(sd, heads, act, eps, [(i, H) for i in range(len(S))], AFTER, H)
        g = X[..., 6:9] * norm["state_std"][6:9] + norm["state_mean"][6:9]
        return tilt_deg(g).max(-1).mean(1).astype(float), U.max(-1).mean(1).astype(float)
    return imagine


class Chooser(L.Collector):
    """Same use as Collector: observe() after every step, then decide(). imagine as above."""

    def __init__(self, arm, seed, num_envs, imagine, save):
        L.need(arm in ARMS, f"unknown arm {arm}")
        super().__init__("random", dict(schedule=SCHEDULE), seed, num_envs, {}, save)
        self.arm, self.imagine = arm, imagine

    def decide(self, action):
        n = np.flatnonzero(np.isin(self.age, TIMES))
        if not len(n):
            return n
        k, old = np.searchsorted(TIMES, self.age[n]), self.cmd[n]
        i, c = np.nonzero(ALLOWED[old])
        draw = np.stack([np.random.default_rng([self.seed, e, q, j, 17]).random(len(L.HARD) + 1) for e, q, j in zip(n, self.episode[n], k)])
        draw, luck = draw[:, :-1], draw[:, -1]
        score = {"random": draw, "jump": np.round(FAR[old], 6), "tilt": np.full(draw.shape, -1.0), "spread": np.full(draw.shape, -1.0)}
        score["tilt"][i, c], score["spread"][i, c] = self.imagine(self.S[n], self.A[n], L.HARD[c], i, [self.seed, self.t])
        L.need(all(np.isfinite(x).all() for x in score.values()), "a score is not finite")
        new = pick(self.arm, score[self.arm], draw, luck, old)
        rnd = lambda x: x.tolist()
        self.save(dict(t=self.t, utc=datetime.now(timezone.utc).isoformat(), env=rnd(n), episode=rnd(self.episode[n]), age=rnd(self.age[n]), since=rnd(self.since[n]),
                       window=rnd(k), old=rnd(old), next=rnd(new), fired=[True] * len(n), luck=rnd(luck), **{q: rnd(x) for q, x in score.items()}, action=np.asarray(action, np.float32)[n].tolist()))
        self.cmd[n], self.since[n] = new, 0
        self.made += len(n)
        return n


def pick(arm, score, draw, luck, old):
    """random: the allowed command with the highest draw. Else one of the TOP allowed commands with the highest scores, by luck in [0, 1); equal scores: the higher draw."""
    order = np.lexsort((draw, np.where(ALLOWED[old], score, -np.inf)))
    return order[np.arange(len(old)), -1 if arm == "random" else -1 - (luck * TOP).astype(int)]


def check(path):
    """(header, problems) of one recording against its log; the commands themselves are checked by go2_live_pilot.one."""
    header, _, c, _ = L.read_log(L.log_path(path))
    old, bad = c["old"].astype(int), []
    if header["arm"] not in ARMS or header["plan"]["schedule"] != SCHEDULE:
        return header, ["not a recording of this design"]
    if not np.isin(c["age"], TIMES).all():
        bad.append("a change at another time")
    if not np.array_equal(pick(header["arm"], c[header["arm"]], c["random"], c["luck"], old), c["next"]):
        bad.append("a command is not the arm's choice")
    if not np.array_equal(c["tilt"] >= 0, ALLOWED[old]):
        bad.append("not all allowed commands have a score")
    return header, bad


def main(argv=None):
    import go2_live_pilot as P
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("recordings", nargs="+")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    R, heads, bad = {}, [], []
    try:
        L.need(not Path(a.out).exists(), f"{a.out} exists")
        for f in a.recordings:
            h, b = check(f)
            bad += [f"{h['arm']}: {x}" for x in b]
            L.need(h["arm"] not in R, f"two recordings of {h['arm']}")
            heads.append(h)
            _, R[h["arm"]] = P.one(f, chosen=True)
            c = L.read_log(L.log_path(f))[2]
            old, new = c["old"].astype(int), c["next"].astype(int)
            R[h["arm"]]["use"] = np.bincount(new, minlength=len(L.HARD)).tolist()
            # agreement: how often another arm's rule would have taken the same command here
            R[h["arm"]]["agree"] = {q: float(np.mean(pick(q, c[q], c["random"], c["luck"], old) == new)) for q in ARMS}
        for k in ("seed", "policy_sha256", "model_sha256", "normalizer_sha256", "code_sha256", "condition", "num_envs", "num_steps"):
            if any(h[k] != heads[0][k] for h in heads):
                bad.append(f"{k} differs between the arms")
    except (L.Refuse, OSError, KeyError) as e:
        bad.append(str(e))
    if bad:
        print("LIVE CHOICE: FAIL\n  " + "\n  ".join(bad))
        return 1
    f = lambda v: v if isinstance(v, int) else "-" if v is None else f"{v:.3g}"
    T = ["LIVE RUN, arms choose which command comes; counts only, no verdict", "arm | " + " | ".join(R)]
    T += [f"{name} | " + " | ".join(str(f(x[k])) for x in R.values()) for name, k in P.ROWS]
    T += ["use of the 12 commands | " + " | ".join(str(x["use"]) for x in R.values())]
    T += [f"share of changes that the rule '{q}' would take too | " + " | ".join(f"{x['agree'][q]:.2f}" for x in R.values()) for q in ARMS]
    print("\n".join(T))
    Path(a.out).open("x").write(json.dumps(dict(arms=R, text=T, tool_sha256=L.sha256(__file__)), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
