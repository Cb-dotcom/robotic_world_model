#!/usr/bin/env python3
"""The plain baseline of the paper (orders 17.31 B5, RULE-command-ramp.md): START falls when its command jumps. How many falls are left if the command only
moves by at most 2 m/s in a second? No model, no training. CPU only, numbers, no verdict.

  go2_command_ramp.py --plain DIR --ramp DIR --out NEW.json      folders with START_x0.30_seed7361 ... 7364/trace.npz

Per seed: falls; falls within 1.5 s and within 3 s after the command asked for a change of 1.2 m/s or more (a ramp needs up to 1.4 s, so 3 s is the fair window);
mean speed error against the command that the robot was given, and against the one that was ASKED for. The ramp recording stores the asked command (sim_asked_command).
Without that field (the known recordings have no ramp) asked = the value at the end of each 10 s command; rows of a command that a reset or the end cut while it was still moving are left out and counted. Row 0 does not count for the largest step: a standing robot gets its 0 one step late there.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

SEEDS, START, JUMP, WINDOWS = (7361, 7362, 7363, 7364), "c9602925006d", 1.2, (75, 150)


def asked(z):
    """(the command that was asked for [T, N, 2], known [T, N], starts of a new command inside an episode [T, N])"""
    c, done, left = z["command"][..., :2].astype(float), z["done"], z["sim_time_left"]
    T, N = done.shape
    out, known, new = c.copy(), np.ones((T, N), bool), np.zeros((T, N), bool)
    for n in range(N):
        reset = np.r_[True, done[:-1, n]]
        drawn = np.r_[False, left[1:, n] > left[:-1, n] + 0.05] & ~reset
        cuts = np.flatnonzero(reset | drawn)
        for a, b in zip(cuts, np.r_[cuts[1:], T]):
            out[a:b, n] = c[b - 1, n]
            known[a:b, n] = b - a < 2 or np.linalg.norm(c[b - 1, n] - c[b - 2, n]) < 1e-5
        new[:, n] = drawn
    return out, known, new


def numbers(z):
    goal, known, new = asked(z)
    if "sim_asked_command" in z:                                                # else a fall during the ramp hides how large the change was
        goal, known = z["sim_asked_command"].astype(float), np.ones_like(known)
    done, fell = z["done"], z["terminated"] & ~z["time_out"]
    v, given = z["next_state"][..., :2].astype(float), z["command"][..., :2].astype(float)
    size = np.zeros(done.shape)
    size[1:] = np.linalg.norm(goal[1:] - goal[:-1], axis=-1)
    hard = [(t, n) for t, n in zip(*np.nonzero(new & (size >= JUMP - 1e-6)))]
    after = {}
    for w in WINDOWS:
        ends = [np.flatnonzero(done[t:t + w, n]) for t, n in hard]
        after[w] = sum(bool(len(e) and fell[t + e[0], n]) for (t, n), e in zip(hard, ends))
    err = lambda c, q: float(np.linalg.norm(v - c, axis=-1)[q].mean())
    return dict(falls=int(fell.sum()), hard_changes=len(hard), falls_1_5_s=after[75], falls_3_s=after[150], error_given=err(given, ~done), error_asked=err(goal, ~done & known),
                left_out=float((~known & ~done).mean()), largest_step=float(np.linalg.norm(np.diff(given[1:], axis=0), axis=-1)[~done[1:-1]].max()))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("--plain", "--ramp", "--out"):
        p.add_argument(x, required=True)
    a = p.parse_args(argv)
    R, meta = {"plain": {}, "ramp": {}}, {}
    for arm, folder in (("plain", a.plain), ("ramp", a.ramp)):
        for s in SEEDS:
            f = Path(folder) / f"START_x0.30_seed{s}/trace.npz"
            with np.load(f, allow_pickle=False) as z:
                m, names = json.loads(str(z["metadata"])), z.files
                R[arm][s] = dict(numbers({k: z[k] for k in ("command", "done", "sim_time_left", "terminated", "time_out", "next_state", "sim_asked_command") if k in z}), sha256=hashlib.sha256(f.read_bytes()).hexdigest())
            if not (m["checkpoint_sha256"].startswith(START) and m["seed"] == s and m["friction_shift"]["factor"] == 0.3 and m["push_enabled"] is False and m["policy_noise"] is True
                    and m["command_resampling_s"] == [10.0, 10.0] and (m["num_envs"], m["num_steps"]) == (256, 2000) and m.get("command_ramp_m_s2") == (2.0 if arm == "ramp" else None)):
                raise SystemExit(f"COMMAND RAMP: FAIL: {f} is not the planned recording")
            if arm == "ramp" and "sim_asked_command" not in names:
                raise SystemExit(f"COMMAND RAMP: FAIL: {f} does not hold the asked command")
    keys = ("falls", "hard_changes", "falls_1_5_s", "falls_3_s", "error_given", "error_asked", "left_out", "largest_step")
    T = ["START on x0.30, the same four seeds; no verdict. arm, seed | falls | commands with a change of 1.2 m/s or more | falls within 1.5 s | within 3 s | "
         "speed error to the given command, m/s | to the asked command | rows left out | largest step of the command, m/s"]
    total = lambda arm: {k: (sum if k in keys[:4] else max if k == "largest_step" else lambda x: float(np.mean(list(x))))(R[arm][s][k] for s in SEEDS) for k in keys}
    line = lambda name, x: f"{name} | " + " | ".join(str(x[k]) if k in keys[:4] else f"{x[k]:.4f}" for k in keys)
    for arm in R:
        T += [line(f"{arm} {s}", R[arm][s]) for s in SEEDS] + [line(f"{arm}, all", total(arm))]
    print("\n".join(T))
    Path(a.out).open("x").write(json.dumps(dict(recordings=R, total={arm: total(arm) for arm in R}, text=T, tool_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
