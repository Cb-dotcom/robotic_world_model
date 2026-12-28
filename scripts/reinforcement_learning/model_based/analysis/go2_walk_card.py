#!/usr/bin/env python3
"""How well do the walkers walk? A table beside the registered readings (orders 17.65). NO VOTE: it changes no reading. CPU only.

  exam  --dir logs/p2/exam31 --out NEW.json        the 31 walkers of the hard exam, only after exam31.json is there; the cut recordings are enough
  check --trace NPZ [NPZ ...]                      a whole recording: the reward terms made from the kept channels against the recorded ones

REWARD   sum of the simulator's own weighted terms per second, as far as the kept channels allow. The cut dropped contacts and joint accelerations, so feet_air_time, feet_slide and dof_acc_l2
         are not in it: "reward, 9 of 12 terms". START's value on the same floor divides it.
ROWS     every step that is not the last of an episode (the row of an end holds no walking). Power: moving commands only (above 0.1 m/s).
PAIRS    new minus old for each of the six pairs; mean and 95 % interval (t, 5 degrees of freedom). Many numbers are looked at together, so a single interval without zero is not a finding.
Exit: 0 done, 1 refused or an error.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys

import numpy as np

KEPT = ("track_lin_vel_xy_exp", "track_ang_vel_z_exp", "lin_vel_z_l2", "ang_vel_xy_l2", "dof_torques_l2", "action_rate_l2", "flat_orientation_l2", "dof_pos_limits", "stand_still")
DROPPED = ("dof_acc_l2", "feet_air_time", "feet_slide")
SHOW = dict(falls="falls / 1,000 s", reward="reward (9 of 12 terms) / s", speed_error="speed error m/s", turn_error="turn error rad/s", power="joint power W", action_change="action change",
            wobble="wobble rad/s", tilt99="tilt 99 % deg")
T5 = 2.5706                                                                      # 97.5 % of t with 5 degrees of freedom


def need(ok, why):
    if not ok:
        raise ValueError(why)


def terms(s, a, prev, c, meta):
    """{name: weighted term per second [steps, robots]} from state, action, action before, command"""
    w, q = meta["reward_weights"], s[..., 9:21] + np.asarray(meta["default_joint_pos"], np.float32)
    lim, std = np.asarray(meta["soft_joint_pos_limits"], np.float32), {k: meta["reward_params"][k]["std"] for k in KEPT[:2]}
    sq = lambda x: np.square(x).sum(-1)
    v = dict(track_lin_vel_xy_exp=np.exp(-sq(c[..., :2] - s[..., :2]) / std[KEPT[0]] ** 2), track_ang_vel_z_exp=np.exp(-np.square(c[..., 2] - s[..., 5]) / std[KEPT[1]] ** 2),
             lin_vel_z_l2=np.square(s[..., 2]), ang_vel_xy_l2=sq(s[..., 3:5]), dof_torques_l2=sq(s[..., 33:45]), action_rate_l2=sq(a - prev), flat_orientation_l2=sq(s[..., 6:8]),
             dof_pos_limits=(np.clip(lim[:, 0] - q, 0, None) + np.clip(q - lim[:, 1], 0, None)).sum(-1),
             stand_still=np.abs(s[..., 9:21]).sum(-1) * (np.linalg.norm(c, axis=-1) < meta["reward_params"]["stand_still"]["threshold"]))
    return {k: w[k] * x for k, x in v.items()}


def rows(path):
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in ("next_state", "action", "command", "done", "terminated", "time_out")}
        meta = json.loads(str(z["metadata"]))
    prev = np.zeros_like(d["action"])
    prev[1:] = np.where(d["done"][:-1, :, None], 0, d["action"][:-1])
    ok = ~d["done"]
    ok[0] = False                                                                # the action before the recording is unknown
    return d, prev, ok, meta


def card(path):
    d, prev, ok, meta = rows(path)
    s, a, c = d["next_state"], d["action"], d["command"]
    R, n, dt = terms(s, a, prev, c, meta), ok.size, meta["step_dt"]
    power, tilt = np.abs(s[..., 21:33] * s[..., 33:45]).sum(-1), np.degrees(np.arccos(np.clip(-s[..., 8], -1, 1)))
    move = ok & (np.linalg.norm(c[..., :2], axis=-1) > 0.1)
    return dict(falls=1000 * int((d["terminated"] & ~d["time_out"]).sum()) / (n * dt), reward=float(sum(x[ok].mean() for x in R.values())), terms={k: float(x[ok].mean()) for k, x in R.items()},
                speed_error=float(np.linalg.norm(s[..., :2] - c[..., :2], axis=-1)[ok].mean()), turn_error=float(np.abs(s[..., 5] - c[..., 2])[ok].mean()), power=float(power[move].mean()),
                action_change=float(np.linalg.norm(a - prev, axis=-1)[ok].mean()), wobble=float(np.linalg.norm(s[..., 3:5], axis=-1)[ok].mean()), tilt99=float(np.percentile(tilt[ok], 99)))


def pairs(W, new, old, floor, key):
    """(mean, low, high) of new minus old over the six pairs"""
    v = {g: {w["pair"]: w[floor][key] for w in W.values() if w["group"] == g} for g in (new, old)}
    need(sorted(v[new]) == sorted(v[old]) == [1, 2, 3, 4, 5, 6], f"{new} against {old}: not six pairs")
    d = np.array([v[new][k] - v[old][k] for k in range(1, 7)])
    h = T5 * d.std(ddof=1) / np.sqrt(6)
    return float(d.mean()), float(d.mean() - h), float(d.mean() + h)


def exam(a):
    root = Path(a.dir)
    need((root / "exam31.json").is_file(), "the registered reading exam31.json is not there yet: the card comes after it")
    need(not Path(a.out).exists(), "--out must be new")
    L = json.loads((root / "list.json").read_text())["recordings"]
    need(len(L) == 124, f"{len(L)} recordings, 124 expected")
    with ProcessPoolExecutor(int(os.environ.get("JOBS", 4))) as pool:
        got = list(pool.map(card, [root / r["name"] / "trace.npz" for r in L]))
    W = {}
    for r, x in zip(L, got):
        W.setdefault(r["walker"], dict(group=r["group"], pair=r["pair"])).setdefault(r["floor"], []).append(x)
    for w in W.values():
        for f in ("x0.30", "x1.0"):
            need(len(w[f]) == 2, "two recordings on each floor are needed")
            w[f] = {k: float(np.mean([x[k] for x in w[f]])) for k in SHOW}
    T = ["WALKING CARD, 31 walkers, hard commands. NO VOTE. Reward: 9 of 12 terms; not in it, because the cut dropped their channels: " + ", ".join(DROPPED)]
    missed = json.loads((root / "exam31.json").read_text())["guard_missed"]
    T.append("Walking guard of the exam missed by: " + (", ".join(sorted(missed)) or "nobody") + " (they stay in this table)")
    P = {}
    for f, words in (("x0.30", "slippery floor"), ("x1.0", "normal floor")):
        T += ["", f"{words} | " + " | ".join(SHOW.values()) + " | reward / START's"]
        for g in ("START", "A", "B", "C", "ON", "OFF"):
            m = {k: np.mean([w[f][k] for w in W.values() if w["group"] == g]) for k in SHOW}
            T.append(f"{g} ({sum(w['group'] == g for w in W.values())}) | " + " | ".join(f"{m[k]:.3g}" for k in SHOW) + f" | {m['reward'] / W['START'][f]['reward']:.3f}")
        for new, old, what in (("ON", "OFF", "penalty on minus off"), ("C", "B", "fresh minus old data")):
            P[f"{new}_{old}_{f}"] = p = {k: pairs(W, new, old, f, k) for k in SHOW}
            T.append(f"{what}, six pairs | " + " | ".join("{:+.2g} [{:+.2g}, {:+.2g}]".format(*p[k]) for k in SHOW) + " | -")
    print("\n".join(T))
    Path(a.out).write_text(json.dumps(dict(vote=False, walkers=W, pairs=P, dropped_terms=DROPPED, text=T), indent=1))


def check(a):
    worst = 0
    for f in a.trace:
        d, prev, ok, meta = rows(f)
        with np.load(f, allow_pickle=False) as z:
            T, names = z["reward_terms"], meta["reward_names"]
        need(set(KEPT) | set(DROPPED) == set(names), f"other reward terms: {names}")
        R = terms(d["next_state"], d["action"], prev, d["command"], meta)
        for k in KEPT:
            x, y = R[k][ok], T[..., names.index(k)][ok]
            worst = max(worst, abs(x.mean() - y.mean()))
            print(f"{Path(f).parent.name} | {k} | made {x.mean():+.5f} | recorded {y.mean():+.5f} | rows further apart than 0.001: {100 * (np.abs(x - y) > 1e-3).mean():.2f} %")
        print("  not made: " + ", ".join(f"{k} {T[..., names.index(k)][ok].mean():+.4f}" for k in DROPPED))
    print(f"CARD CHECK {'OK' if worst < 2e-3 else 'FAILED'}: largest difference of a mean {worst:.5f}")
    need(worst < 2e-3, "the made terms are not the recorded ones")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    e, c = sub.add_parser("exam"), sub.add_parser("check")
    e.add_argument("--dir", required=True)
    e.add_argument("--out", required=True)
    c.add_argument("--trace", nargs="+", required=True)
    a = p.parse_args(argv)
    try:
        dict(exam=exam, check=check)[a.mode](a)
        return 0
    except (ValueError, OSError, KeyError) as x:
        print(f"CARD STOP: {type(x).__name__}: {x}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
