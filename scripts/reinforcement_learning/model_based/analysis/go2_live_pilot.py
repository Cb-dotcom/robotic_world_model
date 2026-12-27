#!/usr/bin/env python3
"""Pilot of the collector (orders 17.20 C, 17.21 F): one recording of the arm random with the gentle and one with the hard command list. CPU only.

  go2_live_pilot.py gentle.npz hard.npz --out pilot.json          (each with its .triggers.jsonl)

Per list: falls and recoveries for each 1,000 s, robot minutes for 10 and for 5 falls, command changes and jumps, share of the changes with a fall
within 1.5 s, usable tilted episodes, walking quality. The budget of the four arms is fixed AFTER this, by the advisor; nothing here chooses it.
  fall       reset that is not a time-out                     jump  distance between old and new command, forward and sideways, m/s
  recovery   T24's rule (recovery_row): first tilt of 20 degrees or more after 50 rows below, 25 rows follow, no fall in the episode
  usable     episode of 56 rows or more with a row of 10 degrees or more, as in go2_own_data_pool.py
  quality    speed error and tracking as in go2_practice.py; speed ratio = real / commanded speed; no row of a reset
  first s    falls in the first second after a start (the first row or a reset), beside the number of starts (17.22 D, row 122)
  budget     64 robot minutes for each arm and seed, fixed before the pilot (96 robots x 40 s): falls that this rate gives in 64 minutes
Time without resets: 256 robots x steps x 0.02 s; a reset in the simulator costs no time, on the robot it does.
Exit: 0 written; 1 a recording does not fit its log or is not what the pilot planned.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import go2_live_arms as L  # noqa: E402
from fall_rate import falls_per_1000s  # noqa: E402
from go2_d2_qualify import tilt_deg  # noqa: E402
from go2_t16_horizon_pilot import recovery_row  # noqa: E402

DT, SOON, MIN_ROWS, TILT, FIRST, BUDGET = 0.02, 75, 56, 10.0, 50, 64


def one(path, chosen=False):
    """chosen: a recording of go2_live_choice.py, whose arms choose the command"""
    header, end, c, act = L.read_log(L.log_path(path))
    _, _, bad = L.check_trace(path, header, end, c, act, {} if chosen else {"motion": L.motion})
    L.need(not bad and (chosen or header["arm"] == "random") and end["quota"] is None, f"{path}: {bad or 'not a recording of the arm random without a quota'}")
    with np.load(path, allow_pickle=False) as z:
        S, cmd, done, out = z["next_state"], z["command"][..., :2].astype(float), z["done"], z["time_out"]
    T, N = done.shape
    fall, tilt, rec, use, early = done & ~out, tilt_deg(S[..., 6:9]), 0, [0, 0], 0
    for n in range(N):
        a = 0
        for b in [*(np.flatnonzero(done[:, n]) + 1), T]:
            if b > a:
                x, f = tilt[a:b, n], bool(fall[b - 1, n])
                early += f and b - a <= FIRST
                rec += not f and recovery_row(x) is not None
                use[f] += len(x) >= MIN_ROWS and x.max() >= TILT
            a = b
    f = c["fired"].astype(bool)
    C = L.LISTS[L.name_of(header["plan"]["schedule"])][:, :2]
    jump = np.linalg.norm(C[c["next"][f].astype(int)] - C[c["old"][f].astype(int)], axis=1)
    soon = 0
    for t, n in zip(c["t"][f], c["env"][f].astype(int)):                      # the first reset after the change decides
        k = np.flatnonzero(done[t:t + SOON, n])
        soon += bool(len(k) and fall[t + k[0], n])
    s, falls = N * T * DT, int(fall.sum())
    v, w, ok = np.linalg.norm(S[..., :2], axis=-1), np.linalg.norm(cmd, axis=-1), ~done
    e = np.linalg.norm(cmd - S[..., :2], axis=-1)[ok]
    rate, lo, hi = falls_per_1000s(falls, s)
    per = lambda k: s / 60 / k if k else None
    return L.name_of(header["plan"]["schedule"]), dict(
        resets=int(done.sum()), starts=int(N + done[:-1].sum()), falls_first_second=int(early), falls_in_budget=falls * BUDGET * 60 / s,
        seconds=s, robot_minutes=s / 60, falls=falls, falls_per_1000s=rate, falls_ci95=[lo, hi], minutes_for_10_falls=per(falls / 10), minutes_for_5_falls=per(falls / 5),
        recoveries=int(rec), recoveries_per_1000s=1000 * rec / s, changes=int(f.sum()), seconds_per_change=s / max(f.sum(), 1),
        jump_min=float(jump.min()), jump_mean=float(jump.mean()), fall_within_1500ms=soon / max(f.sum(), 1),
        usable_fall=int(use[1]), usable_no_fall=int(use[0]), minutes_per_usable=per(sum(use)),
        speed_error=float(e.mean()), tracking=float(np.exp(-e ** 2 / .25).mean()), speed_ratio=float(v[ok].sum() / w[ok].sum()),
        **{k: header[k] for k in ("seed", "num_envs", "num_steps", "policy_sha256", "condition")}, trace_sha256=end["trace_sha256"])


ROWS = (("robot minutes recorded", "robot_minutes"), ("resets", "resets"), ("starts", "starts"), ("falls in the first second of an episode", "falls_first_second"),
        (f"falls in {BUDGET} robot minutes at this rate", "falls_in_budget"), ("falls", "falls"), ("falls for each 1,000 s", "falls_per_1000s"), ("robot minutes for 10 falls", "minutes_for_10_falls"),
        ("robot minutes for 5 falls", "minutes_for_5_falls"), ("recoveries", "recoveries"), ("recoveries for each 1,000 s", "recoveries_per_1000s"), ("command changes", "changes"),
        ("robot seconds for each change", "seconds_per_change"), ("smallest jump, m/s", "jump_min"), ("mean jump, m/s", "jump_mean"),
        ("share of changes with a fall within 1.5 s", "fall_within_1500ms"), ("usable tilted episodes with a fall", "usable_fall"),
        ("usable tilted episodes without a fall", "usable_no_fall"), ("robot minutes for each usable one", "minutes_per_usable"),
        ("speed error, m/s", "speed_error"), ("tracking", "tracking"), ("speed ratio", "speed_ratio"))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("traces", type=Path, nargs=2)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    try:
        L.need(not a.out.exists(), f"{a.out} exists")
        got = [one(t) for t in a.traces]
        res = dict(got)
        L.need([n for n, _ in got] == ["gentle", "hard"], "give the gentle recording first, then the hard one")
        for k in ("seed", "num_envs", "num_steps", "policy_sha256", "condition"):
            L.need(res["gentle"][k] == res["hard"][k], f"{k} differs between the two recordings")
    except (L.Refuse, ValueError, KeyError, OSError) as e:
        print(f"PILOT STOP: {type(e).__name__}: {e}")
        return 1
    f = lambda v: "none" if v is None else str(v) if isinstance(v, int) else f"{v:.3g}"
    print("PILOT OF THE COLLECTOR, arm random, no reading\n" + f"{'':44s}{'gentle':>10s}{'hard':>10s}")
    for name, k in ROWS:
        print(f"{name:44s}{f(res['gentle'][k]):>10s}{f(res['hard'][k]):>10s}")
    a.out.write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
