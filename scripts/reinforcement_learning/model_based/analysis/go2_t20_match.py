#!/usr/bin/env python3
"""T20 (#20): the PPO arms must differ only in the penalty. Reads run_args.json (run_provenance.write_run_args).

  --pair ON OFF (repeat, one per PPO seed)   lambda 1 vs lambda 0: only the penalty weight (and the trace folder) differ
  --donor DON ON                             donor arm vs the lambda 1 arm whose traces are its bank: only the donor
                                             settings (and the trace folder) differ; the bank digest is the expected one
Every lane: the launch commit, clean; the expected task, mode, initial policy (s2), world model (H24), startup bank
and share, iterations, rsl_rl_rwm revision; seeds equal within a pair, distinct between pairs. Exit 0 and
"MATCH: True" only if every check passes. Pure Python, CPU.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from go2_d8_match import flatten  # noqa: E402

ALWAYS = ("created_utc", "run_num", "args.run_num", "args.t20_trace")
PAIR = ALWAYS + ("resolved_config.environment_config.uncertainty_penalty_weight",)
DONOR = ALWAYS + ("args.t20_donor_bank", "args.t20_donor_bank_sha256", "args.t20_donor_block")
PENALTY = "resolved_config.environment_config.uncertainty_penalty_weight"


def lane(name, r, expect, weight):
    problems = []
    g = r.get("git") or {}
    if g.get("commit") != expect["head"] or g.get("dirty") is not False:
        problems.append(f"{name}: commit {g.get('commit')} dirty {g.get('dirty')} != clean {expect['head']}")
    f = flatten(r)
    got = dict(task=r.get("task"), mode=r.get("mode"),
               init_policy_sha256=(r.get("initial_policy_checkpoint") or {}).get("sha256"),
               wm_sha256=(r.get("world_model_checkpoint") or {}).get("sha256"),
               startup_resets_sha256=f.get("args.startup_resets_sha256"), startup_reset_share=f.get("args.startup_reset_share"),
               max_iterations=f.get("resolved_config.policy_training_config.max_iterations"),
               rsl_rl_commit=f.get("runtime.rsl_rl.git.commit"), t20_trace_envs=f.get("args.t20_trace_envs"))
    for k, v in got.items():
        if k in expect and v != expect[k]:
            problems.append(f"{name}: {k} = {v!r}, expected {expect[k]!r}")
    if f.get("runtime.rsl_rl.git.dirty") is not False:
        problems.append(f"{name}: rsl_rl_rwm worktree dirty or unknown")
    if f.get(PENALTY) != weight:
        problems.append(f"{name}: penalty weight {f.get(PENALTY)!r}, expected {weight!r}")
    if not f.get("args.t20_trace"):
        problems.append(f"{name}: no T20 trace folder")
    return problems


def differ(a, b, allowed):
    fa, fb = flatten(a), flatten(b)
    return sorted(k for k in set(fa) | set(fb)
                  if not any(k == p or k.startswith(p + ".") for p in allowed) and fa.get(k, "<absent>") != fb.get(k, "<absent>"))


def check(pairs, donor, expect):
    """pairs: [(on, off)] run_args dicts; donor: (don, on) or None; expect: dict(head, task, mode, init_policy_sha256,
    wm_sha256, startup_resets_sha256, startup_reset_share, max_iterations, rsl_rl_commit, t20_trace_envs, seeds
    [one per pair], donor_bank_sha256 [if donor])."""
    problems = []
    if len(pairs) != len(expect["seeds"]):
        problems.append(f"{len(pairs)} pairs for seeds {expect['seeds']}")
    for k, (on, off) in enumerate(pairs):
        problems += lane(f"ON[{k}]", on, expect, -1.0) + lane(f"OFF[{k}]", off, expect, 0.0)
        if k < len(expect["seeds"]) and not on.get("seed") == off.get("seed") == expect["seeds"][k]:
            problems.append(f"pair {k}: seeds {on.get('seed')} / {off.get('seed')}, expected {expect['seeds'][k]}")
        if on.get("args", {}).get("t20_donor_bank") or off.get("args", {}).get("t20_donor_bank"):
            problems.append(f"pair {k}: a lambda 1 / lambda 0 arm has a donor bank")
        d = differ(on, off, PAIR)
        if d:
            problems.append(f"pair {k} differs outside the penalty: {d[:8]}{' ...' if len(d) > 8 else ''}")
    if donor is not None:
        don, on = donor
        problems += lane("DON", don, expect, -1.0)
        a = don.get("args") or {}
        if a.get("t20_donor_bank_sha256") != expect.get("donor_bank_sha256") or not a.get("t20_donor_bank"):
            problems.append(f"DON: bank digest {a.get('t20_donor_bank_sha256')} != {expect.get('donor_bank_sha256')}")
        if a.get("t20_donor_bank") and Path(a["t20_donor_bank"]).resolve() != Path(on["args"]["t20_trace"]).resolve():
            problems.append(f"DON: bank {a['t20_donor_bank']} is not the paired lambda 1 arm's trace {on['args']['t20_trace']}")
        d = differ(don, on, DONOR)
        if d:
            problems.append(f"DON differs from its lambda 1 arm outside the donor settings: {d[:8]}")
    return problems


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pair", nargs=2, type=Path, action="append", default=[], metavar=("ON", "OFF"))
    p.add_argument("--donor", nargs=2, type=Path, default=None, metavar=("DON", "ON"))
    p.add_argument("--expect", type=Path, required=True)
    a = p.parse_args(argv)
    rd = lambda x: json.loads(Path(x).read_text())
    problems = check([(rd(x), rd(y)) for x, y in a.pair], None if a.donor is None else (rd(a.donor[0]), rd(a.donor[1])),
                     rd(a.expect))
    for pr in problems:
        print(f"[t20-match] {pr}")
    print(f"MATCH: {not problems}")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
