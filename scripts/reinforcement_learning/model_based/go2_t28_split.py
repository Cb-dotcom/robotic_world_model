#!/usr/bin/env python3
"""T28 (#23) split and provenance of one block's fresh feedback. Fixed 15 Dec 2026, before any T28 recording.

Inputs: the block's two H24A collections, 64 envs x 5,000 steps each, x0.30 (--x030) and nominal (--nominal). Whole env
streams (every row of an env column, episode boundaries untouched) are taken by a seeded permutation of the env IDs that
depends only on the block number (RULE below): never on the recorded data, so it is decided before any outcome is seen.
  shared        32 x0.30 streams, in BOTH refits (Shift-only and Mixed): the same file, so the same split
  shift_rest    the other 32 x0.30 streams (Shift-only only)
  nominal_half  32 nominal streams (Mixed only); the other 32 nominal streams are collected and never admitted
Each slice keeps the recorder's arrays for its env columns and its metadata (policy, seed, friction, recorder), with
num_envs and verified_terminal_rows for the slice and a "t28_slice" record (source file and sha256, env IDs, rule).
Each slice is re-read and compared with its source columns (exact) before it is accepted.
Refuses (exit 1, nothing accepted) unless both sources are valid pre-reset traces recorded with --start-sha256, with the
expected friction (x0.30 verified in the simulator; nominal: no shift), envs and steps, and unless the overlap audit is
clean: every --held-out recording (probes, calibrations, T24-T27 diagnostic traces) is a different file from every raw
and derived fresh file and shares no row key with any of them (go2_d8_prepare's row key over every recorded row and the
reset row the preparation would add; the default standing reset row is exempt only when the held-out recording does not
record it as a transition, as in go2_multistage_prepare.split_check).
Writes --out/{shared,shift_rest,nominal_half}.npz and --out/provenance.json. CPU, numpy only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

MB = Path(__file__).resolve().parent
for p in (str(MB), str(MB / "analysis")):
    if p not in sys.path:
        sys.path.insert(0, p)

import go2_d8_prepare as d8p  # noqa: E402
import go2_round0_prepare as prep  # noqa: E402
from pre_reset_transitions import sha256, validate_trace  # noqa: E402

RULE_SEED = 2028
RULE = (f"block b: p = numpy default_rng([{RULE_SEED}, b]).permutation(64), q = default_rng([{RULE_SEED}, b, 1])"
        ".permutation(64); shared = sorted(p[:32]), shift_rest = sorted(p[32:]) of the x0.30 collection; nominal_half = "
        "sorted(q[:32]) of the nominal collection")
ROLES = dict(shared="x030", shift_rest="x030", nominal_half="nominal")


class Refused(Exception):
    pass


def select(block, envs=64, take=32):
    """The fixed rule: env IDs per role for this block."""
    if 2 * take != envs:
        raise Refused(f"take {take} must be half of {envs} envs")
    p = np.random.default_rng([RULE_SEED, block]).permutation(envs)
    q = np.random.default_rng([RULE_SEED, block, 1]).permutation(envs)
    return dict(shared=sorted(int(x) for x in p[:take]), shift_rest=sorted(int(x) for x in p[take:]),
                nominal_half=sorted(int(x) for x in q[:take]))


def source_problems(path, start_sha, friction, envs, steps):
    """A fresh collection must be a valid trace from the start policy with the expected friction and size."""
    with np.load(path, allow_pickle=False) as z:
        meta = validate_trace(z)
        shape = z["done"].shape
    fs = meta.get("friction_shift") or {}
    got = None if not fs else fs.get("factor")
    p = []
    if meta.get("checkpoint_sha256") != start_sha:
        p.append(f"recorded with policy {str(meta.get('checkpoint_sha256'))[:12]}, not the start {start_sha[:12]}")
    if friction == 1.0 and fs:
        p.append(f"friction shift {fs} in a nominal collection")
    if friction != 1.0 and not (got == friction and fs.get("verified") is True):
        p.append(f"friction {got} (verified {fs.get('verified')}), expected x{friction} verified")
    if (meta.get("num_envs"), meta.get("num_steps")) != (envs, steps) or shape != (steps, envs):
        p.append(f"{meta.get('num_envs')} envs x {meta.get('num_steps')} steps (arrays {shape}), expected {envs} x {steps}")
    return [f"{path}: {x}" for x in p]


def write_slice(src, ids, out, role, block):
    """Whole env columns `ids` of `src` -> `out` (exclusive create), re-read and checked equal to the source columns."""
    with np.load(src, allow_pickle=False) as z:
        meta = json.loads(str(z["metadata"]))
        arrays = {k: z[k][:, ids] for k in z.files if k != "metadata"}
    meta.update(num_envs=len(ids), verified_terminal_rows=int(arrays["done"].sum()),
                t28_slice=dict(source=str(src), source_sha256=sha256(src), env_ids=list(ids), role=role, block=block,
                               rule=RULE))
    with Path(out).open("xb") as f:
        np.savez_compressed(f, **arrays, metadata=json.dumps(meta, allow_nan=False))
    with np.load(src, allow_pickle=False) as a, np.load(out, allow_pickle=False) as b:
        validate_trace(b)
        if set(a.files) != set(b.files) or any(not np.array_equal(a[k][:, ids], b[k]) for k in a.files if k != "metadata"):
            raise Refused(f"{out} is not exactly the env columns {ids} of {src}")
        falls = int((b["terminated"] & ~b["time_out"]).sum())
        episodes = len(prep.episodes(b["done"]))
    return dict(path=str(out), sha256=sha256(out), role=role, source=str(src), source_sha256=sha256(src), env_ids=list(ids),
                envs=len(ids), steps=int(meta["num_steps"]), env_steps=len(ids) * int(meta["num_steps"]), falls=falls,
                episodes=episodes)


def row_keys(path):
    """(row keys of every recorded row and its reset row, whether the default reset row is recorded as a transition)."""
    tr = d8p.load(path)
    eps = d8p.all_episodes(tr)
    recorded_default = any(d8p.DEFAULT_RESET_KEY in d8p._keys(prep.rows_of(tr, n, s, e)) for n, s, e in eps)
    return d8p.excluded_keys(tr, eps), recorded_default


def audit(fresh, held_out):
    """fresh {name: path} (raw and derived), held_out [path]. One held-out recording in memory at a time."""
    fk = {n: row_keys(p)[0] for n, p in fresh.items()}
    fsha = {n: sha256(p) for n, p in fresh.items()}
    rows = []
    for h in held_out:
        keys, recorded_default = row_keys(h)
        exempt = set() if recorded_default else {d8p.DEFAULT_RESET_KEY}
        hsha = sha256(h)
        rows.append(dict(path=str(h), sha256=hsha, rows_checked=len(keys), same_file=[n for n, s in fsha.items() if s == hsha],
                         overlap={n: len((k & keys) - exempt) for n, k in fk.items()}))
    ok = all(not r["same_file"] and not any(r["overlap"].values()) for r in rows)
    return dict(ok=ok, fresh={n: dict(path=str(p), sha256=fsha[n], keys=len(fk[n])) for n, p in fresh.items()}, held_out=rows)


def split_block(block, x030, nominal, start_sha, friction, envs, steps, take, held_out, out):
    out = Path(out)
    p = source_problems(x030, start_sha, friction, envs, steps) + source_problems(nominal, start_sha, 1.0, envs, steps)
    if p:
        raise Refused("; ".join(p))
    if sha256(x030) == sha256(nominal):
        raise Refused("the x0.30 and the nominal collection are the same file")
    ids = select(block, envs, take)
    out.mkdir(parents=True, exist_ok=True)
    src = dict(x030=Path(x030), nominal=Path(nominal))
    slices = {r: write_slice(src[ROLES[r]], ids[r], out / f"{r}.npz", r, block) for r in ROLES}
    a = audit(dict(raw_x030=x030, raw_nominal=nominal, **{r: s["path"] for r, s in slices.items()}), held_out)
    rec = dict(block=block, rule=RULE, rule_seed=RULE_SEED, env_ids=ids, sources={k: dict(path=str(v), sha256=sha256(v))
               for k, v in src.items()}, slices=slices, audit=a,
               admitted=dict(shift_only=["shared", "shift_rest"], mixed=["shared", "nominal_half"]),
               fresh_env_steps=dict(shift_only=slices["shared"]["env_steps"] + slices["shift_rest"]["env_steps"],
                                    mixed=slices["shared"]["env_steps"] + slices["nominal_half"]["env_steps"]),
               code_sha256=sha256(__file__))
    (out / "provenance.json").write_text(json.dumps(rec, indent=1))
    if not a["ok"]:
        bad = [(r["path"], r["same_file"], {k: v for k, v in r["overlap"].items() if v}) for r in a["held_out"]
               if r["same_file"] or any(r["overlap"].values())]
        raise Refused(f"held-out recordings overlap the fresh data: {bad}")
    return rec


def main(argv=None):
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument("--block", type=int, required=True)
    pa.add_argument("--x030", type=Path, required=True)
    pa.add_argument("--nominal", type=Path, required=True)
    pa.add_argument("--start-sha256", required=True)
    pa.add_argument("--friction", type=float, default=0.30)
    pa.add_argument("--envs", type=int, default=64)
    pa.add_argument("--steps", type=int, default=5000)
    pa.add_argument("--take", type=int, default=32)
    pa.add_argument("--held-out", action="append", default=[], type=Path)
    pa.add_argument("--out", type=Path, required=True)
    a = pa.parse_args(argv)
    try:
        r = split_block(a.block, a.x030, a.nominal, a.start_sha256, a.friction, a.envs, a.steps, a.take, a.held_out, a.out)
    except (Refused, ValueError, OSError, KeyError) as e:
        print(f"T28 SPLIT REFUSED: {type(e).__name__}: {e}")
        return 1
    print(f"T28 SPLIT block {a.block}: shared {r['env_ids']['shared']}; fresh env steps {r['fresh_env_steps']}; audit ok "
          f"against {len(a.held_out)} held-out recordings")
    return 0


if __name__ == "__main__":
    sys.exit(main())
