#!/usr/bin/env python3
"""Second imagination start set (E1): prepare it from ONE recording of the start policy in a new condition, and load it.

Until now every imagined episode of a Go2 policy training starts from the T16 pool: with probability q (the startup
share, 0.3905) at a recorded physical reset state with zero memory (reset_states.npz), else from a 32-step history drawn
from start_data/ with rebuilt memory. The first fill of the environments uses histories only.
With e1_train.py --second-start-set OUT every imagined episode first picks its set, T16 or this one, with probability
1/2 each and independently of the start kind. So q keeps its value and meaning:
  T16 history (1-q)/2, T16 reset state q/2, new history (1-q)/2, new reset state q/2.
The T16 files are read as before and are not changed. The new states use the world model's normalizer, as T16's do.

prepare = go2_multistage_prepare.prepare_multistage with one source (T16's own preparation and checks: 10 % of whole
episodes withheld with seed 101, reset rows with 0 N m torque, episode-end flags, split check). Output (fresh folder):
  start_data/, reset_states.npz   the format of the T16 start files
  manifest.json, split_check.json, start2/withheld.json   from prepare_multistage
  second_start.json   sha256 of every file above, the recording's hash and metadata, and what it was checked against.
                      Its own sha256 is the ONE hash that names the set: run_args.json holds it (args.second_start_sha256)
The fitter inputs (segments/, startup.json) are deleted: no model may be trained on this recording.

Refused: a recording of another policy, with pushes, or of another robot; wrong shapes or non-finite rows; and a recording
that a model was trained on. --trained-on takes, any number of times,
  a recording .npz   the same file is refused, and so is any shared row (this also finds a part of a recording)
  any other file     every 64-digit sha256 in it (a pool's manifest.json, a split record, a sha256sum list)
A manifest that names only derived files cannot reveal the original recording: also give the recordings.

Open points (simplest reading taken):
  - the new half uses T16's q; the q this recording would give by the T16 rule is only in manifest.json
  - 10 % of the episodes are withheld as for T16, although no model reads them
  - "neutral" is checked only as: right policy, no pushes. The recorded settings are copied to second_start.json

Usage (CPU):
  go2_second_start.py --recording REC.npz --start-policy-sha256 HEX --trained-on X [--trained-on Y ...] --out OUT
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import sys

import numpy as np
import pandas as pd

MB = Path(__file__).resolve().parent
for p in (str(MB), str(MB / "analysis")):
    if p not in sys.path:
        sys.path.insert(0, p)

import go2_d8_prepare as d8p  # noqa: E402
import go2_multistage_prepare as mp  # noqa: E402
import go2_round0_prepare as prep  # noqa: E402
from pre_reset_transitions import sha256, validate_trace  # noqa: E402

RECORD = "second_start.json"
COLS = prep.STATE + prep.ACTION + prep.CONTACT + prep.TERM
SEALED = ("t15", "holdout", "sealed", "anymal")


def refuse_sealed(path):
    if any(word in str(Path(path).resolve()).lower() for word in SEALED):
        raise ValueError(f"{path}: sealed or ANYmal data; refused")
    return Path(path)


def check_not_trained_on(recording_sha, trained_on):
    """[{path, sha256, hashes}] of what was read; refuses the recording if any entry names it."""
    if not trained_on:
        raise ValueError("--trained-on is needed: the recordings or manifests of the models' training data")
    read = []
    for path in map(refuse_sealed, trained_on):
        own = sha256(path)
        hashes = {own} if path.suffix == ".npz" else set(re.findall(r"\b[0-9a-f]{64}\b", path.read_text().lower()))
        if not hashes:
            raise ValueError(f"{path}: no sha256 in it, so it proves nothing")
        if recording_sha in hashes:
            raise ValueError(f"a model was trained on this recording: {recording_sha[:12]} is in {path}")
        read.append(dict(path=str(path), sha256=own, hashes=len(hashes)))
    return read


def prepare(recording, start_policy_sha256, trained_on, out):
    recording, out = refuse_sealed(recording), refuse_sealed(out)
    if not re.fullmatch(r"[0-9a-f]{12,64}", start_policy_sha256):
        raise ValueError("--start-policy-sha256 needs at least 12 hex digits")
    rec_sha = sha256(recording)
    checked = check_not_trained_on(rec_sha, trained_on)
    with np.load(recording, allow_pickle=False) as z:
        meta = validate_trace(z)                                   # state and action shapes, finite rows, joins
        grid = z["done"].shape
        if z["contact"].shape != (*grid, prep.CONTACT) or z["termination_observation"].shape != (*grid, prep.TERM) \
                or z["previous_action"].shape != (*grid, prep.ACTION):
            raise ValueError(f"{recording}: wrong contact, termination or previous-action shape")
    if not str(meta.get("checkpoint_sha256")).startswith(start_policy_sha256):
        raise ValueError(f"{recording}: recorded with policy {str(meta.get('checkpoint_sha256'))[:12]}, "
                         f"not the start policy {start_policy_sha256[:12]}")
    if meta.get("push_enabled") is not False:
        raise ValueError(f"{recording}: pushes were on, or the recording does not say")
    if "anymal" in f"{meta.get('task')} {meta.get('robot')}".lower():
        raise ValueError(f"{recording}: ANYmal recording; refused")
    mp.prepare_multistage([("start2", "start2", recording)], out, probes=[p for p in map(Path, trained_on) if p.suffix == ".npz"],
                          rule="second start set: E22 split (fraction %s, seed %s), reset rows, no padding; never fitted",
                          start_text="one recording of the start policy in a new condition; imagination starts only")
    for d in ("segments", "start2/segments", "start2/start_data"):
        shutil.rmtree(out / d)
    (out / "startup.json").unlink()
    files = {str(f.relative_to(out)): sha256(f) for f in sorted(out.rglob("*")) if f.is_file()}
    (out / RECORD).write_text(json.dumps(dict(
        files=files, recording=str(recording), recording_sha256=rec_sha, recording_metadata=meta,
        checked_not_trained_on=checked, removed=["segments/", "startup.json"], code_sha256=sha256(__file__)), indent=1))
    return load(out)


def load(folder):
    """The set as raw float32 arrays, after checking every hash, shape and value. A history start is valid by train.py's
    rule for the T16 set: no episode end in the 40-row window (history + forecast) before its last row."""
    folder = refuse_sealed(folder)
    rec = json.loads((folder / RECORD).read_text())
    found = {str(f.relative_to(folder)) for f in folder.rglob("*") if f.is_file()} - {RECORD}
    if found != set(rec["files"]):
        raise ValueError(f"{folder}: files differ from {RECORD}: {sorted(found ^ set(rec['files']))[:3]}")
    bad = [n for n, h in rec["files"].items() if sha256(folder / n) != h]
    if bad:
        raise ValueError(f"{folder}: changed since the preparation: {bad[:3]}")
    info = json.loads((folder / "start_data" / "start_data.json").read_text())
    blocks = [pd.read_csv(folder / "start_data" / f"state_action_data_{i}.csv", header=None).to_numpy(np.float32)
              for i in range(info["files"])]
    with np.load(folder / "reset_states.npz") as z:
        state, action = z["state"].astype(np.float32), z["previous_action"].astype(np.float32)
    if any(b.shape[1] != COLS for b in blocks) or sum(map(len, blocks)) != info["rows"]:
        raise ValueError(f"{folder}: start_data must be {info['rows']} rows of {COLS} columns")
    if len(state) == 0 or state.shape[1:] != (prep.STATE,) or action.shape != (len(state), prep.ACTION):
        raise ValueError(f"{folder}: reset_states.npz must hold [R, 45] and [R, 12] with R > 0, got {state.shape}, {action.shape}")
    rows = np.concatenate(blocks)
    if not all(np.isfinite(x).all() for x in (rows, state, action)):
        raise ValueError(f"{folder}: non-finite rows")
    history, window = d8p._horizons()
    ends = np.concatenate([[0], np.cumsum(rows[:, -1] != 0)])        # ends[i] = episode ends before row i
    first = np.arange(max(len(rows) - window + 1, 0))
    starts = first[ends[first + window - 1] == ends[first]]
    if len(starts) == 0:
        raise ValueError(f"{folder}: no episode has {window} rows")
    return dict(state=rows[:, :prep.STATE], action=rows[:, prep.STATE:prep.STATE + prep.ACTION], starts=starts,
                history=history, reset_state=state, reset_previous_action=action, sha256=sha256(folder / RECORD),
                recording_sha256=rec["recording_sha256"])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--recording", type=Path, required=True)
    p.add_argument("--start-policy-sha256", required=True, help="the recording's policy (at least 12 digits)")
    p.add_argument("--trained-on", type=Path, action="append", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    s = prepare(a.recording, a.start_policy_sha256.lower(), a.trained_on, a.out)
    checked = json.loads((a.out / RECORD).read_text())["checked_not_trained_on"]
    print(f"[start2] {a.out}: {len(s['starts'])} histories, {len(s['reset_state'])} reset states, recording "
          f"{s['recording_sha256'][:12]}; not in {len(checked)} training files ({sum(c['hashes'] for c in checked)} hashes)")
    print(f"[start2] second_start_sha256 {s['sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
