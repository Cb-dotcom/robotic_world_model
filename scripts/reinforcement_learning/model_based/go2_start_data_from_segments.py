#!/usr/bin/env python3
"""Rebuild the T16 start-data folder (imagination starts) from the T16 fitting segments, where only those were copied.

go2_startup_prepare.prepare_source writes every training episode twice: as a segment file, and inside one start file per
recording and robot (the same rows in the same order; only the last column differs: 1 on the last row of the episode, 0
elsewhere). So the start files follow from the segments and the T16 manifest. The other recordings of the segment folder
(the T23 pool holds T16's 12 and one more) are left out.

Refused unless all of this holds against the T16 manifest.json:
  - the list of T16 segments has the recorded sha256 (names, order and row counts)
  - the first row of every segment is the recorded reset state of that episode (reset_states.npz)
  - mean and spread of all rows are those of go2_norm.npz (the content of the rows), and the row total is the recorded one
  - start_data.json has the recorded sha256 (rows, files, shortest file, episodes)
CPU, one start file in memory at a time. Usage:
  go2_start_data_from_segments.py --t16-data <t16 prepare/data> --segments <t23 prepare/r1/data/segments> --out NEW_FOLDER
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

MB = Path(__file__).resolve().parent
sys.path.insert(0, str(MB))

from go2_multistage_prepare import T16_START_TEXT  # noqa: E402
from go2_study import sha256  # noqa: E402

SEALED = re.compile(r"(?<![a-z0-9])t15(?![0-9])|holdout|sealed|anymal")


def rebuild(t16_data, segments, out):
    t16_data, segments, out = (Path(p).resolve() for p in (t16_data, segments, out))
    for p in (t16_data, segments, out):
        if SEALED.search(str(p).lower()):
            raise ValueError(f"sealed or foreign path refused: {p}")
    if out.exists():
        raise FileExistsError(f"{out} exists")
    man = json.loads((t16_data / "manifest.json").read_text())
    want, tags = man["outputs"], [s["tag"] for s in man["source_order"]]
    for name in ("reset_states", "go2_norm"):
        if sha256(t16_data / f"{name}.npz") != want[f"{name}_sha256"]:
            raise ValueError(f"{name}.npz is not the one of the T16 manifest")
    header, *lines = (segments / "manifest.csv").read_text().splitlines()
    lines = [line for line in lines if line.split("_env")[0] in tags]
    if hashlib.sha256("\n".join([header, *lines, ""]).encode()).hexdigest() != want["segments_manifest_sha256"]:
        raise ValueError("the segment list is not T16's (names, order or row counts)")
    with np.load(t16_data / "reset_states.npz") as z:
        resets = {(tags[s], int(n), int(r)): x for s, n, r, x in zip(z["source"], z["env"], z["row"], z["state"])}
    groups = {}                                            # one start file per (recording, robot), in the recorded order
    for line in lines:
        name, _, rows, _ = line.split(",")
        tag, env, row = re.fullmatch(r"(.+)_env(\d+)_r(\d+)", name).groups()
        groups.setdefault((tag, int(env)), []).append((name, int(rows), int(row)))
    start = out / "start_data"
    start.mkdir(parents=True)
    total, per_file, origin, s1, s2 = 0, [], [], 0.0, 0.0
    for i, ((tag, env), eps) in enumerate(groups.items()):
        count = 0
        with (start / f"state_action_data_{i}.csv").open("x") as f:
            for name, rows, row in eps:
                text = (segments / f"{name}.csv").read_text().splitlines()
                x = np.loadtxt(text, delimiter=",", ndmin=2, dtype=np.float32)
                if x.shape != (rows, 66):
                    raise ValueError(f"{name}: shape {x.shape}, the list says {rows} rows of 66")
                if (tag, env, row) in resets and not np.array_equal(x[0, :45], resets.pop((tag, env, row))):
                    raise ValueError(f"{name}: the first row is not the recorded reset state")
                ends = ["0"] * (rows - 1) + ["1"]           # episode end: the start sampler's boundary
                f.writelines(f"{t.rsplit(',', 1)[0]},{e}\n" for t, e in zip(text, ends))
                y = x[:, :57].astype(np.float64)
                s1, s2, count = s1 + y.sum(0), s2 + (y * y).sum(0), count + rows
        per_file.append(count)
        origin.append([tag, env, count])
        total += count
    if resets:
        raise ValueError(f"{len(resets)} recorded reset states have no segment")
    expected = sum(s["counts"]["segment_rows"] for s in man["sources"].values())
    if total != expected:
        raise ValueError(f"{total} rows, the manifest says {expected}")
    mean = s1 / total
    std = np.sqrt(np.maximum(s2 / total - mean * mean, 1e-12)) + 1e-6           # compute_normalizer of the fitter
    with np.load(t16_data / "go2_norm.npz") as z:
        m0, d0 = (np.concatenate([z[f"state_{k}"], z[f"action_{k}"]]) for k in ("mean", "std"))
    gap = float(max(np.abs((mean - m0) / d0).max(), np.abs(std / d0 - 1).max()))
    if not gap < 1e-5:
        raise ValueError(f"the rows do not give the recorded normalizer (difference {gap:.2e})")
    (start / "start_data.json").write_text(json.dumps(dict(
        rows=total, files=len(per_file), min_file_rows=min(per_file), episodes=len(lines),
        layout="next_state 45 (a reset row holds the pre-action reset state), action 12, contact 8, episode-end flag 1",
        sources=T16_START_TEXT), indent=1))
    got = sha256(start / "start_data.json")
    if got != want["start_data_json_sha256"]:
        raise ValueError(f"start_data.json is {got[:12]}, T16's was {want['start_data_json_sha256'][:12]}")
    files = {p.name: sha256(p) for p in sorted(start.iterdir())}
    rec = dict(rows=total, episodes=len(lines), start_files=len(per_file), normalizer_gap=gap, start_data_json_sha256=got,
               start_files_sha256=hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(), files=files, origin=origin,
               t16_manifest_sha256=sha256(t16_data / "manifest.json"), segments=str(segments), code_sha256=sha256(__file__))
    (out / "rebuild.json").write_text(json.dumps(rec, indent=1))          # written last: marks a complete folder
    return rec


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("--t16-data", "--segments", "--out"):
        p.add_argument(name, type=Path, required=True)
    a = p.parse_args(argv)
    r = rebuild(a.t16_data, a.segments, a.out)
    print(f"START DATA OK: {r['rows']} rows, {r['episodes']} episodes, {r['start_files']} files; start_data.json "
          f"{r['start_data_json_sha256'][:12]} = T16's; normalizer difference {r['normalizer_gap']:.1e}; all files together "
          f"{r['start_files_sha256'][:12]} -> {a.out}")


if __name__ == "__main__":
    main()
