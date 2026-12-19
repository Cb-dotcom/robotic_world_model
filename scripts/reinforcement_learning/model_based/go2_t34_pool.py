#!/usr/bin/env python3
"""T34: the old-data (arm B) refit pool, with a by-hash proof that it holds zero rows of any fresh recording. CPU only.
DRAFT 19 Dec 2026.

Arm B refits H24 on the data H24 was fitted on and nothing else. The pool is T16's own sources (the T16 prepare
manifest's source_order, every recording re-hashed against that manifest), prepared by go2_multistage_prepare UNCHANGED
(E22 split fraction 0.1 seed 101, reset rows at 0 N m, no normalizer: the fit keeps t16_norm). Every --held-out and every
--fresh recording is passed as a probe, so the prepare refuses if one of its rows is in the outputs.
The audit (also runnable alone on an existing folder: --audit-only) is independent of the prepare's own check:
  sources      the pool's sources are exactly T16's (tags, folders, order and sha256); nothing else is pooled
  bytes        every training segment, startup.json, start_data file and per-source withheld.json is byte-identical to T16's
               prepare output, and reset_states.npz holds equal arrays (np.savez stamps the zip clock): the fitting rows
               ARE T16's rows
  row keys     go2_multistage_prepare.split_check on the written files with every --fresh recording as a group of ALL its
               rows (blake2b row keys, go2_d8_prepare): found_in_outputs must be 0 for each; same for every --held-out
  normalizer   no go2_norm.npz in the pool
Writes <out>/data (the pool) and <out>/pool_audit.json (ok, fresh_rows_found, per-group counts, tree sha256). Exit 0 ok,
1 audit failed, 2 refused (bad input).

Usage (in the container):
  go2_t34_pool.py --t16-manifest logs/p2/t16_1203/prepare/data/manifest.json --held-out P.npz ... --fresh F.npz ... --out OUT
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

MB = Path(__file__).resolve().parent
for p in (str(MB), str(MB / "analysis")):
    if p not in sys.path:
        sys.path.insert(0, p)

import go2_multistage_prepare as mp  # noqa: E402
from pre_reset_transitions import sha256  # noqa: E402

COPIED = ("segments", "start_data")          # folders the fitter or the start sampler reads


def tree(folder, subs):
    """{relative path: sha256} of every file under the given sub-folders, startup.json and the per-source withheld.json."""
    folder = Path(folder)
    out = {str(p.relative_to(folder)): sha256(p) for s in subs for p in sorted((folder / s).rglob("*")) if p.is_file()}
    for p in [folder / "startup.json"] + sorted(folder.glob("*/withheld.json")):
        if p.is_file():
            out[str(p.relative_to(folder))] = sha256(p)
    return out


def t16_sources(t16_manifest):
    tm = json.loads(Path(t16_manifest).read_text())
    src = [(x["tag"], x["sub"], tm["sources"][x["tag"]]["path"]) for x in tm["source_order"]]
    for tag, _, path in src:
        if sha256(path) != tm["sources"][tag]["sha256"]:
            raise ValueError(f"T16 source {tag} changed: {path}")
    return src


def audit(data, t16_data, fresh=(), held_out=()):
    """The pool at `data` against T16's prepare output at `t16_data`. Returns the audit record (ok = no problem)."""
    data, t16_data = Path(data), Path(t16_data)
    m, tm = (json.loads((d / "manifest.json").read_text()) for d in (data, t16_data))
    problems = []
    key = lambda man: [(x["tag"], x["sub"], man["sources"][x["tag"]]["sha256"]) for x in man["source_order"]]
    if key(m) != key(tm) or set(m["sources"]) != set(tm["sources"]):
        problems.append(f"pool sources {sorted(m['sources'])} are not exactly T16's {sorted(tm['sources'])}")
    a, b = tree(data, COPIED), tree(t16_data, COPIED)
    if a != b:
        diff = sorted(set(a) ^ set(b)) + sorted(k for k in set(a) & set(b) if a[k] != b[k])
        problems.append(f"{len(diff)} pool files differ from T16's prepare output (first {diff[:3]})")
    with np.load(data / "reset_states.npz") as x, np.load(t16_data / "reset_states.npz") as y:
        if x.files != y.files or not all(np.array_equal(x[k], y[k]) for k in x.files):
            problems.append("reset_states.npz differs from T16's")
    if (data / "go2_norm.npz").exists():
        problems.append("the pool has its own normalizer (the B refit keeps t16_norm)")
    fresh, held_out = [str(p) for p in fresh], [str(p) for p in held_out]
    if set(fresh) & set(held_out):
        problems.append("a recording is listed as both fresh and held out")
    groups = [(f"fresh_{i}", p, None) for i, p in enumerate(fresh)] + [(f"held_out_{i}", p, None) for i, p in enumerate(held_out)]
    check = mp.split_check(data, groups) if groups else dict(groups={}, ok=True, output_rows=None)
    found = {k: g["found_in_outputs"] for k, g in check["groups"].items()}
    if not check["ok"]:
        problems.append(f"rows of a fresh or held-out recording are in the pool: { {k: v for k, v in found.items() if v} }")
    src_sha = {s["sha256"] for s in m["sources"].values()}
    if {sha256(p) for p in fresh + held_out} & src_sha:
        problems.append("a fresh or held-out recording is one of the pooled sources")
    return dict(ok=not problems, problems=problems, fresh_recordings=len(fresh), held_out_recordings=len(held_out),
                fresh_rows_found=sum(v for k, v in found.items() if k.startswith("fresh_")),
                held_out_rows_found=sum(v for k, v in found.items() if k.startswith("held_out_")),
                groups=check["groups"], output_rows=check.get("output_rows"), pool=str(data), t16_data=str(t16_data),
                sources=[dict(tag=t, sub=s, sha256=h) for t, s, h in key(m)],
                tree_sha256=hashlib.sha256(json.dumps(a, sort_keys=True).encode()).hexdigest(), files=len(a),
                code_sha256=sha256(__file__))


def build(t16_manifest, out, held_out=(), fresh=()):
    """Prepare T16's sources into out/data (probes = held_out + fresh), then audit; writes out/pool_audit.json."""
    out = Path(out)
    src = t16_sources(t16_manifest)
    mp.prepare_multistage(src, out / "data", probes=[Path(p) for p in list(held_out) + list(fresh)], reset_torque="zero",
                          normalizer=None)
    rec = audit(out / "data", Path(t16_manifest).parent, fresh, held_out)
    (out / "pool_audit.json").write_text(json.dumps(rec, indent=1))
    return rec


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--t16-manifest", type=Path, required=True, help="T16's prepare/data/manifest.json")
    p.add_argument("--held-out", action="append", default=[], type=Path, help="never fitted; checked absent (all rows)")
    p.add_argument("--fresh", action="append", default=[], type=Path, help="a fresh recording of a C block; checked absent")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--audit-only", action="store_true", help="audit an existing <out>/data; write <out>/pool_audit.json")
    a = p.parse_args(argv)
    try:
        if a.audit_only:
            rec = audit(a.out / "data", a.t16_manifest.parent, a.fresh, a.held_out)
            (a.out / "pool_audit.json").write_text(json.dumps(rec, indent=1))
        else:
            rec = build(a.t16_manifest, a.out, a.held_out, a.fresh)
    except (ValueError, FileExistsError, FileNotFoundError, KeyError) as e:
        print(f"[t34-pool] REFUSED: {e}", flush=True)
        return 2
    print(f"[t34-pool] {len(rec['sources'])} T16 sources, {rec['files']} files byte-identical to T16's: "
          f"{'yes' if not any('differ' in x for x in rec['problems']) else 'NO'}; fresh rows found {rec['fresh_rows_found']} in "
          f"{rec['fresh_recordings']} fresh recordings; held-out rows {rec['held_out_rows_found']}; tree {rec['tree_sha256'][:12]}")
    print(f"[t34-pool] POOL AUDIT: {'OK' if rec['ok'] else 'FAILED: ' + '; '.join(rec['problems'])}", flush=True)
    return 0 if rec["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
