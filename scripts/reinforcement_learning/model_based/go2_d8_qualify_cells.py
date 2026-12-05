#!/usr/bin/env python3
"""D8 qualification cells (draft 2 Dec 2026): eval only, no training. DEVELOPMENT EVIDENCE.

Runs the D8 evaluator invocation (go2_d8_launch.eval_cmd: task, 32 envs x 10,000 steps, std 0.5, no pushes) for one
condition (friction factor, 1.0 = no shift; command schedule; fresh evaluation seeds, never 42 / 43) with policies
taken from the audited U8 archive (d8_audit_1202.py), and writes NEW cells for go2_d8_qualify_score.py.

Run inside the container from the robotic_world_model root (GPU; nothing runs without its dated decisions-log row):
  /isaac-sim/python.sh scripts/reinforcement_learning/model_based/go2_d8_qualify_cells.py \
      --archive logs/p2/archive/d8_u8_1201c_1202 --archive-manifest-sha256 <64 hex> \
      --out logs/p2/d8q_stage1_MMDD --friction 0.30 --cmd 10 --seeds 44 45 --policies U8 D7 S2
Checks before any GPU work: sha256(MANIFEST.sha256) = the given digest, every manifest line = the file's bytes,
the policies (U8 = u8_run/*.pt; D7 / S2 = scored/launch_manifest.json inputs; F8 = scored/train/F8.json) hash to their
recorded sha256 and expected prefixes, --out does not exist. WANDB_MODE=offline. Cells: <out>/eval/<TAG>_cmd<C>_s<seed>/.

Other checkpoints (e.g. T16 lanes for the nominal-friction check, decision 4 Dec 09:56): --extra TAG PATH SHA256 (repeat),
with --policies (none) to skip the archive; each file must hash to the given full sha256.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import sys

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE / "analysis"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import go2_d8_launch as L  # noqa: E402
from go2_d8_qualify_score import check_seeds  # noqa: E402

PREFIX = dict(U8="b2309f04", F8="2a01e92f", D7="38e4805e", S2="bb9d1241")   # policy sha256 prefixes (D8 run-log)


class Refused(RuntimeError):
    pass


def archive_policies(archive, digest, policy_root="."):
    """{tag: (path, sha256)} from the audited archive; raises Refused on any mismatch. Relative policy paths in the
    archived launch records are relative to the checkout that ran the launch: they are resolved against policy_root."""
    archive = Path(archive)
    if not re.fullmatch(r"[0-9a-f]{64}", digest or ""):
        raise Refused("--archive-manifest-sha256 must be the full 64-hex digest")
    man = archive / "MANIFEST.sha256"
    if not man.is_file() or L.sha256(man) != digest:
        raise Refused(f"{man}: missing or sha256 != {digest[:12]}")
    rows = {rel: h for h, rel in (line.split("  ", 1) for line in man.read_text().splitlines() if line)}
    for rel, h in rows.items():
        if not (archive / rel).is_file() or L.sha256(archive / rel) != h:
            raise Refused(f"{archive / rel}: missing or changed since the archive was written")
    u8 = [rel for rel in rows if rel.startswith("u8_run/") and rel.endswith(".pt")]
    if len(u8) != 1:
        raise Refused(f"expected one U8 policy under u8_run/, found {u8}")
    inp = json.loads((archive / "scored/launch_manifest.json").read_text())["inputs"]
    f8 = json.loads((archive / "scored/train/F8.json").read_text())
    rec = lambda s: Path(s) if Path(s).is_absolute() else Path(policy_root) / s
    pol = dict(U8=(archive / u8[0], rows[u8[0]]), F8=(rec(f8["policy"]), f8["policy_sha256"]),
               D7=(rec(inp["d7_policy"]["path"]), inp["d7_policy"]["sha256"]),
               S2=(rec(inp["s2_policy"]["path"]), inp["s2_policy"]["sha256"]))
    for t, (path, h) in pol.items():
        if not h.startswith(PREFIX[t]):
            raise Refused(f"{t}: recorded sha256 {h[:12]} != expected prefix {PREFIX[t]}")
    return pol


def check_extra(extra):
    """{tag: (path, full sha256)} for checkpoints outside the archive; raises Refused unless each file hashes to it."""
    out = {}
    for t, (path, h) in (extra or {}).items():
        if not re.fullmatch(r"[A-Za-z0-9]+", t) or t in PREFIX:
            raise Refused(f"extra tag {t!r}: letters / digits only, not an archive tag {sorted(PREFIX)}")
        if not re.fullmatch(r"[0-9a-f]{64}", h or ""):
            raise Refused(f"extra {t}: the expected sha256 must be the full 64-hex digest")
        path = Path(path)
        if not path.is_file() or L.sha256(path) != h:
            raise Refused(f"extra {t} {path}: missing or sha256 != {h[:12]}")
        out[t] = (path, h)
    return out


def run_cells(archive, digest, out, friction, cmd, seeds, policies, runner=None, gpu_free_mb=None, policy_root=".",
              extra=None):
    seeds = check_seeds(seeds)
    if not 0.0 < friction <= 1.0:
        raise Refused(f"friction factor {friction} not in (0, 1]")
    if policies and (set(policies) - set(PREFIX) or not {"U8", "D7", "S2"} <= set(policies)):
        raise Refused(f"policies {policies}: U8, D7, S2 required, F8 optional")
    if not policies and not extra:
        raise Refused("nothing to evaluate: give archive policies or --extra checkpoints")
    out = Path(out)
    if out.exists():
        raise Refused(f"{out} exists: the cells are written once, into a new folder")
    ext = check_extra(extra)
    pol = archive_policies(archive, digest, policy_root) if policies else {}
    pol.update(ext)
    policies = list(policies) + list(ext)
    for t in policies:
        path, h = pol[t]
        if not path.is_file() or L.sha256(path) != h:
            raise Refused(f"{t} policy {path}: missing or sha256 != recorded {h[:12]}")
    (out / "eval").mkdir(parents=True)
    (out / "policies.json").write_text(json.dumps(dict(
        archive=str(archive) if policies and archive else None, archive_manifest_sha256=digest if archive else None, friction=friction, cmd=cmd, seeds=seeds,
        policies={t: dict(path=str(pol[t][0]), sha256=pol[t][1]) for t in policies}), indent=1))
    os.environ["WANDB_MODE"] = "offline"          # _run_cmd passes os.environ to the evaluator
    launch = L.Launch(out, runner=runner, gpu_free_mb=gpu_free_mb)
    cells = []
    for t in policies:
        for s in seeds:
            cell = out / "eval" / f"{t}_cmd{cmd}_s{s}"
            cell.mkdir()
            c = [str(x) for x in L.eval_cmd(launch.py(), pol[t][0], s, cmd, friction, cell / "episodes.csv",
                                             L.SETTINGS["eval_envs"], L.SETTINGS["eval_steps"])]
            code, log = launch.call("eval", cell.name, c, gpu=True, need_mb=8192)
            shutil.copyfile(log, cell / "eval.log")
            text = log.read_text(errors="replace")
            if friction != 1.0 and "[friction] verified in the simulator" not in text:
                raise Refused(f"no friction read-back in {log}")
            if friction == 1.0 and "[friction]" in text:
                raise Refused(f"{log} reports a friction shift; the condition is nominal friction")
            if not (cell / "episodes_summary.json").is_file():
                raise Refused(f"no summary for {cell.name} (exit {code})")
            cells.append(cell)
    return cells


def main(argv=None):
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument("--archive", type=Path, default=None, help="required with archive policies")
    pa.add_argument("--archive-manifest-sha256", default=None, help="full sha256 of <archive>/MANIFEST.sha256")
    pa.add_argument("--out", type=Path, required=True, help="NEW folder")
    pa.add_argument("--friction", type=float, required=True, help="1.0 = no shift")
    pa.add_argument("--cmd", type=int, required=True)
    pa.add_argument("--seeds", type=int, nargs="+", required=True)
    pa.add_argument("--policies", nargs="*", default=["U8", "D7", "S2"], help="archive policies; none = extras only")
    pa.add_argument("--extra", nargs=3, action="append", default=[], metavar=("TAG", "PATH", "SHA256"),
                    help="a checkpoint outside the archive (repeat)")
    pa.add_argument("--policy-root", type=Path, default=Path("."),
                    help="checkout the archived relative policy paths refer to (the scored launch's main checkout)")
    a = pa.parse_args(argv)
    try:
        if a.policies and (a.archive is None or a.archive_manifest_sha256 is None):
            raise Refused("archive policies need --archive and --archive-manifest-sha256")
        extra = {t: (p, h) for t, p, h in a.extra}
        if len(extra) != len(a.extra):
            raise Refused("an --extra tag is given twice")
        cells = run_cells(a.archive, a.archive_manifest_sha256, a.out, a.friction, a.cmd, a.seeds, a.policies,
                          policy_root=a.policy_root.resolve(), extra=extra)
    except (Refused, ValueError) as e:          # ValueError: go2_d8_score.CellInvalid (seeds)
        print(f"[d8-qualify-cells] REFUSED: {e}", flush=True)
        return 2
    print(f"[d8-qualify-cells] {len(cells)} cells in {a.out / 'eval'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
