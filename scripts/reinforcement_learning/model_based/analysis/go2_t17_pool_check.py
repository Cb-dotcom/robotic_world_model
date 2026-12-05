#!/usr/bin/env python3
"""T17 (#17) candidate-pool check: are the T16 recordings fit to be the data-selection pool? Read-only, CPU only.

Reads a finished T16 launch folder (go2_t16_launch.py) and writes one JSON verdict into a fresh --out folder. Checks:
  files       every recording and counts file has the sha256 the record stage stored (status/record.json); the stage
              statuses (list_checkpoints, record, prepare) are done at the launch HEAD
  inputs      round-0 trace and its withheld list have the sha256 recorded in launch_manifest.json
  policy      stages.json: one checkpoint per planned iteration, still on disk with the stored sha256, last = s2 (the
              manifest's s2_policy, bb9d1241); every recording's metadata names its stage's checkpoint sha256
  metadata    per recording: task, seed (stage seed rule), envs, steps, state shape, recorder commit = launch HEAD,
              friction shift present exactly when friction != 1.0; the trace passes validate_trace
  counts      the episode census (go2_d8_prepare.probe_counts) and recording sha256 equal the stored <tag>_counts.json
  prepare     prepare/data/manifest.json names the same recording and checkpoint sha256 per fit source; split check ok;
              each source's withheld list (the untouched scoring candidates) is reported
  seeds       recording seeds distinct and outside the registered seeds and the reserved evaluation seeds (44, 45)
  round0      no row the preparation would write from any pool episode equals a row of the round-0 withheld episodes
              (go2_d8_prepare.excluded_keys; the default reset row exempt only as a reset row, as the T16 split check)
  forbid      for each --forbid LABEL=PATH (e.g. the T15 fresh-holdout source traces): sha256 differs from every pool
              recording and no recorded (state, action) row is shared (whole file, so the fresh split is covered)
  start       --start-model has the expected sha256 prefix; no pool row is in --start-data (the folder the start model
              was fitted on: segments, start blocks, reset states)
Usage (from the robotic_world_model root of any checkout; relative manifest paths resolve against --root):
  python go2_t17_pool_check.py --t16-out logs/p2/t16_1203 --root /workspace/wt/t16 --out logs/p2/t17_pool_check_1205 \
      --forbid t15_A=logs/p2/e1v_fb_1113_1713/batch_A.npz --start-model ... --start-model-sha 54208372 --start-data ...
Exit 0 = PASS, 1 = FAIL (the JSON says which check), 2 = the check could not run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

AN = Path(__file__).resolve().parent
for p in (str(AN.parent), str(AN)):
    if p not in sys.path:
        sys.path.insert(0, p)

import go2_d8_prepare as d8p  # noqa: E402
import go2_round0_prepare as prep  # noqa: E402
import go2_t16_launch as t16  # noqa: E402
from pre_reset_transitions import sha256, validate_trace  # noqa: E402

EVAL_SEEDS = (44, 45)                      # D8 / T16 nominal-check evaluation seeds: never recorded into a pool


def raw_keys(trace):
    """Keys of every recorded (state, action) row, whatever robot: the whole-file overlap test."""
    s, a = trace["state"], trace["action"]
    return d8p._keys(np.concatenate([s.reshape(-1, s.shape[-1]), a.reshape(-1, a.shape[-1])], axis=1)) \
        if s.shape[-1] == prep.STATE and a.shape[-1] == prep.ACTION else None


def prepared_keys(trace):
    """(keys, default row recorded as a transition): every row the preparation could write from any pool episode."""
    eps = d8p.all_episodes(trace)
    recorded_default = any(d8p.DEFAULT_RESET_KEY in d8p._keys(prep.rows_of(trace, n, s, e)) for n, s, e in eps)
    return d8p.excluded_keys(trace, eps), recorded_default


def shared(a, b, a_default, b_default):
    """Rows in both sets; the default reset row is exempt only when neither side recorded it as a transition."""
    common = a & b
    return len(common - (set() if (a_default or b_default) else {d8p.DEFAULT_RESET_KEY}))


def check_pool(t16_out, root, forbid=(), start_model=None, start_model_sha=None, start_data=None):
    t16_out, root = Path(t16_out), Path(root)
    R = lambda p: Path(p) if Path(p).is_absolute() else root / p     # noqa: E731
    man = json.loads((t16_out / "launch_manifest.json").read_text())
    S, head = man["settings"], man["head"]
    checks = {}

    def put(name, ok, **detail):
        checks[name] = dict(ok=bool(ok), **detail)

    # stage statuses and stored output hashes
    st = {k: json.loads((t16_out / "status" / f"{k}.json").read_text()) for k in ("list_checkpoints", "record", "prepare")}
    bad_status = {k: (v["state"], v["head"][:12]) for k, v in st.items() if v["state"] != "done" or v["head"] != head}
    recs = t16.recordings(S)
    stored = {**st["record"]["outputs"], **st["list_checkpoints"]["outputs"], **st["prepare"]["outputs"]}
    want = [f"record/{tag}.npz" for tag, *_ in recs] + [f"record/{tag}_counts.json" for tag, *_ in recs] + \
           ["list_checkpoints/stages.json", "prepare/data/manifest.json"]
    file_sha = {rel: sha256(t16_out / rel) if (t16_out / rel).is_file() else None for rel in want}
    mism = sorted(rel for rel in want if rel not in stored or file_sha[rel] != stored[rel])
    put("files", not bad_status and not mism, status_not_done=bad_status, sha_mismatch_or_unstored=mism,
        recordings={tag: file_sha[f"record/{tag}.npz"] for tag, *_ in recs})

    inp = man["inputs"]
    bad_in = [k for k in ("round0", "r0_withheld", "s2_policy") if sha256(R(inp[k]["path"])) != inp[k]["sha256"]]
    put("inputs", not bad_in, changed=bad_in, round0=inp["round0"]["sha256"], r0_withheld=inp["r0_withheld"]["sha256"])

    stages = {r["k"]: r for r in json.loads((t16_out / "list_checkpoints" / "stages.json").read_text())["stages"]}
    pol_bad = []
    if S["stage_rule"] == "iteration" and [stages[k]["iteration"] for k in sorted(stages)] != S["stage_iterations"]:
        pol_bad.append(f"stage iterations {[stages[k]['iteration'] for k in sorted(stages)]} != {S['stage_iterations']}")
    pol_bad += [f"stage {k}: {r['path']} changed or missing" for k, r in stages.items()
                if not R(r["path"]).is_file() or sha256(R(r["path"])) != r["sha256"]]
    last = stages[max(stages)]["sha256"]
    if last != inp["s2_policy"]["sha256"] or not last.startswith(t16.INPUTS["s2_policy"][1]):
        pol_bad.append(f"last stage {last[:12]} is not s2 {inp['s2_policy']['sha256'][:12]}")

    pm = json.loads((t16_out / "prepare" / "data" / "manifest.json").read_text())
    meta_bad, count_bad, prep_bad, census, seeds = [], [], [], {}, []
    pool_prepared, pool_raw, pool_default, per_rec = set(), set(), False, {}
    r0 = d8p.load(R(inp["round0"]["path"]))
    r0_eps = d8p.withheld_episodes(R(inp["r0_withheld"]["path"]))
    r0_keys = d8p.excluded_keys(r0, r0_eps)
    r0_default = any(d8p.DEFAULT_RESET_KEY in d8p._keys(prep.rows_of(r0, n, s, e)) for n, s, e in r0_eps)
    for tag, k, friction, seed, steps, kind in recs:
        seeds.append(seed)
        path = t16_out / "record" / f"{tag}.npz"
        with np.load(path, allow_pickle=False) as z:
            try:
                meta = validate_trace(z)
            except ValueError as e:
                meta_bad.append(f"{tag}: invalid trace: {e}")
                continue
            tr = {key: z[key] for key in z.files if key != "metadata"}
        got = dict(task=meta.get("task"), seed=meta.get("seed"), num_envs=meta.get("num_envs"),
                   num_steps=meta.get("num_steps"), checkpoint_sha256=meta.get("checkpoint_sha256"),
                   git_commit=meta.get("git_commit"), shifted=meta.get("friction_shift") is not None,
                   state_shape=list(tr["state"].shape))
        exp = dict(task=t16.TASK, seed=seed, num_envs=S["envs_record"], num_steps=steps,
                   checkpoint_sha256=stages[k]["sha256"], git_commit=head, shifted=friction != 1.0,
                   state_shape=[steps, S["envs_record"], prep.STATE])
        diff = {key: (got[key], exp[key]) for key in exp if got[key] != exp[key]}
        if diff:
            meta_bad.append(f"{tag}: {diff}")
        c = d8p.probe_counts(tr)
        cj = json.loads((t16_out / "record" / f"{tag}_counts.json").read_text())    # go2_d8_prepare probe-counts
        if cj.get("counts") != c or cj.get("probe_sha256") != file_sha[f"record/{tag}.npz"]:
            count_bad.append(tag)
        census[tag] = dict(stage=k, iteration=stages[k]["iteration"], friction=friction, seed=seed, kind=kind, **c)
        if kind == "fit":
            src = pm["sources"].get(tag)
            if src is None or src["sha256"] != file_sha[f"record/{tag}.npz"] or src["checkpoint_sha256"] != stages[k]["sha256"]:
                prep_bad.append(tag)
            else:
                census[tag].update(withheld=src["counts"]["withheld"], withheld_falls=src["counts"]["withheld_falls"],
                                   withheld_list=str(t16_out / "prepare" / "data" / tag / "withheld.json"))
        keys, rec_default = prepared_keys(tr)
        per_rec[tag] = shared(keys, r0_keys, rec_default, r0_default)
        pool_prepared |= keys
        pool_default |= rec_default
        pool_raw |= raw_keys(tr)
    put("policy", not pol_bad, problems=pol_bad,
        stages={k: dict(iteration=r["iteration"], sha256=r["sha256"]) for k, r in sorted(stages.items())})
    put("metadata", not meta_bad, problems=meta_bad)
    put("counts", not count_bad, mismatch=count_bad, census=census)
    if not pm.get("split_check_ok"):
        prep_bad.append("split_check_ok is false")
    put("prepare", not prep_bad, problems=prep_bad)
    taken = set(t16.RESERVED_SEEDS) | set(EVAL_SEEDS)
    put("seeds", len(set(seeds)) == len(seeds) and not set(seeds) & taken, seeds=sorted(seeds),
        collisions=sorted(set(seeds) & taken))
    put("round0", not any(per_rec.values()), withheld_episodes=len(r0_eps), rows_checked=len(r0_keys),
        shared_rows=per_rec)

    fb = {}
    for label, p in forbid:
        p = R(p)
        digest = sha256(p)
        with np.load(p, allow_pickle=False) as z:
            fk = raw_keys({k: z[k] for k in ("state", "action")})
            try:                                        # descriptive only; older traces may lack JSON metadata
                robot = json.loads(str(z["metadata"])).get("robot")
            except (KeyError, ValueError, AttributeError):
                robot = None
        fb[label] = dict(path=str(p), sha256=digest, robot=robot,
                         same_file=digest in file_sha.values(),
                         shared_rows=None if fk is None else len(fk & pool_raw),
                         note="state/action widths differ from Go2's: no row can be shared" if fk is None else "")
    put("forbid", all(not v["same_file"] and not v["shared_rows"] for v in fb.values()), files=fb)

    if start_model or start_data:
        sm = sha256(R(start_model)) if start_model else None
        sd_keys, sd_rows = d8p.output_keys(R(start_data)) if start_data else (set(), 0)
        n = shared(pool_prepared, sd_keys, pool_default, False)
        put("start", (not start_model_sha or (sm or "").startswith(start_model_sha)) and n == 0,
            model=str(start_model), model_sha256=sm, expected_prefix=start_model_sha, data=str(start_data),
            data_rows=sd_rows, pool_rows_in_start_data=n)
    return dict(protocol="T17 (#17) candidate-pool check", t16_out=str(t16_out), t16_head=head, root=str(root),
                pool_rows_distinct=len(pool_prepared), ok=all(c["ok"] for c in checks.values()), checks=checks)


def _pair(x):
    label, _, path = x.partition("=")
    if not label or not path:
        raise argparse.ArgumentTypeError(f"{x!r}: LABEL=PATH")
    return label, path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--t16-out", type=Path, required=True, help="the T16 launch folder (launch_manifest.json, status/, ...)")
    p.add_argument("--root", type=Path, default=Path("."), help="where the T16 launch ran (its relative paths)")
    p.add_argument("--out", type=Path, required=True, help="fresh folder for pool_check.json")
    p.add_argument("--forbid", type=_pair, action="append", default=[], metavar="LABEL=PATH")
    p.add_argument("--start-model", default=None)
    p.add_argument("--start-model-sha", default=None, help="expected sha256 prefix of --start-model")
    p.add_argument("--start-data", default=None, help="the data folder the start model was fitted on")
    a = p.parse_args(argv)
    if a.out.exists():
        print(f"t17pool: ERROR: {a.out} exists: use a fresh folder")
        return 2
    try:
        res = check_pool(a.t16_out, a.root, a.forbid, a.start_model, a.start_model_sha, a.start_data)
    except (OSError, KeyError, ValueError) as e:
        print(f"t17pool: ERROR: {type(e).__name__}: {e}")
        return 2
    a.out.mkdir(parents=True)
    f = a.out / "pool_check.json"
    f.write_text(json.dumps(res, indent=1))
    for name, c in res["checks"].items():
        detail = {k: v for k, v in c.items() if k not in ("ok", "census", "stages", "recordings")}
        print(f"t17pool: {name:9s} {'ok  ' if c['ok'] else 'FAIL'} {json.dumps(detail)[:400]}")
    for tag, c in res["checks"]["counts"]["census"].items():
        print(f"t17pool: {tag:8s} it {c['iteration']:4d} x{c['friction']:.2f} seed {c['seed']} {c['kind']:5s} "
              f"episodes {c['episodes']} falls {c['startup_falls'] + c['later_falls']} time_outs {c['time_outs']} "
              f"withheld {c.get('withheld', '-')} ({c.get('withheld_falls', '-')} falls)")
    print(f"t17pool: {f} sha256 {hashlib.sha256(f.read_bytes()).hexdigest()[:12]}")
    print(f"t17pool: POOL CHECK: {'PASS' if res['ok'] else 'FAIL'}")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
