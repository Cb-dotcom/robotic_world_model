#!/usr/bin/env python3
"""T16 (#16, experiment 5c): N-source startup prepare. Draft 30 Nov 2026; nothing has run on Go2 data.

The D6 / D6b preparation (go2_startup_prepare.prepare_startup) for any number of recordings instead of exactly two.
Each source goes through go2_startup_prepare.prepare_source UNCHANGED (E22 split: 10 % of whole episodes withheld,
seed 101; one reset row in front of every training episode that began at a physical reset; reset-row torque 0 N m
for "zero" = D6b; start blocks with episode-end flags). The pooling below is prepare_startup's, in source order, so
with the two D6 sources (r0 / r0, sh / shift) every data file is the same as prepare_startup's
(tests/test_go2_multistage_prepare.py). go2_startup_prepare.py itself is not changed (the D8 launcher hashes it).

Additions (T16 only):
  split_check.json  go2_d8_prepare's row-key check on the written files: no row of any source's withheld episodes
                    and no row of any --probe recording occurs in segments/, start_data/ or reset_states.npz; the
                    default standing reset row is exempt only where a group holds it as reset rows, never recorded
  go2_norm.npz      with --normalizer fresh: the fitter's compute_normalizer on the pooled training segments (the A3 /
                    D2 rule for a model fitted from scratch), written and hashed before any fit
Startup share q = min(0.5, 256 / mean training-episode rows) over the pooled sources (the D6 rule).

Usage (sources in a fixed order; tag = segment-name prefix, sub = per-source folder):
  go2_multistage_prepare.py --source n1:n1:REC.npz --source f1:f1:REC.npz ... [--probe P.npz ...]
                            --reset-torque zero --normalizer fresh --out OUT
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

import go2_round0_prepare as prep  # noqa: E402
import go2_startup_prepare as sp  # noqa: E402
from pre_reset_transitions import sha256  # noqa: E402

T16_RULE = ("T16: E22 split (fraction %s, seed %s) of every source; each training episode that began at a physical "
            "reset is prefixed by one real row [pre-action reset state, previous action, contact 0, termination 0]; "
            "sources pooled in the listed order; no padding")
T16_START_TEXT = "T16 multi-stage recordings, pooled in source order, with startup prefixes"


def split_check(out, held_out):
    """held_out: [(label, trace path, episodes [(env, first, last)] or None for every row)]. One trace in memory at a
    time (go2_d8_prepare.verify_split loads them all)."""
    import go2_d8_prepare as d8p
    keys, rows = d8p.output_keys(out)
    res = dict(output_rows=rows, output_distinct=len(keys), groups={})
    for label, path, eps in held_out:
        tr = d8p.load(path)
        eps = d8p.all_episodes(tr) if eps is None else eps
        k = d8p.excluded_keys(tr, eps)
        shared = k & keys
        # go2_d8_prepare.verify_split's rule (8b5b78e): exempt the default reset row only when the group holds it as
        # reset rows, never as a recorded transition. Kept here, not refactored there: both launchers hash that file.
        recorded_default = any(d8p.DEFAULT_RESET_KEY in d8p._keys(prep.rows_of(tr, n, s, e)) for n, s, e in eps)
        exempt = set() if recorded_default else {d8p.DEFAULT_RESET_KEY}
        res["groups"][label] = dict(path=str(path), sha256=sha256(path), episodes=len(eps), rows_checked=len(k),
                                    found_in_outputs=len(shared - exempt),
                                    default_reset_row_shared=int(d8p.DEFAULT_RESET_KEY in shared),
                                    default_row_recorded=int(recorded_default))
    res["ok"] = all(g["found_in_outputs"] == 0 for g in res["groups"].values())
    return res


def prepare_multistage(sources, out, frac=0.1, seed=101, reset_torque="zero", probes=(), normalizer=None,
                       rule=T16_RULE, start_text=T16_START_TEXT, whole=()):
    """sources: [(tag, sub, recording path)]; probes: recordings that must not occur in any output; normalizer: None
    (none written) or "fresh"; whole: tags of which no episode is withheld (go2_branch_record.py branches share their
    history rows, so they are split by robot into a train and a probe file before this step)."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"{out} exists")
    if reset_torque not in sp.RESET_TORQUE:
        raise ValueError(f"reset_torque must be one of {sp.RESET_TORQUE}")
    if normalizer not in (None, "fresh"):
        raise ValueError("normalizer must be None or 'fresh'")
    tags, subs = [t for t, _, _ in sources], [s for _, s, _ in sources]
    if len(sources) < 1 or len(set(tags)) != len(tags) or len(set(subs)) != len(subs):
        raise ValueError(f"sources need distinct tags and folders: {tags} {subs}")
    if {"segments", "start_data"} & set(subs):
        raise ValueError("a source folder may not be named segments or start_data")
    if set(whole) - set(tags):
        raise ValueError(f"no such source tag: {sorted(set(whole) - set(tags))}")
    src_sha = [sha256(p) for _, _, p in sources]
    if len(set(src_sha)) != len(src_sha) or {sha256(p) for p in probes} & set(src_sha):
        raise ValueError("a recording is listed twice, or a probe is one of the fitting sources")
    out.mkdir(parents=True)
    src = {tag: sp.prepare_source(path, out / sub, tag, 0.0 if tag in whole else frac, seed, reset_torque)
           for tag, sub, path in sources}
    seg = out / "segments"
    seg.mkdir()
    lines, startup = ["name,steps,rows,num_envs"], []
    for tag, sub, _ in sources:
        for name, n in src[tag]["manifest"]:
            (seg / f"{name}.csv").write_bytes((out / sub / "segments" / f"{name}.csv").read_bytes())
            lines.append(f"{name},{n},{n},1")
        startup += src[tag]["startup"]
    (seg / "manifest.csv").write_text("\n".join(lines) + "\n")
    (out / "startup.json").write_text(json.dumps(dict(segments=startup, rule="first row = physical reset row"), indent=1))
    start = out / "start_data"
    start.mkdir()
    files, rows, min_rows = 0, 0, None
    for _, sub, _ in sources:
        for f in sorted((out / sub / "start_data").glob("state_action_data_*.csv"), key=lambda p: int(p.stem.rsplit("_", 1)[1])):
            data = f.read_bytes()
            (start / f"state_action_data_{files}.csv").write_bytes(data)
            n = data.count(b"\n")
            rows += n
            min_rows = n if min_rows is None else min(min_rows, n)
            files += 1
    r = {k: np.concatenate([src[t]["resets"][k] for t in tags]) for k in ("state", "previous_action", "env", "row")}
    r["source"] = np.concatenate([np.full(len(src[t]["resets"]["env"]), i, np.int8) for i, t in enumerate(tags)])
    with (out / "reset_states.npz").open("xb") as f:
        np.savez(f, **r)
    episodes = sum(s["counts"]["training"] for s in src.values())
    ep_rows = sum(s["counts"]["training_episode_rows"] for s in src.values())
    mean_len = ep_rows / max(episodes, 1)
    q = min(sp.Q_CAP, sp.IMAGINED_EPISODE_STEPS / mean_len)
    (start / "start_data.json").write_text(json.dumps(dict(
        rows=rows, files=files, min_file_rows=int(min_rows), episodes=episodes,
        layout="next_state 45 (a reset row holds the pre-action reset state), action 12, contact 8, episode-end flag 1",
        sources=start_text), indent=1))
    held = [(f"{sub}_withheld", path, [(d["env"], d["first"], d["last"])
                                       for d in json.loads((out / sub / "withheld.json").read_text())])
            for _, sub, path in sources] + [(f"probe_{i}_all_rows", p, None) for i, p in enumerate(probes)]
    check = split_check(out, held)
    (out / "split_check.json").write_text(json.dumps(check, indent=1))
    outputs = dict(segments_manifest_sha256=sha256(seg / "manifest.csv"), startup_json_sha256=sha256(out / "startup.json"),
                   reset_states_sha256=sha256(out / "reset_states.npz"),
                   start_data_json_sha256=sha256(start / "start_data.json"))
    outputs.update({f"{sub}_withheld_sha256": sha256(out / sub / "withheld.json") for _, sub, _ in sources})
    outputs["split_check_sha256"] = sha256(out / "split_check.json")
    norm = None
    if normalizer == "fresh":
        from fit_world_model_go2_pilot_segments import compute_normalizer, read_segments
        segs, _, _ = read_segments(seg, prep.STATE, prep.ACTION, 0, prep.CONTACT, prep.TERM)
        sm, ss, am, as_ = (t.reshape(-1).numpy() for t in compute_normalizer(segs, prep.STATE, prep.ACTION))
        with (out / "go2_norm.npz").open("xb") as f:
            np.savez(f, state_mean=sm, state_std=ss, action_mean=am, action_std=as_)
        outputs["go2_norm_sha256"] = sha256(out / "go2_norm.npz")
        norm = "fresh: compute_normalizer on the pooled training segments (reset rows included)"
    result = dict(
        rule=rule % (frac, seed) if "%s" in rule else rule,
        sources={t: dict(path=s["source"], sha256=s["source_sha256"], checkpoint_sha256=s["checkpoint_sha256"],
                         counts=s["counts"]) for t, s in src.items()},
        reset_torque=reset_torque, segments=len(lines) - 1, startup_segments=len(startup), reset_states=int(len(r["env"])),
        mean_training_episode_rows=mean_len, startup_reset_share=q,
        startup_reset_share_rule=f"q = min({sp.Q_CAP}, {sp.IMAGINED_EPISODE_STEPS} / mean training-episode rows)",
        outputs=outputs, code_sha256=sha256(__file__),
        source_order=[dict(tag=t, sub=s, source_index=i) for i, (t, s, _) in enumerate(sources)],
        probes=[dict(path=str(p), sha256=sha256(p)) for p in probes], normalizer=norm, split_check_ok=check["ok"])
    if whole:
        result["nothing_withheld_from"] = sorted(whole)
    (out / "manifest.json").write_text(json.dumps(result, indent=1))
    if not check["ok"]:
        raise ValueError(f"held-out rows found in the outputs: {check['groups']}")
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", action="append", required=True, metavar="TAG:SUB:PATH")
    p.add_argument("--probe", action="append", default=[], type=Path, help="never fitted; checked absent from outputs")
    p.add_argument("--no-withhold", action="append", default=[], metavar="TAG",
                   help="fit every episode of this source (branches_train.npz; give branches_probe.npz as --probe)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reset-torque", choices=sp.RESET_TORQUE, default="zero", help="D6b: zero")
    p.add_argument("--normalizer", choices=("fresh", "none"), default="fresh",
                   help="fresh: write go2_norm.npz from the pooled training segments; none: the fit uses another one")
    a = p.parse_args(argv)
    sources = []
    for s in a.source:
        tag, sub, path = s.split(":", 2)
        sources.append((tag, sub, Path(path)))
    r = prepare_multistage(sources, a.out, reset_torque=a.reset_torque, probes=a.probe,
                           normalizer=None if a.normalizer == "none" else "fresh", whole=a.no_withhold)
    for t, s in r["sources"].items():
        c = s["counts"]
        print(f"[t16-prepare] {t}: {c['training']} training episodes ({c['training_falls']} falls), {c['withheld']} "
              f"withheld; {c['with_reset_row']} with a reset row; segments {c['segments']}; startup-window falls "
              f"{c['falls_in_startup_windows']}")
    print(f"[t16-prepare] {r['segments']} segments ({r['startup_segments']} startup), reset states {r['reset_states']}; "
          f"mean training episode {r['mean_training_episode_rows']:.1f} rows -> q = {r['startup_reset_share']:.4f}; "
          f"normalizer {r['normalizer']}; split check {'ok' if r['split_check_ok'] else 'FAILED'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
