#!/usr/bin/env python3
"""The twins of H24 (orders 17.19 C): input check, time left, recipe check and readout. CPU only. go2_twin.sh trains them.

  inputs --h24 PT --data DIR --norm NPZ --cal NPZ --probe NPZ [--round0 NPZ --withheld JSON --manifest JSON]
         every file by its hash. The 2,660 training files by the hashes that H24 itself carries (provenance of its first step).
  left   --out DIR --timing DIR        seconds until the twin is ready, from the two short timing runs and the saved states
  recipe --h24 PT --twin PT --seed N   the options, data and code of a finished twin against those written in H24
  read   --twin NAME=PT[,QUALIFY.json] ... --h24 PT --norm NPZ --pools DIR --start-own-falls DIR --tools DIR --out NEW

A TWIN COUNTS (17.19 C) only if it keeps s2's falls at 0.84 or more (go2_own_data_read.py: 8 own steps, 10 rows before the fall, s2's test
recording) and passes H24's own check of 5 December (go2_d2_qualify.py: Q1, Q1b, Q2 and Q3).
FIRST QUESTION  falls of START alone from its own 68 fall moments, 0.5 s before, in each twin (go2_start_own_falls.py; the simulator half exists):
  at least 50 % in both     START uses errors that only H24 has
  at most 20 % in both      the old data do not hold START's falls
  otherwise, or one twin    not decided
Exit: 0 done, 1 error or a check that failed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

PINS = dict(h24="7393a4f2b1d6", norm="379d11fc16f5", cal="62e204297c5c", probe="0acfd1b153f0", round0="3e7ce462", startup="e523bf96e99b")
SEEDS, STEP1, STEP3, REST = dict(A=8101, B=8102), 2000, 300, 900      # REST: loading the data, the stop retrain (about 200 s), a rest, the check
KEPT, HIGH, LOW = 0.84, 0.50, 0.20
# what a twin may change in the first step: the seed, where files lie, how often it saves, and the memory-saving form of the same gradient
MAY = {"seed", "data", "output", "norm_stats", "startup_segments", "save_interval", "resume_state", "backward_per_head"}
SAME = ("forecast", "eligible_forecast", "startup_forecast", "history", "standard_windows", "skipped_short_segments", "startup_windows", "startup_shapes",
        "startup_p", "iterations", "num_mini_batches", "mini_batch_size", "lr", "max_grad_norm", "norm_sha256", "startup_segments_sha256", "frozen_aux_parameters")
OFF = dict(event_weight=None, fall_share=None, forecast_groups=None, match_target_rows=None, new_segments_sha256=None, open_spread=None, reach_fall=False, state_loss="mse", draws_only=False)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checkpoint(path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=False)


def inputs(a):
    for k, path in dict(h24=a.h24, norm=a.norm, cal=a.cal, probe=a.probe, startup=f"{a.data}/startup.json", **({"round0": a.round0} if a.round0 else {})).items():
        if not sha(path).startswith(PINS[k]):
            raise SystemExit(f"{path} is not {k} ({PINS[k]})")
    if a.round0 and sha(a.withheld) != json.loads(Path(a.manifest).read_text())["inputs"]["r0_withheld"]["sha256"]:
        raise SystemExit(f"{a.withheld} is not the list that T16 used")
    prov, folder = checkpoint(a.h24)["provenance"], Path(a.data) / "segments"
    if (folder / "manifest.csv").read_text() != prov["manifest_csv"]:
        raise SystemExit(f"{folder}/manifest.csv is not H24's")
    bad = [d["name"] for d in prov["data_files"] if not (folder / f"{d['name']}.csv").is_file() or sha(folder / f"{d['name']}.csv") != d["sha256"]]
    if bad:
        raise SystemExit(f"{len(bad)} of {len(prov['data_files'])} training files are missing or differ: {bad[:3]}")
    print(f"inputs OK: H24, normalizer, start list, calibration, probe{', round 0' if a.round0 else ''}, {len(prov['data_files'])} training files by H24's own hashes")


def saved(folder):
    """Updates that a restart keeps: all when the step is done, else those of the saved state."""
    if (folder / "done").exists():
        return None
    return int(checkpoint(folder / "state.pt")["it"]) if (folder / "state.pt").exists() else 0


def left(a):
    out, t = Path(a.out), Path(a.timing)
    one = float(re.findall(r"\(([\d.]+)s/it\)", (t / "fit.log").read_text())[-1])
    three = json.loads((t / "h24/wm.pt.pilot.json").read_text())["s_per_it"]
    n1, n3 = (0 if (n := saved(out / d)) is None else total - n for d, total in (("fit", STEP1), ("h24", STEP3)))
    s = round(n1 * one + n3 * three + REST)
    print(f"step 1: {one:.2f} s per update, {n1} updates left; step 3: {three:.2f} s per update, {n3} left; {REST} s for the rest")
    print(f"LEFT {s}")


def differences(h, t, seed):
    """Everything in which the twin's record t differs from H24's record h, apart from what a twin may change."""
    bad = [f"step 1 {k}: {h['args'].get(k)} / {t['args'].get(k)}" for k in sorted((set(h["args"]) | set(t["args"])) - MAY) if h["args"].get(k) != t["args"].get(k)]
    files = lambda p: [(d["name"], d["sha256"]) for d in p["data_files"]]
    bad += ["the training files"] * (files(h) != files(t))
    bad += [k for k in ("total_rows", "num_windows", "termination_pos_weight_used", "init_mode", "ensemble_size", "saved_iter", "b3_reset_per_head", "stop_retrain", "stop_retrain_calibration_sha256")
            if h[k] != t.get(k)]
    bad += [f"rsl_rl {t['rsl_rl_git']['commit']}"] * (h["rsl_rl_git"]["commit"] != t["rsl_rl_git"]["commit"])
    x, y = h["t16_horizon_pilot"], t["t16_horizon_pilot"]
    bad += [f"step 3 {k}: {x[k]} / {y.get(k)}" for k in SAME if x[k] != y.get(k)] + [f"step 3 {k}: {y[k]}" for k, v in OFF.items() if y[k] != v]
    bad += [f"seeds {t['seed']} and {y['seed']}, not {seed}"] * ((t["seed"], y["seed"]) != (seed, seed)) + ["the draws are H24's"] * (x["draws_sha256"] == y["draws_sha256"])
    return bad


def recipe(a):
    h, t = checkpoint(a.h24)["provenance"], checkpoint(a.twin)["provenance"]
    bad = differences(h, t, a.seed)
    if bad:
        raise SystemExit("NOT H24's recipe: " + "; ".join(bad))
    print(f"recipe OK: as H24 in all options and data; seed {a.seed}; stop weight {t['stop_retrain_pos_weight']:g} (H24 {h['stop_retrain_pos_weight']:g}, chosen by the same rule); twin {sha(a.twin)[:12]}")


def reading(kept, passed, start):
    """kept, passed (None = the check is missing), start: {A, B: value}. The lines of 17.19 C."""
    out, counts = [], []
    for n in SEEDS:
        if n not in kept:
            out.append(f"twin {n}: missing")
            continue
        why = [f"s2 kept {kept[n]:.2f}, under {KEPT}"] * (kept[n] < KEPT) + ["H24's check of 5 December is missing"] * (passed[n] is None) + ["it fails H24's check of 5 December"] * (passed[n] is False)
        counts += [n] * (not why)
        out.append(f"twin {n}: " + ("COUNTS" if not why else "DOES NOT COUNT: " + ", ".join(why)))
    if len(counts) < 2:
        say = f"NOT DECIDED ({len(counts)} of 2 twins count)"
    elif all(start[n] >= HIGH - 1e-9 for n in SEEDS):
        say = "START uses errors that only H24 has"
    elif all(start[n] <= LOW + 1e-9 for n in SEEDS):
        say = "The old data do not hold START's falls, so every model misses them. Own data are needed"
    else:
        say = "NOT DECIDED"
    return out + ["FIRST QUESTION: " + say]


def read(a):
    import torch
    import go2_g0_replay as rp
    import go2_own_data_read as R
    import go2_start_own_falls as so
    torch.set_num_threads(2)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists")
    if not (sha(a.h24).startswith(PINS["h24"]) and sha(a.norm).startswith(PINS["norm"])):
        raise SystemExit("not H24 or not its normalizer")
    paths, passed, h = {"H24": a.h24}, {}, checkpoint(a.h24)["provenance"]
    for x in a.twin:
        name, src = x.split("=", 1)
        pt, _, q = src.partition(",")
        bad = differences(h, checkpoint(pt)["provenance"], SEEDS[name])
        if bad:
            raise SystemExit(f"twin {name} is not H24's recipe: " + "; ".join(bad))
        q = json.loads(Path(q).read_text()) if q else None
        if q and q["wm_sha256"] != sha(pt):
            raise SystemExit(f"the check of twin {name} belongs to another model")
        paths[name], passed[name] = pt, q and bool(q["results"]["rules"]["D2_pass"])
    pools = json.loads((Path(a.pools) / "pools.json").read_text())
    s2 = R.Set()
    for r in pools["test"]:
        if r["checkpoint_sha256"].startswith(R.P.WALKERS["s2"]) and abs(r["floor"] - R.P.FLOOR) < 1e-6:
            if sha(r["path"]) != r["sha256"]:
                raise SystemExit(f"{r['path']} changed")
            s2.add(R.up.episodes(r["path"]), r["sha256"][:12], ("fall",))
    s2, kept = s2.pack(), {}
    for n, path in paths.items():
        sd, _, norm, _ = rp.load_model(path, a.norm, "cpu")
        kept[n] = R.score(sd, norm, s2)["kept"]
    out.mkdir(parents=True)
    R.start_own(paths, a.start_own_falls, a.tools, a.norm, out)
    table = {n: json.loads((out / f"start_own_falls_{n}/same_moments.json").read_text())["table"] for n in paths}
    pc = lambda v: f"{100 * v['p']:.0f} [{100 * v['ci'][0]:.0f}, {100 * v['ci'][1]:.0f}]"
    T = [f"THE TWINS OF H24 (orders 17.19 C). Models: " + ", ".join(f"{n} {sha(p)[:12]}" for n, p in paths.items()),
         f"s2's falls kept, 8 own steps, {len(s2['fall']['S'])} test falls [95 %, whole episodes]; a twin needs {KEPT}"]
    T += ["  {:3s} {:.3f} [{:.2f}, {:.2f}]".format(n, v[0], *np.nanpercentile(v[1:], [2.5, 97.5])) for n, v in kept.items()]
    for k in so.KINDS:
        x = table["H24"][k]
        T.append(f"FALLS WITHIN 50 STEPS from START's own falls, {k} ({x['moments']} moments), %: simulator | " + " | ".join(f"in {n}" for n in paths) + (" (this one enters the reading)" if k == so.KINDS[0] else " (no verdict)"))
        T += [f"  {so.title(w):16s} {pc(x['sim'][w])} | " + " | ".join(pc(table[n][k]["model"][w]) for n in paths) for w in so.WALKERS]
    say = reading({n: float(v[0]) for n, v in kept.items() if n != "H24"}, passed, {n: table[n][so.KINDS[0]]["model"]["own"]["p"] for n in paths})
    print("\n".join(T + say))
    (out / "twins.txt").write_text("\n".join(T + say) + "\n")
    (out / "twins.json").write_text(json.dumps(dict(models={n: dict(path=str(p), sha256=sha(p)) for n, p in paths.items()}, kept_s2={n: [float(v[0]), *map(float, np.nanpercentile(v[1:], [2.5, 97.5]))] for n, v in kept.items()},
                                                    passed=passed, table=table, reading=say, tool_sha256=sha(__file__)), indent=1))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    for mode, need, may in (("inputs", ("h24", "data", "norm", "cal", "probe"), ("round0", "withheld", "manifest")), ("left", ("out", "timing"), ()),
                            ("recipe", ("h24", "twin", "seed"), ()), ("read", ("h24", "norm", "pools", "start-own-falls", "tools", "out"), ())):
        s = sub.add_parser(mode)
        for n in need + may:
            s.add_argument(f"--{n}", required=n in need, type=int if n == "seed" else str)
        if mode == "read":
            s.add_argument("--twin", action="append", required=True, help="A=<wm.pt>,<d2_qualify.json> and B=...")
    a = p.parse_args(argv)
    dict(inputs=inputs, left=left, recipe=recipe, read=read)[a.mode](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
