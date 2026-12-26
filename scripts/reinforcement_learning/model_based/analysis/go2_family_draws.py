#!/usr/bin/env python3
"""Own-falls family: the real draws of every arm, counted, without a fit (the trainer's --draws-only). CPU only.

For each arm the trainer's main() runs in this process with the options that step_c_fits.sh gives to the arm. Printed: per forecast group the share of
the standard draws that are fall windows of new episodes, recovery windows of new episodes, and fall windows in all (old episodes too), and how
often one new fall is drawn as the last target row. SHARES OK only if, in every arm and group, new fall windows and recovery windows are within 2 % of the
plan, all arms plan the same share of fall windows, and updates, rows and startup draws are the same.
OUT/shares.json names the pools and the trainer; the launcher starts only with an OK for its seed, pools and trainer.

Usage: go2_family_draws.py --family DIR --seed N --h24 PT --norm NPZ --out NEW [--arms "e0 e1 ..."]        Exit: 0 OK, 1 not.
"""
import argparse
import contextlib
import gc
import io
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
MB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(MB), str(MB / "analysis")]
import go2_own_falls_family as fam  # noqa: E402
import go2_t16_horizon_pilot as hp  # noqa: E402

GROUPS, LIMIT = ("1", "4", "8", "24"), 0.02


def draw(pool, arm, seed, h24, norm, out, iterations):
    opts = subprocess.run(["bash", str(MB / "step_c_fits.sh"), "options", arm], env=dict(os.environ, NEW=str(pool / "new.json")), capture_output=True, text=True, check=True).stdout.split()
    sys.argv = ["x", "--data", str(pool / "segments"), "--startup-segments", str(pool / "startup.json"), "--norm", norm, "--init", h24, "--output", str(out / "wm.pt"),
                "--forecast", "24", "--eligible-forecast", "24", "--lr", "1e-4", "--seed", str(seed), "--backward-per-head", *opts,
                "--iterations", str(iterations), "--device", "cpu", "--draws-only"]
    out.mkdir(parents=True)
    with open(out / "draws.log", "w") as log, contextlib.redirect_stdout(log):
        hp.main()
    gc.collect()
    return json.loads((out / "wm.pt.pilot.json").read_text())


def table(runs):
    """(text, faults) of {arm: record}"""
    T, bad, first = ["arm  group  updates  windows | new fall windows  new recovery windows  all fall windows | new falls drawn as last row, times each"], [], None
    for arm, p in runs.items():
        for g in GROUPS:
            n, t, x = p["new_draws"][g], p["groups"][g], p["new_falls"]
            total = sum(n)
            if not total:
                bad.append(f"{arm}, group {g}: nothing drawn")
                continue
            fall, rec, every = n[4] / total, n[2] / total, t["fall_windows"] / total
            T.append(f"{arm:4s} {g:>5s} {t['updates']:8d} {total:8d} | {fall:16.4f}  {rec:20.4f}  {every:16.4f} | {p['drawn_new_falls'][g][0]:5d} {p['drawn_new_falls'][g][1]:9.0f}")
            bad += [f"{arm}, group {g}: {what} {got:.4f}, planned {want:.4f}" for what, got, want in (("fall windows", fall, x), ("recovery windows", rec, hp.NEW_SHARES[2] - x)) if abs(got / want - 1) > LIMIT]
        plan = dict({f"group {g}": round(p["fall_share_group"][g], 9) for g in GROUPS}, **{k: p[k] for k in ("new_falls", "startup_minibatches", "startup_sha256")},
                    **{f"updates {k}": t["updates"] for k, t in p["groups"].items()}, **{f"windows {k}": t["windows"] for k, t in p["groups"].items()})
        first = first or plan
        bad += [f"{arm}: {k} {v}, {first[k]} in the first arm" for k, v in plan.items() if v != first[k]]
    return T, bad


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("--family", "--h24", "--norm", "--out"):
        p.add_argument(x, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--arms", default=" ".join(fam.ARMS))
    p.add_argument("--iterations", type=int, default=300, help="for tests only")
    a = p.parse_args(argv)
    family, out, runs = Path(a.family), Path(a.out), {}
    if fam.main(["check", "--out", a.family]):
        return 1
    import pandas as pd
    for arm in a.arms.split():
        r = draw(family / arm, arm, a.seed, a.h24, a.norm, out / arm, a.iterations)
        new = set(json.loads((family / arm / "new.json").read_text())["tilted"])
        d = pd.read_csv(out / arm / "wm.pt.falls.csv")
        d = d[d["name"].isin(new)]
        r["drawn_new_falls"] = {g: (int((d[f"drawn_{g}"] > 0).sum()), float(d[f"drawn_{g}"].mean())) for g in GROUPS}
        runs[arm] = r
        print(f"drawn: {arm}", flush=True)
    T, bad = table(runs)
    print("\n".join(T))
    keep = ("new_falls", "new_draws", "fall_share_group", "groups", "startup_minibatches", "draws_sha256", "drawn_new_falls")
    (out / "shares.json").write_text(json.dumps(dict(ok=not bad, seed=a.seed, arms=" ".join(runs), family_sha256=fam.P.sha256(family / "family.json"), trainer_sha256=fam.P.sha256(hp.__file__),
                                                     faults=bad, runs={k: {q: r[q] for q in keep} for k, r in runs.items()}), indent=1))
    print("SHARES " + ("OK: the same share of fall windows in every arm and group" if not bad else "STOP: " + "; ".join(bad)))
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
