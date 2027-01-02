#!/usr/bin/env python3
"""The reading of RULE-authors-recipe.md (orders 17.95): START's falls in models from the authors' recipe, beside H24, its twins and the old refits. CPU only, nothing new in the measures:
kept, recovery and walking error are go2_own_data_read.py's, falls shown go2_start_own_falls.py's, the calm limit go2_fixed_checks.py's. Before anything else H24 must give its known numbers; they stand on the private page and are given with --known.
No uncertainty may be read from these models: the five heads are one.

  measure --known KEPT WALKING SHOWN --model NAME=PT ... --norm NPZ --tools DIR --root G --out NEW       NEW/numbers.json. H24 is added by itself; "control:NAME=PT" marks a model of our recipe
  kept    --model NAME=PT ... --norm NPZ --root G --old NPZ --out NEW.json    learned by heart? kept on falls of the training rows and on s2's test falls; no vote
  verdict --controls DIR --models DIR [DIR DIR]                              one folder for each seed, in the order of the fits. Exit 0: the next fit may start or all three are read; 4: stop here
Exit: 0 done, 1 error, 4 no more fit is needed.
"""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
H24 = "from_workstation/Uncertainty-Aware-Robotic-World-Model-Go2/upstream/robotic_world_model/logs/p2/t16_horizon_1205_1533/h24/wm.pt"
SEEDS, FITS = range(7307, 7313), 3
WALK, S2, MORE = 2.85, 0.75, 0.05                                                # the guard: START's walking error, s2's test falls kept, calm limit H24 + 5 points


def need(ok, why):
    if not ok:
        raise ValueError(why)


def load(path, norm):
    import go2_g0_replay as rp
    sd, _, n, _ = rp.load_model(path, norm, "cpu")
    return sd, n


def sets(root):
    """START's six test recordings and s2's test recording, as in the own-data readout"""
    import go2_own_data_read as R
    out = {}
    pools = json.loads((root / "own_data_pools/pools.json").read_text())
    s2 = [r for r in pools["test"] if r["checkpoint_sha256"].startswith(R.P.WALKERS["s2"]) and abs(r["floor"] - R.P.FLOOR) < 1e-6]
    for w, files in dict(START=[root / f"recordings_1224/START_x0.30_seed{s}_test/trace.npz" for s in SEEDS], s2=[r["path"] for r in s2]).items():
        need(files and all(Path(f).is_file() for f in files), f"no test recording of {w}")
        S = R.Set()
        for f in files:
            S.add(R.up.episodes(str(f)), str(f))
        out[w] = S.pack()
    return out


def measure(a):
    import torch
    import go2_fixed_checks as F
    import go2_own_data_read as R
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2)))
    root, out = Path(a.root), Path(a.out)
    need(not out.exists(), f"{out} exists")
    paths = {"H24": str(root / H24), **dict(x.removeprefix("control:").split("=", 1) for x in a.model)}
    data, calm = sets(root), {}
    for w in F.VOTE:
        pools = json.loads((root / "own_data_pools/pools.json").read_text())
        f = root / F.CALM[w] / "trace.npz" if F.CALM[w] else next(r["path"] for r in pools["test"] if r["checkpoint_sha256"][:12] == R.P.WALKERS[w] and abs(r["floor"] - R.P.FLOOR) < 1e-6)
        with np.load(f, allow_pickle=False) as z:
            calm[w] = F.calm_moments({k: z[k] for k in ("state", "action", "done")})
    out.mkdir(parents=True)
    N = {}
    for n, p in paths.items():
        sd, norm = load(p, a.norm)
        x = {w: {k: [float(v[0]), *map(float, np.nanpercentile(v[1:], [2.5, 97.5]))] for k, v in R.score(sd, norm, d).items()} for w, d in data.items()}
        R.start_own({n: p}, str(root / "start_own_falls_1225_134845"), a.tools, a.norm, out)
        t = json.loads((out / f"start_own_falls_{n}/same_moments.json").read_text())["table"]["0.5 s before"]
        N[n] = dict(sha256=R.P.sha256(p), kept=x["START"]["kept"], walking=x["START"]["walking"], recovery=x["START"]["recovery"], s2_kept=x["s2"]["kept"], shown=t["model"]["own"]["p"], shown_ci=t["model"]["own"]["ci"],
                    lean45=t["model45"]["own"]["p"], others={w: t["model"][w]["p"] for w in t["model"] if w != "own"}, calm={w: float((F.replay(sd, norm, *c) > 45).mean()) for w, c in calm.items()}, control=n == "H24" or f"control:{n}={p}" in a.model)
        line = lambda v: f"{v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]"
        q = N[n]
        print(f"{n} {q['sha256'][:12]} | shown {100 * q['shown']:.0f} % | lean reaches 45 degrees {100 * q['lean45']:.0f} % | kept {line(q['kept'])} | walking {line(q['walking'])} | recovery {line(q['recovery'])} | s2 kept {line(q['s2_kept'])} | calm "
              + ", ".join(f"{w} {100 * v:.1f} %" for w, v in q["calm"].items()) + " | " + ", ".join(f"{w} {100 * v:.0f} %" for w, v in q["others"].items()), flush=True)
        if n == "H24":
            need(known(q) == tuple(a.known), "H24 does not give its known numbers: nothing is read")
    (out / "numbers.json").write_text(json.dumps(N, indent=1))


def known(q):
    """H24's three numbers as the page writes them: kept, walking error in degrees, falls shown in %"""
    return round(q["kept"][0], 2), round(q["walking"][0], 2), float(round(100 * q["shown"]))


def heart(a):
    import go2_own_data_read as R
    need(not Path(a.out).exists(), f"{a.out} exists")
    with np.load(a.old) as z:
        ends, T = np.flatnonzero(z["dones"]) + 1, {k: z[k] for k in ("state", "actions", "next_state", "labels")}
    eps = [(T["state"][i:j], T["actions"][i:j], T["next_state"][i:j], True) for i, j in zip([0, *ends[:-1]], ends) if T["labels"][j - 1, -1] > 0.5]
    S, s2, out = R.Set(), sets(Path(a.root))["s2"], {}
    S.add(eps, "old", ("fall",))
    S = S.pack()
    print(f"{len(S['fall']['S'])} falls of the training rows, {len(s2['fall']['S'])} test falls of s2")
    for n, p in (x.split("=", 1) for x in a.model):
        sd, norm = load(p, a.norm)
        out[n] = dict(training=float(R.score(sd, norm, S)["kept"][0]), test=float(R.score(sd, norm, s2)["kept"][0]))
        print(f"{n}: kept on training falls {out[n]['training']:.2f}, on s2's test falls {out[n]['test']:.2f}", flush=True)
    Path(a.out).write_text(json.dumps(out, indent=1))


def guard(x, h24):
    return [*([f"START's walking error {x['walking'][0]:.2f}"] * (x["walking"][0] > WALK)), *([f"s2 kept {x['s2_kept'][0]:.2f}"] * (x["s2_kept"][0] < S2)),
            *(f"calm {w} {100 * v:.1f} %" for w, v in x["calm"].items() if v > h24["calm"][w] + MORE + 1e-9)]


def fits_row(x):
    """{row: can this model stand in it}; a row needs every model. Row 1 also wants the 20 % without the stop"""
    k = x["kept"][0]
    return {1: min(x["shown"], x["lean45"]) >= 0.20 and k >= 0.40, 2: k >= 0.35, 3: x["shown"] <= 0.10 and k <= 0.30}


def verdict(models, h24, fits=FITS):
    """-> (row or None when one more fit runs, {name: missed guard}). Rows from the top. A fit runs only while one of the rows 1 to 3 is possible; the only exception: the first model misses the guard (orders 17.96 A)"""
    bad = {n: g for n, x in models.items() if (g := guard(x, h24))}
    if len(bad) >= 2:
        return "no", bad
    if bad:
        return None if len(models) == 1 else 4, bad
    rows = [r for r in (1, 2, 3) if all(fits_row(x)[r] for x in models.values())]
    return 4 if not rows else rows[0] if len(models) == fits else None, bad


def say(a):
    controls = {n: x for n, x in json.loads((Path(a.controls) / "numbers.json").read_text()).items() if x["control"]}
    need({"H24", "twin A", "twin B", "old 7501", "old 7502", "old 7503"} == set(controls), f"the controls are H24, two twins and three old refits, here {sorted(controls)}")
    models = {}
    for d in a.models:
        new = {n: x for n, x in json.loads((Path(d) / "numbers.json").read_text()).items() if not x["control"]}
        need(len(new) == 1 and not set(new) & set(models), f"{d}: one new model in each folder")
        models.update(new)
    row, bad = verdict(models, controls["H24"])
    for n, x in models.items():
        print(f"{n}: shown {100 * x['shown']:.0f} %, without the stop (lean reaches 45 degrees) {100 * x['lean45']:.0f} %, kept {x['kept'][0]:.2f}" + (f"; GUARD MISSED: {', '.join(bad[n])}" if n in bad else ""))
    if row is None:
        print(f"{len(models)} of {FITS} read: the next fit may run")
        return 0
    print(f"ROW {row} | its sentence stands on the page RULE-authors-recipe.md")
    if row == 2 and all(x["shown"] >= 0.20 and x["kept"][0] >= 0.40 for x in models.values()):
        print("The stop is better, the forecast is not.")
    if len(models) < FITS:
        print("STOP HERE: no further fit")
        return 4
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    modes = dict(measure=(measure, ("norm", "tools", "root", "out")), kept=(heart, ("norm", "root", "old", "out")), verdict=(say, ("controls",)))
    for mode, (_, names) in modes.items():
        s = sub.add_parser(mode)
        for n in names:
            s.add_argument(f"--{n}", required=True)
        if mode == "measure":
            s.add_argument("--known", nargs=3, type=float, required=True, metavar=("KEPT", "WALKING", "SHOWN"))
        if mode == "verdict":
            s.add_argument("--models", nargs="+", required=True)
        else:
            s.add_argument("--model", action="append", default=[])
    a = p.parse_args(argv)
    try:
        return modes[a.mode][0](a) or 0
    except (ValueError, KeyError, OSError) as e:
        print(f"AUTHORS READ STOP: {type(e).__name__}: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
