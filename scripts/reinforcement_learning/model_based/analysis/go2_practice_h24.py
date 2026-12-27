#!/usr/bin/env python3
"""The control of the practice tests (orders 17.45 C): START practises in H24 itself, three walkers, same recipe, training seeds and test recordings as
practice in the e0 models. START's and e0's recordings and e0's walkers come from the finished practice in e0. go2_practice.py does the work; here are only
the other arms, the plan, the check of H24's new stop layer and the READING. CPU only.

  plan     as go2_practice.py; e0's trainings are copied from the finished run (--source), the three new ones use H24 with the stop layer in --stop
  stop     checks H24 with its new stop layer: H24's weights are untouched, only stop layers changed, same tool settings and data as for e0, reload matches
  adopt    takes e0's trainings and the recordings of START and e0 from the finished practice in e0
  trained, tests, read, own    as go2_practice.py

READING, the first line that fits; H = falls of the three H24 walkers on x0.30
  Not interpretable       a walker or START missing, or an H24 walker misses a guard (speed ratio 0.80, tracking START - 0.030, both floors)
  The data in e0 ...      H at least 32, and more than e0 in 3 of 3 pairs
  Practice alone ...      H at most 20
  Not decided             otherwise
Normal floor and speed error: printed, no vote.
"""
import argparse
import json
from pathlib import Path
import sys

import go2_practice as gp
from go2_practice import NORMAL, RATIO_MIN, SLIP, START_SHA, TRACK_LOSS, need, load, sha256

gp.ARMS = {"h24": 4, "e0": 3}                                                  # arm 1, arm 2: last digit of the run number; e0 as in its own test
DATA, ALONE, OPEN, MISSED = ("The data in e0 make the walker safer, although the model hardly shows its falls", "Practice alone brings most of it", "Not decided", "Not interpretable")
MANY, FEW = 32, 20
SAME = ("protocol", "calibration_sha256", "training_rows", "training_positive_rows", "steps", "batch", "lr", "analysis_sha256")      # option1.json: tool, data, settings


def stop(a):
    import numpy as np
    import torch
    import go2_g0_replay as rp
    import go2_stop_retrain as sr
    from go2_d2_qualify import probe_episodes
    d = Path(a.stop)
    rec, model = load(d / "option1.json"), d / "wm_stop.pt"
    need(sha256(a.wm).startswith(a.sha) and rec["wm_sha256"] == sha256(a.wm), "the stop layer was made for another model")
    need(rec["model_sha256"] == sha256(model), "the written model is not the recorded one")
    for f in a.like:
        bad = [k for k in SAME if rec[k] != load(f)[k]]
        need(not bad, f"not made like {f}: {bad}")
    x, y = (torch.load(f, map_location="cpu", weights_only=False)["system_dynamics_state_dict"] for f in (a.wm, model))
    changed = [k for k in x if not torch.equal(x[k], y[k])]
    need(set(x) == set(y) and changed and all("termination_layers" in k for k in changed), f"other layers changed: {changed[:3]}")
    sd, _, norm, _ = rp.load_model(str(model), a.norm, "cpu")
    with np.load(a.calibration, allow_pickle=False) as z:
        eps = probe_episodes({k: z[k] for k in z.files if k != "metadata"}, norm)
    got, want = sr.score([h.termination_layers for h in sd.auxiliary_heads], eps, sd, "cpu"), next(r for r in rec["candidates"] if r["w"] == rec["chosen_w"])
    need(max(abs(got[k] - want[k]) for k in ("detection", "false_stop")) <= 0.01, "the reloaded model scores differently")
    (d / "reload_ok").touch()
    print(f"STOP LAYER OK {rec['model_sha256'][:12]}: weight {rec['chosen_w']:g}, detection {got['detection']:.3f}, false stops {got['false_stop']:.3f}")


def plan(a):
    import contextlib
    import go2_zero_eval as ze
    with contextlib.redirect_stdout(sys.stderr):                               # stdout is the plan
        ze.check_inputs(a.h24, a.t16_data, a.start_data, a.asset, a.pose_ref)
    need(sha256(a.start).startswith(START_SHA), f"{a.start} is not START ({START_SHA})")
    q, Q, d = load(Path(a.t16_data) / "manifest.json")["startup_reset_share"], load(Path(a.source) / "list.json"), Path(a.stop)
    need(q == gp.SHARE, f"the share of reset starts is {q}, not {gp.SHARE}")
    rec, model = load(d / "option1.json"), d / "wm_stop.pt"
    need((d / "reload_ok").is_file() and rec["wm_sha256"] == sha256(a.h24) and rec["model_sha256"] == sha256(model), "H24's stop layer is not checked")
    old = [t for t in Q["trainings"] if t["arm"] == "e0"]
    need([(t["fit_seed"], t["ppo_seed"]) for t in sorted(old, key=lambda t: t["fit_seed"])] == list(zip(gp.FIT_SEEDS, gp.PPO_SEEDS)), "the finished run does not hold the three e0 walkers")
    new = [dict(name=f"h24_s{s}", arm="h24", fit_seed=s, ppo_seed=p, run=10 * s + gp.ARMS["h24"], model=str(model.resolve()), model_sha256=sha256(model)) for s, p in zip(gp.FIT_SEEDS, gp.PPO_SEEDS)]
    print(json.dumps(dict(start=str(Path(a.start).resolve()), start_sha256=sha256(a.start), h24_sha256=sha256(a.h24), updates=gp.UPDATES, startup_share=gp.SHARE,
                          trainings=new + old, left_out={}, use="test", recordings=gp.RECORDINGS, tool_sha256=[sha256(__file__), sha256(gp.__file__)]), indent=1))


def reading(W, seeds=gp.FIT_SEEDS):
    names = ["START", *(f"{arm}_s{s}" for s in seeds for arm in gp.ARMS)]
    if any(f not in W.get(n, {}) for n in names for f in (SLIP, NORMAL)):
        return MISSED, ["a walker or START is not complete"]
    h, e = ([W[f"{arm}_s{s}"][SLIP]["falls"] for s in seeds] for arm in gp.ARMS)
    bad = []
    for n in (f"h24_s{s}" for s in seeds):
        for f in (SLIP, NORMAL):
            x, low = W[n][f], W["START"][f]["tracking"] - TRACK_LOSS
            if x["speed_ratio"] < RATIO_MIN:
                bad.append(f"GUARD MISSED: {n} {f}: speed ratio {x['speed_ratio']:.3f}, at least {RATIO_MIN:.2f} needed")
            if x["tracking"] < low - 1e-12:
                bad.append(f"GUARD MISSED: {n} {f}: tracking {x['tracking']:.4f}, at least {low:.4f} needed")
    more = sum(a > b for a, b in zip(h, e))
    why = [f"H24 walkers {sum(h)} falls, e0 walkers {sum(e)}; H24 more in {more} of 3 pairs", *(bad or ["all guards are met"]),
           *(f"no vote: speed error {f}: H24 {x:.4f}, e0 {y:.4f} m/s" for f, (x, y) in gp.errors(W, seeds).items()),
           f"no vote: falls on the normal floor: H24 {[W[f'h24_s{s}'][NORMAL]['falls'] for s in seeds]}, e0 {[W[f'e0_s{s}'][NORMAL]['falls'] for s in seeds]}, START {W['START'][NORMAL]['falls']}"]
    if bad:
        return MISSED, why
    if sum(h) >= MANY and more == 3:
        return DATA, why
    return (ALONE if sum(h) <= FEW else OPEN), why


gp.reading = reading


def read(a):
    print("arm 1 = h24, arm 2 = e0")
    gp.read(a)
    print("imagined falls after the first second | first 50 updates | last 50")
    for n, t in load(Path(a.out) / "practice.json")["imagined"].items():
        late = [sum(v[0] - v[1] for v in t[p].values()) for p in ("first 50 updates", "last 50 updates")]
        print(f"{n} | {late[0]} | {late[1]}")


def own(a):
    gp.own(a)
    print("Line 5, for h24: this model holds no new falls; the 154 falls only train its stop layer")


def main(argv=None):
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = pa.add_subparsers(dest="mode", required=True)
    for mode, names in dict(plan=("start", "h24", "t16-data", "start-data", "asset", "pose-ref", "stop", "source"), stop=("stop", "wm", "norm", "calibration"), adopt=("out", "source"),
                            trained=("out", "name"), tests=("out",), read=("out",), own=("out", "norm", "tools")).items():
        s = sub.add_parser(mode)
        for n in names:
            s.add_argument(f"--{n}", required=True)
        if mode == "stop":
            s.add_argument("--like", nargs="+", required=True)
            s.add_argument("--sha", default=gp.H24_SHA)                        # another model only in the test
    a = pa.parse_args(argv)
    try:
        dict(plan=plan, stop=stop, adopt=gp.adopt, trained=gp.trained, tests=gp.tests, read=read, own=own)[a.mode](a)
        return 0
    except (ValueError, KeyError, OSError) as e:
        print(f"PRACTICE {a.mode}: FAIL: {e if isinstance(e, ValueError) else repr(e)}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
