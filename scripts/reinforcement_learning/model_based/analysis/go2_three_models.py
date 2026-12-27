#!/usr/bin/env python3
"""Do three separately trained models warn of START's falls with 1 kg on its left side? (T40, orders 17.32 D, 17.33, 17.34, RULE-side-load-three-models.md). CPU only.

MOMENTS  every new forward or sideways command of any size (the simulator changes the turning command all the time, so it does not count), 32 rows or more after a
         start, and 75 steps (1.5 s) after it without another new command, a time-out or the end of the recording. Falls soon after a start are not in this test.
LABEL    a real fall within these 75 steps.
SIGNAL   START acts alone for 75 steps in each of the three models in turn (32 recorded rows before; each head walks its own path, as in the command test). At every
         step all three models predict from the same rows. The project's spread formula runs over their three means (each the mean of its five heads); highest value
         on a path, mean over the five heads and the three models.
CUE      old and new command, their difference and size, and the state before; learned on the development recording only. Two learners (boosted trees, logistic
         regression); the one with the higher AUROC there, whole robots left out, is taken before a test recording is read.
READING  AUROC of the signal minus AUROC of the cue, both test recordings together, whole robots drawn again 2,000 times. At least +0.05 and lower bound above 0:
         "warns better than the cue". Else "not shown". Under 40 usable falls: not decided.

  dev   --dev NPZ                                                            under 15 usable falls: STOP, the test recordings are not made (exit 3)
  test  --dev NPZ --test NPZ NPZ --model H24=PT --model A=PT --model B=PT --norm NPZ --tools DIR --out NEW.json
Exit: 0 done, 1 refused or an error, 3 the development recording says stop.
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
import go2_small_gate as sg  # noqa: E402
fc, sm, st, up, H, AFTER = sg.fc, sg.sm, sg.st, sg.up, sg.H, sg.AFTER

SEEDS, KG, COMMAND_S = dict(dev=(7454,), test=(7455, 7456)), 1.0, 4.0
MIN_DEV, MIN_TEST, BAR, DRAWS, FOLDS = 15, 40, 0.05, 2000, 5
PINNED = {"H24": "7393a4f2b1d6", "A": "b06c0d70b95d"}


def need(ok, why):
    if not ok:
        raise ValueError(why)


def picks(z):
    """[(row, robot, fell, steps to the fall)] of the moments"""
    c, done, out = z["command"][..., :2].astype(float), z["done"], z["time_out"]
    fell, T = z["terminated"] & ~out, len(done)
    new = np.zeros_like(done)
    new[1:] = (np.abs(c[1:] - c[:-1]).max(-1) > 1e-3) & ~done[:-1]
    got = []
    for t, e in zip(*np.nonzero(new)):
        if t < H or done[t - H:t, e].any():
            continue
        end = np.flatnonzero(done[t:t + AFTER, e])
        last = t + (end[0] if len(end) else AFTER - 1)                           # the last row that belongs to this moment
        if last >= T or new[t + 1:last + 1, e].any() or len(end) and not fell[last, e]:
            continue
        got.append((int(t), int(e), bool(len(end)), int(last - t)))
    return got


def moments(path, name):
    with np.load(st.allowed(path), allow_pickle=False) as f:
        z = {k: f[k] for k in f.files if k != "metadata"}
        meta = json.loads(str(f["metadata"]))
    q = picks(z)
    need(q, f"{path}: no moment")
    t, e = np.array([x[0] for x in q]), np.array([x[1] for x in q])
    back = t[:, None] + np.arange(-H, 1)
    old, new = z["command"][t - 1, e, :3].astype(float), z["command"][t, e, :3].astype(float)
    before = z["state"][t - 1, e]
    m = dict(hist_state=z["next_state"][back[:, :-1], e[:, None]], hist_action=z["action"][back, e[:, None]], command=z["command"][t, e], fell=np.array([x[2] for x in q]),
             steps=np.array([x[3] for x in q]), robot=np.array([f"{name}/{x}" for x in e]), tilt=up.tilt(before), side=new[:, 1],
             cue=np.c_[old, new, new - old, np.linalg.norm((new - old)[:, :2], axis=1), before])
    return m, meta, {k: z[k][600:632] for k in ("policy_observation", "action", "state", "previous_action", "command")}


def checked(path, seeds):
    m, meta, rows = moments(path, Path(path).stem)
    load = meta.get("side_load") or {}
    need(meta["checkpoint_sha256"].startswith(fc.so.START), f"{path}: not START")
    need(load.get("verified") and load["load_kg"] == KG and load["left_m"] == 0.1, f"{path}: not 1 kg, 0.10 m to the left")
    need(meta["seed"] in seeds and meta["command_resampling_s"] == [COMMAND_S] * 2 and not meta.get("friction_shift"), f"{path}: another seed, command time or floor than planned")
    return m, meta, rows


def auc(v, y, w=None):
    return sm.p3.auc(np.asarray(v, float), y, w)


def learners():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return {"trees": lambda: HistGradientBoostingClassifier(max_iter=100, learning_rate=.08, max_leaf_nodes=15, l2_regularization=1., random_state=0, early_stopping=False),
            "logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"))}


def learn_cue(d):
    """(name, learner fitted on all of the development recording, {name: AUROC with whole robots left out})"""
    names, by = np.unique(d["robot"], return_inverse=True)
    fold = np.random.default_rng(0).permutation(len(names))[by] % FOLDS
    score = {}
    for n, new in learners().items():
        p = np.zeros(len(by))
        for k in range(FOLDS):
            on = fold != k
            need(d["fell"][on].any(), "a part of the development recording has no fall")
            p[~on] = new().fit(d["cue"][on], d["fell"][on]).predict_proba(d["cue"][~on])[:, 1]
        score[n] = float(auc(p, d["fell"]))
    best = max(score, key=score.get)
    return best, learners()[best]().fit(d["cue"], d["fell"]), score


def spread_on_path(models, drive, norm, m, act, L):
    """START alone in models[drive]: per moment (spread over the models, own five heads' spread, highest tilt, share of the heads that fall)"""
    import torch
    from go2_c0_check import ppo_spread
    from go2_g0_replay import all_heads
    sd, others = models[drive], [x for n, x in models.items() if n != drive]
    sc = lambda x, k: ((x - norm[f"{k}_mean"]) / norm[f"{k}_std"]).astype(np.float32)
    S, A, cmd = sc(m["hist_state"], "state"), sc(m["hist_action"], "action").copy(), m["command"][:, :3].astype(np.float64)
    f, E, out = sm.noisy(act, norm, np.random.default_rng(1506)), len(sd.state_heads), []
    A[:, H] = f(S[:, H - 1], A[:, H - 1], cmd.astype(np.float32))
    for i in range(0, len(S), sg.BATCH):
        own, five = st.Heads(sd, L), []
        for x in others:
            x.reset()

        def heads(xs, xa):
            means, u = own(xs, xa)
            five.append(np.asarray(u))
            with torch.no_grad():
                three = [torch.as_tensor(np.asarray(means)).mean(0), *(all_heads(x, torch.from_numpy(np.ascontiguousarray(xs)), torch.from_numpy(np.ascontiguousarray(xa)))[0].mean(0) for x in others)]
            return means, ppo_spread(torch.stack(three)).numpy()
        part = range(i, min(i + sg.BATCH, len(S)))
        eps = [fc.NS(S=S[j], A=A[j], feat=np.repeat(cmd[j][None], H + 1, 0)) for j in part]
        X, U = st.tc.closed_roll(sd, heads, f, eps, [(j, H) for j in range(len(eps))], AFTER, H)
        for x in others:
            x.reset()
        n = len(eps)
        drv, cols = np.tile(np.arange(E), n), np.arange(n * E)
        stop = np.stack([np.asarray(g)[drv, cols] for g in own.logits], -1).reshape(n, E, AFTER) > 0
        t = L.q.tilt_deg(st.raw(X, norm)[..., 6:9])
        out.append(np.c_[U.max(-1).mean(1), np.stack(five, -1).reshape(n, E, AFTER).max(-1).mean(1), t.max(-1).mean(1), ((t > sm.OVER) | stop).any(-1).mean(1)])
    return np.concatenate(out).T


def compare(signal, cue, y, robot):
    """(AUROC signal, AUROC cue, difference), each [value, low, high]"""
    by = np.unique(robot, return_inverse=True)[1]
    n = by.max() + 1
    w = np.vstack([np.ones(n), np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), DRAWS)])[:, by].astype(float)
    a, b = (np.array([auc(v, y, x) for x in w]) for v in (signal, cue))
    v = lambda x: [float(x[0]), *(float(q) for q in np.nanpercentile(x[1:], [2.5, 97.5]))]
    return v(a), v(b), v(a - b)


def caught(v, y):
    """share of the falls over the value that 5 % of the other moments pass"""
    return float((v[y] > np.quantile(v[~y], 0.95)).mean())


def reading(d, falls):
    if falls < MIN_TEST:
        return f"NOT DECIDED: {falls} usable falls, {MIN_TEST} needed"
    if d[0] >= BAR - 1e-9 and d[1] > 0:
        return "the disagreement of three separate models warns better than the cue, with 1 kg on the left side"
    return "not shown with 1 kg on the left side and three models"


def development(path):
    d, *_ = checked(path, SEEDS["dev"])
    n = int(d["fell"].sum())
    print(f"DEVELOPMENT: {len(d['fell'])} usable changes, {n} with a fall ({100 * d['fell'].mean():.1f} %), median {np.median(d['steps'][d['fell']]) * .02 if n else float('nan'):.2f} s after the command")
    return d, n


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    v, t = sub.add_parser("dev"), sub.add_parser("test")
    for x in (v, t):
        x.add_argument("--dev", required=True)
    t.add_argument("--test", nargs=2, required=True)
    t.add_argument("--model", action="append", required=True)
    for x in ("--norm", "--tools", "--out"):
        t.add_argument(x, required=True)
    a = p.parse_args(argv)
    try:
        d, n = development(a.dev)
        if n < MIN_DEV:
            print(f"STOP: under {MIN_DEV} usable falls. The two test recordings are not made; the advisor decides again")
            return 3
        name, cue, cv = learn_cue(d)
        print("the cue on the development recording, whole robots left out, AUROC: " + ", ".join(f"{k} {x:.2f}" for k, x in cv.items()) + f"; taken: {name}")
        return 0 if a.mode == "dev" else run(a, name, cue, cv, n)
    except (ValueError, OSError, KeyError) as e:
        print(f"THREE MODELS STOP: {type(e).__name__}: {e}")
        return 1


def run(a, name, cue, cv, dev_falls):
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 1)))
    paths = dict(x.split("=", 1) for x in a.model)
    need(set(paths) == {"H24", "A", "B"} and not Path(a.out).exists(), "H24, A and B are needed, and --out must be new")
    need(all(st.sha(paths[k]).startswith(x) for k, x in PINNED.items()) and len({st.sha(x) for x in paths.values()}) == 3, "H24 or twin A is another file, or two models are the same")
    got = [checked(f, SEEDS["test"]) for f in a.test]
    need(len({meta["seed"] for _, meta, _ in got}) == 2, "two different test recordings are needed")
    m = {k: np.concatenate([x[0][k] for x in got]) for k in got[0][0]}
    y, meta, rows = m["fell"], got[0][1], got[0][2]
    L = sm.t33.load_opt(a.tools).lib(str(HERE.parent))
    models, norm = {}, None
    for n, path in paths.items():
        models[n], hist, norm, _ = L.rp.load_model(path, a.norm, "cpu")
        need(hist == H, f"{path}: history {hist}")
    act = st.tc.make_policy("START", rows, meta, norm, True, "elu")[0]
    R = {n: spread_on_path(models, n, norm, m, act, L) for n in models}
    signal, plain = np.mean([x[0] for x in R.values()], 0), cue.predict_proba(m["cue"])[:, 1]
    A, C, D = compare(signal, plain, y, m["robot"])
    f = lambda v: f"{v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]"
    T = [f"THREE MODELS, START with 1 kg on the left side: {len(y)} usable changes in 2 test recordings, {int(y.sum())} with a fall, median {np.median(m['steps'][y]) * .02 if y.any() else float('nan'):.2f} s after the command",
         f"AUROC: three models {f(A)}; cue ({name}) {f(C)}; difference {D[0]:+.2f} [{D[1]:+.2f}, {D[2]:+.2f}]",
         "READING: " + reading(D, int(y.sum())), "Printed, no vote:",
         f"  AUROC of one number: tilt before {auc(m['tilt'], y):.2f}; sideways command {max(auc(m['side'], y), auc(-m['side'], y)):.2f}; five heads of H24 {auc(R['H24'][1], y):.2f}; highest imagined tilt "
         + ", ".join(f"{n} {auc(x[2], y):.2f}" for n, x in R.items()),
         f"  falls caught at 5 % false alarms: three models {100 * caught(signal, y):.0f} %, cue {100 * caught(plain, y):.0f} %, five heads of H24 {100 * caught(R['H24'][1], y):.0f} %",
         "  START falls in the model, % of the runs, at the real falls / at the other changes: " + ", ".join(f"{n} {100 * x[3][y].mean():.1f} / {100 * x[3][~y].mean():.1f}" for n, x in R.items())]
    if all(x[3][y].mean() == 0 for x in R.values()):
        T.append("  NO MODEL SHOWS A FALL HERE. The reading stays.")
    print("\n".join(T))
    Path(a.out).write_text(json.dumps(dict(models={n: st.sha(x) for n, x in paths.items()}, dev=st.sha(a.dev), test={x: st.sha(x) for x in a.test}, dev_falls=dev_falls, cue=name, cue_cv=cv, moments=len(y),
                                           falls=int(y.sum()), auroc=A, auroc_cue=C, difference=D, text=T, tool_sha256=st.sha(__file__)), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
