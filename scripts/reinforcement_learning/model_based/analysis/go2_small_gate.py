#!/usr/bin/env python3
"""The small gate before the live run (orders 17.31 B3, RULE-small-gate.md): which signal finds the hard command changes where new data repaired the model most? CPU only, no verdict.

MOMENTS  every hard command change (1.2 m/s or more, go2_fixed_checks.changes) of START's test recordings.
GAIN     mean tilt error over the 1.5 s after the change (32 recorded rows, then recorded actions, own states; mean of the heads; to the end of the episode if
         that comes sooner), poorer model minus better model. Two steps: H24 minus e1, and e1 minus e5, each for the three seeds.
SIGNALS  of the POORER model, or none: jump = size of the command change; cue = old and new command and the state before, learned from START's training recordings
         (over 20 degrees within 1.5 s, falls too); tilt and spread = highest imagined tilt and head spread when START acts alone in the model for 1.5 s.
OUTPUT   for each signal the highest quarter of the moments: its mean gain minus the mean gain of all moments, in degrees (blind 0), and the share of the true
         top quarter by gain that it finds (blind 0.25). Not the share of the whole gain: on START's training recording 7301 the mean gain was near zero or negative,
         and that share had no meaning (-3.4 to 0.4). Intervals: whole robots drawn again, the choice stays.
         Before that the mean error of every model where START fell, where it only passed 20 degrees, and elsewhere.
Usage: go2_small_gate.py --test NPZ ... --cue NPZ ... --model H24=PT --model e1_s7601=PT ... --norm NPZ --tools DIR --out NEW.json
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
import go2_fixed_checks as fc  # noqa: E402
import go2_upright_pull as up  # noqa: E402
sm, st, H, AFTER = fc.sm, fc.st, fc.H, fc.AFTER
SEEDS, SIGNALS, DRAWS, BATCH = ("7601", "7602", "7603"), ("jump", "cue", "tilt", "spread"), 2000, 256


def moments(path, name):
    """What one recording gives: model inputs, real tilt [n, 75] (nan after the end), what the cue sees, robot"""
    with np.load(st.allowed(path), allow_pickle=False) as z:
        m, _, robot = fc.changes(z, name)
        S, A, N, C, done = (z[k] for k in ("state", "action", "next_state", "command", "done"))
        t, e = m["start_row"], m["env"]
        rows = lambda X, a, b: X[np.minimum(t[:, None] + np.arange(a, b), len(X) - 1), e[:, None]]
        real, ended = up.tilt(rows(N, 0, AFTER)), rows(done, 0, AFTER)
        late = (np.cumsum(ended, 1) - ended > 0) | (t[:, None] + np.arange(AFTER) >= len(S))
        old, new = C[t - 1, e, :3].astype(float), C[t, e, :3].astype(float)
        cue = np.c_[old, new, new - old, np.linalg.norm((new - old)[:, :2], axis=1), S[t - 1, e]]
        return dict({k: m[k] for k in ("hist_state", "hist_action", "command")}, S=rows(S, 1 - H, 1), A=rows(A, 1 - H, AFTER), real=np.where(late, np.nan, real), cue=cue, robot=robot,
                    fell=np.array([(z["terminated"] & ~z["time_out"])[a:a + AFTER, b][:1 + int(np.argmax(d)) if d.any() else 0].any() for a, b, d in zip(t, e, ended)]))


def error(sd, norm, m):
    """Of each moment: mean tilt error [n]; error of each head [heads, n]; whether the head passes 45 degrees before the real end [heads, n]"""
    each, tips = [], []
    for i in range(0, len(m["S"]), BATCH):
        t = up.tilt(up.roll(sd, norm, m["S"][i:i + BATCH], m["A"][i:i + BATCH], AFTER))
        real = m["real"][i:i + BATCH]
        each.append(np.nanmean(np.abs(t - real), 2))
        tips.append((np.where(np.isnan(real), 0, t) > 45).any(2))
    each = np.concatenate(each, 1)
    return each.mean(0), each, np.concatenate(tips, 1)


def own_future(sd, norm, m, act, L):
    """Highest imagined tilt and head spread of each moment, START alone in the model, mean of the heads; the loop of go2_fixed_checks.alone"""
    sc = lambda x, k: ((x - norm[f"{k}_mean"]) / norm[f"{k}_std"]).astype(np.float32)
    S, A, cmd = sc(m["hist_state"], "state"), sc(m["hist_action"], "action").copy(), m["command"][:, :3].astype(np.float64)
    f = sm.noisy(act, norm, np.random.default_rng(1506))
    A[:, H] = f(S[:, H - 1], A[:, H - 1], cmd.astype(np.float32))
    eps = [fc.NS(S=s, A=a, L=H + sm.GATE, feat=np.repeat(c[None], H + 1, 0)) for s, a, c in zip(S, A, cmd)]
    X, U, *_ = st.roll(sd, L, f, eps, [(i, H) for i in range(len(S))], AFTER)
    shape = len(S), len(sd.state_heads), AFTER
    return L.q.tilt_deg(st.raw(X, norm)[..., 6:9]).reshape(shape).max(-1).mean(1), np.asarray(U).reshape(shape).max(-1).mean(1)


def top(x):
    """The highest quarter; equal values are ordered by a fixed draw, not by their place in the file"""
    n, pick = len(x), np.zeros(len(x), bool)
    pick[np.lexsort((np.random.default_rng(0).permutation(n), -x))[:round(n / 4)]] = True
    return pick


def shares(signal, gain, robot):
    """(mean gain in the signal's quarter minus that of all moments, share of the true top quarter found), each [value, low, high]"""
    by = np.unique(robot, return_inverse=True)[1]
    n = by.max() + 1
    w = np.vstack([np.ones(n), np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), DRAWS)])[:, by]
    pick, best = top(signal), top(gain)
    v = lambda x: [float(x[0]), *(float(q) for q in np.nanpercentile(x[1:], [2.5, 97.5]))]
    return v((w @ (gain * pick)) / np.maximum(w @ pick, 1e-9) - (w @ gain) / w.sum(1)), v((w @ (pick & best)) / np.maximum(w @ best, 1e-9))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("--test", "--cue"):
        p.add_argument(x, nargs="+", required=True)
    p.add_argument("--model", action="append", required=True)
    for x in ("--norm", "--tools", "--out"):
        p.add_argument(x, required=True)
    a = p.parse_args(argv)
    paths = dict(x.split("=", 1) for x in a.model)
    if Path(a.out).exists() or set(paths) != {"H24", *(f"{k}_s{s}" for k in ("e1", "e5") for s in SEEDS)}:
        raise SystemExit("--out must be new; H24 and e1, e5 with three seeds are needed")
    import torch
    from sklearn.ensemble import HistGradientBoostingClassifier
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 1)))
    L = sm.t33.load_opt(a.tools).lib(str(HERE.parent))
    join = lambda files: (lambda x: {k: np.concatenate([y[k] for y in x]) for k in x[0]})([moments(f, Path(f).parent.name) for f in files])
    m, c = join(a.test), join(a.cue)
    with np.load(a.test[0], allow_pickle=False) as z:
        meta, rows = json.loads(str(z["metadata"])), {k: z[k][600:632] for k in ("policy_observation", "action", "state", "previous_action", "command")}
    if not meta["checkpoint_sha256"].startswith(fc.so.START):
        raise SystemExit("the recordings are not START's")
    plain = dict(jump=m["cue"][:, 9], cue=HistGradientBoostingClassifier(max_iter=100, learning_rate=.08, max_leaf_nodes=15, l2_regularization=1., random_state=0, early_stopping=False)
                 .fit(c["cue"], np.nanmax(c["real"], 1) > 20).predict_proba(m["cue"])[:, 1])
    E, F, W, act = {}, {}, {}, None
    for n, path in paths.items():
        sd, hist, norm, _ = L.rp.load_model(path, a.norm, "cpu")
        act = act or st.tc.make_policy("START", rows, meta, norm, True, "elu")[0]
        E[n], *W[n] = error(sd, norm, m)
        if not n.startswith("e5"):
            F[n] = dict(zip(("tilt", "spread"), own_future(sd, norm, m, act, L)))
        print(f"== {n} done", flush=True)
    high = np.nanmax(m["real"], 1) > 20
    where = {"START fell": m["fell"], "passed 20 deg, no fall": high & ~m["fell"], "elsewhere": ~high & ~m["fell"]}
    T, res = [f"SMALL GATE, START on x0.30: {len(m['real'])} hard command changes in {len(a.test)} recordings, {int(m['fell'].sum())} with a real fall. No verdict",
              "mean tilt error over 1.5 s, deg: all | " + " | ".join(f"{k} ({int(q.sum())})" for k, q in where.items())], {}
    T += [f"  {n} | {x.mean():.2f} | " + " | ".join(f"{x[q].mean():.2f}" if q.any() else "none" for q in where.values()) for n, x in E.items()]
    calm = where["elsewhere"]
    T += ["elsewhere (orders 17.32, row 162): median error of the runs, deg | share of runs (each head) that pass 45 deg, %"]
    T += [f"  {n} | {np.median(e[:, calm]):.2f} | {100 * t[:, calm].mean():.1f}" for n, (e, t) in W.items()]
    f = lambda v: f"{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]"
    for title, pairs in (("H24 minus e1", [("H24", f"e1_s{s}") for s in SEEDS]), ("e1 minus e5", [(f"e1_s{s}", f"e5_s{s}") for s in SEEDS])):
        T.append(f"GAIN = {title}: signal | mean gain in its highest quarter minus that of all moments, deg, by seed (blind 0) | share of the true top quarter it finds, by seed (blind 0.25)")
        T.append("  mean gain, deg | " + " | ".join(f"{(E[x] - E[y]).mean():+.2f}" for x, y in pairs))
        for k in SIGNALS:
            v = res[f"{title}: {k}"] = [shares(plain[k] if k in plain else F[x][k], E[x] - E[y], m["robot"]) for x, y in pairs]
            T.append(f"  {k} | " + ", ".join(f(x[0]) for x in v) + " | " + ", ".join(f(x[1]) for x in v))
    print("\n".join(T))
    Path(a.out).write_text(json.dumps(dict(models={n: st.sha(x) for n, x in paths.items()}, test={x: st.sha(x) for x in a.test}, cue={x: st.sha(x) for x in a.cue}, moments=len(m["real"]), falls=int(m["fell"].sum()),
                                           error={n: dict(all=float(x.mean()), **{k: float(x[q].mean()) for k, q in where.items() if q.any()}, elsewhere_median=float(np.median(W[n][0][:, calm])), elsewhere_over_45=float(W[n][1][:, calm].mean())) for n, x in E.items()}, shares=res, text=T, tool_sha256=st.sha(__file__)), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
