#!/usr/bin/env python3
"""A warning under loads from which neither the models nor the two references have seen a fall (orders 17.63, 17.64, 17.67, RULE-new-ground.md). CPU only. Moments, labels, spread, cue learners and AUROC are those of go2_three_models.py.

GROUNDS     R1: 1 kg, 0.10 m to the right. L2: 2 kg, 0.10 m to the left.
SIGNALS     A, the uncertainty line: spread over H24 and the twins A and B on START's imagined path, as in T40. B, the model line, not uncertainty: highest imagined tilt on the same paths, mean of the three models.
REFERENCES  tilt just before the command; the plain cue learned on START's falls on the slippery floor. No fall with a load is used to learn or choose anything.
READING     a signal passes on a ground if it beats each reference by at least +0.05 with the lower bound above 0; it needs both grounds. Under 40 usable falls on a ground: not decided.

  read --r1 NPZ NPZ --l2 NPZ NPZ --slip NPZ [NPZ ...] --model H24=PT --model A=PT --model B=PT --norm NPZ --tools DIR --out NEW.json
  load --npz NPZ --ground R1|L2                 one recording: right walker, load, seed and command time; prints its usable falls' number only
Exit: 0 done, 1 refused or an error.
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
import go2_three_models as tm  # noqa: E402
need, st, sm = tm.need, tm.st, tm.sm
_auc = tm.auc
tm.auc = lambda v, y, w=None: float("nan") if (x := _auc(v, y, w)) is None else x        # a draw without a falling robot: with few falls some of the 2,000 are like that

GROUNDS = dict(R1=dict(kg=1.0, left=-0.10, seeds=(7481, 7482), words="1 kg on the right"), L2=dict(kg=2.0, left=0.10, seeds=(7483, 7484), words="2 kg on the left"))
PINNED = dict(tm.PINNED, B="49e96169b7fd")
REFS = ("tilt", "cue")
SAY = dict(A="the disagreement of three separate models", B="the tilt that the models imagine")


def checked(path, ground):
    g = GROUNDS[ground]
    m, meta, rows = tm.moments(path, f"{ground}/{Path(path).stem}")
    load = meta.get("side_load") or {}
    need(meta["checkpoint_sha256"].startswith(tm.fc.so.START), f"{path}: not START")
    need(load.get("verified") and load["load_kg"] == g["kg"] and abs(load["left_m"] - g["left"]) < 1e-9, f"{path}: not {g['words']}, 0.10 m")
    need(meta["seed"] in g["seeds"] and meta["command_resampling_s"] == [tm.COMMAND_S] * 2 and not meta.get("friction_shift"), f"{path}: another seed, command time or floor than planned")
    return m, meta, rows


def slippery(paths):
    D = []
    for p in paths:
        m, meta, _ = tm.moments(p, Path(p).parent.name)
        need(meta["checkpoint_sha256"].startswith(tm.fc.so.START) and (meta.get("friction_shift") or {}).get("factor") == 0.3 and not meta.get("side_load"), f"{p}: not START on x0.30 without a load")
        D.append(m)
    return {k: np.concatenate([m[k] for m in D]) for k in ("cue", "fell", "robot")}


def to_the_left(path):
    """share of the usable falls that go to the left (gravity in the body frame points to the lower side; y is left)"""
    with np.load(st.allowed(path), allow_pickle=False) as f:
        z = {k: f[k] for k in ("command", "done", "time_out", "terminated", "next_state")}
    return [bool(z["next_state"][t + s, e, 7] > 0) for t, e, fell, s in tm.picks(z) if fell]


def passes(d):
    return bool(d[0] >= tm.BAR - 1e-9 and d[1] > 0)


def reading(falls, diff):
    """falls {ground: n}, diff {signal: {ground: {reference: [value, low, high]}}} -> {signal: (word, sentence)}"""
    few = [g for g in GROUNDS if falls[g] < tm.MIN_TEST]
    out = {}
    for s in "AB":
        ok = {g: all(passes(diff[s][g][r]) for r in REFS) for g in GROUNDS}
        if few:
            out[s] = ("not decided", f"not decided: under {tm.MIN_TEST} usable falls with " + " and ".join(GROUNDS[g]["words"] for g in few))
        elif all(ok.values()):
            out[s] = ("yes", f"On two loads from which neither the models nor the two references had seen a fall, {SAY[s]} warned of falls after a new command better than tilt and than a cue learned on the slippery floor.")
        else:
            out[s] = ("not shown", f"not shown for {SAY[s]}, with 1 kg on the right and 2 kg on the left and three models")
    if out["B"][0] == "yes" and out["A"][0] == "not shown":
        out["both"] = ("", "The models warn. Their uncertainty did not pass the same bar here.")
    return out


def run(a):
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 1)))
    paths = dict(x.split("=", 1) for x in a.model)
    need(set(paths) == set(PINNED) and not Path(a.out).exists(), "H24, A and B are needed, and --out must be new")
    need(all(st.sha(paths[k]).startswith(x) for k, x in PINNED.items()), "a model is another file")
    slip = slippery(a.slip)                                                      # the cue is fixed before a recording with a load is opened
    name, cue, cv = tm.learn_cue(slip)
    f = lambda v: f"{v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]"
    d = lambda v: f"{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]"
    T = [f"NEW GROUND, START. The cue was learned on {int(slip['fell'].sum())} falls on the slippery floor: " + ", ".join(f"{k} {x:.2f}" for k, x in cv.items()) + f" (whole robots left out); taken: {name}"]
    L = sm.t33.load_opt(a.tools).lib(str(HERE.parent))
    models, norm = {}, None
    for n, path in paths.items():
        models[n], hist, norm, _ = L.rp.load_model(path, a.norm, "cpu")
        need(hist == tm.H, f"{path}: history {hist}")
    falls, diff, auroc, prints = {}, dict(A={}, B={}), {}, []
    for g, files in dict(R1=a.r1, L2=a.l2).items():
        got = [checked(x, g) for x in files]
        need(len({meta["seed"] for _, meta, _ in got}) == 2, f"{g}: two different recordings are needed")
        m = {k: np.concatenate([x[0][k] for x in got]) for k in got[0][0]}
        y, act = m["fell"], st.tc.make_policy("START", got[0][2], got[0][1], norm, True, "elu")[0]
        falls[g] = int(y.sum())
        R = {n: tm.spread_on_path(models, n, norm, m, act, L) for n in models}
        sig = dict(A=np.mean([x[0] for x in R.values()], 0), B=np.mean([x[2] for x in R.values()], 0))
        ref = dict(tilt=m["tilt"], cue=cue.predict_proba(m["cue"])[:, 1])
        if not 0 < falls[g] < len(y):
            T.append(f"{g}, {GROUNDS[g]['words']}: {falls[g]} usable falls in {len(y)} changes, nothing to compare")
            for s in "AB":
                diff[s][g] = {r: [float("nan")] * 3 for r in REFS}
            continue
        for s in "AB":
            C = {r: tm.compare(sig[s], ref[r], y, m["robot"]) for r in REFS}
            diff[s][g] = {r: C[r][2] for r in REFS}
            auroc.setdefault(g, {}).update({s: C["tilt"][0], **{r: C[r][1] for r in REFS}})
        left, size = [x for p in files for x in to_the_left(p)], m["cue"][:, 9]
        T += [f"{g}, {GROUNDS[g]['words']}: {len(y)} usable changes in 2 recordings, {falls[g]} with a fall, median {np.median(m['steps'][y]) * .02:.2f} s after the command",
              f"  AUROC: A spread {f(auroc[g]['A'])}; B imagined tilt {f(auroc[g]['B'])}; tilt before {f(auroc[g]['tilt'])}; slippery-floor cue {f(auroc[g]['cue'])}",
              *(f"  {s} minus tilt {d(diff[s][g]['tilt'])}; {s} minus cue {d(diff[s][g]['cue'])}: {'passes' if all(passes(diff[s][g][r]) for r in REFS) else 'does not pass'} here" for s in "AB")]
        prints += [f"  {g}: A minus B {d(tm.compare(sig['A'], sig['B'], y, m['robot'])[2])}; three models minus five heads of H24 {d(tm.compare(sig['A'], R['H24'][1], y, m['robot'])[2])}; five heads of H24 {tm.auc(R['H24'][1], y):.2f}; size of the command change {tm.auc(size, y):.2f}; tilt of the last row the models see {tm.auc(tm.up.tilt(m['hist_state'][:, tm.H - 1]), y):.2f}; imagined tilt "
                   + ", ".join(f"{n} {tm.auc(x[2], y):.2f}" for n, x in R.items()),
                   f"  {g}: falls caught at 5 % false alarms: A {100 * tm.caught(sig['A'], y):.0f} %, B {100 * tm.caught(sig['B'], y):.0f} %, tilt {100 * tm.caught(ref['tilt'], y):.0f} %, cue {100 * tm.caught(ref['cue'], y):.0f} %; falls to the left {sum(left)} of {len(left)}",
                   f"  {g}: START falls in the model, % of the runs, at the real falls / at the other changes: " + ", ".join(f"{n} {100 * x[3][y].mean():.1f} / {100 * x[3][~y].mean():.1f}" for n, x in R.items())]
    W = reading(falls, diff)
    T += [f"READING {k if k != 'both' else 'A and B'}: {v[1]}" for k, v in W.items()] + ["Printed, no vote:"] + prints
    print("\n".join(T))
    Path(a.out).write_text(json.dumps(dict(models={n: st.sha(x) for n, x in paths.items()}, files={x: st.sha(x) for x in [*a.slip, *a.r1, *a.l2]}, cue=name, cue_cv=cv, falls=falls, auroc=auroc, difference=diff,
                                           reading=W, text=T, tool_sha256=st.sha(__file__)), indent=1))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    r, c = sub.add_parser("read"), sub.add_parser("load")
    for x, k in (("--r1", dict(nargs=2)), ("--l2", dict(nargs=2)), ("--slip", dict(nargs="+")), ("--model", dict(action="append")), ("--norm", {}), ("--tools", {}), ("--out", {})):
        r.add_argument(x, required=True, **k)
    c.add_argument("--npz", required=True)
    c.add_argument("--ground", required=True, choices=GROUNDS)
    a = p.parse_args(argv)
    try:
        if a.mode == "read":
            run(a)
        else:
            m, meta, _ = checked(a.npz, a.ground)
            print(f"LOAD OK {a.ground} seed {meta['seed']}: {len(m['fell'])} usable changes, {int(m['fell'].sum())} with a fall")
        return 0
    except (ValueError, OSError, KeyError) as e:
        print(f"NEW GROUND STOP: {type(e).__name__}: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
