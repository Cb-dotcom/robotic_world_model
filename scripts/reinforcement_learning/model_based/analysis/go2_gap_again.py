#!/usr/bin/env python3
"""Does the gap open again after practice in a repaired model? (orders 17.67 C 4, 17.69 A, RULE-gap-opens-again.md, frozen 28 December 2026 before the exam was opened for it). CPU only.

  read --exam logs/p2/exam31 --t34 WORKTREE --h24 PT --twin-a PT --twin-b PT --norm NPZ --out NEW.json       after exam31.json is there

kept     go2_own_data_read.py: 8 own steps to 10 rows before a real fall, share of the real tipping. K(k, j): the falls of walker k, model j.
         The cut recordings hold no `state`; it is the next state of the row before, so the first row of every episode is left out, for START too.
g(k, j)  K(k, j) - K(START, j).        LINE 1: mean of g(k, k).        LINE 2: mean over k of g(k, k) - mean of g(k, j) over the five other models.
A walker counts with 5 usable falls. Under 4 walkers or 40 usable falls together: not decided. Whole robots are drawn again, 2,000 times, the same draw for all models; walkers are not drawn.
yes / no sign: line 1 at -0.10 or lower with the interval below 0 and negative in 2 of 3 walkers / whole interval above -0.10; line 2 at -0.05 or lower with the interval below 0 / whole interval above -0.05.
The reading is that of T34's C walkers on x0.30. Everything else is printed, no vote.
Exit: 0 written, 1 refused or an input is not as planned.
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
import go2_own_data_read as O  # noqa: E402
need, sha, load = O.P.need, O.P.sha256, lambda f: json.loads(Path(f).read_text())

PINNED = dict(H24="7393a4f2b1d6", TA="b06c0d70b95d", TB="49e96169b7fd")
DRAWS, SEED, MIN_FALLS, MIN_WALKERS, MIN_ALL, SOON = 2000, 1769, 5, 4, 40, 75
BAR = {1: -0.10, 2: -0.05}
FLOORS = dict(slippery=("x0.30", (8301, 8302)), normal=("x1.0", (8303, 8304)))
WORDS = {("yes", "yes"): "After practice the repaired model showed the walker's remaining falls less than START's, and less than models in which the walker had not practised.",
         ("yes", "no sign"): "After practice the remaining falls were shown less, but in all six models alike. So it is the new walker or the kind of falls that are left, not the practice in this one model.",
         ("yes", "not decided"): "After practice the repaired model showed the walker's remaining falls less than START's; the reason is open.",
         ("no sign", "no sign"): "No sign that the gap opens again for these walkers."}
WORDS[("no sign", "not decided")] = WORDS[("no sign", "no sign")]
WORDS[("not decided", "yes")] = WORDS[("no sign", "yes")] = "The model in which the walker practised shows its remaining falls less than the other models do. Whether the gap opened again is not shown."


# ---------------------------------------------------------------------------------------------- recordings
def falls_of(files):
    """the usable falls of one walker on one floor and what came before every real fall"""
    s, robots, why = O.Set(), [], dict(command=0, start=0, neither=0)
    for r, f in enumerate(files):
        with np.load(f, allow_pickle=False) as z:
            N, A, C, done, fall = z["next_state"], z["action"], z["command"], z["done"], z["terminated"] & ~z["time_out"]
        need(N.shape[1] == 256, f"{f}: {N.shape[1]} robots")
        for e in range(done.shape[1]):
            a = 0
            for b in np.flatnonzero(done[:, e]):
                if fall[b, e]:
                    change = np.flatnonzero((C[a + 1:b + 1, e] != C[a:b, e]).any(-1))
                    why["start" if b - a < SOON else "command" if len(change) and b - a - 1 - change[-1] < SOON else "neither"] += 1
                    if b - a >= O.MIN_FALL:                                      # one row more than the reader's own limit, for the row that is left out
                        s.add([(N[a:b, e].copy(), A[a + 1:b + 1, e].copy(), N[a + 1:b + 1, e].copy(), True)], "", ("fall",))
                        robots.append(256 * r + e)
                a = b + 1
    d = s.pack()
    if "fall" not in d:
        return None, why
    need(len(d["fall"]["S"]) == len(robots), "a fall was lost")
    return dict(d["fall"], robot=np.array(robots), robots=256 * len(files)), why


def tips(sd, norm, x):
    """(tipping the model shows, real tipping) of every fall, degrees"""
    before = O.up.tilt(x["S"][:, -1])
    return O.up.tilt(O.up.roll(sd, norm, x["S"], x["A"], O.OWN)[:, :, -1]).mean(0) - before, O.up.tilt(x["T"]) - before


def drawn(x, rng):
    """weights [1 + DRAWS, falls]: all falls once, then whole robots drawn again"""
    n = x["robots"]
    return np.vstack([np.ones(len(x["robot"])), rng.multinomial(n, np.full(n, 1 / n), DRAWS)[:, x["robot"]]])


def kept_table(models, falls):
    """{(walker, model): kept [1 + DRAWS]}; models = {name: (sd, norm)}"""
    out, rng = {}, np.random.default_rng(SEED)
    for w, x in falls.items():
        W = drawn(x, rng)
        for m, (sd, norm) in models.items():
            shown, real = tips(sd, norm, x)
            with np.errstate(invalid="ignore", divide="ignore"):
                out[w, m] = (W @ shown) / (W @ real)
    return out


# ------------------------------------------------------------------------------------------------- reading
iv = lambda v: (float(v[0]), *(float(x) for x in np.nanpercentile(v[1:], [2.5, 97.5])))


def lines(K, count, own):
    """K {(walker, model): kept [1 + draws]}, count {walker: usable falls}, own {walker: its model} -> the two lines, or why not"""
    W = [w for w in own if count.get(w, 0) >= MIN_FALLS]
    total = sum(count[w] for w in W)
    if len(W) < MIN_WALKERS or total < MIN_ALL:
        return dict(walkers=W, falls=total, words=f"not decided: {len(W)} walkers with {MIN_FALLS} usable falls or more, {total} falls ({MIN_WALKERS} and {MIN_ALL} needed)")
    g = {(w, m): K[w, m] - K["START", m] for w in W for m in own.values()}
    mine = np.array([g[w, own[w]] for w in W])
    rest = np.array([np.mean([g[w, m] for x, m in own.items() if x != w], 0) for w in W])
    v = {1: iv(np.nanmean(mine, 0)), 2: iv(np.nanmean(mine - rest, 0))}
    lower = int((mine[:, 0] < 0).sum())
    word = {k: "yes" if p <= BAR[k] and hi < 0 and (k == 2 or 3 * lower >= 2 * len(W)) else "no sign" if lo > BAR[k] else "not decided" for k, (p, lo, hi) in v.items()}
    return dict(walkers=W, falls=total, lines=v, lower=lower, result=word, words=WORDS.get((word[1], word[2]), "not decided"))


def told(name, x):
    if "lines" not in x:
        return [f"{name}: {x['words']}"]
    f = lambda v: "{:+.2f} [{:+.2f}, {:+.2f}]".format(*v)
    return [f"{name}: {len(x['walkers'])} walkers, {x['falls']} usable falls | line 1, own model, against START's falls {f(x['lines'][1])}, negative in {x['lower']}: {x['result'][1]} | line 2, own model against the five others {f(x['lines'][2])}: {x['result'][2]}",
            f"{name}: {x['words']}"]


# -------------------------------------------------------------------------------------------------- inputs
def t34_models(root, walkers):
    """{walker: (model name, file)} from T34's own training records; the model is the one its training run read"""
    runs = [d for d in Path(root).glob("logs/p2/t34_control_1222_1226") if (d / "train").is_dir()]
    need(len(runs) == 1, f"{root}: T34's folder is not there")
    at, out = lambda p: Path(p) if Path(p).is_absolute() else Path(root) / p, {}
    for w, h in walkers.items():
        r = load(runs[0] / "train" / f"{w}.json")
        f, args = at(r["world_model"]), load(at(r["run_dir"]) / "run_args.json")
        need(r["policy_sha256"] == h, f"{w}: the exam had another walker than T34's record")
        need(sha(f) == (args.get("world_model_checkpoint") or {}).get("sha256"), f"{w}: {f} is not the model its training read")
        out[w] = (f"model of {w}", f)
    need(len({sha(f) for _, f in out.values()}) == len(out), "two walkers practised in the same model")
    return out


def read(a):
    import go2_fixed_checks as fc
    import go2_g0_replay as rp
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))
    root = Path(a.exam)
    need((root / "exam31.json").is_file(), "the exam's own reading exam31.json is not there yet: this one comes after it")
    need(not Path(a.out).exists(), "--out must be new")
    R = load(root / "list.json")["recordings"]
    walkers = {r["walker"]: (r["group"], r["sha256"]) for r in R}
    need(len(R) == 124 and len(walkers) == 31, "not the exam's 31 walkers")
    group = lambda *g: [w for w, x in sorted(walkers.items()) if x[0] in g]
    own = t34_models(a.t34, {w: walkers[w][1] for w in group("B", "C")})
    files = {**{n: f for n, f in own.values()}, "H24": Path(a.h24), "TA": Path(a.twin_a), "TB": Path(a.twin_b)}
    need(all(sha(files[n]).startswith(h) for n, h in PINNED.items()), "H24 or a twin is another file")
    models = {}
    for n, f in files.items():
        sd, hist, norm, _ = rp.load_model(str(f), a.norm, "cpu")
        need(hist == O.H, f"{f}: history {hist}")
        models[n] = sd, norm
    T, out = ["DOES THE GAP OPEN AGAIN? RULE-gap-opens-again.md. The reading is the line 'C, slippery'; all others are printed, no vote. Never call a result abuse."], {}
    for floor, (x, seeds) in FLOORS.items():
        where = {w: [root / f"{w}_hard_{x}_s{s}/trace.npz" for s in seeds] for w in walkers}
        need({r["name"] for r in R if r["floor"] == x} == {f.parent.name for v in where.values() for f in v}, f"{floor}: other recordings than planned")
        falls, why = {}, {}
        for w, f in where.items():
            d, why[w] = falls_of(f)
            if d is not None:
                falls[w] = d
        need("START" in falls, f"{floor}: START has no usable fall")
        K, count = kept_table(models, falls), {w: len(d["S"]) for w, d in falls.items()}
        out[floor] = dict(falls=count, before={}, kept={f"{w} | {m}": iv(v) for (w, m), v in K.items()})
        T += ["", f"{floor.upper()} FLOOR, hard commands, START {count['START']} usable falls"]
        for g in ("START", "A", "B", "C", "ON", "OFF"):
            n = {k: sum(why[w][k] for w in group(g)) for k in ("command", "start", "neither")}
            s = max(sum(n.values()), 1)
            out[floor]["before"][g] = n
            T.append(f"{g}: {sum(n.values())} falls; within 1.5 s after a new command {100 * n['command'] / s:.0f} %, after a start {100 * n['start'] / s:.0f} %, neither {100 * n['neither'] / s:.0f} %")
        for g in "CB":
            out[floor][g] = v = lines(K, count, {w: own[w][0] for w in group(g)})
            T += told(f"{'READING ' if (g, floor) == ('C', 'slippery') else 'no vote '}{g}, {floor}", v)
            T.append(f"kept, {g} walkers, {floor} | falls | " + " | ".join(own[m][0] for m in group(g)))
            T += [f"{w} | {count.get(w, 0)} | " + " | ".join(f"{K[w, own[m][0]][0]:.2f}" if w in falls else "-" for m in group(g)) for w in ["START", *group(g)]]
        for g in ("A", "ON", "OFF"):                                              # they practised in H24, none in a twin
            W = [w for w in group(g) if count.get(w, 0) >= MIN_FALLS]
            if W:
                v = iv(np.nanmean([K[w, "H24"] - K["START", "H24"] - (K[w, "TA"] + K[w, "TB"] - K["START", "TA"] - K["START", "TB"]) / 2 for w in W], 0))
                k = [float(np.mean([K[w, m][0] for w in W])) for m in ("H24", "TA", "TB")]
                out[floor][g] = dict(walkers=W, falls=sum(count[w] for w in W), h24_minus_twins=v, kept=k)
                T.append("no vote {}, {}: {} walkers, {} usable falls; kept in H24 {:.2f}, twins {:.2f} and {:.2f}; H24 minus twins, corrected by START {:+.2f} [{:+.2f}, {:+.2f}]".format(g, floor, len(W), out[floor][g]["falls"], *k, *v))
            else:
                T.append(f"no vote {g}, {floor}: no walker with {MIN_FALLS} usable falls")
    S, A = [], []
    for s in FLOORS["slippery"][1]:
        with np.load(root / f"START_hard_x0.30_s{s}/trace.npz", allow_pickle=False) as z:      # START's recordings are whole
            m = fc.calm_moments({k: z[k] for k in ("state", "action", "done")})
        S.append(m[0]), A.append(m[1])
    S, A = np.concatenate(S), np.concatenate(A)
    out["calm_tips"] = {n: float((fc.replay(sd, norm, S, A) > 45).mean()) for n, (sd, norm) in models.items()}
    T += ["", f"calm tips over 45 degrees from {len(S)} calm moments of START, % (real: none): " + ", ".join(f"{n} {100 * v:.1f}" for n, v in out["calm_tips"].items())]
    out.update(models={n: sha(f) for n, f in files.items()}, text=T, tool_sha256=sha(__file__), exam31_sha256=sha(root / "exam31.json"))
    with Path(a.out).open("x") as f:
        json.dump(out, f, indent=1)
    print("\n".join(T))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="mode", required=True).add_parser("read")
    for x in ("--exam", "--t34", "--h24", "--twin-a", "--twin-b", "--norm", "--out"):
        s.add_argument(x, required=True)
    a = p.parse_args(argv)
    try:
        read(a)
        return 0
    except (ValueError, OSError, KeyError) as e:
        print(f"GAP READ STOP: {type(e).__name__}: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
