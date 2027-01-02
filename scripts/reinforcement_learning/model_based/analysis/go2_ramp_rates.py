#!/usr/bin/env python3
"""START with slow commands at three rates on the main question's seeds: can a simple command ramp replace the practice on this test? (orders 17.103 D, RULE-ramp-rates.md). CPU only.

  list  --main DIR --start PT --out DIR       OUT/rate_2, rate_4, rate_8: START with the ramp, seeds 8472 to 8475, 4 recordings each; main = the main question's folder (wt/close-loop/logs/p2/loop)
  read  --main DIR --out DIR                  the reading, once, when all 12 are there

m = mean falls of first's three walkers, x0.30. Gain = way to the new command 0.5 s after the change minus way at the change; asked commands from the trigger log, speed from next_state. q = the gains of first's three walkers.
GUARD    for each rate, both floors as in the main question: speed ratio at least 0.90 of START's against the asked command, speed error at most 1.25 times START's against the GIVEN command.
SAME     one rate meets the guard, has at most 1.5 x m falls and a gain of at least mean q - 0.05.
NONE     every rate has at least 2 x m falls or a gain at least 0.10 under each of the three walkers.
Else not shown. "Close to the limit" = one number moved by 5 falls or 0.02 of gain changes the word. The normal floor gets no word.
Exit: 0 done, 1 an input is not as planned.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import go2_exam as E  # noqa: E402
need, load = E.need, E.load

RATES, SEEDS = (2, 4, 8), {E.SLIP: (8472, 8473), E.NORMAL: (8474, 8475)}
PLAN = [("ramp", f, s) for f, ss in SEEDS.items() for s in ss]
MAIN = ("START", *(f"{g}_s{s}" for g in ("first", "h24") for s in (7601, 7602, 7603)))
SAME, NONE, OPEN, CLOSE = "a simple ramp does the same on this test", "no tested ramp is as safe and as quick", "not shown", (5, 0.02)
EPS = 1e-9


def listed(a):
    main_question(a.main)
    for v in RATES:
        E.write(Path(a.out) / f"rate_{v}", {"START": E.start(a.start)}, PLAN, rate=float(v))


def main_question(root):
    """{walker: numbers on both floors} and {(walker, floor): folders} of the main question's recordings"""
    W, where = {}, {}
    for floor, head in ((E.SLIP, ""), (E.NORMAL, "floor_")):
        for x in ("start", "day1", "day2", "day3"):
            d = Path(root) / f"tests/{head}{x}"
            for n, w in E.collect([d], [("hard", floor, s) for s in SEEDS[floor]]).items():
                W.setdefault(n, {}).update(w)
                where[n, floor] = [d / r["name"] for r in load(d / "list.json")["recordings"] if r["walker"] == n]
    need(set(W) == set(MAIN) and len(where) == 14, f"not the walkers of the main question: {sorted(W)}")
    return W, where


def way(folders):
    x = [E.reached(f) for f in folders]
    n = [y["changes"] for y in x]
    return {k: float(np.average([y[k] for y in x], weights=n)) for k in ("0", "0.5", "1")} | dict(changes=sum(n))


def word(rates, falls, q):
    """rates {rate: (falls, gain, guard met)}, falls and q of first's three walkers"""
    m = float(np.mean(falls))
    if any(ok and f <= 1.5 * m + EPS and g >= np.mean(q) - 0.05 - EPS for f, g, ok in rates.values()):
        return SAME
    return NONE if all(f >= 2 * m - EPS or g <= min(q) - 0.10 + EPS for f, g, _ in rates.values()) else OPEN


def verdict(rates, falls, q):
    w = word(rates, falls, q)
    near = [{**rates, v: (f + df, g + dg, ok)} for v, (f, g, ok) in rates.items() for df, dg in ((CLOSE[0], 0), (-CLOSE[0], 0), (0, CLOSE[1]), (0, -CLOSE[1]))]
    return w + (", close to the limit" if any(word(x, falls, q) != w for x in near) else "")


def read(a):
    out = Path(a.out)
    R = {v: E.collect([out / f"rate_{v}"], PLAN)["START"] for v in RATES}      # a missing recording stops here: nothing is read
    W, where = main_question(a.main)
    for v in RATES:
        W[f"ramp {v}"] = {"group": "RAMP", "pair": 0, **{("hard", f): R[v]["ramp", f] for f in SEEDS}}
        where |= {(f"ramp {v}", f): [out / f"rate_{v}/START_ramp_{f}_s{s}" for s in SEEDS[f]] for f in SEEDS}
    told = {n: {**w, **{("hard", f): dict(w["hard", f], speed_error=w["hard", f]["speed_error_given"]) for f in SEEDS}} if n.startswith("ramp") else w for n, w in W.items()}      # its delay is by design: does it follow what it is told?
    bad = E.missed({n: told[n] for n in ("START", *(f"ramp {v}" for v in RATES))}, [("hard", f) for f in SEEDS], False)
    Y = {k: way(f) for k, f in where.items()}
    gain = {k: y["0.5"] - y["0"] for k, y in Y.items()}
    first = [n for n in MAIN if n.startswith("first")]
    falls, q = [W[n]["hard", E.SLIP]["falls"] for n in first], [gain[n, E.SLIP] for n in first]
    rates = {v: (W[f"ramp {v}"]["hard", E.SLIP]["falls"], gain[f"ramp {v}", E.SLIP], f"ramp {v}" not in bad) for v in RATES}
    result, m = verdict(rates, falls, q), float(np.mean(falls))
    L = [f"READING | START with slow commands at 2, 4 and 8 m/s in each second against the walkers of the arm first, hard {E.SLIP}: {result.upper()}",
         f"limits from the files: falls at most {1.5 * m:.1f} and gain at least {np.mean(q) - .05:.3f} for the same; falls at least {2 * m:.1f} or gain at most {min(q) - .1:.3f} for no ramp (m {m:.1f}, q {', '.join(f'{x:.3f}' for x in q)})"]
    L += [f"ramp {v} m/s in each second: {f} falls, gain {g:.3f}, guard {'met' if ok else 'missed'}" for v, (f, g, ok) in rates.items()]
    L.append("walker, floor | falls | way to the new command at the change | after 0.5 s | after 1 s | changes | speed error to the asked command | to the given one")
    for f in SEEDS:
        for n in ("START", *(f"ramp {v}" for v in RATES), *MAIN[1:]):
            x, y = W[n]["hard", f], Y[n, f]
            L.append(f"{n}, {f} | {x['falls']} | " + " | ".join(f"{y[k]:.2f}" for k in ("0", "0.5", "1")) + f" | {y['changes']} | {x['speed_error']:.3f} | {x.get('speed_error_given', x['speed_error']):.3f}")
    L += ["The normal floor gets no word. This table is the real result.", "One start walker, one training seed for each model, simulator. The ramp does not repair the model and cannot help against falls that do not come from a command."]
    E.finish(out, "ramp_rates", W, bad, dict(result=result, falls=falls, q=q, rates={str(v): x for v, x in rates.items()}, way={f"{n} {f}": y for (n, f), y in Y.items()}), L)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    modes = dict(list=(listed, ("main", "start", "out")), read=(read, ("main", "out")))
    for mode, (_, names) in modes.items():
        s = sub.add_parser(mode)
        for n in names:
            s.add_argument(f"--{n}", required=True)
    a = p.parse_args(argv)
    try:
        modes[a.mode][0](a)
    except (E.lp.L.Refuse, ValueError, KeyError, OSError) as e:
        print(f"RATES STOP: {type(e).__name__}: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
