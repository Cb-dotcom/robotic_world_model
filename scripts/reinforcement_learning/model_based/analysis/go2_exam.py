#!/usr/bin/env python3
"""Exams of finished walkers in the simulator (orders 17.51 D): which walkers are there, the check and the numbers of each recording, the PAIR RULE. CPU only.

hard   one recording of go2_live_collector.py, arm random, hard command list: 256 robots x 2,000 steps, a change of at least 1.2 m/s about every 12 s
usual  one recording of go2_branch_record.py, the usual commands, a new one every 10 s

  walkers --ws DIR --start PT --out DIR               job 2: START, T34's 18 and T37's 12, each policy against its own training record; writes list.json and jobs.txt
  trained --run DIR --start PT --pair K --out DIR     job 5: START (pair 0) or the four walkers of a pair
  summary --out DIR --name NAME [--whole]             checks a finished recording and writes NAME/summary.json (only then it counts). Without --whole the
                                                      file is then cut to the fields that readers need; START's recordings stay whole
  read31  --out DIR                                   job 2
  ladder  --run DIR                                   job 5

PAIR RULE  "safer": at most half of the falls in total AND fewer in at least 5 of 6 pairs (7 of 9). Not decided: under 20 falls in the larger arm, or fewer
           pairs than that. Everything else: not shown. In job 5 two or three pairs share a model, so "safer" also needs fewer falls in the sum of every fit seed. A pair counts only if both walkers keep the walking guard.
GUARD      job 2: on both floors speed ratio at least 0.90 of START's and speed error at most 1.25 times START's, same recordings (orders 17.55). Job 5: T34's guard on the usual recordings, both floors.
Exit: 0 done, 1 a rule failed or an error.
"""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import go2_live_pilot as lp  # noqa: E402
import go2_practice as gp  # noqa: E402
need, sha, load = gp.need, gp.sha256, gp.load

SLIP, NORMAL, ROBOTS, STEPS = "x0.30", "x1.0", 256, 2000
EXAM = [("hard", SLIP, 8301), ("hard", NORMAL, 8303), ("hard", SLIP, 8302), ("hard", NORMAL, 8304)]      # after two rounds every walker has both floors
LADDER = [("hard", SLIP, 8311), ("hard", SLIP, 8312), ("usual", SLIP, 8313), ("usual", SLIP, 8314), *(("usual", NORMAL, s) for s in range(8315, 8319))]
T37 = dict(ON3701="e0a50e9e6cc5", OFF3701="a5b26cae7877", ON3702="dab8a6eb0f67", OFF3702="0c2bf13d0b1b", ON3703="363ada0ce8c8", OFF3703="670e2e54cffc",
           ON3704="522fbb74648c", OFF3704="1d55bc4b1623", ON3705="7d6de32c5721", OFF3705="63d07932dd80", ON3706="c230a98ae77a", OFF3706="223e2ce446d6")
KEEP = ("next_state", "action", "command", "done", "terminated", "time_out", "reward", "reward_terms", "metadata")
MIN_FALLS, MIN_PAIRS, TRACK, RATIO, RATIO_FIXED, ERROR = 20, {6: 5, 9: 7}, 0.030, 0.90, 0.80, 1.25


# ------------------------------------------------------------------------------------------------------ lists
def write(out, walkers, plan):
    """walkers {name: (group, pair, file, sha256)}"""
    need(len({w[3] for w in walkers.values()}) == len(walkers), "two walkers are the same file")
    rec = [dict(name=f"{n}_{kind}_{floor}_s{s}", walker=n, group=g, pair=k, kind=kind, floor=floor, seed=s, checkpoint=str(f), sha256=h)
           for kind, floor, s in plan for n, (g, k, f, h) in walkers.items()]
    out, new = Path(out), json.dumps(dict(use="test only", recordings=rec, tool_sha256=sha(__file__)), indent=1)
    out.mkdir(parents=True, exist_ok=True)
    f = out / "list.json"
    need(not f.exists() or f.read_text() == new, f"{f} holds another list")
    f.write_text(new)
    (out / "jobs.txt").write_text("".join(f"{r['name']} {r['kind']} {r['floor'][1:]} {r['seed']} {r['checkpoint']}\n" for r in rec))
    print(f"LIST OK {sha(f)[:12]}: {len(walkers)} walkers, {len(rec)} recordings")


def start(path):
    need(sha(path).startswith(gp.START_SHA), f"{path} is not START")
    return "START", 0, Path(path).resolve(), sha(path)


def walkers31(a):
    ws, out = Path(a.ws), {"START": start(a.start)}
    for root, glob, tags in ((ws / "wt/t34", "logs/p2/t34_control_1222_1226", {f"{g}{9400 + k}": (g, k) for k in range(1, 7) for g in "ABC"}),
                             (ws / "wt/t37", "logs/p2/t37_replication_*", {f"{g}{3700 + k}": (g, k) for k in range(1, 7) for g in ("ON", "OFF")})):
        runs = [d for d in root.glob(glob) if (d / "train").is_dir()]
        need(len(runs) == 1, f"{root}/{glob}: {len(runs)} folders with trainings, 1 expected")
        for tag, (g, k) in tags.items():
            r = load(runs[0] / "train" / f"{tag}.json")
            f = Path(r["policy"]) if Path(r["policy"]).is_absolute() else root / r["policy"]
            need(sha(f) == r["policy_sha256"] and r["policy_sha256"].startswith(T37.get(tag, "")), f"{tag}: {f} is not the walker of its training record")
            out[tag] = g, k, f.resolve(), r["policy_sha256"]
    write(a.out, out, EXAM)


def trained(a):
    if int(a.pair) == 0:
        return write(a.out, {"START": start(a.start)}, LADDER)
    W = {n: (w["arm"], w["pair"], w["policy"], w["policy_sha256"]) for n, w in gp.walkers(a.run).items() if w["pair"] == int(a.pair)}
    need(len(W) == 4, f"pair {a.pair}: {sorted(W)}")
    write(a.out, W, LADDER)


# --------------------------------------------------------------------------------------------------- summary
def usual(folder, r):
    need(load(folder / "result.json")["complete"] is True, "result.json is not complete")
    f = folder / "trace.npz"
    need(load(folder / "trace.json")["trace_sha256"] == sha(f), "trace.npz is not the file that was recorded")
    with np.load(f, allow_pickle=False) as z:
        m, d = json.loads(str(z["metadata"])), {k: z[k] for k in ("command", "next_state", "terminated", "time_out", "done")}
    want = dict(seed=r["seed"], num_envs=ROBOTS, num_steps=STEPS, step_dt=0.02, push_enabled=False, policy_noise=True, side_load=None, command_list=None,
                command_resampling_s=[10.0, 10.0], checkpoint_sha256=r["sha256"])
    bad = {k: m.get(k) for k, v in want.items() if m.get(k) != v}
    need(not bad and d["done"].shape == (STEPS, ROBOTS), f"not the ordered recording: {bad}")
    e, t = gp.speed(d)
    v, w = (np.where(d["done"], 0, np.linalg.norm(d[k][..., :2].astype(float), axis=-1)).sum() for k in ("next_state", "command"))
    return m, dict(falls=int((d["terminated"] & ~d["time_out"]).sum()), seconds=STEPS * ROBOTS * 0.02, speed_error=e, tracking=t, speed_ratio=float(v / w))


def hard(folder, r):
    name, x = lp.one(folder / "trace.npz")                                     # checks the file against its own log
    side = x["condition"]
    need(name == "hard" and x["policy_sha256"] == r["sha256"] and (x["seed"], x["num_envs"], x["num_steps"]) == (r["seed"], ROBOTS, STEPS)
         and side["friction_scale"] == float(r["floor"][1:]) and side["side_load"] is None, f"not the ordered recording: {name}, {side}, seed {x['seed']}")
    with np.load(folder / "trace.npz", allow_pickle=False) as z:
        return json.loads(str(z["metadata"])), x


def summary(a):
    folder = Path(a.out) / a.name
    r = next(r for r in load(Path(a.out) / "list.json")["recordings"] if r["name"] == a.name)
    f = folder / "trace.npz"
    m, x = dict(usual=usual, hard=hard)[r["kind"]](folder, r)
    floor = m["friction_shift"]
    need(floor is None if r["floor"] == NORMAL else floor and floor["factor"] == 0.3 and floor["verified"] is True, f"another floor: {floor}")
    x["recorded_sha256"] = sha(f)
    if not a.whole:                                                            # 356 MB become about 130
        with np.load(f, allow_pickle=False) as z:
            np.savez(folder / "cut.tmp.npz", **{k: z[k] for k in KEEP})
        os.replace(folder / "cut.tmp.npz", f)
    tmp = folder / "summary.tmp"
    tmp.write_text(json.dumps({**x, **{k: r[k] for k in ("name", "walker", "group", "pair", "kind", "floor", "seed", "sha256")}, "trace_sha256": sha(f), "whole": a.whole}, indent=1))
    os.replace(tmp, folder / "summary.json")                                   # whole or not there: this file says that the recording counts
    print(f"{a.name}: {x['falls']} falls, tracking {x['tracking']:.3f}, speed ratio {x['speed_ratio']:.3f}")


# --------------------------------------------------------------------------------------------------- reading
def collect(folders, plan):
    """{walker: {(kind, floor): numbers of all its recordings together}}; everything listed must be there"""
    S = {}
    for d in folders:
        for r in load(Path(d) / "list.json")["recordings"]:
            f = Path(d) / r["name"] / "summary.json"
            need(f.is_file(), f"{r['name']} is missing: nothing is read")
            S.setdefault(r["walker"], []).append(load(f))
    W = {}
    for n, x in S.items():
        need(sorted((s["kind"], s["floor"], s["seed"]) for s in x) == sorted(plan), f"{n}: other recordings than planned")
        W[n] = dict(group=x[0]["group"], pair=x[0]["pair"])
        for c in {(k, f) for k, f, _ in plan}:
            y = [s for s in x if (s["kind"], s["floor"]) == c]
            W[n][c] = dict(falls=sum(s["falls"] for s in y), seconds=sum(s["seconds"] for s in y), **{k: float(np.mean([s[k] for s in y])) for k in ("tracking", "speed_ratio", "speed_error")})
            if c[0] == "hard":
                n_ = sum(s["changes"] for s in y)
                W[n][c]["changes_with_fall"] = sum(s["fall_within_1500ms"] * s["changes"] for s in y) / max(n_, 1)
    return W


def pair_rule(new, old, guard=(), fits=0):
    """new, old {pair: falls}; guard = pairs that do not count; fits = pairs k and k + fits share a model -> (word, line)"""
    least = MIN_PAIRS[len(set(new) & set(old))]
    ks = [k for k in sorted(set(new) & set(old)) if k not in guard]
    a, b, fewer, more = sum(new[k] for k in ks), sum(old[k] for k in ks), sum(new[k] < old[k] for k in ks), sum(new[k] > old[k] for k in ks)
    sums = [(sum(new[k] for k in g), sum(old[k] for k in g)) for g in ([k for k in ks if k % fits == j % fits] for j in range(1, fits + 1))] if fits else []
    word = ("not decided" if len(ks) < least or max(a, b) < MIN_FALLS else "safer" if 2 * a <= b and fewer >= least and all(x < y for x, y in sums) else
            "less safe" if 2 * b <= a and more >= least and all(x > y for x, y in sums) else "not shown")
    return word, f"{a} against {b} falls, fewer in {fewer} of {len(ks)} pairs" + (f", by fit seed {', '.join(f'{x} / {y}' for x, y in sums)}" if fits else "") + (f", left out for the walking guard: {sorted(guard)}" if guard else "")


def missed(W, conditions, fixed):
    """{walker: why} for the walkers that miss the guard"""
    out = {}
    for n, w in W.items():
        for c in conditions:
            x, s = w[c], W["START"][c]
            low = RATIO_FIXED if fixed else RATIO * s["speed_ratio"]
            slow = x["tracking"] < s["tracking"] - TRACK - 1e-12 if fixed else x["speed_error"] > ERROR * s["speed_error"] + 1e-12
            if n != "START" and (slow or x["speed_ratio"] < low - 1e-12):
                out.setdefault(n, []).append(f"{' '.join(c)}: tracking {x['tracking']:.3f} (START {s['tracking']:.3f}), speed error {x['speed_error']:.3f} (START {s['speed_error']:.3f}), speed ratio {x['speed_ratio']:.3f} (at least {low:.3f})")
    return out


def compare(W, bad, new, old, c, fits=0):
    get = lambda g: {w["pair"]: (w[c]["falls"], n) for n, w in W.items() if w["group"] == g}
    a = get(new)
    b = {k: (W["START"][c]["falls"], "START") for k in a} if old == "START" else get(old)
    return pair_rule({k: v[0] for k, v in a.items()}, {k: v[0] for k, v in b.items()}, sorted(k for k in set(a) & set(b) if {a[k][1], b[k][1]} & set(bad)), fits)


def table(W):
    T = ["walker | test | falls | seconds | speed error m/s | tracking | speed ratio | hard changes with a fall within 1.5 s"]
    for n, w in W.items():
        for c in sorted(k for k in w if isinstance(k, tuple)):
            x = w[c]
            T.append(f"{n} | {' '.join(c)} | {x['falls']} | {x['seconds']:.0f} | {x['speed_error']:.3f} | {x['tracking']:.3f} | {x['speed_ratio']:.3f} | " + (f"{100 * x['changes_with_fall']:.1f} %" if "changes_with_fall" in x else "-"))
    return T


def finish(out, name, W, bad, readings, lines):
    T = table(W) + [f"GUARD MISSED: {n}: {'; '.join(v)}" for n, v in bad.items()] + lines
    print("\n".join(T))
    (Path(out) / f"{name}.txt").write_text("\n".join(T) + "\n")
    (Path(out) / f"{name}.json").write_text(json.dumps(dict(readings=readings, guard_missed=bad, walkers={n: {" ".join(k) if isinstance(k, tuple) else k: v for k, v in w.items()} for n, w in W.items()}, tool_sha256=sha(__file__)), indent=1))


def lines_of(W, bad, asked, fits=0):
    out, R = [], {}
    for key, new, old, c, vote, text in asked:
        word, why = compare(W, bad, new, old, c, fits)
        e = [np.mean([w[c]["speed_error"] for w in W.values() if w["group"] == g]) for g in (new, old)]      # a safer walker that follows worse is not simply better
        why += f"; mean speed error {e[0]:.3f} against {e[1]:.3f} m/s"
        R[key] = dict(result=word, numbers=why, vote=vote)
        out.append(f"{'READING' if vote else 'printed, no vote'} | {text}, {' '.join(c)}: {word.upper()} ({why})")
    return R, out


def read31(a):
    W = collect([a.out], EXAM)
    need({g: sum(w["group"] == g for w in W.values()) for g in ("START", "A", "B", "C", "ON", "OFF")} == dict(START=1, A=6, B=6, C=6, ON=6, OFF=6), "not the 31 walkers")
    bad = missed(W, [("hard", SLIP), ("hard", NORMAL)], False)
    asked = [("C_B", "C", "B", ("hard", SLIP), True, "T34, own fresh data against old data"), ("A_START", "A", "START", ("hard", SLIP), True, "T34, practice in H24 alone against START"),
             *((f"{x}_{y}_{f}", x, y, ("hard", f), False, t) for f in (SLIP, NORMAL) for x, y, t in (("ON", "OFF", "T37, with against without penalty"),)),
             ("C_B_normal", "C", "B", ("hard", NORMAL), False, "T34, own fresh data against old data"), ("A_START_normal", "A", "START", ("hard", NORMAL), False, "T34, practice in H24 alone against START")]
    R, L = lines_of(W, bad, asked)
    finish(a.out, "exam31", W, bad, R, L)


def ladder(a):
    run = Path(a.run)
    n = int((run / "pairs").read_text())                                       # 6 or 9, fixed by the time of the first training
    W = collect([run / "start", *(run / f"pair_{k}" for k in range(1, n + 1))], LADDER)
    need(n in MIN_PAIRS and {g: sum(w["group"] == g for w in W.values()) for g in ("START", *"hcnf")} == dict(START=1, h=n, c=n, n=n, f=n), f"not the {4 * n} walkers and START")
    bad = missed(W, [("usual", SLIP), ("usual", NORMAL)], True)
    H, U = ("hard", SLIP), ("usual", NORMAL)
    asked = [("C_H", "c", "h", H, True, "START's ordinary walking"), ("N_C", "n", "c", H, True, "near-falls on top"), ("F_N", "f", "n", H, True, "own falls on top"), ("F_N_normal", "f", "n", U, True, "own falls on top"),
             ("H_START", "h", "START", H, False, "practice in H24 against START"), *((f"{x}_{y}_usual", x, y, ("usual", SLIP), False, t) for x, y, t in (("c", "h", "START's ordinary walking"), ("n", "c", "near-falls on top"), ("f", "n", "own falls on top"))),
             ("C_H_normal", "c", "h", U, False, "START's ordinary walking"), ("N_C_normal", "n", "c", U, False, "near-falls on top")]
    R, L = lines_of(W, bad, asked, 3)
    finish(run, "ladder", W, bad, R, L)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    modes = dict(walkers=(walkers31, ("ws", "start", "out")), trained=(trained, ("run", "start", "pair", "out")), summary=(summary, ("out", "name")), read31=(read31, ("out",)), ladder=(ladder, ("run",)))
    for mode, (_, names) in modes.items():
        s = sub.add_parser(mode)
        for n in names:
            s.add_argument(f"--{n}", required=True)
        if mode == "summary":
            s.add_argument("--whole", action="store_true")
    a = p.parse_args(argv)
    try:
        modes[a.mode][0](a)
        return 0
    except (lp.L.Refuse, ValueError, KeyError, OSError) as e:
        print(f"EXAM STOP: {type(e).__name__}: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
