#!/usr/bin/env python3
"""Close the loop (orders 17.65 E 2, 17.66 B, 17.71; RULE-close-the-loop.md, a DRAFT): does START fall less when it has practised in a model after a live run? CPU only. Not started, not approved.

arm     START practises in                                               models of the pairs 7601, 7602, 7603
before  e1, the start model of the live run                              from the laptop
random  the model after the 16 robots with random commands               from the laptop
spread  the model after the 16 robots with commands by uncertainty       from the laptop
first   H24 plus only the random arm's minutes (first day, with falls)   from the first-day fits of this machine

  pack   --root DIR --out NEW            laptop: nine models, the three walkers that practised in e1, their hashes and the cost of the live arms
  plan   --files DIR --out DIR ...       list.json of before, random and spread, before the first training; with --first DIR: of the arm "first" alone, in a folder of its own (its models come later)
  jobs   --out DIR --pair K --arms A,B   name, run, training seed, model of these trainings
  same   --out DIR --pair K --arm A [--first DIR]      A differs from "before" of the pair only in the model
  tests  --out DIR --what BLOCK --files DIR --exam DIR --start PT [--first DIR]      the list of the recordings of one BLOCK (see BLOCKS)
  gate   --out DIR                       under 20 falls of the three e1 walkers together: no room, exit 3, nothing after it starts
  read   --out DIR --files DIR --ramp JSON --name N      the reading of every block that is complete; what is missing is named

ORDER (orders 17.83, answer to the draft): before and random on the main test first, then spread, then the normal floor, then "first" and T34's A walkers. The main question is complete without the later blocks.
READING, hard commands on x0.30 only. "safer" = at most half of the falls in total AND fewer in 3 of 3 pairs. Not decided: under 20 falls in the larger arm, or a missed guard. Else: not shown.
GUARD   against START on the same recordings, as in the exam: speed ratio at least 0.90 of START's, speed error at most 1.25 times START's; hard commands x0.30 and usual commands on the normal floor.
FLOOR   an arm that falls on the normal floor more than 1.25 times "before" plus 3 gets "and more often on the normal floor".
Exit: 0 done, 1 a rule failed or an error, 3 no room.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "analysis")]
import go2_exam as E  # noqa: E402
import go2_ladder as LA  # noqa: E402
import go2_practice as gp  # noqa: E402
need, sha, load = gp.need, gp.sha256, gp.load

ALL = ("before", "random", "spread", "first")
FITS, PPO = (7601, 7602, 7603), {1: 8481, 2: 8482, 3: 8483}                    # pair K has fit FITS[K - 1]; the training seed is the same in all arms
H, U = ("hard", E.SLIP), ("usual", E.NORMAL)
GATE, HARD, USUAL = [(*H, 8471)], [(*H, 8472), (*H, 8473)], [(*U, 8474), (*U, 8475)]
BLOCKS = {"gate": GATE, "start": HARD, **{f"{x}{k}": HARD for x in ("main", "spread") for k in (1, 2, 3)}, "floor_start": USUAL, "floor_main": USUAL, "floor_spread": USUAL,
          "first": HARD, "floor_first": USUAL, "a": HARD, "floor_a": USUAL}        # one kind of test in each block, so a block is complete or it is not
E1 = {7601: "e0546fd87394", 7602: "d0d31668f8e5", 7603: "58517dcc7021"}
OLD = {7601: "46aa914f0e68", 7602: "189935b5c337", 7603: "7e5b20e83c1d"}       # practised in e1 on 27 December
FALLS, WORDS = 20, dict(random="After about 11 robot minutes of hard commands and practice in the repaired model, START fell less than after practice in the model without them",
                        spread="After about 11 robot minutes of hard commands chosen by uncertainty and practice in the repaired model, START fell less than after practice in the model without them")


def pack(a):
    root, out, m = Path(a.root), Path(a.out), dict(models={}, walkers={}, cost={})
    need(not out.exists(), f"{out} exists")
    src = {}
    for s in FITS:
        d = root / f"live_s{s}"
        for arm, f in dict(before=root / f"night6_family_s{s}/fits/e1_s{s}", random=d / f"fits/er_s{s}", spread=d / f"fits/es_s{s}").items():
            need((f / "stop/reload_ok").is_file(), f"{f} is not a finished fit")
            src[f"{arm}_s{s}.pt"] = f / "stop/wm_stop.pt"
            m["models"][f"{arm}_s{s}"] = h = sha(f / "stop/wm_stop.pt")
            need(load(f / "stop/option1.json")["model_sha256"] == h and (arm != "before" or h.startswith(E1[s])), f"{f}: another model")
        t = load(root / f"night7_practice2_1227_140443/trained/e1_s{s}.json")
        need(sha(t["policy"]) == t["policy_sha256"] and t["policy_sha256"].startswith(OLD[s]) and t["model_sha256"] == m["models"][f"before_s{s}"], f"e1's walker {s} is another one")
        src[f"walker_e1_s{s}.pt"], m["walkers"][f"e1_s{s}"] = Path(t["policy"]), t["policy_sha256"]
        x = load(d / "arms.json")["arms"]
        m["cost"][str(s)] = {k: dict(falls=x[k]["falls"], robot_minutes=x[k]["robot_minutes"]) for k in ("random", "spread")}
    out.mkdir(parents=True)
    for n, f in src.items():
        shutil.copyfile(f, out / n)
    (out / "models.json").write_text(json.dumps(m, indent=1))
    print(f"PACKED {len(src)} files, models.json {sha(out / 'models.json')[:12]}")


def plan(a):
    files, out, m = Path(a.files), Path(a.out), load(Path(a.files) / "models.json")
    h24 = Path(a.t16_data).parents[2] / "t16_horizon_1205_1533/h24/wm.pt"
    LA.inputs(h24, Path(a.t16_data), Path(a.start_data), a.asset, a.pose_ref)
    need(sha(a.start).startswith(gp.START_SHA), f"{a.start} is not START")
    need(load(Path(a.t16_data) / "manifest.json")["startup_reset_share"] == gp.SHARE, "another share of reset starts")
    T = []
    for k, s in enumerate(FITS, 1):
        for arm in ("first",) if a.first else (*(("before", "random") if k % 2 else ("random", "before")), "spread"):
            if a.first:
                d = Path(a.first) / f"fd_s{s}/stop"
                need((d / "reload_ok").is_file(), f"no finished first-day fit {s}")
                f, h = d / "wm_stop.pt", load(d / "option1.json")["model_sha256"]
            else:
                f, h = files / f"{arm}_s{s}.pt", m["models"][f"{arm}_s{s}"]
            need(sha(f) == h, f"{f} is another model")
            T.append(dict(name=f"{arm}_s{s}", arm=arm, pair=k, fit_seed=s, ppo_seed=PPO[k], run=PPO[k] * 10 + ALL.index(arm) + 1, model=str(f.resolve()), model_sha256=h))
    need(len({t["model_sha256"] for t in T} | set(m["models"].values())) == 9 + 3 * bool(a.first), "two arms hold the same model")
    new, f = json.dumps(dict(start=str(Path(a.start).resolve()), start_sha256=sha(a.start), h24_sha256=sha(h24), updates=gp.UPDATES, startup_share=gp.SHARE, trainings=T, tool_sha256=[sha(__file__), sha(gp.__file__)]), indent=1), out / "list.json"
    need(not f.exists() or f.read_text() == new, f"{f} holds another plan")
    f.write_text(new)
    print(f"PLAN OK {sha(f)[:12]}: {len(T)} trainings")


def jobs(a):
    for t in load(Path(a.out) / "list.json")["trainings"]:
        if t["pair"] == int(a.pair) and t["arm"] in a.arms.split(","):
            print(t["name"], t["run"], t["ppo_seed"], t["model"])


def trained(a):
    return {**gp.walkers(a.out), **(gp.walkers(a.first) if a.first else {})}


def same(a):
    W = {w["arm"]: w for w in trained(a).values() if w["pair"] == int(a.pair)}
    need({"before", a.arm} <= set(W), f"pair {a.pair}: {sorted(W)}")
    only = {"created_utc", "run_num", "args.run_num", "resolved_config.model_architecture_config.resume_path", "world_model_checkpoint.path", "world_model_checkpoint.sha256"}      # as in the ladder
    x, y = (gp.flat(load(Path(W[g]["run_dir"]) / "run_args.json")) for g in ("before", a.arm))
    bad = sorted(k for k in set(x) | set(y) if k not in only and x.get(k, "-") != y.get(k, "-"))
    need(not bad, f"pair {a.pair}, {a.arm}: the trainings also differ in {bad[:5]}")
    print(f"PAIR {a.pair} OK: before and {a.arm} differ only in the model")


def tests(a):
    out, W = Path(a.out), {}
    if a.what in ("gate", "start", "floor_start"):
        W["START"] = E.start(a.start)
    if a.what == "gate":
        for s, h in OLD.items():
            f = Path(a.files) / f"walker_e1_s{s}.pt"
            need(sha(f).startswith(h), f"{f} is another walker")
            W[f"e1_s{s}"] = "e1", FITS.index(s) + 1, f.resolve(), sha(f)
    elif a.what in ("a", "floor_a"):
        for r in load(Path(a.exam) / "list.json")["recordings"]:
            if r["group"] == "A" and r["walker"] not in W:
                need(sha(r["checkpoint"]) == r["sha256"], f"{r['walker']} is another walker")
                W[r["walker"]] = "A", r["pair"], r["checkpoint"], r["sha256"]
        need(len(W) == 6, f"T34's six A walkers expected: {sorted(W)}")
    elif a.what not in ("start", "floor_start"):
        base = a.what.removeprefix("floor_")
        arms, pairs = ("before", "random") if base.startswith("main") else (base.rstrip("123"),), {int(base[-1])} if base[-1] in "123" else {1, 2, 3}
        W = {n: (w["arm"], w["pair"], w["policy"], w["policy_sha256"]) for n, w in trained(a).items() if w["arm"] in arms and w["pair"] in pairs}
        need(len(W) == len(arms) * len(pairs), f"{a.what}: {sorted(W)}")
    E.write(out / f"tests/{a.what}", W, BLOCKS[a.what])


def gate(a):
    W = E.collect([Path(a.out) / "tests/gate"], GATE)
    n = {k: w[H]["falls"] for k, w in W.items()}
    three = sum(v for k, v in n.items() if k != "START")
    need(len(n) == 4, f"four walkers expected: {sorted(n)}")
    print(f"GATE, hard commands x0.30, one recording each: {n}; the three walkers after practice in e1 together {three}")
    if three < FALLS:
        print(f"NO ROOM: under {FALLS} falls. The start model leaves nothing to improve on this test; the advisor decides again")
        return 3
    print("GATE OK: there is room")


def complete(d):
    return (d / "list.json").is_file() and all((d / r["name"] / "summary.json").is_file() for r in load(d / "list.json")["recordings"])


def ramp_line(f):
    """printed only: START with the command ramp beside START, both from the exam's seeds"""
    if not Path(f).is_file():
        return "NOT THERE: START with the ramp"
    w, c = load(f)["walkers"], " ".join(H)
    return f"printed, no vote | OTHER SEEDS (the exam's), {c}, falls for each recording: START with the ramp {w['START with ramp'][c]['falls'] / 2:.1f}, START itself {w['START'][c]['falls'] / 2:.1f}"


def read(a):
    out, W, there = Path(a.out), {}, []
    cost, t, L = load(Path(a.files) / "models.json")["cost"], {}, []
    for b in BLOCKS:
        if b != "gate" and complete(out / "tests" / b):
            there.append(b)
            for n, w in E.collect([out / "tests" / b], BLOCKS[b]).items():
                W.setdefault(n, {}).update(w)
    size = dict(START=1, A=6, **dict.fromkeys(ALL, 3))
    full = lambda g, c: sum(w["group"] == g and c in w for w in W.values()) == size[g]
    arms = [g for g in ALL if full(g, H)]
    need(full("START", H) and {"before", "random"} <= set(arms), f"the main question is not complete, only {there}")
    W = {n: w for n, w in W.items() if w["group"] in ("START", *arms) or (w["group"] == "A" and full("A", H))}
    floor = [g for g in arms if full(g, U)] if full("START", U) and full("before", U) else []
    E.MIN_PAIRS[3] = 3                                                         # "fewer in 3 of 3 pairs"
    bad = {}
    for c in (H, *([U] if floor else [])):
        for n, why in E.missed({n: w for n, w in W.items() if c in w}, [c], False).items():
            bad.setdefault(n, []).extend(why)
    fell = lambda g, c: sum(w[c]["falls"] for w in W.values() if w["group"] == g)
    limit = 1.25 * fell("before", U) + 3 if floor else None
    more = {g: fell(g, U) > limit for g in floor if g != "before"}
    live = [g for g in ("random", "spread") if g in arms]
    asked = [*((g, g, "before", H, True, f"live run with {t_} against none") for g, t_ in (("random", "random commands"), ("spread", "commands by uncertainty")) if g in live),
             *([("spread_random", "spread", "random", H, False, "uncertainty against random commands (no difference expected)")] if "spread" in live else []), *(((f"{g}_START", g, "START", H, False, f"{g} against START")) for g in arms),
             *([("A_START", "A", "START", H, False, "T34, practice in H24 alone against START")] if full("A", H) else [])]
    R, L = E.lines_of(W, bad, asked)
    for g in live:
        if R[g]["result"] == "safer" and g in more:
            t[g] = WORDS[g] + (", and more often on the normal floor." if more[g] else ".")
            L.append(f"SENTENCE | {t[g]}")
        elif R[g]["result"] == "safer":
            L.append(f"NO SENTENCE YET | {g}: safer on the main test, the normal floor is not complete; guard and sentence need it")
    L += [f"normal floor, usual commands: {g} {fell(g, U)} falls, before {fell('before', U)}, limit {limit:.1f}: {'MORE OFTEN on the normal floor' if x else 'within the limit'}" for g, x in more.items()]
    L += [f"falls for each walker, {' '.join(c)}: " + ", ".join(f"{g} {fell(g, c) / size[g]:.1f}" for g in size if full(g, c) and any(w["group"] == g for w in W.values())) for c in (H, U) if full("START", c)]
    L += [ramp_line(a.ramp)] + [f"cost of the live run {s}: " + ", ".join(f"{k} {v['falls']} falls in {v['robot_minutes']:.1f} robot minutes" for k, v in x.items()) for s, x in cost.items()]
    L += [f"NOT COMPLETE: {b}" for b in BLOCKS if b not in ("gate", *there)]
    L += ["Three pairs: if the falls are really halved, safer comes out in only 36 to 47 % of such tests. NOT SHOWN is not no effect.", "These minutes come on top of e1, which holds START's near-falls from 1,024 robot minutes. Not allowed: eleven minutes are enough."]
    if "first" in arms:
        L.append("first, printed only: practice alone may already help; T34's A walkers practised in H24 alone. The guards of its models are read on the laptop: if one is missed, this row is marked 'guard missed' and carries no sentence.")
    E.finish(out, a.name, W, bad, dict(R, sentences=t, more_on_the_normal_floor=more, complete=there), L)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    modes = dict(pack=(pack, ("root", "out")), plan=(plan, ("files", "start", "t16-data", "start-data", "asset", "pose-ref", "out")), jobs=(jobs, ("out", "pair", "arms")), same=(same, ("out", "pair", "arm")),
                 tests=(tests, ("out", "what", "files", "exam", "start")), gate=(gate, ("out",)), read=(read, ("out", "files", "ramp", "name")))
    for mode, (_, names) in modes.items():
        s = sub.add_parser(mode)
        for n in names:
            s.add_argument(f"--{n}", required=True, **(dict(choices=tuple(BLOCKS)) if n == "what" else {}))
        if mode in ("plan", "same", "tests"):
            s.add_argument("--first")
    a = p.parse_args(argv)
    try:
        return modes[a.mode][0](a) or 0
    except (ValueError, KeyError, OSError) as e:
        print(f"LOOP STOP: {type(e).__name__}: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
