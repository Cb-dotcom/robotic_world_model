#!/usr/bin/env python3
"""Close the loop (orders 17.84; RULE-close-the-loop.md, a DRAFT): does START fall less when it has practised in a model refitted with a few robot minutes of its own? CPU only. Not started, not approved.

question  arm     START practises in                                                       models of the pairs 7601, 7602, 7603
day       h24     H24 as it is, the model T34's A practised in                             on this machine, the same file in the three pairs
          first   H24 refitted with the random arm's 10.7 robot minutes alone, with falls   from the first-day fits of this machine
e1        before  e1, the start model of the live run                                      from the laptop
          random  e1 and the 10.7 robot minutes with random commands                       from the laptop
          spread  e1 and the 10.7 robot minutes with commands by uncertainty               from the laptop

old       old     H24 refitted with its old data only, in the first-day recipe (orders 17.88 C)       from the fits of the control; "first", "h24" and START are read from the main question's folder (--main)
nofalls   nofalls H24 refitted with the 10.7 robot minutes without the episodes that ended in a fall (orders 17.98 C)     from the first-day fits (fr); its own folder, the others from --main

  pack   --root DIR --out NEW            laptop: nine models, the three walkers that practised in e1, their hashes and the cost of the live arms
  plan   --question Q --files DIR --out DIR ...       list.json of one question, before its first training; day needs the finished first-day fits (--fits DIR) and has its own folder OUT/day
  jobs   --out DIR --pair K --arms A,B   name, run, training seed, model of these trainings
  same   --out DIR --pair K --arm A      A differs from the first arm of its question only in the model; "old" and "nofalls" are compared with the main question and may come from another commit
  tests  --out DIR --what BLOCK --files DIR --start PT      the list of the recordings of one BLOCK (see BLOCKS)
  gate   --out DIR                       question e1: under 20 falls of the three e1 walkers together: exit 3, nothing after it starts
  wanted --main DIR                      control: exit 3 if reading 1 of the main question is not "safer"
  read_old --out DIR --main DIR --name N  control: first against old by the rule of reading 1
  read_nofalls --out DIR --main DIR --control DIR --exam JSON --ramp JSON --name N      nofalls against h24 by the rule of reading 1; the control is printed beside it if it is complete
  read   --out DIR --question Q --files DIR --ramp JSON --exam JSON --kept JSON --name N      the reading of every block that is complete; what is missing is named

READING, hard commands on x0.30. "safer" = at most half of the falls in total AND fewer in 3 of 3 pairs. Not decided: under 20 falls in the larger arm, or a missed guard. Else: not shown.
READING 2, question day, only after "safer": first against START: each walker under START's falls, the three together at most half of 3 x START.
GUARD   against START on the same recordings, as in the exam: speed ratio at least 0.90 of START's, speed error at most 1.25 times START's; hard commands, both floors.
FLOOR   more than 1.25 times the falls of the first arm plus 3 on the normal floor (sums of three): "and more often on the normal floor"; question day the same against 3 x START.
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

ARMS = dict(day=("h24", "first"), e1=("before", "random", "spread"), old=("old",), nofalls=("nofalls",))            # the first arm of each question is the one without the new data
RUN = ("before", "random", "spread", "first", "h24", "old", "nofalls")
FITS, PPO = (7601, 7602, 7603), {1: 8481, 2: 8482, 3: 8483}                    # pair K has fit FITS[K - 1]; the training seed is the same in all arms
H, U = ("hard", E.SLIP), ("hard", E.NORMAL)
GATE, HARD, FLOOR = [(*H, 8471)], [(*H, 8472), (*H, 8473)], [(*U, 8474), (*U, 8475)]
BLOCKS = {"gate": GATE, "start": HARD, "floor_start": FLOOR, **{f"{x}{k}": HARD for x in ("day", "main", "spread", "old", "nofalls") for k in (1, 2, 3)}, **{f"floor_{x}{k}": FLOOR for x in ("day", "old", "nofalls") for k in (1, 2, 3)}, "floor_main": FLOOR, "floor_spread": FLOOR}
WHO = dict(day=("h24", "first"), main=("before", "random"), spread=("spread",), old=("old",), nofalls=("nofalls",))   # one kind of test in each block, so a block is complete or it is not
READ = dict(day=("start", "floor_start", *(f"{x}{k}" for k in (1, 2, 3) for x in ("day", "floor_day"))), e1=("start", *(b for b in BLOCKS if b.startswith(("main", "spread"))), "floor_start", "floor_main", "floor_spread"), **{q: tuple(f"{x}{k}" for k in (1, 2, 3) for x in (q, f"floor_{q}")) for q in ("old", "nofalls")})
BESIDE = {"old": "first", "nofalls": "h24"}                                    # compared with this arm of the main question, which was trained at another commit
E1 = {7601: "e0546fd87394", 7602: "d0d31668f8e5", 7603: "58517dcc7021"}
OLD = {7601: "46aa914f0e68", 7602: "189935b5c337", 7603: "7e5b20e83c1d"}       # practised in e1 on 27 December
FALLS, USABLE = 20, {7601: 41, 7602: 28, 7603: 26}                             # own falls of the random arm that the trainer can use
WORDS = {g: f"In the simulator, on the slippery floor with hard commands, START had at most half the falls after practice in the model refitted with {x}, compared with practice in the model without them (3 of 3 models, one training seed each)"
         for g, x in dict(first="10.7 robot minutes", random="about 11 robot minutes of hard commands", spread="about 11 robot minutes of hard commands chosen by uncertainty").items()}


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
    files, out, m, day = Path(a.files), Path(a.out), load(Path(a.files) / "models.json"), a.question == "day"
    h24 = Path(a.t16_data).parents[2] / "t16_horizon_1205_1533/h24/wm.pt"
    LA.inputs(h24, Path(a.t16_data), Path(a.start_data), a.asset, a.pose_ref)
    need(sha(a.start).startswith(gp.START_SHA), f"{a.start} is not START")
    need(load(Path(a.t16_data) / "manifest.json")["startup_reset_share"] == gp.SHARE, "another share of reset starts")
    T = []
    for k, s in enumerate(FITS, 1):
        two = ARMS[a.question][:2]
        for arm in (*(two if k % 2 else two[::-1]), *ARMS[a.question][2:]):
            if arm == "h24":
                f, h = h24, sha(h24)
                need(h.startswith(gp.H24_SHA), f"{f} is not H24")
            elif arm in ("first", *BESIDE):
                d = Path(a.fits) / f"{dict(first='fd', old='fo', nofalls='fr')[arm]}_s{s}/stop"
                need((d / "reload_ok").is_file(), f"no finished first-day fit {s}")
                f, h = d / "wm_stop.pt", load(d / "option1.json")["model_sha256"]
            else:
                f, h = files / f"{arm}_s{s}.pt", m["models"][f"{arm}_s{s}"]
            need(sha(f) == h, f"{f} is another model")
            T.append(dict(name=f"{arm}_s{s}", arm=arm, pair=k, fit_seed=None if arm == "h24" else s, ppo_seed=PPO[k], run=PPO[k] * 10 + RUN.index(arm) + 1, model=str(f.resolve()), model_sha256=h))
    need(len({t["model_sha256"] for t in T} | set(m["models"].values())) == 9 + dict(day=4, e1=0, old=3, nofalls=3)[a.question], "two arms hold the same model")
    new, f = json.dumps(dict(start=str(Path(a.start).resolve()), start_sha256=sha(a.start), h24_sha256=sha(h24), updates=gp.UPDATES, startup_share=gp.SHARE, trainings=T, tool_sha256=[sha(__file__), sha(gp.__file__)]), indent=1), out / "list.json"
    need(not f.exists() or f.read_text() == new, f"{f} holds another plan")
    f.write_text(new)
    print(f"PLAN OK {sha(f)[:12]}: {len(T)} trainings")


def jobs(a):
    for t in load(Path(a.out) / "list.json")["trainings"]:
        if t["pair"] == int(a.pair) and t["arm"] in a.arms.split(","):
            print(t["name"], t["run"], t["ppo_seed"], t["model"])


def trained(a):
    return {**gp.walkers(a.out), **gp.walkers(Path(a.out) / "day")}


def same(a):
    W, one = {**trained(a), **(gp.walkers(Path(a.main) / "day") if a.arm in BESIDE else {})}, BESIDE.get(a.arm) or next(v[0] for v in ARMS.values() if a.arm in v)
    W = {w["arm"]: w for w in W.values() if w["pair"] == int(a.pair)}
    need({one, a.arm} <= set(W), f"pair {a.pair}: {sorted(W)}")
    only = {"created_utc", "run_num", "args.run_num", "resolved_config.model_architecture_config.resume_path", "world_model_checkpoint.path", "world_model_checkpoint.sha256"}      # as in the ladder
    x, y = (gp.flat(load(Path(W[g]["run_dir"]) / "run_args.json")) for g in (one, a.arm))
    need(x["git.dirty"] is False and y["git.dirty"] is False, f"pair {a.pair}: a training ran with changed code")
    if a.arm in BESIDE:                                                        # source/, e1_train.py and run_provenance.py are the same in both commits (orders 17.98 B)
        only.add("git.commit")
    bad = sorted(k for k in set(x) | set(y) if k not in only and x.get(k, "-") != y.get(k, "-"))
    need(not bad, f"pair {a.pair}, {a.arm}: the trainings also differ in {bad[:5]}")
    print(f"PAIR {a.pair} OK: {one} and {a.arm} differ only in the model")


def tests(a):
    out, W, base = Path(a.out), {}, a.what.removeprefix("floor_")
    if a.what in ("gate", "start", "floor_start"):
        W["START"] = E.start(a.start)
    if a.what == "gate":
        for s, h in OLD.items():
            f = Path(a.files) / f"walker_e1_s{s}.pt"
            need(sha(f).startswith(h), f"{f} is another walker")
            W[f"e1_s{s}"] = "e1", FITS.index(s) + 1, f.resolve(), sha(f)
    elif base != "start":
        arms, pairs = WHO[base.rstrip("123")], {int(base[-1])} if base[-1] in "123" else {1, 2, 3}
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
        print(f"NO ROOM: under {FALLS} falls in three recordings: too few falls to find a difference; the advisor decides again")
        return 3
    print("GATE OK: there is room")


def complete(d):
    return (d / "list.json").is_file() and all((d / r["name"] / "summary.json").is_file() for r in load(d / "list.json")["recordings"])


def beside(a):
    """printed only: other seeds and other pages, never in a vote"""
    L, c = [], " ".join(H)
    if Path(a.exam).is_file():
        w = load(a.exam)["walkers"]
        L += [f"printed, no vote | OTHER SEEDS (the exam's), {x}, falls of each walker in two recordings: START {w['START'][x]['falls']}; "
              + "; ".join(f"{g} {', '.join(str(v[x]['falls']) for v in w.values() if v['group'] == g)}" for g in ("A", "C", "ON")) for x in (c, " ".join(U))]
        L.append("A practised in H24 alone, C and ON in H24 refitted with about 96 robot minutes of START's ordinary walking with 2 to 6 falls")
    else:
        L.append("NOT THERE: the exam's falls")
    if Path(a.ramp).is_file():
        w = load(a.ramp)["walkers"]
        L.append(f"printed, no vote | OTHER SEEDS (the exam's), {c}, falls in two recordings: START with the ramp {w['START with ramp'][c]['falls']}, START itself {w['START'][c]['falls']}")
    else:
        L.append("NOT THERE: START with the ramp")
    return L


def read(a):
    out, W, there, L, t = Path(a.out), {}, [], [], {}
    one, *new = ARMS[a.question]
    for b in READ[a.question]:
        if complete(out / "tests" / b):
            there.append(b)
            for n, w in E.collect([out / "tests" / b], BLOCKS[b]).items():
                W.setdefault(n, {}).update(w)
    size = dict(START=1, **dict.fromkeys(ARMS[a.question], 3))
    full = lambda g, c: sum(w["group"] == g and c in w for w in W.values()) == size[g]
    arms = [g for g in ARMS[a.question] if full(g, H)]
    need(full("START", H) and {one, new[0]} <= set(arms), f"the main question is not complete, only {there}")
    W = {n: w for n, w in W.items() if w["group"] in ("START", *arms)}
    floor = [g for g in arms if full(g, U)] if full("START", U) and full(one, U) else []
    E.MIN_PAIRS[3] = 3                                                         # "fewer in 3 of 3 pairs"
    bad = {}
    for c in (H, *([U] if floor else [])):
        for n, why in E.missed({n: w for n, w in W.items() if c in w}, [c], False).items():
            bad.setdefault(n, []).extend(why)
    fell = lambda g, c: sum(w[c]["falls"] for w in W.values() if w["group"] == g)
    over = lambda g, base: fell(g, U) > 1.25 * base + 3
    more = {g: over(g, fell(one, U)) for g in floor if g != one}
    more_start = {g: over(g, 3 * fell("START", U)) for g in more if g == "first"}
    new = [g for g in new if g in arms]
    text = dict(first="practice in H24 with 10.7 robot minutes against H24 alone", random="live run with random commands against none", spread="live run with commands by uncertainty against none")
    asked = [*((g, g, one, H, True, text[g]) for g in new), *((f"{g}_normal", g, one, U, False, text[g]) for g in new if g in floor), *(((f"{g}_START", g, "START", H, False, f"{g} against START")) for g in arms),
             *([("spread_random", "spread", "random", H, False, "uncertainty against random commands")] if "spread" in new else [])]
    R, lines = E.lines_of(W, bad, asked)
    L += lines
    if not floor or len(floor) < len(arms):
        L.append("PRELIMINARY | the normal floor is not complete, so its walking guard is not read: every word above can still become not decided")
    if "spread" in new:
        L.append("Different words for random and spread do not say which one is better; the live run could not rank the arms, and three pairs cannot show it.")
    if a.question == "day" and R["first"]["result"] == "safer":
        s, f = fell("START", H), [w[H]["falls"] for w in W.values() if w["group"] == "first"]
        R["half_of_START"] = all(x < s for x in f) and 2 * sum(f) <= 3 * s
        L.append(f"READING 2 | first against START, {' '.join(H)}: falls {f} against {s} for each walker: {'EACH FEWER AND TOGETHER AT MOST HALF' if R['half_of_START'] else 'NOT SHOWN'}")
    for g in new:
        if R[g]["result"] == "safer" and g in more:
            t[g] = WORDS[g] + (", and at most half of START's own falls" if R.get("half_of_START") else "") + (", and more often on the normal floor" if more[g] else "") + (", and more often than START on the normal floor" if more_start.get(g) else "") + "."
            L.append(f"SENTENCE | {t[g]}")
        elif R[g]["result"] == "safer":
            L.append(f"NO SENTENCE YET | {g}: safer on the slippery floor, the normal floor is not complete; guard and sentence need it")
    L += [f"normal floor, hard commands: {g} {fell(g, U)} falls, {one} {fell(one, U)}, limit {1.25 * fell(one, U) + 3:.1f}: {'MORE OFTEN on the normal floor' if x else 'within the limit'}" for g, x in more.items()]
    L += [f"normal floor, hard commands: {g} {fell(g, U)} falls, 3 x START {3 * fell('START', U)}, limit {3.75 * fell('START', U) + 3:.1f}: {'MORE OFTEN THAN START' if x else 'within the limit'}" for g, x in more_start.items()]
    L += [f"falls for each walker in two recordings, {' '.join(c)}: " + ", ".join(f"{g} {fell(g, c) / size[g]:.1f}" for g in size if full(g, c)) for c in (H, U) if full("START", c)] + beside(a)
    cost = load(Path(a.files) / "models.json")["cost"]
    if a.question == "day":
        L.append("cost: " + "; ".join(f"pair {s}: {USABLE[s]} own usable falls in {cost[str(s)]['random']['robot_minutes']:.1f} robot minutes" for s in FITS))
        k = load(a.kept)["pairs"] if Path(a.kept).is_file() else {}
        L += ["kept (share of the real tipping before a fall) of the first-day models: " + (", ".join(f"{s} {v['kept']:.2f}" for s, v in k.items()) or "NOT THERE, the line a_room makes it"),
              "The false falls and the guards of the first-day models are read on the laptop (RULE-first-day.md). If a model misses its guard, its row is marked 'guard missed', reading 1 stays, and the word is refitted, never repaired."]
    else:
        L += [f"cost of the live run {s}: " + ", ".join(f"{k} {v['falls']} falls in {v['robot_minutes']:.1f} robot minutes" for k, v in x.items()) for s, x in cost.items()]
        L.append("The refitted models also show more false falls: 1 to 2 % before, 4 to 5 % after. This test cannot tell 'shows the right falls' from 'tips more often'. These minutes come on top of e1, which holds START's near-falls from 1,024 robot minutes. Not allowed: eleven minutes are enough.")
    L += [f"NOT COMPLETE: {b}" for b in READ[a.question] if b not in there]
    L += ["Why is open: the new data are falls and recoveries together, and walkers also got safer in models that show few of START's falls.", "NOT SHOWN is not no effect: if the falls are really halved, three pairs give the word safer in only 38 to 48 % of such tests."]
    E.finish(out, a.name, W, bad, dict(R, sentences=t, more_on_the_normal_floor=more, more_than_START_on_the_normal_floor=more_start, complete=there), L)


def main_result(a):
    """the main question's own result; the control has a meaning only after "safer" """
    f = Path(a.main) / "day.json"
    need(f.is_file(), f"{f} is not there: the main question is not read yet")
    return load(f)["readings"]["first"]


def wanted(a):
    r = main_result(a)["result"]
    print(f"READING 1 of the main question: {r}")
    if r != "safer":
        print("THE CONTROL IS NOT NEEDED: it runs only when reading 1 says safer")
        return 3


def walkers_of(*parts):
    """the walkers of these (folder, question) together, every one complete; and who misses the guard"""
    W, size = {}, dict(START=1, **{g: 3 for _, q in parts for g in ARMS[q]})
    for root, q in parts:
        for b in READ[q]:
            need(complete(Path(root) / "tests" / b), f"{b} is not complete: nothing is read")
            for n, w in E.collect([Path(root) / "tests" / b], BLOCKS[b]).items():
                W.setdefault(n, {}).update(w)
    need({g: sum(w["group"] == g and {H, U} <= set(w) for w in W.values()) for g in size} == size and len(W) == sum(size.values()), f"not the {sum(size.values())} walkers: {sorted(W)}")
    E.MIN_PAIRS[3] = 3                                                         # "fewer in 3 of 3 pairs"
    return W, E.missed(W, [H, U], False)


def as_read(a, R):
    one = main_result(a)
    need((one["result"], one["numbers"]) == (R["first_h24"]["result"], R["first_h24"]["numbers"]), "the main question's recordings give another reading 1 than day.json")


def each(W, groups):
    return [f"falls for each walker in two recordings, {' '.join(c)}: " + "; ".join(f"{g} {', '.join(str(w[c]['falls']) for w in W.values() if w['group'] == g)}" for g in groups) for c in (H, U)]


def read_old(a):
    """first against old, by the rule of reading 1; first, h24 and START are the main question's own recordings"""
    W, bad = walkers_of((a.main, "day"), (a.out, "old"))
    x, o = "practice after the refit with 10.7 new robot minutes", "after the refit with old data only"
    R, L = E.lines_of(W, bad, [("first_old", "first", "old", H, True, f"{x} against {o}"), ("first_h24", "first", "h24", H, False, "reading 1 of the main question again"), ("old_h24", "old", "h24", H, False, f"{o} against H24 as it is"),
                               ("old_START", "old", "START", H, False, f"{o} against START"), ("first_old_normal", "first", "old", U, False, f"{x} against {o}"), ("old_h24_normal", "old", "h24", U, False, f"{o} against H24 as it is")])
    as_read(a, R)
    R["sentence"] = "The new minutes made START safer, not the refit alone." if R["first_old"]["result"] == "safer" else "It is not shown that the new minutes are the reason."
    L.append(f"SENTENCE | {R['sentence']}")
    if R["old_h24"]["result"] == "safer":
        L.append("ALSO SAFER, no vote | the refit with old data only had at most half of H24's falls too: say this in the same sentence")
    L += each(W, ("START", "h24", "old", "first"))
    L += ["OTHER SEEDS AND ANOTHER REFIT RECIPE, no vote: in the exam practice after a refit with old data (B) gave 1,029 falls against 1,108 (A, H24 alone), six walkers each.",
          "Which part of the new minutes helps stays open: they are falls and recoveries together, on the slippery floor with hard commands.",
          "NOT SHOWN is not no effect: if the falls are really halved, three pairs give the word safer in only 38 to 48 % of such tests."]
    E.finish(a.out, a.name, W, bad, R, L)


def read_nofalls(a):
    """nofalls against h24, by the rule of reading 1 (orders 17.98 C, RULE-no-falls-in-the-data.md)"""
    old = all(complete(Path(a.control) / "tests" / b) for b in READ["old"])
    W, bad = walkers_of((a.main, "day"), (a.out, "nofalls"), *([(a.control, "old")] if old else []))
    x = "practice after the refit without the falling episodes"
    R, L = E.lines_of(W, bad, [("nofalls_h24", "nofalls", "h24", H, True, f"{x} against H24 alone"), ("first_h24", "first", "h24", H, False, "reading 1 of the main question again"), ("nofalls_first", "nofalls", "first", H, False, f"{x} against the refit with them"),
                               *([("nofalls_old", "nofalls", "old", H, False, f"{x} against the refit with old data only"), ("old_h24", "old", "h24", H, False, "the refit with old data only against H24 alone")] if old else []),
                               ("nofalls_START", "nofalls", "START", H, False, f"{x} against START"), ("nofalls_h24_normal", "nofalls", "h24", U, False, f"{x} against H24 alone")])
    as_read(a, R)
    fell = lambda g: sum(w[U]["falls"] for w in W.values() if w["group"] == g)
    limit = {"and more often on the normal floor": 1.25 * fell("h24") + 3, "and more often than START on the normal floor": 1.25 * 3 * fell("START") + 3}
    L += [f"normal floor, hard commands: nofalls {fell('nofalls')} falls, limit {v:.1f}: {k if fell('nofalls') > v else 'within the limit'}" for k, v in limit.items()]
    if R["nofalls_h24"]["result"] == "safer":
        R["sentence"] = ("START had at most half the falls after practice in the model refitted with the 10.7 robot minutes, also when the episodes with a fall were left out of the data, compared with practice in H24 alone" + "".join(f", {k}" for k, v in limit.items() if fell("nofalls") > v)
                         + ("; the refit alone also lowered the falls" if old and R["old_h24"]["result"] == "safer" else "") + ".")
        L.append(f"SENTENCE | {R['sentence']}")
    if not old:
        L.append("NOT THERE: old, the control is not complete. Before the sentence is used: is old also safer than h24? Then add '; the refit alone also lowered the falls'")
    L += each(W, ("START", "h24", *(["old"] if old else []), "nofalls", "first")) + beside(a)
    L += ["ALWAYS BESIDE IT: the robot did fall 41, 28 and 26 times in these minutes; the episodes were only left out. Not allowed: 'no falls are needed', 'a robot can pay this'.",
          "The false falls and the guards of the three models without falls are read on the laptop (RULE-first-day.md); a missed guard is marked in the row, the reading stays.",
          "NOT SHOWN is not no effect: if the falls are really halved, three pairs give the word safer in only 38 to 48 % of such tests."]
    E.finish(a.out, a.name, W, bad, dict(R, control_complete=old), L)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    modes = dict(pack=(pack, ("root", "out")), plan=(plan, ("question", "files", "fits", "start", "t16-data", "start-data", "asset", "pose-ref", "out")), jobs=(jobs, ("out", "pair", "arms")), same=(same, ("out", "pair", "arm")),
                 tests=(tests, ("out", "what", "files", "start")), gate=(gate, ("out",)), read=(read, ("out", "question", "files", "ramp", "exam", "kept", "name")),
                 wanted=(wanted, ("main",)), read_old=(read_old, ("out", "main", "name")), read_nofalls=(read_nofalls, ("out", "main", "control", "exam", "ramp", "name")))
    choice = dict(what=tuple(BLOCKS), question=tuple(ARMS))
    for mode, (_, names) in modes.items():
        s = sub.add_parser(mode)
        for n in names:
            s.add_argument(f"--{n}", required=True, choices=choice.get(n))
        if mode == "same":
            s.add_argument("--main")
    a = p.parse_args(argv)
    try:
        return modes[a.mode][0](a) or 0
    except (ValueError, KeyError, OSError) as e:
        print(f"LOOP STOP: {type(e).__name__}: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
