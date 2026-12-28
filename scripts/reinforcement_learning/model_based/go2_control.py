#!/usr/bin/env python3
"""Jobs 4 and 7 of orders 17.51, 17.57 and 17.58. CPU only; go2_control_jobs.sh trains and records.

JOB 4 (RULE-penalty-control.md): is it the uncertainty? START practises 300 updates in T37's six models; five arms, all fresh, same training seed in a block
  on ON as T37 (weight -1) | off (weight 0) | mix pays another robot's uncertainty |
     const pays ON's mean cost of the same update | near pays the squared distance to START (penalty_control.py)
JOB 7 (RULE-sisters-practise.md): T20's six sisters practise 300 updates in H24 (h) and in w6a (f), three trainings each, their own saved optimizer

  plan4 / plan7   check every input by hash, write list.json before the first training
  jobs --only X   name, run, seed, penalty weight, source, start walker, model of block / sister X
  trained --name  go2_practice.trained plus the penalty source and its record
  weight          job 4: the weight of near on the extra seed: prints "TRY NAME" or writes weight.json
  same --only X   the trainings of a block / of a sister's pair differ only in what they should
  cells --only X  the lists of the tests of a block (0 = START, or the sisters before practice)
  cell --dir D    checks one cell of T37's start test or standard test and writes D/cell.json; only then it counts
  read4 / read7   the readings; everything planned must be there
Exit: 0 done, 1 a rule failed or an error.
"""
import argparse
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "analysis")]
import go2_exam as ex  # noqa: E402
import go2_practice as gp  # noqa: E402
from imagination_recorder import KINDS as FALLS  # noqa: E402
need, sha, load = gp.need, gp.sha256, gp.load

INVENTORY = "2459abb9af299279a72536eb950e93bf07c191a84bcafbfbfb5c35f9feb5d26a"                  # T37's six models
ARMS4, BLOCKS, TRIES = ("on", "off", "mix", "const", "near"), range(1, 7), 5
WEIGHT = dict(on=-1.0, off=0.0, mix=-1.0, const=-1.0, near=-1.0)
TOL, KNOWS = dict(mix=0.05, const=0.05, near=0.20), 0.10                       # cost against ON's; most correlation of mix with the own value inside the groups
SPAWN, STANDARD, HARD4 = (8421, 8422), 8423, [("hard", ex.SLIP, 8425)]
STARTS, FACTOR, NOISE = 6400, 0.80, 1.25                                        # T37's ratio; an arm "does the same" only with at most 1.25 x ON's falls
SPEED, TRACK, SPEED2, TRACK2 = 0.80, 0.030, 0.80, 0.030                         # T37's guards G1 and G2
SISTERS7 = ("ON2001", "ON2002", "ON2003", "OFF2001", "OFF2002", "OFF2003")
FITS, PPO7 = (7621, 7622, 7623), (8431, 8432, 8433)
TEST7 = [("hard", ex.SLIP, 8441), ("hard", ex.SLIP, 8442), ("usual", ex.NORMAL, 8443), ("usual", ex.NORMAL, 8444)]


def store(out, plan):
    f, new = Path(out) / "list.json", json.dumps(plan, indent=1)
    need(not f.exists() or f.read_text() == new, f"{f} holds another plan")
    f.write_text(new)
    print(f"PLAN OK {sha(f)[:12]}: {len(plan['trainings'])} trainings")


def inputs(a):
    import go2_ladder as gl
    t16 = Path(a.t16_data)
    gl.inputs(t16.parents[2] / "t16_horizon_1205_1533/h24/wm.pt", t16, Path(a.start_data), a.asset, a.pose_ref)
    need(sha(a.start).startswith(gp.START_SHA), f"{a.start} is not START")
    return dict(start=str(Path(a.start).resolve()), start_sha256=sha(a.start), updates=gp.UPDATES, startup_share=gp.SHARE, tool_sha256=[sha(__file__), sha(gp.__file__), sha(HERE / "penalty_control.py")])


# ------------------------------------------------------------------------------------------------------- job 4
def plan4(a):
    runs = list((Path(a.ws) / "wt/t37/logs/p2").glob("t37_replication_*/report/report.json"))
    need(len(runs) == 1, f"{len(runs)} reports of T37, 1 expected")
    r = load(runs[0])
    need(r["inventory_sha256"] == INVENTORY and [p["block"] for p in r["pairs"]] == list(BLOCKS), "not T37's six models")
    model = {p["block"]: (p["model"], p["model_sha256"]) for p in r["pairs"]}
    for f, h in model.values():
        need(Path(f).is_file() and sha(f) == h, f"{f} is not the model of T37")
    T = []
    def add(name, arm, k, rep, seed, n, **more):
        T.append(dict(name=name, arm=arm, block=k, rep=rep, ppo_seed=seed, run=seed * 10 + n, penalty_weight=WEIGHT[arm], model=model[k or 1][0], model_sha256=model[k or 1][1], **more))
    add("on_x", "on", 0, 0, 8400, 1)                                            # the extra seed, model 1: never read
    for n in range(1, TRIES + 1):
        add(f"near_x{n}", "near", 0, 0, 8400, n + 1)
    for rep in (1, 2):
        for k in BLOCKS:
            rest = ARMS4[1:][k % 4:] + ARMS4[1:][:k % 4]                        # ON first, the others need its record; then another one first in every block
            for arm in ("on", *rest):
                add(f"{arm}_m{k}_{rep}", arm, k, rep, 8400 + 10 * (rep - 1) + k, ARMS4.index(arm) + 1)
    store(a.out, dict(inputs(a), inventory_sha256=INVENTORY, trainings=T))


def source(out, t):
    """the --penalty-source of a training, or None while it cannot be known"""
    if t["arm"] in ("on", "off"):
        return "own"
    if t["arm"] in ("mix", "const"):
        f = Path(out) / f"trained/on_m{t['block']}_{t['rep']}.json"
        return f"{'shuffled' if t['arm'] == 'mix' else 'const'}:{load(f)['run_dir']}/imagination_log.jsonl" if f.is_file() else None
    w = trial_weights(out).get(t["name"]) if t["block"] == 0 else load(Path(out) / "weight.json")["weight"] if (Path(out) / "weight.json").is_file() else None
    return f"near:{w!r}" if w else None


def paid(t):
    """mean cost of one imagined robot-step, over all updates"""
    x = [json.loads(s) for s in (Path(t["run_dir"]) / "imagination_log.jsonl").read_text().splitlines()]
    return -sum(r["penalty_per_step"] for r in x) / len(x)


def watched(t, key):
    x = [json.loads(s) for s in (Path(t["run_dir"]) / "penalty_log.jsonl").read_text().splitlines()]
    return sum(r[key] for r in x) / len(x)


def distance(t):
    return watched(t, "near_distance")


def course(t):
    """[squared distance to START, own uncertainty, imagined falls] in each of the three hundreds of updates; no vote"""
    P, I = ([json.loads(s) for s in (Path(t["run_dir"]) / f).read_text().splitlines()] for f in ("penalty_log.jsonl", "imagination_log.jsonl"))
    cut = lambda x: [x[len(x) * i // 3:len(x) * (i + 1) // 3] for i in range(3)]
    mean = lambda x: sum(x) / len(x)
    return [(mean([r["near_distance"] for r in p]), mean([r["uncertainty"] for r in q]), sum(r[f"{k}_falls"] for r in q for k in FALLS)) for p, q in zip(cut(P), cut(I))]


def next_weight(goal, first, tried):
    """tried [(weight, cost)] in order -> ("try", weight) | ("take", weight) | ("none", why). From the small side."""
    if not tried:
        return "try", first
    best = min(tried, key=lambda x: abs(x[1] / goal - 1))
    end = ("take", best[0]) if abs(best[1] / goal - 1) <= TOL["near"] else ("none", f"best cost {best[1] / goal:.2f} x ON's")
    if abs(best[1] / goal - 1) <= 0.10 or len(tried) == TRIES:
        return end
    by = sorted(tried)
    if len(by) > 1 and by[1][1] <= by[0][1]:                                   # even the smallest weight is past the top: START holds the walker
        return "try", by[0][0] / 8
    if any(c2 <= c1 for (_, c1), (_, c2) in zip(by, by[1:])) and max(c for _, c in by) < goal:      # past the top without reaching ON's cost
        return end
    over = [x for x in by if x[1] > goal]
    under = [x for x in by if x[1] < goal and not (over and x[0] > over[0][0])]                      # only the small side
    if under and over:                                                         # between the two nearest, straight in logarithms
        (w1, c1), (w2, c2) = under[-1], over[0]
        return "try", math.exp(math.log(w1) + (math.log(w2) - math.log(w1)) * (math.log(goal) - math.log(c1)) / (math.log(c2) - math.log(c1)))
    w, c = under[-1] if under else over[0]
    return "try", w * min(max(goal / c, 0.25), 4.0)


def history(out):
    W = gp.walkers(out)
    need("on_x" in W, "the extra ON training is missing")
    tried = [(W[f"near_x{n}"]["near_weight"], paid(W[f"near_x{n}"])) for n in range(1, TRIES + 1) if f"near_x{n}" in W]
    goal = paid(W["on_x"])
    return goal, goal / (0.02 * distance(W["on_x"])), tried                    # first: at ON's distance the cost would be ON's


def trial_weights(out):
    goal, first, tried = history(out)
    new = next_weight(goal, first, tried)
    known = {f"near_x{i}": w for i, (w, _) in enumerate(tried, 1)}
    return {**known, f"near_x{len(tried) + 1}": new[1]} if new[0] == "try" else known


def weight(a):
    f = Path(a.out) / "weight.json"
    if not f.exists():
        goal, first, tried = history(a.out)
        what, x = next_weight(goal, first, tried)
        for w, c in tried:
            print(f"weight {w:.6g}: {c / goal:.3f} of ON's cost")
        if what == "try":
            return print(f"TRY near_x{len(tried) + 1}")
        f.write_text(json.dumps(dict(weight=x if what == "take" else None, why=x if what == "none" else "nearest cost", on_cost=goal, tried=tried), indent=1))
    r = load(f)
    print(f"WEIGHT {r['weight']} ({r['why']})")


def costs(W, k, rep):
    """{arm: its cost / ON's} of a finished block"""
    on = paid(W[f"on_m{k}_{rep}"])
    return {x: paid(W[f"{x}_m{k}_{rep}"]) / on for x in TOL if f"{x}_m{k}_{rep}" in W}


# ------------------------------------------------------------------------------------------------------- job 7
def plan7(a):
    import go2_sisters as g
    from go2_t23_launch import adam_steps
    from go2_ladder import W6A
    six, stops, T = g.find(a.ws), Path(a.stops), []
    need(tuple(sorted(six)) == tuple(sorted(SISTERS7)), f"sisters {sorted(six)}")
    model = {("h", s): stops / "h24/stop/wm_stop.pt" for s in FITS} | {("f", s): stops / f"w6a_s{s}/stop/wm_stop.pt" for s in FITS}
    for (arm, s), m in model.items():
        need((m.parent / "reload_ok").is_file(), f"{m} is not checked")
        want = load(Path(a.w6_fits) / f"w6a_s{s}/stop/option1.json")["wm_sha256"] if arm == "f" else sha(Path(a.t16_data).parents[2] / "t16_horizon_1205_1533/h24/wm.pt")
        need(load(m.parent / "option1.json")["wm_sha256"] == want, f"{m} belongs to another model")
        need(arm == "h" or sha(Path(a.w6_fits) / f"w6a_s{s}/stop/wm_stop.pt").startswith(W6A[s]), f"w6a {s} is not W6's model")
    for i, tag in enumerate(SISTERS7):
        w = six[tag]
        it, steps, _ = adam_steps(w["checkpoint"])                             # its saved optimizer must be there (T22), else this stops
        need(steps, f"{tag}: no saved optimizer")
        for j, (s, ppo) in enumerate(zip(FITS, PPO7)):
            for arm in ("hf" if (i + j) % 2 else "fh"):
                m = model[arm, s].resolve()
                T.append(dict(name=f"{arm}_{tag}_{j + 1}", arm=arm, block=i + 1, rep=j + 1, sister=tag, fit_seed=s if arm == "f" else None, ppo_seed=ppo, run=(ppo * 10 + i + 1) * 10 + "hf".index(arm) + 1,
                              penalty_weight=-1.0, start=w["checkpoint"], start_walker_sha256=w["checkpoint_sha256"], model=str(m), model_sha256=sha(m)))
    store(a.out, dict(inputs(a), sisters={t: dict(checkpoint=w["checkpoint"], sha256=w["checkpoint_sha256"]) for t, w in six.items()}, trainings=T))


# ------------------------------------------------------------------------------------------------------- both
def chosen(out, only):
    """trainings of block '3_1' (model 3, repetition 1) or sister number '3'"""
    k, _, rep = str(only).partition("_")
    return [t for t in load(Path(out) / "list.json")["trainings"] if t["block"] == int(k) and (not rep or t["rep"] == int(rep))]


def one(out, name):
    P = load(Path(out) / "list.json")
    return P, next(t for t in P["trainings"] if t["name"] == name)


def jobs(a):
    f = Path(a.out) / "weight.json"
    none = f.is_file() and load(f)["weight"] is None                           # no weight gives ON's cost: no near arm
    for t in chosen(a.out, a.only):
        if not (none and t["arm"] == "near"):
            print("JOB", t["name"])


def line(a):
    P, t = one(a.out, a.name)
    src = "own" if "sister" in t else source(a.out, t)
    need(src, f"{a.name}: its penalty source is not known yet")
    print("LINE", t["run"], t["ppo_seed"], t["penalty_weight"], src, t.get("start", P["start"]), t["model"])


def trained(a):
    P, t = one(a.out, a.name)
    src = "own" if "sister" in t else source(a.out, t)
    gp.trained(a)
    f = Path(a.out) / "trained" / f"{a.name}.json"
    r = load(f)
    f.unlink()                                                                 # counts only after the checks below
    got = load(Path(r["run_dir"]) / "run_args.json")["args"]
    n = len((Path(r["run_dir"]) / "penalty_log.jsonl").read_text().splitlines())
    need(got["penalty_source"] == src and got["init_policy_checkpoint"] == t.get("start", P["start"]) and got.get("lazy_start_data") is True and n == gp.UPDATES, f"{a.name}: not the planned penalty or start walker ({got['penalty_source']}, {n} updates)")
    if "start" in t:
        need(sha(t["start"]) == t["start_walker_sha256"], f"{a.name}: the start walker changed")
    if t["arm"] == "near":
        r["near_weight"] = float(src.split(":")[1])
    r.update(cost=paid(r), near_distance=distance(r))
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(r, indent=1))
    tmp.rename(f)
    print(f"COUNTS {a.name}: cost {r['cost']:.6f} per robot-step, squared distance to its start walker {r['near_distance']:.4f}")


def same(a):
    W = gp.walkers(a.out)
    T = [W[t["name"]] for t in chosen(a.out, a.only) if t["name"] in W]
    free = {"created_utc", "run_num", "args.run_num", "args.penalty_source"}
    if "sister" in T[0]:
        free |= {"resolved_config.model_architecture_config.resume_path", "world_model_checkpoint.path", "world_model_checkpoint.sha256"}
    for rep in sorted({t["rep"] for t in T}):
        X = [(t, gp.flat(load(Path(t["run_dir"]) / "run_args.json"))) for t in T if t["rep"] == rep]
        need(len(X) >= 2, f"{a.only}: {len(X)} trainings")
        for t, x in X[1:]:
            bad = [k for k in set(x) | set(X[0][1]) if k not in free and x.get(k, "-") != X[0][1].get(k, "-") and not (k.endswith("uncertainty_penalty_weight") and t["penalty_weight"] != X[0][0]["penalty_weight"])]
            need(not bad, f"{t['name']} also differs in {sorted(bad)[:5]}")
    print(f"SAME OK {a.only}: {', '.join(t['name'] for t in T)}")


def cells(a):
    out, P = Path(a.out), load(Path(a.out) / "list.json")
    d, seven = out / "tests" / str(a.only), "sisters" in P
    if str(a.only) == "0":
        W = {t: ("before", i, x["checkpoint"], x["sha256"]) for i, (t, x) in enumerate(P["sisters"].items(), 1)} if seven else {"START": ex.start(P["start"])}
        if seven:
            W["START"] = ex.start(P["start"])
    else:
        G = gp.walkers(out)
        W = {t["name"]: (t["arm"], t["block"], G[t["name"]]["policy"], G[t["name"]]["policy_sha256"]) for t in chosen(out, a.only) if t["name"] in G}
        need(W, f"no walkers in {a.only}")
    ex.write(d, W, TEST7 if seven else HARD4)
    if not seven:
        rows = [f"{n}_{kind}_s{s} {n} {kind} {s} {x[2]}\n" for kind, S in (("start", SPAWN), ("standard", (STANDARD,))) for s in S for n, x in W.items()]
        (d / "cells.txt").write_text("".join(rows))


def cell(a):
    """T37's own checks: go2_t37_launch.spawn_cell (2 s episodes) and go2_d8_qualify_score.validate (20 s)"""
    import go2_d8_qualify_score as qs
    import go2_t37_launch as t37
    d = Path(a.dir)
    name, walker, kind, seed, policy = next(x for x in map(str.split, (d.parent / "cells.txt").read_text().splitlines()) if x[0] == d.name)
    want = {r["walker"]: r["sha256"] for r in load(d.parent / "list.json")["recordings"]}[walker]
    if kind == "start":
        c = t37.spawn_cell(d, int(seed), 1.0, 32, 10000)
        need(c["starts"] == STARTS // len(SPAWN), f"{name}: {c['starts']} starts")
    else:
        c = {k: v for k, v in qs.validate(d, 10, int(seed), 1.0, 32, 10000).items() if k not in ("lengths", "fall_mask")}
        need(load(d / "episodes_summary.json").get("episode_length_s") == 20.0, f"{name}: other episodes than 20 s")
        c["phases"] = t37.phases(d)
    need(c["checkpoint_sha256"] == want, f"{name}: another walker was tested")
    tmp = d / "cell.tmp"
    tmp.write_text(json.dumps(dict(c, walker=walker, kind=kind, seed=int(seed)), indent=1, default=float))
    tmp.rename(d / "cell.json")
    print(f"{name}: {c['start_falls'] if kind == 'start' else c['falls']} falls, speed ratio {c['speed_ratio']:.3f}, tracking {c['track_per_step']:.3f}")


def numbers(d):
    """{walker: start falls in 6,400 starts, falls of the standard test, both guards' numbers, falls under hard commands}"""
    W = {}
    for x in map(str.split, (d / "cells.txt").read_text().splitlines()):
        f = d / x[0] / "cell.json"
        need(f.is_file(), f"{x[0]} is missing: nothing is read")
        W.setdefault(x[1], {}).setdefault(x[2], []).append(load(f))
    out = {}
    for n, w in W.items():
        s, t = w["start"], w["standard"][0]
        need(len(s) == len(SPAWN) and sum(c["starts"] for c in s) == STARTS, f"{n}: not {STARTS} starts")
        hard = load(next(d.glob(f"{n}_hard_*/summary.json")))
        out[n] = dict(start_falls=sum(c["start_falls"] for c in s), speed2=sum(c["speed_ratio"] for c in s) / len(s), track2=sum(c["track_per_step"] for c in s) / len(s),
                      falls=t["falls"], speed=t["speed_ratio"], track=t["track_per_step"], hard_falls=hard["falls"], hard_speed_error=hard["speed_error"])
    return out


def better(a, b):
    """a, b {model: mean falls}: T29's and T37's test over the models -> (a is better than b, line)"""
    import go2_t29_score as s29
    ks = sorted(set(a) & set(b))
    if len(ks) < 5:
        return None, f"only {len(ks)} models"
    r = s29.paired([a[k] for k in ks], [b[k] for k in ks])
    return r["on_better"], f"{r['pooled_ON']:g} against {r['pooled_OFF']:g} falls, t = {r['t']:.2f} (needs {r['t_crit']:.2f}), {len(ks)} models, fewer in {r['fewer_ON_blocks']}"


def label(B, near):
    """B {(a, b): a better than b, None = under five models}; near {arm: at most 1.25 x ON's falls} -> the first line of the table of 17.58 that fits"""
    if B["on", "off"] is None:
        return "not decided"
    if not B["on", "off"]:
        return "nothing more is read: ON is not better than OFF here"
    good = lambda x: B[x, "off"] is True and near[x] and B["on", x] is False   # "about as good as ON"
    if B["on", "mix"] and B["on", "const"]:
        return ("the brake needs the uncertainty of the walker's own state" if B["on", "near"] else
                "it matters where the cost falls, but staying near START does the same" if good("near") else
                "it matters where the cost falls; whether staying near START does the same stays open")
    if good("const"):
        return "a constant cost of this size is about as good; no need of the own state was found"
    if good("mix"):
        return "a cost with the same size and timing is about as good; no need of the own state was found"
    return "not decided"


PAIRS = (("on", "off"), ("on", "mix"), ("on", "const"), ("on", "near"), ("mix", "off"), ("const", "off"), ("near", "off"), ("off", "mix"), ("off", "const"))


def compare(N, reps, keep):
    """keep(arm, block, rep) -> (word, {pair: better}, lines)"""
    B, near, lines = {}, {}, []
    for x, y in PAIRS:
        both = {k: [r for r in range(1, reps + 1) if keep(x, k, r) and keep(y, k, r)] for k in BLOCKS}
        A, C = ({k: sum(N[f"{z}_m{k}_{r}"]["start_falls"] for r in rs) / len(rs) for k, rs in both.items() if rs} for z in (x, y))
        B[x, y], why = better(A, C)
        if x == "on":
            near[y] = sum(C.values()) <= NOISE * sum(A.values())
        lines.append(f"{x.upper()} against {y.upper()}: {'better' if B[x, y] else 'not better' if B[x, y] is False else 'not decided'} ({why})")
    return label(B, near), B, lines


def read4(a):
    out = Path(a.out)
    reps = int((out / "reps").read_text())
    W, S = gp.walkers(out), numbers(out / "tests/0")["START"]
    N, L, F, left = {}, ["training | start falls of 6,400 | standard falls | hard falls | speed ratio, tracking (standard) | the same in the start test | cost / ON's | squared distance to START"], {x: {} for x in ARMS4}, []
    has_near = load(out / "weight.json")["weight"] is not None
    walks, costs_ok = {}, {}                                                   # (arm, block, rep): walking guards / the planned cost
    for rep in range(1, reps + 1):
        for k in BLOCKS:
            n = numbers(out / f"tests/{k}_{rep}")
            arms = [x for x in ARMS4 if x != "near" or has_near]
            need(sorted(n) == sorted(f"{x}_m{k}_{rep}" for x in arms), f"block {k}_{rep}: {sorted(n)}")
            c, on = costs(W, k, rep), n[f"on_m{k}_{rep}"]
            for x in arms:
                name, r, i = f"{x}_m{k}_{rep}", n[f"{x}_m{k}_{rep}"], (x, k, rep)
                walks[i] = r["speed"] >= SPEED and r["track"] >= S["track"] - TRACK and r["speed2"] >= SPEED2 * on["speed2"] and r["track2"] >= on["track2"] - TRACK2
                corr = watched(W[name], "group_correlation") if x == "mix" else 0.0
                costs_ok[i] = (x not in c or abs(c[x] - 1) <= TOL[x]) and corr <= KNOWS
                if not walks[i]:
                    left.append(f"{name}: walking guard")
                if not costs_ok[i]:
                    left.append(f"{name}: cost {c[x]:.3f} of ON" + (f", correlation with the own value {corr:.3f}" if x == "mix" else ""))
                N[name] = dict(r, cost=c.get(x), near_distance=W[name]["near_distance"], course=course(W[name]), counts=walks[i] and costs_ok[i])
                if x == "mix":
                    N[name].update(group_correlation=corr, alone=watched(W[name], "alone"))
                L.append(f"{name} | {r['start_falls']} | {r['falls']} | {r['hard_falls']} | {r['speed']:.3f}, {r['track']:.3f} | {r['speed2']:.3f}, {r['track2']:.3f} | " + (f"{c[x]:.3f}" if x in c else "-") + f" | {W[name]['near_distance']:.4f}")
    L.append(f"START | {S['start_falls']} | {S['falls']} | {S['hard_falls']} | {S['speed']:.3f}, {S['track']:.3f} | {S['speed2']:.3f}, {S['track2']:.3f} | - | 0")
    L.append("NO VOTE, updates 1-100 / 101-200 / 201-300, mean of all trainings: squared distance to START | own uncertainty | imagined falls")
    for x in ARMS4:
        rows = [N[f"{x}_m{k}_{r}"]["course"] for k in BLOCKS for r in range(1, reps + 1) if f"{x}_m{k}_{r}" in N]
        if rows:
            m = [[sum(q[i][j] for q in rows) / len(rows) for i in range(3)] for j in range(3)]
            L.append(f"{x} | " + " | ".join(" / ".join(f"{v:.{d}f}" for v in y) for y, d in zip(m, (4, 4, 0))))
    mix = [N[f"mix_m{k}_{r}"] for k in BLOCKS for r in range(1, reps + 1)]
    L.append(f"mix: correlation of the paid with the own value inside the groups at most {max(q['group_correlation'] for q in mix):.3f} (limit {KNOWS}); robot-steps without a partner at most {100 * max(q['alone'] for q in mix):.2f} %")
    word, B, lines = compare(N, reps, lambda *i: walks.get(i, False) and costs_ok[i])
    kept, _, more = compare(N, reps, lambda *i: costs_ok.get(i, False))        # 17.58, 4: nobody can say that we removed the walkers that fell
    L += [f"LEFT OUT: {x}" for x in left] + lines
    if more != lines:
        L += [f"with the walkers that missed a walking guard kept in: {x}" for x in more]
    for x in ("mix", "const"):
        if B["off", x]:
            L.append(f"FLAG: {x.upper()} is worse than OFF: this cost itself does harm")
    if kept != word:
        L.append(f"the reading would be '{word}', but with the guards' walkers kept in '{kept}'")
        word = "not decided"
    L += [f"READING | first second after a start, normal floor, {reps} training seed(s) for each model: {word.upper()}"]
    print("\n".join(L))
    (out / "penalty_control.txt").write_text("\n".join(L) + "\n")
    (out / "penalty_control.json").write_text(json.dumps(dict(reading=word, with_guard_misses=kept, comparisons=lines, left_out=left, walkers=N, start=S, reps=reps, tool_sha256=sha(__file__)), indent=1))


def read7(a):
    out = Path(a.out)
    W = {}
    for d in [out / "tests/0", *(out / f"tests/{k}" for k in range(1, 7))]:
        W.update(ex.collect([d], TEST7))
    T = {t["name"]: t for t in load(out / "list.json")["trainings"]}
    need(sorted(n for n in W if n in T) == sorted(T), "not all 36 walkers are there")
    H, U = ("hard", ex.SLIP), ("usual", ex.NORMAL)
    bad = ex.missed(W, [U], True)                                              # T34's guard, on the usual recordings
    L, R = [], {}
    def means(out):
        m = {}
        for arm in "hf":
            for i, tag in enumerate(SISTERS7, 1):
                x = [n for n, t in T.items() if t["arm"] == arm and t["sister"] == tag and n not in out]
                m[arm, i] = {c: sum(W[n][c]["falls"] for n in x) / len(x) if x else None for c in (H, U)}
        return m
    mean = means(bad)
    before = {i: {c: W[tag][c]["falls"] for c in (H, U)} for i, tag in enumerate(SISTERS7, 1)}
    L.append("sister | test | before practice | after practice in H24, mean | after practice in w6a, mean")
    fmt = lambda v: "-" if v is None else f"{v:.1f}"
    for i, tag in enumerate(SISTERS7, 1):
        L += [f"{tag} | {' '.join(c)} | {before[i][c]} | {fmt(mean['h', i][c])} | {fmt(mean['f', i][c])}" for c in (H, U)]
    def result(new, old, c, vote, out):
        m = means(out)
        x, y = ({i: (before[i] if arm == "before" else m[arm, i])[c] for i in range(1, 7)} for arm in (new, old))
        gone = sorted(k for k in x if x[k] is None or y[k] is None)
        word, why = ex.pair_rule({k: v or 0 for k, v in x.items()}, {k: v or 0 for k, v in y.items()}, gone)
        if vote:                                                               # 17.58, 10 and 17.60: the same direction with each of the three fit seeds, only sisters whose training counts in both arms
            P = [[f"{g}_{tag}_{j}" for g in (new, old)] for j in (1, 2, 3) for i, tag in enumerate(SISTERS7, 1) if i not in gone]
            sums = [[sum(W[p[q]][c]["falls"] for p in P if p[0].endswith(f"_{j}") and not set(p) & set(out)) for q in (0, 1)] for j in (1, 2, 3)]
            why += ", by fit seed " + ", ".join(f"{u} / {v}" for u, v in sums)
            if (word == "safer" and not all(u < v for u, v in sums)) or (word == "less safe" and not all(u > v for u, v in sums)):
                word = "not shown"
        return word, why
    for key, new, old, c, vote, text in (("F_H", "f", "h", H, True, "START's data in the model"), ("F_H_normal", "f", "h", U, False, "START's data in the model"),
                                         ("H_before", "h", "before", H, False, "practice in H24 against no practice"), ("F_before", "f", "before", H, False, "practice in w6a against no practice")):
        word, why = result(new, old, c, vote, bad)
        kept, more = result(new, old, c, vote, {})                             # 17.60: also with the trainings that missed the walking guard
        if vote and bad:
            L.append(f"with the trainings that missed the walking guard kept in: {kept.upper()} ({more})")
            word = word if word == kept else "not decided"
        R[key] = dict(result=word, numbers=why, vote=vote)
        L.append(f"{'READING' if vote else 'printed, no vote'} | {text}, {' '.join(c)}: {word.upper()} ({why})")
    ex.finish(out, "sisters_practise", W, bad, R, L)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    inp = ("ws", "start", "t16-data", "start-data", "asset", "pose-ref", "out")
    modes = dict(plan4=(plan4, inp), plan7=(plan7, (*inp, "stops", "w6-fits")), jobs=(jobs, ("out", "only")), line=(line, ("out", "name")), trained=(trained, ("out", "name")), weight=(weight, ("out",)),
                 same=(same, ("out", "only")), cells=(cells, ("out", "only")), cell=(cell, ("dir",)), read4=(read4, ("out",)), read7=(read7, ("out",)))
    for mode, (_, names) in modes.items():
        s = sub.add_parser(mode)
        for n in names:
            s.add_argument(f"--{n}", required=True)
    a = p.parse_args(argv)
    try:
        modes[a.mode][0](a)
        return 0
    except Exception as e:  # noqa: BLE001  one line in the job's log, exit 1
        print(f"CONTROL STOP: {type(e).__name__}: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
