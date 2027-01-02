#!/usr/bin/env python3
"""Six start walkers, each with its own first minutes (orders 17.98 G, 17.100 C; RULE-six-start-walkers.md). CPU only.

arm     the sister practises in
own     H24 refitted with her own 10.7 robot minutes of hard random commands, in the first-day recipe (go2_first_day.py: 90 old / 5 own recoveries / 5 own falls)
h24     H24 as it is
before  the sister before practice, recorded only

  walkers --ws DIR --out DIR                       walkers.json: T20's six sisters from T20's own records, each with a saved optimizer; minutes.txt: the six short recordings
  minute  --out DIR --name TAG                     one short recording against its plan; counts her falls and near-falls
  pools   --out DIR --old POOL                     OUT/bundle.npz and OUT/pools/s<fit seed>/{fd,fr,fo} by the first-day tool
  arm     --out DIR --pair K                       prints the fit arm: fd; fr if she has no usable fall; fo if she has neither a fall nor a near-fall
  plan    --out DIR --t16-data DIR --start-data DIR --asset NPZ --pose-ref NPZ --pair K      OUT/p<K>/list.json: the two trainings of pair K
  jobs    --out DIR --pair K                       name, run, training seed, model; start walker
  same    --out DIR --pair K                       the two trainings differ only in the model
  tests   --out DIR --pair K                       the 12 recordings of pair K
  read    --out DIR                                the reading, once, when all six pairs are there

READING, x0.30, own against h24, the exam's pair rule. safer = at most half of the falls in total and fewer in at least 5 of 6 pairs; less safe the other way round; not decided: under 20 falls in the larger arm or under 5 pairs that count; else not shown.
GUARD    both floors, against the sister before practice: speed ratio at least 0.90 and speed error at most 1.25 times hers. Who misses it takes the pair out.
Exit: 0 done, 1 a rule failed or an error.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "analysis")]
import go2_exam as E  # noqa: E402
import go2_first_day as D  # noqa: E402
import go2_ladder as LA  # noqa: E402
import go2_live_arms as L  # noqa: E402
import go2_practice as gp  # noqa: E402
need, sha, load = gp.need, gp.sha256, gp.load

T20 = "logs/p2/t20_penalty_1207_1954"
SISTERS = {f"{arm}{2000 + k}": dict(run=base + k, seed=2000 + k, penalty_weight=lam) for arm, base, lam in (("ON", 5200, -1.0), ("OFF", 5210, 0.0)) for k in (1, 2, 3)}      # as go2_sisters.py
PAIR = {k: dict(tag=t, collect=7730 + k, fit=8550 + k, ppo=8530 + k) for k, t in enumerate(SISTERS, 1)}
ROBOTS, STEPS, TIMES = 16, 2000, [100, 300, 500, 700, 900]                      # the random arm of START's first day (live run, seeds 7431 to 7433)
COLLECTOR, CHOOSER = "8ef21b15b653", "89d03dba3b9c"                            # public version; its random arm draws the same commands as the one that recorded START (checked on all changes of 7431 to 7433)
H, U = ("hard", E.SLIP), ("hard", E.NORMAL)
PLAN = [(*H, 8541), (*H, 8542), (*U, 8543), (*U, 8544)]
ARMS = ("h24", "own")


def put(f, x):
    """written once; a second call must say the same"""
    new = json.dumps(x, indent=1)
    need(not f.exists() or f.read_text() == new, f"{f} holds something else")
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(new)


def pair_of(a):
    return PAIR[int(a.pair)]


def sister(a, tag):
    w = load(Path(a.out) / "walkers.json")[tag]
    need(sha(w["policy"]) == w["sha256"], f"{tag}: the walker changed")
    return w


def walkers(a):
    from go2_t23_launch import adam_steps
    ws, W = Path(a.ws), {}
    roots = [ws / "Uncertainty-Aware-Robotic-World-Model-Go2/upstream/robotic_world_model", *sorted(ws.glob("wt/*"))]      # logs/ is linked into several worktrees: equal real paths count once
    for tag, w in SISTERS.items():
        rec = {p.resolve() for r in roots if (p := r / T20 / "train" / f"{tag}.json").is_file()}
        need(len(rec) == 1, f"{tag}: {len(rec)} records of T20, 1 expected")
        r = load(rec.pop())
        need({**r, "run": int(r["run"])}.items() >= w.items(), f"{tag}: T20's record is another one")
        f = {p.resolve() for x in roots if (p := x / r["policy"]).is_file()}
        need(f and {sha(p) for p in f} == {r["policy_sha256"]}, f"{tag}: no policy file, or not the one of T20's record")
        it, steps, lr = adam_steps(min(f))
        need(steps and min(steps) > 0, f"{tag}: no saved optimizer")
        W[tag] = dict(policy=str(min(f)), sha256=r["policy_sha256"], iteration=it, learning_rate=lr)
    need(len({w["sha256"] for w in W.values()} | {gp.START_SHA}) == 7 and not any(w["sha256"].startswith(gp.START_SHA) for w in W.values()), "two walkers are the same file, or START is one of them")
    out = Path(a.out)
    put(out / "walkers.json", W)
    (out / "minutes.txt").write_text("".join(f"{p['tag']} {p['collect']} {W[p['tag']]['policy']}\n" for p in PAIR.values()))
    print("WALKERS OK: " + ", ".join(f"{t} {w['sha256'][:12]}" for t, w in W.items()))


def minute(a):
    d, p, w = Path(a.out) / "minutes" / a.name, next(p for p in PAIR.values() if p["tag"] == a.name), sister(a, a.name)
    h, end, c, _ = L.read_log(L.log_path(d / "trace.npz"))
    with np.load(d / "trace.npz", allow_pickle=False) as z:
        m = json.loads(str(z["metadata"]))
    have = dict(seed=h["seed"], robots=h["num_envs"], steps=h["num_steps"], arm=h["arm"], walker=h["policy_sha256"], floor=h["condition"]["friction_scale"], load=h["condition"]["side_load"], commands=h["plan"]["schedule"]["commands"],
                times=h["plan"]["schedule"]["times"], chooser=h["code_sha256"][:12], collector=m["git_commit"][:12], trace=end["trace_sha256"], walker2=m["checkpoint_sha256"], floor2=m["friction_shift"]["factor"], verified=m["friction_shift"]["verified"])
    want = dict(seed=p["collect"], robots=ROBOTS, steps=STEPS, arm="random", walker=w["sha256"], floor=.3, load=None, commands="hard", times=TIMES, chooser=CHOOSER, collector=COLLECTOR, trace=sha(d / "trace.npz"), walker2=w["sha256"], floor2=.3, verified=True)
    bad = {k: (v, want[k]) for k, v in have.items() if v != want[k]}
    need(not bad and np.isin(c["age"], TIMES).all(), f"{a.name}: not the planned recording: {bad}")
    with np.load(d / "trace.npz", allow_pickle=False) as z:
        falls = int((z["terminated"] & ~z["time_out"]).sum())
    k = [D.kind(r) for _, r in D.P.read(d / "trace.npz")]
    x = dict(tag=a.name, seed=p["collect"], falls=falls, usable_falls=k.count("fall"), near_falls=k.count("recovery"), calm=k.count("calm"), robot_minutes=ROBOTS * STEPS * .02 / 60, trace_sha256=want["trace"])
    (d / "summary.tmp").write_text(json.dumps(x, indent=1))
    (d / "summary.tmp").rename(d / "summary.json")                             # whole or not there: this file says that the recording counts
    print(f"{a.name}: {falls} falls in {x['robot_minutes']:.1f} robot minutes, {x['usable_falls']} usable, {x['near_falls']} near-falls")


def minutes(a):
    """{pair: summary} of all six, each still the recorded file"""
    X = {k: load(Path(a.out) / "minutes" / p["tag"] / "summary.json") for k, p in PAIR.items()}
    for x in X.values():
        need(sha(Path(a.out) / "minutes" / x["tag"] / "trace.npz") == x["trace_sha256"], f"{x['tag']}: her minutes changed")
    return X


def pools(a):
    out, eps, meta = Path(a.out), {}, {}
    six = {w["sha256"] for w in load(out / "walkers.json").values()}
    src = load(Path(a.old) / "manifest.json")["sources"]
    need(not six & {v.get("checkpoint_sha256") for k, v in src.items() if k.startswith(D.OLD)}, "a sister is in the old data")
    for k, x in minutes(a).items():
        f = out / "minutes" / x["tag"] / "trace.npz"
        e = {f"D{x['seed']}_{n}": r.astype(np.float32) for n, r in D.P.read(f)}
        meta[PAIR[k]["fit"]] = dict(D.P.identity(f), episodes={n: D.kind(r) for n, r in e.items()})
        eps.update(e)
    np.savez_compressed(out / "bundle.npz", meta=json.dumps(meta), **eps)
    D.pools(argparse.Namespace(bundle=out / "bundle.npz", old=a.old, out=out / "pools"))


def fit_arm(a):
    k = list(load(Path(a.out) / f"pools/s{pair_of(a)['fit']}/first_day.json")["episodes"].values())
    f, n = k.count("fall"), k.count("recovery")
    need(n or not f, f"{pair_of(a)['tag']} has {f} falls and no near-fall: there is no recipe for this, the advisor decides")
    return "fd" if f else "fr" if n else "fo"


def plan(a):
    p, k, out = pair_of(a), int(a.pair), Path(a.out)
    h24, w = Path(a.t16_data).parents[2] / "t16_horizon_1205_1533/h24/wm.pt", sister(a, p["tag"])
    LA.inputs(h24, Path(a.t16_data), Path(a.start_data), a.asset, a.pose_ref)
    need(load(Path(a.t16_data) / "manifest.json")["startup_reset_share"] == gp.SHARE, "another share of reset starts")
    arm = fit_arm(a)
    d = out / f"fits/{arm}_s{p['fit']}/stop"
    need((d / "reload_ok").is_file(), f"no finished fit {p['fit']}")
    model = dict(h24=(h24, sha(h24)), own=(d / "wm_stop.pt", load(d / "option1.json")["model_sha256"]))
    need(sha(model["own"][0]) == model["own"][1] != model["h24"][1], f"{d} holds another model")
    T = [dict(name=f"{x}_{p['tag']}", arm=x, pair=k, fit_seed=p["fit"] if x == "own" else None, recipe=arm if x == "own" else None, ppo_seed=p["ppo"], run=p["ppo"] * 10 + 1 + ARMS.index(x), model=str(model[x][0].resolve()), model_sha256=model[x][1])
         for x in (ARMS if k % 2 else ARMS[::-1])]
    put(out / f"p{k}/list.json", dict(start=w["policy"], start_sha256=w["sha256"], h24_sha256=sha(h24), updates=gp.UPDATES, startup_share=gp.SHARE, trainings=T, tool_sha256=[sha(__file__), sha(gp.__file__)]))
    print(f"PLAN OK: {p['tag']}, recipe {arm}, training seed {p['ppo']}")


def jobs(a):
    P = load(Path(a.out) / f"p{int(a.pair)}/list.json")
    for t in P["trainings"]:
        print(t["name"], t["run"], t["ppo_seed"], t["model"], P["start"])


def trained(a):
    k = int(a.pair)
    W = gp.walkers(Path(a.out) / f"p{k}")
    need({n: w["arm"] for n, w in W.items()} == {f"{x}_{PAIR[k]['tag']}": x for x in ARMS}, f"pair {k}: {sorted(W)}")
    return W


def same(a):
    x, y = (gp.flat(load(Path(w["run_dir"]) / "run_args.json")) for w in sorted(trained(a).values(), key=lambda w: w["arm"]))
    only = {"created_utc", "run_num", "args.run_num", "resolved_config.model_architecture_config.resume_path", "world_model_checkpoint.path", "world_model_checkpoint.sha256"}      # as in the main question
    bad = sorted(k for k in set(x) | set(y) if k not in only and x.get(k, "-") != y.get(k, "-"))
    need(x["git.dirty"] is False and not bad, f"pair {a.pair}: changed code, or the trainings also differ in {bad[:5]}")
    print(f"PAIR {a.pair} OK: the two trainings differ only in the model")


def tests(a):
    k, tag = int(a.pair), pair_of(a)["tag"]
    w = sister(a, tag)
    W = {f"before_{tag}": ("before", k, Path(w["policy"]), w["sha256"]), **{n: (t["arm"], k, t["policy"], t["policy_sha256"]) for n, t in trained(a).items()}}
    E.write(Path(a.out) / f"p{k}/tests", W, PLAN)


def read(a):
    out, M = Path(a.out), minutes(a)
    W = E.collect([out / f"p{k}/tests" for k in PAIR], PLAN)                   # a missing recording stops here: nothing is read
    need({g: sum(w["group"] == g for w in W.values()) for g in (*ARMS, "before")} == dict.fromkeys((*ARMS, "before"), 6) and len(W) == 18, f"not the 18 walkers: {sorted(W)}")
    bad = {}
    for k in PAIR:                                                             # the guard of a pair is her own sister before practice
        mine = {"START" if w["group"] == "before" else n: w for n, w in W.items() if w["pair"] == k}
        bad.update(E.missed(mine, [H, U], False))
    bad = {n: [x.replace("(START", "(before practice") for x in v] for n, v in bad.items()}
    x = "practice after the refit with her own 10.7 robot minutes"
    R, T = E.lines_of(W, bad, [("own_h24", "own", "h24", H, True, f"six start walkers, {x} against H24 alone"), ("own_before", "own", "before", H, False, f"{x} against the sister before practice"),
                               ("h24_before", "h24", "before", H, False, "practice in H24 alone against the sister before practice"), ("own_h24_normal", "own", "h24", U, False, f"{x} against H24 alone"),
                               ("own_before_normal", "own", "before", U, False, f"{x} against the sister before practice"), ("h24_before_normal", "h24", "before", U, False, "practice in H24 alone against the sister before practice")])
    fell = lambda g, c, t="": sum(w[c]["falls"] for n, w in W.items() if w["group"] == g and n.split("_")[1].startswith(t))
    limit = 1.25 * fell("h24", U) + 3
    more = fell("own", U) > limit
    T.append(f"normal floor, hard commands: own {fell('own', U)} falls, limit {limit:.1f}: {'MORE OFTEN on the normal floor' if more else 'within the limit'}")
    if R["own_h24"]["result"] == "safer":
        ks = [k for k, p in PAIR.items() if not {f"{g}_{p['tag']}" for g in ARMS} & set(bad)]
        fewer = sum(W[f"own_{PAIR[k]['tag']}"][H]["falls"] < W[f"h24_{PAIR[k]['tag']}"][H]["falls"] for k in ks)
        R["sentence"] = (f"In the simulator, on the slippery floor with hard commands, {'six' if len(ks) == 6 else 'five of six'} start walkers together had at most half the falls after practice in the model refitted with their own 10.7 robot minutes, "
                         f"compared with practice in the model without them, and fewer in {fewer} of {len(ks)}" + (", and more often on the normal floor" if more else "") + ".")
        T.append(f"SENTENCE | {R['sentence']}")
    T.append("walker | falls in her own 10.7 minutes | of them usable | near-falls | recipe of her fit | falls x0.30: before, h24, own | normal floor: before, h24, own")
    for k, p in PAIR.items():
        f = lambda c: ", ".join(str(W[f"{g}_{p['tag']}"][c]["falls"]) for g in ("before", "h24", "own"))
        arm = next(t["recipe"] for t in load(out / f"p{k}/list.json")["trainings"] if t["arm"] == "own")
        T.append(f"{p['tag']} | {M[k]['falls']} | {M[k]['usable_falls']} | {M[k]['near_falls']} | {arm} | {f(H)} | {f(U)}")
    T += [f"printed, no vote | {t} sisters, {' '.join(c)}: before {fell('before', c, t)}, h24 {fell('h24', c, t)}, own {fell('own', c, t)}" for t in ("ON", "OFF") for c in (H, U)]
    T += ["fd = with her falls and near-falls; fr = she had no usable fall, its share went back to the old data; fo = neither.", "All six come from the same walker s2: 'six start walkers', never 'any walker' and never 'another robot'.",
          "It does not separate the minutes from the refit (the control does that for START), nor the falls from the near-falls. The falls in the 10.7 minutes are the cost and stand beside every number.", "NOT SHOWN is not no effect."]
    E.finish(out, "six", W, bad, dict(R, minutes=M, more_on_the_normal_floor=more), T)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    modes = dict(walkers=(walkers, ("ws", "out")), minute=(minute, ("out", "name")), pools=(pools, ("out", "old")), arm=(lambda a: print(fit_arm(a)), ("out", "pair")), plan=(plan, ("out", "pair", "t16-data", "start-data", "asset", "pose-ref")),
                 jobs=(jobs, ("out", "pair")), same=(same, ("out", "pair")), tests=(tests, ("out", "pair")), read=(read, ("out",)))
    for mode, (_, names) in modes.items():
        s = sub.add_parser(mode)
        for n in names:
            s.add_argument(f"--{n}", required=True, choices=[str(k) for k in PAIR] if n == "pair" else None)
    a = p.parse_args(argv)
    try:
        modes[a.mode][0](a)
    except (ValueError, KeyError, OSError, L.Refuse) as e:
        print(f"SIX STOP: {type(e).__name__}: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
