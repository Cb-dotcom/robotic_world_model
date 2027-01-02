#!/usr/bin/env python3
"""The walkers of the main question under two loads they never practised with (orders 17.98 F, 17.100 B; RULE-main-walkers-under-load.md). CPU only.

  list    --main DIR --start PT --out DIR                two short read-backs of the loads, then 8 walkers x 2 loads x 2 seeds; main = the main question's folder (wt/close-loop/logs/p2/loop)
  summary --out DIR --name N                             one recording against its plan; cut to the keys that are needed (START's stay whole); summary.json says that it counts
  react   --main DIR --out DIR                           printed only: way to the new command and kinds of falls in the main question's recordings 8472 to 8475
  read    --out DIR                                      both votes for each load, once, when all 32 recordings are there

VOTE 1  first against h24: the rule of reading 1 (at most half of the falls and fewer in 3 of 3 pairs; under 20 falls in the larger arm or a missed guard: not decided).
VOTE 2  first against START with the ramp, m = mean of first's three walkers, r = falls of the ramp: 2m <= r and each under r: first is safer; 2r <= m and each above r: the ramp is safer; the larger of both under 20 or a missed guard: not decided; else not shown.
GUARD   against START under the same load: speed ratio at least 0.90 of START's, speed error at most 1.25 times START's; for the ramp the error against the command it was GIVEN.
Exit: 0 done, 1 an input is not as planned.
"""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import go2_exam as E  # noqa: E402
import go2_practice as gp  # noqa: E402
need, sha, load = gp.need, gp.sha256, gp.load

LOADS = dict(R1=dict(kg=1.0, left=-0.10, seeds=(7485, 7486), words="1 kg on the right"), L2=dict(kg=2.0, left=0.10, seeds=(7487, 7488), words="2 kg on the left"))
ROBOTS, STEPS, BACK, RATE, EVERY, SOON = 256, 2000, (7480, 16, 100), 2.0, 4.0, 75
RECORDER = "92ed2211526b"                                                      # wt/night/ramp-load, unchanged
KEEP = (*E.KEEP, "episode_step", "reward", "reward_terms", "sim_asked_command")
MAIN = {n: (g, k) for k, s in enumerate((7601, 7602, 7603), 1) for g in ("first", "h24") for n in [f"{g}_s{s}"]}


def listed(a):
    W = {"START": ("START", 0, *E.start(a.start)[2:])}
    T = gp.walkers(Path(a.main) / "day")                                       # stops if a walker changed since its training
    need(set(T) == set(MAIN), f"not the six walkers of the main question: {sorted(T)}")
    W |= {n: (*MAIN[n], Path(T[n]["policy"]).resolve(), T[n]["policy_sha256"]) for n in MAIN}
    need(len({w[3] for w in W.values()}) == 7, "two walkers are the same file")
    W = {"START": W["START"], "RAMP": ("RAMP", 0, *W["START"][2:]), **{n: W[n] for n in MAIN}}
    rec = [dict(name=f"readback_{x}", walker="START", group="readback", pair=0, load=x, seed=BACK[0], robots=BACK[1], steps=BACK[2], checkpoint=str(W["START"][2]), sha256=W["START"][3]) for x in LOADS]
    rec += [dict(name=f"{n}_{x}_s{s}", walker=n, group=g, pair=k, load=x, seed=s, robots=ROBOTS, steps=STEPS, checkpoint=str(f), sha256=h)
            for x, v in LOADS.items() for s in v["seeds"] for n, (g, k, f, h) in W.items()]
    out, new = Path(a.out), json.dumps(dict(use="test only", recordings=rec, tool_sha256=sha(__file__)), indent=1)
    out.mkdir(parents=True, exist_ok=True)
    f = out / "list.json"
    need(not f.exists() or f.read_text() == new, f"{f} holds another list")
    f.write_text(new)
    (out / "jobs.txt").write_text("".join(f"{r['name']} {LOADS[r['load']]['kg']:g} {LOADS[r['load']]['left']:g} {r['seed']} {r['robots']} {r['steps']} {int(r['group'] == 'RAMP')} {r['checkpoint']}\n" for r in rec))
    print(f"LIST OK {sha(f)[:12]}: {len(W)} walkers, {len(rec)} recordings with the two read-backs")


def kinds(z, asked):
    """every real fall once: in the first 1.5 s after a start, else within 1.5 s after a new forward or sideways command, else the rest; and how many go to the left"""
    done, fell, out = z["done"], z["terminated"] & ~z["time_out"], dict(start=0, command=0, rest=0, left=0)
    for e in range(done.shape[1]):
        a = 0
        for b in np.flatnonzero(done[:, e]):
            if fell[b, e]:
                new = np.flatnonzero((np.abs(asked[a + 1:b + 1, e] - asked[a:b, e]) > 1e-6).any(-1))
                out["start" if b - a < SOON else "command" if len(new) and b - a - 1 - new[-1] < SOON else "rest"] += 1
                out["left"] += bool(z["next_state"][b, e, 7] > 0)             # gravity in the body frame points to the lower side; y is left
            a = b + 1
    return out


def numbers(z, ramp):
    """falls and speed of one recording; for the ramp against the asked command, and the error against the given one beside it"""
    done, given = z["done"], z["command"][..., :2].astype(float)
    asked = z["sim_asked_command"].astype(float) if ramp else given
    v = z["next_state"][..., :2].astype(float)
    if ramp:
        step = np.linalg.norm(given[1:] - given[:-1], axis=-1)[~done[:-1]]
        first = np.linalg.norm(np.concatenate([given[:1], np.where(done[:-1, :, None], given[1:], 0)]), axis=-1).max()      # every episode begins at zero, one step at most
        need(max(step.max(), first) <= RATE * 0.02 + 1e-4 and np.abs(given - asked).max() > 0.1, "the given command is not a ramp from zero to the asked one")
    err = lambda c: np.linalg.norm(c - v, axis=-1)[~done]
    e = err(asked)
    run = ~done
    return dict(falls=int((z["terminated"] & ~z["time_out"]).sum()), seconds=done.size * 0.02, speed_error=float(e.mean()), speed_error_given=float(err(given).mean()), tracking=float(np.exp(-e ** 2 / 0.25).mean()),
                speed_ratio=float(np.linalg.norm(v, axis=-1)[run].sum() / np.linalg.norm(asked, axis=-1)[run].sum()), kinds=kinds(z, asked))


def summary(a):
    folder = Path(a.out) / a.name
    r = next(r for r in load(Path(a.out) / "list.json")["recordings"] if r["name"] == a.name)
    f, g, ramp = folder / "trace.npz", LOADS[r["load"]], r["group"] == "RAMP"
    need(load(folder / "result.json")["complete"] is True, "result.json is not complete")
    need(load(folder / "trace.json")["trace_sha256"] == sha(f), "trace.npz is not the file that was recorded")
    with np.load(f, allow_pickle=False) as z:
        m, d = json.loads(str(z["metadata"])), {k: z[k] for k in ("command", "next_state", "terminated", "time_out", "done", *(["sim_asked_command"] if ramp else []))}
        cut = {k: z[k] for k in KEEP if k in z.files}
    want = dict(seed=r["seed"], num_envs=r["robots"], num_steps=r["steps"], step_dt=0.02, push_enabled=False, policy_noise=True, friction_shift=None, command_list=None, command_resampling_s=[EVERY, EVERY],
                checkpoint_sha256=r["sha256"], command_ramp_m_s2=RATE if ramp else None, command_ramp_from_start=True if ramp else None)
    bad = {k: m.get(k) for k, v in want.items() if m.get(k) != v}
    s = m.get("side_load") or {}
    need(not bad and m["git_commit"].startswith(RECORDER) and d["done"].shape == (r["steps"], r["robots"]), f"not the ordered recording: {bad}, recorder {m['git_commit'][:12]}")
    need(s.get("verified") is True and s["load_kg"] == g["kg"] and abs(s["left_m"] - g["left"]) < 1e-9, f"not {g['words']}, 0.10 m: {s.get('load_kg')} kg at {s.get('left_m')}")
    x = dict(numbers(d, ramp), recorded_sha256=sha(f))
    if r["walker"] != "START":                                                 # 356 MB become about 150
        np.savez(folder / "cut.tmp.npz", **cut)
        os.replace(folder / "cut.tmp.npz", f)
    tmp = folder / "summary.tmp"
    tmp.write_text(json.dumps({**x, **{k: r[k] for k in ("name", "walker", "group", "pair", "load", "seed", "sha256")}, "trace_sha256": sha(f)}, indent=1))
    os.replace(tmp, folder / "summary.json")                                   # whole or not there: this file says that the recording counts
    print(f"{a.name}: {x['falls']} falls, speed ratio {x['speed_ratio']:.3f}, speed error {x['speed_error']:.3f}")


def react(a):
    main, out = Path(a.main), {}
    T = ["THE MAIN QUESTION'S RECORDINGS, hard commands, seeds 8472 to 8475; printed, no vote", "walker, floor | falls | in the first 1.5 s after a start | within 1.5 s after a new command | rest | way to the new command at the change | after 0.5 s | after 1 s | changes"]
    for floor, head in ((E.SLIP, ""), (E.NORMAL, "floor_")):
        folders = {}
        for d in (main / f"tests/{head}start", *(main / f"tests/{head}day{k}" for k in (1, 2, 3))):
            for r in load(d / "list.json")["recordings"]:
                need((d / r["name"] / "summary.json").is_file() and r["floor"] == floor, f"{r['name']} does not count")
                folders.setdefault(r["walker"], []).append(d / r["name"])
        need({n: len(x) for n, x in folders.items()} == dict.fromkeys(("START", *MAIN), 2), f"not the recordings of the main question: {sorted(folders)}")
        for n in ("START", *MAIN):
            why = dict(start=0, command=0, rest=0, left=0)
            for p in folders[n]:
                with np.load(p / "trace.npz", allow_pickle=False) as z:
                    k = kinds({q: z[q] for q in ("done", "terminated", "time_out", "next_state")}, z["command"][..., :2].astype(float))
                why = {q: why[q] + k[q] for q in why}
            x = [E.reached(p) for p in folders[n]]
            way = {q: float(np.average([y[q] for y in x], weights=[y["changes"] for y in x])) for q in ("0", "0.5", "1")}
            out[f"{n} {floor}"] = dict(why, **{f"way_{q}": v for q, v in way.items()}, changes=sum(y["changes"] for y in x))
            T.append(f"{n}, {floor} | {why['start'] + why['command'] + why['rest']} | {why['start']} | {why['command']} | {why['rest']} | " + " | ".join(f"{way[q]:.2f}" for q in ("0", "0.5", "1")) + f" | {out[f'{n} {floor}']['changes']}")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "react.json").write_text(json.dumps(dict(walkers=out, text=T, tool_sha256=sha(__file__)), indent=1))
    print("\n".join(T))


def ramp_rule(first, r, guard):
    m = float(np.mean(first))
    word = ("not decided" if guard or max(m, r) < E.MIN_FALLS else "first is safer than the simple ramp" if 2 * m <= r and all(x < r for x in first) else "the simple ramp is safer" if 2 * r <= m and all(x > r for x in first) else "not shown")
    return word, f"first {m:.1f} falls for each walker ({', '.join(map(str, first))}), START with the ramp {r}"


def read(a):
    out, W = Path(a.out), {}
    R = [r for r in load(out / "list.json")["recordings"] if r["group"] != "readback"]
    need(len(R) == 32 and all((out / r["name"] / "summary.json").is_file() for r in R), "not all 32 recordings are there: nothing is read")
    for r in R:
        s = load(out / r["name"] / "summary.json")
        need((s["seed"], s["load"], s["sha256"]) == (r["seed"], r["load"], r["sha256"]), f"{r['name']}: another recording")
        W.setdefault(r["walker"], dict(group=r["group"], pair=r["pair"])).setdefault((r["load"], "usual"), []).append(s)
    for w in W.values():
        for c in [k for k in w if isinstance(k, tuple)]:
            y = w[c]
            w[c] = dict(falls=sum(s["falls"] for s in y), seconds=sum(s["seconds"] for s in y), **{k: float(np.mean([s[k] for s in y])) for k in ("tracking", "speed_ratio", "speed_error", "speed_error_given")}, kinds={k: sum(s["kinds"][k] for s in y) for k in y[0]["kinds"]})
    E.MIN_PAIRS[3] = 3                                                         # "fewer in 3 of 3 pairs"
    result, L, missed = {}, [], {}
    for x, v in LOADS.items():
        c, ramp = (x, "usual"), W["RAMP"]
        told = {**W, "RAMP": {**ramp, c: dict(ramp[c], speed_error=ramp[c]["speed_error_given"])}}      # its delay is by design: does it follow what it is told?
        bad = E.missed({n: w for n, w in told.items()}, [c], False)
        for n, why in bad.items():
            missed.setdefault(n, []).extend(why)
        t = f"{v['words']} | practice in H24 with 10.7 robot minutes"
        r, lines = E.lines_of(W, bad, [("first_h24", "first", "h24", c, True, f"VOTE 1, {t} against H24 alone"), ("first_START", "first", "START", c, False, f"{t} against START"), ("h24_START", "h24", "START", c, False, f"{v['words']} | practice in H24 alone against START")])
        falls = [w[c]["falls"] for w in W.values() if w["group"] == "first"]
        word, why = ramp_rule(falls, ramp[c]["falls"], bool({"RAMP", *(n for n in W if n.startswith("first"))} & set(bad)))
        err = {g: float(np.mean([w[c]["speed_error"] for w in W.values() if w["group"] == g])) for g in ("RAMP", "START", "first")}
        if word == "the simple ramp is safer" and err["RAMP"] > E.ERROR * err["START"]:
            word += " and follows the asked command clearly later"
        r["first_ramp"] = dict(result=word, numbers=why, vote=True)
        lines.insert(1, f"READING | VOTE 2, {t} against START with the ramp, {x}: {word.upper()} ({why}; speed error to the ASKED command, ramp / START / first: {err['RAMP']:.3f} / {err['START']:.3f} / {err['first']:.3f} m/s)")
        result[x] = r
        L += lines
    safe = [x for x in LOADS if result[x]["first_h24"]["result"] == "safer"]
    both = [x for x in safe if result[x]["first_ramp"]["result"].startswith("first is safer")]
    if safe:
        on = "two loads that were not" if len(safe) == 2 else f"{LOADS[safe[0]]['words']}, a load that was not"
        s = f"Practice in the model refitted with 10.7 robot minutes gave at most half the falls of practice in H24 alone, also with {on} in these minutes (simulator, 3 of 3 models)"
        s += f"; and at most half the falls of START with slow commands{'' if both == safe else ' with ' + LOADS[both[0]]['words']}" if both else ""
        other = [f"with {LOADS[x]['words']}: {result[x]['first_h24']['result']}" for x in LOADS if x not in safe]
        result["sentence"] = s + "." + (f" Beside it, {other[0]}." if other else "")
        L.append(f"SENTENCE | {result['sentence']}")
    L += ["falls apart, both seeds: walker, load | all | in the first 1.5 s after a start | within 1.5 s after a new command | rest | to the left"]
    L += [f"{n}, {c[0]} | {w[c]['falls']} | " + " | ".join(str(w[c]["kinds"][k]) for k in ("start", "command", "rest", "left")) for n, w in W.items() for c in [(x, "usual") for x in LOADS]]
    L += ["h24 and first were chosen by nobody for this test. The recordings 7481 to 7484 of RULE-new-ground.md are not read again.", "The 10.7 training minutes had no load; they cost 41, 28 and 26 own falls. Usual commands here, hard commands in the main question: compare only inside this test.",
          "Why first is safer stays open; the control asks that. NOT SHOWN is not no effect: three pairs say safer in only 38 to 48 % of such tests if the falls are really halved."]
    E.finish(out, "load", W, missed, result, L)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    modes = dict(list=(listed, ("main", "start", "out")), summary=(summary, ("out", "name")), react=(react, ("main", "out")), read=(read, ("out",)))
    for mode, (_, names) in modes.items():
        s = sub.add_parser(mode)
        for n in names:
            s.add_argument(f"--{n}", required=True)
    a = p.parse_args(argv)
    try:
        modes[a.mode][0](a)
    except (ValueError, KeyError, OSError) as e:
        print(f"LOAD STOP: {type(e).__name__}: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
