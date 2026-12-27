#!/usr/bin/env python3
"""Practice test 3 (orders 17.31 B4), practice test 2 (cb7d37e) with arm 1 = e1 and arm 2 = e1t20: the same e1 model, but an imagined episode also ends above
20 degrees of tilt. The walkers and recordings of e1, START and e5 come from the finished practice test 2 (step adopt), same seeds; e5 is only printed beside.
Does a careful limit in imagination make the walker safer in the simulator? CPU only.
night9_practice3.sh (sprint_1223) trains and records; this file checks, lists and reads.

  plan     checks every input by hash and prints the plan as JSON: START, the fits of both arms, the trainings, the test recordings. A pair whose
           fit is missing or fails a check is left out, with the reason
  adopt    takes the checked trainings of e1 and e5 and the recordings of START, e1 and e5 from practice test 2, only if its plan is the same for START and e1
  trained  checks one finished training against the plan (300 updates, START's optimizer continued, penalty 1, start states, imagined falls logged)
           and writes OUT/trained/NAME.json; only then it counts
  tests    checks that the two trainings of a pair differ only in the model, and writes OUT/tests/list.json for night2_recordings.py: START and the new
           walkers, the same seeds, test only
  read     falls, pairs, speed error, imagined falls, the READING; writes OUT/practice.json
  own      second reading, no verdict: each walker from its own falls, 0.5 s before, in its own model; writes OUT/own_falls.json. Prints the
           five numbers of 17.21 H

READING (17.18 C, corrected by 17.21 C), the first line that fits counts; falls on x0.30 from 4 recordings, on the normal floor from 4
  Not decided                                               a pair or START's recordings missing, or arm 1 under 20 falls on x0.30 in total
  A careful limit does not help this walker                 arm 2 as many falls or more in at least 2 of 3 pairs (missed guards are printed with it)
  Not interpretable                                         a guard is missed
  Near-falls and a careful limit are enough here            arm 2 fewer falls in 3 of 3 pairs, in total at most half of arm 1
  Not decided                                               otherwise
Guards: every arm-2 walker falls on the normal floor at most 1.25 x START + 4 times; every walker of both arms (T34's guard) has a speed ratio of at
least 0.80 and tracking of at least START - 0.030 on both floors; mean speed error of arm 2 at most 10 % above arm 1 on both floors.
START is recorded with the same seeds. Speed error = mean |command - speed|, forward and sideways, m/s, without the row of a reset ("mean_err_xy" of
episode_stats.py, the program of T34's tests); tracking = mean exp(-error^2 / 0.25), its "track_per_step".
SECOND MEASURE (17.22 B), no vote: highest tilt within 1.5 s after a command change of at least 1.2 m/s, e1t20 minus e1 for each pair. Printed too: falls
per such change, near-falls (over 20 degrees and back under 10 without a fall), falls in the first second of an episode.
Exit: 0 done; 1 a check failed.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [p for p in (str(HERE), str(HERE.parent)) if p not in sys.path]
from go2_d8_launch import sha256  # noqa: E402

START_SHA, H24_SHA = "c9602925006d", "7393a4f2b1d6"
ARMS = {"e1": 1, "e1t20": 4}                                                    # arm 1, arm 2: last digit of the run number; e1 as in practice test 2
LIMIT, BESIDE = {"e1t20": 20.0}, "e5"                                          # tilt that ends an imagined episode, degrees; the arm printed beside
FIT_SEEDS, PPO_SEEDS = (7601, 7602, 7603), (7614, 7615, 7616)                  # one training seed per pair
KNOWN = {}                                                                     # the hashes go into list.json before the first training
UPDATES, SHARE, SHARE_TOL, STEPS_PER_UPDATE = 300, 0.39049834759605767, 0.05, 20   # T34: 300 updates, +- 0.05; T16 manifest; 5 epochs x 4 mini-batches
RECORDINGS = (*(("x0.30", s) for s in range(7421, 7425)), *(("x1.0", s) for s in range(7425, 7429)))
MIN_FALLS, SPEED_MAX, SLIP, NORMAL = 20, 1.10, "x0.30", "x1.0"
RATIO_MIN, TRACK_LOSS, FALLS_MORE, FALLS_PLUS = 0.80, 0.030, 1.25, 4           # go2_t34_score.py: guard and nominal retention against START
START_OLD = (171, 122880)                                                      # falls, seconds on x0.30, recordings 7301 to 7312 of 24 December
SAFER, NO_HELP, MISSED, OPEN = ("Near-falls and a careful limit are enough here", "A careful limit does not help this walker", "Not interpretable", "Not decided")


def need(ok, why):
    if not ok:
        raise ValueError(why)


def load(path):
    return json.loads(Path(path).read_text())


# ---------------------------------------------------------------------------------------------------------- plan
def fit(folders, arm, seed):
    """The checked model of one fit, or ValueError with the reason."""
    tag = f"{arm}_s{seed}"
    d = [Path(f) / tag for f in folders if (Path(f) / tag).is_dir()]
    need(len(d) == 1, f"{tag}: {len(d)} folders, 1 expected")
    d = d[0]
    for f in ("wm.pt", "wm.pt.pilot.json", "stop/option1.json", "stop/wm_stop.pt", "stop/reload_ok"):      # reload_ok: step_c_fits.sh reloaded the model
        need((d / f).is_file(), f"{tag}: no {f}")
    pilot, stop, h = load(d / "wm.pt.pilot.json"), load(d / "stop/option1.json"), sha256(d / "stop/wm_stop.pt")
    need(pilot["seed"] == seed and pilot["iterations"] == 300 and pilot["init_sha256"].startswith(H24_SHA), f"{tag}: not 300 updates from H24 with seed {seed}")
    need(stop["wm_sha256"] == sha256(d / "wm.pt") and stop["model_sha256"] == h, f"{tag}: the stop calibration belongs to another model")
    need(h.startswith(KNOWN.get(tag, "")), f"{tag}: {h[:12]} is not {KNOWN.get(tag)}")
    table = d.parent / "table.txt"                                             # written by step_c_fits.sh only when the arms of the seed match
    lines = [x for x in (table.read_text().splitlines() if table.is_file() else ()) if x.startswith(f"seed {seed}: ") and " matched (" in x]
    need(lines and arm in set(lines[-1].split(" matched (")[1].split(")")[0].split(", ")), f"seed {seed}: no record that {arm} matches")
    return dict(model=str((d / "stop/wm_stop.pt").resolve()), model_sha256=h)


def plan(a):
    import contextlib
    import go2_zero_eval as ze
    with contextlib.redirect_stdout(sys.stderr):                               # stdout is the plan
        ze.check_inputs(a.h24, a.t16_data, a.start_data, a.asset, a.pose_ref)
    need(sha256(a.start).startswith(START_SHA), f"{a.start} is not START ({START_SHA})")
    q = load(Path(a.t16_data) / "manifest.json")["startup_reset_share"]
    need(q == SHARE, f"the share of reset starts is {q}, not {SHARE}")
    trainings, left_out = [], {}
    for block, (seed, ppo) in enumerate(zip(FIT_SEEDS, PPO_SEEDS), 1):
        try:
            pair = [dict(name=f"{arm}_s{seed}", arm=arm, fit_seed=seed, ppo_seed=ppo, run=10 * seed + k, **({"tilt_limit": LIMIT[arm]} if arm in LIMIT else {}), **fit(a.fits, "e1", seed)) for arm, k in ARMS.items()]
            need(pair[0]["model_sha256"] == pair[1]["model_sha256"], f"seed {seed}: the arms hold different models")
        except (ValueError, KeyError) as e:
            left_out[str(seed)] = f"{type(e).__name__}: {e}" if isinstance(e, KeyError) else str(e)
            continue
        trainings += pair if block % 2 else pair[::-1]                         # which arm trains first (cool laptop) changes from pair to pair
    need(trainings, f"no pair can be trained: {left_out}")
    print(json.dumps(dict(start=str(Path(a.start).resolve()), start_sha256=sha256(a.start), h24_sha256=sha256(a.h24), updates=UPDATES, startup_share=SHARE,
                          trainings=trainings, left_out=left_out, use="test", recordings=RECORDINGS, tool_sha256=sha256(__file__)), indent=1))


def adopt(a):
    out, old = Path(a.out), Path(a.source).resolve()
    P, Q, arm = load(out / "list.json"), load(old / "list.json"), tuple(ARMS)[0]
    need(load(old / "practice.json")["walkers"], f"{old} has no reading")
    for k in ("start", "start_sha256", "h24_sha256", "updates", "startup_share", "recordings"):
        need(P[k] == Q[k], f"practice test 2 has another {k}")
    mine, theirs = ({t["name"]: t for t in x["trainings"] if t["arm"] == arm} for x in (P, Q))
    need(mine == theirs and len(mine) == len(FIT_SEEDS), f"practice test 2 does not hold the same {arm} trainings")
    beside = [t["name"] for t in Q["trainings"] if t["arm"] == BESIDE]
    need(len(beside) == len(FIT_SEEDS), f"practice test 2 does not hold three walkers of {BESIDE}")
    names = [f"{n}_{floor}_seed{s}" for n in ("START", *mine, *beside) for floor, s in P["recordings"]]
    need(all((old / "tests" / n / "summary.json").is_file() for n in names), "practice test 2 lacks a recording")
    (out / "trained").mkdir()
    (out / "tests").mkdir()
    for n in names:
        (out / "tests" / n).symlink_to(old / "tests" / n)
    for n in (*mine, *beside):
        (out / "trained" / f"{n}.json").write_text((old / "trained" / f"{n}.json").read_text())
    walkers(out)
    print(f"ADOPTED from {old}: {len(mine)} trainings of {arm} and {len(beside)} of {BESIDE}, {len(names)} recordings of START, {arm} and {BESIDE}")


# ------------------------------------------------------------------------------------------------------- trained
def imagined(rows, kinds=("history", "reset")):
    """Imagined falls by kind of start: {part: {kind: [falls, falls in the first second, robot-seconds]}}."""
    return {part: {k: [sum(r[f"{k}_{c}"] for r in x) for c in ("falls", "falls_early", "seconds")] for k in kinds}
            for part, x in (("all", rows), ("first 50 updates", rows[:50]), ("last 50 updates", rows[-50:]))}


def trained(a):
    import re
    from go2_t23_launch import adam_steps
    out, P = Path(a.out).resolve(), load(Path(a.out) / "list.json")
    t = next(t for t in P["trainings"] if t["name"] == a.name)
    runs = list(out.glob(f"logs/offline/go2_flat/*_{t['run']}"))
    need(len(runs) == 1, f"{len(runs)} run folders for {a.name}, 1 expected")
    run, text = runs[0], (out / f"train_{a.name}.log").read_text(errors="replace")
    it0, steps0, lr0 = adam_steps(P["start"])
    last, n = it0 + UPDATES - 1, UPDATES
    done = re.findall(r"^Training completed\. Policy saved to logs/offline/go2_flat/([^/\s]+)\.$", text, re.M)
    need(done == [run.name], f"no unique completion record: {done}")
    its = [int(i) for i in re.findall(r"Learning iteration (\d+)/\d+", text)]
    need(its == list(range(it0, last + 1)), f"{len(its)} updates in the log, wanted {n} from {it0} on")
    for part in ("[go2] reward contract s2: 16 terms", f"[d6] startup resets: share {SHARE!r}", "warm_start_resets= True", "; saved optimizer",
                 f"learning rate {lr0:.6e}, Adam steps {sorted(steps0)}"):
        need(part in text, f"the log lacks '{part}'")
    frac = [float(x) for x in re.findall(r"Mean episode startup_reset_fraction:\s*([-+0-9.eE]+)", text)]
    share = sum(frac) / max(len(frac), 1)
    need(len(frac) >= n / 2 and abs(share - SHARE) <= SHARE_TOL, f"share of reset starts {share:.3f} in {len(frac)} updates, wanted {SHARE:.3f} +- {SHARE_TOL} (T34)")
    r = load(run / "run_args.json")
    want = {"seed": t["ppo_seed"], "mode": "paper_warm", "task": "go2_flat"}
    need({k: r[k] for k in want} == want and r["resolved_config"]["environment_config"]["uncertainty_penalty_weight"] == -1.0
         and r["world_model_checkpoint"]["sha256"] == t["model_sha256"] and r["git"]["dirty"] is False and r["args"]["init_policy_optimizer"] is True
         and r["args"].get("imagined_tilt_limit") == t.get("tilt_limit"),
         "run_args.json is not the planned training")
    policy = run / f"policy_{last}.pt"
    it, steps, _ = adam_steps(policy)
    need(it == last and steps == {s + STEPS_PER_UPDATE * n for s in steps0}, f"{policy.name}: update {it}, optimizer steps {sorted(steps)}")
    log = [json.loads(x) for x in (run / "imagination_log.jsonl").read_text().splitlines()]
    need([x["iteration"] for x in log] == its, "the record of the imagined falls is not complete")
    res = dict(t, run_dir=str(run), policy=str(policy), policy_sha256=sha256(policy), startup_share=share, imagined=imagined(log),
               gpu_peak_mib=log[-1].get("gpu_peak_mib"), seconds_per_update=(log[-1]["time"] - log[0]["time"]) / (n - 1))
    (out / "trained").mkdir(exist_ok=True)
    tmp = out / "trained" / f"{a.name}.tmp"
    tmp.write_text(json.dumps(res, indent=1))
    tmp.rename(tmp.with_suffix(".json"))                                       # whole or not there: this file says that the training is kept
    print(f"TRAINED {a.name} {res['policy_sha256']}; peak GPU memory {res['gpu_peak_mib']} MiB, {res['seconds_per_update']:.2f} s per update; imagined falls: "
          + "; ".join(f"{k} starts {v[0]} ({v[1]} in the first second) in {v[2]:.0f} s" for k, v in res["imagined"]["all"].items()))


def walkers(out):
    """The finished trainings by name; a policy that changed since then is an error."""
    got = {f.stem: load(f) for f in sorted((Path(out) / "trained").glob("*.json"))}
    for n, t in got.items():
        need(sha256(t["policy"]) == t["policy_sha256"], f"{n}: the walker changed since its training")
    return got


# --------------------------------------------------------------------------------------------------------- tests
def flat(x, at=""):
    return {k2: v2 for k, v in x.items() for k2, v2 in (flat(v, f"{at}{k}.").items() if isinstance(v, dict) else [(at + k, v)])}


def tests(a):
    P, W = load(Path(a.out) / "list.json"), walkers(a.out)
    beside = sorted(n for n, w in W.items() if w["arm"] == BESIDE)
    need(sorted(set(W) - set(beside)) == sorted(t["name"] for t in P["trainings"]) and len(beside) == len(P["trainings"]) / 2, f"trained: {sorted(W)}")
    only = {"created_utc", "run_num", "args.run_num", "args.imagined_tilt_limit", "git.commit"}      # the option is new, so the commit is, too
    need(sha256(P["start"]) == P["start_sha256"], "START changed since the plan")
    records = lambda ws: [dict(name=f"{w['name']}_{floor}_seed{s}", walker=w["name"], floor=floor, seed=s, use="test",
                               versions=[dict(version=int(Path(w["policy"]).stem.split("_")[1]), checkpoint=w["policy"], sha256=w["policy_sha256"], robots=[0, 256])])
                          for floor, s in P["recordings"] for w in ws]
    recordings = records([dict(name="START", policy=P["start"], policy_sha256=P["start_sha256"])])
    for seed in sorted({t["fit_seed"] for t in P["trainings"]}):
        x, y = (flat(load(Path(W[f"{arm}_s{seed}"]["run_dir"]) / "run_args.json")) for arm in ARMS)
        bad = [k for k in sorted(set(x) | set(y)) if k not in only and x.get(k, "-") != y.get(k, "-")]
        need(not bad, f"seed {seed}: the two trainings also differ in {bad[:5]}")
        recordings += records([W[f"{arm}_s{seed}"] for arm in ARMS])
    recordings += records([W[n] for n in beside])
    new = json.dumps(dict(recordings=recordings), indent=1)
    f = Path(a.out) / "tests" / "list.json"
    f.parent.mkdir(exist_ok=True)
    need(not f.exists() or f.read_text() == new, f"{f} holds another list")
    f.write_text(new)


# ---------------------------------------------------------------------------------------------------------- read
def speed(z):
    """(mean error in m/s, mean tracking) over all rows without a reset, as episode_stats.EpisodeStats."""
    e = np.linalg.norm(z["command"][..., :2].astype(float) - z["next_state"][..., :2], axis=-1)[~z["done"]]
    return float(e.mean()), float(np.exp(-e ** 2 / 0.25).mean())


JUMP, AFTER, SECOND, HIGH, LOW = 1.2, 75, 50, 20.0, 10.0                         # m/s, rows of 0.02 s, rows, degrees


def swings(z):
    """What follows the hard command changes of one recording; next_state of a last row is the state before the reset."""
    c, done, fell = z["command"][..., :2].astype(float), z["done"], z["terminated"] & ~z["time_out"]
    g = z["next_state"][..., 6:9].astype(float)                                # gravity in the robot's frame
    tilt = np.degrees(np.arccos(np.clip(-g[..., 2] / np.linalg.norm(g, axis=-1), -1, 1)))
    hard = np.zeros_like(done)
    hard[1:] = (np.linalg.norm(c[1:] - c[:-1], axis=-1) >= JUMP - 1e-6) & ~done[:-1]
    peak, falls = [], 0
    for t, e in zip(*np.nonzero(hard)):
        end = np.flatnonzero(done[t:t + AFTER, e])
        b = t + (end[0] + 1 if len(end) else AFTER)
        if b > len(done) or (len(end) and not fell[b - 1, e]):                 # cut by the end of the recording or by a time-out: not a full look
            continue
        peak.append(tilt[t:b, e].max())
        falls += int(len(end) > 0)
    near, up = 0, np.zeros(done.shape[1], bool)
    for x, d in zip(tilt, done):
        up |= x > HIGH
        back = up & (x < LOW) & ~d
        near += int(back.sum())
        up &= ~(back | d)
    return dict(peak=[float(x) for x in peak], hard_falls=falls, near=near, starts=int(done.shape[1] + done[:-1].sum()), first_second=int((fell & (z["episode_step"] <= SECOND)).sum()))


def second(X, seeds=FIT_SEEDS):
    """X: {name: {floor: [swings()]}} -> lines; no vote"""
    T, mean = ["SECOND MEASURE, no vote | floor | highest tilt within 1.5 s after a command change of 1.2 m/s or more, mean, deg | such changes | falls after them, % | near-falls | falls in the first second / starts"], {}
    for n, x in sorted(X.items()):
        for f, v in sorted(x.items()):
            peak = [p for y in v for p in y["peak"]]
            if peak:
                mean[n, f] = float(np.mean(peak))
            add = lambda k: sum(y[k] for y in v)
            T.append(f"{n} | {f} | {mean.get((n, f), float('nan')):.2f} | {len(peak)} | {100 * add('hard_falls') / max(len(peak), 1):.2f} | {add('near')} | {add('first_second')} / {add('starts')}")
    a, b = ARMS
    for f in (SLIP, NORMAL):
        d = [f"{s} {mean[f'{b}_s{s}', f] - mean[f'{a}_s{s}', f]:+.2f}" for s in seeds if {(f"{a}_s{s}", f), (f"{b}_s{s}", f)} <= set(mean)]
        T.append(f"highest tilt, {b} minus {a}, {f}: " + (", ".join(d) or "no pair") + " deg")
    return T


def missed(W, seeds=FIT_SEEDS):
    """The guards that are missed, in words. W as in reading()."""
    S, bad = W["START"], []
    most = FALLS_MORE * S[NORMAL]["falls"] + FALLS_PLUS
    for n in (f"{arm}_s{s}" for s in seeds for arm in ARMS):
        if n.startswith(tuple(ARMS)[1]) and W[n][NORMAL]["falls"] > most:
            bad.append(f"{n} falls {W[n][NORMAL]['falls']} times on the normal floor, at most {most:g} allowed (START {S[NORMAL]['falls']})")
        for f in (SLIP, NORMAL):
            x, low = W[n][f], S[f]["tracking"] - TRACK_LOSS
            if x["speed_ratio"] < RATIO_MIN:
                bad.append(f"{n} {f}: speed ratio {x['speed_ratio']:.3f}, at least {RATIO_MIN:.2f} needed")
            if x["tracking"] < low - 1e-12:
                bad.append(f"{n} {f}: tracking {x['tracking']:.4f}, at least {low:.4f} needed")
    return bad + [f"speed error of arm 2 on {f} is more than 10 % above arm 1" for f, (a, b) in errors(W, seeds).items() if b > SPEED_MAX * a + 1e-12]


def errors(W, seeds=FIT_SEEDS):
    return {f: [np.mean([W[f"{arm}_s{s}"][f]["error"] for s in seeds]) for arm in ARMS] for f in (SLIP, NORMAL)}


def reading(W, seeds=FIT_SEEDS):
    """W: {name: {floor: dict(falls, error, tracking, speed_ratio) or missing}}, with START. Returns (reading, reasons)."""
    names = ["START", *(f"{arm}_s{s}" for s in seeds for arm in ARMS)]
    if any(f not in W.get(n, {}) for n in names for f in (SLIP, NORMAL)):
        return OPEN, ["not all three pairs and START are complete"]
    one, two = ([W[f"{arm}_s{s}"][SLIP]["falls"] for s in seeds] for arm in ARMS)
    fewer, bad = sum(b < a for a, b in zip(one, two)), missed(W, seeds)
    why = [f"arm 2 has fewer falls in {fewer} of 3 pairs", f"total {sum(two)} against {sum(one)}",
           *(f"speed error {f}: {b:.4f} against {a:.4f} m/s, {100 * (b / a - 1):+.1f} %" for f, (a, b) in errors(W, seeds).items()),
           *(f"GUARD MISSED: {x}" for x in bad)] + ([] if bad else ["all guards are met"])
    if sum(one) < MIN_FALLS:
        return OPEN, [f"arm 1 has under {MIN_FALLS} falls in total", *why]
    if fewer <= 1:
        return NO_HELP, why
    if bad:
        return MISSED, why
    return (SAFER if fewer == 3 and 2 * sum(two) <= sum(one) else OPEN), why


def read(a):
    out, W, X = Path(a.out), {}, {}
    done, P = walkers(out), load(Path(a.out) / "list.json")
    for r in load(out / "tests/list.json")["recordings"]:
        f = out / "tests" / r["name"]
        if not (f / "summary.json").is_file():
            continue
        s = load(f / "summary.json")
        need(sha256(f / "trace.npz") == s["trace_sha256"] and s["use"] == "test", f"{f}: the recording changed since its check")
        with np.load(f / "trace.npz", allow_pickle=False) as z:
            z = {k: z[k] for k in ("command", "next_state", "done", "terminated", "time_out", "episode_step")}
            e, t = speed(z)
        X.setdefault(r["walker"], {}).setdefault(r["floor"], []).append(swings(z))
        W.setdefault(r["walker"], {}).setdefault(r["floor"], []).append(dict(seed=r["seed"], falls=s["falls"], seconds=s["seconds"], error=e, tracking=t, speed_ratio=s["speed_ratio"]))
    want = {f: sum(x == f for x, _ in RECORDINGS) for f, _ in RECORDINGS}
    full = {w: {f: dict(falls=sum(x["falls"] for x in v), seconds=sum(x["seconds"] for x in v), **{k: float(np.mean([x[k] for x in v])) for k in ("error", "tracking", "speed_ratio")})
                for f, v in x.items() if len(v) == want[f]} for w, x in W.items()}
    result, why = reading(full)
    T = ["walker | floor | falls | seconds | falls per 1,000 s | speed error m/s | tracking (T34's guard) | speed ratio"]
    T += [f"{w} | {f} | {x['falls']} | {x['seconds']:.0f} | {1000 * x['falls'] / x['seconds']:.2f} | {x['error']:.4f} | {x['tracking']:.4f} | {x['speed_ratio']:.3f}"
          for w, v in sorted(full.items()) for f, x in sorted(v.items())]
    T.append(f"START, old recordings, other seeds | x0.30 | {START_OLD[0]} | {START_OLD[1]} | {1000 * START_OLD[0] / START_OLD[1]:.2f}")
    T += [f"NOT COMPLETE: {w} {f}, {len(v)} of {want[f]} recordings" for w, x in W.items() for f, v in x.items() if len(v) != want[f]]
    T.append(f"pair | {' | '.join(f'{arm}, falls x0.30' for arm in ARMS)} | beside, no vote: {BESIDE}")
    get = lambda arm, s: full.get(f"{arm}_s{s}", {}).get(SLIP, {}).get("falls")
    T += [f"{s} | {' | '.join(str(get(arm, s)) for arm in (*ARMS, BESIDE))}" + (f" | LEFT OUT: {P['left_out'][str(s)]}" if str(s) in P["left_out"] else "") for s in FIT_SEEDS]
    T.append("imagined falls in training, falls per 1,000 s | from recorded moments: all, first 50, last 50 updates | from a reset: the same")
    rate = lambda v: f"{1000 * v[0] / v[2]:.2f}" if v[2] else "-"
    T += [f"{n} | " + " | ".join(", ".join(rate(x[k]) for x in t["imagined"].values()) for k in ("history", "reset")) for n, t in done.items()]
    T += second(X) + [f"  {x}" for x in why] + [f"READING: {result}"]
    (out / "practice.json").write_text(json.dumps(dict(reading=result, why=why, walkers=full, recordings=W, swings=X, left_out=P["left_out"], imagined={n: t["imagined"] for n, t in done.items()},
                                                       tool_sha256=sha256(__file__)), indent=1))
    print("\n".join(T))


# ----------------------------------------------------------------------------------------------------------- own
def own_falls(traces, policy, model, norm, tools):
    """One walker alone in one model from its own falls: model half of go2_start_own_falls.py, unchanged. What the simulator half returns there (the first
    noisy observation and action of each run) is here the recorded one: one run."""
    import go2_start_own_falls as so
    sm = so.sm
    parts, counts, state = [], {}, {}
    for p in traces:
        with np.load(sm.st.allowed(p), allow_pickle=False) as z:
            meta = json.loads(str(z["metadata"]))
            need(meta["checkpoint_sha256"] == sha256(policy), f"{p}: another walker")
            picks, n = so.select(z, 0.02)
            counts = {k: counts.get(k, 0) + v for k, v in n.items()}
            if picks:
                rows, env, t0 = sm.rows_of(z, picks, Path(p).parent.name), *(np.array([x[k] for x in picks]) for k in (1, 2))
                parts.append(dict(rows, first_obs=z["policy_observation"][t0, env], first_action=z["action"][t0, env]))
    if not parts:
        return dict(counts=counts)
    m = {k: np.concatenate([x[k] for x in parts]) for k in parts[0]}
    runs = {k: m.pop(k)[None, None] for k in ("first_obs", "first_action")}
    opt = sm.t33.load_opt(tools)
    t31, L = opt.load_t31(str(Path(tools) / "t31_rekap.py")), opt.lib(str(HERE.parent))
    sd, _, norm, _ = L.rp.load_model(model, norm, "cpu")
    meta["moments"] = dict(name=Path(policy).stem, walkers=dict(own=dict(path=str(policy), sha256=sha256(policy))))
    keep = {k: getattr(sm, k) for k in ("WALKERS", "BEFORE", "RUNS")}
    vars(sm).update(WALKERS=("own",), BEFORE=so.KINDS, RUNS=1)
    try:
        d = sm.in_model(m, meta, runs, sd, L, norm, lambda eps, s: sm.st.gate(t31, sd, L, eps, s, norm, state))
    finally:
        vars(sm).update(keep)
    need(state.get("gate"), "the check of the model loop did not run")
    res = dict(counts=counts)
    for kind in so.KINDS:
        q = m["group"] == kind
        res[kind] = dict(moments=int(q.sum()), **sm.p3.shares({c: d[c][0, q] for c in ("model", "model45")}, m["episode"][q]))
    return res


def five(W, model):
    """The five numbers of 17.21 H, as far as this job measures them. W: walkers of practice.json, model: own_falls.json."""
    names = lambda: [n for n in ("START", *(f"{arm}_s{s}" for s in FIT_SEEDS for arm in ARMS)) if n in W]
    shown = [f"{n} {100 * x['0.5 s before']['model']['p']:.0f} %" for n, x in model.items() if "0.5 s before" in x]
    print("FIVE NUMBERS (orders 17.21 H)")
    print(f"1 how well the model shows the falls (own falls, 0.5 s before, own model): {', '.join(shown) or 'no number'}. The simulator half is not measured here")
    print("2 real falls in the simulator, x0.30, per 1,000 s: " + ", ".join(f"{n} {1000 * W[n][SLIP]['falls'] / W[n][SLIP]['seconds']:.2f}" for n in names() if SLIP in W[n]))
    print("3 normal walking kept, normal floor (falls, speed ratio, tracking): "
          + ", ".join(f"{n} {x['falls']}, {x['speed_ratio']:.3f}, {x['tracking']:.4f}" for n in names() for x in [W[n].get(NORMAL)] if x))
    print("4 transfer to other walkers: not measured here")
    print("5 cost of the collection, robot minutes and falls: no new data; e1 holds near-falls of START and 7101 and falls of s2, no own fall; the robot minutes are not measured here")


def own(a):
    out, res = Path(a.out), {}
    f = lambda v: f"{100 * v['p']:.0f} [{100 * v['ci'][0]:.0f}, {100 * v['ci'][1]:.0f}]"
    print("walker, own falls on x0.30, own model | falls | usable | falls in the model from 0.5 s before, % | tilt over 45 deg, % | the same, 9 rows before")
    for n, w in walkers(out).items():
        traces = [out / "tests" / f"{n}_x0.30_seed{s}" / "trace.npz" for floor, s in RECORDINGS if floor == SLIP]
        traces = [t for t in traces if (t.parent / "summary.json").is_file()]
        try:
            need(traces, "no recording")
            x = res[n] = own_falls(traces, w["policy"], w["model"], a.norm, a.tools)
        except Exception as e:                                                 # one walker without a number must not hide the others
            res[n] = dict(error=f"{type(e).__name__}: {e}")
            print(f"{n} | NO NUMBER: {res[n]['error']}")
            continue
        u = x["counts"]["used"]
        cells = [f"{f(x[k]['model'])} | {f(x[k]['model45'])}" for k in x if k != "counts"] or ["-"]
        print(f"{n} | {x['counts']['falls']} | {u} | {' | '.join(cells)} | {'enough for a simulator half' if u >= MIN_FALLS else f'under {MIN_FALLS} usable falls'}")
    (out / "own_falls.json").write_text(json.dumps(res, indent=1))
    five(load(out / "practice.json")["walkers"], res)
    print("No verdict. START itself from its own test falls, 0.5 s before, falls in the simulator in 94 %")


def main(argv=None):
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = pa.add_subparsers(dest="mode", required=True)
    for mode, names in dict(plan=("start", "h24", "t16-data", "start-data", "asset", "pose-ref"), adopt=("out", "source"), trained=("out", "name"), tests=("out",), read=("out",),
                            own=("out", "norm", "tools")).items():
        s = sub.add_parser(mode)
        for n in names:
            s.add_argument(f"--{n}", required=True)
        if mode == "plan":
            s.add_argument("--fits", required=True, nargs="+")
    a = pa.parse_args(argv)
    try:
        dict(plan=plan, adopt=adopt, trained=trained, tests=tests, read=read, own=own)[a.mode](a)
        return 0
    except (ValueError, KeyError, OSError) as e:
        print(f"PRACTICE {a.mode}: FAIL: {e if isinstance(e, ValueError) else repr(e)}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
