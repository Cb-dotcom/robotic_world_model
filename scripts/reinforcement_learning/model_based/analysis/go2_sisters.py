#!/usr/bin/env python3
"""START's sisters (orders 17.15 B, 17.19 B): the six walkers of test T20, each recorded three times on x0.30, and their pull, kept and own falls in H24.
CPU only; go2_sisters.sh sets the paths, starts the simulator (go2_branch_record.py) between `list` and `summary`, and calls `read` later.

  list --ws DIR --out DIR       finds the six T20 records, checks the sha256 of every policy, writes OUT/list.json and OUT/jobs.txt before the
                                first recording: one round of all six, then the second and the third. A finished recording in another folder of --base is not listed as a job again.
  summary --out DIR --tag TAG   checks a finished recording against the list and writes OUT/TAG/summary.json; only then it counts
  read --base DIR --h24 PT --norm NPZ --out NEW     every finished recording under DIR/sisters_rec_*/

THE RECORDINGS ARE TEST ONLY, FOR EVER: never training data, never used to choose a setting.
PULL   model minus real tipping speed at own step 1 in real recoveries, go2_pilots_11_14.p14 unchanged (one case per episode, at most 600).
KEPT   after 8 own steps, 10 rows before the fall row, falls with >= 82 rows, go2_first_step.before_target unchanged.
READING (17.15 B)  "has the pull": mean -6 deg/s or lower and the interval below 0. "has no pull": mean above -6 and the interval reaches 0 or
       higher. Otherwise open. No verdict on kept for a walker with under 50 falls.

OWN FALLS (17.19 B)  each sister alone in H24 from its own falls, 0.5 s before, 50 steps: go2_start_own_falls.select and
       go2_same_moments.in_model unchanged (sensor noise, held command, five copies). Model half only: there is no simulator half here.

Open points (simplest reading taken)
  a. "0 of 3 ON sisters" needs three walkers that have no pull; an open one keeps the row open. b. "Stronger" compares the means of a pair (same
  training seed). c. "OFF like ON" has no number in the orders: the differences are printed, no verdict. d. The 50 falls are the falls that kept
  uses (>= 82 rows). e. The control walkers have no data yet: their rows stay open. f. The table of 17.19 B is read from top to bottom, the first row
  that fits counts; "the ones with it at 50 % or more" = every ON sister with 20 usable falls, at least two of them.
Exit: 0 done; 1 a failure; 2 refused.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
USE = "TEST ONLY, for ever: never training data, never used to choose a setting"
RUN = "logs/p2/t20_penalty_1207_1954"
WALKERS = {f"{arm}{2000 + k}": dict(run=base + k, seed=2000 + k, penalty_weight=lam, recording_seed=first + k)
           for arm, base, lam, first in (("ON", 5200, -1.0, 7340), ("OFF", 5210, 0.0, 7343)) for k in (1, 2, 3)}
FIRST = int(os.environ.get("SISTERS_FIRST_ROUND", 1))                           # 4 = three more rounds, seeds 7381 to 7398 (17.22 D, row 119)
ROUNDS = 3                                                                     # recording r of a walker: seed + 6 (r - 1)
ROBOTS, STEPS, FRICTION = 256, 2000, 0.30
H24, NORM = "7393a4f2b1d6", "379d11fc16f5"
PULL, MIN_FALLS = -6.0, 50
OWN_FALLS, LOW, HIGH = 20, 0.25, 0.50


class Refuse(Exception):
    pass


def need(ok, why):
    if not ok:
        raise Refuse(why)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()


# ----------------------------------------------------------------------------- list and summary

def find(ws):
    """{tag: walker} from T20's own records. The logs folder is linked into several worktrees, so equal real paths count once."""
    roots = [Path(ws) / "Uncertainty-Aware-Robotic-World-Model-Go2/upstream/robotic_world_model", *sorted(Path(ws).glob("wt/*"))]
    out = {}
    for tag, w in WALKERS.items():
        records = {p.resolve() for r in roots if (p := r / RUN / "train" / f"{tag}.json").is_file()}
        need(len(records) == 1, f"{tag}: {len(records)} records {RUN}/train/{tag}.json under {ws}, 1 expected")
        rec = json.loads((record := records.pop()).read_text())
        rec["run"] = int(rec["run"])                                           # T20's launcher wrote the run number as text
        bad = {k: rec.get(k) for k in ("run", "seed", "penalty_weight") if rec.get(k) != w[k]}
        need(not bad, f"{tag}: the record says {bad}")
        files = {p.resolve() for r in roots if (p := r / rec["policy"]).is_file()}
        need(files, f"{tag}: no file {rec['policy']} in any worktree")
        for p in files:
            need((h := sha(p)) == rec["policy_sha256"], f"{tag}: {p} is {h[:12]}, T20 recorded {rec['policy_sha256'][:12]}")
        out[tag] = dict(w, record=str(record), record_sha256=sha(record), checkpoint=str(min(files)), checkpoint_sha256=rec["policy_sha256"])
    need(len({w["checkpoint_sha256"] for w in out.values()}) == len(out), "two walkers are the same file")
    return out


def finished(base):
    """{tag: folder} of the recordings that passed `summary`, over all runs of the launcher."""
    out = {}
    for f in sorted(Path(base).glob("sisters_rec_*/*/summary.json")):
        need(f.parent.name not in out, f"{f.parent.name} is recorded twice: {out.get(f.parent.name)} and {f.parent}")
        out[f.parent.name] = f.parent
    return out


def rounds():
    return range(FIRST - 1, FIRST - 1 + ROUNDS)


def make_list(ws, out):
    six, done = find(ws), finished(Path(out).parent)
    walkers = {f"{t}_r{k + 1}": dict(w, walker=t, recording_seed=w["recording_seed"] + 6 * k + (22 if k >= 3 else 0)) for k in rounds() for t, w in six.items()}
    for tag, w in walkers.items():
        w["recorded_before"] = str(done[tag]) if tag in done else None
    with (Path(out) / "list.json").open("x") as f:
        json.dump(dict(written=datetime.now(timezone.utc).isoformat(timespec="seconds"), use=USE, friction=FRICTION, robots=ROBOTS, steps=STEPS,
                       walkers=walkers), f, indent=1)
    jobs = [f"{t} {w['recording_seed']} {w['checkpoint']}\n" for t, w in walkers.items() if t not in done]
    (Path(out) / "jobs.txt").write_text("".join(jobs))
    for t, w in walkers.items():
        print(f"  {t} run {w['run']} policy {w['checkpoint_sha256'][:12]} = T20's record; seed {w['recording_seed']}" + (" (recorded before)" if t in done else ""))


FIELDS = ("state", "next_state", "action", "contact", "done", "terminated", "time_out",
          "policy_observation", "previous_action", "command", "sim_time_left", "sim_episode_length")       # the last five: own falls


def check(folder, w):
    """One recording against its walker in the list -> (trace, sha256 of the file)."""
    folder = Path(folder)
    need(json.loads((folder / "result.json").read_text())["complete"] is True, f"{folder}: not complete")
    side, h = json.loads((folder / "trace.json").read_text()), sha(folder / "trace.npz")
    need(side["trace_sha256"] == h, f"{folder}: trace.npz is not the file that was recorded")
    with np.load(folder / "trace.npz", allow_pickle=False) as z:
        m = json.loads(str(z["metadata"]))
        tr = {k: z[k] for k in FIELDS}
    want = dict(seed=w["recording_seed"], num_envs=ROBOTS, num_steps=STEPS, step_dt=0.02, push_enabled=False, policy_noise=True, side_load=None,
                command_list=None, command_resampling_s=[10.0, 10.0], checkpoint_sha256=w["checkpoint_sha256"])
    bad = {k: m.get(k) for k, v in want.items() if m.get(k) != v}
    f = m.get("friction_shift") or {}
    if f.get("factor") != FRICTION or f.get("verified") is not True:
        bad["friction_shift"] = f
    need(not bad and tr["done"].shape == (STEPS, ROBOTS), f"{folder}: not the ordered recording: {bad or tr['done'].shape}")
    return dict(tr, meta=m), h


def summary(out, tag):
    tr, h = check(Path(out) / tag, json.loads((Path(out) / "list.json").read_text())["walkers"][tag])
    falls = int((tr["terminated"] & ~tr["time_out"]).sum())
    with (Path(out) / tag / "summary.json").open("x") as f:
        json.dump(dict(tag=tag, use=USE, trace_sha256=h, falls=falls, seconds=STEPS * ROBOTS * 0.02), f, indent=1)
    print(f"  {tag}: {falls} falls in {STEPS * ROBOTS * 0.02:.0f} s, trace {h[:12]}")


# ----------------------------------------------------------------------------- read

def pull(x):
    """x: [mean, low, high] or None."""
    if x is None:
        return "open"
    if x[0] <= PULL and x[2] < 0:
        return "has the pull"
    return "has no pull" if x[0] > PULL and x[2] >= 0 else "open"


def readings(r):
    """r {tag: dict(pull=[mean, low, high] or None, ...)}; a walker without a recording is missing. The left column is the table of 17.15 B."""
    say = {t: pull(r[t]["pull"]) if t in r else "open" for t in WALKERS}
    on, off = ([say[f"{a}{s}"] for s in (2001, 2002, 2003)] for a in ("ON", "OFF"))
    n = lambda v, s: v.count(s)
    count = lambda v: f"{n(v, 'has the pull')} have it, {n(v, 'has no pull')} have not, {n(v, 'open')} open"
    d = [r[f"OFF{s}"]["pull"][0] - r[f"ON{s}"]["pull"][0] if all(f"{a}{s}" in r and r[f"{a}{s}"]["pull"] for a in ("ON", "OFF")) else None for s in (2001, 2002, 2003)]
    pairs = "OFF minus ON per pair: " + ", ".join("no data" if x is None else f"{x:+.1f}" for x in d) + " deg/s"
    ctrl = "the control walkers have no data yet"
    stronger = "OPEN" if None in d else "HOLDS" if max(d) < 0 else "DOES NOT HOLD"
    return [
        ("3 of 3 ON sisters have it, 0 of 3 control walkers", "Practice inside the model makes it",
         "DOES NOT HOLD" if "has no pull" in on else "OPEN", f"ON: {count(on)}; {ctrl}"),
        ("Sisters and control walkers have it", "300 more updates anywhere make it",
         "DOES NOT HOLD" if n(on + off, "has no pull") == 6 else "OPEN", f"all six: {count(on + off)}; {ctrl}"),
        ("0 of 3 ON sisters", "START was one unlucky run. We stop building on it alone",
         "HOLDS" if n(on, "has no pull") == 3 else "DOES NOT HOLD" if "has the pull" in on else "OPEN", f"ON: {count(on)}"),
        ("OFF stronger than ON in 3 of 3 pairs", "The penalty limits it", stronger, pairs),
        ("OFF like ON", "The penalty does not see it", "DOES NOT HOLD" if stronger == "HOLDS" else "OPEN", "'like' has no number in the orders; " + pairs)]


def own_reading(r):
    """The table of 17.19 B, first row that fits. r {walker: dict(own=dict(used, share))}."""
    v = {t: r[t]["own"]["share"][0] for t in WALKERS if t in r and r[t]["own"]["used"] >= OWN_FALLS}
    on, off = ([x for t, x in v.items() if t.startswith(a)] for a in ("ON", "OFF"))
    low = lambda x: sum(y <= LOW + 1e-9 for y in x)
    high = lambda x: sum(y >= HIGH - 1e-9 for y in x)
    say = "NOT DECIDED"
    if low(on) + low(off) >= 4 and min(low(on), low(off)) >= 2:
        say = "START was not luck: this recipe makes the gap, with or without the penalty"
    elif low(off) >= 2 and len(on) >= 2 and high(on) == len(on):
        say = "The penalty protects, and START was the unlucky one"
    elif high(on) + high(off) >= 4:
        say = "START was one unlucky run"
    return f"{say} (walkers with {OWN_FALLS} usable falls: ON {len(on)}, OFF {len(off)}; at most 25 %: {low(on)}, {low(off)}; at least 50 %: {high(on)}, {high(off)})"


def text(r):
    iv = lambda v, f: "none" if v is None else (f + " [" + f + ", " + f + "]") % tuple(v)
    T = ["START'S SISTERS in H24, floor x0.30 (orders 17.15 B). TEST ONLY recordings. [95 %, whole episodes]",
         "walker | recoveries | pull at step 1, deg/s | reading | falls, of them used for kept | kept after 8 own steps"]
    for t in WALKERS:
        if t not in r:
            T.append(f"  {t:7s} NO RECORDING")
            continue
        x = r[t]
        T.append(f"  {t:7s} {x['recoveries']:4d} | {iv(x['pull'], '%.1f')} | {pull(x['pull'])} | {x['falls']}, {x['used']} | {iv(x['kept'], '%.2f')}"
                 + (f"  NO VERDICT ON KEPT (under {MIN_FALLS} falls)" if x["used"] < MIN_FALLS else ""))
    T.append("READING, fixed before the recordings: result -> meaning: verdict (why)")
    T += [f"  {a} -> {b}: {v} ({why})" for a, b, v, why in readings(r)]
    T.append("OWN FALLS, alone in H24 from 0.5 s before, 50 steps (START, same way: 4 %). No simulator half: how often they really fall again is not known")
    pc = lambda v: "none" if v is None else f"{100 * v[0]:.0f} % [{100 * v[1]:.0f}, {100 * v[2]:.0f}]"
    for t in (t for t in WALKERS if t in r):
        x = r[t]["own"]
        T.append(f"  {t:7s} {x['used']} usable of {x['falls']} falls | falls in H24 {pc(x['share'])} | reaches 45 deg {pc(x['share45'])}"
                 + ("" if x["used"] >= OWN_FALLS else f"  DOES NOT COUNT (under {OWN_FALLS})"))
    return T + ["READING of 17.19 B: " + own_reading(r)]


def own_falls(sd, norm, L, tag, trs, checkpoint):
    """Share of the five copies that fall in H24 within 50 steps, from 0.5 s before every usable own fall."""
    import go2_first_step as fs
    import go2_same_moments as sm
    import go2_start_own_falls as of
    n, col, cl, keep = dict(falls=0, used=0), dict(model=[], model45=[]), [], {k: getattr(sm, k) for k in ("WALKERS", "KINDS", "BEFORE")}
    vars(sm).update(WALKERS=("own",), KINDS=of.KINDS, BEFORE=of.KINDS)
    try:
        for k, get in enumerate(trs):
            z = get()
            picks, c = of.select(z, 0.02)
            picks = [p for p in picks if p[0] == of.KINDS[0]]
            n = {x: n[x] + c[x] for x in n}
            if not picks:
                continue
            env, t = (np.array([p[i] for p in picks]) for i in (1, 2))
            rows = np.minimum(t[:, None] + np.arange(-sm.H, sm.GATE + 1), len(z["done"]) - 1)                # as go2_same_moments.rows_of
            m = dict(moment_id=np.arange(len(t)), group=np.array([p[0] for p in picks]), hist_state=z["next_state"][rows[:, :-1], env[:, None]],
                     hist_action=z["action"][rows, env[:, None]], **{c: z[c][t, env] for c in ("previous_action", "command", "state")})
            many = lambda v: np.broadcast_to(v[t, env], (1, sm.RUNS, *v[t, env].shape))
            meta = dict(z["meta"], moments=dict(name=f"{tag}/{k}", walkers=dict(own=dict(path=checkpoint, sha256=z["meta"]["checkpoint_sha256"]))))
            # the recording's own observation and action stand in for the simulator runs: in_model reads only these two
            got = sm.in_model(m, meta, dict(first_obs=many(z["policy_observation"]), first_action=many(z["action"])), sd, L, norm)
            for c in col:
                col[c].append(got[c][0])
            cl += [f"{k}/{e}/{p[3]}" for e, p in zip(env, picks)]
    finally:
        vars(sm).update(keep)
    out = dict(n, share=None, share45=None)
    if cl:
        for name, c in (("share", "model"), ("share45", "model45")):
            v = np.concatenate(col[c]).astype(np.float64)
            D, inv = fs.t33.draw(np.array(cl), np.random.default_rng(fs.t33.SEED))
            with np.errstate(invalid="ignore", divide="ignore"):
                b = (D @ np.bincount(inv, v, D.shape[1])) / (D @ np.bincount(inv, minlength=D.shape[1]))
            out[name] = [float(v.mean()), *map(float, fs.t33.ci(b))] if len(set(cl)) > 1 else [float(v.mean()), np.nan, np.nan]
    return out


def measure(sd, norm, trs, L=None, checkpoints=None):
    """trs: [(walker, [functions that load one recording each])] -> numbers per walker. One random stream over the walkers, as in the pilots."""
    import go2_first_step as fs
    import go2_pilots_11_14 as pt
    rng, out = np.random.default_rng(1), {}
    for tag, gets in trs:
        win = fs.Windows()
        for k, get in enumerate(gets):
            win.add(fs.episodes(get(), f"{tag}/{k}"))
        c, falls = win.counts, win.pack().get(("target", "fall"))
        rec = pt.collect([lambda g=g, k=k: pt.episodes(g(), f"{tag}/{k}") for k, g in enumerate(gets)]).get("recovery")
        x = out[tag] = dict(falls=c["falls"], used=0, kept=None, recoveries=0, pull=None)
        if falls:
            v = fs.before_target(sd, *falls, norm, fs.Boot(falls[2]), (8,))["kept"][8]
            x.update(used=len(falls[2]), kept=[float(v[0]), *map(float, fs.t33.ci(v[1:]))] if len(falls[2]) > 1 else None)
        if rec and len(rec[0]) > 1:
            p = pt.p14(sd, norm, tag, rec, rng)[1]
            x.update(recoveries=len(rec[0]), pull=[float(q) for q in p["step1"]], step2=p["step2"], step4=p["step4"], real=p["real1"])
        if L is not None:
            x["own"] = own_falls(sd, norm, L, tag, gets, checkpoints[tag])
        print(f"  {tag} done ({len(gets)} recordings)", flush=True)
    return out


def read(base, h24, norm_file, out, tools):
    need(not Path(out).exists(), f"{out} exists")
    need(Path(h24).is_file() and Path(norm_file).is_file() and sha(h24).startswith(H24) and sha(norm_file).startswith(NORM),
         "H24 or its normalizer is missing or another file")
    done = finished(base)
    need(done, f"no finished recording under {base}/sisters_rec_*")
    sys.path[:0] = [str(HERE), str(HERE.parent)]
    import torch
    import go2_g0_replay as rp
    import go2_same_moments as sm
    import go2_start_own_falls as of
    need(sha(sm.__file__).startswith(of.SM_SHA), f"go2_same_moments.py is not {of.SM_SHA}")
    L = sm.t33.load_opt(tools).lib(str(HERE.parent))
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))
    sd, h, norm, _ = rp.load_model(h24, norm_file, "cpu")
    need(h == 32, f"history {h}")
    files, got_walkers = {}, {}

    def get(tag):
        folder = done[tag]
        w = json.loads((folder.parent / "list.json").read_text())["walkers"][tag]
        tr, got = check(folder, w)
        need(got == json.loads((folder / "summary.json").read_text())["trace_sha256"], f"{folder}: another file than at its check")
        files[tag] = dict(folder=str(folder), trace_sha256=got, policy_sha256=w["checkpoint_sha256"])
        return tr
    for tag in sorted(done):
        w = json.loads((done[tag].parent / "list.json").read_text())["walkers"][tag]
        got_walkers.setdefault(w["walker"], (w["checkpoint"], []))[1].append(tag)
    r = measure(sd, norm, [(t, [lambda x=x: get(x) for x in got_walkers[t][1]]) for t in WALKERS if t in got_walkers], L, {t: c for t, (c, _) in got_walkers.items()})
    T = text(r) + [f"Recordings read: {len(done)} of {ROUNDS * len(WALKERS)}" + ("" if len(done) == ROUNDS * len(WALKERS) else ". NOT ALL: no final reading")]
    Path(out).mkdir(parents=True)
    plain = lambda v: float(v) if isinstance(v, np.floating) else str(v)
    (Path(out) / "sisters.json").write_text(json.dumps(dict(use=USE, tool_sha256=sha(__file__), files=files, walkers=r, readings=readings(r), own_reading=own_reading(r)), indent=1, default=plain))
    (Path(out) / "sisters.txt").write_text("\n".join(T) + "\n")


def main(argv=None):
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = pa.add_subparsers(dest="mode", required=True)
    for mode, names in (("list", ("ws", "out")), ("summary", ("out", "tag")), ("read", ("base", "h24", "norm", "out", "tools"))):
        s = sub.add_parser(mode)
        for n in names:
            s.add_argument(f"--{n}", required=True)
    a = pa.parse_args(argv)
    try:
        dict(list=lambda: make_list(a.ws, a.out), summary=lambda: summary(a.out, a.tag), read=lambda: read(a.base, a.h24, a.norm, a.out, a.tools))[a.mode]()
    except Exception as e:                                                    # the pinned tools have their own Refuse / Bad / Gate
        code = 2 if type(e).__name__ in ("Refuse", "Bad", "Gate") else 1
        print(f"sisters: {'REFUSED' if code == 2 else 'FAIL: ' + type(e).__name__}: {e}")
        return code
    print(f"sisters: OK {a.mode}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
