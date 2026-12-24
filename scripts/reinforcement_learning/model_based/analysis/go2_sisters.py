#!/usr/bin/env python3
"""START's sisters (orders 17.15 B, 17.16 D): the six walkers of test T20, each recorded once on x0.30, and their pull and kept in H24.
CPU only; go2_sisters.sh sets the paths, starts the simulator (go2_branch_record.py) between `list` and `summary`, and calls `read` later.

  list --ws DIR --out DIR       finds the six T20 records, checks the sha256 of every policy, writes OUT/list.json and OUT/jobs.txt before the
                                first recording. A walker with a finished recording in another folder of --base is not listed as a job again.
  summary --out DIR --tag TAG   checks a finished recording against the list and writes OUT/TAG/summary.json; only then it counts
  read --base DIR --h24 PT --norm NPZ --out NEW     every finished recording under DIR/sisters_rec_*/

THE RECORDINGS ARE TEST ONLY, FOR EVER: never training data, never used to choose a setting.
PULL   model minus real tipping speed at own step 1 in real recoveries, go2_pilots_11_14.p14 unchanged (one case per episode, at most 600).
KEPT   after 8 own steps, 10 rows before the fall row, falls with >= 82 rows, go2_first_step.before_target unchanged.
READING (17.15 B)  "has the pull": mean -6 deg/s or lower and the interval below 0. "has no pull": mean above -6 and the interval reaches 0 or
       higher. Otherwise open. No verdict on kept for a walker with under 50 falls.

Open points (simplest reading taken)
  a. "0 of 3 ON sisters" needs three walkers that have no pull; an open one keeps the row open. b. "Stronger" compares the means of a pair (same
  training seed). c. "OFF like ON" has no number in the orders: the differences are printed, no verdict. d. The 50 falls are the falls that kept
  uses (>= 82 rows). e. The control walkers have no data yet: their rows stay open.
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
ROBOTS, STEPS, FRICTION = 256, 2000, 0.30
H24, NORM = "7393a4f2b1d6", "379d11fc16f5"
PULL, MIN_FALLS = -6.0, 50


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


def make_list(ws, out):
    walkers, done = find(ws), finished(Path(out).parent)
    for tag, w in walkers.items():
        w["recorded_before"] = str(done[tag]) if tag in done else None
    with (Path(out) / "list.json").open("x") as f:
        json.dump(dict(written=datetime.now(timezone.utc).isoformat(timespec="seconds"), use=USE, friction=FRICTION, robots=ROBOTS, steps=STEPS,
                       walkers=walkers), f, indent=1)
    jobs = [f"{t} {w['recording_seed']} {w['checkpoint']}\n" for t, w in walkers.items() if t not in done]
    (Path(out) / "jobs.txt").write_text("".join(jobs))
    for t, w in walkers.items():
        print(f"  {t} run {w['run']} policy {w['checkpoint_sha256'][:12]} = T20's record; seed {w['recording_seed']}" + (" (recorded before)" if t in done else ""))


def check(folder, w):
    """One recording against its walker in the list -> (trace, sha256 of the file)."""
    folder = Path(folder)
    need(json.loads((folder / "result.json").read_text())["complete"] is True, f"{folder}: not complete")
    side, h = json.loads((folder / "trace.json").read_text()), sha(folder / "trace.npz")
    need(side["trace_sha256"] == h, f"{folder}: trace.npz is not the file that was recorded")
    with np.load(folder / "trace.npz", allow_pickle=False) as z:
        m = json.loads(str(z["metadata"]))
        tr = {k: z[k] for k in ("state", "next_state", "action", "contact", "done", "terminated", "time_out")}
    want = dict(seed=w["recording_seed"], num_envs=ROBOTS, num_steps=STEPS, step_dt=0.02, push_enabled=False, policy_noise=True, side_load=None,
                command_list=None, command_resampling_s=[10.0, 10.0], checkpoint_sha256=w["checkpoint_sha256"])
    bad = {k: m.get(k) for k, v in want.items() if m.get(k) != v}
    f = m.get("friction_shift") or {}
    if f.get("factor") != FRICTION or f.get("verified") is not True:
        bad["friction_shift"] = f
    need(not bad and tr["done"].shape == (STEPS, ROBOTS), f"{folder}: not the ordered recording: {bad or tr['done'].shape}")
    return tr, h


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
    return T


def measure(sd, norm, trs):
    """trs: [(tag, function that loads the trace)] -> numbers per walker. One random stream over the walkers, as in the pilots."""
    import go2_first_step as fs
    import go2_pilots_11_14 as pt
    rng, out = np.random.default_rng(1), {}
    for tag, get in trs:
        tr = get()
        win = fs.Windows()
        win.add(fs.episodes(tr, tag))
        c, falls = win.counts, win.pack().get(("target", "fall"))
        rec = pt.collect([lambda: pt.episodes(tr, tag)]).get("recovery")
        x = out[tag] = dict(falls=c["falls"], used=0, kept=None, recoveries=0, pull=None)
        if falls:
            v = fs.before_target(sd, *falls, norm, fs.Boot(falls[2]), (8,))["kept"][8]
            x.update(used=len(falls[2]), kept=[float(v[0]), *map(float, fs.t33.ci(v[1:]))] if len(falls[2]) > 1 else None)
        if rec and len(rec[0]) > 1:
            p = pt.p14(sd, norm, tag, rec, rng)[1]
            x.update(recoveries=len(rec[0]), pull=[float(q) for q in p["step1"]], step2=p["step2"], step4=p["step4"], real=p["real1"])
        print(f"  {tag} done", flush=True)
    return out


def read(base, h24, norm_file, out):
    need(not Path(out).exists(), f"{out} exists")
    need(Path(h24).is_file() and Path(norm_file).is_file() and sha(h24).startswith(H24) and sha(norm_file).startswith(NORM),
         "H24 or its normalizer is missing or another file")
    done = finished(base)
    need(done, f"no finished recording under {base}/sisters_rec_*")
    sys.path[:0] = [str(HERE), str(HERE.parent)]
    import torch
    import go2_g0_replay as rp
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))
    sd, h, norm, _ = rp.load_model(h24, norm_file, "cpu")
    need(h == 32, f"history {h}")
    files = {}

    def get(tag):
        folder = done[tag]
        w = json.loads((folder.parent / "list.json").read_text())["walkers"][tag]
        tr, got = check(folder, w)
        need(got == json.loads((folder / "summary.json").read_text())["trace_sha256"], f"{folder}: another file than at its check")
        files[tag] = dict(folder=str(folder), trace_sha256=got, policy_sha256=w["checkpoint_sha256"])
        return tr
    r = measure(sd, norm, [(t, lambda t=t: get(t)) for t in WALKERS if t in done])
    T = text(r)
    Path(out).mkdir(parents=True)
    plain = lambda v: float(v) if isinstance(v, np.floating) else str(v)
    (Path(out) / "sisters.json").write_text(json.dumps(dict(use=USE, tool_sha256=sha(__file__), files=files, walkers=r, readings=readings(r)), indent=1, default=plain))
    (Path(out) / "sisters.txt").write_text("\n".join(T) + "\n")


def main(argv=None):
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = pa.add_subparsers(dest="mode", required=True)
    for mode, names in (("list", ("ws", "out")), ("summary", ("out", "tag")), ("read", ("base", "h24", "norm", "out"))):
        s = sub.add_parser(mode)
        for n in names:
            s.add_argument(f"--{n}", required=True)
    a = pa.parse_args(argv)
    try:
        dict(list=lambda: make_list(a.ws, a.out), summary=lambda: summary(a.out, a.tag), read=lambda: read(a.base, a.h24, a.norm, a.out))[a.mode]()
    except Exception as e:                                                    # the pinned tools have their own Refuse / Bad / Gate
        code = 2 if type(e).__name__ in ("Refuse", "Bad", "Gate") else 1
        print(f"sisters: {'REFUSED' if code == 2 else 'FAIL: ' + type(e).__name__}: {e}")
        return code
    print(f"sisters: OK {a.mode}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
