#!/usr/bin/env python3
"""THREE MORE COUSINS (job 8 of orders 17.51), all with the penalty, with the recipe of W4 (orders 17.20 E): s2 + 300 updates in H24 with T20's recipe and new seeds; two recordings of each
on x0.30. THESE RECORDINGS ARE FOR TRAINING. CPU only; go2_queue_jobs.sh runs the trainer and the recorder.

  plan --ws DIR --out DIR            T20's recipe from its own records: launch.json (hashes of every input, share, updates) and run_args.json of ON2001 and
                                     OFF2001. Every input file is hashed again. Writes OUT/plan.json; a second call only checks that nothing changed
  command --out DIR --name NAME      the trainer's arguments, one line each ('arg ...')
  trained --out DIR --name NAME      checks a finished training as T20's launcher did, and its run_args.json against the T20 walker with the same penalty.
                                     Writes OUT/trained/NAME.json; only then it counts
  list --out DIR                     recordings/list.json and jobs.txt; written before the first recording
  summary --out DIR --tag TAG        checks a finished recording (go2_sisters.check) and writes its summary.json

DIFFERENT FROM T20, on purpose: seeds and run numbers; no --t20-trace (it only wrote files); --lazy-start-data (the same batches, 2.1 GB instead of a wait
for 20 GB; tested in test_go2_zero.py). Everything else in run_args.json must be equal, or the training does not count.
Exit: 0 done; 1 a failure; 2 refused.
"""
import argparse
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import go2_sisters as g  # noqa: E402
from go2_d8_match import flatten  # noqa: E402
need, sha = g.need, g.sha

USE = "training: may be used to fit models; never a test"
TWIN = {-1.0: "ON2001", 0.0: "OFF2001"}                                        # the T20 walker with the same penalty
COUSINS = {"ON8451": (8451, -1.0), "ON8452": (8452, -1.0), "ON8453": (8453, -1.0)}      # name: (seed and run number, penalty weight)
RECORDINGS = {f"{t}_r{k + 1}": (t, 8461 + 2 * i + k) for i, t in enumerate(COUSINS) for k in range(2)}
UPDATES, SHARE_TOL = 300, 0.05
FREE = ("created_utc", "run_num", "seed", "git", "args.run_num", "args.seed", "args.lazy_start_data")     # may differ from T20; also args.t20_*


def load(p):
    return json.loads(Path(p).read_text())


def write(p, x):
    tmp = Path(p).with_suffix(".tmp")
    tmp.write_text(json.dumps(x, indent=1))
    tmp.rename(p)                                                              # whole or not there


def make_plan(ws):
    rwm = Path(ws) / "Uncertainty-Aware-Robotic-World-Model-Go2/upstream/robotic_world_model"
    p2 = rwm / "logs/p2"
    six, launch = g.find(ws), load(p2 / "t20_penalty_1207_1954/launch.json")
    need((launch["max_iterations"], launch["task"], launch["mode"], [float(x) for x in launch["penalty_weights"]]) == (UPDATES, "go2_flat", "paper_warm", [-1.0, 0.0]),
         "T20's launch.json is not the recipe that this file knows")
    inp, data, at = load(p2 / "t16_1203/launch_manifest.json")["inputs"], p2 / "t16_1203/prepare/data", lambda p: str((rwm / p).resolve())
    files = dict(wm=(at("logs/p2/t16_horizon_1205_1533/h24/wm.pt"), launch["wm_sha256"]), s2=(at(inp["s2_policy"]["path"]), launch["init_policy_sha256"]),
                 asset=(at(inp["e16_asset"]["path"]), launch["asset_trace_sha256"]), resets=(str(data / "reset_states.npz"), launch["startup_resets_sha256"]))
    for k, (p, h) in {**files, **{r: (str(data / r), h) for r, h in launch["start_data"].items()}}.items():
        need(Path(p).is_file() and sha(p) == h, f"{k}: {p} is missing or not the file of T20 ({h[:12]})")
    have = {str(p.relative_to(data)) for p in (data / "start_data").rglob("*") if p.is_file()}
    need(have == set(launch["start_data"]), "the start data has other files than in T20")
    like = {}
    for tag in TWIN.values():
        rec, root = load(six[tag]["record"]), Path(six[tag]["checkpoint"])
        p = root.parent / "run_args.json"
        need(p.is_file() and sha(p) == rec["run_args_sha256"], f"{tag}: {p} is not the run_args.json of T20")
        like[tag] = str(p)
    return dict(cousins={t: dict(seed=s, run=s, penalty_weight=w) for t, (s, w) in COUSINS.items()}, share=launch["startup_reset_share"], start_data=str(data / "start_data"),
                files={k: v[0] for k, v in files.items()}, sha256={k: v[1] for k, v in files.items()}, t20_head=launch["head"], rsl_rl_commit=launch["rsl_rl_commit"], like=like)


def plan(a):
    p, f = make_plan(a.ws), Path(a.out) / "plan.json"
    if f.exists():
        need(load(f) == p, "the plan changed since the first cousin")
    else:
        write(f, p)
        print(f"  plan.json {sha(f)[:12]}: {', '.join(f'{t} penalty weight {w}, seed {s}' for t, (s, w) in COUSINS.items())}; share of reset starts {p['share']}")


def command(a):
    """T20's command (t20_penalty_1207.sh, function ppo) without its trace, with --lazy-start-data."""
    p = load(Path(a.out) / "plan.json")
    c, f = p["cousins"][a.name], p["files"]
    for x in ("--wm-checkpoint", f["wm"], "--penalty-weight", c["penalty_weight"], "--reward-contract", "s2", "--asset-trace", f["asset"], "--start-data", p["start_data"],
              "--init-policy-checkpoint", f["s2"], "--max-iterations", UPDATES, "--startup-resets", f["resets"], "--startup-share", repr(p["share"]), "--lazy-start-data",
              "paper_warm", c["run"], "go2_flat", "--seed", c["seed"]):
        print(f"arg {x}")


def differences(a, b):
    """Keys of two run_args.json that differ. Paths are compared from 'logs/' on: the same file has another front in every worktree."""
    tail = lambda v: re.sub(r"^.*?(?=logs/)", "", v) if isinstance(v, str) else v
    a, b = flatten(a), flatten(b)
    free = lambda k: k.startswith("args.t20_") or any(k == p or k.startswith(f"{p}.") for p in FREE)
    return sorted(k for k in set(a) | set(b) if not free(k) and tail(a.get(k, "<absent>")) != tail(b.get(k, "<absent>")))


def trained(a):
    out, p = Path(a.out), load(Path(a.out) / "plan.json")
    c, f = p["cousins"][a.name], out / "trained" / f"{a.name}.json"
    if f.exists():
        r = load(f)
        need(sha(r["policy"]) == r["policy_sha256"], f"{a.name}: the walker changed since its training")
        print(f"  {a.name} is trained: {r['policy_sha256'][:12]}")
        return
    runs, log = list(out.glob(f"logs/offline/go2_flat/*_{c['run']}")), out / "train" / f"{a.name}.log"
    need(len(runs) == 1 and log.is_file(), f"{a.name} is not trained yet ({len(runs)} run folders)")
    run, text = runs[0], log.read_text(errors="replace")
    need(re.findall(r"^Training completed\. Policy saved to logs/offline/go2_flat/([^/\s]+)\.$", text, re.M) == [run.name], f"{a.name}: no unique completion record")
    its = [int(i) for i in re.findall(r"Learning iteration (\d+)/\d+", text)]
    need(len(its) == UPDATES and its == list(range(its[0], its[0] + UPDATES)), f"{a.name}: {len(its)} updates, wanted {UPDATES} in a row")
    for part in ("[go2] reward contract s2: 16 terms", f"[d6] startup resets: share {p['share']!r}", "warm_start_resets= True", "; new optimizer",
                 f"[e1] uncertainty_penalty_weight = {c['penalty_weight']!r}\n", "[Start data] lazy: "):
        need(part in text, f"{a.name}: the log lacks '{part.strip()}'")
    frac = [float(x) for x in re.findall(r"Mean episode startup_reset_fraction:\s*([-+0-9.eE]+)", text)]
    share = sum(frac) / max(len(frac), 1)
    need(len(frac) >= UPDATES / 2 and abs(share - p["share"]) <= SHARE_TOL, f"{a.name}: share of reset starts {share:.3f}, wanted {p['share']:.3f} +- {SHARE_TOL} (T20)")
    r, like = load(run / "run_args.json"), TWIN[c["penalty_weight"]]
    need(r["seed"] == c["seed"] and r["git"]["dirty"] is False and r["args"].get("lazy_start_data") is True, f"{a.name}: run_args.json is not the planned training")
    d = differences(r, load(p["like"][like]))
    need(not d, f"{a.name}: the recipe differs from T20's {like} in {d[:12]}")
    policy = run / f"policy_{its[-1]}.pt"
    need(policy.is_file(), f"{a.name}: no {policy.name}")
    f.parent.mkdir(exist_ok=True)
    write(f, dict(c, name=a.name, run_dir=str(run.resolve()), policy=str(policy.resolve()), policy_sha256=sha(policy), startup_share=share, equal_to=like, commit=r["git"]["commit"]))
    print(f"  {a.name}: {sha(policy)[:12]}, recipe equal to T20's {like}, share of reset starts {share:.3f}")


def make_list(a):
    out = Path(a.out)
    W = {t: load(out / "trained" / f"{t}.json") for t in COUSINS}
    for t, w in W.items():
        need(sha(w["policy"]) == w["policy_sha256"], f"{t}: the walker changed since its training")
    rec = {n: dict(walker=t, recording_seed=s, checkpoint=W[t]["policy"], checkpoint_sha256=W[t]["policy_sha256"], penalty_weight=W[t]["penalty_weight"]) for n, (t, s) in RECORDINGS.items()}
    x, f = dict(use=USE, friction=g.FRICTION, robots=g.ROBOTS, steps=g.STEPS, walkers=rec), out / "recordings/list.json"
    if f.exists():
        need(load(f) == x, "the list changed since the first recording")
    else:
        write(f, x)
    (out / "recordings/jobs.txt").write_text("".join(f"{n} {w['recording_seed']} {w['checkpoint']}\n" for n, w in rec.items()))


def summary(a):
    d = Path(a.out) / "recordings"
    tr, h = g.check(d / a.tag, load(d / "list.json")["walkers"][a.tag])
    falls = int((tr["terminated"] & ~tr["time_out"]).sum())
    write(d / a.tag / "summary.json", dict(tag=a.tag, use=USE, trace_sha256=h, falls=falls, seconds=g.STEPS * g.ROBOTS * 0.02))
    print(f"  {a.tag}: {falls} falls in {g.STEPS * g.ROBOTS * 0.02 / 60:.0f} robot minutes, trace {h[:12]}, FOR TRAINING")


def main(argv=None):
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = pa.add_subparsers(dest="mode", required=True)
    modes = dict(plan=(plan, ("ws",)), command=(command, ("name",)), trained=(trained, ("name",)), list=(make_list, ()), summary=(summary, ("tag",)))
    for mode, (_, names) in modes.items():
        s = sub.add_parser(mode)
        for n in (*names, "out"):
            s.add_argument(f"--{n}", required=True)
    a = pa.parse_args(argv)
    try:
        modes[a.mode][0](a)
    except Exception as e:
        code = 2 if type(e).__name__ == "Refuse" else 1
        print(f"cousins: {'REFUSED' if code == 2 else 'FAIL: ' + type(e).__name__}: {e}")
        return code
    return 0


if __name__ == "__main__":
    sys.exit(main())
