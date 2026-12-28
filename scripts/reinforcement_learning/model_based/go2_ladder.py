#!/usr/bin/env python3
"""START's ladder (orders 17.51 F, RULE-ladder.md): what does START have to give, nothing, ordinary walking, near-falls or falls? CPU only.

arm  model                                         old / calm / near-falls / falls, shares of the standard draws
h    H24 itself                                    -
c    lc, three new fits                            90 / 10 / 0 / 0
n    ln, three new fits                            85 / 10 / 5 / 0
f    w6a, the fits of W6                           80 / 10 / 5 / 5
All from W6's pool w6a: the same old files, the same calm episodes, the same near-falls. Fit seeds 7621 to 7623.
The stop layers of all four arms are made from lc's pool: no fall of START is in it (orders 17.55).

  pools  --w6 POOLS --out NEW            the pools of lc and ln, as links into W6's
  check  --out POOLS                     also run by step_c_fits.sh before every fit
  shares --fit DIR                       the draws of one fit are the planned ones
  plan   --start PT --fits DIR --w6-fits DIR --stops DIR --t16-data DIR --start-data DIR --asset NPZ --pose-ref NPZ --out DIR   list.json: the trainings of nine pairs, before the first one; 7 to 9 only if the first training takes under 20 minutes
  jobs   --out DIR --pair K              name, run, training seed, model of the pair's four trainings
  same   --out DIR --pair K              the four trainings of a pair differ only in the model
  models --out DIR --norm NPZ --new JSON kept and calm tips of every model on START's new recordings (printed, no vote)
Exit: 0 done, 1 a rule failed or an error.
"""
import argparse
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "analysis")]
import go2_own_data_pool as P  # noqa: E402
import go2_practice as gp  # noqa: E402
import go2_w6 as w6  # noqa: E402
need, sha, load = P.need, P.sha256, gp.load

SHARES = {"lc": (0.90, 0.10, 0.0), "ln": (0.85, 0.10, 0.05)}
ARMS, FITS, PAIRS = ("h", "c", "n", "f"), (7621, 7622, 7623), range(1, 10)
W6A = {7621: "0b88607b3bf7", 7622: "ffea12533596", 7623: "40daa9b93b66"}
FILES = ("segments/manifest.csv", "startup.json", "new.json", "manifest.json")
fit_of, ppo_of = (lambda k: FITS[(k - 1) % 3]), (lambda k: 7630 + k)              # pair k; every three pairs hold every model once


def planned(base):
    """{arm: new.json} from W6's family."""
    fell, new = set(load(base / "family.json")["falls"]["w6a"]), load(base / "w6a/new.json")
    need(fell <= set(new["tilted"]) and len(fell) >= w6.MIN_N, "W6's list of falls does not fit its pool")
    near = [n for n in new["tilted"] if n not in fell]
    need(near and new["calm"], "no near-falls or no calm episodes")
    return {"lc": dict(calm=new["calm"], tilted=[]), "ln": dict(calm=new["calm"], tilted=near)}


def pools(a):
    base, out = Path(a.w6).resolve(), Path(a.out)
    need(not out.exists(), f"{out} exists")
    need(w6.main(["check", "--out", str(base)]) == 0, "W6's pools are not as they were made")
    rows, src = w6.read(base / "w6a"), base / "w6a"
    for arm, new in planned(base).items():
        d, gone = out / arm, set(load(src / "new.json")["tilted"]) - set(new["tilted"])
        keep = [r for r in rows if r[0] not in gone]
        (d / "segments").mkdir(parents=True)
        for n, *_ in keep:
            (d / "segments" / f"{n}.csv").symlink_to((src / "segments" / f"{n}.csv").resolve())
        (d / "segments/manifest.csv").write_text("\n".join(["name,steps,rows,num_envs", *(",".join(r) for r in keep)]) + "\n")
        (d / "startup.json").write_bytes((src / "startup.json").read_bytes())
        (d / "new.json").write_text(json.dumps(new))
        m = load(src / "manifest.json")
        used = {r[0].split("_env")[0] for r in keep}
        (d / "manifest.json").write_text(json.dumps(dict(m, sources={k: v for k, v in m["sources"].items() if not k.startswith("STARTs") or k in used}, split_check="go2_ladder.py check"), indent=1))
    (out / "ladder.json").write_text(json.dumps(dict(w6=str(base), w6_family_sha256=sha(base / "family.json"), files={f"{x}/{f}": sha(out / x / f) for x in SHARES for f in FILES}), indent=1))
    return check(a)


def check(a):
    out = Path(a.out)
    p = load(out / "ladder.json")
    base = Path(p["w6"])
    need(sha(base / "family.json") == p["w6_family_sha256"], "W6's family changed")
    need({f"{x}/{f}": sha(out / x / f) for x in SHARES for f in FILES} == p["files"], "a file of the pools changed")
    whole, fam = w6.read(base / "w6a"), load(base / "family.json")
    for arm, new in planned(base).items():
        d, gone = out / arm, set(load(base / "w6a/new.json")["tilted"]) - set(new["tilted"])
        rows = w6.read(d)
        need(load(d / "new.json") == new and rows == [r for r in whole if r[0] not in gone], f"{arm}: other episodes than planned")
        files = {f.stem: f.resolve() for f in (d / "segments").glob("*.csv") if f.name != "manifest.csv"}
        need(files == {r[0]: (base / "w6a/segments" / f"{r[0]}.csv").resolve() for r in rows}, f"{arm}: other files than W6's")
        need(not {s.get("checkpoint_sha256") for s in load(d / "manifest.json")["sources"].values()} & set(fam["sisters"]), f"{arm}: a sister is in the pool")
        print(f"{arm}: {len(new['calm'])} calm episodes, {len(new['tilted'])} near-falls, 0 new falls, {len(rows) - len(new['calm']) - len(new['tilted'])} old files")
    print(f"LADDER POOLS OK: {len(fam['falls']['w6a'])} falls taken out of w6a; ladder {sha(out / 'ladder.json')[:12]}")


def shares(a):
    p, arm = load(Path(a.fit) / "wm.pt.pilot.json"), Path(a.fit).name.split("_s")[0]
    n = [sum(v[k] for v in p["new_draws"].values()) for k in range(4)]
    got = [x / sum(n) for x in n]
    need(tuple(p["new_shares"]) == SHARES[arm] and p["new_falls"] is None, f"{arm}: planned with {p['new_shares']}")
    need(n[3] == 0 and all(abs(x - y) <= 0.005 for x, y in zip(got, SHARES[arm])), f"{arm}: drew {got}")
    print(f"DRAWS OK {Path(a.fit).name}: old {got[0]:.4f}, calm {got[1]:.4f}, near-falls {got[2]:.4f}; all fall windows {p['fall_share_expected']:.4f}")


def inputs(h24, t16, start, asset, pose_ref):
    """as go2_zero_eval.check_inputs, but for the original start data (the laptop has a rebuilt copy with a record of its own)"""
    import go2_study
    from configs.go2_flat_cfg import S2_REWARD_CONTRACT
    from e16_reward_check import contract_problems
    man = load(t16 / "manifest.json")["outputs"]
    need(sha(h24).startswith(gp.H24_SHA) and sha(asset).startswith("fdd42dc68ec3"), "not H24 or not the pinned asset trace")
    need(sha(t16 / "reset_states.npz") == man["reset_states_sha256"] and sha(start / "start_data.json") == man["start_data_json_sha256"], "the start data are not those of the T16 manifest")
    need(len(list(start.glob("state_action_data_*.csv"))) == 768, "768 start files expected")
    pos, lim, meta = go2_study.asset_constants(asset)
    need("reward_names" in meta and not contract_problems(meta, S2_REWARD_CONTRACT), "the reward contract does not match the trace")
    need((pos, lim) == go2_study.asset_constants(pose_ref)[:2], "another default pose or other joint limits than in the probe recording")


def plan(a):
    P2 = Path(a.t16_data).parents[2]
    h24, out = P2 / "t16_horizon_1205_1533/h24/wm.pt", Path(a.out)
    inputs(h24, Path(a.t16_data), Path(a.start_data), a.asset, a.pose_ref)
    need(sha(a.start).startswith(gp.START_SHA), f"{a.start} is not START")
    need(load(Path(a.t16_data) / "manifest.json")["startup_reset_share"] == gp.SHARE, "another share of reset starts")
    model = {"h": lambda s: Path(a.stops) / "h24/stop/wm_stop.pt", "c": lambda s: Path(a.fits) / f"lc_s{s}/stop/wm_stop.pt", "n": lambda s: Path(a.fits) / f"ln_s{s}/stop/wm_stop.pt",
             "f": lambda s: Path(a.stops) / f"w6a_s{s}/stop/wm_stop.pt"}
    for s in FITS:                                                   # F is W6's model with a new stop layer
        w = Path(a.w6_fits) / f"w6a_s{s}"
        need(sha(w / "stop/wm_stop.pt").startswith(W6A[s]) and {load(d / "option1.json")["wm_sha256"] for d in (w / "stop", model["f"](s).parent)} == {sha(w / "wm.pt")}, f"w6a {s} is not W6's model")
    trainings = []
    for k in PAIRS:
        for arm in ARMS[k % 4:] + ARMS[:k % 4]:                     # another arm first in every pair
            m = model[arm](fit_of(k)).resolve()
            need((m.parent / "reload_ok").is_file(), f"{m} is not checked")
            trainings.append(dict(name=f"{arm}_p{k}", arm=arm, pair=k, fit_seed=None if arm == "h" else fit_of(k), ppo_seed=ppo_of(k), run=ppo_of(k) * 10 + ARMS.index(arm) + 1, model=str(m), model_sha256=sha(m)))
    new = json.dumps(dict(start=str(Path(a.start).resolve()), start_sha256=sha(a.start), h24_sha256=sha(h24), updates=gp.UPDATES, startup_share=gp.SHARE, trainings=trainings,
                          tool_sha256=[sha(__file__), sha(gp.__file__)]), indent=1)
    f = out / "list.json"
    need(not f.exists() or f.read_text() == new, f"{f} holds another plan")
    f.write_text(new)
    print(f"PLAN OK {sha(f)[:12]}: {len(trainings)} trainings")


def jobs(a):
    for t in load(Path(a.out) / "list.json")["trainings"]:
        if t["pair"] == int(a.pair):
            print(t["name"], t["run"], t["ppo_seed"], t["model"])


def same(a):
    W = [w for w in gp.walkers(a.out).values() if w["pair"] == int(a.pair)]
    need(sorted(w["arm"] for w in W) == sorted(ARMS), f"pair {a.pair}: {[w['name'] for w in W]}")
    only = {"created_utc", "run_num", "args.run_num", "resolved_config.model_architecture_config.resume_path", "world_model_checkpoint.path", "world_model_checkpoint.sha256"}
    X = [gp.flat(load(Path(w["run_dir"]) / "run_args.json")) for w in W]
    bad = sorted({k for x in X for k in set(x) | set(X[0]) if k not in only and x.get(k, "-") != X[0].get(k, "-")})
    need(not bad, f"pair {a.pair}: the trainings also differ in {bad[:5]}")
    print(f"PAIR {a.pair} OK: the four trainings differ only in the model")


def models(a):
    """kept (go2_own_data_read.py) on START's falls and calm tips (go2_fixed_checks.py), both on the recordings of START with the usual commands on x0.30 made for this test"""
    import numpy as np
    import torch
    import go2_fixed_checks as fc
    import go2_g0_replay as rp
    import go2_own_data_read as R
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))
    out, new = Path(a.out), Path(a.new)
    need(not new.exists(), f"{new} exists")
    d, S, A = R.Set(), [], []
    found = sorted((out / "start").glob("START_usual_x0.30_s*/trace.npz"))
    need(len(found) == 2, f"{len(found)} recordings of START, 2 expected")
    for f in found:
        d.add(R.up.episodes(str(f)), f.parent.name, ("fall",))
        with np.load(f, allow_pickle=False) as z:
            x = fc.calm_moments({k: z[k] for k in ("state", "action", "done")})
        S.append(x[0]), A.append(x[1])
    d, S, A = d.pack(), np.concatenate(S), np.concatenate(A)
    paths = {("h" if t["arm"] == "h" else f"{t['arm']}_s{t['fit_seed']}"): t["model"] for t in load(out / "list.json")["trainings"]}
    n = len(d["fall"]["S"]) if "fall" in d else 0
    print(f"START, new recordings: kept on {n} falls [95 %, whole episodes] | tips over 45 degrees from {len(S)} calm moments, recorded actions, 50 steps (real: none)\nNo vote. Nobody calls an arm repaired on kept alone")
    res = {}
    for name in sorted(paths):
        sd, hist, norm, _ = rp.load_model(paths[name], a.norm, "cpu")
        need(hist == R.H, f"{name}: history {hist}")
        k = R.score(sd, norm, d)["kept"] if n else [float("nan")] * 3
        res[name] = dict(kept=float(k[0]), ci95=[float(x) for x in np.nanpercentile(k[1:], [2.5, 97.5])], calm_tips=float((fc.replay(sd, norm, S, A) > 45).mean()), sha256=sha(paths[name]))
        print("{} | {:.2f} [{:.2f}, {:.2f}] | {:.1f} %".format(name, res[name]["kept"], *res[name]["ci95"], 100 * res[name]["calm_tips"]))
    new.write_text(json.dumps(dict(falls=n, calm_moments=len(S), models=res), indent=1))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    modes = dict(pools=(pools, ("w6", "out")), check=(check, ("out",)), shares=(shares, ("fit",)), jobs=(jobs, ("out", "pair")), same=(same, ("out", "pair")), models=(models, ("out", "norm", "new")),
                 plan=(plan, ("start", "fits", "w6-fits", "stops", "t16-data", "start-data", "asset", "pose-ref", "out")))
    for mode, (_, names) in modes.items():
        s = sub.add_parser(mode)
        for n in names:
            s.add_argument(f"--{n}", required=True)
    a = p.parse_args(argv)
    try:
        modes[a.mode][0](a)
        return 0
    except (ValueError, OSError, KeyError) as e:
        print(f"LADDER STOP: {type(e).__name__}: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
