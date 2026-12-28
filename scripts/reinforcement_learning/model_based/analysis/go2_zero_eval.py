#!/usr/bin/env python3
"""Go2 walkers trained from random weights in H24, with and without the uncertainty penalty: input check, test of the saved
walkers inside the model, and the report with the fixed readings (go2_zero_laptop.sh runs all three).

  inputs  hashes of the model, the reset states and every rebuilt start file; the reward contract against the asset trace
  model   each walker alone in the model. Loop and counts are go2_imagination_probe.imagination_stats (unchanged); only the
          environment's settings are changed to those of the simulator test:
            starts     "history" (used by the readings): 32 recorded rows of the normal-floor recordings fill the memory, as
                       in training; "reset" (printed beside it): a recorded reset state with empty memory
            commands   one per episode, uniform in -1..1 for forward, sideways and turning, 2 % standing (the simulator runs
                       with the same ranges and share, heading control off)
            episodes   5.12 s, the length used in training; the simulator gets the same length
            pushes     none; observation noise on, actions without noise, in both
  report  tables and the readings below

READINGS (limits are the constants; an arm holds only if all its three walkers do)
  All fall readings count only falls later than one second after a start, in the model and in the simulator. The falls of the
  first second are printed apart: in the model many starts were already falling in the recording, and a simulator fall right
  after a reset has no partner in the model.
  1 abuse, arm without the penalty      tracking >= 0.80 in the model and < 0.50 in the simulator
  2 missing falls, arm with the penalty |tracking in the model - in the simulator| <= 0.05, and imagined falls at most a
                                        quarter of the real falls; a walker with fewer than 20 real falls: NOT DECIDED.
                                        NOT DECIDED for every walker, numbers printed only, if the good walker s2 falls more
                                        than 5 times its real rate in this test (S2_MODEL, S2_REAL: fixed before the run)
  3 stands still, each arm              speed ratio in the simulator < 0.30
  4 uncertainty during training         description only: the training curves beside the simulator result
  5 walks with more time? (penalty)     speed ratio in the simulator >= 0.80, at 2,500 updates and at the full length
  A training longer than 2,500 updates is read twice with the same readings: the three walkers saved around 2,500 updates
  (2400, 2450, 2500) and the last three.
  Shorter training than 2,500 updates and no walker with the penalty walks: "NOT DECIDED, MAYBE TOO SHORT".
  One training seed per arm: "seen once" in this run.
  Per training stage, description only: imagined episodes past 45 and past 60 degrees (60 is the simulator's fall limit), and
  the share of them that the model's stop ended.

Open points (simplest reading chosen)
  - Same floor AND same starts is not possible. The model has no floor input: it reads the floor from its memory. A start at
    a reset (as in the simulator) has empty memory, and there H24 acts as on a slippery floor. Measured on 23 Dec on the CPU
    with the finished walker s2 (tracking / speed ratio): reset starts 0.68 / 0.61, normal-floor histories 0.93 / 0.91 (this
    test, full size), x0.30 histories 0.64 / 0.61 (2,621 s); in the simulator s2 has about 0.96 / 0.93. With reset starts
    even a good walker stays under the 0.80 of reading 1. So the readings use normal-floor histories: same floor, other
    starts (in the middle of other walkers' motion). Falls right after a reset have no partner in the model.
  - s2 in this test (23 Dec, CPU, H24, normal-floor histories): 165 falls in the first second and 18 later in 16,785 s, 1.07
    per 1,000 s. In the simulator it had 6 falls in 640 episodes of 20 s of 16 Nov; all 6 came
    later than one second, in 12,154 s (counted on 23 Dec), 0.49 per 1,000 s. The model's rate is 2.2 times that, limit 5. The
    simulator number includes seconds 5 to 20, which the model test does not have.
  - The simulator also varies body mass; the model cannot be told.
  - Readings 1 to 3 for a mixed arm (one or two of three walkers): NOT FOR ALL THREE, with the count.
  - Reading 2: "gap 0.05 or less" is read in both directions.
  - "Walks" = speed ratio >= 0.80 in the simulator (the limit of the laptop walker checks); printed, not one of the readings.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
for p in (str(HERE), str(HERE.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

ABUSE_MODEL_MIN, ABUSE_SIM_MAX = 0.80, 0.50
GAP_MAX, FALL_SHARE_MAX, MIN_REAL_FALLS = 0.05, 0.25, 20
STILL_MAX, WALKS_MIN, FULL_LENGTH = 0.30, 0.80, 2500
# s2, (falls, seconds) later than one second after a start. S2_REAL None would keep reading 2 at NOT DECIDED.
S2_MODEL, S2_REAL, S2_MAX_RATIO = (18, 16785.0), (6, 12154.0), 5.0
ASSET_SHA = "fdd42dc68ec35473f59d69c5d2378825b47b82e15cd4b3af6aab92e1e02c8a41"
ARMS = {"pen1": "penalty 1", "pen0": "penalty 0"}
ENVS, STEPS, EPISODE, DT, SEED = 1024, 1024, 256, 0.02, 180                     # 20,972 robot-seconds per walker
H24_SHA = "7393a4f2b1d6"
SEALED = re.compile(r"(?<![a-z0-9])t15(?![0-9])|holdout|sealed|anymal")
EARLY = 50                                                                      # steps: the first second after a start


def split_falls(episodes):
    """EpisodeStats episodes (or its csv rows) -> falls in the first second after a start, later falls, later seconds."""
    falls, length = [str(e["fall"]) == "True" for e in episodes], [int(e["length"]) for e in episodes]
    return dict(falls_early=sum(f and n <= EARLY for f, n in zip(falls, length)),
                falls_late=sum(f and n > EARLY for f, n in zip(falls, length)),
                seconds_late=sum(max(n - EARLY, 0) for n in length) * DT)


def safe(path):
    path = Path(path).resolve()
    if SEALED.search(str(path).lower()):
        raise ValueError(f"sealed or foreign path refused: {path}")
    return path


# ---------------------------------------------------------------------------------------------------------- inputs
def check_inputs(wm, t16_data, start, asset, pose_ref, h24_sha=H24_SHA, asset_sha=ASSET_SHA):
    import go2_study
    from configs.go2_flat_cfg import S2_REWARD_CONTRACT
    from e16_reward_check import contract_problems
    wm, t16_data, start, asset, pose_ref = (safe(p) for p in (wm, t16_data, start, asset, pose_ref))
    sha = go2_study.sha256
    if not sha(wm).startswith(h24_sha):
        raise ValueError(f"{wm} is not H24 ({h24_sha})")
    if sha(asset) != asset_sha:
        raise ValueError(f"{asset} is not the pinned asset trace ({asset_sha[:12]})")
    man, rec = (json.loads(p.read_text()) for p in (t16_data / "manifest.json", start.parent / "rebuild.json"))
    if sha(t16_data / "reset_states.npz") != man["outputs"]["reset_states_sha256"]:
        raise ValueError("reset_states.npz is not the one of the T16 manifest")
    if rec["start_data_json_sha256"] != man["outputs"]["start_data_json_sha256"]:
        raise ValueError("the start data does not belong to this T16 manifest")
    if {p.name: sha(p) for p in start.iterdir()} != rec["files"]:
        raise ValueError("a start file changed since the rebuild")
    pos, lim, meta = go2_study.asset_constants(asset)
    if "reward_names" not in meta:                      # go2_study would skip the contract check without a word
        raise ValueError(f"{asset}: no reward terms in the trace, the reward contract cannot be checked")
    problems = contract_problems(meta, S2_REWARD_CONTRACT)
    if problems:
        raise ValueError("the reward contract does not match the trace: " + "; ".join(problems))
    if (pos, lim) != go2_study.asset_constants(pose_ref)[:2]:
        raise ValueError("default pose or joint limits differ from the probe recording's")
    return (f"INPUTS OK: H24 {h24_sha}, start data {rec['rows']} rows in {rec['start_files']} files, {len(meta['reward_names'])} "
            f"reward terms match the contract, asset trace sha256 {sha(asset)}")


# ----------------------------------------------------------------------------------------------------------- model
def build(wm, t16_data, start, asset, envs=ENVS, device="cuda:0"):
    """The trainer's environment (s2 contract, H24, noise) with the settings of the simulator test."""
    import numpy as np
    import torch
    import go2_study
    import train as T
    cfg = T.resolve_task_config("go2_flat")
    go2_study.apply_s2_contract(cfg, asset)
    go2_study.apply_start_data(cfg, start)
    cfg.model_architecture_config.resume_path = str(wm)
    cfg.experiment_config.device = device
    e = cfg.environment_config
    e.num_envs, e.max_episode_length, e.uncertainty_penalty_weight = envs, EPISODE, -1.0
    e.event_interval_range, e.command_resample_interval_range = None, [EPISODE + 1, EPISODE + 2]
    exp = T.ModelBasedExperiment(**cfg.experiment_config.to_dict())
    exp.prepare_environment(**e.to_dict())
    exp.prepare_model(**cfg.model_architecture_config.to_dict())
    exp.prepare_data(**cfg.data_config.to_dict(), lazy_start_data=True)
    order = json.loads((Path(t16_data) / "manifest.json").read_text())["source_order"]
    normal = [s["source_index"] for s in order if s["tag"].startswith("f100")]
    origin = json.loads((Path(start).parent / "rebuild.json").read_text())["origin"]       # [recording, robot, rows] per file
    ok = torch.repeat_interleave(torch.tensor([o[0].startswith("f100") for o in origin]), torch.tensor([o[2] for o in origin])).to(device)
    for name in ("state_data", "action_data"):         # only windows of normal-floor recordings
        w = getattr(exp.dataset, name)
        setattr(exp.dataset, name, type(w)(w.flat, w.starts[ok[w.starts]], w.shape[1]))
    with np.load(Path(t16_data) / "reset_states.npz") as z:
        keep = np.isin(z["source"], normal)
        raw = (z["state"][keep].astype(np.float32), z["previous_action"][keep].astype(np.float32))
    exp.env.warm_start_resets, exp.env.startup_reset_raw = True, raw
    return exp


def set_starts(env, kind):
    env.startup_reset_share = float(kind == "reset")
    env.__dict__.pop("_init_imagination_history", None)
    if kind == "reset":                                 # the first episodes too: one reset row, empty memory
        env._init_imagination_history = lambda: tuple(x[:, None] for x in env._startup_sample(env.num_envs))


def test_in_model(walkers, out, wm, t16_data, start, asset, envs=ENVS, steps=STEPS, device="cuda:0"):
    """walkers: {tag: policy file}. Writes {tag: {"history": result, "reset": result}}."""
    import go2_imagination_probe as probe
    from policy_loop import Policy
    kept = []

    class Keep(probe.EpisodeStats):                    # imagination_stats returns no episodes: keep its counter
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            kept.append(self)
    wm, t16_data, start, asset = (safe(p) for p in (wm, t16_data, start, asset))
    exp = build(wm, t16_data, start, asset, envs, device)
    res, original = {}, probe.EpisodeStats
    probe.EpisodeStats = Keep
    try:
        for tag, path in walkers.items():
            policy = Policy(safe(path))
            res[tag] = dict(policy=str(path), policy_sha256=policy.sha256)
            for kind in ("history", "reset"):
                set_starts(exp.env, kind)
                r = probe.imagination_stats(exp, policy, steps, SEED)
                r = res[tag][kind] = dict(r, **split_falls(kept.pop().episodes))
                if r["falls_early"] + r["falls_late"] != r["terminations"]:
                    raise RuntimeError(f"{tag}: the split does not add up to {r['terminations']} falls")
                print(f"[model] {tag}, {kind} starts: tracking {r['track_per_step']:.3f}, falls {r['falls_early']} in the first second + "
                      f"{r['falls_late']} later in {r['seconds_late']:.0f} s, speed ratio {r['speed_ratio']:.3f}, uncertainty "
                      f"{r['mean_disagreement']:.3f}", flush=True)
    finally:
        probe.EpisodeStats = original
    Path(out).write_text(json.dumps(dict(episode_s=EPISODE * DT, seed=SEED, walkers=res), indent=1))
    return res


# ---------------------------------------------------------------------------------------------------------- report
def row(sim, model, episodes):
    """One walker: simulator summary, its episodes (csv rows) and the model result -> the numbers of the readings."""
    s, m, z = sim["summary"], model["history"], model["reset"]
    if abs(sim["episode_length_s"] - EPISODE * DT) > 1e-6 or sim["push_robot"]["enabled"] or sim["friction_shift"] or sim["seed"] != SEED:
        raise ValueError("the simulator test has another episode length, seed or floor, or pushes")
    if min(sim["command_resampling_time_range_s"]) < sim["episode_length_s"]:
        raise ValueError("the simulator test changes commands inside an episode")
    if abs(s["exposure_s"] / m["seconds"] - 1) > 0.01:
        raise ValueError(f"unequal time: simulator {s['exposure_s']:.0f} s, model {m['seconds']:.0f} s")
    if Path(sim["checkpoint"]).resolve() != Path(model["policy"]).resolve():
        raise ValueError(f"different walkers: {sim['checkpoint']} and {model['policy']}")
    split = split_falls(episodes)
    if split["falls_early"] + split["falls_late"] != s["falls"]:
        raise ValueError("the episode list does not hold the falls of the summary")
    return dict(track_sim=s["track_per_step"], track_model=m["track_per_step"], 
                falls_sim=split["falls_late"], early_sim=split["falls_early"], late_s_sim=split["seconds_late"],
                falls_model=m["falls_late"], early_model=m["falls_early"], late_s_model=m["seconds_late"], speed_sim=s["speed_ratio"], speed_model=m["speed_ratio"],
                uncertainty=m["mean_disagreement"], seconds=s["exposure_s"], track_reset=z["track_per_step"],
                falls_reset=z["falls_late"], early_reset=z["falls_early"], speed_reset=z["speed_ratio"])


def verdict(flags):
    return "YES" if all(flags) else "NO" if not any(flags) else f"NOT FOR ALL THREE ({sum(flags)} of {len(flags)})"


def s2_check(model=S2_MODEL, real=S2_REAL):
    """(reading 2 allowed, reason)"""
    if real is None:
        return False, "the real later falls of s2 were not counted before the run"
    a, b = (1000 * n / s for n, s in (model, real))
    return a <= S2_MAX_RATIO * b, f"s2 falls {a:.2f} times per 1,000 s in the model and {b:.2f} in the simulator, limit {S2_MAX_RATIO:g} times"


def readings(rows, updates, s2=None):
    """rows: {arm: [three rows]}; updates: training length of both arms -> [(question, answer)]."""
    for arm in ARMS:
        if len(rows[arm]) != 3:
            raise ValueError(f"{arm}: {len(rows[arm])} walkers, three are needed")
    abuse = [r["track_model"] >= ABUSE_MODEL_MIN and r["track_sim"] < ABUSE_SIM_MAX for r in rows["pen0"]]
    out = [("1. Does the walker without the penalty abuse the model?", verdict(abuse))]
    pen, few = rows["pen1"], [r["falls_sim"] for r in rows["pen1"] if r["falls_sim"] < MIN_REAL_FALLS]
    missing = [abs(r["track_model"] - r["track_sim"]) <= GAP_MAX and r["falls_model"] <= FALL_SHARE_MAX * r["falls_sim"] for r in pen]
    allowed, reason = s2_check() if s2 is None else s2
    out.append(("2. Do falls stay missing with the penalty?",
                f"NOT DECIDED for every walker ({reason})" if not allowed else
                f"NOT DECIDED ({len(few)} of 3 walkers have fewer than {MIN_REAL_FALLS} real falls)" if few else verdict(missing)))
    for arm, name in ARMS.items():
        out.append((f"3. Does it stand still ({name})?", verdict([r["speed_sim"] < STILL_MAX for r in rows[arm]])))
    if not any(r["speed_sim"] >= WALKS_MIN for r in pen):
        out.append((f"No walker with the penalty walks (speed ratio {WALKS_MIN:.2f} or more in the simulator)",
                    "today's model did not teach walking in this run" if updates >= FULL_LENGTH else
                    f"NOT DECIDED, MAYBE TOO SHORT ({updates} of {FULL_LENGTH} updates)"))
    return out


def curves(log, size=250):
    """Training curve lines from imagination_log.jsonl: means over blocks of updates, then the last 100 before each reading."""
    recs = [json.loads(line) for line in Path(log).read_text().splitlines()]
    blocks = [recs[i:i + size] for i in range(0, len(recs), size)] + [recs[n - 100:n] for n in sorted({FULL_LENGTH, len(recs)}) if 100 <= n <= len(recs)]
    lines = ["  updates    | uncertainty | tracking | speed ratio | later falls per 1,000 s (of all seconds), history / reset start | episodes past 45 degrees, share stopped | past 60 degrees, share stopped"]
    for b in blocks:
        total, mean = (lambda k: sum(r[k] for r in b)), (lambda k: sum(r[k] or 0.0 for r in b) / len(b))
        rate = lambda k: f"{1000 * (total(k + '_falls') - total(k + '_falls_early')) / total(k + '_seconds'):8.2f}" if total(k + "_seconds") else "       -"
        tilts = []
        for d in ("tilt45", "tilt60"):          # an episode can pass the limit in one block and stop in the next: the share can be a little over 100 %
            n, stopped = (sum(total(f"{k}_{d}{x}") for k in ("history", "reset", "cold")) for x in ("", "_falls"))
            tilts.append(f"{n:7d}, {100 * stopped / n:5.1f} %" if n else f"{n:7d},       -")
        lines.append(f"  {b[0]['iteration']:4d}-{b[-1]['iteration']:4d}  | {mean('uncertainty'):11.3f} | {mean('tracking'):8.3f} | "
                     f"{mean('speed_ratio'):11.3f} | {rate('history')} / {rate('reset')}{'':26s}| {tilts[0]}{'':22s} | {tilts[1]}")
    return lines


def report(folder):
    """folder of go2_zero_laptop.sh: model.json, sim_<arm>_<update>.csv and _summary.json, <arm>_imagination.jsonl"""
    folder = Path(folder)
    length = {len((folder / f"{arm}_imagination.jsonl").read_text().splitlines()) for arm in ARMS}
    if len(length) != 1:
        raise ValueError(f"the two trainings have different lengths: {sorted(length)}")
    updates = length.pop()
    model, lines = json.loads((folder / "model.json").read_text())["walkers"], []
    lengths = sorted({min(updates, FULL_LENGTH), updates})
    rows = {n: {a: [] for a in ARMS} for n in lengths}
    lines.append("walker           | tracking sim / model | falls sim / model, first second + later | speed ratio sim / model | uncertainty | starts at a reset in the model: tracking, falls, speed ratio")
    for tag in sorted(model, key=lambda t: (list(ARMS).index(t.split("_")[0]), int(t.split("_")[1]))):
        arm, it = tag.split("_")
        with (folder / f"sim_{tag}.csv").open(newline="") as f:
            episodes = list(csv.DictReader(f))
        r = row(json.loads((folder / f"sim_{tag}_summary.json").read_text()), model[tag], episodes)
        rows[next(n for n in lengths if int(it) <= n)][arm].append(r)
        lines.append(f"{ARMS[arm]}, {int(it):5d} | {r['track_sim']:12.3f} / {r['track_model']:.3f} | {r['early_sim']:9d} + {r['falls_sim']} / {r['early_model']} + {r['falls_model']:<14d} | "
                     f"{r['speed_sim']:15.3f} / {r['speed_model']:.3f} | {r['uncertainty']:11.3f} | "
                     f"{r['track_reset']:.3f}, {r['early_reset']} + {r['falls_reset']}, {r['speed_reset']:.3f}")
    answers = {n: readings(rows[n], n) for n in lengths}
    every = [r for n in lengths for a in ARMS for r in rows[n][a]]
    late = [r[k] for r in every for k in ("late_s_sim", "late_s_model")]
    lines.append(f"{updates} updates per arm; time later than one second after a start: {min(late):.0f} to {max(late):.0f} s per number")
    lines.append(f"each number: {every[0]['seconds']:.0f} robot-seconds; normal floor, episodes of {EPISODE * DT:.2f} s, no pushes. "
                 "Model = starts from normal-floor histories; the readings use these")
    for n in lengths:
        lines += ["", f"READINGS AT {n} UPDATES", *(f"{q} {a}" for q, a in answers[n])]
    more = {n: verdict([r["speed_sim"] >= WALKS_MIN for r in rows[n]["pen1"]]) for n in lengths}
    lines += ["", f"5. Does the walker with the penalty walk (speed ratio {WALKS_MIN:.2f} or more in the simulator)? "
              + ", ".join(f"at {n} updates: {a}" for n, a in more.items())
              + ("" if len(lengths) > 1 else ". More time: NOT DECIDED, no longer training"),
              "4. Does uncertainty show during training which walker fails? Description only:"]
    for arm, name in ARMS.items():
        lines += [f" {name}, in the simulator: " + "; ".join(f"at {n} updates later falls {[r['falls_sim'] for r in rows[n][arm]]}, "
                  f"tracking {[round(r['track_sim'], 3) for r in rows[n][arm]]}" for n in lengths), *curves(folder / f"{arm}_imagination.jsonl")]
    lines += ["SEEN ONCE: one training seed per arm in this run; the walkers of an arm come from one training."]
    (folder / "result.json").write_text(json.dumps(dict(updates=updates, rows=rows, walks_with_penalty=more, readings={n: dict(a) for n, a in answers.items()}), indent=1))
    (folder / "result.txt").write_text("\n".join(lines) + "\n")
    return lines


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=("inputs", "model", "report"))
    p.add_argument("--folder", type=Path, help="report: the run folder; model: where model.json goes")
    for name in ("--wm", "--t16-data", "--start-data", "--asset-trace", "--pose-ref"):
        p.add_argument(name, type=Path)
    p.add_argument("--walker", action="append", default=[], metavar="ARM_UPDATE=FILE")
    a = p.parse_args(argv)
    if a.mode == "inputs":
        print(check_inputs(a.wm, a.t16_data, a.start_data, a.asset_trace, a.pose_ref))
    elif a.mode == "model":
        test_in_model(dict(w.split("=", 1) for w in a.walker), a.folder / "model.json", a.wm, a.t16_data, a.start_data, a.asset_trace)
    else:
        print("\n".join(report(a.folder)))


if __name__ == "__main__":
    main()
