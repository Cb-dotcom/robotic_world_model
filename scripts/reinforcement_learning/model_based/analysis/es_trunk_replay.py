#!/usr/bin/env python3
"""Development-only ANYmal replay: evolution strategies vs random search over trunk scales."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

import uncertainty_replay as replay


STRIDE = 5
MAX_SCALE = 0.04
FIXED_SCALE = 0.02
FIDELITY_CAP = 0.25
FALSE_ALARM_RATES = (0.0, 0.025, 0.05, 0.075, 0.10)
GENERATIONS = 3
PAIRS = 2
SIGMA = 0.0075
STEP_SIZE = 0.006


def dev_rows(trace, name, rng, survivor_segments=64):
    rows = replay.grid_rows(trace, name, trace["_sha"], ("dev",), STRIDE)
    units = replay.units(dict(rows, stride=STRIDE), "segment")
    positive = np.flatnonzero(units["pos"])
    negative = np.flatnonzero(~units["pos"])
    size = len(range(replay.LEAD_MIN, replay.LEAD_MAX + 1, STRIDE))
    positive = [j for j in positive if len(units["idx"][j]) == size]
    if len(positive) < 5 or len(np.unique(units["episode"][negative])) < 5:
        raise ValueError(f"{name}: need at least five eligible fall and five surviving dev episodes")
    negative = rng.choice(negative, min(survivor_segments, len(negative)), replace=False)
    if len(np.unique(units["episode"][negative])) < 5:
        raise ValueError(f"{name}: sampled segments cover fewer than five non-fall dev episodes")
    chosen = [*positive, *sorted(negative)]
    index = np.stack([units["idx"][j] for j in chosen])
    origins = np.column_stack((rows["t"][index.ravel()], rows["n"][index.ravel()]))
    return origins, units["pos"][chosen], units["episode"][chosen]


def low_false_alarm_detection(scores, positive):
    """Development selection on a fixed low-false-alarm curve, without test thresholds."""
    negatives = scores[~positive]
    points = []
    for target in FALSE_ALARM_RATES:
        threshold = replay.threshold_at_fa(negatives, target)
        points.append(dict(target=target, fa=float(np.mean(negatives > threshold)),
                           detection=float(np.mean(scores[positive] > threshold))))
    return points


def search(evaluate, seed):
    """Use the same evaluation count and bounds in both searches."""
    es_rng, random_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    center = np.full(2, FIXED_SCALE)
    results = dict(es=[], random=[])
    for generation in range(GENERATIONS):
        direction = es_rng.standard_normal((PAIRS, 2))
        signed = np.concatenate((direction, -direction))
        proposed = center + SIGMA * signed
        scales = MAX_SCALE - np.abs(proposed % (2 * MAX_SCALE) - MAX_SCALE)
        batch = [evaluate(x, "es", generation) for x in scales]
        results["es"].extend(batch)
        values = np.asarray([x["fitness"] for x in batch])
        ranks = (values[:, None] > values).sum(1) + 0.5 * (values[:, None] == values).sum(1)
        utility = ranks / (len(batch) - 1) - 0.5 * len(batch) / (len(batch) - 1)
        center = np.clip(center + STEP_SIZE * (utility @ signed) / len(batch), 0.0, MAX_SCALE)
    for scales in random_rng.uniform(0.0, MAX_SCALE, (GENERATIONS * PAIRS * 2, 2)):
        results["random"].append(evaluate(scales, "random", None))
    return results


def state_outputs(rollout, stats):
    state = rollout["fed"] * np.asarray(stats["state_std"]) + np.asarray(stats["state_mean"])
    return replay.tilt_deg(state[..., 6:9]), state[..., 3:6]


def deviations(tilt, angular_velocity, ref_tilt, ref_angular_velocity):
    return (np.abs(tilt - ref_tilt), np.sqrt(np.mean((angular_velocity - ref_angular_velocity)**2, axis=-1)))


def run(wm, traces, policies, output, seed):
    if output.exists():
        raise FileExistsError(output)
    if len(traces) != 2 or len({name for name, _ in traces}) != 2:
        raise ValueError("supply two distinct development sources")
    model, stats, _, data = replay.load_inputs(str(wm), traces)
    if model.ensemble_size != 5:
        raise ValueError("the pilot expects the released five-head ANYmal checkpoint")
    if len({tr["_sha"] for tr in data.values()}) != len(traces):
        raise ValueError("development sources use the same trace")
    members = tuple(range(model.ensemble_size))
    source_rng = np.random.default_rng(seed)
    sources = {}
    for name, trace in data.items():
        origins, positive, episodes = dev_rows(trace, name, source_rng)
        policy, builder, description = replay.policy_for(name, trace, stats, policies, origins=origins)
        healthy = np.repeat(~positive, len(origins) // len(positive))
        targets = replay.gather(trace["next_state"], origins, 0, replay.H).transpose(1, 0, 2)
        target_tilt = replay.tilt_deg(targets[..., 6:9])[:, None]
        target_w = targets[:, None, :, 3:6]
        recorded = replay.rollout(model, stats, trace, origins)
        base_tilt, base_w = state_outputs(recorded, stats)
        base_errors = deviations(base_tilt, base_w, target_tilt, target_w)
        source = dict(trace=trace, origins=origins, positive=positive, episodes=episodes,
                      policy=policy, builder=builder, description=description, healthy=healthy,
                      targets=(target_tilt, target_w), baseline=(base_tilt, base_w),
                      base_error=np.stack([m[..., healthy].mean(axis=(0, 2)) for m in base_errors]))
        sources[name] = source

    def evaluate(scales, arm, generation):
        branch = model if arm == "shared" else replay.perturbed_set(model, scales, members)
        out = {}
        for name, s in sources.items():
            warning = replay.rollout(branch, stats, s["trace"], s["origins"],
                                     "policy", s["policy"], s["builder"])
            scores = warning["u_sum"][:, 1:].mean(axis=(0, 1))
            max_scores = scores.reshape(len(s["positive"]), -1).max(axis=1)
            predicted = state_outputs(replay.rollout(branch, stats, s["trace"], s["origins"]), stats)
            drift = deviations(*predicted, *s["baseline"])
            errors = deviations(*predicted, *s["targets"])
            if not all(np.isfinite(a).all() for a in (*predicted, max_scores, *errors)):
                return dict(arm=arm, generation=generation, scales=scales.tolist(), eligible=False,
                            fitness=-1e30, error=f"{name}: non-finite rollout")
            healthy = s["healthy"]
            base = np.maximum(s["base_error"], 1e-8)
            path_error = np.stack([a[..., healthy].mean(axis=(0, 2)) for a in errors])
            mean_drift = np.asarray([a[:, 0, healthy].mean() for a in drift])
            curve = low_false_alarm_detection(max_scores, s["positive"])
            out[name] = dict(curve=curve, curve_mean=float(np.mean([p["detection"] for p in curve])),
                             healthy_mean_path_drift=mean_drift.tolist(), healthy_path_error=path_error.tolist(),
                             fall_path_error=[a[..., ~healthy].mean(axis=(0, 2)).tolist() for a in errors],
                             healthy_spread=float(scores[healthy].mean()),
                             worst_relative_drift=float(max(mean_drift / base[:, 0])),
                             worst_relative_error_increase=float(np.max(path_error / base - 1)))
        worst_det = min(m["curve_mean"] for m in out.values())
        worst_fidelity = max(max(m["worst_relative_drift"], m["worst_relative_error_increase"])
                             for m in out.values())
        eligible = worst_fidelity <= FIDELITY_CAP
        result = dict(arm=arm, generation=generation, scales=scales.tolist(), eligible=eligible,
                      fitness=worst_det if eligible else -worst_fidelity, worst_curve_mean=worst_det,
                      worst_fidelity=worst_fidelity, sources=out)
        print(f"{arm} {scales.round(5).tolist()}: worst detection {worst_det:.3f}, "
              f"worst fidelity change {worst_fidelity:.3f}, eligible {eligible}", flush=True)
        return result

    start = time.monotonic()
    anchors = [evaluate(np.zeros(2), "shared", None), evaluate(np.full(2, FIXED_SCALE), "fixed", None)]
    trials = search(evaluate, seed)
    best = {k: max((x for x in v if x["eligible"]),
                   key=lambda x: (x["fitness"], -x["worst_fidelity"]), default=None)
            for k, v in trials.items()}
    report = dict(
        scope="development only", model_sha256=replay.sha256(wm), seed=seed, perturbation_seeds=members,
        negative_units="equal-exposure segments; no fall observed through the label horizon, including censored episodes",
        code_sha256={p.name: replay.sha256(p) for p in (Path(__file__), Path(replay.__file__))},
        scale_order=["recurrent input weights", "recurrent hidden weights"],
        search_settings=dict(generations=GENERATIONS, pairs=PAIRS, sigma=SIGMA, step_size=STEP_SIZE,
                             max_scale=MAX_SCALE, fidelity_cap=FIDELITY_CAP, horizon=replay.H, stride=STRIDE),
        sources={k: dict(trace_sha256=s["trace"]["_sha"], policy=s["description"], origins=s["origins"].tolist(),
                         fall_units=int(s["positive"].sum()), survivor_units=int((~s["positive"]).sum()),
                         survivor_episodes=len(set(s["episodes"][~s["positive"]])),
                         shared_healthy_path_error=s["base_error"].tolist()) for k, s in sources.items()},
        controls=anchors, search=trials, best=best, search_seconds=time.monotonic() - start,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(replay._safe(report), indent=2, allow_nan=False)
    with output.open("x") as f:
        f.write(serialized + "\n")
    print(f"Development replay written to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wm", required=True, type=Path)
    parser.add_argument("--trace", required=True, action="append", metavar="NAME=PATH")
    parser.add_argument("--policy", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.wm, [item.split("=", 1) for item in args.trace], dict(item.split("=", 1) for item in args.policy),
        args.out, args.seed)


if __name__ == "__main__":
    main()
