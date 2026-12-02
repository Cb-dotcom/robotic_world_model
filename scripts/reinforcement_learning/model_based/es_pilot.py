#!/usr/bin/env python3
"""T10 (#10) pilot: evolution strategies (ES) versus PPO on ANYmal, final action layer only, in one frozen world model.

Both arms start from the same working PPO actor (config `start_run` / `start_checkpoint`, default run 1701 = B1,
lambda 1, ETH model) and change ONLY the actor's final Linear layer (12 x 128 + 12 = 1548 numbers). Every other
actor parameter and the action std stay bit-identical (checked on every saved checkpoint in `select`).
  ppo  the existing loop (policy_training.PolicyTraining, rsl_rl PPO, the start run's recipe from run_args.json);
       other actor layers and the std are frozen (requires_grad False); the critic trains (config ppo.train_critic).
  es   antithetic Gaussian perturbations of the layer (pairs, sigma fixed), centered-rank fitness, plain step
       theta += lr * g, g = sum_i (u+_i - u-_i) eps_i / (2 n sigma). Each generation runs the same imagination as
       one PPO iteration (num_envs x num_steps_per_env, same env, same continuing episodes and resets); member m
       acts on a seeded random 1/(2n) share of the envs with deterministic actions; fitness = mean summed reward.
Matched: imagination (rebuilt from the start run's run_args.json by c10_optimism_gap.build_experiment: same WM,
reward terms, lambda 1 penalty, termination rule, start-data sampling), imagination start windows (the first
1 - heldout_fraction of the dataset windows; the rest, after a gap of one window length, are held out for
selection), seed, and the model-interaction budget: imagined env-steps are counted by a wrapper on
env.imagination_step; both arms run budget / (num_envs x steps) iterations and stop at exactly the same count.
Checkpoints: policy_<it>.pt at it % save_interval == 0 and the last iteration (same rule for both arms, so the
same budget at each name), in the evaluator's format (model_state_dict of the whole ActorCritic).

Phases (robotic_world_model root; CPU or GPU):
  train    --arm ppo|es --out DIR           fine-tune; DIR/<arm>/policy_*.pt, DIR/<arm>/train.json (budget, wall)
  select   --out DIR                        held-out imagination score of the start walker and of every checkpoint
                                            (deterministic actions, fixed seed); frozen rule (config `selection`):
                                            max mean imagined return, earliest on ties; imagination numbers only.
                                            Writes selection.json and selected_{start,ppo,es}.txt (physics inputs).
  perturb  --out DIR                        diagnostic actors: final layer + scale x sigma x N(0, 1), seeded
  diagnose --out DIR --traces TDIR          development episodes (physics seed 44, recorder traces TDIR/<name>.npz):
                                            per actor, held-out imagined return / disagreement vs physics falls;
                                            per aligned start (c0_battery windows), closed-loop imagined disagreement
                                            and imagined fall vs the physics outcome ("confidently wrong" = physics
                                            fall, imagined path does not fall, disagreement below the non-fall
                                            median); state prediction error with the recorded actions from the
                                            same starts. Fresh evaluation seeds 42 / 43 are kept for `score`.
  score    --out DIR --eval EDIR             falls (pooled k over 12,800 s, exact CI), track_per_step, speed_ratio
                                            of start / ppo / es from eval_episode_stats.py cells, with the policy
                                            change and wall-clock. Descriptive (no pass rule is frozen yet).
No trunk perturbation search here (#10: a separate experiment).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

MB = Path(__file__).resolve().parent
for _p in (str(MB), str(MB / "analysis")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

CONFIG = MB / "configs" / "t10_es_pilot.json"
SCORE_KEYS = {"checkpoint", "sha256", "iteration", "env_steps", "imagined_return", "reward_per_step", "disagreement",
              "imagined_terminations_per_1000s", "envs", "steps", "seed", "final_layer_l2",
              "other_actor_params_identical", "critic_changed", "per_env_return"}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_config(path=CONFIG):
    return json.loads(Path(path).read_text()), sha256(path)


# ---------------------------------------------------------------- pure parts (tested)
def centered_ranks(x):
    r = torch.empty_like(x)
    r[x.argsort()] = torch.arange(len(x), dtype=x.dtype, device=x.device)
    return r / (len(x) - 1) - 0.5


def es_gradient(f_plus, f_minus, eps, sigma, rank=True):
    """Antithetic ES estimate of the gradient of E[F(theta + sigma eps)]; eps [n, d] ~ N(0, I)."""
    f = torch.cat([f_plus, f_minus])
    if rank:
        f = centered_ranks(f)
    n = len(f_plus)
    return ((f[:n] - f[n:]) @ eps) / (2 * n * sigma)


class Budget:
    """Counts imagined env-steps through env.imagination_step; a step past the total is an error, not a stop."""

    def __init__(self, total):
        self.total, self.used = int(total), 0

    def wrap(self, env):
        step = env.imagination_step

        def counted(*args, **kwargs):
            if self.used + env.num_envs > self.total:
                raise RuntimeError(f"budget exceeded: {self.used} + {env.num_envs} > {self.total}")
            self.used += env.num_envs
            return step(*args, **kwargs)

        env.imagination_step = counted
        return self


def final_keys(state_dict):
    i = max(int(k.split(".")[1]) for k in state_dict if k.startswith("actor.") and k.endswith(".weight"))
    return f"actor.{i}.weight", f"actor.{i}.bias"


def param_report(sd, start_sd):
    """Final-layer L2 change from the start; every other actor parameter and the std must be bit-identical."""
    fk = final_keys(start_sd)
    l2 = float(torch.sqrt(sum(((sd[k].float().cpu() - start_sd[k].float().cpu()) ** 2).sum() for k in fk)))
    others = [k for k in start_sd if k not in fk and not k.startswith("critic")]
    same = all(torch.equal(sd[k].cpu(), start_sd[k].cpu()) for k in others)
    critic = any(not torch.equal(sd[k].cpu(), start_sd[k].cpu()) for k in start_sd if k.startswith("critic"))
    return dict(final_layer_l2=l2, other_actor_params_identical=bool(same), critic_changed=bool(critic))


def freeze_all_but_final(actor_critic, train_critic=True, train_std=False):
    fk = set(final_keys(actor_critic.state_dict()))
    names = []
    for name, p in actor_critic.named_parameters():
        p.requires_grad = name in fk or (train_critic and name.startswith("critic")) or (train_std and name == "std")
        if p.requires_grad:
            names.append(name)
    return names


def select_checkpoint(rows, rule, start=None):
    """The frozen rule. Reads imagination scores only (any other key is refused)."""
    if (rule.get("rule"), rule.get("tie")) not in {("max_imagined_return", "earliest"),
                                                   ("max_imagined_return_above_start", "earliest")}:
        raise ValueError(f"unknown selection rule {rule}")
    for r in rows:
        extra = set(r) - SCORE_KEYS
        if extra:
            raise ValueError(f"selection reads imagination scores only; unexpected keys {sorted(extra)}")
        if not r["other_actor_params_identical"]:
            raise ValueError(f"{r['checkpoint']}: a parameter other than the final layer changed")
    if rule["rule"] == "max_imagined_return_above_start":
        # the start walker stays chosen unless a checkpoint beats it by margin_se paired standard errors (same starts)
        s0 = np.asarray(start["per_env_return"])
        def beats(r):
            d = np.asarray(r["per_env_return"]) - s0
            return d.mean() > rule["margin_se"] * d.std(ddof=1) / np.sqrt(len(d))
        rows = [r for r in rows if beats(r)]
        if not rows:
            return start
    best = max(r["imagined_return"] for r in rows)
    return min((r for r in rows if r["imagined_return"] == best), key=lambda r: r["iteration"])


# ---------------------------------------------------------------- imagination
def split_dataset(env, part, fraction):
    """Training windows [0, cut) or held-out windows [cut + window length, end) of the start data."""
    ds = env.dataset
    w, gap = len(ds), ds.history_horizon + ds.forecast_horizon
    cut = int(round(w * (1.0 - fraction)))
    sl = slice(0, cut) if part == "train" else slice(cut + gap, w)
    new = copy.copy(ds)
    for k in ("state_data", "action_data", "extension_data", "contact_data", "termination_data"):
        setattr(new, k, getattr(ds, k)[sl])
    if len(new) == 0:
        raise ValueError(f"{part} start windows are empty ({w} windows, fraction {fraction})")
    env.set_dataset(new)
    env.set_init_dataset(new, env.init_data_ratio)
    return dict(part=part, windows=len(new), of=w, first=sl.start, stop=sl.stop)


def load_actor(actor_critic, path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    actor_critic.load_state_dict(ck["model_state_dict"])
    return ck


def build(conf, part, num_envs, device, start_run=None):
    """The start run's imagination (exact config rebuild) with the start walker loaded; returns (exp, record, info)."""
    import wandb
    from c10_optimism_gap import build_experiment
    from run_provenance import seed_everything
    if wandb.run is None:
        wandb.init(mode="disabled")
    run = Path(start_run or conf["start_run"])
    ck = run / conf["start_checkpoint"]
    sha = sha256(ck)
    if start_run is None and not sha.startswith(conf["start_sha256_prefix"]):
        raise SystemExit(f"start walker {ck} sha256 {sha[:16]} != {conf['start_sha256_prefix']}")
    seed_everything(conf["seed"])
    exp, record, notes = build_experiment(run, num_envs, device=device)
    split = split_dataset(exp.env, part, conf["heldout_fraction"])
    load_actor(exp.actor_critic, ck, device)
    sd = exp.actor_critic.state_dict()
    scale = dict(start_final_layer_norm=float(torch.sqrt(sum((sd[k].float() ** 2).sum() for k in final_keys(sd)))),
                 start_action_std_mean=float(sd["std"].mean()) if "std" in sd else None)
    return exp, record, dict(notes, start_checkpoint=str(ck), start_sha256=sha, split=split, device=device, **scale)


def _obs_loop(env):
    return env.system_dynamics.architecture_config["type"] in ("rnn", "rssm")


@torch.no_grad()
def imagine_score(exp, steps, seed):
    """Deterministic actions in the held-out imagination, same starts for every actor (seeded)."""
    from run_provenance import seed_everything
    seed_everything(seed)
    env, ac = exp.env, exp.actor_critic
    ac.eval()
    sh, ah = env.prepare_imagination()
    ret = torch.zeros(env.num_envs, device=exp.device)
    dis, term = 0.0, 0
    for _ in range(steps):
        if _obs_loop(env) and env.common_step_counter > 0:
            sh, ah = sh[:, -1:], ah[:, -1:]
        actions = ac.act_inference(env.get_imagination_observation(sh, ah))
        _, r, dones, extras, sh, ah, u = env.imagination_step(actions, sh, ah)
        ret += r
        dis += float(u.mean())
        term += int((dones.bool() & ~extras["time_outs"].bool()).sum())
    seconds = env.num_envs * steps * env._step_dt
    return dict(imagined_return=float(ret.mean()), per_env_return=ret.cpu().tolist(), reward_per_step=float(ret.mean()) / steps, disagreement=dis / steps,
                imagined_terminations_per_1000s=1000.0 * term / seconds, envs=env.num_envs, steps=steps, seed=seed)


def run_ppo(exp, record, conf, out, iterations, steps, save_interval):
    from policy_training import PolicyTraining
    names = freeze_all_but_final(exp.actor_critic, conf["ppo"]["train_critic"], conf["ppo"]["train_std"])
    exp.prepare_algorithm(**record["resolved_config"]["policy_algorithm_config"])
    trainer = PolicyTraining(str(out), env=exp.env, alg=exp.alg, device=exp.device, num_steps_per_env=steps,
                             save_interval=save_interval, max_iterations=iterations)
    trainer.learn()
    return dict(trainable=names)


@torch.no_grad()
def run_es(exp, conf, out, iterations, steps, save_interval):
    env, ac = exp.env, exp.actor_critic
    es = conf["es"]
    n, sigma, lr = int(es["pairs"]), float(es["sigma"]), float(es["lr"])
    pop, N = 2 * n, env.num_envs
    if N % pop:
        raise ValueError(f"num_envs {N} is not a multiple of the population {pop}")
    wk, bk = final_keys(ac.state_dict())
    lin = ac.actor[int(wk.split(".")[1])]
    if lin is not list(ac.actor)[-1]:
        raise ValueError("the final Linear layer is not the actor's last module")
    out_dim, in_dim = lin.weight.shape
    theta = torch.cat([lin.weight.flatten(), lin.bias]).clone()
    gen = torch.Generator().manual_seed(conf["seed"])          # ES noise stream, separate from the imagination RNG
    trunk = list(ac.actor)[:-1]
    sh, ah = env.prepare_imagination()
    log = []
    for it in range(iterations):
        t0 = time.time()
        eps = torch.randn(n, theta.numel(), generator=gen).to(theta.device)
        members = torch.cat([theta + sigma * eps, theta - sigma * eps])
        W = members[:, :out_dim * in_dim].view(pop, out_dim, in_dim)
        b = members[:, out_dim * in_dim:]
        member = (torch.randperm(N, generator=gen) % pop).to(theta.device)
        Wm, bm = W[member], b[member]
        ret = torch.zeros(N, device=theta.device)
        for _ in range(steps):
            if _obs_loop(env) and env.common_step_counter > 0:
                sh, ah = sh[:, -1:], ah[:, -1:]
            x = ac.actor_obs_normalizer(ac.get_actor_obs(env.get_imagination_observation(sh, ah)))
            for layer in trunk:
                x = layer(x)
            actions = torch.einsum("nk,njk->nj", x, Wm) + bm
            _, r, _, _, sh, ah, _ = env.imagination_step(actions, sh, ah)
            ret += r
        fit = torch.zeros(pop, device=theta.device).index_add_(0, member, ret) / (N // pop)
        theta += lr * es_gradient(fit[:n], fit[n:], eps, sigma, rank=es["ranks"] == "centered")
        lin.weight.copy_(theta[:out_dim * in_dim].view(out_dim, in_dim))
        lin.bias.copy_(theta[out_dim * in_dim:])
        log.append(dict(it=it, fitness_mean=float(fit.mean()), fitness_max=float(fit.max()), s=time.time() - t0))
        if it % 10 == 0 or it == iterations - 1:
            print(f"[es] it {it}: mean member return {fit.mean():.4f} (max {fit.max():.4f}), {log[-1]['s']:.2f} s",
                  flush=True)
        if it % save_interval == 0 or it == iterations - 1:
            torch.save({"model_state_dict": ac.state_dict(), "optimizer_state_dict": None, "iter": it, "infos": None},
                       Path(out) / f"policy_{it}.pt")
    return dict(generations=log)


def cmd_train(a):
    from run_provenance import seed_everything
    conf, conf_sha = load_config(a.config)
    num_envs = a.num_envs or conf["num_envs"]
    budget_total = a.budget or conf["budget_env_steps"]
    save_interval = a.save_interval or conf["save_interval"]
    exp, record, info = build(conf, "train", num_envs, a.device, a.start_run)
    steps = int(record["resolved_config"]["policy_training_config"]["num_steps_per_env"])
    per_it = num_envs * steps
    if budget_total % per_it:
        raise SystemExit(f"budget {budget_total} is not a multiple of num_envs x steps = {per_it}")
    iterations = budget_total // per_it
    out = Path(a.out) / a.arm
    out.mkdir(parents=True, exist_ok=False)
    budget = Budget(budget_total).wrap(exp.env)
    seed_everything(conf["seed"])          # both arms: identical RNG state from here on
    t0 = time.time()
    extra = (run_ppo(exp, record, conf, out, iterations, steps, save_interval) if a.arm == "ppo"
             else run_es(exp, conf, out, iterations, steps, save_interval))
    wall = time.time() - t0
    if budget.used != budget_total:
        raise SystemExit(f"{a.arm}: used {budget.used} imagined env-steps, budget {budget_total}")
    rep = dict(arm=a.arm, config_sha256=conf_sha, env_steps=budget.used, budget=budget_total, iterations=iterations,
               num_envs=num_envs, steps_per_iteration=steps, wall_s=wall, s_per_iteration=wall / iterations,
               smoke_overrides=bool(a.num_envs or a.budget or a.save_interval or a.start_run), info=info, **extra)
    (out / "train.json").write_text(json.dumps(rep, indent=1, default=str))
    print(f"[t10] {a.arm}: {iterations} iterations, {budget.used} imagined env-steps, {wall:.1f} s "
          f"({wall / iterations:.3f} s per iteration); start final-layer norm {info['start_final_layer_norm']:.4f}, "
          f"action std mean {info['start_action_std_mean']}", flush=True)


def _checkpoints(folder):
    return sorted(Path(folder).glob("policy_*.pt"), key=lambda p: int(p.stem.split("_")[1]))


def _score_actor(exp, path, start_sd, sel, device):
    ck = load_actor(exp.actor_critic, path, device)
    row = imagine_score(exp, sel["steps"], sel["seed"])
    row.update(param_report(ck["model_state_dict"], start_sd), checkpoint=str(path), sha256=sha256(path))
    return row


def cmd_select(a):
    conf, conf_sha = load_config(a.config)
    sel = conf["selection"]
    exp, record, info = build(conf, "heldout", a.num_envs or sel["num_envs"], a.device, a.start_run)
    if a.steps:
        sel = dict(sel, steps=a.steps)
    start = Path(info["start_checkpoint"])
    start_sd = torch.load(start, map_location="cpu", weights_only=False)["model_state_dict"]
    out = Path(a.out)
    rows = {"start": dict(_score_actor(exp, start, start_sd, sel, a.device), iteration=-1, env_steps=0)}
    chosen = {}
    for arm in ("ppo", "es"):
        tr = json.loads((out / arm / "train.json").read_text())
        per_it = tr["num_envs"] * tr["steps_per_iteration"]
        rows[arm] = []
        for p in _checkpoints(out / arm):
            it = int(p.stem.split("_")[1])
            rows[arm].append(dict(_score_actor(exp, p, start_sd, sel, a.device), iteration=it,
                                  env_steps=(it + 1) * per_it))
            r = rows[arm][-1]
            print(f"[select] {arm} it {it}: imagined return {r['imagined_return']:.4f}, disagreement "
                  f"{r['disagreement']:.4f}, final-layer L2 change {r['final_layer_l2']:.4f}", flush=True)
        chosen[arm] = select_checkpoint(rows[arm], sel, rows["start"])
        (out / f"selected_{arm}.txt").write_text(chosen[arm]["checkpoint"] + "\n")
    (out / "selected_start.txt").write_text(str(start) + "\n")
    (out / "selection.json").write_text(json.dumps(dict(config_sha256=conf_sha, rule=sel, info=info, rows=rows,
                                                        chosen=chosen), indent=1, default=str))
    for arm in ("ppo", "es"):
        c = chosen[arm]
        print(f"[select] CHOSEN {arm}: {c['checkpoint']} (it {c['iteration']}, {c['env_steps']} env-steps, "
              f"imagined return {c['imagined_return']:.4f} vs start {rows['start']['imagined_return']:.4f})", flush=True)


def cmd_perturb(a):
    conf, conf_sha = load_config(a.config)
    d, sigma = conf["diagnostic"], float(conf["es"]["sigma"])
    start = Path(a.start_run or conf["start_run"]) / conf["start_checkpoint"]
    ck = torch.load(start, map_location="cpu", weights_only=False)
    fk = final_keys(ck["model_state_dict"])
    out = Path(a.out) / "perturbed"
    out.mkdir(parents=True, exist_ok=False)
    gen = torch.Generator().manual_seed(d["seed"])
    actors = {"start": dict(path=str(start), scale=0.0, sha256=sha256(start))}
    for scale in d["scales"]:
        for j in range(d["per_scale"]):
            sd = {k: v.clone() for k, v in ck["model_state_dict"].items()}
            for k in fk:
                sd[k] += scale * sigma * torch.randn(sd[k].shape, generator=gen)
            path = out / f"p{scale}x_{j}.pt"
            torch.save(dict(ck, model_state_dict=sd), path)
            actors[path.stem] = dict(path=str(path), scale=scale, sha256=sha256(path),
                                     **param_report(sd, ck["model_state_dict"]))
    (out / "perturbed.json").write_text(json.dumps(dict(config_sha256=conf_sha, sigma=sigma, actors=actors), indent=1))
    for name, r in actors.items():
        print(f"{name} {r['path']}")


def cmd_diagnose(a):
    import c0_battery as c0
    from policy_loop import ACTION_TOL, ObservationBuilder, policy_checks, resolve_policy
    from pre_reset_transitions import validate_trace
    conf, conf_sha = load_config(a.config)
    d, sel = conf["diagnostic"], conf["selection"]
    actors = json.loads((Path(a.out) / "perturbed" / "perturbed.json").read_text())["actors"]
    exp, record, info = build(conf, "heldout", a.num_envs or sel["num_envs"], a.device, a.start_run)
    steps = a.steps or sel["steps"]
    model, contract, _ = c0.load_models(info["wm"])
    stats = {k: contract.statistics[k] for k in ("state_mean", "state_std", "action_mean", "action_std")}
    builder = ObservationBuilder("anymal_d_flat", stats)
    per, pooled_nonfall = {}, []
    for name, act in actors.items():
        load_actor(exp.actor_critic, act["path"], a.device)
        row = dict(scale=act["scale"], imagined=imagine_score(exp, steps, sel["seed"]))
        skip = Path(a.traces) / f"{name}.skipped"
        if skip.exists():                  # physics produced non-finite data: the actor is not viable (a result)
            row["physics"] = dict(not_viable=skip.read_text().strip())
            per[name] = row
            continue
        with np.load(Path(a.traces) / f"{name}.npz", allow_pickle=False) as z:
            meta = validate_trace(z)
            policy = resolve_policy(name, meta, {name: act["path"]})
            # float32 rounding grows with the action size (x10 layers): the absolute tolerance scales with it
            tol = ACTION_TOL * max(1.0, float(np.abs(z["action"]).max()))
            row["policy_check"] = policy_checks(name, z, meta, policy, builder, stats, action_tol=tol)
            done = z["done"]
            falls = int((done & z["terminated"] & ~z["time_out"]).sum())
            seconds = float(done.size * exp.env._step_dt)
            row["physics"] = dict(falls=falls, seconds=seconds, falls_per_1000s=1000.0 * falls / seconds,
                                  seed=meta.get("seed"))
            try:
                closed = c0.battery_source(model, contract, name, z, 0, actions_mode="policy", policy=policy,
                                           builder=builder)
                recd = c0.battery_source(model, contract, name, z, 0, actions_mode="recorded")
            except ValueError as exc:          # no fall with clean history, or too few non-fall windows
                row["windows"] = dict(skipped=str(exc))
                per[name] = row
                continue
        row["rollouts"] = {}
        for kind in ("fall", "nonfall"):
            c = closed[kind]
            dis = c["u_imag"].sum(-1).mean(1)                                          # [paths, windows]
            reach = (c["stop"] > d["stop_prob"]).any(1) | (c["tilt"] >= d["tilt_deg"]).any(1)
            r = recd[kind]
            row["rollouts"][kind] = dict(dis=dis, reach=reach, windows=int(dis.shape[1]),
                                         err_one_step=float(r["se_real_norm"][0].mean()),
                                         err_recorded_actions={str(k): float(r["se_imag_norm"][:, k].mean())
                                                               for k in (1, 8, 25)})
            if kind == "nonfall":
                pooled_nonfall.append(dis.ravel())
        per[name] = row
    thr = float(np.median(np.concatenate(pooled_nonfall))) if pooled_nonfall else float("nan")
    total = dict(fall_rollouts=0, confidently_wrong=0)
    for row in per.values():
        for kind, r in row.get("rollouts", {}).items():
            low = r.pop("dis") < thr
            reach = r.pop("reach")
            r.update(rollouts=int(low.size), imagined_fall=int(reach.sum()), low_disagreement=int(low.sum()),
                     low_and_no_imagined_fall=int((low & ~reach).sum()))
            if kind == "fall":
                total["fall_rollouts"] += r["rollouts"]
                total["confidently_wrong"] += r["low_and_no_imagined_fall"]
    names = [k for k in per if "falls_per_1000s" in per[k]["physics"]]
    rho = c0.spearman([per[k]["imagined"]["imagined_return"] for k in names],
                      [per[k]["physics"]["falls_per_1000s"] for k in names])
    rep = dict(config_sha256=conf_sha, threshold_disagreement=thr, totals=total,
               spearman_imagined_return_vs_physics_falls=rho, actors=per, info=info,
               note="development episodes (physics seed %s); not the final comparison" % d["physics_seed"])
    Path(a.out, "diagnostic.json").write_text(json.dumps(rep, indent=1, default=str))
    lines = [f"T10 ES diagnostic (development episodes; disagreement threshold {thr:.4f} = median non-fall rollout)",
             "actor | scale | imagined return | imagined disagreement | physics falls/1000 s | fall rollouts | "
             "confidently wrong | err recorded actions d1/d8/d25 (fall)"]
    for k in per:
        r, f = per[k], per[k].get("rollouts", {}).get("fall")
        tail = (f"{f['rollouts']} | {f['low_and_no_imagined_fall']} | "
                + "/".join(f"{v:.3f}" for v in f["err_recorded_actions"].values())) if f else "no windows"
        lines.append(f"{k} | {r['scale']} | {r['imagined']['imagined_return']:.3f} | {r['imagined']['disagreement']:.4f} | "
                     + (f"{r['physics']['falls_per_1000s']:.2f}" if k in names else "NOT VIABLE (non-finite physics)")
                     + f" | {tail}")
    lines.append(f"pooled: {total['confidently_wrong']} of {total['fall_rollouts']} fall rollouts confidently wrong; "
                 f"Spearman(imagined return, physics falls) over actors {rho:.3f}")
    Path(a.out, "diagnostic.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def cmd_score(a):
    from go2_g0_gate import SEEDS, ProtocolMismatch, cell
    conf, conf_sha = load_config(a.config)
    out = Path(a.out)
    sel = json.loads((out / "selection.json").read_text())
    tags = ("start", "ppo", "es")
    res = {t: {cmd: cell(a.eval, t, cmd) for cmd in conf["physics"]["commands_s"]} for t in tags}
    for cmd in conf["physics"]["commands_s"]:
        for i, s in enumerate(SEEDS):
            protos = {t: res[t][cmd]["per_seed"][i]["protocol"] for t in tags}
            if len({json.dumps(p, sort_keys=True) for p in protos.values()}) != 1:
                raise ProtocolMismatch(f"cmd {cmd} s{s}: protocols differ {protos}")
    lines = ["T10 ES-vs-PPO pilot (ANYmal, final layer only; falls pooled over eval seeds 42 + 43, 12,800 s; "
             "track_per_step and speed_ratio = mean of the two seeds; eval_episode_stats.py)"]
    for t in tags:
        c = sel["rows"]["start"] if t == "start" else sel["chosen"][t]
        wall = "-" if t == "start" else f"{json.loads((out / t / 'train.json').read_text())['wall_s'] / 60:.1f} min"
        for cmd in conf["physics"]["commands_s"]:
            r = res[t][cmd]
            lines.append(f"{t:5s} cmd {cmd:2d} s | falls {r['falls']} = {r['rate_per_1000s']:.2f} per 1000 s "
                         f"[{r['ci95'][0]:.2f}, {r['ci95'][1]:.2f}] | track_per_step {r['track_per_step']:.4f} | "
                         f"speed_ratio {r['speed_ratio']:.3f} | it {c['iteration']}, {c['env_steps']} env-steps, "
                         f"final-layer L2 {c['final_layer_l2']:.4f}, imagined return {c['imagined_return']:.3f} | "
                         f"train wall {wall}")
    (out / "score.json").write_text(json.dumps(dict(config_sha256=conf_sha, cells=res), indent=1))
    (out / "score.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("phase", choices=("train", "select", "perturb", "diagnose", "score"))
    p.add_argument("--out", required=True)
    p.add_argument("--arm", choices=("ppo", "es"))
    p.add_argument("--config", default=str(CONFIG))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--traces", help="diagnose: folder with <actor>.npz recorder traces")
    p.add_argument("--eval", help="score: folder with eval_episode_stats.py cells <tag>_cmd<C>_s<S>/")
    smoke = p.add_argument_group("smoke and tests only (recorded as overrides; the hash check of the start is skipped "
                                 "with --start-run)")
    smoke.add_argument("--num-envs", type=int)
    smoke.add_argument("--budget", type=int)
    smoke.add_argument("--save-interval", type=int)
    smoke.add_argument("--steps", type=int, help="select / diagnose: imagined steps per actor")
    smoke.add_argument("--start-run")
    a = p.parse_args(argv)
    if a.phase == "train" and a.arm is None:
        p.error("train needs --arm")
    {"train": cmd_train, "select": cmd_select, "perturb": cmd_perturb, "diagnose": cmd_diagnose,
     "score": cmd_score}[a.phase](a)


if __name__ == "__main__":
    main()
