"""T10 ES-vs-PPO pilot (es_pilot.py): ES estimate, matched budget, final-layer-only change, selection inputs,
and the diagnostic path, on a fake run (random world model, random start data) on the CPU."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent, HERE.parents[1]):
    sys.path.insert(0, str(p))
pytest.importorskip("rsl_rl.modules")
import es_pilot as es  # noqa: E402
from test_c10 import fake_run  # noqa: E402


def test_es_gradient_on_a_known_quadratic():
    torch.manual_seed(0)
    d, n, sigma = 10, 20000, 0.1
    target = torch.randn(d)
    F = lambda th: -((th - target) ** 2).sum(-1)       # gradient at 0: 2 * target
    eps = torch.randn(n, d)
    raw = es.es_gradient(F(sigma * eps), F(-sigma * eps), eps, sigma, rank=False)
    assert torch.linalg.norm(raw - 2 * target) / torch.linalg.norm(2 * target) < 0.03
    ranked = es.es_gradient(F(sigma * eps), F(-sigma * eps), eps, sigma, rank=True)
    assert torch.nn.functional.cosine_similarity(ranked, target, dim=0) > 0.95
    theta = torch.zeros(d)                               # ES with ranks, fixed sigma and lr, climbs to the optimum
    for _ in range(300):
        e = torch.randn(32, d)
        theta += 0.05 * es.es_gradient(F(theta + sigma * e), F(theta - sigma * e), e, sigma)
    assert torch.linalg.norm(theta - target) < 0.15 * torch.linalg.norm(target)


def test_centered_ranks():
    r = es.centered_ranks(torch.tensor([3.0, -1.0, 10.0, 0.0]))
    assert torch.allclose(r, torch.tensor([1 / 6, -0.5, 0.5, -1 / 6]))


def test_selection_reads_imagination_scores_only():
    rule = dict(rule="max_imagined_return", tie="earliest")
    base = dict(checkpoint="c", sha256="s", env_steps=1, reward_per_step=0, disagreement=0,
                imagined_terminations_per_1000s=0, envs=1, steps=1, seed=0, final_layer_l2=0.1,
                other_actor_params_identical=True, critic_changed=True)
    rows = [dict(base, iteration=i, imagined_return=v) for i, v in ((0, 1.0), (50, 3.0), (99, 3.0), (100, 2.0))]
    assert es.select_checkpoint(rows, rule)["iteration"] == 50          # best, earliest on a tie
    with pytest.raises(ValueError, match="imagination scores only"):
        es.select_checkpoint([dict(rows[0], falls=3)], rule)
    with pytest.raises(ValueError, match="other than the final layer"):
        es.select_checkpoint([dict(rows[0], other_actor_params_identical=False)], rule)
    with pytest.raises(ValueError, match="unknown selection rule"):
        es.select_checkpoint(rows, dict(rule="min_falls", tie="earliest"))


def test_param_report_flags_any_other_change():
    sd = {"actor.0.weight": torch.ones(2, 2), "actor.2.weight": torch.ones(1, 1), "actor.2.bias": torch.zeros(1),
          "std": torch.ones(1), "critic.0.weight": torch.ones(1, 2)}
    moved = {k: v.clone() for k, v in sd.items()}
    moved["actor.2.weight"] += 3.0
    moved["actor.2.bias"] += 4.0
    r = es.param_report(moved, sd)
    assert r["final_layer_l2"] == pytest.approx(5.0) and r["other_actor_params_identical"] and not r["critic_changed"]
    moved["std"] += 1e-7
    assert not es.param_report(moved, sd)["other_actor_params_identical"]


def _config(tmp_path):
    conf = json.loads(es.CONFIG.read_text())
    conf["es"]["pairs"] = 2
    conf["selection"].update(num_envs=8, steps=30)
    conf["diagnostic"].update(scales=[1, 10], per_scale=1)
    path = tmp_path / "conf.json"
    path.write_text(json.dumps(conf))
    return path


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("t10")
    run = fake_run(tmp)
    conf = _config(tmp)
    out = tmp / "pilot"
    budget = 8 * 24 * 3                                  # 3 iterations of 8 envs x 24 steps (fake run's recipe)
    common = ["--out", str(out), "--config", str(conf), "--start-run", str(run), "--device", "cpu"]
    for arm in ("ppo", "es"):
        es.main(["train", "--arm", arm, "--num-envs", "8", "--budget", str(budget), "--save-interval", "1", *common])
    return dict(run=run, conf=conf, out=out, budget=budget, common=common)


def test_budget_counter_stops_both_arms_at_the_same_count(trained):
    reps = [json.loads((trained["out"] / arm / "train.json").read_text()) for arm in ("ppo", "es")]
    assert [r["env_steps"] for r in reps] == [trained["budget"]] * 2 and [r["iterations"] for r in reps] == [3, 3]
    assert all(r["smoke_overrides"] for r in reps)
    b = es.Budget(16)

    class Env:
        num_envs = 8

        def imagination_step(self):
            return "ok"

    env = Env()
    b.wrap(env)
    env.imagination_step()
    env.imagination_step()
    with pytest.raises(RuntimeError, match="budget exceeded"):
        env.imagination_step()
    assert b.used == 16
    with pytest.raises(SystemExit, match="not a multiple"):
        es.main(["train", "--arm", "es", "--num-envs", "8", "--budget", "100", "--save-interval", "1",
                 *trained["common"]])


def test_only_the_final_layer_changes(trained):
    start = torch.load(trained["run"] / "policy_2499.pt", weights_only=False)["model_state_dict"]
    for arm in ("ppo", "es"):
        cks = es._checkpoints(trained["out"] / arm)
        assert [p.name for p in cks] == ["policy_0.pt", "policy_1.pt", "policy_2.pt"]
        for p in cks:
            r = es.param_report(torch.load(p, weights_only=False)["model_state_dict"], start)
            assert r["other_actor_params_identical"], (arm, p)
        assert r["final_layer_l2"] > 0
        assert r["critic_changed"] == (arm == "ppo")     # ES has no critic; PPO's critic trains (config)


def test_select_writes_physics_inputs_from_imagination(trained):
    es.main(["select", *trained["common"]])
    sel = json.loads((trained["out"] / "selection.json").read_text())
    for arm in ("ppo", "es"):
        rows = sel["rows"][arm]
        assert [r["env_steps"] for r in rows] == [192, 384, 576]
        assert sel["chosen"][arm] == es.select_checkpoint(rows, sel["rule"], sel["rows"]["start"])   # the frozen rule
        assert (trained["out"] / f"selected_{arm}.txt").read_text().strip() == sel["chosen"][arm]["checkpoint"]
    assert (trained["out"] / "selected_start.txt").read_text().strip().endswith("policy_2499.pt")
    assert sel["rows"]["start"]["final_layer_l2"] == 0.0


def test_held_out_windows_do_not_overlap_training_windows(trained):
    exp, _, info = es.build(json.loads(trained["conf"].read_text()), "train", 8, "cpu", trained["run"])
    _, _, held = es.build(json.loads(trained["conf"].read_text()), "heldout", 8, "cpu", trained["run"])
    tr, ho = info["split"], held["split"]
    assert tr["stop"] + 40 == ho["first"] and tr["of"] == ho["of"] and ho["windows"] > 0


def test_perturb_and_diagnose_on_fake_traces(trained, tmp_path):
    sys.path.insert(0, str(HERE))
    from test_c0_battery import random_trace
    import c0_battery as c0
    import policy_loop as pl
    es.main(["perturb", *trained["common"]])
    actors = json.loads((trained["out"] / "perturbed" / "perturbed.json").read_text())["actors"]
    assert sorted(actors) == ["p10x_0", "p1x_0", "start"]
    assert actors["p10x_0"]["final_layer_l2"] > 5 * actors["p1x_0"]["final_layer_l2"] > 0
    assert all(a.get("other_actor_params_identical", True) for a in actors.values())
    wm = json.loads((trained["run"] / "run_args.json").read_text())["resolved_config"]["model_architecture_config"]["resume_path"]
    _, contract, _ = c0.load_models(wm)
    stats = {k: contract.statistics[k] for k in ("state_mean", "state_std", "action_mean", "action_std")}
    builder = pl.ObservationBuilder("anymal_d_flat", stats)
    traces = tmp_path / "traces"
    traces.mkdir()
    for name, a in actors.items():
        tr = pl.consistent_policy_trace(random_trace(), pl.Policy(a["path"]), builder, stats)
        meta = json.loads(str(tr["metadata"]))
        meta.update(checkpoint=a["path"], checkpoint_sha256=a["sha256"], policy_noise=False, clip_actions=None,
                    task="Template-Isaac-Velocity-Flat-Anymal-D-Pretrain-v0")
        tr["metadata"] = np.array(json.dumps(meta))
        np.savez(traces / f"{name}.npz", **tr)
    es.main(["diagnose", "--traces", str(traces), *trained["common"]])
    rep = json.loads((trained["out"] / "diagnostic.json").read_text())
    assert rep["totals"]["fall_rollouts"] == 3 * 2 * 5            # 3 actors x 2 falls x 5 driving heads
    assert 0 <= rep["totals"]["confidently_wrong"] <= rep["totals"]["fall_rollouts"]
    for row in rep["actors"].values():
        assert row["physics"]["falls"] == 2 and row["policy_check"]["passed"]
        f = row["rollouts"]["fall"]
        assert f["low_and_no_imagined_fall"] <= min(f["low_disagreement"], f["rollouts"] - f["imagined_fall"])
        assert set(f["err_recorded_actions"]) == {"1", "8", "25"}
    # an actor whose physics recording failed on non-finite data is reported as not viable, not a crash
    (traces / "p10x_0.npz").unlink()
    (traces / "p10x_0.skipped").write_text("ValueError: Invalid transition field reward\n")
    es.main(["diagnose", "--traces", str(traces), *trained["common"]])
    rep = json.loads((trained["out"] / "diagnostic.json").read_text())
    assert "not_viable" in rep["actors"]["p10x_0"]["physics"] and "rollouts" not in rep["actors"]["p10x_0"]
    assert rep["totals"]["fall_rollouts"] == 2 * 2 * 5
    assert "NOT VIABLE" in (trained["out"] / "diagnostic.txt").read_text()


def test_start_walker_wins_unless_beaten_by_the_margin():
    rule = dict(rule="max_imagined_return_above_start", margin_se=2.0, tie="earliest")
    rng = np.random.default_rng(0)
    s0 = rng.normal(8.17, 0.5, 1024)
    base = dict(other_actor_params_identical=True, checkpoint="x")
    start = dict(base, iteration=-1, imagined_return=float(s0.mean()), per_env_return=s0.tolist())
    noise = [dict(base, iteration=i, imagined_return=float((s0 + d).mean()), per_env_return=(s0 + d).tolist())
             for i, d in ((0, rng.normal(0.0, 0.05, 1024)), (50, rng.normal(-0.04, 0.05, 1024)))]
    assert es.select_checkpoint(noise, rule, start) is start        # no checkpoint clears 2 paired SE: keep the start
    better = dict(base, iteration=99, imagined_return=float((s0 + 0.05).mean()), per_env_return=(s0 + 0.05 + rng.normal(0, 0.05, 1024)).tolist())
    assert es.select_checkpoint(noise + [better], rule, start)["iteration"] == 99
