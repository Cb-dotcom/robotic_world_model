"""T22: continuing the initial policy's optimizer (real rsl_rl PPO on a small problem; CPU)."""
import os
import sys
from types import SimpleNamespace

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))  # model_based/
torch = pytest.importorskip("torch")
import train as T  # noqa: E402
import e1_train  # noqa: E402


def net(width=8):
    return torch.nn.Sequential(torch.nn.Linear(4, width), torch.nn.ELU(), torch.nn.Linear(width, 2))


def experiment(policy, lr=1e-4):
    x = T.ModelBasedExperiment.__new__(T.ModelBasedExperiment)
    x.device, x.actor_critic = "cpu", policy
    x.prepare_algorithm(5, 4, 0.2, 0.99, 0.95, 1.0, 1e-4, lr, 1.0, True, "adaptive", 0.01)
    return x


def steps(x, n, seed):
    g = torch.Generator().manual_seed(seed)
    for _ in range(n):
        for group in x.alg.optimizer.param_groups:      # as PPO.update does
            group["lr"] = x.alg.learning_rate
        x.alg.optimizer.zero_grad()
        x.alg.policy(torch.randn(16, 4, generator=g)).pow(2).mean().backward()
        x.alg.optimizer.step()


def saved(tmp_path, lr=2.6e-4):
    torch.manual_seed(0)
    a = experiment(net(), lr)
    steps(a, 60, 1)
    p = tmp_path / "policy.pt"
    torch.save(dict(model_state_dict=a.alg.policy.state_dict(), optimizer_state_dict=a.alg.optimizer.state_dict(), iter=2), p)
    return a, p


def resumed(p, cont):
    policy = net()
    policy.load_state_dict(torch.load(p, weights_only=False)["model_state_dict"])
    b = experiment(policy)
    if cont:
        b.continue_optimizer(str(p))
    return b


def test_continued_training_equals_uninterrupted_training(tmp_path, capsys):
    a, p = saved(tmp_path)
    b, new = resumed(p, True), resumed(p, False)
    assert "learning rate 2.600000e-04, Adam steps [60]" in capsys.readouterr().out
    assert b.alg.learning_rate == 2.6e-4 and new.alg.learning_rate == 1e-4
    for x in (a, b, new):
        steps(x, 20, 2)
    same = lambda x: all(torch.equal(u, v) for u, v in zip(a.alg.policy.parameters(), x.alg.policy.parameters()))
    assert same(b) and not same(new)
    assert {int(s["step"]) for s in b.alg.optimizer.state_dict()["state"].values()} == {80}


def test_another_network_is_refused(tmp_path):
    _, p = saved(tmp_path)
    with pytest.raises(ValueError, match="does not fit"):
        experiment(net(9)).continue_optimizer(str(p))


@pytest.mark.parametrize("flag", [True, False])
def test_the_flag_reaches_the_experiment(tmp_path, monkeypatch, capsys, flag):
    """e1_train -> args_cli -> run_experiment, with every heavy step stubbed."""
    import p15_train
    pol, wm = tmp_path / "p.pt", tmp_path / "wm.pt"
    pol.write_bytes(b"p"); wm.write_bytes(b"w")
    calls = []
    monkeypatch.setattr(T, "args_cli", SimpleNamespace(task="go2_flat", run_num=1, seed=1, init_policy_checkpoint=None), raising=False)
    for name in ("run", "resolve_task_config"):
        monkeypatch.setattr(T, name, getattr(T, name))
    class Any(SimpleNamespace):
        def to_dict(self):
            return {}
    cfg = Any(experiment_name="x", **{k: Any() for k in ("experiment_config", "environment_config", "model_architecture_config", "policy_architecture_config",
                                                          "policy_algorithm_config", "data_config", "policy_training_config")})
    cfg.data_config.dataset_root = cfg.data_config.dataset_folder = "d"
    class Exp:
        data_file_idx, normalization_contract = 0, SimpleNamespace(metadata=lambda: {})
        def __init__(self, **k): pass
        def __getattr__(self, name):
            return lambda *a, **k: calls.append((name, a))
    monkeypatch.setattr(T, "ModelBasedExperiment", Exp)
    monkeypatch.setattr(T, "write_run_args", lambda log_dir, args, *a, **k: calls.append(("args", dict(vars(args)))))
    monkeypatch.setattr(T, "wandb", SimpleNamespace(run=SimpleNamespace(name=None)))
    monkeypatch.setattr(T, "run", T.run_experiment)
    monkeypatch.setattr(p15_train, "main", lambda rest: T.run(cfg))
    monkeypatch.chdir(tmp_path)
    e1_train.main(["--wm-checkpoint", str(wm), "--init-policy-checkpoint", str(pol)] + ["--init-policy-optimizer"] * flag + ["paper_warm", "1", "go2_flat", "--seed", "1"])
    names = [c[0] for c in calls]
    args = dict(calls)["args"]
    if flag:
        assert names.index("prepare_policy") < names.index("prepare_algorithm") < names.index("continue_optimizer") < names.index("train_policy")
        assert dict(calls)["continue_optimizer"] == (str(pol),) and args["init_policy_optimizer"] is True and "; saved optimizer" in capsys.readouterr().out
    else:
        assert "continue_optimizer" not in names and "init_policy_optimizer" not in args and "; new optimizer" in capsys.readouterr().out


def test_the_flag_needs_a_policy(tmp_path):
    (tmp_path / "wm.pt").write_bytes(b"w")
    with pytest.raises(SystemExit, match="needs --init-policy-checkpoint"):
        e1_train.main(["--wm-checkpoint", str(tmp_path / "wm.pt"), "--init-policy-optimizer", "paper_warm", "1", "go2_flat", "--seed", "1"])
