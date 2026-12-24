"""Control walker: the training starts as START did, its settings are those of the imagined training, and the readout. CPU, no simulator."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1])]
import go2_control_walker as cw
from test_go2_upright_pull import NORM, model

TOY = HERE / "go2_control_train_toy.py"
MDP = HERE.parents[4] / "source/mbrl/mbrl/tasks/manager_based/locomotion/velocity/mdp"


def toy(*args, cwd, **env):
    return subprocess.run([sys.executable, str(TOY), *args], cwd=cwd, env={**os.environ, "CUDA_VISIBLE_DEVICES": "", **env}, capture_output=True, text=True, timeout=600)


# ----------------------------------------------------------------------------- settings against the imagined training

def test_settings_follow_the_imagined_training(tmp_path):
    from configs.go2_flat_cfg import Go2FlatConfig, s2_reward_term_weights
    from envs.go2_flat import Go2FlatEnv
    r = toy("CFG", cwd=tmp_path)
    c = json.loads(next(x for x in r.stdout.splitlines() if x.startswith("CFG "))[4:])
    im = Go2FlatConfig()
    env = im.environment_config
    assert c["weights"] == pytest.approx(s2_reward_term_weights())
    assert c["thigh"] == [".*_thigh"] and c["air"] == 0.5 and c["std"] == [0.5, 0.5] and c["dt"] == env.step_dt
    lo, hi = env.command_resample_interval_range                      # torch.randint: hi is not drawn
    assert c["command"]["hold"] == pytest.approx([lo * 0.02, (hi - 1) * 0.02])
    lo, hi = env.event_interval_range
    assert c["push"] == [pytest.approx([lo * 0.02, (hi - 1) * 0.02]), {"x": [-0.5, 0.5], "y": [-0.5, 0.5]}]
    f = SimpleNamespace(device="cpu", base_velocity=torch.zeros(20000, 3), is_standing_env=torch.zeros(20000, dtype=torch.bool))
    Go2FlatEnv._reset_imagination_command(f, torch.arange(20000))
    b = f.base_velocity
    for k, axis in enumerate("x y yaw".split()):
        assert c["command"][axis] == [-1, 1] and b[:, k].min() == pytest.approx(-1, abs=0.01) and b[:, k].max() == pytest.approx(1, abs=0.01)
    assert c["command"]["standing"] == pytest.approx(float((b == 0).all(1).float().mean()), abs=0.005) and not c["command"]["heading"]
    assert c["corruption"] and c["noise"] == {"base_lin_vel": [-0.1, 0.1], "base_ang_vel": [-0.2, 0.2], "projected_gravity": [-0.05, 0.05], "joint_pos": [-0.01, 0.01], "joint_vel": [-1.5, 1.5]}
    assert c["episode_s"] == pytest.approx(env_steps_per_reset() * 0.02, abs=0.05) and c["curriculum"] == []
    assert c["done"] == ["time_out", "base_contact", "plan_fall"]
    assert c["startup_last"] == "two_floors" and c["floors"] == dict(share=0.5, scale=0.3, nominal=[0.8, 0.6]) and c["robot_friction"] == [[0.8, 0.8], [0.6, 0.6]]
    assert c["agent"] == dict(num_steps_per_env=100, max_iterations=300, clip_actions=None, class_name="OnPolicyRunner")
    start = dict(vars(im.policy_algorithm_config), learning_rate=1e-3, entropy_coef=5e-3)           # p15_train.py, mode paper
    assert {k: c["ppo"][k] for k in start} == start and not c["ppo"]["normalize_advantage_per_mini_batch"]


def env_steps_per_reset():
    return 256 / 0.39049834759605767                                  # episode length / share of reset starts in the imagined training


def two_floors(friction, stuck=False):
    spec = importlib.util.spec_from_file_location("events", MDP / "events.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    now = [torch.tensor(friction).repeat(10, 3, 1)]
    view = SimpleNamespace(get_material_properties=lambda: now[0].clone(), set_material_properties=lambda m, ids: None if stuck else now.__setitem__(0, m.clone()))
    mod.two_floors(SimpleNamespace(scene={"robot": SimpleNamespace(root_physx_view=view)}), None, 0.5, 0.3, (0.8, 0.6))
    return now[0]


def test_two_floors():
    m = two_floors([0.8, 0.6, 0.0])
    assert torch.allclose(m[:5], torch.tensor([0.24, 0.18, 0.0])) and torch.allclose(m[5:], torch.tensor([0.8, 0.6, 0.0]))
    with pytest.raises(RuntimeError, match="nominal"):
        two_floors([0.5, 0.5, 0.0])
    with pytest.raises(RuntimeError, match="read back"):
        two_floors([0.8, 0.6, 0.0], stuck=True)


# ----------------------------------------------------------------------------- the first and the last state of a training

def start_policy(path):
    from rsl_rl.modules import ActorCritic
    from tensordict import TensorDict
    torch.manual_seed(3)
    p = ActorCritic(TensorDict({"policy": torch.zeros(1, 48)}, batch_size=[1]), {"policy": ["policy"], "critic": ["policy"]}, 12,
                    actor_hidden_dims=[128] * 3, critic_hidden_dims=[128] * 3, activation="elu", init_noise_std=0.15)
    o = torch.optim.Adam(p.parameters(), lr=2.6e-4)
    p.evaluate(TensorDict({"policy": torch.ones(1, 48)}, batch_size=[1])).sum().backward()
    o.step()
    path.parent.mkdir(parents=True)
    torch.save(dict(model_state_dict=p.state_dict(), optimizer_state_dict=o.state_dict(), iter=3999, infos=None), path)


ARGS = ("--task", "Template-Isaac-Velocity-Flat-Unitree-Go2-Start-Unitree-Control-v0", "--headless", "--device", "cpu", "--num_envs", "4", "--seed", "7201",
        "--resume", "True", "--load_run", "s2_start", "--checkpoint", "model_3999.pt", "--logger", "tensorboard", "agent.run_name=control_w7201")


def test_real_train_script_starts_from_s2_with_a_new_optimizer(tmp_path, capsys):
    root = tmp_path / "logs/rsl_rl/unitree_go2_flat"
    s2 = root / "s2_start/model_3999.pt"
    start_policy(s2)
    r = toy(*ARGS, cwd=tmp_path)
    assert r.returncode == 0, r.stderr[-2000:]
    run, = root.glob("*_control_w7201")
    cw.main(["check", "--s2", str(s2), "--run", str(run)])
    assert "CHECK OK" in capsys.readouterr().out
    start, end = (torch.load(run / f"model_{k}.pt", weights_only=False) for k in ("start", "4298"))
    assert torch.allclose(start["model_state_dict"]["std"], torch.full((12,), 0.15), atol=1e-3)

    def broken(text, **change):
        torch.save({**start, **change.get("start", {})}, run / "model_start.pt")
        torch.save({**end, **change.get("end", {})}, run / "model_4298.pt")
        with pytest.raises(SystemExit, match=text):
            cw.check(s2, run)
    m = start["model_state_dict"]
    broken("weights at update 0", start=dict(model_state_dict={**m, "std": m["std"] + 1e-3}))
    broken("not new", start=dict(optimizer_state_dict=torch.load(s2, weights_only=False)["optimizer_state_dict"]))
    broken("not 300 updates", end=dict(iter=4297))
    broken("nothing was learned", end=dict(model_state_dict=m))


def test_an_error_ends_the_training_at_once(tmp_path):
    start_policy(tmp_path / "logs/rsl_rl/unitree_go2_flat/s2_start/model_3999.pt")
    r = toy(*ARGS, cwd=tmp_path, TOY_BREAK="3")
    assert r.returncode == 1 and "toy simulator broke" in r.stderr


# ----------------------------------------------------------------------------- readout

def episode(rate, n=60, fall=True, start=10.0, speed=0.5):
    """Body rolls over at `rate` deg per step from `start` deg, in the last n rows of 100; calm before."""
    deg = np.r_[np.full(100 - n, start), start + rate * np.arange(1, n + 2)]
    S = np.zeros((len(deg), 45))
    S[:, 0], S[:, 7], S[:, 8] = speed, np.sin(np.radians(deg)), -np.cos(np.radians(deg))
    S[:, 3] = -np.radians(np.r_[np.diff(deg), rate]) / 0.02
    return S[:-1].astype(np.float32), np.zeros((len(deg) - 1, 12), np.float32), S[1:].astype(np.float32), fall


def turning(gain):
    """The next gravity is the last one turned by gain x the rotation speed; the rest stays."""
    def head(y, x):
        q = x[:, -1].clone()
        a = -q[:, 3] * gain * 0.02
        q[:, 7], q[:, 8] = x[:, -1, 7] * torch.cos(a) - x[:, -1, 8] * torch.sin(a), x[:, -1, 8] * torch.cos(a) + x[:, -1, 7] * torch.sin(a)
        return (q,)
    m = model(1.0)
    m.state_heads = [head] * 5
    return m


def test_lean_and_kept_of_a_known_model():
    r = cw.measure(turning(0.5), NORM, [episode(0.5), episode(-0.2, n=40, fall=False, start=18.0)])
    s, n = r["lean"][..., 0].sum(0), r["lean"][..., 1].sum(0)
    v = cw.ratio(s, n)
    assert v[0, 0] == pytest.approx(-0.25, abs=0.02) and v[1, 0] == pytest.approx(-0.25, abs=0.01)    # too little tipping: below 0
    assert v[0, 1] > 0.02 and n[1, 1] == 0                                                         # too little coming back: above 0
    assert r["all_falls"] == 1 and len(r["falls"]) == 1
    i, model_change, real, speed, tilt = r["falls"][0]
    assert real == pytest.approx(8 * 0.5, abs=0.01) and model_change / real == pytest.approx(0.5, abs=0.02)
    assert speed == pytest.approx(0.5) and tilt == pytest.approx(10 + 0.5 * (60 - 25), abs=0.01)
    assert len(cw.measure(turning(1), NORM, [tuple(x[-51:] if k < 3 else x for k, x in enumerate(episode(0.5)))])["falls"]) == 0   # 51 rows: too short


def test_split_uses_the_input_row_only():
    S, A, N, f = episode(0.5)
    S = S.copy()
    S[:, 3] *= -1                                        # the input row says coming back, the real next row tips
    n = cw.measure(turning(1), NORM, [(S, A, N, f)])["lean"][..., 1].sum((0, 1))
    assert n[0] == 0 and n[1] > 0


def test_match_is_close_and_uses_each_fall_once():
    row = lambda v, t: [0, 1, 1, v, t]
    a = np.array([row(0.5, 10), row(0.5, 10.5), row(1.5, 10)], float)
    b = np.array([row(0.5, 10.4), row(0.55, 20), row(0.65, 12)], float)
    i, j = cw.match(a, b)
    assert sorted(zip(i, j)) == [(0, 0), (1, 2)] or sorted(zip(i, j)) == [(0, 2), (1, 0)]
    assert len(cw.match(a, b[:0])[0]) == 0


def walker(lean, n=60, falls=60):
    """n episodes with this tipping lean in both bands."""
    x = np.zeros((n, 2, 2, 2))
    x[..., 1] = 10
    x[..., 0, 0] = 10 * (lean + np.linspace(-0.02, 0.02, n)[:, None])
    f = np.c_[np.arange(falls), np.full(falls, 2.0), np.full(falls, 4.0), np.linspace(0, 1, falls), np.full(falls, 10.0)]
    return dict(lean=x, falls=f, all_falls=falls, facts=[], starts={})


@pytest.mark.parametrize("leans, falls, expect", [
    ((-0.30, -0.33, -0.28), 60, "300 UPDATES ANYWHERE"), ((-0.04, -0.02, -0.05), 60, "PRACTICE INSIDE"), ((-0.30, -0.33, -0.04), 60, "NOT DECIDED"),
    ((-0.30, -0.33, -0.17), 60, "NOT DECIDED"), ((-0.30, -0.33, -0.28), 49, "NOT DECIDED"), ((-0.30, -0.33), 60, "NOT DECIDED")])
def test_reading(leans, falls, expect):
    D = {"START": walker(-0.33), "s2": walker(-0.03), **{w: walker(x, falls=falls) for w, x in zip(cw.CONTROL, leans)}}
    T, R = cw.read(D, None, None)
    assert R["reading"].startswith(expect)
    assert R["7201"]["pairs"] == falls and R["7201"]["kept"][0] == pytest.approx(0.5)
    few = cw.read({**D, "START": walker(-0.33, falls=49)}, None, None)[1]["reading"]
    flat = cw.read({**D, "START": walker(-0.03)}, None, None)[1]["reading"]
    assert few == flat == "NOT DECIDED"


def recording(path, floor=0.3, sha="c9602925006d", falls=True):
    e = episode(0.5)
    z = dict(state=e[0][:, None], action=e[1][:, None], next_state=e[2][:, None])
    end = np.zeros((100, 1), bool)
    end[-1] = falls
    meta = dict(checkpoint_sha256=sha + "0" * 52, step_dt=0.02, friction_shift=None if floor == 1 else dict(factor=floor))
    np.savez(path, **z, done=end, terminated=end, time_out=~end & False, command=np.ones((100, 1, 3)), metadata=json.dumps(meta))
    return str(path)


def test_load_checks_the_recording(tmp_path):
    a, m = recording(tmp_path / "a.npz"), turning(0.5)
    d = cw.load(m, NORM, "START", a)
    assert len(d["falls"]) == 1 and d["facts"][0]["falls"] == 1 and d["facts"][0]["speed_ratio"] == pytest.approx(0.5 / np.sqrt(2), rel=1e-3)
    b = recording(tmp_path / "b.npz")
    two = cw.load(m, NORM, "START", f"{a},{b}")
    assert two["falls"][:, 0].tolist() == [0, 1] and len(two["lean"]) == 2
    for name, src, text in (("START", f"{a},{a}", "twice"), ("s2", a, "policy of s2"), ("START", recording(tmp_path / "n.npz", floor=1), "floor"),
                            ("7201", f"{a},{recording(tmp_path / 'c.npz', sha='aaaaaaaaaaaa')}", "different policies"), ("START", str(tmp_path / "x*.npz"), "no file")):
        with pytest.raises(SystemExit, match=text):
            cw.load(m, NORM, name, src)
    assert cw.load(m, NORM, "7201 normal", recording(tmp_path / "m.npz", floor=1))["facts"][0]["floor"] == 1
