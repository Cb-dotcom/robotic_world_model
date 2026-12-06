"""T20 (#20): BaseEnv reset types and the penalty hook (torch; runs in the container preflight)."""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))                  # analysis/
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))  # model_based/

torch = pytest.importorskip("torch")
try:
    from envs.base import BaseEnv
except Exception:  # pragma: no cover
    pytest.skip("envs not importable", allow_module_level=True)

from test_go2_startup_resets import _env, _run_then_reset, setup, N  # noqa: E402,F401  (setup is a fixture)


def _reward_env(u, weight=-1.0, dt=0.02):
    env = BaseEnv.__new__(BaseEnv)
    env._num_envs, env.device, env._step_dt, env._max_episode_length = len(u), "cpu", dt, 1000
    env.uncertainty_penalty_weight = weight
    env.reward_term_weights, env.imagination_reward_per_step = {}, {}
    env.imagination_episode_sums = {"uncertainty": torch.zeros(len(u))}
    env.termination_flags, env.extras, env.common_step_counter = None, {}, 7
    env.episode_length_buf = torch.tensor([0, 3, 9][: len(u)])
    env.reset_type = torch.tensor([0, 1, 2][: len(u)], dtype=torch.int8)
    env.epistemic_uncertainty = torch.as_tensor(u, dtype=torch.float32)
    return env


def test_no_hook_and_record_only_hook_keep_the_own_tensor():
    env = _reward_env([0.5, 1.0, 2.0])
    assert env._penalty_signal() is env.epistemic_uncertainty
    seen = {}

    def hook(step, age, rtype, u):
        seen.update(step=step, age=age.tolist(), rtype=rtype.tolist(), u=u.tolist())
        return None
    env.penalty_hook = hook
    assert env._penalty_signal() is env.epistemic_uncertainty
    assert seen == dict(step=7, age=[0, 3, 9], rtype=[0, 1, 2], u=[0.5, 1.0, 2.0])


def test_donor_values_replace_the_penalty_only():
    env = _reward_env([0.5, 1.0, 2.0])
    env.penalty_hook = lambda step, age, rtype, u: np.array([4.0, 5.0, 6.0])
    env.penalty_signal = env._penalty_signal()
    rewards, _, _ = env._post_imagination_step()
    assert torch.allclose(rewards, torch.tensor([-4.0, -5.0, -6.0]) * 0.02)
    assert torch.allclose(env.epistemic_uncertainty, torch.tensor([0.5, 1.0, 2.0]))   # logged value stays the own one


def test_zero_weight_gives_no_penalty():
    env = _reward_env([0.5, 1.0, 2.0], weight=0.0)
    env.penalty_signal = env._penalty_signal()
    rewards, _, _ = env._post_imagination_step()
    assert torch.all(rewards == 0)


@torch.no_grad()
@pytest.mark.parametrize("share,want", [(1.0, 2), (0.0, 1)])
def test_reset_type_marks_startup_and_history_resets(setup, share, want):
    sd, S_run, A_run, S_new, A_new, raw = setup
    ids = torch.tensor([4, 1])
    _run_then_reset(sd, S_run, A_run, ids)
    env = _env(sd, S_new, A_new, share, raw)
    env.reset_type = torch.zeros(N, dtype=torch.int8)
    env._reset_imagination_history(ids, S_run.clone(), A_run.clone())
    assert env.reset_type[ids].tolist() == [want, want]
    assert env.reset_type[[0, 2, 3, 5]].tolist() == [0, 0, 0, 0]
