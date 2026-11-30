"""T13 walk test (#13): the known answer (a model that returns the true next state reproduces physics), head
assignment, divergence and the walk verdict, and the CLI on a real GRU checkpoint."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

MB = Path(__file__).resolve().parents[2]
for p in (str(MB), str(MB / "analysis"), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

pytest.importorskip("rsl_rl.modules")

import go2_walk_test as wt  # noqa: E402
from policy_loop import Policy, save_actor  # noqa: E402
from pre_reset_transitions import SCHEMA  # noqa: E402
from test_go2_g0 import fake_go2_wm  # noqa: E402

E = 5
NORM = dict(state_mean=np.linspace(-.2, .2, 45).astype(np.float32), state_std=np.linspace(.5, 2., 45).astype(np.float32),
            action_mean=np.full(12, .1, np.float32), action_std=np.full(12, 1.5, np.float32))
W = np.random.default_rng(3).normal(0, .5, (12, 33)).astype(np.float32)
FALL_AT, CLOCK = 1.0, 20


def dynamics(s, a):
    """Deterministic raw-unit 'physics': velocities and joints follow the action, gravity is constant, dim CLOCK (a joint
    position) is a clock that ends the episode (a fall) once it passes FALL_AT; the torque block depends on the action
    only. Returns next state, contacts (0/1) and the fall flag."""
    s, a = np.asarray(s, np.float64), np.asarray(a, np.float64)
    nxt = s.copy()
    nxt[..., :33] = 0.9 * s[..., :33] + 0.1 * np.tanh(a @ W)
    nxt[..., 6:9] = s[..., 6:9]
    nxt[..., 33:45] = np.tanh(a)
    nxt[..., CLOCK] = s[..., CLOCK] + 0.01
    return nxt.astype(np.float32), (nxt[..., 9:17] > 0).astype(np.float32), nxt[..., CLOCK] > FALL_AT


class Oracle:
    """Quacks like SystemDynamicsEnsemble for c0_battery.forward_all: every head returns the TRUE next state
    (normalized), the true contacts and the true stop as logits; `bias[h]` (raw units, 45) shifts head h's state."""
    prediction_type = "single"
    architecture_config = {"type": "rnn"}

    def __init__(self, norm, bias=None, stop_always=False):
        self.n = {k: torch.from_numpy(v) for k, v in norm.items()}
        self.bias = bias if bias is not None else np.zeros((E, 45), np.float32)
        self.stop_always = stop_always
        cat = lambda xs, xa: torch.cat([xs[:, -1], xa[:, -1]], -1)
        self.state_base = self.auxiliary_base = cat
        self.state_heads = [self._state_head(h) for h in range(E)]
        self.auxiliary_heads = [self._aux_head() for _ in range(E)]

    def _true(self, base):
        s = base[:, :45] * self.n["state_std"] + self.n["state_mean"]
        a = base[:, 45:] * self.n["action_std"] + self.n["action_mean"]
        return dynamics(s.numpy(), a.numpy())

    def _state_head(self, h):
        def head(base, xs):
            nxt = torch.from_numpy(self._true(base)[0] + self.bias[h])
            return (nxt - self.n["state_mean"]) / self.n["state_std"], torch.ones_like(nxt)
        return head

    def _aux_head(self):
        def head(base, xs):
            _, c, fall = self._true(base)
            term = np.ones_like(fall) if self.stop_always else fall
            return None, torch.from_numpy(20 * c - 10), torch.from_numpy(np.where(term, 10., -10.)[:, None]).float()
        return head

    def reset(self):
        pass


def physics_trace(policy, T=150, N=4, L=60, seed=0):
    """s2-style recording of the synthetic dynamics: env 1 falls 10 steps after each reset, the others time out after L
    steps; commands change every 25 steps; the policy observation carries recorded noise (as a recorder with
    corruption on); env 3's first episode starts mid-episode (no physical reset: excluded)."""
    g = np.random.default_rng(seed)
    st = lambda shape: np.zeros(shape, np.float32)
    tr = dict(state=st((T, N, 45)), next_state=st((T, N, 45)), action=st((T, N, 12)), previous_action=st((T, N, 12)),
              command=st((T, N, 3)), contact=st((T, N, 8)), policy_observation=st((T, N, 48)), reward=st((T, N)),
              done=np.zeros((T, N), bool), terminated=np.zeros((T, N), bool), time_out=np.zeros((T, N), bool),
              episode_step=np.zeros((T, N), np.int64))

    def reset_state(n):
        s = g.normal(0, .3, 45).astype(np.float32)
        s[6:9] = (.05, -.03, -1.)
        s[33:45] = g.normal(0, 5, 12)                     # a stale torque block (the model must not need it)
        s[CLOCK] = 0.905 if n == 1 else -1.0
        return s

    for n in range(N):
        s, prev, k = reset_state(n), np.zeros(12, np.float32), 40 if n == 3 else 1
        for t in range(T):
            if t % 25 == 0:
                cmd = g.uniform(-1, 1, 3).astype(np.float32)
            clean = np.concatenate([s[0:9], cmd, s[9:33], prev])
            noise = np.zeros(48, np.float32)
            noise[0:9] = g.uniform(-.05, .05, 9)
            noise[12:36] = g.uniform(-.05, .05, 24)
            obs = (clean + noise).astype(np.float32)
            a = policy(torch.from_numpy(obs[None])).numpy()[0]
            nxt, c, fall = dynamics(s, a)
            tr["state"][t, n], tr["previous_action"][t, n], tr["command"][t, n] = s, prev, cmd
            tr["policy_observation"][t, n], tr["action"][t, n], tr["next_state"][t, n] = obs, a, nxt
            tr["contact"][t, n], tr["episode_step"][t, n], tr["reward"][t, n] = c, k, g.normal()
            timeout = (not fall) and k >= L
            tr["terminated"][t, n], tr["time_out"][t, n], tr["done"][t, n] = fall, timeout, fall or timeout
            if fall or timeout:
                s, prev, k = reset_state(n), np.zeros(12, np.float32), 1
            else:
                s, prev, k = nxt, a, k + 1
    tr["termination_observation"] = tr["terminated"][..., None].astype(np.float32)
    lim = [[-1.0, 1.0]] * 12
    meta = dict(schema=SCHEMA, verified_terminal_rows=int(tr["done"].sum()), step_dt=.02, policy_noise=True,
                task="Template-Isaac-Velocity-Flat-Unitree-Go2-Start-v0", clip_actions=None,
                default_joint_pos=[0.1, -0.1, 0.1, -0.1, 0.8, 0.8, 1.0, 1.0, -1.5, -1.5, -1.5, -1.5],
                soft_joint_pos_limits=lim)
    tr["metadata"] = np.array(json.dumps(meta))
    return tr


@pytest.fixture
def setup(tmp_path):
    pol_path = save_actor(tmp_path / "s2.pt", seed=1)
    policy = Policy(pol_path)
    tr = physics_trace(policy)
    meta = json.loads(str(tr["metadata"]))
    meta.update(checkpoint=str(pol_path), checkpoint_sha256=policy.sha256)
    tr["metadata"] = np.array(json.dumps(meta))
    path = tmp_path / "phys.npz"
    np.savez(path, **tr)
    return tr, path, policy


def arms(path, policy, model):
    tr, meta = wt.load_trace(path)
    d = wt.episode_arrays(tr, wt.start_episodes(tr))
    ph = wt.physics_arm(d, policy, path, .02)
    im = wt.imagined_arm(model, NORM, d, ph["noise"], policy, path, .02)
    return d, ph, im


def test_episodes_from_a_physical_reset_only(setup):
    tr, path, _ = setup
    eps = wt.start_episodes(wt.load_trace(path)[0])
    assert all(not (n == 3 and s == 0) for n, s, _, _ in eps)
    assert {(L, f) for n, _, L, f in eps if n == 1} == {(10, True)}
    assert {L for n, _, L, f in eps if n == 0} == {60}


def test_known_answer_a_true_model_reproduces_physics(setup):
    tr, path, policy = setup
    d, ph, im = arms(path, policy, Oracle(NORM))
    assert ph["max_policy_action_error"] < 1e-5
    rp = lambda x: np.repeat(x, E, axis=0)
    np.testing.assert_array_equal(im["alive"], rp(ph["alive"]))
    np.testing.assert_array_equal(im["stop"], rp(ph["stop"]))
    al = im["alive"]
    np.testing.assert_allclose(im["v"][al], rp(ph["v"])[al], atol=1e-4)
    np.testing.assert_allclose(im["r"][al], rp(ph["r"])[al], atol=1e-4)
    np.testing.assert_allclose(im["slide"][al], rp(ph["slide"])[al], atol=1e-4)
    s_im = wt.arm_stats(im, rp(d["command"]), .02, rp(d["fall"]))
    s_ph = wt.arm_stats(ph, d["command"], .02, d["fall"])
    for k in ("return_per_episode", "track_per_step", "speed_ratio", "feet_slide_per_step", "stops_per_1000s",
              "stop_share_time_out", "stop_share_fall"):
        assert s_im[k] == pytest.approx(s_ph[k], abs=1e-4), k
    assert s_ph["stop_share_fall"] == 1.0 and s_ph["stop_share_time_out"] == 0.0
    c = wt.compare(im, ph, E, d)
    assert c["diverged"] == 0.0 and c["diverged_by_step"]["25"] == c["diverged_by_step"]["50"] == 0.0
    assert np.isnan(c["diverged_by_step"]["100"])          # no physics episode reaches step 100 here
    assert abs(c["drift_mean"]["vx"]) < 1e-5 and c["vxy_rmse_at_step"]["25"] < 1e-4
    assert wt.walks(s_im, s_ph) == wt.walks(s_ph, s_ph)     # the same verdict as physics itself


def test_without_the_recorded_noise_the_loop_departs(setup):
    """The noise replay matters: the same true model without it does not reproduce the actions (so the test above is
    not trivially true)."""
    tr, path, policy = setup
    tr2, _ = wt.load_trace(path)
    d = wt.episode_arrays(tr2, wt.start_episodes(tr2))
    ph = wt.physics_arm(d, policy, path, .02)
    im = wt.imagined_arm(Oracle(NORM), NORM, d, np.zeros_like(ph["noise"]), policy, path, .02)
    al = im["alive"]
    assert np.abs(im["v"][al] - np.repeat(ph["v"], E, axis=0)[al]).max() > 1e-3


def test_biased_head_diverges_at_step_one_and_only_its_copies(setup):
    tr, path, policy = setup
    bias = np.zeros((E, 45), np.float32)
    bias[2, 0] = 0.3                                     # head 2 adds 0.3 m/s to vx: above the 0.25 m/s tolerance
    d, ph, im = arms(path, policy, Oracle(NORM, bias))
    c = wt.compare(im, ph, E, d)
    div = np.array(c["divergence_steps"]).reshape(-1, E)
    assert (div[:, 2] == 1).all() and (div[:, [0, 1, 3, 4]] == 0).all()
    assert c["diverged"] == pytest.approx(1 / E)


def test_stop_everywhere_does_not_walk(setup):
    tr, path, policy = setup
    d, ph, im = arms(path, policy, Oracle(NORM, stop_always=True))
    assert im["alive"].sum() == len(im["alive"])          # every copy ends at its first step
    s_im = wt.arm_stats(im, np.repeat(d["command"], E, axis=0), .02, np.repeat(d["fall"], E))
    s_ph = wt.arm_stats(ph, d["command"], .02, d["fall"])
    v = wt.walks(s_im, s_ph)
    assert s_im["stop_share_time_out"] == 1.0 and not v["walks"] and not v["checks"]["false_stops"]
    c = wt.compare(im, ph, E, d)                          # a stop where physics goes on is a divergence (cause: stop)
    assert set(c["divergence_steps"]) == {1} and c["diverged_by_stop"] == 1.0


def test_cli_end_to_end_on_a_gru_checkpoint(setup, tmp_path):
    tr, path, policy = setup
    wm = fake_go2_wm(tmp_path / "wm.pt", NORM)
    held = tmp_path / "withheld.json"
    held.write_text(json.dumps([{"env": 0, "first": 0, "last": 59, "kind": "time_out"},
                                {"env": 1, "first": 0, "last": 9, "kind": "fall"}]))
    out = tmp_path / "out"
    assert wt.main(["--wm", f"G0={wm}", "--wm", f"D2={wm}", "--physics", f"all={path}",
                    "--withheld", f"held={path}:{held}", "--asset-trace", str(path), "--out", str(out)]) == 0
    rep = json.loads((out / "walk_test.json").read_text())
    assert rep["sources"]["held"]["episodes"] == 2 and rep["sources"]["held"]["falls"] == 1
    assert rep["results"]["all"]["G0"]["imagined"] == rep["results"]["all"]["D2"]["imagined"]   # same model twice
    assert rep["fixed_before_run"]["divergence"] == wt.DIVERGE
    txt = (out / "walk_test.txt").read_text()
    assert "s2 walks in G0 (all)" in txt and "fixed before the run" in txt
    with pytest.raises(FileExistsError):
        wt.main(["--wm", f"G0={wm}", "--physics", f"all={path}", "--asset-trace", str(path), "--out", str(out)])
