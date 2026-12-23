"""Policy alone in the world model: closed loop, drawn next states, starts, stop counting, limits and the whole command."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

MB = Path(__file__).resolve().parents[2]
for p in (str(MB), str(MB / "analysis"), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

pytest.importorskip("rsl_rl.modules")

import go2_alone_score as al  # noqa: E402
import go2_c0_check as c0  # noqa: E402
import go2_g0_replay as rp  # noqa: E402
from policy_loop import ObservationBuilder, Policy, consistent_policy_trace, save_actor  # noqa: E402
from pre_reset_transitions import SCHEMA  # noqa: E402
from test_go2_g0 import fake_go2_wm, restore_go2_class  # noqa: E402,F401

ID = dict(state_mean=np.zeros(45, np.float32), state_std=np.ones(45, np.float32),
          action_mean=np.zeros(12, np.float32), action_std=np.ones(12, np.float32))
TASK = "Template-Isaac-Velocity-Flat-Unitree-Go2-Start-v0"


def grav(deg):
    r = np.radians(np.asarray(deg, np.float64))
    return np.stack([np.sin(r), np.zeros_like(r), -np.cos(r)], -1)


def toy_trace(tilt, done, fall, policy_path=None, seed=0):
    """A recording [T, N] with given tilt after every step, ends and falls; the policy really made its actions."""
    g = np.random.default_rng(seed)
    T, N = done.shape
    nxt = g.normal(0, .05, (T, N, 45)).astype(np.float32)
    nxt[..., 6:9] = grav(tilt)
    state = np.empty_like(nxt)
    state[0], state[1:] = g.normal(0, .05, (N, 45)), nxt[:-1]
    state[0, :, 6:9] = grav(np.ones(N))
    after = np.zeros((T, N), bool)
    after[1:] = done[:-1]
    state[after] = g.normal(0, .05, (int(after.sum()), 45))
    state[after, 6:9] = grav(1.0)
    step = np.zeros((T, N), np.int64)
    for t in range(T):
        step[t] = np.where((t == 0) | after[t], 1, step[t - 1] + 1)
    cmd = np.zeros((T, N, 3), np.float32)
    cmd[..., 0] = np.linspace(0.1, 0.6, N)
    cmd[..., 2] = 0.1
    tr = dict(state=state, next_state=nxt, command=cmd, done=done, terminated=fall, time_out=done & ~fall, episode_step=step,
              termination_observation=fall[..., None].astype(np.float32), action=np.zeros((T, N, 12), np.float32),
              previous_action=np.zeros((T, N, 12), np.float32))
    meta = dict(schema=SCHEMA, verified_terminal_rows=int(done.sum()), step_dt=.02, task=TASK, push_enabled=False, clip_actions=None,
                policy_noise=False, friction_shift=dict(factor=0.3), command_resampling_s=[10.0, 10.0])
    if policy_path:
        pol = Policy(policy_path)
        tr = consistent_policy_trace(tr, pol, ObservationBuilder("go2_flat", ID), ID)
        meta.update(checkpoint=str(policy_path), checkpoint_sha256=pol.sha256)
    return tr, meta


def ends(T, N, falls=(), timeouts=()):
    done, fall = np.zeros((T, N), bool), np.zeros((T, N), bool)
    for t, n in falls:
        done[t, n] = fall[t, n] = True
    for t, n in timeouts:
        done[t, n] = True
    return done, fall


def real_model(tmp_path, seed=0):
    np.savez(tmp_path / "n.npz", **ID)
    return rp.load_model(fake_go2_wm(tmp_path / f"wm{seed}.pt", ID, seed), tmp_path / "n.npz", "cpu")[0]


class Toy:
    """Tilt grows by 10 % per step from 5 deg on; stop above 40 deg; spread 0.01."""
    def __init__(self, heads=2, std=0.01, output_std=True):
        def state(x, s):
            m = s[:, -1].clone()
            t = torch.rad2deg(torch.arccos((-m[:, 8] / m[:, 6:9].norm(dim=1)).clamp(-1, 1)))
            t = torch.deg2rad(torch.where(t > 5, t * 1.1, t).clamp(max=80))
            m[:, 6], m[:, 7], m[:, 8] = torch.sin(t), 0.0, -torch.cos(t)
            return m, torch.full_like(m, std)
        def stop(x, s):
            return None, None, ((-s[:, -1, 8]).clamp(-1, 1).arccos().rad2deg() - 40)[:, None]
        self.state_heads, self.auxiliary_heads = [state] * heads, [stop] * heads
        self.state_base = self.auxiliary_base = lambda s, a: s
    def reset(self):
        pass


def test_the_loop_is_the_library_forward_with_the_penalty_signal(tmp_path):
    sd, g = real_model(tmp_path), np.random.default_rng(1)
    e = NS(S=g.normal(0, .5, (60, 45)).astype(np.float32), A=g.normal(0, .5, (60, 12)).astype(np.float32), feat=np.zeros((60, 4)))
    tilt, U, LG = al.roll(sd, None, [e], [(0, 40)], 6, ID, 32)               # recorded actions
    np.testing.assert_allclose(U, c0.imagined_u(sd, [e], [(0, 45)], "cpu", depth=5), rtol=1e-5)
    xs, xa = torch.from_numpy(e.S[None, 8:40]), torch.from_numpy(e.A[None, 9:41])
    sd.reset()
    means, logits = rp.all_heads(sd, xs, xa)
    np.testing.assert_allclose(LG[0, :, 0], logits[:, 0].detach().numpy(), rtol=1e-5)
    np.testing.assert_allclose(tilt[0, :, 0], np.degrees(np.arccos(np.clip(
        (-means[:, 0, 8] / means[:, 0, 6:9].norm(dim=1)).detach().numpy(), -1, 1))), rtol=1e-4)
    sd.reset()


@pytest.mark.parametrize("kind", ["real", "toy"])
def test_drawn_futures_differ_and_mean_futures_do_not(tmp_path, kind):
    sd = real_model(tmp_path) if kind == "real" else Toy()
    E, g = len(sd.state_heads), np.random.default_rng(2)
    e = NS(S=g.normal(0, .3, (40, 45)).astype(np.float32), A=g.normal(0, .3, (40, 12)).astype(np.float32), feat=np.zeros((40, 4)))
    act = lambda s, prev, cmd: 0.1 * s[:, :12]
    twice = [(0, 33), (0, 33)]                                               # one start, asked for twice
    tilt, U, _ = al.roll(sd, act, [e], twice, 20, ID, 32, None, 4)
    assert tilt.shape == (2, E, 20)                                          # no useless copies in mean mode
    np.testing.assert_array_equal(tilt[0], tilt[1])
    gen = lambda s: torch.Generator().manual_seed(s)
    draw, Ud, _ = al.roll(sd, act, [e], twice, 20, ID, 32, gen(0), 4)
    assert draw.shape == (2, 4 * E, 20)
    same_head = draw.reshape(2 * 4, E, 20)
    for h in range(E):
        assert len(np.unique(same_head[:, h, -1])) == 8                      # 8 futures of one head from one start
    np.testing.assert_array_equal(draw, al.roll(sd, act, [e], twice, 20, ID, 32, gen(0), 4)[0])
    assert not np.array_equal(draw, al.roll(sd, act, [e], twice, 20, ID, 32, gen(1), 4)[0])
    np.testing.assert_allclose(Ud[..., 0], U[:1, :1, 0].repeat(4 * E, 1).repeat(2, 0), rtol=1e-5)   # first step: same inputs


def test_the_first_stop_counts_and_one_half_is_no_stop():
    LG = np.array([[[-1, 0.0, 1, -1], [-1, -1, -1, -1], [2, 2, 2, 2]]], float)
    np.testing.assert_array_equal(al.first_stop(LG), [[3, 0, 1]])


def test_starts(tmp_path):
    T = 900
    tilt = np.ones((T, 5))
    tilt[400, 1] = 25.0                                                      # a stumble in the middle of a time-out episode
    tilt[:, 4] = 21.0                                                        # never calm
    done, fall = ends(T, 5, falls=[(99, 0), (799, 0)], timeouts=[(699, 2)])
    tr, _ = toy_trace(tilt, done, fall)
    keep, eps, calm, c = al.starts_of(tr, ID, "r", np.random.default_rng(0))
    # robot 0: falls at step 100, then at 700; its third episode and robot 2's second one start too near the end
    assert sorted((e.env, e.first, e.kind, e.L) for e in keep) == [
        (0, 0, "fall", 100), (0, 100, "fall", 700), (1, 0, "time_out", 900), (2, 0, "time_out", 700), (3, 0, "time_out", 900), (4, 0, "time_out", 900)]
    assert c["too_near_the_end"] == 2 and not tr["done"][-1].any()           # the input is not changed
    assert sorted(eps[i].env for i, _ in calm) == [1, 2, 3]
    for i, j in calm:
        r = eps[i].first + np.arange(j - 32, j + 250 + 25)
        assert j >= 32 and j + 275 <= eps[i].L and (tilt[r, eps[i].env] < 20).all()


def test_upper_limit():
    from scipy.stats import beta
    assert al.upper(0, 149) <= 0.02 < al.upper(0, 148)
    for x, n in ((0, 30), (3, 200), (17, 40)):
        assert al.upper(x, n) == pytest.approx(beta.ppf(0.95, x + 1, n - x), abs=1e-9)
    assert al.upper(5, 5) == 1.0
    f = al.false_limit(np.r_[np.ones(4), np.zeros(396)], np.repeat(["a", "b", "c", "d"], 100))     # all stops in one policy
    assert f["design_effect"] > 1.5 and f["upper_clustered"] > f["upper"] > 0.01
    assert al.false_limit(np.zeros(300), np.repeat(["a", "b"], 150))["most_stops_allowed"] == 1
    assert al.false_limit(np.zeros(100), np.repeat(["a", "b"], 50))["most_stops_allowed"] is None


def made_up(falls, shown, false, policies=6, copies=5):
    n, m = 4 * falls, 200
    fall = np.where(np.arange(n) < falls, 30, 0)
    stop = np.zeros((n, copies), int)
    stop[:round(shown * falls)] = 40
    cs = np.zeros((m, copies), int)
    cs[:round(false * m)] = 10
    p = lambda k: np.array([f"p{i % policies}" for i in range(k)], object)
    return dict(fall=fall, stop=stop, policy=p(n), changed=np.zeros(n, bool)), dict(stop=cs, policy=p(m))


@pytest.mark.parametrize("a,verdict", [
    ((60, .25, .02), "CONTINUE"), ((60, .2, .02), "STOP: shows too few falls"), ((60, .5, .03), "STOP: too many false stops"),
    ((59, 1, 0), "NOT ENOUGH"), ((60, 1, 0, 5), "NOT ENOUGH")])
def test_verdict(a, verdict):
    r = al.score(*made_up(*a), 50)
    assert r["verdict"].startswith(verdict)
    assert al.score(*made_up(*a), 29)["falls"] == 0                          # the horizon counts, not the episode end


def test_best_model_must_keep_the_false_stop_limit():
    one = lambda *a: dict(non_finite=0, all={"1 s": al.score(*made_up(*a), 50)})
    res = dict(a=one(60, .3, .01), b=one(60, .9, .5), c=one(60, .4, .0))
    assert al.best(res, "1 s") == "c"
    res["c"]["non_finite"] = 1
    assert al.best(res, "1 s") == "a"


def test_whole_command(tmp_path, capsys, monkeypatch):
    T, N = 700, 4
    args, manifest = [], tmp_path / "manifest.json"
    manifest.write_text(json.dumps(dict(sources=dict(a=dict(sha256="0" * 64)), probes=[])))
    for k in range(2):
        tilt = np.ones((T, N))
        tilt[0:40, 0] = np.linspace(6, 60, 40)
        done, fall = ends(T, N, falls=[(39, 0)])
        tr, meta = toy_trace(tilt, done, fall, save_actor(tmp_path / f"p{k}.pt", seed=k), seed=k)
        np.savez(tmp_path / f"r{k}.npz", **tr, metadata=json.dumps(meta))
        args += ["--recording", f"r{k}={tmp_path}/r{k}.npz"]
    np.savez(tmp_path / "n.npz", **ID)
    for k in range(2):
        args += ["--model", f"m{k}={fake_go2_wm(tmp_path / f'wm{k}.pt', ID, k)}"]
    base = [*args, "--norm", str(tmp_path / "n.npz"), "--trained-on", str(manifest), "--draws", "2"]
    assert al.main([*base, "--sample", "m1", "--out", str(tmp_path / "o")]) == 0
    r = json.loads((tmp_path / "o/alone.json").read_text())
    assert [r["models"][m]["sampled"] for m in ("m0", "m1")] == [False, True]
    x = r["results"]["m0"]["all"]["1 s"]
    assert (x["falls"], x["starts"], x["policies"], x["calm_starts"]) == (2, 10, 2, 8) and x["verdict"].startswith("NOT ENOUGH")
    out = capsys.readouterr().out
    assert "MEAN" in out and "DRAWN, 2 futures" in out and "at least 149 independent starts" in out
    # refusals
    trained = tmp_path / "t.json"
    trained.write_text(json.dumps(dict(sources=dict(a=dict(sha256=al.t38.sha(tmp_path / "r0.npz"))))))
    assert al.main([*base[:-4], "--trained-on", str(trained), "--out", str(tmp_path / "o2")]) == 2
    assert al.main([*base, "--sample", "nobody", "--out", str(tmp_path / "o3")]) == 2
    assert al.main([*base, "--recording", f"h={tmp_path}/t15/x.npz", "--out", str(tmp_path / "o4")]) == 2
    assert al.main([*base, "--out", str(tmp_path / "o")]) == 2
    # the toy model tips over from a tilted start: shown; the calm starts stay up: no false stop
    monkeypatch.setattr(al, "load_models", lambda *a: ({"toy": (Toy(), False)}, ID))
    z = dict(np.load(tmp_path / "r0.npz"))
    z["state"][0, 0, 6:9] = grav(6.0)                                        # the start itself is tilted
    pol = Policy(tmp_path / "p0.pt")
    meta = json.loads(str(z.pop("metadata")))
    z = consistent_policy_trace(z, pol, ObservationBuilder("go2_flat", ID), ID)
    np.savez(tmp_path / "r9.npz", **z, metadata=json.dumps(meta))
    assert al.main(["--recording", f"r9={tmp_path}/r9.npz", "--model", f"toy={tmp_path}/wm0.pt", "--norm", str(tmp_path / "n.npz"), "--trained-on", str(manifest),
                    "--out", str(tmp_path / "o5")]) == 0
    x = json.loads((tmp_path / "o5/alone.json").read_text())["results"]["toy"]["all"]["1 s"]
    assert x["shown"] == 1.0 and x["false"] == 0.0 and x["imagined_rate"] == x["real_rate"]
