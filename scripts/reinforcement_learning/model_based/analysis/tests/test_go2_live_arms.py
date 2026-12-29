"""E4 live collector: arm logic on made-up walks, signals live = offline = library, and the simulator entry run end to end on a
stand-in simulator with the unchanged recorder (its hooks, loop and file format are the real ones)."""
import json
from pathlib import Path
import runpy
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

MB = Path(__file__).resolve().parents[2]
RSL = MB.parent / "rsl_rl"
for p in (str(MB), str(MB / "analysis"), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)
import go2_live_arms as L  # noqa: E402

DEV = dict(schedule=L.SCHEDULE)
HARD = np.linspace(-1.5, 1.5, 12)                                             # "unsure" depends strongly on the command
COL = dict(motion=lambda S, A, c, d: S[:, -1, 0].astype(float) + 10, unsure=lambda S, A, c, d: S[:, -1, 1].astype(float) + 10)


def walk(arm, plan, seed, N=256, T=5000, dead_after=None, falls=2e-4):
    """A made-up walk that reacts to the commands: high signals after a start and after a change, more falls when unsure."""
    log = []
    c = L.Collector(arm, plan, seed, N, COL, log.append)
    g, x = np.random.default_rng([seed, L.ARMS.index(arm)]), np.zeros((N, 2))
    for t in range(T):
        x = .95 * x + g.normal(0, .31, (N, 2))
        S = np.zeros((N, 45), np.float32)
        S[:, 0] = x[:, 0] + .5 * np.exp(-c.since / 25)
        S[:, 1] = x[:, 1] + HARD[c.cmd] + 2 * np.exp(-c.age / 60) + .7 * np.exp(-c.since / 40)
        if dead_after is not None and t > dead_after:
            S[:, :2] = -9
        done = (c.age >= 999) | (g.random(N) < falls * (1 + 4 * (S[:, 1] > 1.5)))
        c.observe(S, np.zeros((N, 12)), done)
        if c.t < T:
            c.decide(np.zeros((N, 12)))
    keys = [k for k in log[0] if k not in ("t", "utc", "action")]
    ch = {k: np.array([np.inf if v is None else v for q in log for v in q[k]]) for k in keys}
    ch["t"] = np.array([q["t"] for q in log for _ in q["env"]])
    same = dict(plan_sha256="p", policy_sha256="a", model_sha256="b", normalizer_sha256="c", condition=dict(x=1))
    return dict(arm=arm, seed=seed, num_envs=N, num_steps=T, plan=dict(schedule=plan["schedule"]), **same), c.end(), ch


@pytest.fixture(scope="module")
def dev():
    return walk("random", DEV, 1)


@pytest.fixture(scope="module")
def plan(dev):
    return L.calibrate(*dev, 256, 5000)


def test_arms_match_and_each_arm_follows_its_own_signal(plan):
    runs = [walk(a, plan, 2) for a in L.ARMS]
    res, problems = L.match(runs)
    assert problems == []
    n = {a: r["changes"] for a, r in res["rows"].items()}
    assert n == dict(none=0, random=plan["quota"], motion=plan["quota"], unsure=plan["quota"]) and plan["quota"] > 700
    up = {}
    for h, _, c in runs[1:]:
        f = c["fired"] > 0
        up[h["arm"]] = {s: c[s][f].mean() - c[s][~f].mean() for s in L.SIGNALS}
        first = c["since"] == c["age"]
        assert c["since"][f & ~first].min() >= 110 and c["age"][f].min() >= 50
    assert up["motion"]["motion"] > .8 and up["unsure"]["unsure"] > .8
    assert max(abs(up["random"][s]) for s in L.SIGNALS) < .3 and abs(up["motion"]["unsure"]) < .3


def test_hard_list_jumps_match_and_the_two_numbers():
    assert np.abs(L.HARD).max() == 1 and len({tuple(x) for x in L.HARD.tolist()}) == 12 and not L.HARD[:, 2].sum()
    for seed in range(300):
        C = L.HARD[L.order(seed, 3, 1, 6, "hard")]
        assert len(C) == 7 and np.linalg.norm(np.diff(C[:, :2], axis=0), axis=1).min() >= L.JUMP
    hard = dict(schedule=dict(L.SCHEDULE, commands="hard"))
    plan = L.calibrate(*walk("random", hard, 1), 256, 5000)
    runs = [walk(a, plan, 2) for a in L.ARMS]
    res, problems = L.match(runs)
    assert problems == [] and res["commands"] == "hard" and res["rows"]["unsure"]["changes"] == plan["quota"]
    h, _, c = runs[1]
    f = c["fired"] > 0
    old, new = (L.HARD[c[k][f].astype(int)][:, :2] for k in ("old", "next"))
    assert np.linalg.norm(new - old, axis=1).min() >= L.JUMP
    assert 10 < h["num_envs"] * h["num_steps"] * .02 / f.sum() < 15           # chance 0.25: one change every 12 s, a little more at the edges
    rank, both = res["rank"], res["overlap"]
    assert rank["motion"]["motion"] > .8 and rank["unsure"]["unsure"] > .8 and abs(rank["random"]["motion"] - .5) < .05
    assert abs(both["random in motion"]["share"] - both["random in motion"]["chance"]) < .06
    twin = L.shared([runs[1], (dict(runs[1][0], arm="motion"), *runs[1][1:])])
    assert twin["overlap"]["random in motion"]["share"] == 1 and twin["overlap"]["random in motion"]["chance"] < .4
    c["next"][np.flatnonzero(f)[0]] = c["old"][np.flatnonzero(f)[0]]
    assert any("not the one of the fixed order" in x for x in L.match(runs)[1])


def test_ranking_within_the_command_is_needed(dev, monkeypatch):
    real = L.rank_in
    monkeypatch.setattr(L, "rank_in", lambda ref, v, c: real([np.sort(np.concatenate(ref))] * 12, v, np.zeros(len(v), int)))
    plan = L.calibrate(*dev, 256, 5000)
    _, problems = L.match([walk(a, plan, 2) for a in L.ARMS])
    assert any("unsure: SHORTFALL" in p for p in problems)


def test_shortfall_is_reported_and_never_filled_up(plan):
    run = walk("unsure", plan, 3, dead_after=2500)
    e, c = run[1], run[2]
    assert 0 < e["changes"] < plan["quota"] and e["shortfall"] == plan["quota"] - e["changes"] and e["reached_at_step"] is None
    assert c["t"][c["fired"] > 0].max() <= 2501
    _, problems = L.match([run, walk("random", plan, 3)])
    assert any("unsure: SHORTFALL" in p for p in problems) and any("count gap" in p for p in problems)
    assert any("arm none is missing" in p for p in problems)


def test_quota_is_exact_and_ties_ignore_the_score(plan):
    small = dict(plan, quota=5, thresholds=dict(plan["thresholds"], motion=np.full((6, 5), -1.0).tolist()))
    c = L.Collector("motion", small, 4, 40, COL, lambda x: None)
    for t in range(60):
        S = np.zeros((40, 45), np.float32)
        S[:, 0] = np.arange(40)                                               # robot 39 has the highest score
        c.observe(S, np.zeros((40, 12)), np.zeros(40, bool))
        got = c.decide(np.zeros((40, 12)))
        if len(got):
            assert sorted(got) == sorted(c.priority.argsort()[:5]) and c.made == 5 and c.reached == 50
    assert c.made == 5 and c.end()["shortfall"] == 0


@pytest.mark.parametrize("arm", ["random", "motion", "unsure"])
def test_changing_the_future_changes_no_earlier_decision(plan, arm):
    g = np.random.default_rng(0)
    S, A, cut = g.normal(0, 1, (900, 20, 45)).astype(np.float32), g.normal(0, 1, (900, 20, 12)), 520
    done = g.random((900, 20)) < 1e-3
    S2, A2, done2 = S.copy(), A.copy(), done.copy()
    p = g.permutation(np.arange(cut, 900))
    S2[cut:], A2[cut:], done2[cut:] = S[p] + 1, A[p], done[p]

    def run(S, A, done):
        log, seen = [], []
        c = L.Collector(arm, plan, 5, 20, dict(COL, unsure=lambda s, a, x, y: (s.sum((1, 2)) + a.sum((1, 2))) / 40 + 10), log.append)
        for t in range(900):
            c.observe(S[t], A[t], done[t])
            c.decide(A[t] * .5)
            seen.append(c.cmd.copy())
        return [{k: v for k, v in x.items() if k != "utc"} for x in log], np.array(seen)
    a, b = run(S, A, done), run(S2, A2, done2)
    early = lambda log: [x for x in log if x["t"] <= cut]
    assert early(a[0]) == early(b[0]) and any(any(x["fired"]) for x in early(a[0])) and a[0] != b[0]
    np.testing.assert_array_equal(a[1][:cut], b[1][:cut])


def test_reset_restarts_age_window_command_and_history(plan):
    seen = []
    c = L.Collector("random", DEV, 6, 2, dict(motion=lambda S, A, x, y: (seen.append(S.copy()), np.ones(len(S)))[1]), lambda x: None)
    for t in range(1, 200):
        before = c.cmd.copy()
        c.observe(np.full((2, 45), t, np.float32), np.zeros((2, 12)), [t == 120, False])
        if t == 120:
            assert (c.age[0], c.episode[0], c.changed[0]) == (0, 1, -1) and c.cmd[0] == L.order(6, 0, 1, 6)[0] and c.cmd[1] == before[1]
        c.decide(np.zeros((2, 12)))
        assert not (121 <= t < 170 and 0 in c.due()[0])
    assert min(S[0].min() for S in seen if S[0, -1, 0] == 170 and len(S)) == 139  # 32 rows, all after the reset at 120


def test_the_value_is_on_disk_before_the_command_changes(tmp_path):
    path, checked = tmp_path / "x.triggers.jsonl", []
    save = L.writer(path, dict(arm="random"))

    def spy(line):
        save(line)
        assert json.loads(path.read_text().splitlines()[-1])["t"] == line["t"]
        assert (c.cmd[line["env"]] == line["old"]).all()                      # not changed yet
        checked.append(sum(line["fired"]))
    c = L.Collector("random", DEV, 7, 60, COL, spy)
    for _ in range(100):
        c.observe(np.zeros((60, 45)), np.zeros((60, 12)), np.zeros(60, bool))
        c.decide(np.zeros((60, 12)))
    assert sum(checked) == c.made > 5
    with pytest.raises(FileExistsError):
        L.writer(path, {})
    with pytest.raises(L.Refuse, match="did not finish"):
        L.read_log(path)


def test_refusals(plan, dev):
    with pytest.raises(L.Refuse, match="calibrated plan"):
        L.Collector("unsure", DEV, 1, 4, COL, None)
    with pytest.raises(L.Refuse, match="must be the arm random"):
        L.calibrate(*walk("motion", plan, 2, T=600), 64, 5000)
    with pytest.raises(L.Refuse, match="record more"):
        L.calibrate(*walk("random", DEV, 1, N=8), 64, 5000)
    h = dict(dev[0], seed=2)
    assert L.plan_problems(plan, h) == []
    assert len(L.plan_problems(plan, dict(h, seed=1, num_envs=9, policy_sha256="z", condition={}))) == 4
    for bad in ("/x/t15/a.npz", "/x/HOLDOUT.npz", "/x/anymal/a", "/x/sealed_1"):
        with pytest.raises(L.Refuse, match="sealed"):
            L.allowed(bad)


def test_motion_is_t15s_cue():
    S = np.zeros((2, 32, 45))
    r = np.radians(15)
    S[:, -1, 6:9] = (0, 0, -1), (np.sin(r), 0, -np.cos(r))
    S[1, -1, 4] = np.radians(34.94)                                           # pitch rate 34.94 deg/s = 2 x 17.47
    np.testing.assert_allclose(L.motion(S), [0, 2], atol=1e-3)
    S[1, -1, 4] = 0
    np.testing.assert_allclose(L.motion(S), [0, .5], atol=1e-6)


# ----------------------------------------------------------------------------- the real entry script and recorder, stand-in simulator

class ManagerBasedRLEnv:
    """The order of IsaacLab's step (the recorder checks these very lines in the source)."""

    def step(self, action):
        self.action_manager.process_action(action)
        self.recorder_manager.record_pre_step()
        self._physics()
        self.termination_manager.compute()
        self.reward_manager.compute(self.step_dt)
        self.obs_buf = self._observe()
        self.recorder_manager.record_post_step()
        ids = self.reset_buf.nonzero().flatten()
        if len(ids):
            self.recorder_manager.record_pre_reset(ids)
            self._reset_idx(ids)
        self.command_manager.compute(self.step_dt)
        self.obs_buf = self._observe()
        return self.obs_buf, self.reward_buf, self.reset_terminated, self.reset_time_outs, {}


class FakeEnv(ManagerBasedRLEnv):
    """Robots whose tilt and joints wander and depend on command and action; the policy group is noisy."""
    step_dt = .02

    def __init__(self, cfg):
        import torch
        self.torch, self.cfg, self.num_envs, self.device = torch, cfg, cfg.scene.num_envs, "cpu"
        self.g, N = torch.Generator().manual_seed(cfg.seed), cfg.scene.num_envs
        self.state, self.episode_length_buf = torch.zeros(N, 45), torch.zeros(N, dtype=torch.long)
        self.state[:, 8] = -1
        am = self.action_manager = SimpleNamespace(action=torch.zeros(N, 12), prev_action=torch.zeros(N, 12))
        am.process_action = lambda a: (setattr(am, "prev_action", am.action), setattr(am, "action", a.clone()))
        self.term = SimpleNamespace(vel_command_b=torch.rand(N, 3))
        self.command_manager = SimpleNamespace(get_term=lambda n: self.term, get_command=lambda n: self.term.vel_command_b,
                                               compute=lambda dt: self.term.vel_command_b[:, 2].add_(.1))  # as the heading controller
        self.observation_manager = SimpleNamespace(compute_group=lambda n: self.state.clone())
        hook = cfg.recorders.transitions.class_type
        hook = hook(None, self) if hook.__init__ is not object.__init__ else hook()
        self.recorder_manager = SimpleNamespace(**{k: getattr(hook, k) for k in ("record_pre_step", "record_post_step", "record_pre_reset")})
        z4, names = torch.zeros(N, 4), ["a", "b", "c", "d"]
        data = SimpleNamespace(current_air_time=z4, last_air_time=z4, current_contact_time=z4, last_contact_time=z4)
        robot = SimpleNamespace(joint_names=["j"], data=SimpleNamespace(joint_acc=torch.zeros(N, 12), default_joint_pos=torch.zeros(1, 12),
                                                                        soft_joint_pos_limits=torch.zeros(1, 12, 2)))
        self.scene = dict(contact_forces=SimpleNamespace(data=data, body_names=names, find_bodies=lambda p: ([0, 1, 2, 3], names)), robot=robot)
        self.termination_manager = SimpleNamespace(compute=self._terminate, active_terms=["fall"])
        self.reward_manager = SimpleNamespace(compute=self._reward, active_terms=["r"], _step_reward=torch.zeros(N, 1),
                                              get_term_cfg=lambda n: SimpleNamespace(weight=1.0, params={}))
        self.obs_buf = self._observe()

    unwrapped = property(lambda self: self)

    def _observe(self):
        t, N, s = self.torch, self.num_envs, self.state
        fall = getattr(self, "reset_terminated", t.zeros(N, dtype=t.bool)).float()[:, None]
        noise = lambda x: x + .01 * t.randn(x.shape, generator=self.g)
        return dict(policy=t.cat([noise(s[:, :9]), self.term.vel_command_b, noise(s[:, 9:33]), self.action_manager.action], 1),
                    system_state=s.clone(), system_action=self.action_manager.action.clone(), system_contact=t.zeros(N, 8), system_termination=fall)

    def _physics(self):
        t, s = self.torch, self.state
        s[:, :6] = .9 * s[:, :6] + .1 * t.randn(self.num_envs, 6, generator=self.g) + .02 * self.term.vel_command_b.repeat(1, 2)
        s[:, 6:8] = .95 * s[:, 6:8] + .01 * t.randn(self.num_envs, 2, generator=self.g)
        s[:, 9:21] = .5 * s[:, 9:21] + .1 * self.action_manager.action
        self.episode_length_buf += 1

    def _terminate(self):
        self.reset_time_outs = self.episode_length_buf >= 1000
        self.reset_terminated = (self.torch.rand(self.num_envs, generator=self.g) < 2e-4) & ~self.reset_time_outs
        self.reset_buf = self.reset_terminated | self.reset_time_outs

    def _reward(self, dt):
        self.reward_buf = self.torch.zeros(self.num_envs)

    def _reset_idx(self, ids):
        self.state[ids] = 0
        self.state[ids, 8] = -1
        self.episode_length_buf[ids] = 0
        self.reset_terminated = self.reset_terminated.clone()
        self.term.vel_command_b[ids] = self.torch.rand(len(ids), 3)          # the simulator draws its own command: must be overwritten

    def reset(self):
        self.obs_buf = self._observe()
        return self.obs_buf, {}

    def close(self):
        pass


class Wrapper:
    def __init__(self, env, clip_actions=None):
        self.env, self.clip_actions, self.num_envs = env, clip_actions, env.num_envs
        env.reset()

    unwrapped = property(lambda self: self.env)

    def get_observations(self):
        return dict(self.env._observe())

    def step(self, a):
        obs, r, term, out, x = self.env.step(a.clamp(-self.clip_actions, self.clip_actions))
        return dict(obs), r, (term | out).long(), x

    def close(self):
        self.env.close()


def collect(monkeypatch, out, arm, seed, plan=None, N=128, T=1100, extra=()):
    """Run rsl_rl/go2_live_collector.py as __main__ with the real recorder on the stand-in simulator."""
    import torch
    runners = pytest.importorskip("rsl_rl.runners")
    def module(name, **kw):
        m = ModuleType(name)
        m.__dict__.update(kw)
        monkeypatch.setitem(sys.modules, name, m)
        return m

    class AppLauncher:
        def __init__(self, a):
            self.app = SimpleNamespace(close=lambda: None)

        @staticmethod
        def add_app_launcher_args(p):
            p.add_argument("--headless", action="store_true")
            p.add_argument("--device", default="cpu")

    class Term:
        def __init__(self, cfg, env):
            self._env = env

    def hydra_task_config(task, entry):
        def deco(f):
            def run():
                obs = SimpleNamespace(**{k: SimpleNamespace(enable_corruption=k == "policy") for k in
                                         ("policy", "system_state", "system_action", "system_contact", "system_termination")})
                f(SimpleNamespace(scene=SimpleNamespace(), sim=SimpleNamespace(), events=SimpleNamespace(), observations=obs,
                                  commands=SimpleNamespace(base_velocity=SimpleNamespace())),
                  SimpleNamespace(seed=0, device="cpu", class_name="FakeRunner", clip_actions=1.0, logger="tensorboard", to_dict=dict))
            return run
        return deco

    class Runner:
        def __init__(self, env, cfg, log_dir=None, device=None):
            env.get_observations()                                            # as the real runner does, before a policy exists
            net = torch.nn.Linear(48, 12)
            self.alg = SimpleNamespace(policy=net)

        def get_inference_policy(self, device=None):
            return lambda obs: 3 * self.alg.policy(obs["policy"])             # large enough to be clipped sometimes

    for n in ("isaaclab", "isaaclab.managers", "isaaclab_rl", "isaaclab_tasks", "isaaclab_tasks.utils", "mbrl", "mbrl.tasks"):
        module(n, __path__=[], RecorderTerm=Term, RecorderTermCfg=lambda class_type: SimpleNamespace(class_type=class_type))
    module("isaaclab.app", AppLauncher=AppLauncher)
    module("isaaclab.envs", ManagerBasedRLEnv=ManagerBasedRLEnv)
    module("isaaclab.managers.recorder_manager", DatasetExportMode=SimpleNamespace(EXPORT_NONE=0), RecorderManagerBaseCfg=SimpleNamespace)
    module("isaaclab_rl.rsl_rl", RslRlVecEnvWrapper=Wrapper)
    module("isaaclab_tasks.utils.hydra", hydra_task_config=hydra_task_config)
    module("gymnasium", make=lambda task, cfg, render_mode: FakeEnv(cfg))
    monkeypatch.setattr(runners, "FakeRunner", Runner, raising=False)
    monkeypatch.delitem(sys.modules, "record_pre_reset_transitions", raising=False)
    monkeypatch.syspath_prepend(str(RSL))
    d = out.parent
    if not (d / "policy.pt").exists():
        torch.manual_seed(0)
        torch.save(dict(model_state_dict=torch.nn.Linear(48, 12).state_dict()), d / "policy.pt")
    monkeypatch.setattr(sys, "argv", ["go2_live_collector.py", "--arm", arm, "--model", str(d / "wm.pt"), "--normalizer", str(d / "n.npz"),
                                      *(["--plan", str(plan)] if plan else []), "--task", "Template-Isaac-Velocity-Flat-Unitree-Go2-Start-v0",
                                      "--checkpoint", str(d / "policy.pt"), "--num_envs", str(N), "--num_steps", str(T), "--seed", str(seed),
                                      "--headless", "--out", str(out), *extra])
    runpy.run_path(str(RSL / "go2_live_collector.py"), run_name="__main__")


@pytest.fixture
def model(tmp_path):
    pytest.importorskip("rsl_rl.modules")
    from test_go2_g0 import fake_go2_wm
    stats = dict(state_mean=np.zeros(45, np.float32), state_std=np.full(45, .5, np.float32), action_mean=np.zeros(12, np.float32),
                 action_std=np.ones(12, np.float32))
    np.savez(tmp_path / "n.npz", **stats)
    fake_go2_wm(tmp_path / "wm.pt", stats)
    return tmp_path


def test_unsure_is_the_library_s_epistemic_value(model):
    import torch
    from go2_g0_replay import load_model
    g = np.random.default_rng(0)
    S, A = g.normal(0, .3, (5, 32, 45)).astype(np.float32), g.normal(0, .3, (5, 32, 12)).astype(np.float32)
    u = L.make_unsure(model / "wm.pt", model / "n.npz")
    sd = load_model(model / "wm.pt", model / "n.npz", "cpu")[0]
    sd.reset()
    with torch.no_grad():
        want = sd.forward(torch.from_numpy(S / .5), torch.from_numpy(A))[2].numpy()
    np.testing.assert_allclose(u(S, A), want, rtol=1e-5)
    np.testing.assert_allclose(u(S, A), want, rtol=1e-5)                      # no memory is carried from call to call


def test_entry_recorder_calibration_match_and_preparation(model, monkeypatch, capsys):
    d = model
    collect(monkeypatch, d / "dev.npz", "random", 1)
    assert L.main(["calibrate", "--dev", str(d / "dev.npz"), "--num-envs", "128", "--num-steps", "1100", "--out", str(d / "plan.json")]) == 0
    arms = ["none", "random", "motion", "unsure"]
    for a in arms:
        collect(monkeypatch, d / f"{a}.npz", a, 2, d / "plan.json")
    assert capsys.readouterr().out.count("[live] done") == 5
    # a short run has few changes: only the gaps that come from chance are allowed here
    code = L.main(["match", *(str(d / f"{a}.npz") for a in arms), "--model", str(d / "wm.pt"), "--normalizer", str(d / "n.npz"),
                   "--out", str(d / "match.json")])
    r = json.loads((d / "match.json").read_text())
    assert code == int(not r["equal"]) and all(" gap " in p for p in r["problems"]), r["problems"]
    q = json.loads((d / "plan.json").read_text())["quota"]
    assert [r["rows"][a]["changes"] for a in arms] == [0, q, q, q] and q > 100
    assert max(v for x in r["replay"].values() for v in x.values()) <= L.TOL["replay"] and set(r["replay"]["none"]) == set(L.SIGNALS)
    with np.load(d / "unsure.npz") as z:                                      # the policy saw the command that the recording holds
        np.testing.assert_array_equal(z["policy_observation"][..., 9:12], z["command"])
        assert set(map(tuple, z["command"].reshape(-1, 3).tolist())) <= set(map(tuple, L.COMMANDS.tolist()))
        assert json.loads(str(z["metadata"]))["live_arm"]["arm"] == "unsure"
    import go2_round0_prepare as prep
    import go2_t28_split as split
    split.write_slice(d / "unsure.npz", [0, 1, 2, 3], d / "u4.npz", "smoke", 0)
    assert prep.prepare(d / "u4.npz", d / "prepared")["counts"]["fit_rows"] > 0
    # a change that the log does not know, and a wrong value, are both found
    h, e, c, act = L.read_log(L.log_path(d / "motion.npz"))
    c2 = dict(c, fired=c["fired"].copy())
    c2["fired"][np.flatnonzero(c["fired"])[0]] = 0
    assert any("command changes" in p for p in L.check_trace(d / "motion.npz", h, e, c2, act[1:], {})[2])
    c3 = dict(c, motion=c["motion"] * 1.01)
    assert any("live values differ" in p for p in L.check_trace(d / "motion.npz", h, e, c3, act, L.make_signals())[2])
    with pytest.raises(L.Refuse, match="development seed"):
        collect(monkeypatch, d / "again.npz", "unsure", 1, d / "plan.json")
    assert not (d / "again.npz").exists() and not L.log_path(d / "again.npz").exists()
    collect(monkeypatch, d / "hard.npz", "random", 4, extra=("--commands", "hard"))
    h, e, c, act = L.read_log(L.log_path(d / "hard.npz"))
    assert h["plan"]["schedule"]["commands"] == "hard" and e["changes"] > 100
    assert L.check_trace(d / "hard.npz", h, e, c, act, L.make_signals())[2] == []
    # the pilot's readout, counted a second way
    import go2_live_pilot as P
    capsys.readouterr()
    collect(monkeypatch, d / "gentle.npz", "random", 4)
    assert P.main([str(d / "hard.npz"), str(d / "gentle.npz"), "--out", str(d / "p.json")]) == 1
    assert P.main([str(d / "gentle.npz"), str(d / "hard.npz"), "--out", str(d / "p.json")]) == 0
    x = json.loads((d / "p.json").read_text())["hard"]
    with np.load(d / "hard.npz") as z:
        falls, cmd = int((z["done"] & ~z["time_out"]).sum()), z["command"][..., :2]
        first = int((z["done"] & ~z["time_out"] & (z["episode_step"] <= 50)).sum())
        assert (x["resets"], x["starts"], x["falls_first_second"]) == (int(z["done"].sum()), z["done"].shape[1] + int(z["done"][:-1].sum()), first)
        assert x["falls_in_budget"] == pytest.approx(falls * 64 / x["robot_minutes"])
        same = ~z["done"][:-1]
    jumps = np.linalg.norm(np.diff(cmd, axis=0), axis=-1)[same]
    assert x["falls"] == falls > 0 and x["changes"] == (jumps > 1e-6).sum() == e["changes"] and x["jump_min"] >= L.JUMP - 1e-6
    np.testing.assert_allclose([x["jump_mean"], x["minutes_for_10_falls"]], [jumps[jumps > 1e-6].mean(), 128 * 1100 * .02 / 60 / falls * 10], rtol=1e-5)
    assert L.calibrate(h, e, c, 256, 2000)["schedule"]["commands"] == "hard"
    # the command ramp: the robot and its policy see the ramp, the log and the readout the asked command; same draws as without it
    import go2_exam as ex
    collect(monkeypatch, d / "ramp.npz", "random", 4, extra=("--commands", "hard", "--command-ramp", "2.0"))
    h, e, c, act = L.read_log(L.log_path(d / "ramp.npz"))
    assert L.check_trace(d / "ramp.npz", h, e, c, act, L.make_signals())[2] == [] and h["condition"]["command_ramp_m_s2"] == 2.0
    with np.load(d / "ramp.npz") as z, np.load(d / "hard.npz") as y:
        given, asked, done = z["command"], z["sim_asked_command"], z["done"]
        np.testing.assert_array_equal(z["policy_observation"][..., 9:12], given)
        assert ex.ramped(given.astype(float), asked.astype(float), done) and "sim_asked_command" not in y.files
        assert not ex.ramped(asked.astype(float), asked.astype(float), done)
        step = np.linalg.norm(np.diff(given[..., :2], axis=0), axis=-1)[~done[:-1]]
        assert 0.039 < step.max() < 0.0401 and np.linalg.norm(given[0, :, :2], axis=1).max() < 0.0401
        assert np.linalg.norm(given[1:][done[:-1]][:, :2], axis=1).max() < 0.0401            # a start begins at zero
        first = np.minimum(done.argmax(0), y["done"].argmax(0))
        assert all(np.array_equal(asked[:k, n], y["command"][:k, n]) for n, k in enumerate(np.where(first, first, 40)))
        ok = ~done
        err = np.linalg.norm(asked[..., :2].astype(float) - z["next_state"][..., :2], axis=-1)[ok].mean()
    assert P.one(d / "ramp.npz")[1]["speed_error"] == pytest.approx(err)
    (d / "reach").mkdir()
    (d / "reach/trace.npz").symlink_to(d / "ramp.npz")
    (d / "reach/trace.npz").parent.joinpath(L.log_path(d / "reach/trace.npz").name).symlink_to(L.log_path(d / "ramp.npz"))
    assert set(ex.reached(d / "reach")) == {"0", "0.5", "1", "changes"} and ex.reached(d / "reach")["changes"] > 20
    for bad in (("none", None, ()), ("random", None, ("--cmd_resample_s", "10")), ("random", d / "plan.json", ("--commands", "hard")), ("random", d / "plan.json", ("--command-ramp", "2"))):
        with pytest.raises(SystemExit):
            collect(monkeypatch, d / "bad.npz", bad[0], 3, bad[1], extra=bad[2])
