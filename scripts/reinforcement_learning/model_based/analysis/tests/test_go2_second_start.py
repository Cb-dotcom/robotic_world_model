"""E1: second imagination start set. Made-up recordings, CPU."""
import json
from pathlib import Path
import subprocess
import sys
import types

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
MB = HERE.parents[1]
for p in (str(MB), str(MB / "analysis"), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

torch = pytest.importorskip("torch")
pytest.importorskip("rsl_rl.modules")

import go2_multistage_prepare as mp  # noqa: E402
import go2_second_start as ss  # noqa: E402
from configs import Go2FlatConfig  # noqa: E402
from envs.base import BaseEnv  # noqa: E402
from pre_reset_transitions import sha256  # noqa: E402
from run_provenance import seed_everything  # noqa: E402
from test_go2_g0 import e16_npz, save  # noqa: E402
from test_go2_startup_prepare import startup_trace  # noqa: E402
from test_offline_contract import _experiment  # noqa: E402

POLICY = "ab" * 32
BASE = "e69441f"                      # the revision before the option existed
Q = 0.3905


def recording(path, seed, **meta):
    tr = startup_trace(seed=seed)
    tr["metadata"] = np.array(json.dumps(dict(json.loads(str(tr["metadata"])), checkpoint_sha256=POLICY, push_enabled=False) | meta))
    return save(path, tr)


@pytest.fixture(scope="module")
def sets(tmp_path_factory):
    d = tmp_path_factory.mktemp("start2")
    old, new = recording(d / "old.npz", 1), recording(d / "new.npz", 2)
    mp.prepare_multistage([("a", "a", old)], d / "t16")
    second = ss.prepare(new, POLICY[:12], [d / "t16" / "manifest.json", old], d / "second")
    return types.SimpleNamespace(d=d, old=old, new=new, second=second)


@pytest.fixture
def make_env(tmp_path, sets, monkeypatch):
    """The real Go2 env, trainer dataset and a small random model, warm resets and the T16-style reset bank at share Q."""
    exp, *_ = _experiment(tmp_path, legacy=False)
    with np.load(sets.d / "t16" / "reset_states.npz") as z:
        bank = z["state"], z["previous_action"]

    def make(num_envs=400):
        ec = Go2FlatConfig().environment_config.to_dict()
        exp.prepare_environment(**dict(ec, num_envs=num_envs, max_episode_length=9))
        exp.env.set_system_dynamics(exp.system_dynamics)
        exp.env.set_dataset(exp.dataset)
        exp.env.set_init_dataset(exp.dataset, 0.8)                 # the value every Go2 run uses
        return exp.env

    monkeypatch.setattr(BaseEnv, "warm_start_resets", True, raising=False)
    monkeypatch.setattr(BaseEnv, "startup_reset_share", Q)
    monkeypatch.setattr(BaseEnv, "startup_reset_raw", bank)
    return make


def rollout(env, steps=40):
    seed_everything(5)
    env.system_dynamics.reset()
    sh, ah = env.prepare_imagination()
    out, g = [sh, ah], torch.Generator().manual_seed(9)
    with torch.inference_mode():
        for _ in range(steps):
            if env.common_step_counter > 0:
                sh, ah = sh[:, -1:], ah[:, -1:]
            obs = env.get_imagination_observation(sh, ah)["policy"].clone()
            _, rew, dones, _, sh, ah, u = env.imagination_step(torch.randn(env.num_envs, 12, generator=g) * .5, sh, ah)
            out += [obs, rew, dones, sh, ah, u]
    return [x.clone() for x in out] + [torch.get_rng_state()]


def test_option_off_is_identical_to_the_revision_before_it(make_env, monkeypatch):
    src = subprocess.run(["git", "-C", str(MB), "show", f"{BASE}:./envs/base.py"], capture_output=True, text=True)
    if src.returncode:
        pytest.skip(f"revision {BASE} is not in this clone")
    before = types.ModuleType("base_before")
    exec(compile(src.stdout, "base_before.py", "exec"), before.__dict__)
    assert not hasattr(before.BaseEnv, "_second_start_mix")
    now = rollout(make_env())
    for name, f in vars(before.BaseEnv).items():
        if isinstance(f, types.FunctionType):
            monkeypatch.setattr(BaseEnv, name, f)
    old = rollout(make_env())
    assert len(now) == len(old) and all(torch.equal(a, b) for a, b in zip(now, old))
    assert sum(int(x.sum()) for x in now[4:-1:6]) > 400            # many resets were compared


def test_half_of_all_starts_come_from_the_new_set(make_env, sets, monkeypatch):
    monkeypatch.setattr(BaseEnv, "second_start", sets.second)
    env = make_env()
    norm = lambda s: env.dataset.normalize(torch.as_tensor(s), None)[0].reshape(len(s), -1)
    key = lambda x: {r.numpy().tobytes() for r in x}
    hist_new, reset_new = key(norm(sets.second["state"][sets.second["starts"] + 31])), key(norm(sets.second["reset_state"]))
    hist_old = key(env.dataset.state_data[:, 31])
    reset_old = key(norm(np.float32(BaseEnv.startup_reset_raw[0])))
    seen = dict(first_fill=[0, 0], resets=[0, 0], resets_at_a_reset_state=[0, 0])

    def look(rows, hidden=None):
        for i, r in enumerate(rows):
            k = r.numpy().tobytes()
            at_reset, new = k in reset_new or k in reset_old, k in hist_new or k in reset_new
            assert new or k in hist_old or k in reset_old
            for n in ["first_fill"] if hidden is None else ["resets"] + ["resets_at_a_reset_state"] * at_reset:
                seen[n][0] += 1
                seen[n][1] += new
            if hidden is not None:                                # zero memory exactly at a reset state, as for T16
                assert bool((hidden[:, i] == 0).all()) == at_reset
    out = rollout_with_resets(env, look)
    assert env.second_start_counts == seen                        # the counts are what really happened
    n = seen["resets"][0]
    assert n > 1500 and out[0].shape[1] == 32
    for total, new in seen.values():
        assert abs(new / total - 0.5) < 4 * 0.5 / total ** 0.5
    assert abs(seen["resets_at_a_reset_state"][0] / n - Q) < 4 * (Q * (1 - Q) / n) ** 0.5       # q keeps its meaning


def rollout_with_resets(env, look):
    original = env._reset_imagination_history

    def watched(ids, sh, ah):
        sh, ah = original(ids, sh, ah)
        look(sh[ids, -1], env.system_dynamics.state_base.memory.hidden_states[:, ids])
        return sh, ah
    env._reset_imagination_history = watched
    out = rollout(env)
    look(out[0][:, -1])
    return out


def test_histories_never_cross_an_episode_end_and_match_the_recording(sets):
    s = sets.second
    ends = pd_rows(sets.d / "second")[:, -1]
    assert len(s["starts"]) and all(not ends[i:i + 39].any() for i in s["starts"])
    assert len(s["starts"]) == sum(not ends[i:i + 39].any() for i in range(len(ends) - 39))
    assert np.all(s["reset_state"][:, 33:45] == 0) and not (sets.d / "second" / "segments").exists()


def pd_rows(folder):
    n = json.loads((folder / "start_data" / "start_data.json").read_text())["files"]
    return np.concatenate([np.loadtxt(folder / "start_data" / f"state_action_data_{i}.csv", delimiter=",", ndmin=2) for i in range(n)])


def test_refusals_of_the_preparation(sets, tmp_path):
    d, ok = sets.d, [sets.old]

    def refused(match, rec=sets.new, policy=POLICY, trained=ok):
        with pytest.raises(ValueError, match=match):
            ss.prepare(rec, policy, trained, tmp_path / "out")
        assert not (tmp_path / "out" / ss.RECORD).exists()
    refused("trained on this recording", rec=sets.old, trained=[d / "t16" / "manifest.json"])
    refused("trained on this recording", trained=[sets.old, sets.new])
    (tmp_path / "list.txt").write_text(f"{sha256(sets.new)}  new.npz\n")
    refused("trained on this recording", trained=[tmp_path / "list.txt"])
    (tmp_path / "list.txt").write_text("nothing\n")
    refused("no sha256", trained=[tmp_path / "list.txt"])
    refused("--trained-on is needed", trained=[])
    refused("not the start policy", policy="cd" * 32)
    refused("pushes were on", rec=recording(tmp_path / "push.npz", 3, push_enabled=True))
    refused("ANYmal recording", rec=recording(tmp_path / "a.npz", 3, task="Velocity-Anymal-D"))
    for word in ("t15", "holdout", "sealed", "anymal"):
        refused("refused", rec=tmp_path / word / "x.npz")
    tr = dict(np.load(sets.new))
    refused("wrong contact", rec=save(tmp_path / "c.npz", tr | dict(contact=tr["contact"][..., :7])))
    refused("Invalid state/action shapes", rec=save(tmp_path / "s.npz", tr | dict(action=tr["action"][..., :11])))
    bad = tr["contact"].copy()
    bad[3, 1, 0] = np.nan
    refused("Non-finite", rec=save(tmp_path / "n.npz", tr | dict(contact=bad)))
    # a re-saved recording has another hash, but its rows give it away
    part = save(tmp_path / "part.npz", {k: v if k == "metadata" else v[:, :2] for k, v in tr.items()}
                | dict(metadata=np.array(json.dumps(json.loads(str(tr["metadata"])) | dict(verified_terminal_rows=int(tr["done"][:, :2].sum()))))))
    refused("held-out rows found", trained=[part])


def test_the_loader_refuses_a_changed_or_broken_set(sets, tmp_path):
    import shutil

    def broken(name, change, rehash, match):
        d = tmp_path / name
        shutil.copytree(sets.d / "second", d)
        change(d)
        if rehash:
            rec = json.loads((d / ss.RECORD).read_text())
            rec["files"] = {n: sha256(d / n) for n in rec["files"]}
            (d / ss.RECORD).write_text(json.dumps(rec))
        with pytest.raises(ValueError, match=match):
            ss.load(d)

    csv = "start_data/state_action_data_0.csv"

    def edit(fn):
        def change(d):
            a = np.loadtxt(d / csv, delimiter=",", ndmin=2)
            np.savetxt(d / csv, fn(a), delimiter=",")
        return change

    def nan(a):
        a[2, 5] = np.nan
        return a
    resets = lambda s, a: lambda d: np.savez(d / "reset_states.npz", state=s, previous_action=a)
    broken("changed", edit(nan), False, "changed since")
    broken("nan", edit(nan), True, "non-finite")
    broken("narrow", edit(lambda a: a[:, :65]), True, "66 columns")
    broken("extra", lambda d: (d / "start_data/state_action_data_99.csv").write_text("1\n"), False, "files differ")
    broken("empty", resets(np.zeros((0, 45)), np.zeros((0, 12))), True, "reset_states.npz")
    broken("width", resets(np.zeros((3, 44)), np.zeros((3, 12))), True, "reset_states.npz")


def test_a_real_training_records_the_set_and_the_share(sets, tmp_path, monkeypatch):
    """e1_train.py to the end of a tiny PPO run, with the option and without it; T16's files stay unchanged."""
    import e1_train
    import train as T
    (tmp_path / "wm").mkdir()
    _, _, _, cfg = _experiment(tmp_path / "wm", legacy=False)
    cfg.environment_config.max_episode_length = 5
    cfg.policy_architecture_config.actor_hidden_dims = cfg.policy_architecture_config.critic_hidden_dims = [8]
    resolved = Go2FlatConfig()
    for part in ("model_architecture_config", "policy_architecture_config", "environment_config"):
        setattr(resolved, part, getattr(cfg, part))
    resolved.model_architecture_config.architecture_config = dict(
        resolved.model_architecture_config.architecture_config, rnn_hidden_size=16, state_mean_shape=[8],
        state_logstd_shape=[8], contact_shape=[8], termination_shape=[8])
    resolved.experiment_config.device = "cpu"
    resolved.data_config.num_eval_trajectories, resolved.data_config.len_eval_trajectory = 2, 32
    run = T.run

    def tiny(c):
        c.environment_config.num_envs, c.policy_training_config.num_steps_per_env = 16, 12
        c.policy_algorithm_config.num_learning_epochs = c.policy_algorithm_config.num_mini_batches = 1
        return run(c)
    monkeypatch.setattr(T, "run", tiny)
    monkeypatch.setattr(T, "resolve_task_config", lambda task: resolved)
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.chdir(tmp_path)
    for k, v in dict(second_start=None, startup_reset_raw=None, startup_reset_share=0.0, warm_start_resets=False,
                     only_positive_rewards=False, alive_bonus=0.0).items():
        monkeypatch.setattr(BaseEnv, k, v, raising=False)
    t16 = {f: sha256(f) for f in (sets.d / "t16").rglob("*") if f.is_file()}
    asset, _, _ = e16_npz(tmp_path)
    args = ["--wm-checkpoint", str(tmp_path / "wm" / "wm.pt"), "--reward-contract", "s2", "--asset-trace", str(asset),
            "--start-data", str(sets.d / "t16" / "start_data"), "--max-iterations", "2"]
    bank = ["--startup-resets", str(sets.d / "t16" / "reset_states.npz"), "--startup-share", str(Q)]
    option = ["--second-start-set", str(sets.d / "second")]
    lane = lambda n: ["paper_warm", str(n), "go2_flat", "--seed", "1000"]
    try:
        e1_train.main(args + bank + lane(9101))
        monkeypatch.setattr(T, "run", tiny)
        monkeypatch.setattr(T, "resolve_task_config", lambda task: resolved)
        e1_train.main(args + bank + option + lane(9102))
        with pytest.raises(SystemExit, match="needs --start-data and --startup-resets"):
            e1_train.main(args + option + lane(9103))
    finally:
        T.wandb.finish()
    records = {json.loads(f.read_text())["run_num"]: f for f in tmp_path.rglob("run_args.json")}
    off, on = (json.loads(records[n].read_text())["args"] for n in (9101, 9102))
    assert not any("second" in k for k in off) and not (records[9101].parent / "second_start_share.json").exists()
    want = sha256(sets.d / "second" / ss.RECORD)
    assert on["second_start_sha256"] == want and on["second_start_recording_sha256"] == sha256(sets.new)
    share = json.loads((records[9102].parent / "second_start_share.json").read_text())
    assert share["second_start_sha256"] == want and share["planned_share"] == 0.5
    assert share["counts"]["first_fill"][0] == 16 and share["starts"] == 16 + share["counts"]["resets"][0] > 48
    assert share["realized_share"] == share["from_new_set"] / share["starts"]
    assert t16 == {f: sha256(f) for f in t16}
