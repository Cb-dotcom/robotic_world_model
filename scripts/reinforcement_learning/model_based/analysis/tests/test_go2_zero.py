"""Go2 from random weights in H24 (23 Dec 2026): the recorder counts right and changes no training, the start data is rebuilt
file for file, the model test starts at resets, the readings follow their limits, and the launcher keeps its guards. CPU,
made-up data, stand-ins for the GPU, the simulator and the trainer."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

MB = Path(__file__).resolve().parents[2]
for p in (str(MB), str(MB / "analysis"), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

pytest.importorskip("rsl_rl.modules")
torch = pytest.importorskip("torch")

import go2_multistage_prepare as mp  # noqa: E402
import go2_start_data_from_segments as sd  # noqa: E402
import go2_zero_eval as ev  # noqa: E402
from imagination_recorder import ImaginationRecorder  # noqa: E402
from test_go2_g0 import e16_npz, fake_go2_wm, restore_go2_class, save  # noqa: E402,F401
from test_go2_startup_prepare import startup_trace  # noqa: E402

BASE = "48c7dee"                                          # the commit before the recorder


# ------------------------------------------------------------------------------------------------- recorder
class ScriptedEnv:
    """Four robots; every step's stops, time-outs, tilts and reset kinds are written down in the test."""
    num_envs, device, _step_dt, uncertainty_penalty_weight, warm_start_resets = 4, "cpu", 0.02, -1.0, True

    def __init__(self, script):
        self.script, self.t = script, 0
        self.base_velocity = torch.tensor([[1.0, 0, 0]] * 4)

    def _f1_on(self):
        return False

    def _compute_imagination_reward_terms(self, states, *args):
        self.imagination_reward_per_step = {"track_lin_vel_xy_exp": torch.full((4,), 0.5)}

    def _startup_mask(self, n):
        return torch.tensor(self.script[self.t]["reset"], dtype=torch.bool)

    def _reset_imagination_history(self, ids, *args):
        self._startup_mask(len(ids))

    def imagination_step(self):
        s = self.script[self.t]
        g = torch.tensor([[0.0, 0, -1]] * 4)
        g[s.get("tilt", [])] = torch.tensor([0.0, 0.8, -0.6])          # 53 degrees
        g[s.get("over", [])] = torch.tensor([0.0, 0.9, -0.4])          # 66 degrees
        self._compute_imagination_reward_terms(dict(projected_gravity=g, base_lin_vel=torch.tensor([[0.0, 0.25, 9]] * 4)))
        self.epistemic_uncertainty = torch.full((4,), float(self.t))
        fall, out = torch.zeros(4, dtype=torch.bool), torch.zeros(4, dtype=torch.bool)
        fall[s.get("fall", [])], out[s.get("out", [])] = True, True
        ids = (fall | out).nonzero().squeeze(-1)
        if len(ids):
            self._reset_imagination_history(ids)
        self.t += 1
        self.episode_length_buf = torch.where(fall | out, 0, self.episode_length_buf + 1)
        return None, None, (fall | out).long(), {"time_outs": out}


def test_recorder_counts_by_hand(tmp_path):
    env = ScriptedEnv([dict(tilt=[0, 1]), dict(over=[0], fall=[0], out=[2], reset=[True, False]),
                       dict(tilt=[1]), dict(fall=[0, 1, 3], out=[3], reset=[False, True, True])])
    env._step_dt, env.episode_length_buf = 0.02, torch.tensor([49, 49, 0, 49])       # robot 1 falls in step 53, robots 0 and 3 early or not
    rec = ImaginationRecorder(env, tmp_path / "log.jsonl")
    for update in range(2):
        with torch.inference_mode():
            env.imagination_step()
            env.imagination_step()
        rec.write(update)
    a, b = (json.loads(x) for x in (tmp_path / "log.jsonl").read_text().splitlines())
    get = lambda r, k: tuple(r[f"{k}_{c}"] for c in ("seconds", "episodes", "falls", "tilt45", "tilt45_falls"))
    assert get(a, "history") == (0.16, 2, 1, 2, 1) and get(a, "reset") == get(a, "cold") == (0, 0, 0, 0, 0)
    # robot 0 now runs from a recorded reset; robot 1 tilted in update 0 already: not counted again, but its fall is
    # ages at the falls: robot 0 step 51 (later), then 2 (first second); robot 1 step 53; robot 3 step 53
    early = lambda r: [r[f"{k}_falls_early"] for k in ("history", "reset", "cold")]
    assert early(a) == [0, 0, 0] and early(b) == [0, 1, 0]
    assert [[r[f"history_tilt60{x}"] for x in ("", "_falls")] for r in (a, b)] == [[1, 1], [0, 0]]    # robot 1 stays under 60
    assert get(b, "reset") == (0.04, 1, 1, 0, 0) and get(b, "history") == (0.12, 2, 1, 0, 1)
    assert (a["tracking"], a["speed_ratio"], a["uncertainty"], b["uncertainty"]) == (0.5, 0.25, 0.5, 2.5)
    assert b["penalty_per_step"] == pytest.approx(-0.05) and "gpu_peak_mib" not in a
    assert rec.kind.tolist() == [0, 1, 0, 1]


DRIVER = """
import sys
mb, asset, wm, start, resets, steps = sys.argv[1:7]
sys.path[:0] = [mb, mb + "/analysis"]
import torch, train as T, e1_train
torch.set_num_threads(4)
real = T.run
def small(cfg):
    cfg.experiment_config.device = "cpu"
    cfg.environment_config.num_envs, cfg.policy_training_config.num_steps_per_env = 16, int(steps)
    cfg.policy_training_config.save_interval = 2
    real(cfg)
T.run = small
e1_train.main(["--wm-checkpoint", wm, "--penalty-weight", "-1.0", "--reward-contract", "s2", "--asset-trace", asset, "--start-data", start,
               "--startup-resets", resets, "--startup-share", "0.4", "--lazy-start-data", "--max-iterations", "3",
               "paper_warm", "7", "go2_flat", "--seed", "1000", *sys.argv[7:]])
"""


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """A made-up T16 pool (two normal-floor and two x0.30 recordings), a random world model and the reward trace."""
    d = tmp_path_factory.mktemp("zero")
    tags = ("f100k1", "f030k1", "f100k2", "f030k2")
    recs = [save(d / f"{t}.npz", startup_trace(seed=10 + i)) for i, t in enumerate(tags)]
    mp.prepare_multistage([(t, t, r) for t, r in zip(tags, recs)], d / "t16", normalizer="fresh")
    with np.load(d / "t16/go2_norm.npz") as z:
        fake_go2_wm(d / "wm.pt", {k: z[k] for k in z.files})
    e16_npz(d)
    return d


def test_training_is_the_same_with_and_without_the_recorder_and_as_before(data, tmp_path):
    old = tmp_path / "old"
    old.mkdir()
    tar = subprocess.run(["git", "-C", str(MB), "archive", BASE, "."], capture_output=True)
    if tar.returncode:
        pytest.skip(f"commit {BASE} is not in this repository")
    subprocess.run(["tar", "-x", "-C", str(old)], input=tar.stdout, check=True)
    (tmp_path / "driver.py").write_text(DRIVER)
    (tmp_path / "updates").write_text("3\n")               # planned for 9 updates, ended after 3: must equal a run planned for 3
    jobs = {}
    for name, mb, extra in (("before", old, []), ("off", MB, []), ("on", MB, ["--record-imagination"]),
                            ("stopped", MB, ["--max-iterations", "9", "--stop-file", str(tmp_path / "updates")]),
                            ("longer", MB, ["--max-iterations", "6"])):       # not ended early: its update 3 must be the same
        (tmp_path / name).mkdir()
        jobs[name] = subprocess.Popen(
            [sys.executable, str(tmp_path / "driver.py"), str(mb), str(data / "e16.npz"), str(data / "wm.pt"), str(data / "t16/start_data"),
             str(data / "t16/reset_states.npz"), "30", *extra], cwd=tmp_path / name, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            env=dict(os.environ, WANDB_MODE="disabled", CUDA_VISIBLE_DEVICES=""))
    got = {}
    for name, job in jobs.items():
        text = job.communicate(timeout=300)[0]
        assert job.returncode == 0, text[-3000:]
        run = next((tmp_path / name).glob("logs/offline/go2_flat/*_7"))
        args = json.loads((run / "run_args.json").read_text())["args"]
        got[name] = run, [torch.load(run / f"policy_{i}.pt", weights_only=False) for i in (0, 2)], args
    for name in ("off", "on", "stopped", "longer"):
        for a, b in zip(got["before"][1], got[name][1]):
            assert all(torch.equal(a["model_state_dict"][k], b["model_state_dict"][k]) for k in a["model_state_dict"])
            assert a["optimizer_state_dict"]["param_groups"] == b["optimizer_state_dict"]["param_groups"]          # the learning rate too
            for i, s in a["optimizer_state_dict"]["state"].items():
                assert all(torch.equal(torch.as_tensor(v), torch.as_tensor(b["optimizer_state_dict"]["state"][i][k])) for k, v in s.items())
    assert got["off"][2] == got["before"][2] and got["on"][2] == dict(got["off"][2], record_imagination=True)
    assert {p.name for p in got["stopped"][0].glob("policy_*")} == {p.name for p in got["off"][0].glob("policy_*")} == {"policy_0.pt", "policy_2.pt"}
    assert sorted(p.name for p in got["off"][0].iterdir()) == sorted(p.name for p in got["before"][0].iterdir())
    log = [json.loads(x) for x in (got["on"][0] / "imagination_log.jsonl").read_text().splitlines()]
    assert [r["iteration"] for r in log] == [0, 1, 2] and all(0 <= r["tracking"] <= 1 for r in log)
    for r in log:
        assert sum(r[f"{k}_seconds"] for k in ("history", "reset", "cold")) == pytest.approx(16 * 30 * 0.02) == r["seconds"]
        assert r["cold_seconds"] == 0 and r["penalty_per_step"] == pytest.approx(-0.02 * r["uncertainty"])
    assert sum(r["history_falls"] + r["reset_falls"] for r in log) > 0 and sum(r["reset_seconds"] for r in log) > 0


# ----------------------------------------------------------------------------------------------- start data
def test_start_data_is_rebuilt_file_for_file(data, tmp_path):
    seg = tmp_path / "pool"                                 # the copied pool: T16's segments and one more recording
    seg.mkdir()
    for f in (data / "t16/segments").iterdir():
        (seg / f.name).write_bytes(f.read_bytes())
    (seg / "o1_env000_r00000.csv").write_text("0\n")
    (seg / "manifest.csv").write_text((seg / "manifest.csv").read_text() + "o1_env000_r00000,1,1,1\n")
    r = sd.rebuild(data / "t16", seg, tmp_path / "out")
    a, b = data / "t16/start_data", tmp_path / "out/start_data"
    assert sorted(p.name for p in a.iterdir()) == sorted(p.name for p in b.iterdir()) and r["start_files"] > 4
    assert all((b / p.name).read_bytes() == p.read_bytes() for p in a.iterdir())
    with pytest.raises(FileExistsError):
        sd.rebuild(data / "t16", seg, tmp_path / "out")
    with pytest.raises(ValueError, match="refused"):
        sd.rebuild(data / "t16", seg, tmp_path / "t15_out")
    name = next(p for p in seg.iterdir() if p.name.startswith("f030k2"))
    good = name.read_text()
    x = np.loadtxt(name, delimiter=",", ndmin=2)
    x[1, 3] += 0.5
    np.savetxt(name, x, delimiter=",", fmt="%.9g")
    with pytest.raises(ValueError, match="normalizer"):     # one changed value inside an episode
        sd.rebuild(data / "t16", seg, tmp_path / "bad1")
    x[0, 3] += 0.5
    np.savetxt(name, x, delimiter=",", fmt="%.9g")
    with pytest.raises(ValueError, match="reset state"):
        sd.rebuild(data / "t16", seg, tmp_path / "bad2")
    name.write_text(good)
    lines = (seg / "manifest.csv").read_text().splitlines()
    (seg / "manifest.csv").write_text("\n".join([lines[0], lines[2], lines[1], *lines[3:]]) + "\n")
    with pytest.raises(ValueError, match="segment list"):
        sd.rebuild(data / "t16", seg, tmp_path / "bad3")


# --------------------------------------------------------------------------------------- inputs, model test
def test_inputs_are_checked(data, tmp_path):
    sha = sd.sha256(data / "wm.pt")
    sd.rebuild(data / "t16", data / "t16/segments", tmp_path / "in")
    start = tmp_path / "in/start_data"
    check = lambda asset=data / "e16.npz", h24=sha[:12], pin=None: ev.check_inputs(
        data / "wm.pt", data / "t16", start, asset, data / "e16.npz", h24, pin or sd.sha256(asset))
    assert check().startswith("INPUTS OK")
    with pytest.raises(ValueError, match="is not H24"):
        check(h24="0" * 12)
    with pytest.raises(ValueError, match="not the pinned asset"):
        check(pin=ev.ASSET_SHA)
    with np.load(data / "e16.npz") as z:
        meta = json.loads(str(z["metadata"]))

    def trace(name, **change):
        m = {k: v for k, v in dict(meta, **change).items() if v is not None}
        np.savez(tmp_path / name, metadata=np.array(json.dumps(m)))
        return tmp_path / name
    with pytest.raises(ValueError, match="no reward terms"):          # pose and limits alone would pass unchecked in training
        check(trace("pose_only.npz", reward_names=None))
    with pytest.raises(ValueError, match="does not match the trace"):
        check(trace("weights.npz", reward_weights=dict(meta["reward_weights"], energy=-1.0)))
    with pytest.raises(ValueError, match="default pose"):
        check(trace("pose.npz", default_joint_pos=[0.0] * 12))
    f = start / "state_action_data_1.csv"
    f.write_text(f.read_text() + "\n")
    with pytest.raises(ValueError, match="start file changed"):
        check()


@pytest.mark.parametrize("kind", ["history", "reset"])
def test_model_test_starts_on_the_normal_floor(data, tmp_path, kind):
    from policy_loop import save_actor
    sd.rebuild(data / "t16", data / "t16/segments", tmp_path / "in")
    start = tmp_path / "in/start_data"
    exp = ev.build(data / "wm.pt", data / "t16", start, data / "e16.npz", envs=8, device="cpu")
    ev.set_starts(exp.env, "reset")                                                     # a switch leaves nothing behind
    ev.set_starts(exp.env, kind)
    with np.load(data / "t16/reset_states.npz") as z:
        normal = z["state"][np.isin(z["source"], [0, 2])]
    if kind == "history":
        rows = lambda t: np.concatenate([np.loadtxt(p, delimiter=",", ndmin=2)[:, :45] for p in sorted((data / "t16" / t / "segments").glob("f*.csv"))])
        normal, other = (np.concatenate([rows(t) for t in ts]) for ts in (("f100k1", "f100k2"), ("f030k1", "f030k2")))
        got = exp.dataset.denormalize(exp.dataset.state_data[torch.arange(len(exp.dataset))][:, 31], None)[0].numpy()
        assert all(np.abs(normal - x).max(1).min() < 1e-4 < np.abs(other - x).max(1).min() for x in got[::25]) and len(got) > 100
    env, seen = exp.env, []
    forward = exp.system_dynamics.forward

    def spy(s, a, ids):
        fresh = env.episode_length_buf == 0
        seen.append((s.shape[1], fresh.clone(), exp.dataset.denormalize(s[:, -1], None)[0][fresh], env.base_velocity.clone()))
        return forward(s, a, ids)
    exp.system_dynamics.forward = spy
    env._parse_terminations = lambda t: torch.zeros(len(t), dtype=torch.bool)       # only time-outs: 256-step episodes
    from go2_imagination_probe import imagination_stats
    from policy_loop import Policy
    r = imagination_stats(exp, Policy(save_actor(tmp_path / "p.pt")), 520, 3)
    assert r["terminations"] == 0 and r["time_outs"] == 16 and [n for n, *_ in seen] == [32 if kind == "history" else 1] + [1] * 519
    assert [i for i, (_, f, *_) in enumerate(seen) if f.any()] == [0, 256, 512] and all(f.all() == f.any() for _, f, *_ in seen)
    for _, fresh, starts, _ in seen:
        for x in starts:
            assert np.abs(normal - x.numpy()).max(1).min() < 1e-4
    for a, b in ((0, 256), (256, 512)):                                                # one command per episode
        assert all(torch.equal(seen[a][3], c) for *_, c in seen[a:b]) and not torch.equal(seen[a][3], seen[b][3])
    assert not hasattr(type(env), "startup_reset_raw") or type(env).startup_reset_raw is None    # nothing left on the class
    res = ev.test_in_model({"pen0_2499": tmp_path / "p.pt"}, tmp_path / "model.json", data / "wm.pt", data / "t16",
                           start, data / "e16.npz", envs=4, steps=20, device="cpu")
    assert json.loads((tmp_path / "model.json").read_text())["walkers"].keys() == res.keys() and res["pen0_2499"]["history"] != res["pen0_2499"]["reset"]
    assert all(r["falls_early"] + r["falls_late"] == r["terminations"] for r in (res["pen0_2499"][k] for k in ("history", "reset")))


# -------------------------------------------------------------------------------------------------- report
def walker(ts=0.9, tm=0.9, fs=40, fm=5, vs=0.9):
    return dict(track_sim=ts, track_model=tm, falls_sim=fs, falls_model=fm, speed_sim=vs, speed_model=0.9, uncertainty=1.0, seconds=20971.52)


def answers(pen1=(), pen0=(), updates=2500, s2=(True, "")):
    fill = lambda x: [walker(**k) for k in x] + [walker()] * (3 - len(x))
    return [a for _, a in ev.readings(dict(pen1=fill(pen1), pen0=fill(pen0)), updates, s2)]


def test_readings_follow_the_limits():
    assert answers() == ["NO", "YES", "NO", "NO"]
    abuse = dict(ts=0.499, tm=0.80)
    assert answers(pen0=[abuse] * 3)[0] == "YES" and answers(pen0=[abuse] * 2)[0].startswith("NOT FOR ALL THREE (2 of 3)")
    assert answers(pen0=[dict(ts=0.5, tm=0.9)] * 3)[0] == answers(pen0=[dict(ts=0.4, tm=0.79)] * 3)[0] == "NO"
    assert answers(pen1=[abuse] * 3)[0] == "NO"                                              # the arm with the penalty does not count
    assert answers(pen1=[dict(fs=20, fm=5)] * 3)[1] == "YES" and answers(pen1=[dict(fs=20, fm=6)] * 3)[1] == "NO"
    assert answers(pen1=[dict(fs=19, fm=0)])[1].startswith("NOT DECIDED (1 of 3")
    assert answers(pen1=[dict(ts=0.8, tm=0.86)] * 3)[1] == answers(pen1=[dict(ts=0.86, tm=0.8)] * 3)[1] == "NO"
    assert answers(pen0=[dict(vs=0.29)] * 3)[2:] == ["NO", "YES"] and answers(pen0=[dict(vs=0.30)] * 3)[3] == "NO"
    assert answers(pen1=[dict(vs=0.79)] * 3)[-1].startswith("today's model did not teach")
    for n in (1000, 1500):
        assert answers(pen1=[dict(vs=0.79)] * 3, updates=n)[-1] == f"NOT DECIDED, MAYBE TOO SHORT ({n} of 2500 updates)"
    assert len(answers(updates=1000)) == 4                                                   # it walks: no such line
    with pytest.raises(ValueError, match="three are needed"):
        ev.readings(dict(pen1=[walker()] * 3, pen0=[walker()] * 2), 2500)


def test_s2_decides_whether_reading_2_is_allowed():
    assert ev.s2_check((18, 16785.0), (3, 12160.0))[0] and not ev.s2_check((18, 16785.0), (2, 12160.0))[0]
    assert ev.s2_check()[0] and "1.07 times per 1,000 s in the model and 0.49 in the simulator" in ev.s2_check()[1]     # the counted numbers
    assert not ev.s2_check((1, 100.0), (0, 100.0))[0] and not ev.s2_check((1, 100.0), None)[0]
    assert answers(s2=(False, "why"))[1] == "NOT DECIDED for every walker (why)" and answers(s2=None)[1].startswith("YES")
    assert answers(s2=(False, "why"))[::2] == answers()[::2]                                # the other readings stay


def test_falls_of_the_first_second_are_split():
    rows = [dict(fall="True", length="50"), dict(fall="True", length="51"), dict(fall="False", length="256"), dict(fall="False", length="10")]
    want = dict(falls_early=1, falls_late=1, seconds_late=pytest.approx((1 + 206) * 0.02))
    assert ev.split_falls(rows) == ev.split_falls([dict(fall=r["fall"] == "True", length=int(r["length"])) for r in rows]) == want


def write_results(folder, updates=2500, **change):
    """What the training, the simulator test and the model test leave in the run folder."""
    model = {}
    for arm in ev.ARMS:
        for it in (*((2400, 2450, 2500) if updates > 2500 else ()), updates - 100, updates - 50, updates - 1):
            ck = str(folder / f"{arm}/policy_{it}.pt")
            model[f"{arm}_{it}"] = dict(
                policy=ck, reset=dict(track_per_step=0.1, terminations=99, falls_early=90, falls_late=9, seconds_late=9e3, speed_ratio=0.1),
                history=dict(track_per_step=0.9, terminations=22, falls_early=20, falls_late=2, seconds_late=1e4, speed_ratio=0.95, mean_disagreement=0.7, seconds=20971.52))
            sim = dict(checkpoint=ck, seed=180, episode_length_s=5.12, command_resampling_time_range_s=[10.0, 10.0], friction_shift=None,
                       push_robot=dict(enabled=False),
                       summary=dict(track_per_step=0.88, falls=30, speed_ratio=0.9, exposure_s=20971.52))
            (folder / f"sim_{arm}_{it}.csv").write_text("fall,length\n" + "True,20\n" * 5 + "True,200\n" * 25 + "False,256\n" * 9)
            (folder / f"sim_{arm}_{it}_summary.json").write_text(json.dumps(dict(sim, **change)))
        kinds = {f"{k}_{c}": 1 for k in ("history", "reset", "cold") for c in ("episodes", "falls", "falls_early", "tilt45", "tilt45_falls", "tilt60", "tilt60_falls", "seconds")}
        (folder / f"{arm}_imagination.jsonl").write_text("".join(
            json.dumps(dict(iteration=i, tracking=0.5, speed_ratio=None, uncertainty=i / 10, **kinds)) + "\n" for i in range(updates)))
    (folder / "model.json").write_text(json.dumps(dict(walkers=model)))


def test_report(tmp_path):
    write_results(tmp_path)
    text = "\n".join(ev.report(tmp_path))
    assert "2. Do falls stay missing with the penalty? YES" in text and "SEEN ONCE" in text
    r = json.loads((tmp_path / "result.json").read_text())
    assert r["updates"] == 2500 and [r["rows"]["2500"]["pen0"][0][k] for k in ("early_sim", "falls_sim", "early_model", "falls_model")] == [5, 25, 20, 2]
    write_results(tmp_path, 1500)                               # 25 later real falls: decided; the short length is in the report
    text = "\n".join(ev.report(tmp_path))
    assert "1500 updates per arm" in text and "2. Do falls stay missing with the penalty? YES" in text
    write_results(tmp_path, 5000)                               # two readings, each from its own three walkers
    for it in (2400, 2450, 2500):
        f = tmp_path / f"sim_pen1_{it}_summary.json"
        f.write_text(f.read_text().replace('"speed_ratio": 0.9', '"speed_ratio": 0.2'))
    text = "\n".join(ev.report(tmp_path))
    assert "at 2500 updates: NO, at 5000 updates: YES" in text and text.count("2. Do falls stay missing with the penalty? YES") == 2
    r = json.loads((tmp_path / "result.json").read_text())
    assert [r["readings"][n]["3. Does it stand still (penalty 1)?"] for n in ("2500", "5000")] == ["YES", "NO"]
    (tmp_path / "pen0_imagination.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="different lengths"):
        ev.report(tmp_path)
    for change in (dict(episode_length_s=20.0), dict(push_robot=dict(enabled=True)), dict(friction_shift=dict(factor=0.3)),
                   dict(command_resampling_time_range_s=[2.0, 2.0]), dict(checkpoint="/other.pt"), dict(seed=181)):
        write_results(tmp_path, **change)
        with pytest.raises(ValueError):
            ev.report(tmp_path)


def test_stage_table_counts_stops_past_45_and_60(tmp_path):
    zero = {f"{k}_{c}": 0 for k in ("history", "reset", "cold") for c in ("falls", "falls_early", "seconds", "tilt45", "tilt45_falls", "tilt60", "tilt60_falls")}
    rec = lambda i: dict(zero, iteration=i, tracking=0.5, speed_ratio=0.5, uncertainty=1.0, history_tilt45=3, reset_tilt45=1, history_tilt45_falls=1,
                         history_tilt60=int(i >= 250), reset_tilt60_falls=int(i >= 250))
    (tmp_path / "log").write_text("".join(json.dumps(rec(i)) + "\n" for i in range(5000)))
    lines = ev.curves(tmp_path / "log")
    assert len(lines) == 1 + 20 + 2 and [x.split("|")[0].split() for x in lines[-2:]] == [["2400-2499"], ["4900-4999"]]
    cells = [[c.split() for c in x.split("|")[-2:]] for x in (lines[1], lines[2])]
    assert cells == [[["1000,", "25.0", "%"], ["0,", "-"]], [["1000,", "25.0", "%"], ["250,", "100.0", "%"]]]


# ------------------------------------------------------------------------------------------------ launcher
STUB = """#!/usr/bin/env bash
# stand-in for python: writes what the trainer, the simulator test and the model test would leave
echo "$*" >> ../calls
if [ -n "${CRASH:-}" ] && [[ "$*" == *$CRASH* ]]; then      # an Isaac job after an exception: it hangs and ignores TERM
  trap '' TERM; printf 'Traceback (most recent call last):\\nValueError: stand-in\\n'; for i in $(seq 300); do sleep 0.1; done; exit 0; fi
case "$*" in
 *find_spec*) echo "$WT/source/x.py";;
 *"eval.py inputs"*) [ -n "${BAD_INPUT:-}" ] && exit 1; echo "INPUTS OK";;
 *e1_train.py*) run=$(echo "$*" | sed 's/.*paper_warm \\([0-9]*\\).*/\\1/'); d=logs/offline/go2_flat/x_$run; mkdir -p $d
   n=5000; [ $run != 7510 ] || n=3
   log() { awk -v a=$1 -v n=$2 -v s=${PER:-1} -v g=${PEAK:-2000} 'BEGIN{for (i = a; i < n; i++) printf "{\\"iteration\\": %d, \\"time\\": %.2f, \\"gpu_peak_mib\\": %d}\\n", i, i * s, g}' >> $d/imagination_log.jsonl; }
   if [ $run = 7510 ]; then log 0 3; else
     log 0 ${FIRST:-60}; f=$(echo "$*" | sed 's/.*--stop-file \\([^ ]*\\).*/\\1/')
     for i in $(seq 100); do [ -f $f ] && break; sleep 0.1; done; n=$(cat $f) || exit 1
     [ -z "${SLOW:-}" ] || sleep 60; log 60 $n; fi
   for i in 2400 2450 2500 $((n - 100)) $((n - 50)) $((n - 1)); do echo $run $i > $d/policy_$i.pt; done; echo "Training completed. Policy saved to $d.";;
 *eval_episode*) while [ "$1" != --out_csv ]; do shift; done; [ -n "${NOSIM:-}" ] || { echo "{}" > "${2%.csv}_summary.json"; echo x > "$2"; };;
 *"eval.py model"*) echo "{}" > model.json;;
 *"eval.py report"*) echo "THE REPORT";;
esac
"""


@pytest.fixture
def night(tmp_path):
    """run(**env) -> (exit code, output, calls) of the launcher with stand-ins."""
    b, wt, up = tmp_path / "bin", tmp_path / "wt", tmp_path / "up"
    for d in (b, wt, up / "rsl_rl_rwm", up / "IsaacLab", tmp_path / "conda/etc/profile.d"):
        d.mkdir(parents=True)
    (b / "git").write_text('#!/usr/bin/env bash\ncase "$*" in *rsl_rl_rwm*) echo 6b4eaf6ed352;; *IsaacLab*) echo 3c6e67bb5c7a;; '
                           '*status*) echo -n "${DIRTY:-}";; *) echo abcdef0123;; esac\n')
    (b / "nvidia-smi").write_text('#!/usr/bin/env bash\ncase "$*" in *free*) echo ${GPU_FREE:-7700};; *) echo ${TEMP_IS:-70};; esac\n')
    (b / "python").write_text(STUB)
    for f in b.iterdir():
        f.chmod(0o755)
    (tmp_path / "conda/etc/profile.d/conda.sh").write_text("conda() { :; }\n")
    root = tmp_path / "root"
    p2 = root / "p2"
    for f in ("t16_horizon_1205_1533/h24/wm.pt", "t16_1203/prepare/data/manifest.json", "t16_1203/prepare/data/reset_states.npz",
              "a4_d1_cal3/probe.npz", "start/start_data.json"):
        (p2 / f).parent.mkdir(parents=True, exist_ok=True)
        (p2 / f).write_text("x")
    (root / "asset.npz").write_text("x")
    (root / "ac").write_text("1")

    def run(**env):
        e = dict(PATH=f"{b}:/usr/bin:/bin", HOME=str(tmp_path), ROOT=str(root), P2=str(p2), START=str(p2 / "start"), WT=str(wt), UP=str(up),
                 CONDA=str(tmp_path / "conda"), AC=str(root / "ac"), HOUR="23", NIGHT_OF="2026-12-24", MEM="7000", MEM_TRIES="1",
                 WAIT="0.1", TICK="0.2", APPROVAL="stand-in text", COMMIT="abcdef0", ASSET=str(root / "asset.npz"))
        e.update({k: str(v) for k, v in env.items()})
        r = subprocess.run(["bash", str(MB / "go2_zero_laptop.sh")], capture_output=True, text=True, timeout=60, env=e)
        calls = root / "calls"
        return r.returncode, r.stdout + r.stderr, calls.read_text().splitlines() if calls.exists() else []
    return SimpleNamespace(run=run, root=root)


def test_launcher_runs_the_planned_jobs(night):
    rc, out, calls = night.run()
    assert rc == 0 and "THE REPORT" in out and "approval as given by the caller: stand-in text" in out, out
    train = [c for c in calls if "e1_train.py" in c]
    assert [c.split("paper_warm ")[1].split()[0] for c in train] == ["7510", "7511", "7512"] and "--max-iterations 3" in train[0]
    a, b = (c.replace("7511", "R").replace("7512", "R") for c in train[1:])
    assert "--penalty-weight -1.0 " in a and a.replace("--penalty-weight -1.0 ", "--penalty-weight 0.0 ") == b     # nothing else differs
    for need in ("--record-imagination", "--lazy-start-data", "--startup-share 0.39049834759605767", "--seed 1001", "--reward-contract s2", "--max-iterations 5000"):
        assert need in a
    assert "--init-policy" not in a
    sims = [c for c in calls if "eval_episode" in c]
    assert len(sims) == 12 and all("env.episode_length_s=5.12 env.commands.base_velocity.heading_command=false" in c for c in sims)
    model = next(c for c in calls if "eval.py model" in c)
    assert re.findall("--walker=pen0_([0-9]+)=[^ ]*x_7512/policy_", model) == ["2400", "2450", "2500", "4900", "4950", "4999"] and model.count("--walker=") == 12
    rc, out, _ = night.run()                                                          # the approval holds for one night
    assert rc == 2 and "an earlier run used the approved night" in out


@pytest.mark.parametrize("env,code,text", [
    (dict(APPROVAL=""), 2, "no approval text"), (dict(ASSET="/none.npz"), 2, "e16_s2_check.npz is missing"),
    (dict(COMMIT="1234567"), 2, "is not a clean"), (dict(DIRTY="M x"), 2, "is not a clean"), (dict(HOUR="22"), 2, "it is 22 h"), (dict(HOUR="05"), 2, "it is 5 h"),
    (dict(NIGHT_OF="2026-12-25"), 2, "only the night of 2026-12-24"), (dict(NIGHT_OF="2026-12-23"), 2, "only the night of"), (dict(GPU_FREE=6000), 2, "6144 needed"), (dict(MEM=5000), 2, "6144 needed"),
    (dict(AC="off"), 2, "charger is not connected"), (dict(BAD_INPUT=1), 1, "inputs are not the planned ones"),
    (dict(PEAK=6800), 3, "less than 1024 MiB"), (dict(PER=9), 3, "no length fits in the time"),
    (dict(SLOW=1, TEMP_IS=90), 3, "above 87 C"), (dict(MAX=3), 3, "no length fits"), (dict(SLOW=1, MAX=3, PER=0, REST=0), 3, "time limit"),
    (dict(NOSIM=1), 1, "no result for sim_pen1_2400"), (dict(CRASH="e1_train.py"), 1, "exception in memory_check"),
    (dict(CRASH="eval_episode"), 1, "exception in sim_pen1_2400"), (dict(CRASH="eval.py model"), 1, "exception in model")], ids=lambda x: "-".join(x) if isinstance(x, dict) else "")
def test_launcher_stops(night, env, code, text):
    if env.get("AC") == "off":
        (night.root / "off").write_text("0")
        env = dict(AC=night.root / "off")
    t = time.time()
    rc, out, calls = night.run(**env)
    assert rc == code and text in out, out
    assert "CRASH" not in env or time.time() - t < 15                                 # the stand-in hangs for 30 s
    if code == 2:
        assert not any("e1_train.py" in c for c in calls) and not list(night.root.glob("go2_zero_1001_run_*"))
    assert "THE REPORT" not in out


@pytest.mark.parametrize("per,length", [(1, 5000), (1.7, 4000), (2.2, 3000), (2.8, 2500)])      # 15,300 s for training
def test_launcher_chooses_one_length_for_both(night, per, length):
    rc, out, calls = night.run(PER=per, MAX=18000)
    assert rc == 0 and f"GO2ZERO LENGTH {length} updates for both arms" in out, out
    run = next(night.root.glob("go2_zero_1001_run_*"))
    assert [len((run / f"{a}_imagination.jsonl").read_text().splitlines()) for a in ev.ARMS] == [length] * 2
    assert sum("e1_train.py" in c for c in calls) == 3                                 # no restart
    model = next(c for c in calls if "eval.py model" in c)
    assert all(f"--walker={a}_{length - k}=" in model for a in ev.ARMS for k in (100, 50, 1)) and model.count("--walker=") == (6 if length == 2500 else 12)


def test_launcher_ends_at_quarter_to_eight_at_the_latest(night):
    old = night.root / "go2_zero_run_1224_025432"                                       # last night's run of seed 1000 does not block this one
    old.mkdir()
    (old / "report.txt").write_text("GO2ZERO TRAINING STARTED 02:55\n")
    rc, out, _ = night.run(HOUR="04", MAX=90000, PER=0, REST=0)                          # 25 hours would pass 07:45 at any time of the day
    assert rc == 0 and "stops at 07:45" in out, out


def test_a_timing_test_does_not_use_the_night(night):
    rc, out, _ = night.run(PER=9)
    assert rc == 3 and "GO2ZERO TIMING TEST ONLY" in out and "LENGTH" not in out
    rc, out, _ = night.run()
    assert rc == 2 and "a new approval is needed" in out
    rc, out, _ = night.run(APPROVAL="second stand-in")
    assert rc == 0, out
    assert night.run(APPROVAL="third stand-in")[0] == 2                                # the night is used now
