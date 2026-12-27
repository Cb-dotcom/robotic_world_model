"""go2_branch_record.py on the CPU: the real script and the real IsaacLab step, reset_to and managers on a toy PhysX
(go2_branch_toy.py), then the existing preparation on the branch files."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
MB = HERE.parents[1]
sys.path[:0] = [str(MB.parent / "rsl_rl"), str(MB), str(MB / "analysis")]
import go2_branch_lib as lib  # noqa: E402
import go2_multistage_prepare as mp  # noqa: E402
from pre_reset_transitions import validate_trace  # noqa: E402

ERROR = "lin_vel_m_s=0.05,ang_vel_rad_s=0.1,tilt_deg=0.5,joint_pos_rad=0.02,joint_vel_rad_s=0.3"
needs_isaaclab = pytest.mark.skipif(not importlib.util.find_spec("isaaclab"), reason="isaaclab is not installed")


def toy(out, *args, size=("--num_envs", "16", "--num_steps", "800", "--seed", "3"), **env):
    cmd = [sys.executable, str(HERE / "go2_branch_toy.py"), "--out", str(out), *size, "--headless", *args]
    run = subprocess.run(cmd, capture_output=True, text=True, cwd=out.parent, env=dict(os.environ, CUDA_VISIBLE_DEVICES="", **env))
    return run, json.loads((out / "result.json").read_text()) if (out / "result.json").exists() else None


@pytest.fixture(scope="module")
def full(tmp_path_factory):
    out = tmp_path_factory.mktemp("toy") / "run"
    run, result = toy(out, "--mode", "repeat", "ceiling", "branches", "--tries", "4", "--branches", "4", "--error", ERROR,
                      "--friction-scale", "0.3")
    assert result, run.stdout[-3000:] + run.stderr[-3000:]
    return out, result


@needs_isaaclab
def test_restored_robot_repeats_exactly(full):
    r = full[1]                                          # the toy is deterministic: anything else is a lost state
    for rows, falls in [(x, True) for x in r["repeat"].values()] + [(r["recoveries"], False), (r["walking"], False)]:
        x = lib.repeat_summary(rows, falls)
        assert x["starts"] > (10 if rows is not r["recoveries"] else 0) and x["good"] == x["starts"] and x["readback_error"] == 0.0
        assert all(t["p90"] < 1e-3 for t in x["tilt_diff_deg"].values())
    short = [x["history"] for x in r["walking"] if x["history"] < 32]
    assert min(short) >= 1 and 0 < len(short) < len(r["walking"])
    verdict, lines = lib.restore_verdict([r])            # all repeat, but the toy recording has too few walking starts
    assert verdict == "TOO FEW" and "walking starts of 300" in lines[-1]


@needs_isaaclab
def test_replay_equals_the_recording_in_every_field(tmp_path):
    """No row offset and no lost field: every replayed step up to the fall, not only the 45 state numbers."""
    _, result = toy(tmp_path / "run", "--mode", "repeat", "--offsets", "4", "24", "80", TOY_COMPARE="1")
    worst = json.loads((tmp_path / "run_fields.json").read_text())
    assert {"command", "previous_action", "current_air_time", "episode_step", "reward", "sim_time_left"} < set(worst)
    assert {k for k, v in worst.items() if v > 1e-4} == {"policy_observation"}                  # its noise is drawn again
    for b, rows in result["repeat"].items():
        assert {x["fall_step"] for x in rows} == {int(b)}                                      # the fall is step number b
    assert min(x["history"] for x in result["repeat"]["80"]) < 32      # also with less history than the model reads
    assert set().union(*(x["tilt"] for x in result["repeat"]["4"])) == {"1", "4"}    # never against rows after the recorded fall


@needs_isaaclab
@pytest.mark.parametrize("field", ["sim_joint_vel_target", "command", "previous_action", "sim_episode_length", "sim_time_left", "last_air_time"])
def test_a_field_that_is_not_restored_stops_the_run(tmp_path, field):
    run, result = toy(tmp_path / "run", "--mode", "repeat", "--offsets", "24", TOY_BREAK=f"field:{field}")
    assert run.returncode and f"{field} was not restored" in run.stderr and not result["complete"]


@needs_isaaclab
def test_a_late_error_keeps_the_earlier_results(tmp_path):
    run, result = toy(tmp_path / "run", "--mode", "repeat", "branches", TOY_BREAK="branches")
    assert run.returncode and result["complete"] is False and result["repeat"] and "REPEAT" in run.stdout


@needs_isaaclab
def test_ceiling_and_branches(full):
    out, r = full
    recorded, policy = r["ceiling"]["recorded_actions"], r["ceiling"]["policy"]
    assert r["ceiling"]["recorded_actions_no_error"]["fell"] == 1.0          # the control: same starts, only the error is gone
    assert recorded["starts"] == policy["starts"] == r["ceiling"]["policy_no_error"]["starts"] > 10 and 0 < recorded["fell"] < 1 and np.shape(recorded["fall_steps"])[1] == 4
    assert 0 < r["branches"]["both_endings"] and r["constants_unchanged"] and r["complete"]
    with np.load(out / "trace.npz") as base:
        base = {k: base[k] for k in base.files}
    robots = {}
    for name in ("train", "probe"):
        with np.load(out / f"branches_{name}.npz") as z:
            meta = validate_trace(z)
            assert meta["friction_shift"]["verified"] and meta["friction_shift"]["ground"][0]["static"] == pytest.approx(0.3)
            assert z["state"].shape[0] == 48 + 64
            for c, col in enumerate(meta["columns"]):    # history = the recorded rows in front of the start
                n, t0 = col["robot"], col["start"]
                assert np.array_equal(z["next_state"][:48, c], base["next_state"][t0 - 48:t0, n])
            robots[name] = {c["robot"] for c in meta["columns"]}
    assert robots["train"] and robots["probe"] and not robots["train"] & robots["probe"]


@needs_isaaclab
def test_existing_preparation_reads_the_branches(full, tmp_path):
    out, _ = full
    args = ([("br", "br", out / "branches_train.npz")], tmp_path / "data")
    r = mp.prepare_multistage(*args, probes=[out / "branches_probe.npz"], whole=["br"])
    c = r["sources"]["br"]["counts"]
    assert r["split_check_ok"] and c["withheld"] == 0 and c["falls_in_standard_windows"] > 0
    with pytest.raises(ValueError, match="held-out rows"):       # why --no-withhold exists: siblings share rows
        mp.prepare_multistage(args[0], tmp_path / "data2")
    with pytest.raises(ValueError, match="held-out rows"):       # the recording holds the probe robots' history rows
        mp.prepare_multistage([*args[0], ("tr", "tr", out / "trace.npz")], tmp_path / "data4", probes=[out / "branches_probe.npz"], whole=["br", "tr"])
    with pytest.raises(ValueError, match="no such source tag"):
        mp.prepare_multistage(args[0], tmp_path / "data3", whole=["x"])


@needs_isaaclab
def test_command_ramp(tmp_path):
    run, r = toy(tmp_path / "a", "--mode", "level", "--cmd_resample_s", "4", "--command-ramp", "2")
    assert r and r["complete"], run.stderr[-3000:]
    assert toy(tmp_path / "b", "--mode", "level", "--cmd_resample_s", "4")[1]["complete"]
    refused, _ = toy(tmp_path / "c", "--mode", "level", "repeat", "--command-ramp", "2")
    assert refused.returncode == 2 and "only with --mode level" in refused.stderr
    z, y = ({k: f[k] for k in f.files} for f in (np.load(tmp_path / x / "trace.npz") for x in "ab"))
    assert json.loads(str(z["metadata"]))["command_ramp_m_s2"] == 2 and "command_ramp_m_s2" not in json.loads(str(y["metadata"]))
    step = lambda t: np.linalg.norm(np.diff(t["command"][1:, ..., :2].astype(float), axis=0), axis=-1)[~t["done"][1:-1]]      # row 0: a standing robot gets its 0 one step late, in every recording
    assert step(z).max() == pytest.approx(0.04, abs=1e-5) and step(y).max() > 1             # 2 m/s in a second, steps of 0.02 s
    assert np.array_equal(z["command"][0], y["command"][0])                                  # the start command comes at once
    import go2_command_ramp as ramp
    goal, known, new = ramp.asked(z)
    assert np.allclose(z["sim_asked_command"][1:][known[1:]], goal[1:][known[1:]], atol=1e-5) and not known.all() and "sim_asked_command" not in y
    far = [(t, n) for t, n in zip(*np.nonzero(new)) if known[t, n] and np.linalg.norm(goal[t, n] - goal[t - 1, n]) > 1 and t + 80 < 800 and not z["done"][t:t + 80, n].any()]
    assert far and all(np.allclose(z["command"][t + 75, n, :2], goal[t, n], atol=1e-5) and np.linalg.norm(z["command"][t + 10, n, :2] - goal[t, n]) > 0.4 for t, n in far)
    e, k = np.nonzero(z["done"][:-1].T)                                                      # after a reset the new command is there at once
    assert len(e) and np.allclose(z["command"][k + 1, e, :2], z["command"][np.minimum(k + 2, 799), e, :2], atol=1e-6)


@needs_isaaclab
def test_command_ramp_from_start(tmp_path):
    run, r = toy(tmp_path / "a", "--mode", "level", "--cmd_resample_s", "4", "--command-ramp", "2", "--ramp-from-start")
    assert r and r["complete"], run.stderr[-3000:]
    refused, _ = toy(tmp_path / "b", "--mode", "level", "--ramp-from-start")
    assert refused.returncode == 2 and "needs --command-ramp" in refused.stderr
    with np.load(tmp_path / "a" / "trace.npz") as f:
        z = {k: f[k] for k in f.files}
    m = json.loads(str(z["metadata"]))
    assert m["command_ramp_m_s2"] == 2 and m["command_ramp_from_start"] is True
    given, asked, done = z["command"][..., :2].astype(float), z["sim_asked_command"].astype(float), z["done"]
    speed = np.linalg.norm(given, axis=-1)
    assert speed[0].max() == 0 and np.linalg.norm(np.diff(given, axis=0), axis=-1)[~done[:-1]].max() == pytest.approx(0.04, abs=1e-5)
    k, e = np.nonzero(done[:-1])
    assert len(k) and speed[k + 1, e].max() <= 0.04 + 1e-5 and np.linalg.norm(asked[k + 1, e], axis=-1).max() > 0.5      # after a reset: asked at once, given from zero
    far = [(t, n) for t, n in zip(k + 1, e) if t + 80 < len(done) and not done[t:t + 80, n].any()]
    assert far and all(np.allclose(given[t + 75, n], asked[t + 75, n], atol=1e-5) for t, n in far)


@needs_isaaclab
def test_level_with_side_load_and_command_list(tmp_path):
    _, plain = toy(tmp_path / "a", "--mode", "level", "--command-list", "--cmd_resample_s", "2")
    _, loaded = toy(tmp_path / "b", "--mode", "level", "--command-list", "--cmd_resample_s", "2", "--side-load-kg", "2")
    assert loaded["level"]["falls"] > 2 * plain["level"]["falls"] > 0
    assert plain["condition"]["side_load_kg"] == 0 and "side_load" not in plain
    with np.load(tmp_path / "b" / "trace.npz") as z:
        used = {(round(float(v[0]), 2), round(float(v[2]), 2)) for v in z["command"].reshape(-1, 3)}
    assert used == set(lib.COMMANDS)


@needs_isaaclab
def test_restore_keeps_the_side_load(tmp_path):
    args = ("--mode", "repeat", "--offsets", "24", "--side-load-kg", "2")
    _, r = toy(tmp_path / "a", *args)
    load = r["side_load"]
    assert load["verified"] and load["load_kg"] == 2 and load["startup_order"][-1] == "side_load" and load["robots_reset_during_run"] > 0
    assert load["base_mass_kg_with_load"] == pytest.approx([8.0, 9.5]) and r["constants_unchanged"]
    for rows, falls in ((r["repeat"]["24"], True), (r["walking"], False)):
        x = lib.repeat_summary(rows, falls)
        assert x["starts"] and x["good"] == x["starts"] and x["readback_error"] == 0.0
    with np.load(tmp_path / "a" / "trace.npz") as z, np.load(tmp_path / "a" / "constants.npz") as c:
        assert json.loads(str(z["metadata"]))["side_load"]["load_kg"] == 2 and c["masses"][0, 0] == 8.0
    run, r = toy(tmp_path / "b", *args, TOY_BREAK="load")
    assert run.returncode and "[side-load] MISMATCH" in run.stderr and not r["complete"]


@needs_isaaclab
@pytest.mark.parametrize("args,text", [
    (["--mode", "moments"], "needs --moments FILE"),
    (["--mode", "level", "--side-load-kg", "-1"], "side load must be above 0"),
    (["--mode", "ceiling"], "needs --error"), (["--mode", "level", "--task", "x"], "--task is fixed"),
    (["--mode", "level", "--checkpoint", "logs/p2/t15_x/model.pt"], "sealed holdout"),
    (["--mode", "level", "--checkpoint=logs/anymal/model.pt"], "sealed holdout")])
def test_refuses_before_the_simulator_starts(tmp_path, args, text):
    run, result = toy(tmp_path / "run", *args)
    assert run.returncode == 2 and text in run.stderr and result is None


PERTURB = """
import go2_branch_toy as toy, sys, torch
sys.path[:0] = [str(toy.RSL), str(toy.RSL.parent / "model_based/analysis")]
import go2_branch_lib as lib
mu, n = toy.mu, 20000
q0 = mu.random_orientation(n, "cpu")
snap = dict(sim_root_pose=torch.cat([torch.zeros(n, 3), q0], 1), sim_root_vel=torch.randn(n, 6), sim_joint_pos=torch.zeros(n, 12),
            sim_joint_vel=torch.zeros(n, 12))
out = lib.perturb(snap, lib.parse_error(sys.argv[1]), torch.Generator().manual_seed(1), torch.tensor([-1.0, 1.0]).repeat(n, 12, 1))
q1, down = out["sim_root_pose"][:, 3:], torch.tensor([0.0, 0, -1]).repeat(n, 1)
body = lambda q, x: mu.quat_apply_inverse(q, x)
for err in (body(q1, out["sim_root_vel"][:, :3]) - body(q0, snap["sim_root_vel"][:, :3]),
            body(q1, out["sim_root_vel"][:, 3:]) - body(q0, snap["sim_root_vel"][:, 3:]),
            3 ** 0.5 * torch.rad2deg(body(q1, down) - body(q0, down)), out["sim_joint_pos"], out["sim_joint_vel"]):
    print(float(err.square().mean().sqrt()))
"""


@needs_isaaclab
def test_perturbation_has_the_given_size():              # body-frame error of the five groups, in lib.ERROR_KEYS order
    run = subprocess.run([sys.executable, "-c", PERTURB, ERROR], capture_output=True, text=True, cwd=HERE)
    got = [float(x) for x in run.stdout.split("\n")[-6:-1]]
    assert got == pytest.approx(list(lib.parse_error(ERROR).values()), rel=0.03), run.stderr[-2000:]


def test_error_argument():
    assert lib.parse_error(ERROR)["tilt_deg"] == 0.5
    assert lib.parse_error(ERROR.replace("tilt_deg=0.5", "gravity=0.005"))["tilt_deg"] == pytest.approx(0.496, abs=1e-3)
    with pytest.raises(ValueError, match="missing: joint_vel"):
        lib.parse_error(ERROR.rsplit(",", 1)[0])


def test_choose_and_rounds():
    T, N = 200, 2
    done = np.zeros((T, N), bool)
    done[[60, 80, 150], [0, 0, 1]] = True
    tr = dict(done=done, terminated=done.copy(), time_out=np.zeros_like(done), sim_time_left=np.full((T, N), 9.0),
              sim_episode_length=np.stack([np.arange(T), np.arange(T)], 1))
    tr["sim_time_left"][127, 1] = 0.1
    jobs, skipped = lib.choose(tr, 24, 29, max_len=1000, limit=9, resample_dt=0.02)
    assert jobs == [dict(env=0, start=37, fall=60, history=37)] and skipped == dict(early=1, time_out=0, new_command=1, over_limit=0)
    assert [j["fall"] for j in lib.choose(tr, 24, 29, max_len=150, limit=9)[0]] == [60]         # 127 + 29 passes the time-out
    assert [len(r) for r in lib.rounds([dict(env=0), dict(env=1), dict(env=0)])] == [2, 1]


def made_up(falls=40, repeat=40, walking=300, new_falls=0, tilt=0.2, seed=1, **condition):
    def rows(n, event, fell):
        return [dict(robot=i, start=9, history=10 + i, event_step=event, fall_step=fell(i), tilt={"8": tilt}, readback=0.0) for i in range(n)]
    return dict(complete=True, constants_unchanged=True, condition=dict(dict(friction=0.3, checkpoint_sha256="a", seed=seed), **condition),
                repeat={"24": rows(falls, 24, lambda i: 26 if i < repeat else 0)}, recoveries=rows(3, 49, lambda i: 0),
                walking=rows(walking, 49, lambda i: 7 if i < new_falls else 0))


def test_restore_verdict():
    say = lambda *r: lib.restore_verdict(list(r))[0]
    assert say(made_up(repeat=36)) == "PASS" and say(made_up(repeat=35)) == "FAIL"             # 90 % and 87.5 % of 40
    assert say(made_up(new_falls=3)) == "PASS" and say(made_up(new_falls=4)) == "FAIL"
    assert say(made_up(tilt=1.1)) == "FAIL" and say(dict(made_up(), constants_unchanged=False)) == "FAIL"
    assert say(made_up(falls=29, repeat=29)) == say(made_up(walking=299)) == "TOO FEW"         # never a PASS on few starts
    assert say(made_up(falls=0, repeat=0, new_falls=9)) == "FAIL"                              # few falls do not hide this
    assert say(made_up(falls=20, repeat=20), made_up(falls=20, repeat=20, seed=2)) == "PASS"   # two recordings of one floor
    for other in (made_up(), made_up(seed=2, friction=1.0), dict(made_up(seed=2), complete=False)):
        with pytest.raises(ValueError):
            lib.restore_verdict([made_up(), other])
    text = "\n".join(lib.restore_verdict([made_up(repeat=36)])[1])
    assert "36 of 40 = 90.0% [76.9%, 96.0%]" in text and "new falls 0 of 300 = 0.0% [0.0%, 1.3%]" in text


def test_calm_starts():
    from go2_t16_horizon_pilot import recovery_row
    T, tilt = 400, np.zeros((400, 3))
    tilt[200, 0], tilt[210, 1] = 30.0, 80.0                     # robot 0 stumbles, robot 1 falls, robot 2 walks
    g = np.zeros((T, 3, 45))
    g[..., 6], g[..., 8] = np.sin(np.radians(tilt)), -np.cos(np.radians(tilt))
    done = np.zeros((T, 3), bool)
    done[210, 1] = True
    tr = dict(next_state=g, done=done, terminated=done, time_out=np.zeros_like(done),
              sim_episode_length=np.stack([np.arange(T), np.r_[np.arange(211), np.arange(T - 211)], np.arange(T)], 1))
    rec, walk = lib.choose_calm(tr, 24, 1000, 9, 1000, recovery_row, 0)
    assert rec == [dict(env=0, start=177, fall=225, history=177)]             # the stumble is step 24, then 25 more steps
    assert {j["env"] for j in walk} == {0, 1, 2} and sum(j["history"] < 32 for j in walk) == 4          # one per episode
    for j in walk:
        w = slice(max(j["start"] - 32, j["start"] - j["history"]), j["start"] + 74)
        assert j["history"] >= 1 and j["start"] + 74 <= T and tilt[w, j["env"]].max() < 20 and not done[w, j["env"]].any()
    assert len(lib.choose_calm(tr, 24, 1000, 9, 6, recovery_row, 0)[1]) == 6
    assert not any(j["history"] + 49 >= 100 for j in sum(lib.choose_calm(tr, 24, 100, 9, 1000, recovery_row, 0), []))   # time-out


@needs_isaaclab
def test_split_check_refuses_a_mixed_parent(full, tmp_path):
    """Order D2: one ending of a probe start among the training branches is refused, whatever its robot."""
    from pre_reset_transitions import TransitionBuffer
    out, _ = full
    with np.load(out / "branches_train.npz") as t, np.load(out / "branches_probe.npz") as p:
        meta = json.loads(str(t["metadata"]))
        mixed = TransitionBuffer(t["state"].shape[0], t["state"].shape[1] + 1)
        mixed.data = {k: np.concatenate([t[k], p[k][:, :1]], 1) for k in t.files if k != "metadata"}
        with np.load(out / "branches_probe.npz") as z:
            keep = np.arange(1, z["state"].shape[1])
            rest = TransitionBuffer(z["state"].shape[0], len(keep))
            rest.data = {k: z[k][:, keep] for k in z.files if k != "metadata"}
    for buf, name in ((mixed, "mixed"), (rest, "rest")):
        buf.index, buf.verified_terminal_rows = buf.steps, int(buf.data["done"].sum())
        buf.save(tmp_path / f"{name}.npz", {k: v for k, v in meta.items() if k not in ("schema", "verified_terminal_rows")})
    with pytest.raises(ValueError, match="held-out rows"):
        mp.prepare_multistage([("br", "br", tmp_path / "mixed.npz")], tmp_path / "data", probes=[tmp_path / "rest.npz"], whole=["br"])


def moments_file(run, path, picks, **change):
    """The layout of go2_moments.py select: [(group, robot, row)] of a recording."""
    with np.load(run / "trace.npz") as z, np.load(run / "constants.npz") as c:
        tr, meta, const = {k: z[k] for k in z.files if k != "metadata"}, json.loads(str(z["metadata"])), dict(c)
    m = {k: np.stack([v[t, n] for _, n, t in picks]) for k, v in tr.items() if k.startswith("sim_") or k in ("previous_action", "command", "state", *lib.TIMERS)}
    m.update(moment_id=np.array([f"toy/{n}/{t}" for _, n, t in picks]), group=np.array([g for g, _, _ in picks]), env=np.array([n for _, n, _ in picks]))
    meta["moments"] = dict(name="toy", steps=50, runs=16)
    np.savez(path, **dict(dict(m, **const), **change), metadata=json.dumps(meta))
    return m


@needs_isaaclab
def test_start_moments_in_another_process(tmp_path):
    for d in "abcdef":
        (tmp_path / d).mkdir()
    rec, f, go = tmp_path / "a/run", tmp_path / "toy.npz", ("--mode", "moments", "--moments")       # same name = same policy file
    _, r = toy(rec, "--mode", "repeat", "--offsets", "24", "--friction-scale", "0.3", "--side-load-kg", "2", "--command-list", "--cmd_resample_s", "2")
    calm = [("walking", x["robot"], x["start"]) for x in r["walking"]]
    falls = [("fall", x["robot"], x["start"]) for x in r["repeat"]["24"]]
    picks = [*falls[:12], *calm[:5]]
    m = moments_file(rec, f, picks)
    run, r = toy(tmp_path / "b/run", *go, str(f), "--runs", "4", size=())
    assert r and r["complete"], run.stderr[-3000:]
    with np.load(tmp_path / "b/run/runs_toy.npz") as z:
        assert set(z.files) == {"moment_id", "fall_step", "start_gap", "metadata"}
        fall, meta = z["fall_step"], json.loads(str(z["metadata"]))
        assert z["moment_id"].tolist() == m["moment_id"].tolist() and fall.shape == z["start_gap"].shape == (len(picks), 4)
        assert z["start_gap"].max() <= 1e-5 and fall.min() >= 0 and fall.max() <= 50
    assert meta["constants_equal"] and meta["moments_sha256"] == lib.sha256(f) and "observation noise" in meta["variation"]
    assert any(len(set(x)) > 1 for x in fall.tolist())                              # the noise makes the runs differ
    mixed = int(((fall > 0).any(1) & (fall == 0).any(1)).sum())
    assert r["moments"]["all"]["mixed"] == mixed and r["side_load"]["load_kg"] == 2 and r["condition"]["friction"] == pytest.approx(0.3)
    run, r = toy(tmp_path / "c/run", *go, str(f), "--runs", "2", "--pilot", "9", size=())
    assert len(r["moment_id"]) == 6 and "mixed endings in" in run.stdout and not (tmp_path / "c/run/runs_toy.npz").exists()    # 3 + 0 + 3

    with np.load(rec / "constants.npz") as c:
        masses = c["masses"].copy()
    masses[2, 0] += 0.01
    moments_file(rec, tmp_path / "other.npz", picks, masses=masses)
    run, r = toy(tmp_path / "d/run", *go, str(tmp_path / "other.npz"), size=())
    assert run.returncode and "masses of the robots are not those of the recording" in run.stderr and r is None
    for d, args, text in (("e/other_policy", (str(f),), "is not the policy of the recording"), ("f/run", (str(f), "--seed", "4"), "the moments file sets --seed")):
        run, r = toy(tmp_path / d, *go, *args, size=())
        assert run.returncode == 2 and text in run.stderr


def test_pilot_and_mixed_endings():
    groups = np.array(["fall"] * 30 + ["recovery"] * 5 + ["walking"] * 40)
    picked = groups[lib.pilot_starts(groups, 60, 0)]
    assert [int((picked == g).sum()) for g in lib.MOMENT_GROUPS] == [20, 5, 20]
    x = lib.mixed_endings(np.array([[0, 0], [3, 9], [0, 50]]), np.array(["walking", "fall", "fall"]))
    assert (x["all"]["mixed"], x["fall"]["mixed"], x["walking"]["mixed"], x["recovery"]["starts"]) == (1, 1, 0, 0) and x["all"]["fell"] == 0.5
