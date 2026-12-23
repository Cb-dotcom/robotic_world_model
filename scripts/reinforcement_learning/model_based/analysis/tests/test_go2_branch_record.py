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


def toy(out, *args, **env):
    cmd = [sys.executable, str(HERE / "go2_branch_toy.py"), "--out", str(out), "--num_envs", "16", "--num_steps", "800",
           "--seed", "3", "--headless", *args]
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
    for x in full[1]["repeat"].values():                 # the toy is deterministic: anything else is a lost state
        assert x["starts"] > 10 and x["fell_again"] == 1.0 and x["readback_error"] == 0.0
        assert all(t["p90"] < 1e-3 for t in x["tilt_diff_deg"].values())


@needs_isaaclab
def test_replay_equals_the_recording_in_every_field(tmp_path):
    """No row offset and no lost field: every replayed step up to the fall, not only the 45 state numbers."""
    _, result = toy(tmp_path / "run", "--mode", "repeat", "--offsets", "4", "24", TOY_COMPARE="1")
    worst = json.loads((tmp_path / "run_fields.json").read_text())
    assert {"command", "previous_action", "current_air_time", "episode_step", "reward", "sim_time_left"} < set(worst)
    assert {k for k, v in worst.items() if v > 1e-4} == {"policy_observation"}                  # its noise is drawn again
    for b, x in result["repeat"].items():
        assert set(x["fall_steps"]) == {int(b)}                                                # the fall is step number b
    assert set(result["repeat"]["4"]["tilt_diff_deg"]) == {"1", "4"}       # never against rows after the recorded fall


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
    assert recorded["fell"] < 1.0 and policy["fell"] != r["ceiling"]["policy_no_error"]["fell"]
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
def test_level_with_side_load_and_command_list(tmp_path):
    _, plain = toy(tmp_path / "a", "--mode", "level", "--command-list", "--cmd_resample_s", "2")
    _, loaded = toy(tmp_path / "b", "--mode", "level", "--command-list", "--cmd_resample_s", "2", "--side-load-kg", "2")
    assert loaded["level"]["falls"] > 2 * plain["level"]["falls"] > 0        # the load stays on after other robots reset
    with np.load(tmp_path / "b" / "trace.npz") as z:
        used = {(round(float(v[0]), 2), round(float(v[2]), 2)) for v in z["command"].reshape(-1, 3)}
    assert used == set(lib.COMMANDS)


@needs_isaaclab
@pytest.mark.parametrize("args,text", [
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
    assert jobs == [dict(env=0, start=37, fall=60)] and skipped == dict(early=1, time_out=0, new_command=1, over_limit=0)
    assert [j["fall"] for j in lib.choose(tr, 24, 29, max_len=150, limit=9)[0]] == [60]         # 127 + 29 passes the time-out
    assert [len(r) for r in lib.rounds([dict(env=0), dict(env=1), dict(env=0)])] == [2, 1]
