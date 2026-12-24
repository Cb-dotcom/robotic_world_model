"""E2 / E3: the real recorder and the real fall test, started through go2_condition_run.py on a toy environment
(fake_isaaclab/). This tests the hooks, the refusals and the files. It cannot test Isaac Lab or PhysX."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
RSL = HERE.parents[2] / "rsl_rl"
TASK = "Template-Isaac-Velocity-Flat-Unitree-Go2-Start-v0"
LOAD = ["--side-load-kg", "2"]


def start(folder, script, *args, broken=""):
    env = dict(os.environ, FAKE_ISAACLAB="1", FAKE_BREAK=broken, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
               PYTHONPATH=str(HERE / "fake_isaaclab"))
    folder.mkdir()
    return subprocess.Popen([sys.executable, str(RSL / script), *map(str, args)], cwd=RSL, env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """All simulator stand-ins at once: {name: (folder, text, exit code)}."""
    top = tmp_path_factory.mktemp("condition")
    net = torch.nn.Linear(45, 12)
    torch.save(dict(model_state_dict=net.state_dict()), top / "p.pt")
    common = ["--task", TASK, "--checkpoint", top / "p.pt", "--seed", 5, "--headless"]
    ev = [*common, "--num_envs", 32, "--num_steps", 2000, "--friction-scale", 1.0]
    rec = [*common, "--num_envs", 16, "--num_steps", 1100, "--cmd_resample_s", 10]
    wrap = "go2_condition_run.py"
    plan = dict(
        eval_direct=("eval_episode_stats.py", *ev, "--out_csv"), eval_plain=(wrap, "eval", *ev, "--out_csv"),
        eval_load=(wrap, "eval", *LOAD, *ev, "--out_csv"), eval_broken=(wrap, "eval", *LOAD, *ev, "--out_csv"),
        eval_curriculum=(wrap, "eval", *ev, "--out_csv"),
        rec_direct=("record_pre_reset_transitions.py", *rec, "--out"), rec_load=(wrap, "record", *LOAD, *rec, "--out"),
        rec_broken=(wrap, "record", *LOAD, *rec, "--out"), rec_reference=(wrap, "record", *rec, "--out"),
        rec_raise=(wrap, "record", *LOAD, *rec, "--out"), rec_raise_hang=(wrap, "record", *rec, "--out"),
        eval_raise_hang=(wrap, "eval", *LOAD, *ev, "--out_csv"), rec_reset_hang=(wrap, "record", *LOAD, *rec, "--out"))
    jobs = {k: start(top / k, *v, top / k / ("x.npz" if k.startswith("rec") else "x.csv"),
                     broken={"broken": "reset", "curriculum": "curriculum", "raise": "raise", "raise_hang": "raise hang",
                             "reset_hang": "reset hang"}.get(k.split("_", 1)[1], ""))
            for k, v in plan.items()}
    out = {}
    for k, job in jobs.items():
        text = job.communicate(timeout=300)[0]
        out[k] = (top / k, text, job.returncode)
    return out


def summary(folder):
    return json.loads((folder / "x_summary.json").read_text())


def test_without_a_load_the_fall_test_is_unchanged(runs):
    a, b = runs["eval_direct"], runs["eval_plain"]
    assert a[2] == b[2] == 0, a[1][-2000:] + b[1][-2000:]
    assert (a[0] / "x.csv").read_bytes() == (b[0] / "x.csv").read_bytes()
    x, y = summary(a[0]), summary(b[0])
    run, load = y["summary"].pop("run"), y["summary"].pop("side_load")
    assert json.dumps(x) == json.dumps(y) and load is None
    assert run["fewest_completed_episodes"] >= 2 and run["total_s"] > run["simulate_s"] > 0
    assert "[condition] EXIT 0" in b[1]


def test_fall_test_with_a_load(runs):
    folder, text, code = runs["eval_load"]
    assert code == 0, text[-2000:]
    load = summary(folder)["summary"]["side_load"]
    assert load["verified"] and load["startup_order"] == ["add_base_mass", "side_load"]
    lo, hi = load["base_mass_kg_before"]
    assert 5.9 <= lo < hi <= 9.9                               # the random mass of the task is the base value
    np.testing.assert_allclose(load["base_mass_kg_with_load"], [lo + 2, hi + 2], atol=1e-5)
    assert load["robots_reset_during_run"] == load["robots"] == 32


def test_recorder_with_a_load_keeps_the_rows_and_adds_the_record(runs):
    a, b = runs["rec_direct"], runs["rec_load"]
    assert b[2] == 0 and "[condition] EXIT 0" in b[1], a[1][-2000:] + b[1][-2000:]
    with np.load(a[0] / "x.npz") as x, np.load(b[0] / "x.npz") as y:
        assert x.files == y.files
        for k in set(x.files) - {"metadata"}:
            np.testing.assert_array_equal(x[k], y[k])
        mx, my = json.loads(str(x["metadata"])), json.loads(str(y["metadata"]))
    load = my.pop("side_load")
    assert mx == my and load["verified"] and load["load_kg"] == 2
    assert json.loads((b[0] / "x.json").read_text())["side_load"] == load


def test_reference_without_a_load_has_the_same_rows(runs):
    a, b = runs["rec_direct"], runs["rec_reference"]
    assert b[2] == 0 and "[condition] EXIT 0" in b[1], b[1][-2000:]
    with np.load(a[0] / "x.npz") as x, np.load(b[0] / "x.npz") as y:
        for k in set(x.files) - {"metadata"}:
            np.testing.assert_array_equal(x[k], y[k])
        assert json.loads(str(y["metadata"]))["side_load"] is None


@pytest.mark.parametrize("name,words", [("eval_broken", "MISMATCH after a reset at step"),
                                        ("rec_broken", "MISMATCH after a reset at step"),
                                        ("eval_curriculum", "active curriculum"),
                                        ("rec_raise", "made-up failure"), ("rec_raise_hang", "made-up failure"),
                                        ("eval_raise_hang", "made-up failure"),
                                        ("rec_reset_hang", "MISMATCH after a reset at step")])
def test_a_wrong_run_leaves_no_result_and_exits_1(runs, name, words):
    folder, text, code = runs[name]
    assert code == 1 and words in text and "[condition] EXIT 1" in text, text[-2000:]
    assert not list(folder.iterdir())


BASE = dict(mode="eval", task=TASK, checkpoint="p.pt", num_envs="1024", num_steps="2000", seed="1", out_csv="new.csv")


@pytest.mark.parametrize("change,words", [
    (dict(num_steps="1999"), "fewer than 2 full episodes"), (dict(num_envs="64"), "must be one of"),
    (dict(task="Template-Isaac-Velocity-Flat-Anymal-D-Pretrain-v0"), "refused"), (dict(checkpoint="t15_x/p.pt"), "refused"),
    (dict(out_csv=__file__), "a .csv file"), (dict(mode="record"), "record needs --out"),
    (dict(side_load_kg="-1"), "side load must")])
def test_refusals_before_the_simulator_starts(change, words):
    a = {**BASE, **change}
    cmd = [sys.executable, str(RSL / "go2_condition_run.py"), a.pop("mode")]
    cmd += [f"--{k.replace('_', '-') if k.startswith('side') else k}={v}" for k, v in a.items()]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 2 and words in r.stderr


def test_existing_output_is_refused(tmp_path):
    (tmp_path / "x_summary.json").write_text("{}")
    a = {**BASE, "out_csv": str(tmp_path / "x.csv")}
    r = subprocess.run([sys.executable, str(RSL / "go2_condition_run.py"), a.pop("mode"),
                        *[f"--{k}={v}" for k, v in a.items()]], capture_output=True, text=True)
    assert r.returncode == 2 and "already exists" in r.stderr
