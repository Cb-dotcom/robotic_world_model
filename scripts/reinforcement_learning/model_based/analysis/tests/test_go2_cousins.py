"""go2_cousins.py: the plan from made-up T20 records, the checks of a training, the recordings; and one real small training with T20's own code. CPU only."""
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS

import pytest

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[2])]
import go2_cousins as c  # noqa: E402
import go2_sisters as g  # noqa: E402
from test_go2_zero import DRIVER, data, MB, restore_go2_class  # noqa: E402, F401
from test_go2_sisters import workspace  # noqa: E402

T20 = "84880f5"                                                                # the code of T20 on the workstation (t20_penalty_1207.sh)
SHARE = 0.39049834759605767


def run_args(seed, weight, where, lazy=False):
    args = dict(run_num=seed, seed=seed, startup_resets=f"{where}/logs/p2/t16_1203/prepare/data/reset_states.npz")
    args.update(dict(lazy_start_data=True) if lazy else dict(t20_trace="/x", t20_trace_envs=512))
    return dict(created_utc=str(seed), seed=seed, run_num=seed, git=dict(commit=where, dirty=False), args=args,
                resolved_config=dict(environment_config=dict(uncertainty_penalty_weight=weight), policy_training_config=dict(max_iterations=300)))


@pytest.fixture
def ws(tmp_path):
    ws = workspace(tmp_path)
    rwm = ws / "Uncertainty-Aware-Robotic-World-Model-Go2/upstream/robotic_world_model"
    at = lambda f, text: ((rwm / f).parent.mkdir(parents=True, exist_ok=True), (rwm / f).write_text(text), g.sha(rwm / f))[2]
    launch = dict(max_iterations=300, task="go2_flat", mode="paper_warm", penalty_weights=["-1.0", "0.0"], startup_reset_share=SHARE, head="h", rsl_rl_commit="r",
                  wm_sha256=at("logs/p2/t16_horizon_1205_1533/h24/wm.pt", "wm"), init_policy_sha256=at("logs/rsl_rl/s2.pt", "s2"), asset_trace_sha256=at("logs/p2/e16.npz", "e16"),
                  startup_resets_sha256=at("logs/p2/t16_1203/prepare/data/reset_states.npz", "reset"),
                  start_data={"start_data/a.csv": at("logs/p2/t16_1203/prepare/data/start_data/a.csv", "a")})
    at("logs/p2/t20_penalty_1207_1954/launch.json", json.dumps(launch))
    at("logs/p2/t16_1203/launch_manifest.json", json.dumps(dict(inputs=dict(s2_policy=dict(path="logs/rsl_rl/s2.pt"), e16_asset=dict(path="logs/p2/e16.npz")))))
    for tag, run, w in (("ON2001", 5201, -1.0), ("OFF2001", 5211, 0.0)):
        f = ws / f"wt/t20/logs/offline/go2_flat/x_{run}/run_args.json"
        f.write_text(json.dumps(run_args(2001, w, "/workspace/wt/t20")))
        r = rwm / g.RUN / f"train/{tag}.json"
        r.write_text(json.dumps(dict(json.loads(r.read_text()), run_args_sha256=g.sha(f))))
    return ws


def do(capsys, *a):
    rc = c.main([str(x) for x in a])
    return rc, capsys.readouterr().out


def finish(out, name, **change):
    """The files that a finished training leaves."""
    seed, w = c.COUSINS[name]
    run = out / f"logs/offline/go2_flat/2026_{seed}"
    run.mkdir(parents=True)
    (run / "policy_4298.pt").write_text(name)
    (run / "run_args.json").write_text(json.dumps(run_args(seed, w, "/workspace/wt/ws-queue", lazy=True)))
    lines = ["[go2] reward contract s2: 16 terms, ...", f"[d6] startup resets: share {SHARE}, 5 recorded", "warm_start_resets= True", "[go2] initial policy x sha256 y; new optimizer",
             f"[e1] uncertainty_penalty_weight = {w}", "[Start data] lazy: 5 windows over 9 rows"]
    lines += [f"Learning iteration {i}/4299\nMean episode startup_reset_fraction: 0.39" for i in range(3999, 3999 + change.pop("updates", 300))]
    (out / "train").mkdir(exist_ok=True)
    (out / f"train/{name}.log").write_text("\n".join([*lines, f"Training completed. Policy saved to logs/offline/go2_flat/{run.name}."]) + "\n")
    return run


def test_plan_and_command(ws, tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()
    assert do(capsys, "plan", "--ws", ws, "--out", out)[0] == 0 == do(capsys, "plan", "--ws", ws, "--out", out)[0]
    rc, text = do(capsys, "command", "--out", out, "--name", "OFF8203")
    a = [x[4:] for x in text.splitlines()]
    assert rc == 0 and a[-5:] == ["paper_warm", "8203", "go2_flat", "--seed", "8203"] and a[a.index("--penalty-weight") + 1] == "0.0" and a[a.index("--startup-share") + 1] == str(SHARE)
    assert a[a.index("--max-iterations") + 1] == "300" and Path(a[a.index("--init-policy-checkpoint") + 1]).read_text() == "s2" and "--init-policy-optimizer" not in a
    up = ws / "Uncertainty-Aware-Robotic-World-Model-Go2/upstream/robotic_world_model/logs/p2"
    (up / "e16.npz").write_text("other")
    rc, text = do(capsys, "plan", "--ws", ws, "--out", out)
    assert rc == 2 and "asset" in text
    (up / "e16.npz").write_text("e16")
    (up / "t16_1203/prepare/data/start_data/b.csv").write_text("one more")
    assert do(capsys, "plan", "--ws", ws, "--out", out)[0] == 2


def test_seeds_are_new_and_not_those_of_the_orders():
    taken = {*range(7301, 7367), *range(7601, 7614), 8101, 8102, *range(5201, 5214), 1000, 2001, 2002, 2003}
    mine = [*[s for s, _ in c.COUSINS.values()], *[s for _, s in c.RECORDINGS.values()], *range(8221, 8227)]
    assert not taken & set(mine) and len(set(mine)) == len(mine) == 15 and sorted(w for _, w in c.COUSINS.values()) == [-1.0, -1.0, 0.0]


def test_trained_then_the_list(ws, tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()
    do(capsys, "plan", "--ws", ws, "--out", out)
    t = lambda n: do(capsys, "trained", "--out", out, "--name", n)
    assert "not trained yet" in t("ON8201")[1]
    run = finish(out, "ON8201")
    ra = run / "run_args.json"
    good = ra.read_text()
    for change, why in ((lambda x: x["resolved_config"]["policy_training_config"].update(max_iterations=299), "max_iterations"), (lambda x: x["args"].update(new=1), "args.new"),
                        (lambda x: x["resolved_config"]["environment_config"].update(uncertainty_penalty_weight=0.0), "uncertainty_penalty_weight"),
                        (lambda x: x["git"].update(dirty=True), "not the planned"), (lambda x: x.update(seed=1), "not the planned")):
        x = json.loads(good)
        change(x)
        ra.write_text(json.dumps(x))
        rc, text = t("ON8201")
        assert rc == 2 and why in text, text
    ra.write_text(good)
    log = out / "train/ON8201.log"
    keep = log.read_text()
    for a, b in (("new optimizer", "saved optimizer"), ("weight = -1.0", "weight = 0.0"), ("fraction: 0.39", "fraction: 0.2"), ("Learning iteration 4100/", "x")):
        log.write_text(keep.replace(a, b))
        assert t("ON8201")[0] == 2, a
    log.write_text(keep)
    assert t("ON8201")[0] == 0 == t("ON8201")[0]
    (out / "recordings").mkdir()
    assert do(capsys, "list", "--out", out)[0] == 1                            # two cousins are missing
    finish(out, "ON8202")
    finish(out, "OFF8203")
    assert t("ON8202")[0] == 0 == t("OFF8203")[0] == do(capsys, "list", "--out", out)[0]
    x = json.loads((out / "recordings/list.json").read_text())
    assert x["use"].startswith("training") and {n: w["recording_seed"] for n, w in x["walkers"].items()} == {
        "ON8201_r1": 8211, "ON8201_r2": 8212, "ON8202_r1": 8213, "ON8202_r2": 8214, "OFF8203_r1": 8215, "OFF8203_r2": 8216}
    assert len((out / "recordings/jobs.txt").read_text().splitlines()) == 6
    (run / "policy_4298.pt").write_text("other")
    assert do(capsys, "list", "--out", out)[0] == 2 and t("ON8201")[0] == 2


def test_the_recipe_is_t20s_own_code_bit_by_bit(data, tmp_path):  # noqa: F811
    """Three small updates with the code of T20 (its trace on, all windows in memory) and with ours (lazy, no trace): the same walker and the same run_args."""
    import torch
    old = tmp_path / "old"
    old.mkdir()
    tar = subprocess.run(["git", "-C", str(MB), "archive", T20, "."], capture_output=True)
    if tar.returncode:
        pytest.skip(f"commit {T20} is not in this repository")
    subprocess.run(["tar", "-x", "-C", str(old)], input=tar.stdout, check=True)
    got = {}
    for name, mb, driver in (("t20", old, DRIVER.replace('"--lazy-start-data"', '"--t20-trace", "trace", "--t20-trace-envs", "16"')), ("ours", MB, DRIVER)):
        d = tmp_path / name
        d.mkdir()
        (d / "driver.py").write_text(driver)
        r = subprocess.run([sys.executable, str(d / "driver.py"), str(mb), str(data / "e16.npz"), str(data / "wm.pt"), str(data / "t16/start_data"), str(data / "t16/reset_states.npz"), "30"],
                           cwd=d, capture_output=True, text=True, timeout=300, env=dict(os.environ, WANDB_MODE="disabled", CUDA_VISIBLE_DEVICES=""))
        assert r.returncode == 0, (r.stdout + r.stderr)[-3000:]
        run, = d.glob("logs/offline/go2_flat/*_7")
        got[name] = NS(args=json.loads((run / "run_args.json").read_text()), policy=torch.load(run / "policy_2.pt", weights_only=False)["model_state_dict"], log=r.stdout)
    assert got["t20"].policy.keys() == got["ours"].policy.keys() and all(torch.equal(v, got["ours"].policy[k]) for k, v in got["t20"].policy.items())
    assert c.differences(got["ours"].args, got["t20"].args) == [] and "[Start data] lazy: " in got["ours"].log and "; new optimizer" not in got["ours"].log
    assert "[t20] trace" in got["t20"].log and got["ours"].args["args"]["lazy_start_data"] is True
