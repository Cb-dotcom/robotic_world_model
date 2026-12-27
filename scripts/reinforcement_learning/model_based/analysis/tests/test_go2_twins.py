"""The twins (orders 17.19 C): the trainers unchanged by default, the same gradient head by head, a resumed run equal to an unbroken one,
the recipe check, the reading table, and the whole launcher on both machines with stand-ins (CPU, synthetic data)."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
import pytest

MB = Path(__file__).resolve().parents[2]
for p in (str(MB), str(MB / "analysis"), str(MB / "refit"), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)
pytest.importorskip("rsl_rl.modules")
import torch  # noqa: E402
import fit_reset_per_head as B3  # noqa: E402
import fit_world_model_go2_pilot_segments as F  # noqa: E402
import go2_t16_horizon_pilot as hp  # noqa: E402
import go2_twins as tw  # noqa: E402
from test_go2_g0 import fake_go2_wm  # noqa: E402
from test_go2_t25_fit_pair import write_segments  # noqa: E402

T16 = "7ef4bf030956db9107f947b7083ec96c9300cd3f"          # the code of H24's first step
LENGTHS = [(200, "walk"), (120, "fall"), (90, "fall"), (47, "fall"), (20, "fall"), (150, "rec@100"), (300, "walk")]
STATS = dict(state_mean=np.zeros(45, np.float32), state_std=np.ones(45, np.float32), action_mean=np.zeros(12, np.float32), action_std=np.ones(12, np.float32))


@pytest.fixture(scope="module")
def pool(tmp_path_factory):
    d = tmp_path_factory.mktemp("pool")
    (d / "startup.json").write_text(json.dumps({"segments": write_segments(d / "segments", LENGTHS)}))
    np.savez(d / "norm.npz", **STATS)
    fake_go2_wm(d / "init.pt", STATS)
    return d


def one(pool, out, *extra, its=4, module=F):
    """Step 1 through the wrapper of H24 (memory reset for every head)."""
    old, sys.argv = sys.argv, ["x", "--data", str(pool / "segments"), "--output", str(out), "--norm_stats", str(pool / "norm.npz"), "--seed", "7",
                               "--iterations", str(its), "--num_mini_batches", "3", "--mini_batch_size", "16", "--lr", "1e-3", "--termination_pos_weight", "1",
                               "--lazy_windows", "--save_interval", "2", "--log_interval", "1", "--skip_short_segments",
                               "--startup_segments", str(pool / "startup.json"), "--device", "cpu", *extra]
    B3.apply_patch()
    try:
        module.main()
    finally:
        sys.argv = old
        B3.remove_patch()
    return torch.load(out, weights_only=False)["system_dynamics_state_dict"]


def three(pool, out, *extra, its=4):
    old, sys.argv = sys.argv, ["x", "--data", str(pool / "segments"), "--startup-segments", str(pool / "startup.json"), "--norm", str(pool / "norm.npz"),
                               "--init", str(pool / "init.pt"), "--output", str(out), "--forecast", "24", "--iterations", str(its), "--num-mini-batches", "3",
                               "--mini-batch-size", "16", "--lr", "1e-3", "--seed", "7", "--device", "cpu", "--log-interval", "1", "--save-interval", "2", *extra]
    try:
        hp.main()
    finally:
        sys.argv = old
    return torch.load(out, weights_only=False)["system_dynamics_state_dict"]


equal = lambda a, b: a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
gap = lambda a, b: max(float((a[k] - b[k]).abs().max()) for k in a)


def test_step_1_is_unchanged_without_the_new_options(pool, tmp_path):
    show = subprocess.run(["git", "-C", str(MB), "show", f"{T16}:./fit_world_model_go2_pilot_segments.py"], capture_output=True, text=True, check=True)
    (tmp_path / "old_fit.py").write_text(show.stdout)
    spec = importlib.util.spec_from_file_location("old_fit", tmp_path / "old_fit.py")
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    assert equal(one(pool, tmp_path / "a/wm.pt", module=old), one(pool, tmp_path / "b/wm.pt"))


@pytest.mark.parametrize("fit, flag", [(one, "--backward_per_head"), (three, "--backward-per-head")])
def test_backward_per_head_is_the_same_gradient(pool, tmp_path, fit, flag):
    a, b = fit(pool, tmp_path / "a/wm.pt", its=1), fit(pool, tmp_path / "b/wm.pt", flag, its=1)
    c = fit(pool, tmp_path / "c/wm.pt", its=2)
    d = gap(a, b)
    print(f"{fit.__name__}: largest weight difference after 3 steps {d:.1e}, one more update moves weights by {gap(a, c):.1e}")
    assert d < 1e-4 and d < 0.05 * gap(a, c)


class Died(Exception):
    pass


@pytest.mark.parametrize("fit, flag, head", [(one, "--resume_state", "--backward_per_head"), (three, "--resume-state", "--backward-per-head")])
def test_a_resumed_run_equals_an_unbroken_one(pool, tmp_path, monkeypatch, fit, flag, head):
    whole = fit(pool, tmp_path / "a/wm.pt", head)
    state, real, steps = tmp_path / "state.pt", torch.optim.Adam.step, []

    def step(self, *x, **k):
        steps.append(1)
        if len(steps) == 9:                                              # in the third update, after the save of the second
            raise Died
        return real(self, *x, **k)
    with monkeypatch.context() as m:
        m.setattr(torch.optim.Adam, "step", step)
        with pytest.raises(Died):
            fit(pool, tmp_path / "b/wm.pt", head, flag, str(state))
    assert tw.checkpoint(state)["it"] == 2 and not list(tmp_path.glob("*.tmp"))
    torch.manual_seed(99)
    (tmp_path / "b/wm.pt").unlink(missing_ok=True)
    assert equal(whole, fit(pool, tmp_path / "b/wm.pt", head, flag, str(state)))
    if fit is three:
        a, b = (json.loads((tmp_path / x / "wm.pt.pilot.json").read_text()) for x in "ab")
        assert {k for k in a if a[k] != b[k]} <= {"wall_s", "s_per_it", "log"} and [x["state_loss"] for x in a["log"]] == [x["state_loss"] for x in b["log"]]
    with pytest.raises(SystemExit, match="belongs to another fit"):
        fit(pool, tmp_path / "c/wm.pt", head, flag, str(state), its=6)


def record(seed=2, draws="a"):
    pilot = dict({k: 1 for k in tw.SAME}, seed=seed, draws_sha256=draws, **tw.OFF)
    return dict(args=dict(lr=1e-3, seed=seed, iterations=2000), data_files=[dict(name="x", sha256="y")], rsl_rl_git=dict(commit="c"), seed=seed, total_rows=1, num_windows=1,
                termination_pos_weight_used=1.0, init_mode="scratch", ensemble_size=5, saved_iter=2000, b3_reset_per_head=True, stop_retrain="s",
                stop_retrain_calibration_sha256="z", stop_retrain_pos_weight=100.0, t16_horizon_pilot=pilot)


def test_recipe_check_finds_every_change():
    good = record(8101, "b")
    good["args"].update(backward_per_head=True, resume_state="x")
    assert tw.differences(record(), good, 8101) == []
    for change in (lambda t: t["args"].update(lr=2e-3), lambda t: t["args"].update(new_option=1), lambda t: t["data_files"].append(dict(name="w", sha256="v")), lambda t: t.update(init_mode="warm_start"),
                   lambda t: t["rsl_rl_git"].update(commit="d"), lambda t: t["t16_horizon_pilot"].update(lr=2), lambda t: t["t16_horizon_pilot"].update(reach_fall=True),
                   lambda t: t["t16_horizon_pilot"].update(seed=2), lambda t: t["t16_horizon_pilot"].update(draws_sha256="a"), lambda t: t.update(saved_iter=1750)):
        t = copy.deepcopy(good)
        change(t)
        assert len(tw.differences(record(), t, 8101)) == 1


@pytest.mark.parametrize("kept, passed, start, text", [
    ((.84, .90), (True, True), (.50, .70), "START uses errors that only H24 has"),
    ((.84, .90), (True, True), (.20, .00), "The old data do not hold START's falls"),
    ((.84, .90), (True, True), (.21, .10), "NOT DECIDED"), ((.84, .90), (True, True), (.49, .90), "NOT DECIDED"), ((.84, .90), (True, True), (.90, .04), "NOT DECIDED"),
    ((.83, .90), (True, True), (.70, .70), "NOT DECIDED (1 of 2 twins count)"), ((.84, .90), (True, None), (.70, .70), "NOT DECIDED (1 of 2"),
    ((.84, .90), (False, True), (.70, .70), "NOT DECIDED (1 of 2"), ((.90,), (True,), (.70,), "NOT DECIDED (1 of 2")])
def test_reading_table(kept, passed, start, text):
    d = lambda v: dict(zip("AB", v))
    assert tw.reading(d(kept), d(passed), d(start))[-1].startswith("FIRST QUESTION: " + text)


# ----------------------------------------------------------------------------- the launcher

SHIM = r'''#!%(py)s
"""Stand-in for the interpreter of the machine: the real scripts with tiny numbers on the processor; no hash of a real file."""
import json, os, runpy, sys, time
from pathlib import Path
a = sys.argv[1:]
root = Path(os.environ["STAND"])
with open(root / "calls", "a") as f:
    f.write(json.dumps([os.environ.get("CUDA_VISIBLE_DEVICES"), *a]) + "\n")
name = Path(a[0]).name
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path[:0] = [str(Path(a[0]).resolve().parent), %(mb)r, %(mb)r + "/analysis"]
import torch
torch.set_num_threads(1)
def put(k, v):
    if k in a: a[a.index(k) + 1] = v
if name == "go2_twins.py":
    import go2_twins as t
    t.STEP1, t.STEP3 = 8, 4
    t.PINS = json.loads((root / "pins.json").read_text())
    sys.exit(t.main(a[1:]))
if name == "go2_d2_qualify.py":
    o = Path(a[a.index("--out") + 1]); o.mkdir()
    (o / "d2_qualify.json").write_text("{}"); (o / "d2_qualify.txt").write_text("D2 PASS\n"); sys.exit(0)
if name == "go2_stop_retrain.py":
    wm, o = a[a.index("--wm") + 1], Path(a[a.index("--out") + 1]); o.mkdir()
    c = torch.load(wm, weights_only=False)
    c["provenance"].update(stop_retrain="A", stop_retrain_calibration_sha256="z", stop_retrain_pos_weight=100.0)
    torch.save(c, o / "stop.pt"); (o / "option1.json").write_text("{}"); print("[option1] chosen w: 100"); sys.exit(0)
real = "timing" not in a[a.index("--output") + 1]
one = name == "fit_reset_per_head.py"
want = a[a.index("--iterations") + 1]
assert want in (("2000",) if one and real else ("300",) if real else ("20", "1"))
put("--iterations", ("8" if one else "4") if real else "1")
put("--save_interval", "2" if real else "1"); put("--log_interval", "1")
if not one and real: a += ["--save-interval", "2"]
for k in ("--num_mini_batches", "--num-mini-batches"): put(k, "2")
for k in ("--mini_batch_size", "--mini-batch-size"): put(k, "8")
assert a[a.index("--device") + 1] == "cuda:0"; put("--device", "cpu")
if real and os.environ.get("SLOW"):
    step = torch.optim.Adam.step
    torch.optim.Adam.step = lambda self, *x, **k: (time.sleep(float(os.environ["SLOW"])), step(self, *x, **k))[1]
sys.argv = a
runpy.run_path(a[0], run_name="__main__")
'''


class Stand:
    """A stand-in machine: code in its own small repository, inputs, nvidia-smi, power, T37's folder."""

    def __init__(self, d, pool, machine):
        self.d, self.machine = d, machine
        self.code = d / "code"
        shutil.copytree(MB, self.code / "scripts/reinforcement_learning/model_based", ignore=shutil.ignore_patterns("__pycache__", "tests", "logs"))
        (self.code / ".gitignore").write_text("logs/\n__pycache__/\n")
        self.ws = d / ("ws" if machine == "workstation" else "root")
        base = self.ws / ("" if machine == "workstation" else "from_workstation") / "Uncertainty-Aware-Robotic-World-Model-Go2/upstream"
        self.p2 = base / "robotic_world_model/logs/p2"
        self.rsl = base / "rsl_rl_rwm"
        self.rsl.mkdir(parents=True)
        for repo in (self.code, self.rsl):
            (repo / "x").write_text("x")
            for c in (["init", "-q"], ["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"]):
                subprocess.run(["git", "-C", str(repo), *c], check=True)
        self.commit = subprocess.run(["git", "-C", str(self.code), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        rsl = subprocess.run(["git", "-C", str(self.rsl), "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True).stdout.strip()
        self.script = self.code / "scripts/reinforcement_learning/model_based/go2_twin.sh"
        self.script.write_text(self.script.read_text().replace("6b4eaf6ed352", rsl))
        subprocess.run(["git", "-C", str(self.code), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "y"], check=True)
        self.commit = subprocess.run(["git", "-C", str(self.code), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        data = self.p2 / "t16_1203/prepare/data"
        data.mkdir(parents=True)
        shutil.copy(pool / "norm.npz", data / "go2_norm.npz")
        self.data = data if machine == "workstation" else self.ws / "mirror_pools/a"
        self.data.mkdir(parents=True, exist_ok=True)
        shutil.copytree(pool / "segments", self.data / "segments")
        shutil.copy(pool / "startup.json", self.data / "startup.json")
        files = dict(h24="t16_horizon_1205_1533/h24/wm.pt", cal="a4_d1_cal3/probe.npz", probe="a4_d1_probe3/probe.npz", round0="go2_round0_1118/round0_s2_seed101.npz", held="a4_d6b_1123/data/r0/withheld.json")
        for k, f in files.items():
            (self.p2 / f).parent.mkdir(parents=True, exist_ok=True)
            if k != "h24" and (machine == "workstation" or k in ("cal", "probe")):
                (self.p2 / f).write_text(k)
        self.h24 = self.p2 / files["h24"]
        shutil.copy(pool / "h24.pt", self.h24)
        (self.p2 / "t16_1203/launch_manifest.json").write_text(json.dumps(dict(inputs=dict(r0_withheld=dict(sha256=tw.sha(self.p2 / files["held"]))))) if machine == "workstation" else "{}")
        pins = dict(h24=self.h24, norm=data / "go2_norm.npz", startup=self.data / "startup.json", **{k: self.p2 / files[k] for k in ("cal", "probe", "round0") if (self.p2 / files[k]).exists()})
        (d / "pins.json").write_text(json.dumps({k: tw.sha(v) for k, v in pins.items()}))
        (d / "bin").mkdir()
        (d / "bin/nvidia-smi").write_text(f'#!/bin/bash\ncase "$*" in *temperature*) cat {d}/temp;; *) cat {d}/free;; esac\n')
        # only processes of this stand-in: other tests on the same computer look like project jobs, too
        (d / "bin/pgrep").write_text(f'#!/bin/bash\n/usr/bin/pgrep "$@" | while read p; do [[ $(readlink /proc/$p/cwd) != {d}/* ]] || echo $p; done\n')
        self.py = d / "bin/python-stand-in"
        self.py.write_text(SHIM % dict(py=sys.executable, mb=str(self.code / "scripts/reinforcement_learning/model_based")))
        for f in (d / "bin").iterdir():
            f.chmod(0o755)
        for f, v in (("free", 20000), ("temp", 60), ("ac", 1)):
            (d / f).write_text(f"{v}\n")
        self.t37 = self.ws / "wt/t37/logs/p2/t37_replication_1224_0827/train"
        if machine == "workstation":
            self.t37.mkdir(parents=True)
            for k in range(12):
                (self.t37 / f"{k}.json").write_text("{}")

    def env(self, **more):
        return {**dict(os.environ, PATH=f"{self.d}/bin:{os.environ['PATH']}", WS=str(self.ws), ROOT=str(self.ws), RSL=str(self.rsl), PY=str(self.py), STAND=str(self.d), EXPECT=self.commit,
                    AC=str(self.d / "ac"), TICK="0.2", WAIT="0.1", TRIES="3", COOL="0", MEM="9000"), **more}

    def start(self, approval="stand-in text", out=None, **more):
        if self.machine == "laptop":
            out = out or self.ws / "twin_x"
            Path(out).mkdir(exist_ok=True)
            more = dict(dict(END=str(int(time.time()) + 7200)), **more)
        return subprocess.Popen(["bash", str(self.script), self.machine, approval, *([str(out)] if out else [])], env=self.env(**more), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    def run(self, *a, **k):
        p = self.start(*a, **k)
        text = p.communicate(timeout=300)[0]
        return p.returncode, text

    def calls(self):
        f = self.d / "calls"
        return [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []

    trained = lambda self: [c for c in self.calls() if any(x.startswith("cuda") for x in c if x)]
    out = lambda self: next((self.code / "logs/p2").glob("twin_8101_*")) if self.machine == "workstation" else self.ws / "twin_x"


@pytest.fixture(scope="module")
def h24(pool):
    """A stand-in H24 with the options of the launcher, seed 2, made by the real trainers."""
    one_ = lambda out: one(pool, out, "--num_mini_batches", "2", "--mini_batch_size", "8", "--log_interval", "50", its=8)
    one_(pool / "s1/wm.pt")
    c = torch.load(pool / "s1/wm.pt", weights_only=False)
    c["provenance"].update(b3_reset_per_head=True, seed=2, stop_retrain="A", stop_retrain_calibration_sha256="z", stop_retrain_pos_weight=100.0)
    c["provenance"]["args"].update(seed=2, device="cpu", log_interval=1)
    torch.save(c, pool / "init2.pt")
    old = pool / "init.pt"
    shutil.copy(old, pool / "init_keep.pt")
    shutil.copy(pool / "init2.pt", old)
    three(pool, pool / "h24.pt", "--num-mini-batches", "2", "--mini-batch-size", "8", "--lr", "1e-4", "--seed", "2")
    shutil.copy(pool / "init_keep.pt", old)
    return pool


@pytest.fixture(params=["workstation", "laptop"])
def stand(request, tmp_path, h24):
    # the scripts start with a PYTHONPATH of the launcher; the stand-in rsl_rl folder is empty, so the real one is linked into it
    s = Stand(tmp_path, h24, request.param)
    import rsl_rl
    (s.rsl / ".git/info/exclude").write_text("rsl_rl\n")
    (s.rsl / "rsl_rl").symlink_to(Path(rsl_rl.__file__).parent)
    return s


only = lambda s, m: s.machine == m or pytest.skip(f"only on the {m}")


def test_launcher_whole_chain_then_nothing_left_to_do(stand):
    rc, text = stand.run()
    assert rc == 0, text
    assert "recipe OK" in text and "EXPECTED END" in text and "measuring 20 updates" in text
    assert ("D2 PASS" in text) == (stand.machine == "workstation") and ("does not count yet" in text) == (stand.machine == "laptop")
    seed = {"workstation": "8101", "laptop": "8102"}[stand.machine]
    train = stand.trained()
    assert len(train) == 5 and all(c[0] == "0" for c in train) and all(c[c.index("--seed") + 1] == seed for c in train if "--seed" in c)
    assert all(c[0] == "" for c in stand.calls() if c not in train)
    rc, text = stand.run(out=stand.out())
    assert rc == 0 and len(stand.trained()) == 5 and "recipe OK" in text


def test_launcher_stop_in_the_middle_then_second_start_equals_an_unbroken_run(stand, tmp_path):
    p = stand.start(SLOW="0.3")
    state = None
    for _ in range(1200):
        time.sleep(0.05)
        if (stand.code / "logs/p2").exists() or stand.machine == "laptop":
            try:
                state = stand.out() / "fit/state.pt"
            except StopIteration:
                continue
            if state.exists():
                break
    if stand.machine == "workstation":
        (stand.d / "free").write_text("3000\n")
    else:
        (stand.d / "ac").write_text("0\n")
    text = p.communicate(timeout=60)[0]
    assert p.returncode == 3 and "The saved updates are kept" in text and not (stand.out() / "fit/done").exists(), text
    assert ("3000 MiB" if stand.machine == "workstation" else "charger unplugged") in text
    (stand.d / "free").write_text("20000\n")
    (stand.d / "ac").write_text("1\n")
    rc, text = stand.run(out=stand.out())
    assert rc == 0 and "RESUMED after update" in (stand.out() / "fit/fit.log").read_text(), text
    broken = torch.load(stand.out() / "h24/wm.pt", weights_only=False)["system_dynamics_state_dict"]
    shutil.move(stand.out(), tmp_path / "first")
    rc, text = stand.run()
    assert rc == 0, text
    assert equal(broken, torch.load(stand.out() / "h24/wm.pt", weights_only=False)["system_dynamics_state_dict"])


@pytest.mark.parametrize("approval, text", [("", "no approval text"), ("<approval>", "no approval text"), ("go2_stop_retrain.py yes", "names a project script")])
def test_launcher_refuses_without_approval(stand, approval, text):
    rc, said = stand.run(approval)
    assert rc == 2 and text in said and not stand.calls()


def test_launcher_refuses_wrong_files_code_and_time(stand):
    rc, text = stand.run(EXPECT="0" * 40)
    assert rc == 2 and "is not a clean" in text
    f = stand.data / "segments/s1.csv"
    keep = f.read_text()
    f.write_text(keep + "1\n")
    rc, text = stand.run()
    assert rc == 2 and "1 of 7 training files" in text and not stand.trained()
    f.write_text(keep)
    norm = stand.p2 / "t16_1203/prepare/data/go2_norm.npz"
    norm.rename(norm.with_suffix(".x"))
    rc, text = stand.run()
    assert rc == 2 and "missing" in text and not stand.trained()
    norm.with_suffix(".x").rename(norm)
    soon = dict(MAX="60") if stand.machine == "workstation" else dict(END=str(int(time.time()) + 60))
    rc, text = stand.run(**soon)                                       # 900 s for the rest alone
    assert rc == 2 and "it cannot end before" in text and all("timing" in c[c.index("--output") + 1] for c in stand.trained())


def test_launcher_too_little_memory_before_the_start(stand):
    (stand.d / "free").write_text("6000\n")
    rc, text = stand.run()
    assert rc == 2 and f"only 6000 MiB of GPU memory free, {8192 if stand.machine == 'workstation' else 6144} needed" in text and not stand.trained()


def test_laptop_heat_and_direct_start(stand):
    only(stand, "laptop")
    p = subprocess.run(["bash", str(stand.script), "laptop", "text", str(stand.ws / "twin_x")], env=stand.env(), capture_output=True, text=True)
    assert p.returncode == 2 and "night6_twin.sh" in p.stdout
    (stand.d / "temp").write_text("88\n")
    rc, text = stand.run()
    assert rc == 3 and "GPU above 87 C" in text


def fake_job(stand, script, cwd):
    """A process whose command line and folder look like a project job."""
    cwd.mkdir(parents=True, exist_ok=True)
    return subprocess.Popen(["bash", "-c", f"exec -a '{script if ' ' in script else '/x/python3 ' + script}' sleep 120"], cwd=cwd)


def test_workstation_t37_and_other_jobs(stand):
    only(stand, "workstation")
    (stand.t37 / "11.json").unlink()
    rc, text = stand.run()
    assert rc == 2 and "12 of 12" in text and not stand.trained()
    (stand.t37 / "11.json").write_text("{}")
    for script, where, rc_, said in (("e1_train.py", "wt/t37", 2, "T37 trains"), ("go2_branch_record.py", "wt/sisters", 2, "another project job runs"),
                                   ("bash go2_sisters.sh record", "wt/sisters", 2, "another project job runs"), ("eval_episode_stats.py", "wt/t37", 0, "recipe OK")):
        j = fake_job(stand, script, stand.ws / where)
        try:
            time.sleep(0.2)
            rc, text = stand.run()
        finally:
            j.kill(); j.wait()
        assert rc == rc_ and said in text, text
        assert bool(stand.trained()) == (rc_ == 0)


def test_workstation_ends_itself_when_t37_trains(stand):
    only(stand, "workstation")
    p = stand.start(SLOW="0.5")
    while not list((stand.code / "logs/p2").glob("twin_*/fit/fit.log")):
        time.sleep(0.1)
        assert p.poll() is None
    j = fake_job(stand, "e1_train.py", stand.ws / "wt/t37")
    try:
        text = p.communicate(timeout=60)[0]
        assert j.poll() is None                                         # T37 itself is left alone
    finally:
        j.kill(); j.wait()
    assert p.returncode == 3 and "T37 trains" in text


def test_queue_twin_b_and_its_second_start(stand):
    only(stand, "workstation")
    def queue(**k):                                                    # go2_queue.sh starts its job in a group of its own
        return subprocess.Popen(["bash", str(stand.script), "queue"], env=stand.env(**k), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    p = queue()
    assert "for go2_queue.sh only" in p.communicate(timeout=60)[0] and p.returncode == 2
    log = stand.t37.parent / "queue.log"
    log.write_text("x [t32] waiting for 8 GiB GPU before eval_spawn/x\n")
    p = queue(QUEUE_JOB="twin_B", SLOW="0.3")
    time.sleep(6)
    assert not stand.trained()                                         # T37 waits for memory: it goes first
    log.write_text("x [t32 eval] running\n")
    find = lambda: list((stand.code / "logs/p2").glob("twin_8102_*/fit/state.pt"))
    for _ in range(1200):
        time.sleep(0.05)
        if find():
            break
    group = subprocess.run(["/usr/bin/pgrep", "-g", str(p.pid), "-f", "fit_reset_per_head"], capture_output=True, text=True).stdout.split()
    assert find() and group                                            # the training is in the queue's group: it is ours, and it ends with it
    os.killpg(p.pid, signal.SIGTERM)
    p.communicate(timeout=60)
    time.sleep(1)
    assert not subprocess.run(["/usr/bin/pgrep", "-g", str(p.pid)], capture_output=True, text=True).stdout
    p = queue(QUEUE_JOB="twin_B")
    text = p.communicate(timeout=300)[0]
    assert p.returncode == 0 and "recipe OK" in text and "D2 PASS" in text and "goes first" not in text, text
    folder, = (stand.code / "logs/p2").glob("twin_8102_*")
    assert "RESUMED after update" in (folder / "fit/fit.log").read_text() and not list((stand.code / "logs/p2").glob("twin_8101_*"))
    assert all(c[c.index("--seed") + 1] == "8102" for c in stand.trained() if "--seed" in c)
