"""The two launchers of the restore test with stand-ins for git, the GPU, conda and the simulator (no GPU, no simulator)."""
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys

import pytest

RL = Path(__file__).resolve().parents[3] / "rsl_rl"
FAKES = dict(
    git='case "$*" in *rsl_rl_rwm*) echo 6b4eaf6ed352;; *IsaacLab*) echo 3c6e67bb5c7a;; *status*) ;; *) echo abc1234def;; esac',
    pgrep="exit 1",
    **{"nvidia-smi": 'case "$*" in *free*) echo 9000;; *) echo ${TEMP_IS:-70};; esac'},
    python=f'case "$*" in *find_spec*) echo "$FAKE_WT/source/x.py";; *go2_branch_record.py*) exec {sys.executable} "$FAKE_SIM" "$@";; '
           f'*) exec {sys.executable} "$@";; esac')
SIM = '''
import json, os, pathlib, sys, time
sys.path.insert(0, os.environ["TESTS"])
from test_go2_branch_record import made_up
a = sys.argv
get = lambda k: a[a.index(k) + 1]
time.sleep(float(os.environ.get("SLOW", 0)))
if os.environ.get("CRASH"): sys.exit(1)
f = float(get("--friction-scale"))
n = 40 if f < 1 else int(os.environ.get("NOMINAL_FALLS", 40))
assert get("--mode") == "repeat" and pathlib.Path(get("--checkpoint")).is_file()
if "w_71" in get("--checkpoint") and "RL_TWO" in os.environ: assert ("w_7101" in get("--checkpoint")) == (f < 1)
r = made_up(falls=n, repeat=n if f == 1 else int(os.environ.get("REPEAT", 40)), seed=int(get("--seed")), friction=f)
out = pathlib.Path(get("--out")); out.mkdir()
(out / "result.json").write_text(json.dumps(r, indent=1))
print("==== go2_branch_record"); print("toy"); print("==== end")
'''


@pytest.fixture
def box(tmp_path):
    (tmp_path / "bin").mkdir()
    for name, body in FAKES.items():
        p = tmp_path / "bin" / name
        p.write_text("#!/usr/bin/env bash\n" + body + "\n")
        p.chmod(p.stat().st_mode | stat.S_IXUSR)
    (tmp_path / "sim.py").write_text(SIM)
    (tmp_path / "w_7101").mkdir()
    (tmp_path / "w_7101/model.pt").write_text("m")
    (tmp_path / "w_7102").mkdir()
    (tmp_path / "w_7102/model.pt").write_text("other")
    (tmp_path / "ac").write_text("1")
    conda = tmp_path / "conda/etc/profile.d"
    conda.mkdir(parents=True)
    (conda / "conda.sh").write_text("conda() { :; }\n")

    def run(script, *args, **env):
        e = dict(os.environ, PATH=f"{tmp_path}/bin:{os.environ['PATH']}", FAKE_SIM=str(tmp_path / "sim.py"), TESTS=str(Path(__file__).parent),
                 FAKE_WT=str(RL.parents[2]), ROOT=str(tmp_path), CONDA=str(tmp_path / "conda"), UP=str(tmp_path / "up"), AC=str(tmp_path / "ac"),
                 HOUR="23", TICK="1", WAIT="1", MEM="7000", MEM_TRIES="2", EXPECT="abc1234", CUDA_VISIBLE_DEVICES="")
        return subprocess.run(["bash", str(script), *args], capture_output=True, text=True, env=dict(e, **env), cwd=tmp_path)
    run.dir = tmp_path
    return run


@pytest.mark.parametrize("env,code,text", [
    ({}, 0, "RESTORE RESULT: PASS"), (dict(REPEAT="30"), 4, "RESTORE RESULT: FAIL"),
    (dict(NOMINAL_FALLS="10"), 0, "3 recording(s) of floor x1.0 together"),                  # 3 x 10 falls reach the minimum
    (dict(NOMINAL_FALLS="4", PARTS="2"), 5, "RESTORE RESULT: NOT DECIDED"),
    (dict(HOUR="13"), 2, "allowed from 23:00"), (dict(EXPECT="fffffff"), 2, "not a clean fffffff"), (dict(CRASH="1"), 1, "x0.30_1 did not finish"),
    (dict(TEMP_IS="90", SLOW="30"), 3, "above 87"), (dict(MAX="2", SLOW="30"), 3, "time limit"), (dict(MEM="5000"), 2, "of memory available")])
def test_laptop(box, env, code, text):
    r = box(RL / "go2_restore_laptop.sh", str(box.dir / "w_7101/mod*.pt"), str(box.dir / "w_7102/mod*.pt"), RL_TWO="1", **env)
    assert r.returncode == code and text in r.stdout, r.stdout + r.stderr


def test_laptop_wants_one_walker_per_floor(box):
    one, both = str(box.dir / "w_7101/model.pt"), str(box.dir / "w_*/model.pt")
    assert "0 files fit" in box(RL / "go2_restore_laptop.sh", one, "/nowhere/*.pt").stdout
    assert "2 files fit" in box(RL / "go2_restore_laptop.sh", one, both).stdout
    assert "give two walkers" in box(RL / "go2_restore_laptop.sh", one).stdout


def test_laptop_goes_on_when_memory_comes_back(box):
    smi = box.dir / "bin/nvidia-smi"
    smi.write_text(f'#!/usr/bin/env bash\ncase "$*" in *free*) [ -e {box.dir}/seen ] && echo 9000 || {{ touch {box.dir}/seen; echo 100; }};; *) echo 70;; esac\n')
    r = box(RL / "go2_restore_laptop.sh", str(box.dir / "w_7101/model.pt"), str(box.dir / "w_7102/model.pt"))
    assert r.returncode == 0 and "waiting for memory: GPU 100 MiB" in r.stdout, r.stdout + r.stderr


@pytest.mark.parametrize("env,text", [({}, "RESTORE RESULT: PASS"), (dict(NOMINAL_FALLS="4", PARTS="2"), "RESTORE RESULT: NOT DECIDED"),
                                      (dict(REPEAT="30"), "RESTORE RESULT: FAIL")])
def test_container(box, env, text):
    wt = box.dir / "wt/scripts/reinforcement_learning"
    shutil.copytree(RL, wt / "rsl_rl")
    shutil.copytree(RL.parent / "model_based/analysis", wt / "model_based/analysis", ignore=shutil.ignore_patterns("tests"))
    script = wt / "rsl_rl/go2_branch_record.sh"
    script.write_text(script.read_text().replace("/workspace", f"{box.dir}/workspace").replace("/isaac-sim/python.sh", f"{box.dir}/bin/python"))
    walker = box.dir / "w_7101/model.pt"
    sha = subprocess.run(["sha256sum", walker], capture_output=True, text=True).stdout[:12]
    r = box(script, "restore", "yes, approved", POLICY=str(walker), POLICY_SHA=sha, **env)
    assert r.returncode == 0 and text in r.stdout, r.stdout + r.stderr
    assert "needs POLICY" in box(script, "restore", "yes, approved").stdout
