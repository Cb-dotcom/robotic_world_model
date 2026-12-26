"""go2_sisters.py and go2_sisters.sh on made-up walkers, with stand-ins for the simulator, the GPU and the process list. No GPU."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

AN = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(AN), str(AN.parent)]
import go2_sisters as g  # noqa: E402

SIM = r'''
import hashlib, json, os, sys, time
import numpy as np
a = sys.argv; get = lambda k: a[a.index(k) + 1]
out, seed, tag, e = get("--out"), int(get("--seed")), os.path.basename(get("--out")), os.environ
assert os.path.isfile(os.path.dirname(out) + "/list.json"), "recorded before the list"
assert (get("--mode"), get("--friction-scale"), get("--num_envs"), get("--num_steps"), get("--cmd_resample_s")) == ("level", "0.30", "256", "2000", "10")
assert "--headless" in a and e["CUDA_VISIBLE_DEVICES"] == "0" and e["WANDB_MODE"] == "offline"
open(e["D"] + "/calls", "a").write(f"{tag} {seed}\n")
if tag == e.get("T37_STARTS_IN"): open(e["D"] + "/procs", "a").write("77 /isaac-sim/kit/python x/e1_train.py --run 7001\n")
if tag in (e.get("T37_STARTS_IN"), e.get("HANG")): time.sleep(60)
if tag == e.get("FAIL"): sys.exit(0)
if tag == e.get("EATS_MEMORY"): open(e["D"] + "/free", "w").write("8191")
if tag == e.get("MEMORY_GONE"): open(e["D"] + "/free", "w").write("3071"); time.sleep(60)
s = np.zeros((100, 256, 45), np.float32); s[..., 8] = -1; z = np.zeros((100, 256), bool); t = z.copy(); t[50, 2] = True
more = dict(policy_observation=s, previous_action=s[..., :12], command=s[..., :3], sim_time_left=s[..., 0], sim_episode_length=s[..., 0])
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
m = dict(seed=seed, num_envs=256, num_steps=100, step_dt=.02, push_enabled=False, policy_noise=True, side_load=None, command_list=None,
         command_resampling_s=[10.0, 10.0], checkpoint_sha256=sha(get("--checkpoint")), friction_shift=dict(factor=.3, verified=tag != e.get("BAD_FLOOR")))
os.mkdir(out)
np.savez(out + "/trace.npz", state=s, next_state=s, action=s[..., :12], contact=s[..., :8] > 1, done=t, terminated=t, time_out=z, metadata=json.dumps(m), **more)
json.dump(dict(m, trace_sha256=sha(out + "/trace.npz")), open(out + "/trace.json", "w")); json.dump(dict(complete=True), open(out + "/result.json", "w"))
'''


def workspace(d):
    """T20's six records in a shared logs folder that two worktrees link to; the policies lie in one worktree."""
    ws = d / "ws"
    shared = ws / "Uncertainty-Aware-Robotic-World-Model-Go2/upstream/robotic_world_model/logs/p2"
    (shared.parents[2] / "rsl_rl_rwm").mkdir(parents=True)
    for wt in ("t20", "other"):
        (ws / "wt" / wt / "logs").mkdir(parents=True)
    train = shared / "t20_penalty_1207_1954/train"
    train.mkdir(parents=True)
    for wt in ("t20", "other"):
        (ws / "wt" / wt / "logs/p2").symlink_to(shared)
    for tag, w in g.WALKERS.items():
        rel = f"logs/offline/go2_flat/x_{w['run']}/policy_4298.pt"
        p = ws / "wt/t20" / rel
        p.parent.mkdir(parents=True)
        p.write_text(tag)
        (train / f"{tag}.json").write_text(json.dumps(dict(run=str(w["run"]), seed=w["seed"], penalty_weight=w["penalty_weight"], policy=rel, policy_sha256=hashlib.sha256(tag.encode()).hexdigest())))
    return ws


def test_the_six_walkers():
    assert [(t, w["run"], w["seed"], w["penalty_weight"], w["recording_seed"]) for t, w in g.WALKERS.items()] == [
        ("ON2001", 5201, 2001, -1.0, 7341), ("ON2002", 5202, 2002, -1.0, 7342), ("ON2003", 5203, 2003, -1.0, 7343),
        ("OFF2001", 5211, 2001, 0.0, 7344), ("OFF2002", 5212, 2002, 0.0, 7345), ("OFF2003", 5213, 2003, 0.0, 7346)]


def test_records_and_hashes(tmp_path):
    ws = workspace(tmp_path)
    assert all(Path(w["checkpoint"]).read_text() == t for t, w in g.find(ws).items())
    rec = ws / "wt/t20" / g.RUN / "train/ON2003.json"
    old = rec.read_text()
    rec.write_text(old.replace("-1.0", "0.0"))
    with pytest.raises(g.Refuse, match="ON2003: the record says"):
        g.find(ws)
    rec.write_text(old.replace('"5203"', '"5202"'))
    with pytest.raises(g.Refuse, match="ON2003: the record says"):
        g.find(ws)
    rec.write_text(old)
    next(ws.glob("wt/t20/logs/offline/go2_flat/x_5212/*.pt")).write_text("changed")
    with pytest.raises(g.Refuse, match="OFF2002: .* T20 recorded"):
        g.find(ws)
    rec.unlink()
    with pytest.raises(g.Refuse, match="ON2003: 0 records"):
        g.find(ws)


def walkers(on, off):
    three = lambda arm, v: {f"{arm}{2001 + i}": dict(pull=x) for i, x in enumerate(v) if x != "missing"}
    return {**three("ON", on), **three("OFF", off)}


def test_reading():
    has, none, wide = [-9.0, -12, -6], [-1.0, -3, 1], [-5.0, -8, -2]
    assert [g.pull(x) for x in (has, none, wide, [-7.0, -15, 1], [-6.0, -8, -1], [2.0, 1, 3], None)] == ["has the pull", "has no pull", "open", "open", "has the pull", "has no pull", "open"]
    v = lambda on, off: [r[2] for r in g.readings(walkers(on, off))]
    O, N, Y = "OPEN", "DOES NOT HOLD", "HOLDS"
    assert v([has] * 3, [none] * 3) == [O, O, N, N, O]
    assert v([none] * 3, [none] * 3) == [N, N, Y, N, O]
    assert v([none, none, wide], [has] * 3) == [N, O, O, Y, N]                 # an open sister keeps "0 of 3" open
    assert v([has, has, "missing"], [[-20.0, -25, -15]] * 3) == [O, O, N, O, O]
    assert v([None] * 3, [None] * 3) == [O] * 5
    full = {t: dict(x, own=dict(falls=60, used=20, share=[.1, 0, .2], share45=[.1, 0, .2]), falls=60, used=60 if t == "ON2001" else 49, kept=[.2, .1, .3], recoveries=9) for t, x in walkers([has] * 3, [none] * 3).items()}
    T = g.text(full)
    assert [("NO VERDICT ON KEPT" in x) for x in T[2:8]] == [False] + [True] * 5


def test_own_falls_reading():
    def say(on, off, few=()):
        v = {f"{a}{2001 + i}": x for a, xs in (("ON", on), ("OFF", off)) for i, x in enumerate(xs)}
        return g.own_reading({t: dict(own=dict(used=19 if t in few else 20, share=None if x is None else [x, 0, 1])) for t, x in v.items()}).split(" (")[0]
    luck, guard, bad, open_ = "START was not luck", "The penalty protects", "START was one unlucky run", "NOT DECIDED"
    assert say([.25, .1, .9], [0, .25, .6]).startswith(luck)
    assert say([.0, .1, .2], [0, .3, .6]) == open_                             # four of six, but only one without the penalty
    assert say([.5, .6, .9], [0, .25, .4]).startswith(guard)
    assert say([.5, .6, .9], [0, .25, .9]).startswith(guard)                   # also four at 50 %: the row that stands first counts
    assert say([.5, .6, .4], [0, .25, .4]) == open_
    assert say([.5, .6, .9], [.5, .3, .4]).startswith(bad)
    assert say([.0, .1, .2], [0, .1, .2], few=("ON2001", "ON2002", "OFF2001")) == open_
    assert say([.0, None, .2], [0, .1, .2], few=("ON2002",)).startswith(luck)


def test_measure_is_the_pilots_and_the_first_step_tool(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from test_go2_signal_tests import ID, model
    import go2_first_step as fs
    import go2_pilots_11_14 as pt
    T, N = 400, 6
    S = np.random.default_rng(0).normal(0, .1, (T + 1, N, 45)).astype(np.float32)
    a = np.zeros((T + 1, N))
    a[100:110] = 10                                                          # a wobble that comes back
    a[180:201, :4] = np.linspace(0, 60, 21)[:, None]                          # a fall at row 199 of four robots
    a[201:] = 0
    S[..., 3:6] = [0, np.radians(40), 0]
    S[..., 6], S[..., 7], S[..., 8] = np.sin(np.radians(a)), 0, -np.cos(np.radians(a))
    done = np.zeros((T, N), bool)
    done[199, :4] = True
    tr = dict(state=S[:-1], next_state=S[1:], action=np.random.default_rng(1).normal(0, .1, (T, N, 12)).astype(np.float32), contact=np.zeros((T, N, 8), bool),
              done=done, terminated=done, time_out=np.zeros((T, N), bool))
    sd = model(tmp_path)
    r = g.measure(sd, ID, [("ON2001", [lambda: tr])])["ON2001"]
    case = pt.collect([lambda: pt.episodes(tr, "ON2001")])["recovery"]
    want = pt.p14(sd, ID, "x", case, np.random.default_rng(1))[1]
    assert r["pull"] == pytest.approx(want["step1"]) and r["recoveries"] == len(case[0]) >= 6 and (r["falls"], r["used"]) == (4, 4)
    two = g.measure(sd, ID, [("ON2001", [lambda: tr, lambda: tr])])["ON2001"]     # recordings are pooled
    assert (two["falls"], two["used"], two["recoveries"]) == (8, 8, 2 * r["recoveries"])
    w = fs.Windows()
    w.add(fs.episodes(tr, "ON2001"))
    s, x, _ = w.pack()["target", "fall"]
    P, real = fs.tilt(fs.roll(sd, s, x, 8, ID)).mean(1), fs.tilt(s[:, -1])
    assert r["kept"][0] == pytest.approx(1 + (P - real).mean() / (real - fs.tilt(s[:, -9])).mean())


# ----------------------------------------------------------------------------- the launcher

@pytest.fixture
def box(tmp_path):
    d, ws, b = tmp_path, workspace(tmp_path), tmp_path / "bin"
    an = d / "code/scripts/reinforcement_learning/model_based/analysis"
    an.mkdir(parents=True)
    b.mkdir()
    src = (AN / "go2_sisters.py").read_text().replace("= 256, 2000, 0.30", "= 256, 100, 0.30")
    assert "256, 100, 0.30" in src
    (an / "go2_sisters.py").write_text(src)
    (an / "go2_sisters.sh").write_text((AN / "go2_sisters.sh").read_text())
    (d / "sim.py").write_text(SIM)
    (d / "procs").write_text("5 bash /workspace/approvals/t37_replication_DRAFT.sh launch text\n")
    (d / "free").write_text("9000")
    (d / "ps").write_text("")
    train = ws / "wt/t37/logs/p2/t37_replication_x/train"
    train.mkdir(parents=True)
    for i in range(12):
        (train / f"{i}.json").write_text("{}")
    for name, body in dict(
            git='case "$*" in *rsl_rl_rwm*) echo 6b4eaf6ed352;; *status*) [ -z "${DIRTY:-}" ] || echo " M x";; *) echo abcdef123456789;; esac',
            pgrep='grep -E -- "$2" "$D/procs"', **{"nvidia-smi": 'cat "$D/free"'},
            ps='while read -r p pp a; do [ "$p" = "$4" ] || continue; case "$2" in ppid=) echo " $pp";; *) echo "$a";; esac; done < "$D/ps"',
            py=f'case "$*" in *find_spec*) echo noise; echo "mbrl=$D/code/source/mbrl/mbrl/__init__.py";; *go2_branch_record.py*) {sys.executable} "$D/sim.py" "$@";; '
               f'*) [ "$CUDA_VISIBLE_DEVICES" = "" ] && {sys.executable} "$@" || exit 1;; esac').items():
        (b / name).write_text("#!/usr/bin/env bash\n" + body + "\n")
        (b / name).chmod(0o755)

    def run(*args, **env):
        e = dict(os.environ, PATH=f"{b}:{os.environ['PATH']}", D=str(d), WS=str(ws), PY=str(b / "py"), EXPECT="abcdef123456", TICK="0.2", FAKE_PROCS="1", **env)
        r = subprocess.run(["bash", str(an / "go2_sisters.sh"), *args], env=e, capture_output=True, text=True, timeout=110)
        calls = (d / "calls").read_text().split("\n")[:-1] if (d / "calls").exists() else []
        return r.returncode, r.stdout + r.stderr, calls
    run.d, run.base, run.ws = d, d / "code/logs/p2", ws
    return run


OK = "stand-in text"


def test_all_are_recorded_once(box):
    rc, out, calls = box("record", OK)
    first = [w["recording_seed"] for w in g.WALKERS.values()]
    assert rc == 0 and calls == [f"{t}_r{k + 1} {7341 + 6 * k + i}" for k in range(3) for i, t in enumerate(g.WALKERS)], out     # round by round
    assert first == list(range(7341, 7347)) and "left alone): 5 bash" in out and "12 of 12 trainings" in out
    j = json.loads(next(box.base.glob("sisters_rec_*/list.json")).read_text())
    assert j["use"].startswith("TEST ONLY, for ever") and len(g.finished(box.base)) == 18
    rc, out, _ = box("read")
    assert rc == 2 and "H24 or its normalizer is missing" in out, out


@pytest.mark.parametrize("env, args, why", [
    (dict(DIRTY="1"), ("record", OK), "not a clean"), ({}, ("record",), "no approval"), ({}, ("record", "<text>"), "no approval"),
    ({}, ("record", "run go2_t37_launch.py"), "names a project script"), ({}, ("go",), "mode 'go'")])
def test_refused(box, env, args, why):
    rc, out, calls = box(*args, **env)
    assert rc == 2 and why in out and not calls and not list(box.base.glob("sisters_rec_*")), out


@pytest.mark.parametrize("proc", ["9 python go2_t34_launch.py --out x", "9 python go2_branch_record.py --mode level", "9 python x/e1_train.py", "9 python x/fit_reset_per_head.py --epochs 1", "9 python eval_episode_stats.py --task x",
                                  "8 python go2_t37_launch.py\n9 python x/e1_train.py"])
def test_refused_while_a_project_job_runs(box, proc):
    (box.d / "procs").write_text(proc + "\n")
    rc, out, calls = box("record", OK)
    assert rc == 2 and "a project job runs" in out and not calls


T37_TESTS = "8 python go2_t37_launch.py --out x\n9 bash python.sh eval_episode_stats.py\n10 python eval_episode_stats.py --task x\n"


def test_t37_may_test_beside_us_but_not_train(box):
    (box.d / "procs").write_text(T37_TESTS)
    (box.d / "ps").write_text("8 1 python go2_t37_launch.py --out x\n9 8 bash python.sh eval_episode_stats.py\n10 9 python eval_episode_stats.py --task x\n")
    (last := next(box.ws.glob("wt/t37/logs/p2/*/train/11.json"))).unlink()
    rc, out, calls = box("record", OK)
    assert rc == 2 and "a project job runs: 8 python go2_t37" in out and not calls, out
    last.write_text("{}")
    rc, out, calls = box("record", OK, MAX="101")                              # one recording is enough here
    assert calls[0] == "ON2001_r1 7341" and "NOT RECORDED (no time left" in out, out


def test_t37s_recordings_may_run_beside_us_but_not_a_recorder_of_others(box):
    ps = "8 1 python go2_t37_launch.py --out x\n9 8 bash python.sh record_pre_reset_transitions.py\n10 9 python record_pre_reset_transitions.py --task x\n"
    (box.d / "procs").write_text(ps.replace("8 1 ", "8 ").replace("9 8 ", "9 ").replace("10 9 ", "10 "))
    (box.d / "ps").write_text(ps)
    rc, out, calls = box("record", OK, MAX="101")
    assert calls[0] == "ON2001_r1 7341" and "NOT RECORDED (no time left" in out, out
    (box.d / "ps").write_text(ps.replace("9 8 bash", "9 1 bash"))              # the same program, not started by T37
    rc, out, calls = box("record", OK)
    assert rc == 2 and "a project job runs: 9" in out, out


def test_refused_without_memory_or_with_a_changed_policy(box):
    (box.d / "free").write_text("8191")
    rc, out, calls = box("record", OK)
    assert rc == 2 and "only 8191 MiB" in out and not calls
    (box.d / "free").write_text("8192")
    next(box.ws.glob("wt/t20/logs/offline/go2_flat/x_5213/*.pt")).write_text("changed")
    rc, out, calls = box("record", OK)
    assert rc == 2 and "OFF2003" in out and not calls


def test_t37_starts_in_the_middle_then_the_rest_is_recorded_later(box):
    rc, out, calls = box("record", OK, T37_STARTS_IN="ON2002_r1")
    assert rc == 3 and len(calls) == 2 and "NOT RECORDED (a project job started: 77" in out and "ON2002_r1 ON2003_r1 OFF2001_r1" in out, out
    assert subprocess.run(["/usr/bin/pgrep", "-f", str(box.d / "sim.py")]).returncode == 1       # our recording is really gone
    (box.d / "procs").write_text("")
    import time
    time.sleep(1)                                                             # a new folder name
    rc, out, calls = box("record", OK)
    assert rc == 0 and len(calls) == 19 and [c.split()[0] for c in calls][:4] == ["ON2001_r1", "ON2002_r1", "ON2002_r1", "ON2003_r1"], out
    assert len(g.finished(box.base)) == 18


def test_memory_gone_between_two_recordings(box):
    rc, out, calls = box("record", OK, EATS_MEMORY="ON2001_r1")
    assert rc == 3 and len(calls) == 1 and "only 8191 MiB" in out, out


def test_memory_gone_during_a_recording(box):
    rc, out, calls = box("record", OK, MEMORY_GONE="ON2002_r1")
    assert rc == 3 and len(calls) == 2 and "only 3071 MiB of GPU memory left" in out and set(g.finished(box.base)) == {"ON2001_r1"}, out
    assert subprocess.run(["/usr/bin/pgrep", "-f", str(box.d / "sim.py")]).returncode == 1


def test_failures_and_time_limits(box):
    rc, out, calls = box("record", OK, FAIL="ON2001_r1", BAD_FLOOR="ON2002_r1", HANG="ON2003_r1", ONE="6")
    assert rc == 1 and len(calls) == 18 and "FAILED: ON2001_r1 ON2002_r1 ON2003_r1" in out and "ended after 6 s" in out, out
    assert len(g.finished(box.base)) == 15 and "ON2001_r2" in g.finished(box.base)


def test_no_time_left(box):
    rc, out, calls = box("record", OK, MAX="99")
    assert rc == 3 and not calls and "no time left" in out
