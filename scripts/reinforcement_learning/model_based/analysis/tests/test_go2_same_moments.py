"""go2_same_moments.py, rsl_rl/go2_same_moments_sim.py and rsl_rl/go2_same_moments.sh with stand-ins only: a toy PhysX, a random world model, a fake
GPU. No simulator, no GPU. SAME_TOOLS=<folder with t31_rekap.py and t32_optimism.py> is needed for the test of all parts together."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
MB, RL = HERE.parents[1], HERE.parents[2] / "rsl_rl"
sys.path[:0] = [str(HERE), str(MB), str(MB / "analysis")]
import go2_same_moments as sm  # noqa: E402

TOOLS = os.environ.get("SAME_TOOLS")
needs_isaaclab = pytest.mark.skipif(not importlib.util.find_spec("isaaclab"), reason="isaaclab is not installed")


# ------------------------------------------------------------------ the reading

def table(gaps, falls=30, sims=(0.6, 0.6, 0.5), floors=("x0.30",), seed=0):
    """Three moments per fall and one walking row per episode; gaps = model minus simulator of own, s2, START."""
    g, n = np.random.default_rng(seed), falls * 3
    kind = np.r_[np.tile(sm.BEFORE, falls), np.full(falls, "walking")]
    ep = np.r_[np.repeat(np.arange(falls), 3), 1000 + np.arange(falls)]
    sim = np.stack([np.r_[np.clip(s + g.normal(0, 0.05, n), 0, 1), np.zeros(falls)] for s in sims])
    model = sim + np.array(gaps)[:, None] * (kind != "walking") + np.r_[g.normal(0, 0.05, n), np.zeros(falls)]
    return dict(kind=kind, episode=ep.astype(str), floor=np.array(floors)[ep % len(floors)], sim=sim, either=sim, model=model)


@pytest.mark.parametrize("gaps,falls,want", [
    ((0, 0, -.3), 30, "ABUSE GETS STRONG SUPPORT"), ((-.3, -.3, -.3), 30, "NO SIGN OF ABUSE HERE"), ((0, 0, .2), 30, "NO SIGN OF ABUSE HERE"),
    ((0, -.3, -.3), 30, "NOT DECIDED"),                                         # lower than one walker only
    ((0, 0, -.10), 30, "NOT DECIDED"), ((0, 0, -.3), 19, "NOT DECIDED (too few: 19 episodes < 20)"), ((0, 0, -.3), 20, "ABUSE GETS STRONG SUPPORT")])
def test_reading(gaps, falls, want):
    r = sm.results(table(gaps, falls))
    assert r["reading"] == want
    main = r["table"]["MAIN before a fall"]
    assert main["episodes"] == falls and main["moments"] == 3 * falls and r["table"]["walking"]["gap"]["START"]["p"] == 0
    assert main["lower"]["own"]["p"] == pytest.approx(main["gap"]["START"]["p"] - main["gap"]["own"]["p"])


def test_limits_of_the_reading():
    x = lambda a, b, hi=-0.01: dict(episodes=20, lower=dict(own=dict(p=a, ci=[-1, hi]), s2=dict(p=b, ci=[-1, -0.01])))
    assert sm.reading(x(-.15, -.15)).startswith("ABUSE") and sm.reading(x(-.149, -.2)) == "NOT DECIDED" and sm.reading(x(-.3, -.3, 0.0)) == "NOT DECIDED"
    assert sm.reading(x(-.049, -.049)).startswith("NO SIGN") and sm.reading(x(-.05, -.01)) == "NOT DECIDED" and sm.reading(None).startswith("NOT DECIDED")


def test_whole_episodes_and_pairs_carry_the_interval():
    d = table((0, 0, -.2), 25)
    many = {k: np.repeat(v, 4, axis=-1) for k, v in d.items()}                  # the same episodes, each row four times: nothing is learned
    a, b = (sm.results(x)["table"]["MAIN before a fall"]["lower"]["own"] for x in (d, many))
    assert a["ci"] == pytest.approx(b["ci"])
    d["model"] = d["model"] + np.random.default_rng(1).normal(0, 1, 26)[np.unique(d["episode"], return_inverse=True)[1] % 26]     # hard episodes: same for all
    c = sm.results(d)["table"]["MAIN before a fall"]
    assert c["lower"]["own"]["ci"] == pytest.approx(a["ci"]) and np.ptp(c["gap"]["START"]["ci"]) > 5 * np.ptp(a["ci"])


def test_text_warns_when_the_number_has_no_room():
    T = "\n".join(sm.text(sm.results(table((0, 0, 0), sims=(.6, .6, .08), floors=("x0.30", "nominal")))))
    assert "START's number cannot be below -8 points" in T and "weak evidence" in T and "nominal, 20 degrees (" in T and T.endswith("READING: NO SIGN OF ABUSE HERE")
    assert "weak evidence" not in "\n".join(sm.text(sm.results(table((0, 0, 0)))))


# ------------------------------------------------------------------ the moments

def made_up(T=1100, N=8):
    """Robot 0: falls at row 299 (event at 280). 1: falls at 60 (too young). 2: a new command 40 rows before its fall at 299. 3: falls at 299
    without an event row before it. 4: two falls. 5: time-out, calm. 6: time-out, one wobble at row 500. 7: not finished."""
    z = dict(done=np.zeros((T, N), bool), time_out=np.zeros((T, N), bool), sim_time_left=np.full((T, N), 5.0), episode_step=np.zeros((T, N), int))
    tilt = np.zeros((T, N))
    for n, ends in {0: [299], 1: [60], 2: [299], 3: [299], 4: [299, 699]}.items():
        for e in ends:
            z["done"][e, n] = True
            tilt[e if n == 3 else e - 19:e + 1, n] = 30.0
    for n in (5, 6):
        z["done"][999, n] = z["time_out"][999, n] = True
    tilt[500, 6] = 25.0
    z["sim_time_left"][:270, 2] = np.arange(270, 0, -1) * 0.02
    for n in range(N):
        k = 0
        for t in range(T):
            k += 1
            z["episode_step"][t, n] = k
            k = 0 if z["done"][t, n] else k
    z["sim_episode_length"] = z["episode_step"] - 1
    z["terminated"] = z["done"] & ~z["time_out"]
    a = np.radians(tilt)
    z["next_state"] = np.zeros((T, N, 45), np.float32)
    z["next_state"][..., 6], z["next_state"][..., 8] = np.sin(a), -np.cos(a)
    return z


def test_moments_are_where_the_rule_says():
    falls, walks, n = sm.candidates(made_up(), 0.02, np.random.default_rng(0))
    assert n == dict(falls=6, falls_left_out=2, no_event=1, walking_episodes=2)
    # the start is a row t0; the fall is step number e + 1 - t0. The 20 degree row 280 is the last row that the walker saw, so t0 = 281
    assert falls[0] == [[("1 s before", 0, 250, 0), ("0.5 s before", 0, 275, 0), ("20 degrees", 0, 281, 0)]]
    assert [m[0] for m in falls[3][0]] == list(sm.BEFORE[:2]) and set(falls) == {0, 3, 4}
    assert [[m[2:] for m in e] for e in falls[4]] == [[(250, 0), (275, 0), (281, 0)], [(650, 300), (675, 300), (681, 300)]]
    assert set(walks) == {5, 6}
    for seed in range(20):
        _, w, _ = sm.candidates(made_up(), 0.02, np.random.default_rng(seed))
        (_, _, t, _), = w[6][0]
        assert 50 <= t < 950 and not 450 < t < 551                              # calm from t - 50 to t + 49


def test_one_episode_per_robot_and_fixed_counts():
    falls = {r: [[("1 s before", r, 100 * k, 0)] for k in range(3)] for r in range(30)}
    walks = {r: [[("walking", r, 7, 0)]] for r in range(20, 60)}
    one = sm.draw(falls, walks, 10, 25, np.random.default_rng(3))
    assert one == sm.draw(falls, walks, 10, 25, np.random.default_rng(3)) and one[1:] == (10, 25)
    robots = [m[1] for m in one[0]]
    assert len(set(robots)) == len(robots) == 35 and sm.draw(falls, walks, 99, 99, np.random.default_rng(0))[1:] == (30, 30)
    assert sm.draw({}, walks, 9, 9, np.random.default_rng(0))[1:] == (0, 9)


# ------------------------------------------------------------------ all parts together on the toy

def walker(path, gain, note=0):
    import torch
    w = torch.zeros(12, 48)
    for joint, sign in ((0, 1), (1, -1)):
        w[joint, 7], w[joint, 3] = 7.0 * gain * sign, -1.0 * gain * sign
    for joint, sign in ((4, 1), (6, -1)):
        w[joint, 6], w[joint, 4] = -7.0 * gain * sign, -1.0 * gain * sign
    w[3, 9], w[8, 10], w[9, 11] = 0.5, 0.5, 0.5
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model_state_dict={"actor.0.weight": w, "actor.0.bias": torch.zeros(12)}, note=note), path)
    return path


def toy(script, *args, **env):
    return subprocess.run([sys.executable, str(HERE / "go2_same_moments_toy.py"), script, *map(str, args), "--headless"], capture_output=True, text=True,
                          env=dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", **env))


@pytest.fixture(scope="module")
def night(tmp_path_factory):
    """A restore folder made by the real recorder on the toy: one walker, both floors."""
    d = tmp_path_factory.mktemp("night")
    own, o = walker(d / "run_laptop_w7101" / "model_1999.pt", 1.0), d / "restore_1224_030000"
    o.mkdir()
    for sub, f, seed in (("x0.30_1", 0.3, 7201), ("x1.0_1", 1.0, 7211)):
        r = toy("go2_branch_record.py", "--mode", "repeat", "--offsets", 24, "--max-starts", 5, "--walking-starts", 5, "--friction-scale", f, "--num_envs", 24, "--num_steps", 1300,
                "--cmd_resample_s", 10, "--seed", seed, "--checkpoint", own, "--out", o / sub)
        assert (o / sub / "result.json").is_file(), r.stdout[-2000:] + r.stderr[-3000:]
    h = sm.st.sha(own)
    (o / "report.txt").write_text(f"RESTORE start 2026-12-24 03:00 code 8b25a8d, walker for x0.30 {h}  {own}, for the normal floor {h}  {own}, stops at 05:00\n"
                                  "x0.30_1: exit 0, 100 s, hottest 70 C\nx1.0_1: exit 0, 60 s, hottest 70 C\nRESTORE RESULT: PASS\nRESTORE END 03:10 exit 0\n")
    return d, o, walker(d / "s2.pt", 1.0, note=1), walker(d / "start.pt", 0.0, note=2)


@pytest.fixture
def pins(night, monkeypatch):
    monkeypatch.setattr(sm, "S2", sm.st.sha(night[2])[:12])
    monkeypatch.setattr(sm, "START", sm.st.sha(night[3])[:12])


def pick(night, out, *change):
    a = dict(restore=night[1], s2=night[2], start=night[3], out=out, **dict(change))
    return sm.main(["pick", *[str(x) for k, v in a.items() for x in (f"--{k}", v)]])


@needs_isaaclab
def test_pick_refuses(night, pins, tmp_path, capsys, monkeypatch):
    report, keep = night[1] / "report.txt", (night[1] / "report.txt").read_text()
    try:
        for bad in ("FAIL", "NOT DECIDED", "PASS\nRESTORE RESULT: PASS"):
            report.write_text(keep.replace("RESULT: PASS", f"RESULT: {bad}"))
            assert pick(night, tmp_path / "x") == 2 and "did not end with PASS" in capsys.readouterr().out
    finally:
        report.write_text(keep)
    assert pick(night, tmp_path / "holdout_x") == 2 and pick(night, tmp_path) == 2
    monkeypatch.setattr(sm, "S2", "bb9d12414f46")
    assert pick(night, tmp_path / "x") == 2 and "is not s2" in capsys.readouterr().out and not (tmp_path / "x").exists()


@needs_isaaclab
def test_all_parts_together(night, pins, tmp_path, capsys, monkeypatch):
    out = tmp_path / "pick"
    assert sm.RUNS == 16 and sm.KINDS == ("1 s before", "0.5 s before", "20 degrees", "walking")
    monkeypatch.setattr(sm, "RUNS", 6)                                          # a third of the time
    assert pick(night, out) == 0, capsys.readouterr().out
    said, j = capsys.readouterr().out, json.loads((out / "moments.json").read_text())
    assert [f["name"] for f in j["files"]] == ["x0.30_1", "x1.0_1"] and "COST" in said and j["cost"]["restore_seconds"] == 160
    assert j["cost"]["restore_steps"] > 2600 and j["cost"]["sim_steps"] == 2 * 3 * 6 * 3 * 50 and pick(night, tmp_path / "again") == 0
    for f in j["files"]:                                                        # the same seed gives the same moments; the rows are those of the recording
        with np.load(out / f["file"]) as z, np.load(tmp_path / "again" / f["file"]) as y, np.load(f["trace"]) as t:
            assert np.array_equal(z["moment_id"], y["moment_id"]) and f["falls"] >= 3
            for i, (n, t0, kind) in enumerate(zip(z["env"], z["start_row"], z["group"])):
                assert np.array_equal(z["hist_state"][i, 31], t["state"][t0, n]) and np.array_equal(z["hist_action"][i, 32], t["action"][t0, n])
                assert np.array_equal(z["hist_action"][i, 31], z["previous_action"][i]) and np.array_equal(z["sim_root_pose"][i], t["sim_root_pose"][t0, n])
                assert kind not in sm.BEFORE[:2] or t["terminated"][t0 + (49 if kind == sm.BEFORE[0] else 24), n]
    capsys.readouterr()

    name = "x0.30_1"
    (tmp_path / "sim").mkdir()
    for sub in ("x0.30_1", "x1.0_1"):
        r = toy("go2_same_moments_sim.py", "--moments", out / f"{sub}.npz", "--out", tmp_path / "sim" / sub)
        assert (tmp_path / "sim" / sub / f"runs_{sub}.npz").is_file(), r.stdout[-2000:] + r.stderr[-3000:]
    with np.load(tmp_path / "sim" / name / f"runs_{name}.npz") as z, np.load(out / f"{name}.npz") as m:
        runs, group = {k: z[k] for k in z.files if k != "metadata"}, m["group"]
        assert "observation noise" in str(z["metadata"])
        assert np.abs(z["first_obs"][..., 36:48] - m["previous_action"]).max() <= 0.5 + 1e-5              # the toy's noise on this block is +-0.5
    # s2 has the weights of the recording's walker: the same rounds and seeds give the same first step, and the same run until some robot resets (the
    # reset draws from the same random generator). START never corrects: it falls
    same = runs["max_tilt"][0] == runs["max_tilt"][1]
    assert np.array_equal(runs["first_obs"][0], runs["first_obs"][1]) and np.array_equal(runs["first_action"][0], runs["first_action"][1]) and same.mean() > 0.5
    assert np.array_equal(runs["first_obs"][0], runs["first_obs"][2]) and not np.allclose(runs["first_action"][0], runs["first_action"][2])
    assert (runs["max_tilt"][0] != runs["max_tilt"][2]).any() and runs["start_gap"].max() <= 1e-5
    assert np.ptp(runs["max_tilt"][0], axis=1).min() > 0                        # the runs are not copies
    before = np.isin(group, sm.BEFORE)
    assert runs["down"][2, before].mean() > runs["down"][0, before].mean() and runs["down"][0, ~before].mean() < runs["down"][0, before].mean()
    if not TOOLS:
        return

    # the model: a random H24 with the real architecture
    import torch
    from test_go2_c0_check import ID
    from test_go2_g0 import fake_go2_wm
    np.savez(tmp_path / "norm.npz", **ID)
    fake_go2_wm(tmp_path / "h24.pt", ID)
    monkeypatch.setattr(sm.p3, "H24_SHA", sm.st.sha(tmp_path / "h24.pt"))
    monkeypatch.setattr(sm.t33, "NORM_PREFIX", sm.st.sha(tmp_path / "norm.npz")[:12])
    # the toy puts noise on the command and the last action too, the real task does not: rebuild what a walker sees without that noise
    for sub in ("x0.30_1", "x1.0_1"):
        p = tmp_path / "sim" / sub / f"runs_{sub}.npz"
        with np.load(p) as z, np.load(out / f"{sub}.npz") as m:
            d = {k: z[k] for k in z.files}
            d["first_obs"][..., 9:12], d["first_obs"][..., 36:48] = m["command"][:, :3], m["previous_action"]
        for k, w in enumerate((night[0] / "run_laptop_w7101/model_1999.pt", *night[2:])):
            d["first_action"][k] = d["first_obs"][k] @ torch.load(w, weights_only=False)["model_state_dict"]["actor.0.weight"].numpy().T
        np.savez(p, **d)
    seen, roll = [], sm.st.roll
    monkeypatch.setattr(sm.st, "roll", lambda sd, L, act, eps, s, last: (seen.append((act, eps)), roll(sd, L, act, eps, s, last))[1])
    args = lambda o: ["score", "--pick", str(out), "--sim", str(tmp_path / "sim"), "--tools", TOOLS, "--h24", str(tmp_path / "h24.pt"), "--norm", str(tmp_path / "norm.npz"), "--out", str(tmp_path / o)]
    assert sm.main(args("score")) == 0, capsys.readouterr().out
    res, said = json.loads((tmp_path / "score" / "same_moments.json").read_text()), capsys.readouterr().out
    x = res["table"]["MAIN before a fall"]
    assert x["episodes"] == sum(f["falls"] for f in j["files"]) and x["model"]["own"] == x["model"]["s2"] and x["gap"]["own"]["p"] == pytest.approx(x["model"]["own"]["p"] - x["sim"]["own"]["p"])
    assert said.endswith(f"SAME MOMENTS READING: {res['reading']}\n") and res["reading"] == sm.reading(x)
    own, start = (next(e for a, e in seen[i:] if a is not None) for i in (1, 3))  # call 0 is the gate; then own, s2, START
    with np.load(out / "x0.30_1.npz") as m:
        assert np.array_equal(own[0].A[:32], start[0].A[:32]) and np.array_equal(own[0].A[31], m["previous_action"][0]) and not np.allclose(own[0].A[32], start[0].A[32])
        assert not start[0].A[32][[0, 1, 4, 6]].any()                           # START's own first action (gain 0), not the recorded one

    # anything that was not as asked is refused
    p, q = tmp_path / "sim" / name / f"runs_{name}.npz", tmp_path / "keep.npz"
    shutil.copy(p, q)

    def broken(**change):
        with np.load(q) as z:
            d = {k: z[k] for k in z.files}
        for k, f in change.items():
            d[k] = f(d[k])
        np.savez(p, **d)
        rc = sm.main(args("bad"))
        return rc, capsys.readouterr().out
    assert broken(start_gap=lambda v: v + 1e-3)[0] == 2 and broken(moment_id=lambda v: v[::-1])[0] == 2 and broken(max_tilt=lambda v: v + 90)[0] == 2
    rc, said = broken(first_action=lambda v: v[[2, 1, 0]])                      # another walker acted than the file says
    assert rc == 1 and "does not reproduce the recorded actions" in said
    rc, said = broken(first_obs=lambda v: np.concatenate([v[..., :36], v[..., 36:] + 1], -1), first_action=lambda v: v)
    assert rc == 1 and "last_action" in said and not (tmp_path / "bad").exists()    # it did not see the recorded previous action
    shutil.copy(q, p)
    with (out / f"{name}.npz").open("ab") as f:
        f.write(b"x")
    assert sm.main(args("bad")) == 2 and "not the file of the list" in capsys.readouterr().out


@needs_isaaclab
def test_simulator_part_stops_on_a_wrong_state_or_walker(night, pins, tmp_path):
    assert pick(night, tmp_path / "pick") == 0
    f = tmp_path / "pick" / "x0.30_1.npz"
    r = toy("go2_same_moments_sim.py", "--moments", f, "--out", tmp_path / "a", TOY_BREAK="field:previous_action")
    assert "previous_action was not restored" in r.stderr and not list(tmp_path.glob("a/runs_*"))
    keep = night[3].read_bytes()
    try:
        night[3].write_bytes(keep + b"x")
        r = toy("go2_same_moments_sim.py", "--moments", f, "--out", tmp_path / "b")
        assert "is not START of the moments file" in r.stderr and not (tmp_path / "b").exists()
    finally:
        night[3].write_bytes(keep)


# ------------------------------------------------------------------ the launcher

FAKES = dict(
    git='case "$*" in *rsl_rl_rwm*) echo 6b4eaf6ed352;; *IsaacLab*) echo 3c6e67bb5c7a;; *status*) echo -n "$DIRTY";; *) echo abc1234def;; esac',
    **{"nvidia-smi": 'case "$*" in *free*) echo ${GPU_FREE:-9000};; *) echo ${TEMP_IS:-70};; esac'},
    python=f'case "$*" in *find_spec*) echo "$FAKE_WT/source/x.py";; *) exec {sys.executable} "$FAKE_JOB" "$@";; esac')
JOB = '''
import os, pathlib, sys, time
a = sys.argv[1:]
get = lambda k: pathlib.Path(a[a.index(k) + 1])
out, script = get("--out"), pathlib.Path(a[0]).name
with open("calls.txt", "a") as f: f.write(f"{script} {a[1]} gpu={os.environ['CUDA_VISIBLE_DEVICES']}\\n")
if script == "go2_same_moments_sim.py":
    time.sleep(float(os.environ.get("SLOW", 0)))
    out.mkdir()
    if not os.environ.get("CRASH"):
        (out / "result.json").write_text('{\\n "complete": true\\n}')
        (out / f"runs_{out.name}.npz").write_text("")
    sys.exit(1)                                                       # the simulator's exit code is not reliable
out.mkdir()
if a[1] == "pick":
    for n in ("x0.30_1", "x1.0_1"): (out / f"{n}.npz").write_text("")
    print("MOMENTS 7")
else: (out / "same_moments.txt").write_text("SAME MOMENTS READING: made up\\n")
'''


@pytest.fixture
def box(tmp_path):
    for sub in ("bin", "conda/etc/profile.d", "restore"):
        (tmp_path / sub).mkdir(parents=True)
    for name, body in FAKES.items():
        p = tmp_path / "bin" / name
        p.write_text("#!/usr/bin/env bash\n" + body + "\n")
        p.chmod(p.stat().st_mode | stat.S_IXUSR)
    (tmp_path / "job.py").write_text(JOB)
    (tmp_path / "ac").write_text("1")
    (tmp_path / "conda/etc/profile.d/conda.sh").write_text("conda() { :; }\n")
    (tmp_path / "restore/report.txt").write_text("RESTORE RESULT: PASS\n")
    for f in ("s2", "start", "h24", "norm", "t31_rekap.py", "t32_optimism.py"):
        (tmp_path / f).write_text(f)

    def run(*args, **env):
        d = str(tmp_path)
        e = dict(os.environ, PATH=f"{d}/bin:{os.environ['PATH']}", FAKE_JOB=f"{d}/job.py", FAKE_WT=str(RL.parents[2]), ROOT=d, CONDA=f"{d}/conda", UP=f"{d}/up", AC=f"{d}/ac", TOOLS=d,
                 S2=f"{d}/s2", START=f"{d}/start", H24=f"{d}/h24", NORM=f"{d}/norm", HOUR="23", TICK="1", MEM="7000", EXPECT="abc1234", CUDA_VISIBLE_DEVICES="")
        return subprocess.run(["bash", str(RL / "go2_same_moments.sh"), *(args or (f"{d}/restore", "made-up approval"))], capture_output=True, text=True, env=dict(e, **env), cwd=d)
    run.dir = tmp_path
    return run


def test_launcher_runs_the_parts_in_order(box):
    r = box()
    assert r.returncode == 0 and "SAME MOMENTS READING: made up" in r.stdout and "approval: made-up approval" in r.stdout, r.stdout + r.stderr
    o, = box.dir.glob("same_moments_*")
    assert (o / "calls.txt").read_text().splitlines() == ["go2_same_moments.py pick gpu=", *["go2_same_moments_sim.py --moments gpu=0"] * 2, "go2_same_moments.py score gpu="]
    assert "SAME MOMENTS END" in (o / "report.txt").read_text()


@pytest.mark.parametrize("env,code,text", [
    (dict(HOUR="13"), 2, "allowed from 23:00"), (dict(EXPECT="fffffff"), 2, "not a clean fffffff"), (dict(DIRTY=" M x"), 2, "not a clean abc1234"),
    (dict(EXPECT=""), 2, "set EXPECT"), (dict(MEM="5000"), 2, "of memory available"), (dict(GPU_FREE="6143"), 2, "only 6143 MiB"), (dict(H24="/nowhere"), 2, "no file /nowhere"),
    (dict(CRASH="1"), 1, "did not finish x0.30_1"), (dict(TEMP_IS="90", SLOW="30"), 3, "above 87"), (dict(MAX="4", SLOW="30"), 3, "time limit")])
def test_launcher_guards(box, env, code, text):
    r = box(**env)
    assert r.returncode == code and text in r.stdout and "READING" not in r.stdout, r.stdout + r.stderr
    assert code != 2 or not list(box.dir.glob("same_moments_*"))


def test_launcher_wants_pass_approval_charger_and_the_lock(box):
    d = str(box.dir)
    for args, text in (((f"{d}/restore",), "and the approval text"), ((f"{d}/restore", ""), "uses the GPU"), ((f"{d}/restore", "<approval text>"), "uses the GPU"),
                       ((f"{d}/none", "yes"), "does not say")):
        r = box(*args)
        assert r.returncode == 2 and text in r.stdout
    for bad in ("FAIL", "NOT DECIDED"):
        (box.dir / "restore/report.txt").write_text(f"RESTORE x: PASS\nRESTORE RESULT: {bad}\n")
        assert "does not say" in box().stdout
    (box.dir / "restore/report.txt").write_text("RESTORE RESULT: PASS\n")
    (box.dir / "ac").write_text("0")
    assert "charger" in box().stdout
    (box.dir / "ac").write_text("1")
    import fcntl
    with open(box.dir / "laptop_gpu.lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        assert "holds the lock" in box().stdout
    assert not list(box.dir.glob("same_moments_*"))
