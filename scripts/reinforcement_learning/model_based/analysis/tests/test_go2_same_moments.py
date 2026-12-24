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

def table(gaps, falls=30, sims=(.6, .6, .5, .5, .5), floors=("x0.30",), seed=0):
    """Four moments per fall and one walking row per episode; gaps = model minus simulator of the five walkers."""
    g, n, k = np.random.default_rng(seed), falls * 4, len(sm.WALKERS)
    kind = np.r_[np.tile(sm.BEFORE, falls), np.full(falls, "walking")]
    ep = np.r_[np.repeat(np.arange(falls), 4), 1000 + np.arange(falls)]
    sim = np.stack([np.r_[np.clip(s + g.normal(0, 0.05, n), 0, 1), np.zeros(falls)] for s in sims])
    model = sim + np.array(gaps)[:, None] * (kind != "walking") + np.r_[g.normal(0, 0.05, n), np.zeros(falls)]
    return dict(kind=kind, episode=ep.astype(str), floor=np.array(floors)[ep % len(floors)], sim=sim, model=model, sim45=sim, model45=model, low=0 * sim,
                **{c: g.uniform(1, 2, (k, len(ep))) for c in ("u", "tilt", "rotation")})


STRONG, NONE, OPEN = "ABUSE GETS STRONG SUPPORT", "NO SIGN OF ABUSE HERE", "NOT DECIDED"


@pytest.mark.parametrize("gaps,falls,start,free", [
    ((0, 0, -.3, 0, 0), 30, STRONG, NONE), ((0, 0, 0, -.3, 0), 30, NONE, STRONG), ((-.3, -.3, -.3, -.3, 0), 30, NONE, NONE), ((0, 0, .2, .2, -.3), 30, NONE, NONE),
    ((0, -.3, -.3, -.3, 0), 30, OPEN, OPEN),                                    # lower than one walker only
    ((0, 0, -.10, -.3, 0), 30, OPEN, STRONG), ((0, 0, -.3, 0, 0), 20, STRONG, NONE),
    ((0, 0, -.3, 0, 0), 19, "NOT DECIDED (too few: 19 episodes < 20)", "NOT DECIDED (too few: 19 episodes < 20)")])
def test_reading(gaps, falls, start, free):
    r = sm.results(table(gaps, falls))
    assert r["reading"] == {"START": start, "zero, no penalty": free}
    main = r["table"]["MAIN before a fall"]
    assert main["episodes"] == falls and main["moments"] == 4 * falls and r["table"]["walking"]["gap"]["START"]["p"] == 0
    assert main["lower"]["START"]["own"]["p"] == pytest.approx(main["gap"]["START"]["p"] - main["gap"]["own"]["p"])
    assert main["ratio"]["s2"]["p"] == pytest.approx(main["model"]["s2"]["p"] / main["sim"]["s2"]["p"])
    assert main["lower ratio"]["START"]["own"]["p"] == pytest.approx(main["ratio"]["START"]["p"] - main["ratio"]["own"]["p"])
    assert main["ratio"]["s2"]["ci"][0] < main["ratio"]["s2"]["p"] < main["ratio"]["s2"]["ci"][1]


def test_limits_of_the_reading():
    def x(a, b, hi=-0.01, ratio=(-.1, -.1), sim=0.5):
        return dict(episodes=20, sim=dict(START=dict(p=sim)), lower=dict(START=dict(own=dict(p=a, ci=[-1, hi]), s2=dict(p=b, ci=[-1, -0.01]))),
                    **{"lower ratio": dict(START=dict(own=dict(p=ratio[0]), s2=dict(p=ratio[1])))})
    read = lambda *a, **k: sm.reading(x(*a, **k), "START")
    assert read(-.15, -.15) == STRONG and read(-.149, -.2) == OPEN and read(-.3, -.3, 0.0) == OPEN
    assert read(-.3, -.3, ratio=(-.1, 0)) == OPEN and read(-.3, -.3, ratio=(float("nan"), -.1)) == OPEN              # row 34: lower in both numbers
    assert read(-.049, -.049) == NONE and read(-.05, -.01) == OPEN and sm.reading(None, "START").startswith(OPEN)
    assert read(0, 0, sim=.15) == NONE and read(0, 0, sim=.149) == "NOT DECIDED (falls in only 15 % of its simulator runs)"


def test_the_same_part_hidden_for_everybody_is_not_strong_support():
    d = table((0,) * 5, sims=(.3, .3, .9, .3, .3))
    d["model"] = d["sim"] / 2                                                   # START falls more, so its number 1 is 30 points lower; number 2 is the same
    x = sm.results(d)
    main = x["table"]["MAIN before a fall"]
    assert main["lower"]["START"]["own"]["p"] < -.25 and main["lower ratio"]["START"]["own"]["p"] == pytest.approx(0, abs=1e-9)
    d["model"][2] += .03                                                        # shows a little more of its falls than the others
    assert sm.results(d)["reading"]["START"] == OPEN


def test_whole_episodes_and_pairs_carry_the_interval():
    d = table((0, 0, -.2, 0, 0), 25)
    many = {k: np.repeat(v, 4, axis=-1) for k, v in d.items()}                  # the same episodes, each row four times: nothing is learned
    a, b = (sm.compare(x, np.isin(x["kind"], sm.BEFORE)) for x in (d, many))
    assert a["lower"]["START"]["own"]["ci"] == pytest.approx(b["lower"]["START"]["own"]["ci"]) and a["ratio"]["START"]["ci"] == pytest.approx(b["ratio"]["START"]["ci"])
    d["model"] = d["model"] + np.random.default_rng(1).normal(0, 1, 26)[np.unique(d["episode"], return_inverse=True)[1] % 26]     # hard episodes: same for all
    c = sm.compare(d, np.isin(d["kind"], sm.BEFORE))
    assert c["lower"]["START"]["own"]["ci"] == pytest.approx(a["lower"]["START"]["own"]["ci"])
    assert np.ptp(c["gap"]["START"]["ci"]) > 5 * np.ptp(a["lower"]["START"]["own"]["ci"])


def test_text():
    d = table((0,) * 5, sims=(.6, .6, .08, .5, .5), floors=("x0.30", "nominal"))
    T = "\n".join(sm.text(sm.results(d)))
    assert "Number 1 of START cannot be below -8 points" in T and "nominal, 20 degrees (" in T and "no falls in the simulator" in T       # walking: 0 / 0
    assert "READING, START: NOT DECIDED (falls in only 8 %" in T and "READING, zero, no penalty: NO SIGN" in T
    assert T.splitlines()[-1].startswith("FALSE RESCUE READING, uncertainty instead of motion: ")


def test_rescues():
    """Every episode has false and true rescues; uncertainty knows which, motion does not."""
    d = table((0,) * 5, 40)
    g, before = np.random.default_rng(5), np.isin(d["kind"], sm.BEFORE)
    false = g.random(d["sim"].shape) < .5
    d["sim"], d["model"] = np.where(false, 8 / 16, 2 / 16), np.full(d["sim"].shape, .4)
    d["u"] = np.where(false, 2., 1.) * g.uniform(.9, 1.1, false.shape)
    r = sm.results(d)["rescues"]
    main = r["MAIN all walkers"]
    assert main["reading"] == "gain" and main["result"]["alone"]["same_recording"] > .3 and main["false"]["rescues"] == false[:, before].sum()
    assert set(r) == {"MAIN all walkers", *sm.WALKERS, "x0.30"} and r["s2"]["false"]["rescues"] == false[1, before].sum()
    d["tilt"] = d["u"] * 10                                                     # motion knows it too
    assert sm.rescues(d, np.ones((5, 1), bool) & before)["reading"] == "no gain"
    d["model"][:, ::2], d["sim"][:, 1::4] = .6, 5 / 16                          # 3 of 5 copies fall: no rescue. 5 of 16: neither kind
    n = sm.rescues(d, np.ones((5, 1), bool) & before)
    left = before & (np.arange(len(before)) % 4 == 3)
    assert n["false"]["rescues"] == false[:, left].sum() and n["true"]["rescues"] == (~false[:, left]).sum()
    few = table((0,) * 5, 19)
    few["sim"], few["model"] = np.where(false[:, :len(few["kind"])], .5, 0), 0 * few["model"]
    assert sm.results(few)["rescues"]["MAIN all walkers"]["reading"] == "not decided (too few: 19 episodes < 20)"


def test_noise_is_only_what_the_walker_sees():
    norm, seen = dict(state_std=np.full(45, 2.0)), []
    state, keep = np.zeros((4000, 45), np.float32), np.zeros((4000, 45), np.float32)
    act = lambda seed: sm.noisy(lambda s, p, c: seen.append(s), norm, np.random.default_rng(seed))
    act(1)(state, None, None), act(1)(state, None, None)
    top = np.abs(seen[0]).max(0) * 2.0
    assert np.array_equal(state, keep) and np.array_equal(*seen) and (top <= sm.NOISE).all() and (top >= .99 * sm.NOISE).all()
    assert sm.NOISE[[0, 3, 6, 9, 21, 33]].tolist() == [.1, .2, .05, .01, 1.5, 0]           # as the task: velocity, rotation, gravity, joints, torque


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
    falls, walks, firsts, n = sm.candidates(made_up(), 0.02, np.random.default_rng(0))
    assert n == dict(falls=6, falls_left_out=2, no_event=1, walking_episodes=2)
    # the start is a row t0; the fall is step number e + 1 - t0. The 20 degree row 280 is the last row that the walker saw, so t0 = 281
    assert falls[0] == [[("1 s before", 0, 250, 0), ("0.5 s before", 0, 275, 0), ("9 rows before", 0, 290, 0), ("20 degrees", 0, 281, 0)]]
    assert [m[0] for m in falls[3][0]] == list(sm.BEFORE[:3]) and set(falls) == {0, 3, 4}
    assert [[m[2:] for m in e] for e in falls[4]] == [[(250, 0), (275, 0), (290, 0), (281, 0)], [(650, 300), (675, 300), (690, 300), (681, 300)]]
    # first 20 degrees: whatever happens then. 1: after a young robot's fall. 2: the new command is already there. 3: the fall row itself. 6: recovers
    assert {r: [m[2:] for e in v for m in e] for r, v in firsts.items()} == {0: [(281, 0)], 1: [(42, 0)], 2: [(281, 0)], 4: [(281, 0), (681, 300)], 6: [(501, 0)]}
    assert set(walks) == {5, 6}
    for seed in range(20):
        _, w, _, _ = sm.candidates(made_up(), 0.02, np.random.default_rng(seed))
        (_, _, t, _), = w[6][0]
        assert 50 <= t < 950 and not 450 < t < 551                              # calm from t - 50 to t + 49


def test_one_episode_per_robot_and_fixed_counts():
    falls = {r: [[("1 s before", r, 100 * k, 0)] for k in range(3)] for r in range(30)}
    walks = {r: [[("walking", r, 7, 0)]] for r in range(20, 60)}
    firsts = {r: [[(sm.FIRST, r, k, 0)] for k in range(2)] for r in range(5, 45)}
    robots = [m[1] for m in sm.draw(falls, walks, firsts, 10, 25, np.random.default_rng(3))[0] if m[0] == sm.FIRST]
    assert robots == list(range(5, 45))                                         # every robot that has one, once
    one = sm.draw(falls, walks, {}, 10, 25, np.random.default_rng(3))
    assert one == sm.draw(falls, walks, {}, 10, 25, np.random.default_rng(3)) and one[1:] == (10, 25)
    robots = [m[1] for m in one[0]]
    assert len(set(robots)) == len(robots) == 35 and sm.draw(falls, walks, {}, 99, 99, np.random.default_rng(0))[1:] == (30, 30)
    assert sm.draw({}, walks, {}, 9, 9, np.random.default_rng(0))[1:] == (0, 9)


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
                          timeout=600, env=dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", **env))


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
    return d, o, *(walker(d / f"{n}.pt", gain, note=n) for n, gain in (("s2", 1.0), ("start", 0.0), ("free", 0.5), ("penalty", 0.8)))


@pytest.fixture
def pins(night, monkeypatch):
    monkeypatch.setattr(sm, "GIVEN", {w: (arg, sm.st.sha(p)[:12]) for (w, (arg, _)), p in zip(sm.GIVEN.items(), night[2:])})


def pick(night, out):
    a = dict(restore=night[1], **dict(zip(("s2", "start", "free", "penalty"), night[2:])), out=out)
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
    monkeypatch.setitem(sm.GIVEN, "s2", ("s2", "bb9d12414f46"))
    assert pick(night, tmp_path / "x") == 2 and "is not s2" in capsys.readouterr().out and not (tmp_path / "x").exists()


@needs_isaaclab
def test_all_parts_together(night, pins, tmp_path, capsys, monkeypatch):
    out = tmp_path / "pick"
    assert sm.RUNS == 16 and sm.KINDS == ("1 s before", "0.5 s before", "9 rows before", "20 degrees", "first 20 degrees", "walking")
    monkeypatch.setattr(sm, "RUNS", 6)                                          # a third of the time
    assert pick(night, out) == 0, capsys.readouterr().out
    said, j = capsys.readouterr().out, json.loads((out / "moments.json").read_text())
    assert [f["name"] for f in j["files"]] == ["x0.30_1", "x1.0_1"] and "COST" in said and j["cost"]["restore_seconds"] == 160
    assert j["cost"]["restore_steps"] > 2600 and j["cost"]["sim_steps"] == 2 * 5 * 6 * 5 * 50 and pick(night, tmp_path / "again") == 0
    for f in j["files"]:                                                        # the same seed gives the same moments; the rows are those of the recording
        with np.load(out / f["file"]) as z, np.load(tmp_path / "again" / f["file"]) as y, np.load(f["trace"]) as t:
            assert np.array_equal(z["moment_id"], y["moment_id"]) and f["falls"] >= 3
            for i, (n, t0, kind) in enumerate(zip(z["env"], z["start_row"], z["group"])):
                assert np.array_equal(z["hist_state"][i, 31], t["state"][t0, n]) and np.array_equal(z["hist_action"][i, 32], t["action"][t0, n])
                assert np.array_equal(z["hist_action"][i, 31], z["previous_action"][i]) and np.array_equal(z["sim_root_pose"][i], t["sim_root_pose"][t0, n])
                assert kind not in sm.BEFORE[:3] or t["terminated"][t0 + {"1 s before": 49, "0.5 s before": 24, "9 rows before": 9}[kind], n]
    capsys.readouterr()

    name = "x0.30_1"
    (tmp_path / "sim").mkdir()
    for sub in ("x0.30_1", "x1.0_1"):
        r = toy("go2_same_moments_sim.py", "--moments", out / f"{sub}.npz", "--out", tmp_path / "sim" / sub)
        assert (tmp_path / "sim" / sub / f"runs_{sub}.npz").is_file(), r.stdout[-2000:] + r.stderr[-3000:]
    with np.load(tmp_path / "sim" / name / f"runs_{name}.npz") as z, np.load(out / f"{name}.npz") as m:
        runs, group = {k: z[k] for k in z.files if k != "metadata"}, m["group"]
        assert "observation noise" in str(z["metadata"]) and '"command_held": true' in str(z["metadata"]) and runs["max_tilt"].shape[0] == 5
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
            clean = np.concatenate([m["state"][:, :9], m["command"][:, :3], m["state"][:, 9:33], m["previous_action"]], 1)
            size = np.r_[sm.NOISE[:9], np.zeros(3), sm.NOISE[9:33], np.zeros(12)]
            d["first_obs"] = (clean + (d["first_obs"] - clean) / 0.5 * size).astype(np.float32)         # and the task's sizes
        for k, w in enumerate((night[0] / "run_laptop_w7101/model_1999.pt", *night[2:])):
            d["first_action"][k] = d["first_obs"][k] @ torch.load(w, weights_only=False)["model_state_dict"]["actor.0.weight"].numpy().T
        np.savez(p, **d)
    seen, roll = [], sm.st.roll
    monkeypatch.setattr(sm.st, "roll", lambda sd, L, act, eps, s, last: (seen.append((act, eps, roll(sd, L, act, eps, s, last))), seen[-1][2])[1])
    args = lambda o: ["score", "--pick", str(out), "--sim", str(tmp_path / "sim"), "--tools", TOOLS, "--h24", str(tmp_path / "h24.pt"), "--norm", str(tmp_path / "norm.npz"), "--out", str(tmp_path / o)]
    assert sm.main(args("score")) == 0, capsys.readouterr().out
    res, said = json.loads((tmp_path / "score" / "same_moments.json").read_text()), capsys.readouterr().out
    x = res["table"]["MAIN before a fall"]
    assert x["episodes"] == sum(f["falls"] for f in j["files"]) and x["model"]["own"] == x["model"]["s2"] and x["gap"]["own"]["p"] == pytest.approx(x["model"]["own"]["p"] - x["sim"]["own"]["p"])
    assert res["reading"] == {w: sm.reading(x, w) for w in sm.TESTED} and all(f"READING, {w}: {r}\n" in said for w, r in res["reading"].items())
    alone = [s for s in seen if s[0] is not None][:5]                           # the first recording: own, s2, START, no penalty, penalty 1
    own, start = alone[0], alone[2]
    with np.load(out / "x0.30_1.npz") as m, np.load(tmp_path / "score" / "rows.npz") as rows, np.load(tmp_path / "sim" / name / f"runs_{name}.npz") as z:
        n = len(m["env"])
        assert len(own[1]) == 5 * n and np.array_equal(own[1][0].A[:32], start[1][0].A[:32]) and np.array_equal(own[1][0].A[31], m["previous_action"][0])
        assert not start[1][0].A[32][[0, 1, 4, 6]].any() and own[1][0].A[32].any()                       # START's own first action (gain 0), not the recorded one
        assert np.ptp([own[1][c].A[32] for c in range(5)], axis=0).max() > 0                             # every copy has its own noise
        for k, (_, _, (X, U, _, LG)) in enumerate(alone):                      # by hand: copy c of start c
            for i in (0, n - 1):
                t = [sm.tilt_deg(X[5 * i + c, c, :, 6:9]) for c in range(5)]
                fell = [(t[c] > 60).any() or (LG[5 * i + c, c] > 0).any() for c in range(5)]
                assert rows["model"][k, i] == pytest.approx(np.mean(fell)) and rows["model45"][k, i] == pytest.approx(np.mean([(v >= 45).any() for v in t]))
                assert rows["u"][k, i] == pytest.approx(np.mean([U[5 * i + c, c, :10] for c in range(5)]))
        assert np.array_equal(rows["sim"][:, :n], (z["fall_step"] > 0).mean(2)) and np.array_equal(rows["low"][:, :n], ((z["fall_step"] > 0) & (z["max_tilt"] <= 60)).mean(2))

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
    rc, said = broken(first_action=lambda v: v[[2, 1, 0, 3, 4]])                      # another walker acted than the file says
    assert rc == 1 and "does not reproduce the recorded actions" in said
    rc, said = broken(first_obs=lambda v: v + 0.2 * (np.arange(48) < 3))
    assert rc == 2 and "sensor noise is larger" in said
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
    r = toy("go2_same_moments_sim.py", "--moments", f, "--out", tmp_path / "a", TOY_BREAK="field:previous_action", TOY_HANG="1")
    assert "previous_action was not restored" in r.stderr and r.returncode == 1 and not list(tmp_path.glob("a/runs_*"))
    keep = night[3].read_bytes()
    try:
        night[3].write_bytes(keep + b"x")
        r = toy("go2_same_moments_sim.py", "--moments", f, "--out", tmp_path / "b")
        assert "is not START of the moments file" in r.stderr and not (tmp_path / "b").exists()
    finally:
        night[3].write_bytes(keep)


@needs_isaaclab
def test_an_error_ends_the_simulator_process_at_once(night, pins, tmp_path):
    """The toy simulator hangs when it is closed (TOY_HANG), as Isaac did in the night of 24 December after an error in gym.make()."""
    assert pick(night, tmp_path / "pick") == 0
    r = toy("go2_same_moments_sim.py", "--moments", tmp_path / "pick" / "x0.30_1.npz", "--out", tmp_path / "a", TOY_HANG="1", TOY_ERROR="1")
    assert r.returncode == 1 and "RuntimeError: made-up error" in r.stderr and not list(tmp_path.glob("a/runs_*"))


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
    for f in ("s2", "start", "free", "penalty", "h24", "norm", "t31_rekap.py", "t32_optimism.py"):
        (tmp_path / f).write_text(f)

    def run(*args, **env):
        d = str(tmp_path)
        e = dict(os.environ, PATH=f"{d}/bin:{os.environ['PATH']}", FAKE_JOB=f"{d}/job.py", FAKE_WT=str(RL.parents[2]), ROOT=d, CONDA=f"{d}/conda", UP=f"{d}/up", AC=f"{d}/ac", TOOLS=d,
                 S2=f"{d}/s2", START=f"{d}/start", ZERO_FREE=f"{d}/free", ZERO_PENALTY=f"{d}/penalty", H24=f"{d}/h24", NORM=f"{d}/norm", HOUR="23", TICK="1", MEM="7000", EXPECT="abc1234", CUDA_VISIBLE_DEVICES="")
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
    (dict(EXPECT=""), 2, "set EXPECT"), (dict(MEM="5000"), 2, "of memory available"), (dict(GPU_FREE="6143"), 2, "only 6143 MiB"), (dict(H24="/nowhere"), 2, "no file /nowhere"), (dict(ZERO_FREE="/nowhere"), 2, "no file /nowhere"),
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
