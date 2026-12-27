"""go2_practice.py: the reading, the checks of fits and trainings, the speed error and the second reading. CPU, made-up data; the trainings are the real
trainer with 16 robots and 3 updates."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
pytest.importorskip("rsl_rl.modules")
torch = pytest.importorskip("torch")
from test_go2_zero import DRIVER, MB, data  # noqa: E402, F401
import go2_practice as p  # noqa: E402


def table(one, two, slow=(1.0, 1.0)):
    row = lambda falls, error: dict(falls=falls, seconds=1000.0, error=error, tracking=.92, speed_ratio=.9)
    w = {"START": {"x0.30": row(57, .1), "x1.0": row(2, .08)}}
    for s, a, b in zip(p.FIT_SEEDS, one, two):
        w[f"e1_s{s}"] = {"x0.30": row(a, .1), "x1.0": row(0, .08)}
        w[f"e1t20_s{s}"] = {"x0.30": row(b, .1 * slow[0]), "x1.0": row(0, .08 * slow[1])}
    return w


@pytest.mark.parametrize("one,two,slow,want", [
    ((20, 20, 20), (10, 10, 10), (1.1, 1.1), p.SAFER), ((20, 20, 20), (10, 10, 11), (1, 1), p.OPEN), ((20, 20, 20), (0, 0, 20), (1, 1), p.OPEN),
    ((20, 20, 20), (1, 1, 1), (1.11, 1), p.MISSED), ((20, 20, 20), (1, 1, 1), (1, 1.11), p.MISSED), ((20, 20, 20), (20, 25, 0), (1, 1), p.NO_HELP),
    ((20, 20, 20), (20, 25, 0), (1.2, 1), p.NO_HELP), ((20, 20, 20), (20, 19, 19), (1, 1), p.OPEN), ((7, 6, 6), (0, 0, 0), (1.2, 1), p.OPEN),
    ((7, 6, 6), (9, 9, 9), (1, 1), p.OPEN), ((7, 7, 6), (0, 0, 0), (1, 1), p.SAFER)])
def test_reading(one, two, slow, want):
    assert p.reading(table(one, two, slow))[0] == want


@pytest.mark.parametrize("walker,floor,key,met,miss", [
    ("e1t20_s7602", "x1.0", "falls", 6, 7),                                      # START 2 falls: at most 1.25 x 2 + 4 = 6.5
    *((w, f, k, met, miss) for w in ("e1_s7601", "e1t20_s7603") for f in ("x0.30", "x1.0") for k, met, miss in (("speed_ratio", .80, .799), ("tracking", .89, .8899)))])
def test_each_guard_stops_safer(walker, floor, key, met, miss):
    w = table((20,) * 3, (1,) * 3)
    w[walker][floor][key] = met
    assert p.reading(w) == (p.SAFER, p.reading(w)[1]) and "all guards are met" in p.reading(w)[1]
    w[walker][floor][key] = miss
    result, why = p.reading(w)
    assert result == p.MISSED and sum(x.startswith(f"GUARD MISSED: {walker}") for x in why) == 1


def test_normal_floor_falls_of_arm_1_do_not_vote():
    w = table((20,) * 3, (1,) * 3)
    w["e1_s7601"]["x1.0"]["falls"] = 50
    assert p.reading(w)[0] == p.SAFER


def test_a_missing_pair_floor_or_start_is_not_decided():
    full = table((20,) * 3, (0,) * 3)
    no_floor = {k: dict(v) for k, v in full.items()}
    del no_floor["e1_s7603"]["x1.0"]
    for w in (no_floor, *({k: v for k, v in full.items() if x not in k} for x in ("7602", "START"))):
        assert p.reading(w)[0] == p.OPEN


def test_five_numbers(capsys):
    p.five(table((20,) * 3, (4,) * 3), {"e1_s7601": {"counts": {}, "0.5 s before": dict(model=dict(p=.06))}, "e1t20_s7601": dict(error="no recording")})
    said = capsys.readouterr().out.splitlines()
    assert [x[0] for x in said[1:]] == list("12345") and "e1_s7601 6 %." in said[1] and "START 57.00" in said[2] and "e1t20_s7603 4.00" in said[2]
    assert "START 2, 0.900, 0.9200" in said[3] and "not measured" in said[4] and "not measured" in said[5]


def test_swings_against_a_hand_count():
    T, N = 400, 6
    c, x = np.zeros((T, N, 3)), np.zeros((T, N, 45))
    deg = np.zeros((T, N))
    z = dict(command=c, next_state=x, done=np.zeros((T, N), bool), terminated=np.zeros((T, N), bool), time_out=np.zeros((T, N), bool), episode_step=np.tile(np.arange(1, T + 1)[:, None], (1, N)))
    c[100:, 0, 0] = 1.2                                                         # a hard change, 30 degrees 75 rows long, the 31 comes one row too late; two near-falls
    deg[110:174, 0], deg[175, 0] = 30, 31
    c[100:, 1, 0] = 1.1                                                         # too small a change
    c[100:, 2, 1] = -1.3                                                        # falls 20 rows later at 50 degrees; the new command after the reset does not count
    deg[119:121, 2] = 50
    z["done"][120, 2] = z["terminated"][120, 2] = True
    c[121:, 2, 1] = 1.3
    c[100:, 3, 0] = 1.5                                                         # a time-out in the window: left out
    z["done"][130, 3] = z["time_out"][130, 3] = True
    c[390:, 4, 0] = 1.5                                                         # the end of the recording: left out
    z["done"][30, 5] = z["terminated"][30, 5] = True                            # a fall in the first second
    x[..., 8], x[..., 6] = -np.cos(np.radians(deg)), np.sin(np.radians(deg))
    r = p.swings(z)
    assert sorted(np.round(r["peak"], 3)) == [30, 50] and (r["hard_falls"], r["near"], r["starts"], r["first_second"]) == (1, 2, 9, 1)
    T = p.second({"e1_s7601": {"x0.30": [r]}, "e1t20_s7601": {"x0.30": [dict(r, peak=[10.0])]}})
    assert "e1t20 minus e1, x0.30: 7601 -30.00 deg" in T[-2] and "no pair" in T[-1] and "| 40.00 | 2 | 50.00 | 2 | 1 / 9" in T[1]


def test_speed_is_that_of_the_t34_tests():
    from episode_stats import EpisodeStats
    g = np.random.default_rng(0)
    z = dict(command=g.uniform(-1, 1, (40, 3, 3)), next_state=g.normal(0, 1, (40, 3, 45)), done=g.random((40, 3)) < .1)
    s = EpisodeStats(3, .02, 20.0)
    for c, x, d in zip(z["command"], z["next_state"], z["done"]):
        s.step(c, x, d, ~d)
    s.finish()
    n = np.array([e["counted_steps"] for e in s.episodes])
    want = [np.nansum([e[k] * m for e, m in zip(s.episodes, n)]) / n.sum() for k in ("mean_err_xy", "mean_track")]
    assert p.speed(z) == pytest.approx(want)


def fits(d, seed=7602):
    for arm in ("e1",):
        f = d / f"{arm}_s{seed}"
        (f / "stop").mkdir(parents=True)
        (f / "wm.pt").write_text(arm)
        (f / "stop/wm_stop.pt").write_text(arm + " stop")
        (f / "stop/reload_ok").touch()
        (f / "wm.pt.pilot.json").write_text(json.dumps(dict(seed=seed, iterations=300, init_sha256=p.H24_SHA + "0" * 52)))
        (f / "stop/option1.json").write_text(json.dumps(dict(wm_sha256=p.sha256(f / "wm.pt"), model_sha256=p.sha256(f / "stop/wm_stop.pt"))))
    (d / "table.txt").write_text(f"seed {seed}: 2 arm(s) matched (e1, e5): one trainer version\n")
    return d


def test_fit_checks(tmp_path):
    d = fits(tmp_path / "a")
    f = d / "e1_s7602"
    assert p.fit([d], "e1", 7602)["model_sha256"] == p.sha256(f / "stop/wm_stop.pt")

    def bad(path, text, why):
        old = path.read_text() if path.exists() else None
        path.write_text(text) if text is not None else path.unlink()
        with pytest.raises(ValueError, match=why):
            p.fit([d], "e1", 7602)
        path.write_text(old)
    bad(f / "wm.pt", "changed", "another model")
    bad(f / "stop/wm_stop.pt", "changed", "another model")
    bad(f / "stop/reload_ok", None, "no stop/reload_ok")
    bad(d / "table.txt", None, "no record that e1")
    bad(d / "table.txt", "seed 7602: 1 arm(s) matched (e5): x\n", "no record that e1")
    bad(f / "wm.pt.pilot.json", json.dumps(dict(seed=1, iterations=300, init_sha256=p.H24_SHA)), "not 300 updates")
    with pytest.raises(ValueError, match="2 folders"):
        p.fit([d, fits(tmp_path / "b")], "e1", 7602)


def test_plan(tmp_path, monkeypatch, capsys):
    import go2_zero_eval
    monkeypatch.setattr(go2_zero_eval, "check_inputs", lambda *x: print("INPUTS OK"))
    monkeypatch.setattr(p, "KNOWN", {})
    for f, text in (("start.pt", "start"), ("h24.pt", "h24"), ("manifest.json", json.dumps(dict(startup_reset_share=p.SHARE)))):
        (tmp_path / f).write_text(text)
    a = lambda *f: ["plan", "--start", f"{tmp_path}/start.pt", "--h24", f"{tmp_path}/h24.pt", "--t16-data", str(tmp_path), "--start-data", "x", "--asset", "x", "--pose-ref", "x",
                    "--fits", *map(str, f)]
    one, two = fits(tmp_path / "one", 7601), fits(tmp_path / "two", 7602)
    assert p.main(a(one, two)) == 1 and "is not START" in capsys.readouterr().err
    monkeypatch.setattr(p, "START_SHA", p.sha256(tmp_path / "start.pt")[:12])
    assert p.main(a(one, two)) == 0
    j = json.loads(capsys.readouterr().out)
    assert [(t["name"], t["ppo_seed"]) for t in j["trainings"]] == [("e1_s7601", 7614), ("e1t20_s7601", 7614), ("e1t20_s7602", 7615), ("e1_s7602", 7615)]
    assert list(j["left_out"]) == ["7603"] and len({t["run"] for t in j["trainings"]}) == 4
    three = fits(tmp_path / "three", 7603)                                      # 7601, 7602 and 7603 lie in three runs
    assert p.main(a(one, two, three)) == 0
    j = json.loads(capsys.readouterr().out)
    assert len(j["trainings"]) == 6 and j["left_out"] == {} and [Path(t["model"]).parts[-4] for t in j["trainings"]] == ["one"] * 2 + ["two"] * 2 + ["three"] * 2
    fits(one, 7603)
    (one / "e1_s7603/stop/reload_ok").unlink()
    assert p.main(a(one, two)) == 0 and "reload_ok" in json.loads(capsys.readouterr().out)["left_out"]["7603"]
    assert p.main(a(tmp_path / "none")) == 1


def test_adopt_takes_the_same_e1_and_e5_from_a_finished_test(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(p, "RECORDINGS", (("x0.30", 7421), ("x1.0", 7425)))
    old, pol = tmp_path / "old", tmp_path / "policy.pt"
    pol.write_text("walker")
    same = dict(start="s", start_sha256="h", h24_sha256="k", updates=300, startup_share=p.SHARE, recordings=[list(x) for x in p.RECORDINGS])
    T = lambda arms: [dict(name=f"{arm}_s{s}", arm=arm, fit_seed=s, run=10 * s + k, model_sha256=f"{arm}{s}") for s in p.FIT_SEEDS for arm, k in arms.items()]
    for d in ("trained", *(f"tests/{w}_{f}_seed{s}" for w in ("START", *(f"e1_s{x}" for x in p.FIT_SEEDS), *(f"e5_s{x}" for x in p.FIT_SEEDS)) for f, s in p.RECORDINGS)):
        (old / d).mkdir(parents=True)
        (old / d / "summary.json").write_text("{}") if d != "trained" else None
    for n in (f"{arm}_s{x}" for arm in ("e1", "e5") for x in p.FIT_SEEDS):
        (old / f"trained/{n}.json").write_text(json.dumps(dict(policy=str(pol), policy_sha256=p.sha256(pol))))
    (old / "list.json").write_text(json.dumps(dict(same, trainings=T(dict(e1=1, e5=2)))))

    def go(n, **change):
        out = tmp_path / n
        out.mkdir()
        (out / "list.json").write_text(json.dumps(dict(dict(same, trainings=T(p.ARMS)), **change)))
        return out, p.main(["adopt", "--out", str(out), "--source", str(old)]), capsys.readouterr().err
    assert go("unread")[1] == 1                                                 # practice test 2 has no reading yet
    (old / "practice.json").write_text(json.dumps(dict(walkers={"START": {}})))
    out, rc, err = go("good")
    assert rc == 0, err
    assert sorted(f.name for f in (out / "trained").iterdir()) == [f"{arm}_s{x}.json" for arm in ("e1", "e5") for x in p.FIT_SEEDS]
    assert len(list((out / "tests").iterdir())) == 14 and (out / "tests/START_x1.0_seed7425/summary.json").is_file() and (out / "tests/e5_s7601_x0.30_seed7421").exists()
    other = [dict(t, model_sha256="x") if t["name"] == "e1_s7602" else t for t in T(p.ARMS)]
    assert "same e1 trainings" in go("model", trainings=other)[2] and "another start" in go("start", start_sha256="x")[2]
    (old / "tests/e1_s7603_x0.30_seed7421/summary.json").unlink()
    assert "lacks a recording" in go("recording")[2]


def train(folder, data, wm, run, seed, start=None, extra=()):
    (folder / "driver.py").write_text(DRIVER.replace('"7", "go2_flat", "--seed", "1000"', f'"{run}", "go2_flat", "--seed", "{seed}"').replace('"0.4"', repr(repr(p.SHARE))))
    more = ["--init-policy-checkpoint", str(start), *extra] if start else []
    return subprocess.run([sys.executable, str(folder / "driver.py"), str(MB), str(data / "e16.npz"), str(wm), str(data / "t16/start_data"), str(data / "t16/reset_states.npz"), "40",
                           "--record-imagination", *more], cwd=folder, capture_output=True, text=True, env=dict(os.environ, WANDB_MODE="disabled", CUDA_VISIBLE_DEVICES=""))


def test_trainings_are_checked_and_the_pair_differs_only_in_the_tilt_limit(data, tmp_path, monkeypatch, capsys):
    first, out = tmp_path / "first", tmp_path / "out"
    first.mkdir(), out.mkdir()
    r = train(first, data, data / "wm.pt", 1, 5)
    start = next(first.glob("logs/offline/go2_flat/*_1/policy_2.pt"), None)
    assert start, r.stderr[-3000:]
    wm = data / "wm.pt"
    T = [dict(name=f"{arm}_s7601", arm=arm, fit_seed=7601, ppo_seed=7614, run=76010 + k, model=str(wm), model_sha256=p.sha256(wm), **({"tilt_limit": p.LIMIT[arm]} if arm in p.LIMIT else {})) for arm, k in p.ARMS.items()]
    (out / "list.json").write_text(json.dumps(dict(start=str(start), start_sha256=p.sha256(start), trainings=T, recordings=p.RECORDINGS, left_out={})))
    monkeypatch.setattr(p, "UPDATES", 3), monkeypatch.setattr(p, "SHARE_TOL", 1.0)
    real = p.load
    monkeypatch.setattr(p, "load", lambda f: dict(real(f), git=dict(dirty=False)) if Path(f).name == "run_args.json" else real(f))      # this tree may hold open edits
    go = lambda t, *extra: (out / f"train_{t['name']}.log").write_text((lambda r: r.stdout + r.stderr)(train(out, data, t["model"], t["run"], 7614, start, extra)))
    check = lambda t: p.main(["trained", "--out", str(out), "--name", t["name"]])
    go(T[0])                                                                    # without START's optimizer
    assert check(T[0]) == 1 and "saved optimizer" in capsys.readouterr().err and not (out / "trained").exists()
    for f in out.glob("logs/offline/go2_flat/*"):
        f.rename(tmp_path / f"old_{f.name}")
    go(T[1], "--init-policy-optimizer")                                         # the careful arm without its limit
    assert check(T[1]) == 1 and "not the planned training" in capsys.readouterr().err
    next(out.glob("logs/offline/go2_flat/*")).rename(tmp_path / "old_no_limit")
    for t in T:
        go(t, "--init-policy-optimizer", *(["--imagined-tilt-limit", "20"] if "tilt_limit" in t else []))
    capsys.readouterr()
    codes = [check(t) for t in T]
    said = capsys.readouterr()
    assert codes == [0, 0], said.err + (out / "train_e1_s7601.log").read_text()[-2000:]
    got = json.loads((out / "trained/e1_s7601.json").read_text())
    assert Path(got["policy"]).name == "policy_4.pt" and got["policy_sha256"] in said.out and "history starts" in said.out and "reset starts" in said.out
    assert sum(v[2] for v in got["imagined"]["all"].values()) == pytest.approx(3 * 16 * 40 * .02)
    log = [json.loads(x) for x in (Path(json.loads((out / "trained/e1t20_s7601.json").read_text())["run_dir"]) / "imagination_log.jsonl").read_text().splitlines()]
    add = lambda c: sum(x[f"{k}_{c}"] for x in log for k in ("history", "reset"))
    assert add("tilt45") > 0 and add("tilt45") == add("tilt45_falls")           # with the limit nobody goes on after 45 degrees
    (out / "trained/e5_s7601.json").write_text(json.dumps(dict(got, name="e5_s7601", arm="e5")))
    assert p.main(["tests", "--out", str(out)]) == 0, capsys.readouterr().err
    r = json.loads((out / "tests/list.json").read_text())["recordings"]
    assert len(r) == 32 == len({x["name"] for x in r}) and {x["use"] for x in r} == {"test"}
    for w in ("START", "e1_s7601", "e1t20_s7601", "e5_s7601"):                      # the same eight seeds for every walker
        assert [(x["floor"], x["seed"]) for x in r if x["walker"] == w] == list(p.RECORDINGS)
    assert r[0]["versions"][0]["checkpoint"] == str(start) and [s for f, s in p.RECORDINGS if f == "x1.0"] == [7425, 7426, 7427, 7428]
    f = Path(got["run_dir"]) / "run_args.json"
    f.write_text(json.dumps(dict(json.loads(f.read_text()), seed=1)))
    assert p.main(["tests", "--out", str(out)]) == 1 and "also differ in ['seed']" in capsys.readouterr().err
    Path(got["policy"]).write_bytes(b"x")
    assert p.main(["tests", "--out", str(out)]) == 1 and "changed since its training" in capsys.readouterr().err


# ---------------------------------------------------------------------------------------------------- second reading
from test_go2_same_moments import TOOLS, needs_isaaclab, toy, walker  # noqa: E402


@needs_isaaclab
@pytest.mark.skipif(not TOOLS, reason="SAME_TOOLS (folder of t31_rekap.py) is not set")
def test_own_falls_is_the_model_half_of_the_known_test(data, tmp_path, monkeypatch, capsys):
    import go2_same_moments as sm
    w, out = walker(tmp_path / "w.pt", .6), tmp_path / "out"
    (out / "trained").mkdir(parents=True), (out / "tests").mkdir()
    monkeypatch.setattr(p, "RECORDINGS", (("x0.30", 7361), ("x0.30", 7362), ("x1.0", 7365)))
    for s in (7361, 7362):
        r = toy("go2_branch_record.py", "--mode", "level", "--friction-scale", .3, "--num_envs", 24, "--num_steps", 700, "--cmd_resample_s", 10, "--seed", s, "--checkpoint", w,
                "--out", out / f"tests/e1_s7601_x0.30_seed{s}")
        f = out / f"tests/e1_s7601_x0.30_seed{s}/trace.npz"
        assert f.is_file(), r.stdout[-1500:] + r.stderr[-2500:]
        with np.load(f) as z:                                                   # the toy's noise -> the task's noise, as in test_go2_start_own_falls.py
            d = {k: z[k] for k in z.files}
        clean = np.concatenate([d["state"][..., :9], d["command"][..., :3], d["state"][..., 9:33], d["previous_action"]], -1)
        size = np.r_[sm.NOISE[:9], np.zeros(3), sm.NOISE[9:33], np.zeros(12)]
        d["policy_observation"] = (clean + (d["policy_observation"] - clean) / 0.5 * size).astype(np.float32)
        act = d["policy_observation"] @ torch.load(w, weights_only=False)["model_state_dict"]["actor.0.weight"].numpy().T
        d["action"], d["previous_action"] = act, np.where((d["episode_step"] == 1)[..., None], d["previous_action"], np.roll(act, 1, 0))
        d["policy_observation"][..., 36:48] = d["previous_action"]
        d["action"] = d["policy_observation"] @ torch.load(w, weights_only=False)["model_state_dict"]["actor.0.weight"].numpy().T
        np.savez(f, **d)
        (out / f"tests/e1_s7601_x0.30_seed{s}/summary.json").write_text("{}")
    for n in ("e1_s7601", "e1t20_s7601"):                                      # arm 2 has no recording: said, and the other one still read
        (out / f"trained/{n}.json").write_text(json.dumps(dict(policy=str(w), policy_sha256=p.sha256(w), model=str(data / "wm.pt"))))
    (out / "practice.json").write_text(json.dumps(dict(walkers={})))
    assert p.main(["own", "--out", str(out), "--norm", str(data / "t16/go2_norm.npz"), "--tools", TOOLS]) == 0
    r = json.loads((out / "own_falls.json").read_text())
    assert r["e1_s7601"]["counts"]["used"] == r["e1_s7601"]["0.5 s before"]["moments"] > 5, capsys.readouterr().out
    assert 0 <= r["e1_s7601"]["0.5 s before"]["model"]["p"] <= 1 and "no recording" in r["e1t20_s7601"]["error"]
