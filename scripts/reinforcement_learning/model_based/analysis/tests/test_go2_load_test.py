"""go2_load_test.py on made-up recordings (CPU): the check of a recording, the kinds of falls, both votes, the sentences."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[2])]
import go2_load_test as g  # noqa: E402

T, N = 600, 4


def trace(ramp=False, falls=()):
    """a new command every 200 rows; the robot follows at once; falls = (row, robot)"""
    asked = np.zeros((T, N, 2), np.float32)
    for k in range(3):
        asked[200 * k:200 * (k + 1)] = [(.5, 0), (-.5, 0), (0, .5)][k]
    done = np.zeros((T, N), bool)
    for t, e in falls:
        done[t, e] = True
    given = asked.copy()
    if ramp:
        x = np.zeros((N, 2))
        for t in range(T):
            step = asked[t] - x
            x = x + step * np.minimum(1, .04 / np.maximum(np.linalg.norm(step, axis=-1, keepdims=True), 1e-9))
            given[t] = x
            x[done[t]] = 0
    s = np.zeros((T, N, 45), np.float32)
    s[..., :2], s[..., 7] = given, .5
    z = dict(next_state=s, command=np.concatenate([given, np.zeros((T, N, 1), np.float32)], -1), done=done, terminated=done.copy(), time_out=np.zeros_like(done), action=np.zeros((T, N, 12), np.float32))
    return dict(z, sim_asked_command=asked) if ramp else z


def test_kinds_count_every_fall_once():
    z = trace(falls=[(50, 0), (230, 1), (190, 2), (599, 3)])                            # after a start; 30 rows after a new command; neither; 199 rows after one
    assert g.kinds(z, z["command"][..., :2].astype(float)) == dict(start=1, command=1, rest=2, left=4)
    z = trace(falls=[(190, 0), (230, 0)])                                               # the second one 39 rows after its start, and after a new command: a start
    assert g.kinds(z, z["command"][..., :2].astype(float)) == dict(start=1, command=0, rest=1, left=2)


def test_the_ramp_is_checked_and_measured_against_both_commands():
    z = trace(True, falls=[(250, 0)])
    x = g.numbers(z, True)
    assert x["speed_error"] > .01 and x["speed_error_given"] < 1e-6 and x["falls"] == 1 and x["kinds"]["command"] == 1
    for bad in ("jump", "start"):
        y = {k: v.copy() for k, v in z.items()}
        y["command"][(slice(300, None), 1, 0) if bad == "jump" else (251, 0, 0)] += .2
        with pytest.raises(ValueError):
            g.numbers(y, True)


def folder(tmp, ramp=False, **change):
    r = dict(name="x", walker="RAMP" if ramp else "first_s7601", group="RAMP" if ramp else "first", pair=1, load="R1", seed=7485, robots=N, steps=T, checkpoint="p", sha256="s" * 64)
    d = tmp / "x"
    d.mkdir()
    m = dict(seed=7485, num_envs=N, num_steps=T, step_dt=.02, push_enabled=False, policy_noise=True, friction_shift=None, command_list=None, command_resampling_s=[4.0, 4.0], checkpoint_sha256="s" * 64, git_commit="92ed2211526bfe5e",
             side_load=dict(verified=True, load_kg=1.0, left_m=-.10), **(dict(command_ramp_m_s2=2.0, command_ramp_from_start=True) if ramp else {}))
    np.savez(d / "trace.npz", metadata=json.dumps({**m, **change}), state=np.zeros(3), **trace(ramp, [(250, 0)]))
    (d / "trace.json").write_text(json.dumps(dict(trace_sha256=g.sha(d / "trace.npz"))))
    (d / "result.json").write_text('{"complete": true}')
    (tmp / "list.json").write_text(json.dumps(dict(recordings=[r])))
    return g.main(["summary", "--out", str(tmp), "--name", "x"])


@pytest.mark.parametrize("ramp", [False, True])
def test_a_planned_recording_counts(tmp_path, ramp):
    assert folder(tmp_path, ramp) == 0
    s = json.loads((tmp_path / "x/summary.json").read_text())
    with np.load(tmp_path / "x/trace.npz") as z:
        assert s["falls"] == 1 and "state" not in z.files and ("sim_asked_command" in z.files) == ramp and s["trace_sha256"] == g.sha(tmp_path / "x/trace.npz")


@pytest.mark.parametrize("change", [dict(seed=7486), dict(side_load=None), dict(side_load=dict(verified=True, load_kg=1.0, left_m=.10)), dict(side_load=dict(verified=False, load_kg=1.0, left_m=-.10)), dict(side_load=dict(verified=True, load_kg=2.0, left_m=-.10)),
                                    dict(command_resampling_s=[10.0, 10.0]), dict(friction_shift=dict(factor=.3)), dict(checkpoint_sha256="t" * 64), dict(git_commit="b92aedb"), dict(command_ramp_m_s2=2.0)])
def test_another_recording_does_not_count(tmp_path, change):
    assert folder(tmp_path, **change) == 1 and not (tmp_path / "x/summary.json").exists()


@pytest.mark.parametrize("first, r, word", [([10, 10, 10], 20, "first is safer than the simple ramp"), ([10, 10, 11], 20, "not shown"), ([0, 0, 30], 30, "not shown"), ([40, 40, 40], 20, "the simple ramp is safer"), ([20, 50, 60], 20, "not shown"),
                                            ([5, 5, 5], 19, "not decided"), ([30, 30, 30], 30, "not shown")])
def test_vote_2(first, r, word):
    assert g.ramp_rule(first, r, False)[0] == word and g.ramp_rule(first, r, True)[0] == "not decided"


def reading(tmp, falls, slow=(), late=.3):
    """falls {load: {group: falls of each of its walkers in ONE recording}}"""
    rec = []
    for x, v in g.LOADS.items():
        for s in v["seeds"]:
            for n, (grp, k) in {"START": ("START", 0), "RAMP": ("RAMP", 0), **g.MAIN}.items():
                r = dict(name=f"{n}_{x}_s{s}", walker=n, group=grp, pair=k, load=x, seed=s, sha256=n)
                rec.append(r)
                (tmp / r["name"]).mkdir()
                f, e = falls[x][grp], late if grp == "RAMP" else .2
                (tmp / r["name"] / "summary.json").write_text(json.dumps(dict(r, falls=f, seconds=10240., tracking=.7, speed_ratio=.7 if (n, x) in slow else .9, speed_error=e, speed_error_given=.2, kinds=dict(start=0, command=f, rest=0, left=0))))
    (tmp / "list.json").write_text(json.dumps(dict(recordings=rec)))
    code = g.main(["read", "--out", str(tmp)])
    return (code, "") if code else (json.loads((tmp / "load.json").read_text())["readings"], (tmp / "load.txt").read_text())


GOOD = dict(START=60, RAMP=30, h24=40, first=10)


def test_both_loads(tmp_path):
    R, t = reading(tmp_path, dict(R1=GOOD, L2=GOOD))
    assert R["sentence"] == ("Practice in the model refitted with 10.7 robot minutes gave at most half the falls of practice in H24 alone, also with two loads that were not in these minutes (simulator, 3 of 3 models); "
                             "and at most half the falls of START with slow commands.") and t.count("READING |") == 4 and "GUARD MISSED" not in t


def test_one_load_and_no_ramp(tmp_path):
    R, t = reading(tmp_path, dict(R1=dict(GOOD, RAMP=12), L2=dict(GOOD, first=30)))
    assert "with 1 kg on the right, a load that was not in these minutes" in R["sentence"] and "slow commands" not in R["sentence"] and R["sentence"].endswith("Beside it, with 2 kg on the left: not shown.")


def test_the_ramp_wins_late(tmp_path):
    R, _ = reading(tmp_path, dict(R1=dict(GOOD, RAMP=5, first=20), L2=dict(GOOD, RAMP=5, first=20)), late=.26)
    assert R["R1"]["first_ramp"]["result"] == "the simple ramp is safer and follows the asked command clearly later" and "slow commands" not in R["sentence"]


def test_a_missed_guard_counts_only_under_its_load(tmp_path):
    R, t = reading(tmp_path, dict(R1=GOOD, L2=GOOD), slow=[("first_s7602", "R1")])
    assert R["R1"]["first_h24"]["result"] == R["R1"]["first_ramp"]["result"] == "not decided" and R["L2"]["first_h24"]["result"] == "safer" and "GUARD MISSED: first_s7602" in t and "2 kg on the left" in R["sentence"]


def test_nothing_is_read_before_all_are_there(tmp_path):
    reading(tmp_path, dict(R1=GOOD, L2=GOOD))
    (tmp_path / "load.json").unlink()
    (tmp_path / "RAMP_L2_s7488/summary.json").unlink()
    assert g.main(["read", "--out", str(tmp_path)]) == 1 and not (tmp_path / "load.json").exists()


def test_react(tmp_path, monkeypatch):
    monkeypatch.setattr(g.E, "reached", lambda p: {"0": 0., "0.5": .4 if "s8472" in p.name else .6, "1": .8, "changes": 10 if "s8472" in p.name else 30})
    z = {k: v for k, v in trace(falls=[(50, 0), (230, 1)]).items()}
    for floor, head, seeds in ((g.E.SLIP, "", (8472, 8473)), (g.E.NORMAL, "floor_", (8474, 8475))):
        for d, who in (("start", ["START"]), *((f"day{k}", [f"{x}_s{7600 + k}" for x in ("h24", "first")]) for k in (1, 2, 3))):
            f = tmp_path / f"tests/{head}{d}"
            rec = [dict(name=f"{n}_{floor}_s{s}", walker=n, floor=floor) for n in who for s in seeds]
            for r in rec:
                (f / r["name"]).mkdir(parents=True)
                (f / r["name"] / "summary.json").write_text("{}")
                np.savez(f / r["name"] / "trace.npz", **z)
            (f / "list.json").write_text(json.dumps(dict(recordings=rec)))
    assert g.main(["react", "--main", str(tmp_path), "--out", str(tmp_path / "o")]) == 0
    w = json.loads((tmp_path / "o/react.json").read_text())["walkers"]
    assert len(w) == 14 and w["first_s7602 x0.30"] == dict(start=2, command=2, rest=0, left=4, way_0=0., **{"way_0.5": .55, "way_1": .8}, changes=40)
