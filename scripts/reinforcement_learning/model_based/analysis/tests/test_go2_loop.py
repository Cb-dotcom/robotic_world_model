"""go2_loop.py on made-up falls (CPU): the reading's words, the guard, the normal floor, the gate."""
import json
from pathlib import Path
import sys

import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[2])]
import go2_loop as g  # noqa: E402


def made(tmp, falls, floor=None, slow=(), without=(), name="loop"):
    """falls {arm: [pair 1, 2, 3] hard falls in one recording}; floor the same on the normal floor; slow = walkers that miss the guard; without = blocks that are not recorded"""
    floor = floor or {}
    W = {"START": ("START", 0, 60, 2), **{f"A{k}": ("A", k, 40, 2) for k in range(1, 7)}}
    W.update({f"{x}_{k}": (x, k, falls[x][k - 1], floor.get(x, [2, 2, 2])[k - 1]) for x in falls for k in (1, 2, 3)})
    for n, (x, k, hard, usual) in W.items():
        one = dict(START="start", A="a", first="first", before=f"main{k}", random=f"main{k}", spread=f"spread{k}")[x]
        for b in (one, dict(START="floor_start", A="floor_a", first="floor_first", spread="floor_spread").get(x, "floor_main")):
            if b in without:
                continue
            d = tmp / "tests" / b
            d.mkdir(parents=True, exist_ok=True)
            rec = json.loads((d / "list.json").read_text())["recordings"] if (d / "list.json").exists() else []
            for kind, fl, s in g.BLOCKS[b]:
                r = f"{n}_{kind}_{fl}_s{s}"
                rec.append(dict(name=r, walker=n))
                (d / r).mkdir()
                (d / r / "summary.json").write_text(json.dumps(dict(walker=n, group=x, pair=k, kind=kind, floor=fl, seed=s, falls=hard if kind == "hard" else usual, seconds=10240., tracking=.7, speed_ratio=.7 if n in slow else .9,
                                                                    speed_error=.3, changes=800, fall_within_1500ms=.1)))
            (d / "list.json").write_text(json.dumps(dict(recordings=rec)))
    (tmp / "models.json").write_text(json.dumps(dict(cost={str(s): dict(random=dict(falls=41, robot_minutes=10.7), spread=dict(falls=60, robot_minutes=10.7)) for s in g.FITS})))
    (tmp / "ramp.json").write_text(json.dumps(dict(walkers={"START": {"hard x0.30": dict(falls=314)}, "START with ramp": {"hard x0.30": dict(falls=50)}})))
    code = g.main(["read", "--out", str(tmp), "--files", str(tmp), "--ramp", str(tmp / "ramp.json"), "--name", name])
    return (code, None) if code else (json.loads((tmp / f"{name}.json").read_text())["readings"], (tmp / f"{name}.txt").read_text())


ALL = dict(before=[20] * 3, random=[5] * 3, spread=[5] * 3, first=[9] * 3)


def test_words(tmp_path):
    R, t = made(tmp_path, dict(before=[20, 20, 20], random=[5, 6, 7], spread=[5, 5, 25], first=[9, 9, 9]), dict(before=[2, 2, 2], random=[2, 2, 5]))
    assert R["random"]["result"] == "safer" and R["spread"]["result"] == "not shown"
    assert R["sentences"] == {"random": g.WORDS["random"] + "."} and t.count("SENTENCE |") == 1 and t.count("READING |") == 2 and "NOT COMPLETE" not in t
    assert not any(R["more_on_the_normal_floor"].values())                     # two recordings each: 18 falls, the limit is 1.25 x 12 + 3 = 18
    assert "OTHER SEEDS (the exam's), hard x0.30, falls for each recording: START with the ramp 25.0, START itself 157.0" in t


def test_normal_floor(tmp_path):
    R, t = made(tmp_path, ALL, dict(random=[4, 4, 4]))
    assert R["more_on_the_normal_floor"] == dict(random=True, spread=False, first=False) and "SENTENCE | " + g.WORDS["random"] + ", and more often on the normal floor." in t


@pytest.mark.parametrize("before, slow", [([3, 3, 3], ()), ([20] * 3, ("random_2",)), ([20] * 3, ("before_1",))])
def test_not_decided(tmp_path, before, slow):
    R, _ = made(tmp_path, dict(before=before, random=[1] * 3, spread=[1] * 3, first=[1] * 3), slow=slow)
    assert R["random"]["result"] == "not decided" and "random" not in R["sentences"]


LATER = ("spread1", "spread2", "spread3", "floor_start", "floor_main", "floor_spread", "first", "floor_first", "a", "floor_a")


def test_the_main_question_alone(tmp_path):
    R, t = made(tmp_path, ALL, without=LATER)
    assert R["random"]["result"] == "safer" and R["sentences"] == {} and "NO SENTENCE YET | random" in t and t.count("READING |") == 1 and "spread" not in R and "A_START" not in R and t.count("NOT COMPLETE") == len(LATER)


@pytest.mark.parametrize("without, gone, stays", [(("first", "floor_first"), "first_START", "spread"), (("spread2",), "spread", "first_START"), (("a",), "A_START", "spread")])
def test_a_missing_arm_changes_nothing_else(tmp_path, without, gone, stays):
    (tmp_path / "x").mkdir(), (tmp_path / "y").mkdir()
    R, t = made(tmp_path / "x", ALL, without=without)
    S, _ = made(tmp_path / "y", ALL)
    assert gone not in R and gone in S and R[stays] == S[stays] and R["random"] == S["random"] and R["sentences"]["random"] == S["sentences"]["random"] and f"NOT COMPLETE: {without[0]}" in t


def test_without_the_main_question_nothing_is_read(tmp_path):
    assert made(tmp_path, ALL, without=("main3",))[0] == 1 and not (tmp_path / "loop.json").exists()


@pytest.mark.parametrize("falls, code", [([7, 6, 6], 3), ([7, 7, 6], 0)])
def test_gate(tmp_path, falls, code, capsys):
    d = tmp_path / "tests/gate"
    W = [("START", 0, 60), *((f"e1_s{s}", k, n) for k, (s, n) in enumerate(zip(g.FITS, falls), 1))]
    for n, k, f in W:
        (d / n).mkdir(parents=True)
        (d / n / "summary.json").write_text(json.dumps(dict(walker=n, group="x", pair=k, kind="hard", floor="x0.30", seed=8471, falls=f, seconds=10240., tracking=.7, speed_ratio=.9, speed_error=.3, changes=800, fall_within_1500ms=.1)))
    (d / "list.json").write_text(json.dumps(dict(recordings=[dict(name=n, walker=n) for n, *_ in W])))
    assert g.main(["gate", "--out", str(tmp_path)]) == code and ("NO ROOM" in capsys.readouterr().out) == bool(code)
