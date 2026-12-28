"""go2_loop.py on made-up falls (CPU): the reading's words, the guard, the normal floor, the gate."""
import json
from pathlib import Path
import sys

import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[2])]
import go2_loop as g  # noqa: E402


@pytest.fixture(autouse=True)
def four_arms(monkeypatch):
    monkeypatch.setattr(g, "ARMS", g.ALL)                                      # the tests hold for every choice of ARMS in the file


def made(tmp, falls, floor=None, slow=()):
    """falls {arm: [pair 1, 2, 3] hard falls in one recording}; floor the same on the normal floor; slow = walkers that miss the guard"""
    floor = floor or {}
    W = {"START": ("START", 0, 60, 2), **{f"A{k}": ("A", k, 40, 2) for k in range(1, 7)}}
    W.update({f"{x}_{k}": (x, k, falls[x][k - 1], floor.get(x, [2, 2, 2])[k - 1]) for x in g.ARMS for k in (1, 2, 3)})
    for n, (x, k, hard, usual) in W.items():
        d = tmp / "tests" / ("beside" if x in ("START", "A") else str(k))
        d.mkdir(parents=True, exist_ok=True)
        rec = json.loads((d / "list.json").read_text())["recordings"] if (d / "list.json").exists() else []
        for kind, fl, s in g.TESTS:
            name = f"{n}_{kind}_{fl}_s{s}"
            rec.append(dict(name=name, walker=n))
            (d / name).mkdir()
            (d / name / "summary.json").write_text(json.dumps(dict(walker=n, group=x, pair=k, kind=kind, floor=fl, seed=s, falls=hard if kind == "hard" else usual, seconds=10240., tracking=.7, speed_ratio=.7 if n in slow else .9,
                                                                   speed_error=.3, changes=800, fall_within_1500ms=.1)))
        (d / "list.json").write_text(json.dumps(dict(recordings=rec)))
    (tmp / "models.json").write_text(json.dumps(dict(cost={str(s): dict(random=dict(falls=41, robot_minutes=10.7), spread=dict(falls=60, robot_minutes=10.7)) for s in g.FITS})))
    assert g.main(["read", "--out", str(tmp), "--files", str(tmp)]) == 0
    return json.loads((tmp / "loop.json").read_text())["readings"], (tmp / "loop.txt").read_text()


def test_words(tmp_path):
    R, t = made(tmp_path, dict(before=[20, 20, 20], random=[5, 6, 7], spread=[5, 5, 25], first=[9, 9, 9]), dict(before=[2, 2, 2], random=[2, 2, 5]))
    assert R["random"]["result"] == "safer" and R["spread"]["result"] == "not shown"
    assert R["sentences"] == {"random": g.WORDS["random"] + "."} and t.count("SENTENCE") == 1 and t.count("READING |") == 2
    assert not any(R["more_on_the_normal_floor"].values())                     # two recordings each: 18 falls, the limit is 1.25 x 12 + 3 = 18


def test_normal_floor(tmp_path):
    R, t = made(tmp_path, dict(before=[20] * 3, random=[5] * 3, spread=[5] * 3, first=[9] * 3), dict(random=[4, 4, 4]))
    assert R["more_on_the_normal_floor"] == dict(random=True, spread=False, first=False) and "SENTENCE | " + g.WORDS["random"] + ", and more often on the normal floor." in t


@pytest.mark.parametrize("before, slow", [([3, 3, 3], ()), ([20] * 3, ("random_2",)), ([20] * 3, ("before_1",))])
def test_not_decided(tmp_path, before, slow):
    R, _ = made(tmp_path, dict(before=before, random=[1] * 3, spread=[1] * 3, first=[1] * 3), slow=slow)
    assert R["random"]["result"] == "not decided" and "random" not in R["sentences"]


@pytest.mark.parametrize("falls, code", [([7, 6, 6], 1), ([7, 7, 6], 0)])
def test_gate(tmp_path, falls, code, capsys):
    d = tmp_path / "tests/gate"
    W = [("START", 0, 60), *((f"e1_s{s}", k, n) for k, (s, n) in enumerate(zip(g.FITS, falls), 1))]
    for n, k, f in W:
        (d / n).mkdir(parents=True)
        (d / n / "summary.json").write_text(json.dumps(dict(walker=n, group="x", pair=k, kind="hard", floor="x0.30", seed=8471, falls=f, seconds=10240., tracking=.7, speed_ratio=.9, speed_error=.3, changes=800, fall_within_1500ms=.1)))
    (d / "list.json").write_text(json.dumps(dict(recordings=[dict(name=n, walker=n) for n, *_ in W])))
    assert g.main(["gate", "--out", str(tmp_path)]) == code and ("NO ROOM" in capsys.readouterr().out) == bool(code)


def test_without_spread(tmp_path, monkeypatch):
    monkeypatch.setattr(g, "ARMS", ("before", "random", "first"))
    R, t = made(tmp_path, dict(before=[20] * 3, random=[5] * 3, first=[9] * 3))
    assert R["random"]["result"] == "safer" and "spread" not in R and "spread_random" not in R and t.count("READING |") == 1 and "NOT IN THIS RUN: spread" in t
