"""The pair rule and the walking guard of go2_exam.py on invented numbers (CPU)."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import go2_exam as ex  # noqa: E402

P = range(1, 7)


def test_pair_rule_with_shared_models():
    rule = lambda new, old, guard=(): ex.pair_rule(dict(enumerate(new, 1)), dict(enumerate(old, 1)), guard, 3)[0]
    assert rule([5] * 6, [10] * 6) == "safer" and rule([0, 0, 0, 0, 0, 10], [8, 8, 8, 8, 8, 2]) == "not shown"      # fit seed 3 of the second: 10 against 10
    assert rule([5] * 9, [10] * 9) == "safer" and rule([5] * 9, [10] * 9, (1, 2, 3)) == "not decided"
    assert rule([0] * 6 + [6] * 3, [10] * 6 + [5] * 3) == "not shown" and rule([0] * 7 + [6] * 2, [10] * 7 + [5] * 2) == "safer"      # fewer in 6 and in 7 of 9


@pytest.mark.parametrize("new, old, guard, word", [
    ([5] * 6, [10] * 6, (), "safer"), ([6] * 6, [10] * 6, (), "not shown"), ([0, 0, 0, 0, 0, 10], [4, 4, 4, 4, 4, 4], (), "safer"),
    ([0, 0, 0, 0, 5, 5], [6, 6, 6, 6, 4, 4], (), "not shown"),                       # half of the falls, but fewer in only 4 pairs
    ([1] * 6, [3] * 6, (), "not decided"), ([5] * 6, [10] * 6, (2,), "safer"), ([5] * 6, [10] * 6, (2, 3), "not decided"),
    ([0, 0, 0, 0, 4, 0], [6, 6, 6, 6, 4, 0], (6,), "not shown"), ([10] * 6, [5] * 6, (), "less safe")])
def test_pair_rule(new, old, guard, word):
    assert ex.pair_rule(dict(zip(P, new)), dict(zip(P, old)), guard)[0] == word


def walkers(plan, groups, falls, slow=None):
    out = {}
    for g, n in groups.items():
        for k in range(1, n + 1):
            name = g if g == "START" else f"{g}{k}"
            out[name] = dict(group=g, pair=0 if g == "START" else k)
            for kind, floor, _ in plan:
                x = dict(falls=falls[g], seconds=1., tracking=.7, speed_ratio=.8 if kind == "hard" else .9, speed_error=.3)
                if name == slow and (kind, floor) == slow_at(plan):
                    x["tracking" if kind == "usual" else "speed_error"] = .6
                out[name][kind, floor] = dict(x, changes_with_fall=.1) if kind == "hard" else x
    return out


def slow_at(plan):
    return plan[-1][:2]


def test_readings_and_guard(tmp_path, monkeypatch, capsys):
    f = dict(START=40, A=15, B=30, C=10, ON=5, OFF=5)
    monkeypatch.setattr(ex, "collect", lambda *a: walkers(ex.EXAM, dict(START=1, A=6, B=6, C=6, ON=6, OFF=6), f, "C3"))
    assert ex.main(["read31", "--out", str(tmp_path)]) == 0
    r = json.loads((tmp_path / "exam31.json").read_text())
    assert {k: v["result"] for k, v in r["readings"].items() if v["vote"]} == dict(C_B="safer", A_START="safer") and list(r["guard_missed"]) == ["C3"]
    assert "50 against 150 falls, fewer in 5 of 5 pairs, left out for the walking guard: [3]" in capsys.readouterr().out
    f = dict(START=40, h=30, c=10, n=9, f=4)
    (tmp_path / "pairs").write_text("9\n")
    monkeypatch.setattr(ex, "collect", lambda *a: walkers(ex.LADDER, dict(START=1, h=9, c=9, n=9, f=9), f))
    assert ex.main(["ladder", "--run", str(tmp_path)]) == 0
    r = json.loads((tmp_path / "ladder.json").read_text())["readings"]
    assert {k: v["result"] for k, v in r.items() if v["vote"]} == dict(C_H="safer", N_C="not shown", F_N="safer", F_N_normal="safer") and r["H_START"]["result"] == "not shown"


def test_a_missing_recording_stops_the_reading(tmp_path, capsys):
    (tmp_path / "list.json").write_text(json.dumps(dict(recordings=[dict(name="x", walker="x")])))
    assert ex.main(["read31", "--out", str(tmp_path)]) == 1 and "missing: nothing is read" in capsys.readouterr().out


def test_ramp_rule_and_reading(tmp_path, monkeypatch, capsys):
    c = [25, 29, 29, 15, 16, 33]                                                 # known from the exam, mean 24.5
    word = lambda r, x=c, guard=False: ex.ramp_rule(x, r, guard)[0]
    assert [word(r) for r in (54, 53, 49, 48, 44, 43, 18, 17, 13, 12, 8, 7)] == [
        "safer than the simple ramp", *["safer than the simple ramp, close to the limit"] * 2, *["not shown, close to the limit"] * 2, "not shown", "not shown",
        *["not shown, close to the limit"] * 2, *["the simple ramp is safer, close to the limit"] * 2, "the simple ramp is safer"]
    assert word(49, guard=True) == "not decided" and word(19, [19] * 6) == "not decided" and word(60, [0, 0, 0, 0, 61, 61]) == "not shown"
    W = walkers(ex.EXAM, dict(START=1, A=6, C=6), dict(START=314, A=100, C=24))
    r = {"START": {("ramp", f): W["START"]["hard", f] | dict(falls=50, speed_error=.5, speed_error_given=.3) for f in (ex.SLIP, ex.NORMAL)}}
    monkeypatch.setattr(ex, "collect", lambda folders, plan: r if plan is ex.RAMP else W)
    monkeypatch.setattr(ex, "reached", lambda folder: {"0": .2, "0.5": .5, "1": .8, "changes": 10})
    assert ex.main(["ramp_read", "--exam", str(tmp_path), "--out", str(tmp_path)]) == 0
    assert "READING | T34's C walkers against START with the ramp, hard x0.30: SAFER THAN THE SIMPLE RAMP" in capsys.readouterr().out
    r["START"]["ramp", ex.SLIP]["falls"] = 5                                     # late against the asked command: no guard, but it is said
    assert ex.main(["ramp_read", "--exam", str(tmp_path), "--out", str(tmp_path)]) == 0
    said = capsys.readouterr().out
    assert "hard x0.30: THE SIMPLE RAMP IS SAFER AND FOLLOWS THE ASKED COMMAND CLEARLY LATER (" in said and "ramp / START / C: x0.30 0.500 / 0.300 / 0.300 m/s" in said and "GUARD" not in said
    r["START"]["ramp", ex.NORMAL]["speed_error_given"] = .5                      # does not follow what it is told: no verdict
    assert ex.main(["ramp_read", "--exam", str(tmp_path), "--out", str(tmp_path)]) == 0 and "hard x0.30: NOT DECIDED" in capsys.readouterr().out
