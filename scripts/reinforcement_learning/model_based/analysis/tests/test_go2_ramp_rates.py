"""go2_ramp_rates.py on made-up numbers (CPU): the three words and their limits, the guard, the lists, the reading, the ramp check at other rates."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[2])]
import go2_exam as E  # noqa: E402
import go2_ramp_rates as r  # noqa: E402

FIRST, Q = [10, 20, 30], [.30, .34, .38]                                       # m = 20: limits 30 and 40 falls; gains 0.29 and 0.20


@pytest.mark.parametrize("rates, word", [
    ({2: (24, .32, True), 4: (60, .1, True), 8: (60, .1, True)}, r.SAME), ({2: (30, .29, True), 4: (60, .1, True), 8: (60, .1, True)}, r.SAME + ", close to the limit"),
    ({2: (24, .32, False), 4: (60, .1, True), 8: (60, .1, True)}, r.OPEN), ({2: (31, .32, True), 4: (60, .1, True), 8: (60, .1, True)}, r.OPEN + ", close to the limit"),
    ({2: (5, .10, True), 4: (60, .5, True), 8: (60, .5, True)}, r.NONE), ({2: (5, .10, True), 4: (40, .5, True), 8: (60, .5, True)}, r.NONE + ", close to the limit"),
    ({2: (5, .25, True), 4: (60, .5, True), 8: (60, .5, True)}, r.OPEN), ({2: (5, .21, True), 4: (60, .5, True), 8: (60, .5, True)}, r.OPEN + ", close to the limit")])
def test_words(rates, word):
    assert r.verdict(rates, FIRST, Q) == word


@pytest.mark.parametrize("rate", [2., 4., 8.])
def test_ramp_at_a_rate(rate):
    asked, done = np.zeros((60, 2, 3)), np.zeros((60, 2), bool)
    asked[:, :, 0], asked[30:, 0, 0], done[40, 1] = 1., -1., True
    given, g = asked.copy(), np.zeros((2, 2))
    for t in range(60):
        g = E.lp.L.ramp_step(g, asked[t, :, :2], rate * .02)
        given[t, :, :2] = g
        g[done[t]] = 0
    assert E.ramped(given, asked, done, rate) and not E.ramped(given, asked, done, rate / 2)


def made(tmp, monkeypatch, change=(lambda s: None)):
    """the main question's 28 recordings and the 12 new ones; the way comes from the folder's name"""
    p = tmp / "start.pt"
    p.write_text("START")
    monkeypatch.setattr(E.gp, "START_SHA", E.sha(p)[:12])

    def fill(d, falls):
        for x in json.loads((d / "list.json").read_text())["recordings"]:
            s = dict({k: x[k] for k in ("name", "walker", "group", "pair", "kind", "floor", "seed", "sha256")}, falls=falls(x["walker"]), seconds=10240., tracking=.7, speed_ratio=.8, speed_error=.5 if x["kind"] == "ramp" else .3,
                     speed_error_given=.3, changes=800, fall_within_1500ms=.1)
            change(s)
            (d / x["name"]).mkdir()
            (d / x["name"] / "summary.json").write_text(json.dumps(s))
    for floor, head in ((E.SLIP, ""), (E.NORMAL, "floor_")):
        plan = [("hard", floor, s) for s in r.SEEDS[floor]]
        for k in range(4):
            W = {"START": ("START", 0, p, "s")} if not k else {f"{g}_s760{k}": (g, k, p, f"{g}{k}") for g in ("first", "h24")}
            d = tmp / f"m/tests/{head}{f'day{k}' if k else 'start'}"
            E.write(d, W, plan)
            fill(d, lambda n: 150 if n == "START" else 5 * int(n[-1]) if n.startswith("first") else 60)
    assert r.main(["list", "--main", str(tmp / "m"), "--start", str(p), "--out", str(tmp / "o")]) == 0
    for v, f in ((2, 9), (4, 12), (8, 40)):
        x = json.loads((tmp / f"o/rate_{v}/list.json").read_text())["recordings"]
        assert len(x) == 4 and {y["rate"] for y in x} == {float(v)} and {y["seed"] for y in x} == {8472, 8473, 8474, 8475} and all(y["name"].startswith("START_ramp_") for y in x)
        fill(tmp / f"o/rate_{v}", lambda n: f)
    ways = {"rate_2": .2, "rate_4": .35, "rate_8": .5}
    monkeypatch.setattr(E, "reached", lambda d: {"0": .1, "0.5": .1 + ways.get(d.parent.name, .36), "1": .8, "changes": 400})
    return ["read", "--main", str(tmp / "m"), "--out", str(tmp / "o")]


def test_reading(tmp_path, monkeypatch, capsys):
    a = made(tmp_path, monkeypatch)
    assert r.main(a) == 0
    t, x = capsys.readouterr().out, json.loads((tmp_path / "o/ramp_rates.json").read_text())["readings"]
    assert x["result"] == r.SAME and x["falls"] == [10, 20, 30] and x["rates"]["4"] == [24, pytest.approx(.35), True]
    assert "ramp 4, x0.30 | 24 | 0.10 | 0.45 | 0.80 | 800 | 0.500 | 0.300" in t and "h24_s7603, x1.0 | 120 |" in t and "GUARD MISSED" not in t and "gets no word" in t


def test_a_rate_that_misses_the_guard_on_the_normal_floor(tmp_path, monkeypatch, capsys):
    a = made(tmp_path, monkeypatch, lambda s: s.update(speed_error_given=.5) if s["kind"] == "ramp" and s["falls"] == 12 and s["floor"] == E.NORMAL else None)
    assert r.main(a) == 0 and json.loads((tmp_path / "o/ramp_rates.json").read_text())["readings"]["result"].startswith(r.OPEN) and "GUARD MISSED: ramp 4" in capsys.readouterr().out


def test_nothing_is_read_before_all_are_there(tmp_path, monkeypatch, capsys):
    a = made(tmp_path, monkeypatch)
    (tmp_path / "o/rate_8/START_ramp_x1.0_s8475/summary.json").unlink()
    assert r.main(a) == 1 and "nothing is read" in capsys.readouterr().out and not (tmp_path / "o/ramp_rates.json").exists()
