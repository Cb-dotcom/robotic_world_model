"""go2_own_data_read.py: the target rows, the numbers of models known by hand, and every line of the reading table (CPU)."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1])]
import go2_own_data_read as R

NORM = dict(state_mean=np.zeros(45), state_std=np.ones(45), action_mean=np.zeros(12), action_std=np.ones(12))


def episode(deg, fall):
    """One episode whose state row k (k = 0 .. L) has tilt deg[k]."""
    Z = np.zeros((len(deg), 45), np.float32)
    Z[:, 7], Z[:, 8] = np.sin(np.radians(deg)), -np.cos(np.radians(deg))
    return Z[:-1], np.zeros((len(deg) - 1, 12), np.float32), Z[1:], fall


def model(step):
    """Every own step turns the body over by `step` degrees."""
    c, s = np.cos(np.radians(step)), np.sin(np.radians(step))

    def head(y, x):
        p = x[:, -1].clone()
        p[:, 7], p[:, 8] = c * x[:, -1, 7] - s * x[:, -1, 8], s * x[:, -1, 7] + c * x[:, -1, 8]
        return (p,)
    return SimpleNamespace(state_base=SimpleNamespace(memory=SimpleNamespace(rnn=torch.nn.GRU(57, 4, batch_first=True))), state_heads=[head] * 5)


FALL = np.r_[np.full(60, 2.0), 2 + 2 * np.arange(1, 21)]                            # 2 deg per row at the end; L = 79
WOBBLE = np.r_[np.full(70, 2.0), np.linspace(2, 38, 13), np.linspace(35, 2, 12), np.full(100, 2.0)]


def test_target_rows():
    assert R.windows(*episode(FALL, True)) == [("fall", 69)] and R.windows(*episode(FALL[-51:], True)) == []
    w = R.windows(*episode(WOBBLE, False))
    first, top = int(np.argmax(WOBBLE >= 20)), int(np.argmax(WOBBLE))
    assert w == [("recovery", top), ("recovery", first + 8), ("recovery", top + 8)]
    assert R.windows(*episode(np.full(201, 3.0), False)) == [("walking", 108)]


def test_kept_and_errors_of_known_models():
    s = R.Set()
    s.add([episode(FALL, True), episode(WOBBLE, False), episode(np.full(201, 3.0), False)], "a")
    d = s.pack()
    assert d["fall"]["S"].shape == (1, 32, 45) and d["fall"]["A"].shape == (1, 39, 12) and d["recovery"]["episodes"] == 1
    np.testing.assert_allclose(R.up.tilt(d["fall"]["T"]), FALL[69], atol=1e-3)
    for step, kept in ((2, 1), (1, 0.5), (0, 0)):                                       # the target is 8 rows of 2 deg after the start
        r = R.score(model(step), NORM, d)
        real = R.up.tilt(d["fall"]["T"])[0] - R.up.tilt(d["fall"]["S"])[0, -1]
        assert r["kept"][0] == pytest.approx(8 * step / real, abs=1e-3)
        assert r["walking"][0] == pytest.approx(8 * step, abs=1e-3)
    assert R.score(model(2), NORM, d)["kept"][0] == pytest.approx(1, abs=0.02)


def arms(test, train, seeds="123", one=0.4):
    """test = (START, 7101, s2), train = (START, 7101) of arm 2; arm 1 has `one` everywhere."""
    x = lambda v: {w: dict.fromkeys(seeds, k) for w, k in zip(("START", "7101", "s2"), v)}
    return dict(own1=x([one] * 3), own2=x(test)), dict(own2=x(train))


@pytest.mark.parametrize("test, train, recovery, start, text", [
    ((.85, .86, .90), (.9, .9), 1.05, 0.05, "-> Missing own tilted data is the cause"),      # exactly at the bar
    ((.84, .95, .90), (.9, .9), 1.05, 0.05, "-> Still data: more different falls | Data are a part"),   # one walker under the bar, the mean over it
    ((.78, .79, .83), (.9, .9), 1.05, 0.05, "NOT DECIDED: the test falls are kept, but s2 itself is 0.83, under 0.84"),
    ((.92, .92, .92), (.9, .9), 1.05, -0.15, "NOT DECIDED: the test falls are kept, but START is -15 points"),
    ((.92, .92, .92), (.9, .9), 1.20, 0.05, "NOT DECIDED: the test falls are kept, but the recovery error"),
    ((.92, .92, .92), (.9, .9), 1.05, None, "NOT DECIDED: the test falls are kept, but START has no simulator share"),
    ((.60, .60, .90), (.86, .9), 1.0, 0.0, "-> Still data: more different falls"),
    ((.60, .60, .90), (.84, .95), 1.0, 0.0, "NOT DECIDED: no line"),                          # one training walker under the bar
    ((.50, .50, .90), (.70, .70), 1.0, 0.0, "-> The model does not take them in")])
def test_reading_table(test, train, recovery, start, text):
    gap = {"START": start, "7101": 0.0}
    assert text in R.reading(*arms(test, train), recovery, gap)[0]
    for early in ("1", "12"):
        assert R.reading(*arms(test, train, early), recovery, gap)[0].endswith("-> no verdict yet, 3 seeds needed")


def test_old_bar_is_only_printed():
    said = R.reading(*arms((.85, .86, .90), (.95, .95)), 1.0, {"START": 0.0, "7101": 0.0})
    assert said[-1] == f"old bar 0.90, no verdict: test falls {np.mean([.85, .86]):.2f} not reached, training falls 0.95 reached" and "cause" in said[0]


def test_seed_rules():
    x = lambda v: {w: dict(zip("123", v)) for w in ("START", "7101", "s2")}
    r = lambda a, b: R.reading(dict(own1=x(a), own2=x(b)), dict(own2=x(b)), 1, {"START": None, "7101": None})[1]
    assert r([.4], [.45]) == "arm 2 minus arm 1 on test falls: +0.05 (seed 1 +0.05) -> no verdict yet, 3 seeds needed"
    assert r([.4], [.9]).endswith("no verdict yet, 3 seeds needed") and r([.4, .4], [.6, .6]).endswith("no verdict yet, 3 seeds needed")
    assert "OWN TILTED DATA HELP" in r([.4, .4, .4], [.6, .5, .6])
    assert "NOT SHOWN" in r([.4, .4, .4], [.9, .9, .39]) and "NOT SHOWN" in r([.4, .4, .4], [.5, .5, .5])


def test_start_own_falls_is_asked_for_every_model(tmp_path, monkeypatch):
    import json
    import go2_start_own_falls as so
    asked, h24 = [], so.sm.p3.H24_SHA

    def main(argv):
        a = dict(zip(argv[1::2], argv[2::2]))
        assert argv[0] == "score" and so.sm.p3.H24_SHA == so.st.sha(a["--h24"])
        asked.append((a["--pick"], a["--sim"], Path(a["--h24"]).name))
        print("FAIL: on purpose")
        if a["--norm"] == "bad":
            return 1
        Path(a["--out"]).mkdir(parents=True)
        row = {"own": dict(p=len(asked))}
        (Path(a["--out"]) / "same_moments.json").write_text(json.dumps(dict(table={"0.5 s before": dict(sim=row, model=row, gap=row), "9 rows before": None})))
        return 0
    monkeypatch.setattr(so, "main", main)
    for n in "ab":
        (tmp_path / n).write_text(n)
    paths = {n: str(tmp_path / n) for n in "ab"}
    r = R.start_own(paths, "runs", "tools", "norm", tmp_path / "out")
    assert asked == [("runs/pick", "runs/sim", "a"), ("runs/pick", "runs/sim", "b")] and r["b"]["gap"]["p"] == 2 and so.sm.p3.H24_SHA == h24
    with pytest.raises(SystemExit, match="on purpose"):
        R.start_own(paths, "runs", "tools", "bad", tmp_path / "out2")
    assert so.sm.p3.H24_SHA == h24


def test_same_moments_is_asked_for_every_model(tmp_path, monkeypatch):
    import json
    import go2_same_moments as sm
    asked, h24 = [], sm.p3.H24_SHA

    def score(a):
        assert sm.p3.H24_SHA == sm.st.sha(a.h24)                                       # the frozen tool refuses any other model
        asked.append((a.pick, a.sim, Path(a.h24).name))
        Path(a.out).mkdir(parents=True)
        row = {k: dict(p=len(asked) + i / 10) for i, k in enumerate(("own", "s2", "START"))}
        (Path(a.out) / "same_moments.json").write_text(json.dumps(dict(table={"x0.30, before a fall": dict(sim=row, model=row, gap=row), "MAIN before a fall": None})))
    monkeypatch.setattr(sm, "score", score)
    for n in "ab":
        (tmp_path / n).write_text(n)
    r = R.same_moments({n: str(tmp_path / n) for n in "ab"}, "runs", "tools", "norm", tmp_path / "out")
    assert asked == [("runs/pick", "runs/sim", "a"), ("runs/pick", "runs/sim", "b")] and sm.p3.H24_SHA == h24
    assert r["b"]["7101"]["gap"]["p"] == 2.0 and r["b"]["START"]["gap"]["p"] == 2.2 and r["a"]["s2"]["sim"]["p"] == 1.1
