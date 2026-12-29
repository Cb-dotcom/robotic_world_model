"""go2_first_day_arms.py (CPU): the room, the words, and one value of the packed windows against the reader."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[2])]
import go2_first_day_arms as g  # noqa: E402


def test_room():
    assert g.has_room([.08, .08, .08]) and g.has_room([.20, .05, .0]) and not g.has_room([.24, .04, .04]) and not g.has_room([.07, .07, .07])


def test_words():
    wide, none = [.1, .1, .1], [.04, .04, .1]
    assert g.word([.05, .06, .04], wide) == "better" and g.word([.2, .2, -.01], wide) == "not decided" and g.word([.01, .02, .01], wide) == "no gain seen"
    assert g.word([.05, .06, .04], none) == "better" and g.word([.01, .02, .01], none).startswith("no room left")
    assert g.word([.1] * 3, wide, ["spread 7601 false falls"]).startswith("not decided (the numbers say better")
    assert g.word([.1] * 3, wide, (), ["x"], True) == "better" and g.word([.1] * 3, wide, (), ["x"], False).startswith("not decided (the reference")
    assert g.last(["better", "better"]) == g.YES and g.last(["better", "no gain seen"]) == g.last(["better", "no room left against this reference"]) == g.MIDDLE and g.last(["not decided", "better"]) == "not decided" and g.last(["no gain seen", "better"]).startswith("not shown")


@pytest.mark.parametrize("low,code", [(0.70, 0), (0.85, 3)])
def test_room_job(tmp_path, monkeypatch, capsys, low, code):
    x = {f"{k}{s}": np.zeros((2, 3)) for k in "SAT" for s in g.PAIRS}
    np.savez(tmp_path / "f.npz", meta=json.dumps({s: dict(H24=.2, e5=.9) for s in g.PAIRS}), **x)
    model = tmp_path / "m"
    model.write_text("m")
    monkeypatch.setattr(g, "fitted", lambda d: model)
    monkeypatch.setattr(g, "kept", lambda m, n, d: .2 if m == "H24" else low)
    out = tmp_path / "room.json"
    assert g.main(["room", "--fits", str(tmp_path), "--falls", str(tmp_path / "f.npz"), "--h24", "H24", "--norm", "n", "--out", str(out)]) == code
    assert (tmp_path / "first_day_kept.json").is_file() and out.exists() == (code == 0)      # the kept shares are there with and without room
    assert out.exists() == (code == 0) and ("NO ROOM" in capsys.readouterr().out) == (code == 3)
    monkeypatch.setattr(g, "kept", lambda m, n, d: .3)
    assert g.main(["room", "--fits", str(tmp_path), "--falls", str(tmp_path / "f.npz"), "--h24", "H24", "--norm", "n", "--out", str(tmp_path / "b.json")]) == 1


def test_the_packed_windows_score_like_the_reader(monkeypatch):
    seen = {}
    monkeypatch.setitem(sys.modules, "go2_g0_replay", type("R", (), dict(load_model=staticmethod(lambda *a: (None, g.O.H, None, None)))))
    monkeypatch.setattr(g.O, "score", lambda sd, nm, d: seen.update(d["fall"]) or dict(kept=np.array([.5])))
    assert g.kept("m", "n", dict(S=np.zeros((4, 1)), A=0, T=0)) == .5 and (seen["w"] == 1).all() and seen["w"].shape == (1, 4)
