"""go2_first_day.py on made-up recordings (CPU): which episodes go where, a changed file is found, the trainer's shares without calm episodes."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[2])]
import go2_first_day as g  # noqa: E402
import go2_t16_horizon_pilot as hp  # noqa: E402


def episode(tilt, fall, n=60):
    x = np.zeros((n, 66), np.float32)
    x[:, 8] = -1
    x[40:, 6], x[40:, 8] = np.sin(np.radians(tilt)), -np.cos(np.radians(tilt))
    x[-1, -1] = fall
    return x


@pytest.fixture
def made(tmp_path, monkeypatch):
    old = tmp_path / "old"
    (old / "segments").mkdir(parents=True)
    names = [f"f030k{i}_env0" for i in range(1, 7)] + [f"f100k{i}_env0" for i in range(1, 7)]
    for n in (*names, "STARTs1_env0"):
        np.savetxt(old / "segments" / f"{n}.csv", episode(0, 0), delimiter=",")
    (old / "segments/manifest.csv").write_text("\n".join(["name,steps,rows,num_envs", *(f"{n},60,60,1" for n in (*names, "STARTs1_env0"))]) + "\n")
    (old / "startup.json").write_text("{}")
    (old / "new.json").write_text(json.dumps(dict(calm=["STARTs1_env0"], tilted=[])))
    (old / "manifest.json").write_text(json.dumps(dict(sources={**{n[:6]: dict(path="x", checkpoint_sha256="aa") for n in names}, "STARTs1": dict(path="y", checkpoint_sha256=g.START)})))
    monkeypatch.setattr(g.P, "OLD_FILES", 12)
    monkeypatch.setattr(g, "OLD_DIGEST", g.old_part(old)[1])
    eps = dict(D7431_a=episode(50, 1), D7431_b=episode(20, 0), D7431_c=episode(2, 0))
    np.savez(tmp_path / "b.npz", meta=json.dumps({"7601": dict(seed=7431, path="z", checkpoint_sha256=g.START, episodes={k: g.kind(v) for k, v in eps.items()})}), **eps)
    assert g.main(["pools", "--bundle", str(tmp_path / "b.npz"), "--old", str(old), "--out", str(tmp_path / "p")]) == 0
    return tmp_path / "p/s7601"


def test_pools(made):
    new = {a: json.loads((made / a / "new.json").read_text()) for a in g.SHARES}
    assert new == dict(fd=dict(calm=[], tilted=["D7431_a", "D7431_b"]), fr=dict(calm=[], tilted=["D7431_b"]))
    assert not list((made / "fd/segments").glob("START*")) and len(list((made / "fd/segments").glob("*.csv"))) == 15 and "STARTs1" not in (made / "fd/manifest.json").read_text()


def test_a_changed_file_is_found(made, capsys):
    (made / "parts/D7431_b.csv").write_text("1\n")
    assert g.main(["check", "--out", str(made)]) == 1 and "changed" in capsys.readouterr().out


def test_shares_of_the_trainer():
    kind = np.array([0] * 50 + [2] * 5 + [3] * 7 + [4] * 2)
    w = np.diff(hp.new_share_cdf(kind, 0.05, [0.90, 0.0, 0.10]).numpy(), prepend=0)
    assert [w[kind == k].sum() for k in (0, 2, 3, 4)] == pytest.approx([.90, .05, 0, .05])
    w = np.diff(hp.new_share_cdf(np.array([0] * 50 + [2] * 5), None, [0.95, 0.0, 0.05]).numpy(), prepend=0)
    assert [w[:50].sum(), w[50:].sum()] == pytest.approx([.95, .05])
    with pytest.raises(SystemExit):                                              # calm windows are asked for and there are none, as before
        hp.new_share_cdf(kind, 0.05)


def test_lines_of_the_page():
    import go2_first_day_read as r
    ok, low, bad = (0.0, -.04, .04), (0.0, -.06, .06), (-.1, -.15, -.06)
    assert r.line(1, [ok] * 3, [], 0.)[1].endswith("another walker.") and "repaired" in r.line(1, [ok] * 3, [], 0.)[1]
    assert "repaired" not in r.line(1, [ok] * 3, [], -.06)[1] and r.line(1, [ok] * 3, [], -.06)[1].endswith("the same hard commands.")
    assert r.line(2, [ok] * 3, [], -.2)[0] == "not worse" and r.line(2, [ok, ok, low], [], 0.)[0] == "not decided" and r.line(2, [bad] * 3, ["x"], 0.)[0] == "worse"
    assert r.line(1, [ok] * 3, ["7601 false falls"], 0.) == ("not decided", "not decided (guard missed: 7601 false falls)")
