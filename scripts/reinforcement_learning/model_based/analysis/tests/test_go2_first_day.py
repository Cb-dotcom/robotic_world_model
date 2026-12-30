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
    names = [f"f030k{i}_env0" for i in (3, 1, 2, 4, 5, 6)] + [f"f100k{i}_env0" for i in range(1, 7)]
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
    assert new == dict(fd=dict(calm=[], tilted=["D7431_a", "D7431_b"]), fr=dict(calm=[], tilted=["D7431_b"]), fo=dict(calm=[], tilted=[]))
    assert not list((made / "fo/segments").glob("D7431*")) and "D7431" not in (made / "fo/manifest.json").read_text()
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
    kind0 = np.zeros(50, int)                                                    # the control: no new window at all, every old one the same
    assert np.diff(hp.new_share_cdf(kind0, None, [1.0, 0.0, 0.0]).numpy(), prepend=0) == pytest.approx(np.full(50, 1 / 50))
    with pytest.raises(SystemExit):                                              # calm windows are asked for and there are none, as before
        hp.new_share_cdf(kind, 0.05)


def test_lines_of_the_page():
    import go2_first_day_read as r
    ok, low, bad, small = (0.0, -.04, .04), (0.0, -.06, .06), (-.1, -.15, -.06), (-.02, -.04, -.01)
    assert r.line(1, [ok] * 3, [])[0] == "within 5 points" and r.line(1, [ok] * 3, [])[1].endswith("the added falls of s2.")
    assert r.line(2, [ok] * 3, [], older=-.06)[1] == "Without e1's added data the model lost less than 5 points, on falls after the same hard commands."
    assert r.line(2, [ok, small, small], [])[1].endswith("points; a small loss was measured in 2 of 3 pairs.") and r.line(2, [ok, ok, low], []) == ("not decided", "not decided")
    assert r.line(2, [bad] * 3, ["x"])[1] == "The earlier data still help." and r.line(2, [bad] * 3, [], ["random 7601 false falls"])[0] == "not decided"
    assert r.line(2, [ok] * 3, [], ["y"], True)[0] == "within 5 points" and r.line(2, [ok] * 3, [], ["y"], False)[0] == r.line(4, [ok] * 3, ["z"])[0] == "not decided"
    up, none = (.2, .1, .3), (.01, -.02, .04)
    assert r.line(3, [up] * 3, [])[0] == "part of the gap" and r.line(3, [none] * 3, [])[0] == "hardly" and r.line(3, [up, up, none], [])[0] == "not decided" and "loss" not in r.line(3, [up] * 3, [])[1]


def test_the_last_command_change_before_a_fall(tmp_path):
    import go2_first_day_read as r
    import go2_own_data_read as O
    T = 120
    z = dict(state=np.zeros((T, 2, 45), np.float32), action=np.zeros((T, 2, 12), np.float32), next_state=np.zeros((T, 2, 45), np.float32), command=np.zeros((T, 2, 3), np.float32),
             done=np.zeros((T, 2), bool), terminated=np.zeros((T, 2), bool), time_out=np.zeros((T, 2), bool))
    z["state"][..., 8] = z["next_state"][..., 8] = -1
    z["command"][30:, 0, 0], z["command"][60:, 0, 0] = 1, -1                       # robot 0: two changes, falls at 80; robot 1: falls at 20 and 100, a change only at the start of its second episode
    z["command"][21:, 1, 1] = 1
    for t, e in ((80, 0), (20, 1), (100, 1)):
        z["done"][t, e] = z["terminated"][t, e] = True
    np.savez(tmp_path / "a.npz", **z)
    x, usable, every = r.with_change(O, [tmp_path / "a.npz"])
    assert len(x["S"]) == 2 and usable == [((1, 0, 0), (-1, 0, 0)), None] and every == [usable[0], None, None]


def test_the_order_of_the_old_files_stays(made):
    a, old = [r[0] for r in g.listing(made / "fd")], json.loads((made / "first_day.json").read_text())["old"]
    assert a == [*(r[0] for r in g.listing(old) if not r[0].startswith("START")), "D7431_a", "D7431_b"] and a[:12] != sorted(a[:12])


def test_shares_wants_the_startup_rows(tmp_path, capsys):
    f = tmp_path / "fr_s7601/wm.pt.pilot.json"
    f.parent.mkdir()
    rec = dict(new_draws={"1": [950, 0, 50, 0]}, new_falls=None, fall_share_expected=.01, startup_sha256=g.STARTUP + "00")
    f.write_text(json.dumps(rec))
    assert g.main(["shares", "--fit", str(f.parent)]) == 0
    f.write_text(json.dumps(dict(rec, startup_sha256="5457e0477ed1")))
    assert g.main(["shares", "--fit", str(f.parent)]) == 1 and "the order of the old files" in capsys.readouterr().out
