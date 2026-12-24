"""go2_signal_window.py on made-up numbers, random weights and synthetic recordings. CPU. SIGNAL_TOOLS as in test_go2_signal_tests.py."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_go2_signal_command import ACT, held_commands  # noqa: E402,F401
from test_go2_signal_tests import ID, L, TOOLS, e2e, ep, folders, model, restore_go2_class, st, traces  # noqa: E402,F401
if TOOLS:
    from test_go2_signal_tests import run  # noqa: F401
import go2_signal_window as w  # noqa: E402


def test_no_row_outside_the_window_enters(tmp_path):
    g = np.random.default_rng(0)
    eps = [ep(400, 1), ep(400, 2, "time_out"), ep(45, 3), ep(400, 4)]
    change = {0: [145], 1: [], 2: [], 3: []}
    for i, e in enumerate(eps):
        e.fresh = i != 3                                                      # episode 3 did not begin at a reset
        e.feat[:, :3] = 0.1
        for c in change[i]:
            e.feat[c:, 0] = 0.5
        e.S[:, 6:9] = [0, 0, -1]
    eps[1].S[219, 6:9] = [1, 0, -1]                                           # 45 deg just before row 220
    r = SimpleNamespace(name="r", group="x0.30", eps=eps, act=ACT, dt=0.02)
    d = w.rows_of(r, model(tmp_path), g.normal(size=(60, 57)).astype(np.float32), L, None, ID, dict(gate=True), 0.02)
    m = w.split(d)
    rows = {k: {i: d["age"][v & (d["cluster"] == eps[i].cluster)].tolist() for i in range(4)} for k, v in m.items()}
    grid = list(range(10, 393, 30))                                           # 10, 40, ..., 370: 8 more rows exist
    inside = {0: [j for j in grid if 50 <= j < 145 or j >= 255], 1: [j for j in grid if j >= 50 and j != 220], 2: [], 3: []}
    assert rows["inside"] == inside and 160 in rows["outside"][0] and 250 in rows["outside"][0]
    assert rows["outside"] == {0: [j for j in grid if j not in inside[0]], 1: [10, 40], 2: [10], 3: []}   # row 40 of 45: no 8 rows left
    k = int(np.flatnonzero(m["inside"])[4])                                   # the values belong to their row
    i, j = [e.cluster for e in eps].index(d["cluster"][k]), int(d["age"][k])
    want = st.errors(st.roll(model(tmp_path), L, None, eps, [(i, j)], 8)[0], eps, [(i, j)], ID, L.q.tilt_deg, 8)
    assert d["err_tilt"][k] == pytest.approx(want[0][0], rel=1e-3) and d["err_vxy"][k] == pytest.approx(want[1][0], rel=1e-3)
    for a, b, inn in ((49, 49, 0), (50, 50, 1), (300, 109, 0), (300, 110, 1), (120, 0, 0), (120, 119, 1)):    # the exact limits
        x = dict(err_tilt=np.ones(1), cue_tilt=np.ones(1), age=np.array([a]), since=np.array([b]))
        assert (w.split(x)["inside"][0], w.split(x)["outside"][0]) == (inn, 1 - inn)


def table(young, seed=0, n_ep=300, rows=33):
    """Large errors: at random, or (young) mostly early in the episode. 'heads' knows them, 'distance' only knows the time."""
    g = np.random.default_rng(seed)
    n, c = n_ep * rows, np.repeat(np.arange(n_ep), rows)
    age = np.tile(10 + 30 * np.arange(rows), n_ep)
    big = g.random(n) < (0.6 * np.exp(-(age - 50) / 150.0).clip(0, 1) if young else 0.08)
    noise = lambda: np.exp(g.normal(size=n))                                  # noqa: E731
    return dict(cluster=np.array([f"r{i % 3}/{i}" for i in c], object), rec=np.array([f"r{i % 3}" for i in c], object), age=age,
                since=np.where(age >= 500, age - 500, age), motion=noise(), unsure=noise(), noise=noise(), distance=np.exp(-age / 100.0),
                heads=np.exp(0.2 * g.normal(size=n) + 3 * big), err_tilt=np.where(big, 9.0, 1.0) + 0.01 * g.random(n), err_vxy=np.ones(n),
                cue_tilt=g.random(n), cue_command=g.random(n))


@pytest.mark.parametrize("young", (True, False))
def test_a_planted_signal_is_found_and_a_clock_is_not(young):
    r = w.score(table(young))
    assert r["verdicts"] == dict(distance="NOT SHOWN", heads="FINDS MORE", noise="NOT SHOWN", unsure="NOT SHOWN", residual="NOT SHOWN")
    assert r["inside"]["rows"] + r["outside"]["rows"] == 300 * 33
    x = r["inside"]["detection"]["episodes"]
    if young:                                                                 # the clock does find errors; the time cue takes the claim away
        a = x["signals"]["distance"]["main"]
        assert a["det"] > 0.2 and a["gain"] < 0.05 and set(x["best_simple"]) & {"time_since_start_short", "mix"}
    T = w.text({"x0.30": r})
    assert T[-1].startswith("WINDOW x0.30 (main): distance NOT SHOWN; heads FINDS MORE") and "EXPLORATORY" in T[0]


def test_a_win_that_comes_only_from_the_start_rows_disappears_inside():
    d = table(False)
    early = d["age"] < 50
    d["distance"] = np.where(early, d["heads"], np.exp(np.random.default_rng(5).normal(size=len(early))))
    r = w.score(d)
    a, b = (r[k]["detection"]["episodes"]["signals"]["distance"]["main"] for k in ("outside", "inside"))
    assert a["gain"] > 0.2 and r["verdicts"]["distance"] == "NOT SHOWN" and abs(b["det"] - 0.1) < 0.05


@e2e
def test_end_to_end_on_the_t23_folders(held_commands, folders, tmp_path, capsys, monkeypatch):  # noqa: F811
    monkeypatch.setitem(st.t10.RULE, "cap", 1e9)                              # random weights: any noise size is allowed
    monkeypatch.setattr(w, "AFTER_CHANGE", 30)                                # the made-up commands change every 60 steps
    o = tmp_path / "o"
    rc = w.main([*folders[1], "--out", str(o)])
    text = capsys.readouterr().out
    assert rc == 0, text
    j = json.loads((o / "window.json").read_text())
    r = j["results"]["x0.30"]
    assert set(j["results"]) == {"nominal", "x0.30"} and set(r["verdicts"]) == set(w.SIGNALS) and j["label"].startswith("EXPLORATORY")
    assert r["inside"]["rows"] > 0 and r["outside"]["rows"] > 0
    assert w.main([*folders[1], "--out", str(o)]) == 2 and w.main([*folders[1], "--out", str(tmp_path / "sealed_x")]) == 2
