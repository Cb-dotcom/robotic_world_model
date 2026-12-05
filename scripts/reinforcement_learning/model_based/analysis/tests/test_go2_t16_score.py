"""T16 scorer: D8 cell validation reused, D3 / D7 gate per lane against the saved s2 cells, invalid cells refused."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parents[1]
for p in (str(HERE), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)
import go2_t16_score as ts  # noqa: E402
from test_go2_d8_score import write_cell  # noqa: E402


def cells(tmp_path, falls, **kw):
    new, ref, got = tmp_path / "new", tmp_path / "ref", {}
    for i, (t, n) in enumerate(falls.items()):
        got[t] = sum(write_cell((ref if t in ("D7", "S2") else new) / f"{t}_cmd10_s{s}", n_falls=n, seed=s,
                                seed_data=10 * i + s, **kw.get(t, {})) for s in (42, 43))
    return new, ref, got


def test_gate_per_lane_against_s2(tmp_path):
    new, ref, got = cells(tmp_path, dict(T16A=2, T16B=2, D7=6, S2=4), T16B=dict(speed=0.7))
    p, bars, gate = ts.score(new, ref, 0.3, envs=4, steps=2000)
    assert {t: p[t]["falls"] for t in got} == got
    assert bars["fall_bar"] == 1.25 * got["S2"] + 3 and got["T16A"] <= bars["fall_bar"]
    assert gate["T16A"]["met"] and gate["T16B"]["falls"] and not gate["T16B"]["speed"] and not gate["T16B"]["met"]
    assert gate["T16A"]["falls_over_d7"] == got["T16A"] / got["D7"]
    new2, ref2, got2 = cells(tmp_path / "b", dict(T16A=2, T16B=2, D7=6, S2=0))
    assert ts.score(new2, ref2, 0.3, envs=4, steps=2000)[2]["T16A"]["falls"] == (got2["T16A"] <= 3)
    out = tmp_path / "s.json"
    assert ts.main(["--new", str(new), "--ref", str(ref), "--friction", "0.3", "--envs", "4", "--steps", "2000",
                    "--out", str(out)]) == 0
    assert json.loads(out.read_text())["gate"]["T16A"]["met"] is True
    assert "GATE T16B: NOT MET" in out.with_suffix(".txt").read_text()


def test_invalid_cell_stops_the_scorer(tmp_path):
    new, ref, _ = cells(tmp_path, dict(T16A=3, T16B=3, D7=6, S2=4), T16B=dict(push=True))
    assert ts.main(["--new", str(new), "--ref", str(ref), "--friction", "0.3", "--envs", "4", "--steps", "2000",
                    "--out", str(tmp_path / "s.json")]) == 3
    assert not (tmp_path / "s.json").exists()


def test_single_lane(tmp_path):
    new, ref, got = cells(tmp_path, dict(H24A=1, D7=6, S2=4))
    p, bars, gate = ts.score(new, ref, 0.3, envs=4, steps=2000, lanes=["H24A"])
    assert set(gate) == {"H24A"} and gate["H24A"]["met"] and p["H24A"]["falls"] == got["H24A"]
    out = tmp_path / "h.json"
    assert ts.main(["--new", str(new), "--ref", str(ref), "--friction", "0.3", "--envs", "4", "--steps", "2000",
                    "--lanes", "H24A", "--out", str(out)]) == 0
    assert "GATE H24A: MET" in out.with_suffix(".txt").read_text() and "T16A" not in out.with_suffix(".txt").read_text()
