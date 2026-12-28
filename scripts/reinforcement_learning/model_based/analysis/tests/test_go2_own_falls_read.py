"""go2_own_falls_read.py: every line of the reading table, and the whole readout on invented recordings, pools and models (CPU)."""
import json

import numpy as np
import pytest

from test_go2_own_data_pool import P, night  # noqa: F401
from test_go2_own_data_read_dose import box, scores  # noqa: F401
import go2_own_data_dose as D  # noqa: E402
import go2_own_falls_family as fam  # noqa: E402
import go2_own_falls_read as Q  # noqa: E402
from test_go2_c0_check import ID  # noqa: E402
from test_go2_g0 import fake_go2_wm  # noqa: E402

flat = lambda **k: {a: np.full(2001, float(v)) for a, v in k.items()}


@pytest.mark.parametrize("e5, e1, text", [(0.90, 0.70, "own falls add much"), (0.90, 0.71, "not decided"), (0.90, 0.85, "not decided"), (0.90, 0.86, "add little"), (0.70, 0.90, "add little")])
def test_falls_beyond_recoveries(e5, e1, text):
    line = Q.reading(flat(e5=e5, e1=e1))[0]
    assert line.startswith("e5 minus e1") and text in line and "one seed" in line


@pytest.mark.parametrize("kept, text", [
    (dict(e2=.80, e2b=.80, e3=.8, e4=.8, e5=.9), "size for goal 3: 5 falls"),
    (dict(e2=.85, e2b=.79, e3=.80, e4=.8, e5=.9), "size for goal 3: 10 falls"),            # both draws of 5 must hold
    (dict(e2=.5, e2b=.5, e3=.79, e4=.80, e5=.9), "size for goal 3: 19 falls"),
    (dict(e2=.5, e2b=.5, e3=.7, e4=.7, e5=.9), "size for goal 3: 77 falls"),
    (dict(e2=.85, e5=.9), "size for goal 3: 5 falls"), (dict(e2=.5, e4=.85, e5=.9), "not fitted yet: e2b, e3"), (dict(e2=.85), "size for goal 3: not fitted yet: e5")])
def test_size(kept, text):
    out = Q.reading(flat(**kept))
    assert text in out[-1] and "enough" not in " ".join(out)


def test_numbers_without_a_reading_and_missing_arms():
    out = Q.reading(flat(e0=.3, e1=.5, e5=.9, e2=.8, e2b=.6))
    assert out[1] == "e1 minus e0: +0.20 [+0.20, +0.20] (what own recoveries bring; no reading)" and "+0.60" in out[2] and "no reading" in out[2] and "e2 minus e2b: +0.20" in out[3]
    out = Q.reading(flat(e1=.5, e5=.9))
    assert "not fitted yet: e0" in out[1] and "not fitted yet: e2, e2b" in out[3]


@pytest.mark.parametrize("d, text", [((.2, .3, .25), "add much"), ((.2, .3, .19), "not decided"), ((.04, 0, -.1), "add little"), ((.04, .05, 0), "not decided"), ((.3, .3), "3 seeds needed, 2")])
def test_three_seeds(d, text):
    assert text in Q.three(dict(zip(("7601", "7602", "7603"), d)))


def test_whole_readout(box, scores, tmp_path, capsys, monkeypatch):  # noqa: F811
    d, _ = box
    monkeypatch.setattr(fam, "FEW", 1)
    assert D.main(["make", "--pools", str(d / "pools"), "--out", str(tmp_path / "dose")]) == 0
    assert fam.main(["make", "--dose", str(tmp_path / "dose"), "--out", str(tmp_path / "family")]) == 0
    def fit(arm, seed, new):
        f = tmp_path / "fits" / f"{arm}_s7601"
        (f / "stop").mkdir(parents=True)
        fake_go2_wm(f / "stop/wm_stop.pt", ID, seed=seed)
        (f / "stop/reload_ok").touch()
        (f / "wm.pt.pilot.json").write_text(json.dumps(dict(new_segments_sha256=P.sha256(new), draws_only=False, new_falls=0.05)))
    for i, arm in enumerate(("e1", "e5", "e2")):
        fit(arm, i + 1, tmp_path / "family" / arm / "new.json")
    (tmp_path / "fits/e2b_s7601").mkdir()                                                        # cut in the middle: no finished fit
    s2 = next(r["path"] for r in json.loads((d / "pools/pools.json").read_text())["test"] if r["seed"] == 914)
    with np.load(s2) as z:                                                                       # another walker
        x = {k: z[k] for k in z.files}
    x["metadata"] = json.dumps(dict(json.loads(str(x["metadata"])), checkpoint_sha256="7102" * 16, seed=1))
    np.savez(tmp_path / "other.npz", **x)
    run = lambda out: Q.main(["--fits", str(tmp_path / "fits"), "--family", str(tmp_path / "family"), "--h24", str(d / "h24.pt"), "--norm", str(d / "norm.npz"), "--out", str(out),
                              "--same-moments", "m", "--start-own-falls", "o", "--tools", "t", "--more-test", f"7102={tmp_path / 'other.npz'}"])
    capsys.readouterr()
    assert run(tmp_path / "out") == 0
    T = (tmp_path / "out/own_falls.txt").read_text().splitlines()
    J = json.loads((tmp_path / "out/own_falls.json").read_text())
    for w in ("START", "7101", "s2", "7102"):
        i = next(i for i, t in enumerate(T) if t.startswith(f"{w}, seed 7601"))
        rows = T[i + 1:i + 5]
        assert [r.split()[0] for r in rows] == ["H24", "e1_s7601", "e2_s7601", "e5_s7601"] and len(set(rows)) == 4
        for r in rows:
            assert "{:.2f} [{:.2f}, {:.2f}]".format(*J["numbers"][r.split()[0]][w]["kept"]) in r
        if w in ("START", "7101"):
            assert [int(r.split()[1]) for r in rows][:3] == [0, 0, 1] and int(rows[3].split()[1]) > 1
    said = "\n".join(T)
    i = next(i for i, t in enumerate(T) if t.startswith("LEARNED BY HEART?"))
    pieces = {tuple(t.split(":")[0].split()): int(t.split("|")[2].split("/")[0]) for t in T[i + 1:T.index(next(t for t in T if t.startswith("Falls alone and")))]}
    assert set(J["trained_falls"]["e1_s7601"]) == {"s2"} and "s2" not in J["trained_falls"]["e5_s7601"]
    assert pieces["e2_s7601", "START"] == 1 and pieces["e5_s7601", "START"] > 1 and "MAIN COMPARISON, e5 minus e1: no verdict yet, 3 seeds needed, 1 there" in said
    assert "READING seed 7601: e5 minus e1" in said and "e1 minus e0: not fitted yet: e0" in said and "enough" not in said
    (tmp_path / "family/e2/new.json").write_text("{}")
    with pytest.raises(SystemExit, match="e2_s7601 was not fitted on these pools"):
        run(tmp_path / "out2")
