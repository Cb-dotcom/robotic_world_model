"""T19 verdict: the frozen bar's fields are checked; POSITIVE / NEGATIVE / INCONCLUSIVE follow the rule written before
data (shifted falls U vs F across paired seeds, movement of BOTH arms, nominal retention against START); a pair where
either arm stops walking makes the fall comparison NOT INTERPRETABLE (never a win or a loss); U vs the unchanged START
is reported apart from U vs F; the shifted and nominal parts are named separately; the pilot's numbers fail the
retention margin; refusals for too few pairs, missing policies and unequal exposure."""
import copy
import json
from pathlib import Path
import sys

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import go2_t19_score as s  # noqa: E402

EXPO = 12800.0
PAIRS = [dict(seed=k, F=f"F{k}", U=f"U{k}") for k in (1001, 1002, 1003)]


def pol(falls, speed=0.89, track=0.92, expo=EXPO):
    return dict(falls=falls, exposure_s=expo, speed_ratio=speed, track_per_step=track)


def policies(F=(54, 50, 60), U=(2, 5, 1), Fn=(27, 20, 25), Un=(3, 4, 5), start=(21, 2), u_speed=0.85, u_track=0.90,
             f_speed=0.89, f_track=0.92):
    p = {"START@0.3": pol(start[0]), "START@1": pol(start[1], track=0.95)}
    for k, (f, u, fn, un) in enumerate(zip(F, U, Fn, Un)):
        seed = PAIRS[k]["seed"]
        p[f"F{seed}@0.3"], p[f"U{seed}@0.3"] = pol(f, speed=f_speed, track=f_track), pol(u, speed=u_speed, track=u_track)
        p[f"F{seed}@1"], p[f"U{seed}@1"] = pol(fn, track=0.94), pol(un, track=0.94)
    return p


def test_bar_fields_are_checked():
    assert s.check_bar(copy.deepcopy(s.BAR)) == s.BAR
    bad = []
    b = copy.deepcopy(s.BAR); b.pop("continuity"); bad.append((b, "missing"))
    b = copy.deepcopy(s.BAR); b["shifted"]["extra"] = 1; bad.append((b, "extra"))
    b = copy.deepcopy(s.BAR); b["min_pairs"] = 2; bad.append((b, "min_pairs"))
    b = copy.deepcopy(s.BAR); b["shifted"]["gm_falls_ratio_max"] = 1.2; bad.append((b, "gm_falls_ratio_max"))
    b = copy.deepcopy(s.BAR); b["retention"]["reference"] = "F"; bad.append((b, "reference START"))
    b = copy.deepcopy(s.BAR); b["shifted"]["every_pair_fewer_falls"] = 1; bad.append((b, "type"))
    b = copy.deepcopy(s.BAR); b["retention"] = 3; bad.append((b, "object"))
    b = copy.deepcopy(s.BAR); b["shifted"].pop("track_margin_vs_START"); bad.append((b, "missing"))
    b = copy.deepcopy(s.BAR); b["shifted"]["track_margin_vs_START"] = -0.01; bad.append((b, "margins"))
    for b, m in bad:
        with pytest.raises(s.BarInvalid, match=m):
            s.check_bar(b)


def test_positive():
    v = s.verdict(policies(), PAIRS, s.BAR)
    assert v["outcome"] == "POSITIVE" and v["reasons"] == [] and v["gm_ratio_U_F"] < 0.8
    assert all(r["retention_U"]["kept"] for r in v["pairs"]) and not v["pairs"][0]["retention_F"]["kept"]   # F 27 > 5.5
    assert v["shifted_U_vs_F"]["result"] == v["shifted_U_vs_START"]["result"] == "IMPROVED"
    assert v["nominal_retention"]["result"] == "KEPT" and "OUTCOME: POSITIVE" in s.text(v)


def test_negative_when_updating_does_not_reduce_shifted_falls():
    v = s.verdict(policies(U=(60, 50, 70)), PAIRS, s.BAR)
    assert v["outcome"] == "NEGATIVE" and v["gm_ratio_U_F"] >= 1.0


def test_inconclusive_cases():
    # the pilot's numbers (START nominal 2, U18 nominal 6): the shifted gain is named apart from the lost retention
    v = s.verdict(policies(Un=(6, 6, 6)), PAIRS, s.BAR)
    assert v["outcome"] == "INCONCLUSIVE" and v["reasons"][0] == "shifted U vs F IMPROVED; nominal retention LOST in 3 pairs"
    t = s.text(v)
    assert "SHIFTED x0.30 U vs F (frozen-model PPO): IMPROVED" in t and "NOMINAL retention vs START: LOST in 3 pairs" in t
    v = s.verdict(policies(U=(2, 55, 1)), PAIRS, s.BAR)                          # one pair not fewer
    assert v["outcome"] == "INCONCLUSIVE" and v["shifted_U_vs_F"]["result"] == "UNCLEAR" and v["shifted_U_vs_F"]["fewer_pairs"] == 2
    v = s.verdict(policies(u_speed=0.79), PAIRS, s.BAR)
    assert v["outcome"] == "INCONCLUSIVE" and "movement lost by U1001 (speed)" in v["reasons"][1]
    v = s.verdict(policies(u_track=0.88), PAIRS, s.BAR)                         # track < F 0.92 - 0.030
    assert v["outcome"] == "INCONCLUSIVE" and "U1001 (tracking, tracking_vs_F)" in v["reasons"][1]


def test_both_arms_must_walk():
    # F stops walking (speed 0.70): U's fewer falls are not a win, and F's few falls cannot make a NEGATIVE either
    v = s.verdict(policies(f_speed=0.70), PAIRS, s.BAR)
    assert v["outcome"] == "INCONCLUSIVE" and v["shifted_U_vs_F"]["result"] == "NOT INTERPRETABLE"
    assert "movement lost by F1001 (speed)" in v["reasons"][1] and not v["pairs"][0]["movement"]["kept"]
    v = s.verdict(policies(F=(1, 1, 1), U=(9, 9, 9), f_track=0.80), PAIRS, s.BAR)  # F tracks badly and barely falls
    assert v["outcome"] == "INCONCLUSIVE" and v["gm_ratio_U_F"] > 1 and v["shifted_U_vs_F"]["result"] == "NOT INTERPRETABLE"
    assert "F1001 (tracking)" in v["reasons"][1]


def test_U_vs_START_is_reported_apart_from_U_vs_F():
    # U halves frozen-model PPO's falls but falls more than the unchanged start (21): a win over F, not over START
    v = s.verdict(policies(F=(80, 90, 70), U=(30, 35, 28)), PAIRS, s.BAR)
    assert v["outcome"] == "POSITIVE" and v["shifted_U_vs_START"]["result"] == "NOT IMPROVED"
    assert v["shifted_U_vs_START"]["fewer_pairs"] == 0 and not v["pairs"][0]["fewer_than_START"]
    t = s.text(v)
    assert "U vs F (frozen-model PPO): IMPROVED" in t and "U vs START (unchanged deployed H24A): NOT IMPROVED" in t


def test_zero_falls_use_the_continuity_correction():
    v = s.verdict(policies(U=(0, 0, 0)), PAIRS, s.BAR)
    assert v["pairs"][0]["ratio_U_F"] == pytest.approx(0.5 / 54.5) and v["outcome"] == "POSITIVE"


def test_refusals():
    with pytest.raises(s.BarInvalid, match="pairs"):
        s.verdict(policies(), PAIRS[:2], s.BAR)
    p = policies()
    del p["U1002@1"]
    with pytest.raises(s.BarInvalid, match="no pooled cells"):
        s.verdict(p, PAIRS, s.BAR)
    p = policies()
    p["F1003@0.3"]["exposure_s"] = EXPO / 2
    with pytest.raises(s.BarInvalid, match="exposure differs"):
        s.verdict(p, PAIRS, s.BAR)


def test_cli(tmp_path):
    (tmp_path / "report.json").write_text(json.dumps(dict(label="t", policies=policies(), pairs=PAIRS)))
    (tmp_path / "bar.json").write_text(json.dumps(s.BAR))
    assert s.main(["--report", str(tmp_path / "report.json"), "--bar", str(tmp_path / "bar.json"),
                   "--out", str(tmp_path / "v" / "verdict.json")]) == 0
    assert json.loads((tmp_path / "v" / "verdict.json").read_text())["outcome"] == "POSITIVE"
    b = dict(s.BAR, min_pairs=1)
    (tmp_path / "bad.json").write_text(json.dumps(b))
    assert s.main(["--report", str(tmp_path / "report.json"), "--bar", str(tmp_path / "bad.json"),
                   "--out", str(tmp_path / "v2.json")]) == 3 and not (tmp_path / "v2.json").exists()
