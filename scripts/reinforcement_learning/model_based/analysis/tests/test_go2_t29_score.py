"""T29 scorer (CPU, synthetic): R2 in both directions, ties and zero counts, the pooled condition, guards, trade-off,
partial / unequal-exposure refusal of a verdict, the descriptive retention and START comparisons, the pinned rule hash."""
import json
import math
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import go2_t29_score as S  # noqa: E402

PAIRS = [dict(block=k, seed=2900 + k, ON=f"ON{2900 + k}", OFF=f"OFF{2900 + k}") for k in range(1, 7)]


def cell(falls, speed=0.88, track=0.92, expo=12800.0):
    return dict(falls=falls, exposure_s=expo, speed_ratio=speed, track_per_step=track)


def pol(on_nom, off_nom, on_x=None, off_x=None, start=(19, 4)):
    on_x, off_x = on_x or [1] * 6, off_x or [1] * 6
    p = {"START@0.3": cell(start[0]), "START@1": cell(start[1])}
    for k, pr in enumerate(PAIRS):
        p[f"{pr['ON']}@1"], p[f"{pr['OFF']}@1"] = cell(on_nom[k]), cell(off_nom[k])
        p[f"{pr['ON']}@0.3"], p[f"{pr['OFF']}@0.3"] = cell(on_x[k]), cell(off_x[k])
    return p


def test_rule_hash_is_pinned_and_covers_the_numbers(monkeypatch):
    h = S.rule_sha256()
    assert len(h) == 64 and h == S.rule_sha256()
    monkeypatch.setitem(S.FROZEN, "pooled_ratio_max", 0.81)
    assert S.rule_sha256() != h


def test_on_better_six_blocks_is_confirmed_with_interval():
    v = S.verdict(pol([0, 2, 4, 1, 2, 3], [5, 12, 17, 9, 10, 14]), PAIRS)
    assert v["outcome"] == "CONFIRMED" and v["scientific"] and v["n_blocks"] == 6
    pr = v["primary"]
    assert pr["on_better"] and not pr["off_better"] and pr["t_crit"] == 2.570582 and pr["pooled_ON"] == 12 and pr["pooled_OFF"] == 67
    d = [math.log((b + .5) / (a + .5)) for a, b in zip([0, 2, 4, 1, 2, 3], [5, 12, 17, 9, 10, 14])]
    m = sum(d) / 6
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / 5)
    assert abs(pr["t"] - m / (sd / math.sqrt(6))) < 1e-12 and abs(pr["gm_ratio_ON_OFF"] - math.exp(-m)) < 1e-12
    lo, hi = pr["gm_ci95"]
    assert lo < pr["gm_ratio_ON_OFF"] < hi < 1
    assert v["practical"]["retention_kept_blocks"] == dict(ON=6, OFF=1)    # bar 1.25 x 4 + 3 = 8: OFF 5 kept
    assert "CONFIRMED" in S.text(v) and "LIMITATION" in S.text(v)


def test_off_better_is_reversed():
    v = S.verdict(pol([5, 12, 17, 9, 10, 14], [0, 2, 4, 1, 2, 3]), PAIRS)
    assert v["outcome"] == "REVERSED" and v["primary"]["off_better"]


@pytest.mark.parametrize("on, off", [([0] * 6, [0] * 6), ([3] * 6, [3] * 6), ([2, 0, 1, 3, 0, 2], [2, 0, 1, 3, 0, 2])])
def test_ties_and_zero_counts_never_win(on, off):
    v = S.verdict(pol(on, off), PAIRS)
    assert v["outcome"] == "NOT CONFIRMED" and v["primary"]["direction"] == "NO DECISION" and v["primary"]["ties"] == 6
    S.text(v)


def test_constant_shift_with_zero_sd_is_decided_by_the_sign():
    v = S.verdict(pol([1] * 6, [7] * 6), PAIRS)       # d identical in every block: t = +inf
    assert v["primary"]["t"] == math.inf and v["outcome"] == "CONFIRMED"


def test_pooled_condition_can_block_a_significant_t():
    # every block ON one fewer, but pooled ON 54 > 0.80 x 60
    v = S.verdict(pol([9] * 5 + [9], [10] * 5 + [10]), PAIRS)
    assert v["primary"]["t"] == math.inf and not v["primary"]["on_better"] and v["outcome"] == "NOT CONFIRMED"


def test_x030_trade_off_and_guards():
    good_on, good_off = [0, 2, 4, 1, 2, 3], [5, 12, 17, 9, 10, 14]
    v = S.verdict(pol(good_on, good_off, on_x=[5, 6, 7, 5, 6, 8], off_x=[0, 1, 0, 1, 0, 1]), PAIRS)
    assert v["outcome"] == "TRADE-OFF" and v["secondary"]["off_better"]
    p = pol(good_on, good_off)
    p["OFF2903@1"]["speed_ratio"] = 0.79                                   # a nominal guard miss, even by OFF
    assert S.verdict(p, PAIRS)["outcome"] == "NOT INTERPRETABLE"
    p = pol(good_on, good_off)
    p["ON2904@0.3"]["track_per_step"] = 0.92 - 0.031                       # ON misses the x0.30 guard
    assert S.verdict(p, PAIRS)["outcome"] == "ON BETTER AT NOMINAL, X0.30 NOT INTERPRETABLE"
    p = pol(good_on, good_off)
    p["ON2904@0.3"]["track_per_step"] = 0.92 - 0.030                       # at the margin: kept
    assert S.verdict(p, PAIRS)["outcome"] == "CONFIRMED"


@pytest.mark.parametrize("key,bad,edge", [("speed_ratio", 0.79, 0.80), ("track_per_step", 0.889, 0.92 - 0.030)])
@pytest.mark.parametrize("on_x,expected_at_edge", [(None, "CONFIRMED"), ([5, 6, 7, 5, 6, 8], "TRADE-OFF")])
def test_off_only_shift_guard_precedes_cross_surface_verdict(key, bad, edge, on_x, expected_at_edge):
    p = pol([0, 2, 4, 1, 2, 3], [5, 12, 17, 9, 10, 14], on_x=on_x)
    p["OFF2903@0.3"][key] = bad
    v = S.verdict(p, PAIRS)
    assert v["primary"]["on_better"] and v["guards_ON"]["0.3"] and not v["guards"]["0.3"]
    assert v["outcome"] == "ON BETTER AT NOMINAL, X0.30 NOT INTERPRETABLE"
    p["OFF2903@0.3"][key] = edge
    assert S.verdict(p, PAIRS)["outcome"] == expected_at_edge


def test_partial_blocks_are_descriptive_and_exposure_must_match():
    p = pol([0, 2, 4, 1, 2, 3], [5, 12, 17, 9, 10, 14])
    del p["OFF2906@0.3"]
    v = S.verdict(p, PAIRS)
    assert v["outcome"] == "PARTIAL, DESCRIPTIVE ONLY" and not v["scientific"] and v["n_blocks"] == 5
    assert v["incomplete"] == [dict(block=6, seed=2906, missing=["OFF2906@0.3"])] and v["primary"]["on_better"]
    assert "INCOMPLETE" in S.text(v)
    v = S.verdict(pol([0] * 6, [1] * 6), PAIRS[:5])                       # a plan with fewer blocks is never a verdict
    assert v["outcome"] == "PARTIAL, DESCRIPTIVE ONLY"
    p = pol([0, 2, 4, 1, 2, 3], [5, 12, 17, 9, 10, 14])
    p["ON2902@1"]["exposure_s"] = 12000.0
    assert S.verdict(p, PAIRS)["outcome"] == "NOT COMPARABLE"
    with pytest.raises(S.ScoreInvalid, match="START"):
        S.verdict({k: v for k, v in p.items() if not k.startswith("START@1")}, PAIRS)
    with pytest.raises(S.ScoreInvalid, match="distinct"):
        S.verdict(p, PAIRS + PAIRS[:1])


def test_descriptive_start_comparisons():
    v = S.verdict(pol([0, 2, 9, 1, 2, 3], [5, 12, 17, 9, 10, 14], on_x=[0, 1, 0, 1, 0, 1], off_x=[4, 3, 0, 2, 19, 1]), PAIRS)
    ret = v["practical"]["retention_kept_blocks"]
    assert ret == dict(ON=5, OFF=1) and v["blocks"][2]["retention"]["ON"] == dict(falls=False, speed=True, tracking=True, kept=False)
    xs = v["practical"]["x030_vs_START"]
    assert xs["ON"]["result"] == "IMPROVED" and xs["OFF"]["result"] == "NOT IMPROVED"      # OFF 19 = START in block 5
    assert v["pooled"]["1"]["START"]["per_1000s"] == 1000 * 4 / 12800


def test_cli_writes_the_verdict_of_a_launch_folder(tmp_path, capsys):
    (tmp_path / "report").mkdir()
    (tmp_path / "report" / "report.json").write_text(json.dumps(dict(policies=pol([0, 2, 4, 1, 2, 3], [5, 12, 17, 9, 10, 14]))))
    (tmp_path / "launch_manifest.json").write_text(json.dumps(dict(settings=dict(t29=dict(pairs=[dict(p, model="m") for p in PAIRS])))))
    assert S.main(["--launch", str(tmp_path), "--out", str(tmp_path / "v" / "verdict.json")]) == 0
    v = json.loads((tmp_path / "v" / "verdict.json").read_text())
    assert v["outcome"] == "CONFIRMED" and len(v["report_sha256"]) == 64
    assert S.main(["--launch", str(tmp_path), "--out", str(tmp_path / "v" / "verdict.json")]) == 3       # never overwritten
    capsys.readouterr()
    assert S.main(["--rule-sha"]) == 0 and capsys.readouterr().out.strip() == f"T29 RULE sha256 {S.rule_sha256()}"
