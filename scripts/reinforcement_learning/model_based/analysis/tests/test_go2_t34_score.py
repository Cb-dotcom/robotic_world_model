"""T34 verdict (rule v3): the paired test (T29's R2, cross-checked on T29's own counts) per contrast, the outcome order
(PARTIAL / NOT COMPARABLE / NOT INTERPRETABLE / BENCHMARK NOT REPLICATED / TRADE-OFF / FRESH / OLD BETTER / NOT
DEMONSTRATED), movement guards of both arms at both frictions, practical success vs START and the historical v2 readout
reported apart and never changing the outcome, the pinned rule sha256 covering the rule text AND the bar actually used (a
changed threshold refuses), exactly the six planned blocks (a missing or duplicated block refuses)."""
import copy
import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import go2_t28_score as s28  # noqa: E402
import go2_t34_score as sc  # noqa: E402

SEEDS = tuple(range(9401, 9407))
BLOCKS = [dict(seed=s, A=f"A{s}", B=f"B{s}", C=f"C{s}") for s in SEEDS]
P = lambda falls, speed=0.90, track=0.93: dict(falls=falls, exposure_s=12800.0, speed_ratio=speed, track_per_step=track)
A0, B0, C0 = (8, 13, 7, 2, 8, 9), (8, 12, 9, 7, 10, 8), (1, 1, 0, 1, 1, 0)


def policies(a=A0, b=B0, c=C0, start030=21, nom_a=(5,) * 6, nom_b=(2, 3, 2, 2, 3, 2), nom_c=(2, 3, 1, 2, 3, 1), edit=None):
    p = {"START@0.3": P(start030, 0.89, 0.92), "START@1": P(4, 0.93, 0.958)}
    for i, s in enumerate(SEEDS):
        p[f"A{s}@0.3"], p[f"B{s}@0.3"], p[f"C{s}@0.3"] = P(a[i], 0.88, 0.91), P(b[i], 0.87, 0.91), P(c[i], 0.87, 0.91)
        p[f"A{s}@1"], p[f"B{s}@1"], p[f"C{s}@1"] = P(nom_a[i], 0.93, 0.955), P(nom_b[i], 0.93, 0.955), P(nom_c[i], 0.93, 0.955)
    for k, x in (edit or {}).items():
        p[k].update(x)
    return p


def v(**kw):
    return sc.verdict(policies(**kw), BLOCKS, copy.deepcopy(sc.BAR))


@pytest.mark.parametrize("kw, outcome, why", [
    (dict(), "FRESH DATA ADDS VALUE", "primary Mixed refit vs Old-data refit: x0.30 C BETTER"),
    (dict(b=C0), "NOT DEMONSTRATED", "not evidence that old data suffices"),
    (dict(b=(1, 2, 1, 0, 2, 1)), "NOT DEMONSTRATED", "primary Mixed refit vs Old-data refit: x0.30 NO DECISION"),
    (dict(b=(0,) * 6, c=(0,) * 6), "NOT DEMONSTRATED", "x0.30 NO DECISION"),                 # 0 vs 0 never wins
    (dict(a=(15, 13, 17, 12, 18, 19), b=(0,) * 6, c=(3, 4, 3, 4, 3, 4)), "OLD DATA BETTER", "x0.30 B BETTER"),
    (dict(c=A0), "BENCHMARK NOT REPLICATED", "benchmark Mixed vs Frozen at x0.30 NO DECISION"),
    (dict(nom_b=C0, nom_c=(8, 9, 10, 8, 9, 10)), "TRADE-OFF", "nominal B BETTER"),
    (dict(nom_c=(2, 12, 1, 2, 3, 1)), "FRESH DATA ADDS VALUE", "primary"),                    # retention is practical only
    (dict(start030=0), "FRESH DATA ADDS VALUE", "primary"),                                   # C does not beat START
    (dict(edit={"C9402@0.3": dict(speed_ratio=0.5)}), "NOT INTERPRETABLE", "primary and benchmark"),
    (dict(edit={"B9406@1": dict(track_per_step=0.90)}), "NOT INTERPRETABLE", "in the primary contrast"),   # nominal guard
    (dict(edit={"A9401@0.3": dict(speed_ratio=0.79)}), "NOT INTERPRETABLE", "in the benchmark contrast"),
    (dict(edit={"C9401@0.3": dict(exposure_s=6400.0)}), "NOT COMPARABLE", "unequal exposure")])
def test_readout(kw, outcome, why):
    r = v(**kw)
    assert r["outcome"] == outcome, r["reasons"]
    assert any(why in x for x in r["reasons"]), r["reasons"]


def test_paired_test_reproduces_t29s_numbers():
    """T29's nominal and x0.30 counts (ON = U, OFF = F) give the review's figures (check-output.txt): NO DECISION."""
    x = sc.paired([1, 1, 3, 1, 2, 3], [1, 2, 7, 4, 2, 4], sc.BAR)
    assert x["gm_ratio_U_F"] == pytest.approx(0.645875361850152) and x["t"] == pytest.approx(2.4369999854513806)
    assert x["gm_ci95"] == pytest.approx([0.40727795594556865, 1.024251317694239]) and x["direction"] == "NO DECISION"
    assert x["pooled_ratio_U_F"] == pytest.approx(0.55) and x["t_crit"] == 2.570582
    assert sc.paired([1, 1, 0, 0, 0, 0], [0, 2, 0, 2, 0, 1], sc.BAR)["t"] == pytest.approx(0.9108106716854062)
    same = sc.paired([2] * 6, [5] * 6, sc.BAR)                                   # sd 0: t = +inf, pooled 12 <= 24
    assert same["t"] == math.inf and same["direction"] == "U BETTER"
    assert sc.paired([5] * 6, [6] * 6, sc.BAR)["direction"] == "NO DECISION"     # t = inf but pooled 30 > 0.8 x 36


def test_practical_and_historical_are_separate_from_the_verdict():
    base = v()
    for kw in (dict(start030=0), dict(nom_c=(2, 12, 1, 2, 3, 1)), dict(nom_b=(9, 12, 9, 9, 12, 9))):
        r = v(**kw)
        assert r["outcome"] == base["outcome"] == "FRESH DATA ADDS VALUE"
        assert r["statistical"]["primary"]["shifted"] == base["statistical"]["primary"]["shifted"]
    p = v(start030=0)["practical"]
    assert p["C"]["x030_vs_START"]["result"] == "NOT IMPROVED" and not p["C"]["t28_arm_rule"]["passes"]
    assert v(nom_c=(2, 12, 1, 2, 3, 1))["practical"]["C"]["lost_blocks"] == [9402]
    r = v(b=C0, nom_b=(2, 12, 2, 2, 3, 2))
    assert r["practical"]["B_retention_only"] and not r["practical"]["B"]["t28_arm_rule"]["passes"]
    assert r["historical_v2"]["outcome"] == "OLD DATA SUFFICES" and r["outcome"] == "NOT DEMONSTRATED"   # no equivalence in v3
    assert v()["practical"]["A"]["x030_vs_START"]["result"] == "IMPROVED"
    t = sc.text(r, policies(b=C0, nom_b=(2, 12, 2, 2, 3, 2)))
    assert t.index("T34 OUTCOME: NOT DEMONSTRATED") < t.index("PRACTICAL vs START") < t.index("HISTORICAL rule v2")
    assert "B RETENTION ONLY: True" in t and "95% t interval" in t


def test_partial_lists_incomplete_blocks_and_gives_no_verdict():
    p = policies()
    del p["B9402@1"]
    r = sc.verdict(p, BLOCKS, sc.BAR)
    assert r["outcome"] == "PARTIAL, DESCRIPTIVE ONLY" and r["incomplete"] == [dict(seed=9402, missing=["B9402@1"])]
    assert r["n_blocks"] == 5 and r["statistical"]["primary"]["shifted"]["n"] == 5 and r["practical"] is None
    assert "INCOMPLETE (missing B9402@1); not replaced" in sc.text(r, p)
    with pytest.raises(sc.BarInvalid, match="no START"):
        sc.verdict({k: x for k, x in policies().items() if k != "START@1"}, BLOCKS, sc.BAR)


@pytest.mark.parametrize("blocks", [BLOCKS[:5], BLOCKS[:5] + [BLOCKS[4]], BLOCKS[::-1], [BLOCKS[0]] + BLOCKS[:5],
                                    [dict(BLOCKS[0], B="C9401")] + BLOCKS[1:], BLOCKS + [dict(seed=9407, A="A9407", B="B9407", C="C9407")]],
                         ids=["missing_pair", "duplicate_block", "reordered", "duplicate_first", "wrong_tag", "extra_block"])
def test_exactly_the_six_planned_blocks(blocks):
    with pytest.raises(sc.BarInvalid, match="six distinct planned blocks"):
        sc.verdict(policies(), blocks, sc.BAR)


def test_rule_sha_is_pinned_and_covers_the_bar_actually_used(monkeypatch, capsys, tmp_path):
    h = sc.rule_sha256()
    assert h == sc.RULE_SHA256 and v()["rule_sha256"] == h
    assert sc.main(["--rule-sha"]) == 0 and capsys.readouterr().out == f"T34 RULE sha256 {h}\n"
    changed = [("paired", "pooled_ratio_max", 0.81), ("paired", "continuity", 0.25), ("guard", "speed_min", 0.70),
               ("guard", "track_margin_vs_START", 0.05)]
    for sect, key, val in changed:                                               # the bug: a changed threshold scored under h
        bad = copy.deepcopy(sc.BAR)
        bad[sect][key] = val
        assert sc.rule_sha256(bad) != h
        with pytest.raises(sc.BarInvalid, match="is not the pinned"):
            sc.verdict(policies(), BLOCKS, bad)
    for edit in (lambda b: b["paired"]["t975"].update({"5": 2.0}), lambda b: b["planned_seeds"].__setitem__(0, 9501),
                 lambda b: b["t19"]["shifted"].update(gm_falls_ratio_max=0.9), lambda b: b["readout"].reverse()):
        bad = copy.deepcopy(sc.BAR)
        edit(bad)
        with pytest.raises(sc.BarInvalid, match="is not the pinned"):
            sc.check_bar(bad)
    rep, bar = tmp_path / "report.json", tmp_path / "bar.json"
    rep.write_text(json.dumps(dict(label="t", policies=policies(), blocks=BLOCKS)))
    bad = copy.deepcopy(sc.BAR)
    bad["paired"]["pooled_ratio_max"] = 0.99
    bar.write_text(json.dumps(bad))
    assert sc.main(["--report", str(rep), "--bar", str(bar), "--out", str(tmp_path / "v" / "verdict.json")]) == 3
    assert not (tmp_path / "v").exists()
    monkeypatch.setattr(sc, "RULE", sc.RULE + " ")                               # the module's own text changed
    with pytest.raises(sc.BarInvalid, match="is not the pinned"):
        v()
    assert sc.main(["--rule-sha"]) == 3


def test_bar_survives_json_unchanged():
    assert sc.rule_sha256(json.loads(json.dumps(sc.BAR))) == sc.RULE_SHA256


def test_arm_rule_is_t28s_unchanged():
    """The same counts under go2_t28_score.arm_verdict (A in F's slot, the arm in S's) give the same parts."""
    for kw in (dict(), dict(nom_b=(2, 12, 2, 2, 3, 2)), dict(b=(30, 1, 1, 1, 1, 1)), dict(start030=0),
               dict(edit={"B9401@0.3": dict(speed_ratio=0.5)})):
        p = policies(**kw)
        ours = sc.arm_verdict(p, BLOCKS, "B", sc.BAR)
        theirs = s28.arm_verdict(p, [dict(seed=b["seed"], F=b["A"], S=b["B"]) for b in BLOCKS], "S", s28.BAR)
        for k in ("passes", "shifted_ok", "retention_kept", "lost_blocks"):
            assert ours[k] == theirs[k], (kw, k)
        assert [x.replace("Old-data refit", "Shift-only") for x in ours["reasons"]] == theirs["reasons"]
    assert sc.BAR["t19"] == s28.BAR["t19"] and sc.BAR["joint"] == s28.BAR["joint"]


def test_primary_puts_b_in_the_reference_slot():
    x = v(b=(4, 5, 6, 4, 5, 6))["statistical"]["primary"]
    assert (x["U"], x["F"]) == ("C", "B") and x["shifted"]["F"] == [4, 5, 6, 4, 5, 6] and x["shifted"]["U"] == list(C0)
    assert x["shifted"]["gm_ratio_U_F"] == pytest.approx(((1.5 / 4.5) * (1.5 / 5.5) * (0.5 / 6.5)) ** (1 / 3))


def test_cli_writes_verdict_and_refuses_overwrite(tmp_path):
    rep = tmp_path / "report.json"
    rep.write_text(json.dumps(dict(label="t", policies=policies(), blocks=BLOCKS)))
    bar = tmp_path / "bar.json"
    bar.write_text(json.dumps(sc.BAR))
    assert sc.main(["--report", str(rep), "--bar", str(bar), "--out", str(tmp_path / "v" / "verdict.json")]) == 0
    out = json.loads((tmp_path / "v" / "verdict.json").read_text())
    assert out["outcome"] == "FRESH DATA ADDS VALUE" and out["bar"] == json.loads(bar.read_text())
    assert "T34 OUTCOME" in (tmp_path / "v" / "verdict.txt").read_text()
    with pytest.raises(FileExistsError):
        sc.main(["--report", str(rep), "--bar", str(bar), "--out", str(tmp_path / "v" / "verdict.json")])
    p = policies()
    del p["C9406@0.3"]
    rep.write_text(json.dumps(dict(label="t", policies=p, blocks=BLOCKS)))
    assert sc.main(["--report", str(rep), "--bar", str(bar), "--out", str(tmp_path / "w" / "verdict.json")]) == 4
