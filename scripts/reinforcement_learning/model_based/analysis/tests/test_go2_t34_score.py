"""T34 verdict (rule v2): the statistical verdict from the three paired #19 comparisons (C vs A, B vs A, C vs B) in
their fixed order, practical success vs START reported apart and never changing the verdict, T28's arm rule unchanged in
the practical part (checked against go2_t28_score.arm_verdict), C vs B with B in the reference slot, INCOMPLETE on a
missing cell, the bar guard and the pinned rule sha256."""
import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import go2_t28_score as s28  # noqa: E402
import go2_t34_score as sc  # noqa: E402

SEEDS = (9401, 9402, 9403)
BLOCKS = [dict(seed=s, A=f"A{s}", B=f"B{s}", C=f"C{s}") for s in SEEDS]
P = lambda falls, speed=0.90, track=0.93: dict(falls=falls, exposure_s=12800.0, speed_ratio=speed, track_per_step=track)


def policies(a=(8, 13, 7), b=(8, 12, 9), c=(1, 1, 0), start030=21, nom_b=(2, 3, 2), nom_c=(2, 3, 1), edit=None):
    p = {"START@0.3": P(start030, 0.89, 0.92), "START@1": P(4, 0.93, 0.958)}
    for i, s in enumerate(SEEDS):
        p[f"A{s}@0.3"], p[f"B{s}@0.3"], p[f"C{s}@0.3"] = P(a[i], 0.88, 0.91), P(b[i], 0.87, 0.91), P(c[i], 0.87, 0.91)
        p[f"A{s}@1"], p[f"B{s}@1"], p[f"C{s}@1"] = P(5, 0.93, 0.955), P(nom_b[i], 0.93, 0.955), P(nom_c[i], 0.93, 0.955)
    for k, x in (edit or {}).items():
        p[k].update(x)
    return p


def v(**kw):
    return sc.verdict(policies(**kw), BLOCKS, copy.deepcopy(sc.BAR))


@pytest.mark.parametrize("kw, outcome, why", [
    (dict(), "FRESH DATA ADDS VALUE", "contrast Mixed refit vs Old-data refit at x0.30 IMPROVED"),
    (dict(b=(1, 1, 1), c=(1, 1, 1)), "OLD DATA SUFFICES", "contrast Mixed refit vs Old-data refit at x0.30 NOT IMPROVED"),
    (dict(b=(0, 0, 0), c=(1, 1, 0)), "OLD DATA SUFFICES", "old Old-data refit vs Frozen at x0.30 IMPROVED"),
    (dict(b=(1, 1, 1), c=(1, 1, 1), nom_b=(2, 12, 2)), "OLD DATA SUFFICES", "contrast"),   # retention is practical only
    (dict(b=(2, 1, 1), c=(1, 1, 0)), "UNRESOLVED", "contrast Mixed refit vs Old-data refit at x0.30 UNCLEAR"),
    (dict(b=(8, 0, 0), c=(1, 1, 1)), "UNRESOLVED", "old Old-data refit vs Frozen at x0.30 UNCLEAR"),   # contrast NOT IMPROVED
    (dict(nom_c=(2, 12, 1)), "FRESH DATA ADDS VALUE", "control Mixed refit vs Frozen at x0.30 IMPROVED"),
    (dict(start030=0), "FRESH DATA ADDS VALUE", "contrast"),                                  # C does not beat START
    (dict(c=(8, 12, 9)), "C NOT REPLICATED", "control Mixed refit vs Frozen at x0.30 NOT IMPROVED"),
    (dict(edit={"C9402@0.3": dict(speed_ratio=0.5)}), "C NOT REPLICATED", "control Mixed refit vs Frozen at x0.30 NOT INTERPRETABLE"),
    (dict(edit={"B9402@0.3": dict(speed_ratio=0.5)}), "UNRESOLVED", "contrast Mixed refit vs Old-data refit at x0.30 NOT INTERPRETABLE"),
    (dict(b=(1, 1, 1), c=(1, 1, 1), edit={"B9401@0.3": dict(track_per_step=0.85)}), "UNRESOLVED", "NOT INTERPRETABLE")])
def test_readout(kw, outcome, why):
    r = v(**kw)
    assert r["outcome"] == outcome, r["reasons"]
    assert any(why in x for x in r["reasons"]), r["reasons"]


def test_practical_is_separate_from_the_verdict():
    """START-relative parts are reported, never decide: C below START's bar or losing retention keeps the outcome."""
    base = v()
    for kw in (dict(start030=0), dict(nom_c=(2, 12, 1)), dict(nom_b=(9, 12, 9))):
        r = v(**kw)
        assert r["outcome"] == base["outcome"] == "FRESH DATA ADDS VALUE"
        assert {k: x["shifted"] for k, x in r["statistical"].items()} == {k: x["shifted"] for k, x in base["statistical"].items()}
    p = v(start030=0)["practical"]
    assert p["C"]["x030_vs_START"]["result"] == "NOT IMPROVED" and not p["C"]["t28_arm_rule"]["passes"]
    assert v(nom_c=(2, 12, 1))["practical"]["C"]["lost_blocks"] == [9402]
    r = v(b=(1, 1, 1), c=(1, 1, 1), nom_b=(2, 12, 2))
    assert r["practical"]["B_retention_only"] and not r["practical"]["B"]["t28_arm_rule"]["passes"]
    assert not v()["practical"]["B_retention_only"]
    assert v()["practical"]["A"]["x030_vs_START"]["result"] == "IMPROVED"          # A 8/13/7 vs START 21
    t = sc.text(r, policies(b=(1, 1, 1), c=(1, 1, 1), nom_b=(2, 12, 2)))
    assert t.index("T34 OUTCOME: OLD DATA SUFFICES") < t.index("PRACTICAL vs START") and "B RETENTION ONLY: True" in t


def test_rule_sha_is_pinned_and_covers_text_and_bar(monkeypatch, capsys):
    h = sc.rule_sha256()
    assert sc.main(["--rule-sha"]) == 0 and capsys.readouterr().out == f"T34 RULE sha256 {h}\n"
    assert v()["rule_sha256"] == h
    monkeypatch.setattr(sc, "RULE", sc.RULE + " ")
    assert sc.rule_sha256() != h
    monkeypatch.undo()
    monkeypatch.setitem(sc.BAR["t19"]["shifted"], "gm_falls_ratio_max", 0.81)
    assert sc.rule_sha256() != h


def test_arm_rule_is_t28s_unchanged():
    """The same counts under go2_t28_score.arm_verdict (A in F's slot, the arm in S's) give the same parts."""
    for kw in (dict(), dict(nom_b=(2, 12, 2)), dict(b=(30, 1, 1)), dict(start030=0), dict(edit={"B9401@0.3": dict(speed_ratio=0.5)})):
        p = policies(**kw)
        ours = sc.arm_verdict(p, BLOCKS, "B", sc.BAR)
        theirs = s28.arm_verdict(p, [dict(seed=b["seed"], F=b["A"], S=b["B"]) for b in BLOCKS], "S", s28.BAR)
        for k in ("passes", "shifted_ok", "retention_kept", "lost_blocks"):
            assert ours[k] == theirs[k], (kw, k)
        assert [x.replace("Old-data refit", "Shift-only") for x in ours["reasons"]] == theirs["reasons"]


def test_contrast_puts_b_in_the_reference_slot():
    x = v(b=(4, 5, 6), c=(1, 1, 0))["fresh_vs_old"]
    assert [r["F"] for r in x["pairs"]] == ["B9401", "B9402", "B9403"] and [r["U"] for r in x["pairs"]] == ["C9401", "C9402", "C9403"]
    assert x["shifted"]["gm_ratio"] == pytest.approx(((1.5 / 4.5) * (1.5 / 5.5) * (0.5 / 6.5)) ** (1 / 3))
    assert x["nominal"]["falls_C"] == 6 and x["nominal"]["falls_B"] == 7


def test_incomplete_and_guards():
    p = policies()
    del p["B9402@1"]
    r = sc.verdict(p, BLOCKS, sc.BAR)
    assert r["outcome"] == "INCOMPLETE" and r["missing"] == ["B9402@1"]
    assert sc.verdict(policies(), BLOCKS[:2], sc.BAR)["outcome"] == "INCOMPLETE"
    with pytest.raises(sc.BarInvalid, match="exposure"):
        sc.verdict(policies(edit={"C9401@0.3": dict(exposure_s=6400.0)}), BLOCKS, sc.BAR)
    for bad in (dict(sc.BAR, contrast=dict(sc.BAR["contrast"], reference="A")), dict(sc.BAR, readout=sc.BAR["readout"][::-1]),
                dict(sc.BAR, comparisons=dict(sc.BAR["comparisons"], control=["C", "B"])),
                dict(sc.BAR, t19=dict(sc.BAR["t19"], min_pairs=2))):
        with pytest.raises(sc.BarInvalid):
            sc.check_bar(bad)
    assert sc.BAR["t19"] == s28.BAR["t19"] and sc.BAR["joint"] == s28.BAR["joint"]


def test_cli_writes_verdict_and_refuses_overwrite(tmp_path):
    rep = tmp_path / "report.json"
    rep.write_text(json.dumps(dict(label="t", policies=policies(), blocks=BLOCKS)))
    bar = tmp_path / "bar.json"
    bar.write_text(json.dumps(sc.BAR))
    assert sc.main(["--report", str(rep), "--bar", str(bar), "--out", str(tmp_path / "v" / "verdict.json")]) == 0
    out = json.loads((tmp_path / "v" / "verdict.json").read_text())
    assert out["outcome"] == "FRESH DATA ADDS VALUE" and "T34 OUTCOME" in (tmp_path / "v" / "verdict.txt").read_text()
    with pytest.raises(FileExistsError):
        sc.main(["--report", str(rep), "--bar", str(bar), "--out", str(tmp_path / "v" / "verdict.json")])
