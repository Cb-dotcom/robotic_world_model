"""T23 verdict: the #19 readout unchanged, the overall outcome needing UR to beat FR and H24A at x0.30 with retention kept,
and the T22 confirmation at 53 updates (FR vs FN), with 'not reproduced' read first."""
import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import go2_t19_score as s19  # noqa: E402
import go2_t23_score as sc  # noqa: E402

SEEDS = (6001, 6002, 6003)
BLOCKS = [dict(seed=s, FR=f"FR{s}", UR=f"UR{s}", FN=f"FN{s}") for s in SEEDS]
P = lambda falls, speed=0.90, track=0.93: dict(falls=falls, exposure_s=12800.0, speed_ratio=speed, track_per_step=track)


def policies(x030_fr=(30, 20, 25), x030_ur=(2, 3, 1), start030=22, nom_ur=(3, 4, 2), early=None, edit=None):
    p = {"START@0.3": P(start030, 0.89, 0.92), "START@1": P(3, 0.93, 0.958)}
    for i, s in enumerate(SEEDS):
        p[f"FR{s}@0.3"], p[f"UR{s}@0.3"] = P(x030_fr[i], 0.88, 0.91), P(x030_ur[i], 0.87, 0.91)
        p[f"FR{s}@1"], p[f"UR{s}@1"] = P(4, 0.93, 0.955), P(nom_ur[i], 0.93, 0.955)
        for a, n in zip(("FR", "UR", "FN"), (early or {}).get(s, (3, 4, 80))):
            p[f"{a}{s}i53@1"] = P(n, 0.93, 0.955)
    for k, v in (edit or {}).items():
        p[k].update(v)
    return p


def v(**kw):
    return sc.verdict(policies(**kw), BLOCKS, copy.deepcopy(sc.BAR))


def test_positive_and_the_19_readout_is_unchanged():
    r = v()
    assert r["outcome"] == "POSITIVE" and r["reasons"] == []
    old = s19.verdict(policies(), [dict(seed=b["seed"], F=b["FR"], U=b["UR"]) for b in BLOCKS], sc.BAR["t19"])
    assert r["t19_readout"] == old and old["outcome"] == "POSITIVE"
    assert r["shifted_UR_vs_FR"]["result"] == r["shifted_UR_vs_START"]["result"] == "IMPROVED"


@pytest.mark.parametrize("kw, outcome, why", [
    (dict(start030=3), "INCONCLUSIVE", "UR vs H24A at x0.30"),                      # beats FR, not unchanged H24A: #19 would say POSITIVE
    (dict(nom_ur=(3, 12, 2)), "INCONCLUSIVE", "retention LOST in 1"),
    (dict(x030_ur=(30, 25, 30)), "NEGATIVE", "UR vs FR at x0.30 NOT IMPROVED"),
    (dict(x030_ur=(2, 30, 1)), "INCONCLUSIVE", "UR vs FR at x0.30 UNCLEAR"),
    (dict(edit={"UR6002@0.3": dict(speed_ratio=0.5)}), "INCONCLUSIVE", "NOT INTERPRETABLE")])
def test_overall_outcomes(kw, outcome, why):
    r = v(**kw)
    assert r["outcome"] == outcome and any(why in x for x in r["reasons"]), r["reasons"]
    if "start030" in kw:
        assert r["t19_readout"]["outcome"] == "POSITIVE"


@pytest.mark.parametrize("early, want", [
    ({}, "EARLY LOSS MOSTLY GONE"),
    ({6001: (3, 4, 5), 6002: (3, 4, 6)}, "EARLY LOSS NOT REPRODUCED"),             # FN keeps retention in 2 of 3
    ({6001: (3, 4, 9)}, "EARLY LOSS MOSTLY GONE"),                                  # FN lost in all 3
    ({s: (20, 4, 80) for s in SEEDS}, "EARLY LOSS REDUCED, NOT GONE"),
    ({6001: (90, 4, 80)}, "NO CLEAR REDUCTION"),
    ({6003: (3, 4, 3)}, "NO CLEAR REDUCTION")])                                     # FN lost in 2, but not fewer in every block
def test_t22_confirmation(early, want):
    r = v(early=early)
    assert r["t22_confirmation"]["result"].startswith(want), r["t22_confirmation"]


def test_a_standing_still_fr_is_never_a_confirmation():
    r = v(edit={"FR6002i53@1": dict(speed_ratio=0.5)})
    assert r["t22_confirmation"]["result"] == "NO CLEAR REDUCTION"


def test_bar_and_exposure_checks():
    for bad in (dict(sc.BAR, early_updates=103), dict(sc.BAR, overall=dict(require_vs_START="UNCLEAR")),
                dict(sc.BAR, confirm=dict(sc.BAR["confirm"], min_kept=4)), dict(sc.BAR, t19=dict(sc.BAR["t19"], min_pairs=2))):
        with pytest.raises(sc.BarInvalid):
            sc.check_bar(copy.deepcopy(bad))
    with pytest.raises(sc.BarInvalid, match="exposure"):
        sc.verdict(policies(edit={"FN6001i53@1": dict(exposure_s=6400.0)}), BLOCKS, sc.BAR)


def test_cli_text(tmp_path, capsys):
    rep, bar = tmp_path / "report.json", tmp_path / "bar.json"
    rep.write_text(json.dumps(dict(label="x", policies=policies(start030=3), blocks=BLOCKS)))
    bar.write_text(json.dumps(sc.BAR))
    assert sc.main(["--report", str(rep), "--bar", str(bar), "--out", str(tmp_path / "v" / "verdict.json")]) == 0
    t = capsys.readouterr().out
    for s in ("SHIFTED x0.3 UR vs FR", "SHIFTED x0.3 UR vs START (unchanged H24A): UNCLEAR", "#19 READOUT (unchanged rule): POSITIVE",
              "T23 OUTCOME: INCONCLUSIVE", "EARLY DIAGNOSTIC, 53 updates", "T22 CONFIRMATION (FR vs FN at 53 updates): EARLY LOSS MOSTLY GONE"):
        assert s in t, s
