"""T28 verdict: each updated arm under T23's joint rule unchanged (beats Frozen and START at x0.30, nominal retention in
every block), Mixed vs Shift-only by block, the readout labels in their fixed order, and INCOMPLETE (not a verdict)
whenever a cell is missing."""
import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import go2_t23_score as s23  # noqa: E402
import go2_t28_score as sc  # noqa: E402

SEEDS = (8001, 8002, 8003)
BLOCKS = [dict(seed=s, F=f"F{s}", S=f"S{s}", M=f"M{s}") for s in SEEDS]
P = lambda falls, speed=0.90, track=0.93: dict(falls=falls, exposure_s=12800.0, speed_ratio=speed, track_per_step=track)


def policies(x030_f=(30, 20, 25), x030_s=(2, 3, 1), x030_m=(3, 2, 2), start030=22, nom_s=(3, 4, 2), nom_m=(3, 4, 2), edit=None):
    p = {"START@0.3": P(start030, 0.89, 0.92), "START@1": P(3, 0.93, 0.958)}
    for i, s in enumerate(SEEDS):
        p[f"F{s}@0.3"], p[f"S{s}@0.3"], p[f"M{s}@0.3"] = P(x030_f[i], 0.88, 0.91), P(x030_s[i], 0.87, 0.91), P(x030_m[i], 0.87, 0.91)
        p[f"F{s}@1"], p[f"S{s}@1"], p[f"M{s}@1"] = P(4, 0.93, 0.955), P(nom_s[i], 0.93, 0.955), P(nom_m[i], 0.93, 0.955)
    for k, v in (edit or {}).items():
        p[k].update(v)
    return p


def v(**kw):
    return sc.verdict(policies(**kw), BLOCKS, copy.deepcopy(sc.BAR))


@pytest.mark.parametrize("kw, outcome, why", [
    (dict(), "BOTH PASS", None),
    (dict(nom_s=(20, 2, 20)), "REPAIR SUPPORTED", "Shift-only nominal retention LOST in 2"),     # T23's UR pattern
    (dict(x030_m=(30, 25, 30)), "MIXED TRADE-OFF", "Mixed vs Frozen at x0.30 NOT IMPROVED"),
    (dict(x030_m=(2, 3, 30), nom_s=(20, 2, 2)), "MIXED TRADE-OFF", "Mixed vs Frozen at x0.30 UNCLEAR"),
    (dict(start030=3), "MIXED TRADE-OFF", "Mixed vs START at x0.30"),                         # beats Frozen, not H24A
    (dict(nom_m=(3, 12, 2)), "OTHER", "Mixed nominal retention LOST in 1"),
    (dict(nom_m=(3, 12, 2), nom_s=(20, 2, 20)), "OTHER", "Shift-only nominal retention LOST in 2"),
    (dict(x030_s=(30, 25, 30)), "OTHER", "Shift-only vs Frozen at x0.30 NOT IMPROVED"),        # Mixed passes, Shift-only no gain
    (dict(edit={"M8002@0.3": dict(speed_ratio=0.5)}), "MIXED TRADE-OFF", "NOT INTERPRETABLE")])
def test_readout(kw, outcome, why):
    r = v(**kw)
    assert r["outcome"] == outcome, r["reasons"]
    assert (why is None and r["reasons"] == []) or any(why in x for x in r["reasons"]), r["reasons"]


def test_each_arm_is_t23s_rule_unchanged():
    """With the arm in UR's place, T23's own verdict gives the same x0.30 and retention results."""
    p = policies(nom_s=(20, 2, 20), start030=3)
    for arm in ("S", "M"):
        q = dict(p)
        for b in BLOCKS:
            for f in ("0.3", "1"):
                q[f"FR{b['seed']}@{f}"], q[f"UR{b['seed']}@{f}"] = p[f"{b['F']}@{f}"], p[f"{b[arm]}@{f}"]
            for a in ("FR", "UR", "FN"):
                q[f"{a}{b['seed']}i53@1"] = P(3, 0.93, 0.955)
        t = s23.verdict(q, [dict(seed=b["seed"], FR=f"FR{b['seed']}", UR=f"UR{b['seed']}", FN=f"FN{b['seed']}") for b in BLOCKS],
                        copy.deepcopy(s23.BAR))
        a = sc.arm_verdict(p, BLOCKS, arm, copy.deepcopy(sc.BAR))
        assert a["vs_frozen"] == t["shifted_UR_vs_FR"] and a["vs_start"] == t["shifted_UR_vs_START"]
        assert a["retention"] == t["nominal_retention_UR"] and a["passes"] == (t["outcome"] == "POSITIVE")


def test_mixed_vs_shift_only_by_block():
    r = v(nom_s=(20, 2, 20), nom_m=(3, 4, 2))
    d = r["mixed_vs_shift"]["1"]
    assert [x["falls_M_minus_S"] for x in d["blocks"]] == [-17, 2, -18] and d["falls_M"] == 9 and d["falls_S"] == 42
    assert d["blocks"][0]["ratio_M_S"] == pytest.approx(3.5 / 20.5) and d["fewer_M_blocks"] == 2
    assert r["arms"]["S"]["lost_blocks"] == [8001, 8003] and r["arms"]["M"]["lost_blocks"] == []


def test_incomplete_is_not_a_verdict_and_bar_checks(tmp_path):
    p = policies()
    del p["M8003@1"]
    r = sc.verdict(p, BLOCKS, sc.BAR)
    assert r["outcome"] == "INCOMPLETE" and r["missing"] == ["M8003@1"] and "arms" not in r
    assert sc.verdict(policies(), BLOCKS[:2], sc.BAR)["outcome"] == "INCOMPLETE"
    for bad in (dict(sc.BAR, joint=dict(sc.BAR["joint"], vs_start="UNCLEAR")), dict(sc.BAR, readout=["BOTH PASS"]),
                dict(sc.BAR, t19=dict(sc.BAR["t19"], min_pairs=2)), dict(sc.BAR, extra=1)):
        with pytest.raises(sc.BarInvalid):
            sc.check_bar(copy.deepcopy(bad))
    with pytest.raises(sc.BarInvalid, match="exposure"):
        sc.verdict(policies(edit={"S8001@1": dict(exposure_s=6400.0)}), BLOCKS, sc.BAR)
    rep, bar = tmp_path / "report.json", tmp_path / "bar.json"
    rep.write_text(json.dumps(dict(label="x", policies=p, blocks=BLOCKS)))
    bar.write_text(json.dumps(sc.BAR))
    assert sc.main(["--report", str(rep), "--bar", str(bar), "--out", str(tmp_path / "v" / "verdict.json")]) == 4
    assert json.loads((tmp_path / "v" / "verdict.json").read_text())["outcome"] == "INCOMPLETE"


def test_cli_text(tmp_path, capsys):
    rep, bar = tmp_path / "report.json", tmp_path / "bar.json"
    rep.write_text(json.dumps(dict(label="x", policies=policies(nom_s=(20, 2, 20)), blocks=BLOCKS)))
    bar.write_text(json.dumps(sc.BAR, indent=1))
    assert sc.main(["--report", str(rep), "--bar", str(bar), "--out", str(tmp_path / "v" / "verdict.json")]) == 0
    t = capsys.readouterr().out
    for s in ("SHIFT-ONLY: x0.3 vs Frozen IMPROVED", "nominal retention LOST in 2 pairs; FAIL", "MIXED: x0.3 vs Frozen IMPROVED",
              "MIXED vs SHIFT-ONLY x1: falls M 9 / S 42", "T28 OUTCOME: REPAIR SUPPORTED (Shift-only nominal retention LOST in 2 pairs)"):
        assert s in t, (s, t)
