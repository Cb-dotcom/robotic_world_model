"""Sprint scorers on made-up counts: all-zero pairs, a clear win, a tie, a trade-off, guards, one missing cell, unequal length, swapped
labels (refused), both-contrast claims, goal 3 on model error first, and the false-positive rate at zero difference."""
import copy
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import go2_sprint_score as sc  # noqa: E402

SEEDS = [7001, 7002, 7003, 7004, 7005, 7006]
PLAN = dict(seeds=SEEDS, exposure_s=dict(new=12800, normal=12800))
MANY, FEW, ZERO = (20, 15, 25, 18, 22, 30), (3, 2, 4, 1, 3, 5), (0,) * 6


def training():
    out = {}
    for s in SEEDS:
        for a, (c, r, p) in sc.TREAT.items():
            out[f"{a}{s}"] = dict(collection=c, recipe=r, penalty=p, policy_sha256=f"pol{a}{s}", wm_sha256=f"wm{'B' if a in 'FG' else a}{s}",
                                  data_sha256=f"data{'B' if a in 'EFG' else a}{s}")
    return out


def report(new=None, normal=None):
    cell = lambda n, h, t=0.93: dict(falls=n, exposure_s=12800, speed_ratio=0.9, track_per_step=t, policy_sha256=h)
    P = {"START@new": cell(40, "start"), "START@normal": cell(4, "start")}
    for i, s in enumerate(SEEDS):
        for a in sc.TREAT:
            P[f"{a}{s}@new"] = cell((new or {}).get(a, MANY)[i], f"pol{a}{s}")
            P[f"{a}{s}@normal"] = cell((normal or {}).get(a, (2,) * 6)[i], f"pol{a}{s}")
    return dict(policies=P, training=training())


def errors(D=0.7, C=1.0):
    wob = (1.0, 1.1, 0.9, 1.05, 0.95, 1.02)
    level = dict(A=1.3, B=1.0, C=C, D=D)
    return dict(metric="tilt", test_sha256="t", training=training(),
                errors={f"{a}{s}": dict(error=level[a] * (w if a == "D" else 1), test_sha256="t") for s, w in zip(SEEDS, wob) for a in level})


def goal(g, rep, **kw):
    return sc.score_job6(PLAN, rep, [g], **kw)["goals"][g]


def test_zero_pairs_count_and_give_no_claim():
    v = sc.score_job6(PLAN, report(dict(B=ZERO, E=ZERO)), [1])
    x = v["goals"][1]["contrasts"]["B vs E"]
    assert x["result"] == "NOT SHOWN" and x["new"]["n"] == 6 and x["new"]["ties"] == 6
    t = sc.text6(v, PLAN)
    assert "GOAL 1: NOT SHOWN" in t and "interval none" in t and "no effect" not in t.lower()
    # some zero pairs beside real ones stay in the test
    assert goal(1, report(dict(B=(0, 0, 1, 0, 0, 1), E=(0, 9, 7, 8, 0, 9))))["contrasts"]["B vs E"]["new"]["n"] == 6


def test_clear_win_tie_and_opposite():
    v = sc.score_job6(PLAN, report(dict(B=FEW)), [1])
    assert v["goals"][1]["claim"] and "GOAL 1: SHOWN" in sc.text6(v, PLAN) and "95 % interval [0." in sc.text6(v, PLAN)
    assert v["goals"][1]["contrasts"]["B vs E"]["new"] == sc.s34.paired(list(FEW), list(MANY), sc.s34.BAR)     # T34's own test
    assert goal(1, report())["contrasts"]["B vs E"]["result"] == "NOT SHOWN"
    assert goal(1, report(dict(E=FEW)))["contrasts"]["B vs E"]["result"] == "NOT SHOWN, OPPOSITE DIRECTION SHOWN"
    x = goal(1, report(dict(B=FEW), dict(B=MANY, E=FEW)))
    assert x["contrasts"]["B vs E"]["result"] == "SHOWN, TRADE-OFF" and not x["claim"]


def test_goal_2_needs_both():
    x = goal(2, report(dict(B=FEW, G=FEW)))
    assert [c["result"] for c in x["contrasts"].values()] == ["SHOWN", "NOT SHOWN"] and not x["claim"]
    assert goal(2, report(dict(B=FEW)))["claim"]


def test_goal_3_model_error_first_then_falls():
    good = report(dict(D=FEW))
    assert goal(3, good, rep5=errors())["claim"]
    for bad in (errors(D=1.0), errors(C=0.7)):                                    # falls alone, or one control alone, are not enough
        x = goal(3, good, rep5=bad)
        assert x["falls_claim"] and not x["claim"]
    assert not goal(3, report(), rep5=errors())["claim"]
    with pytest.raises(sc.Refused, match="--job5"):
        goal(3, good)
    other = errors()
    other["training"][f"D{SEEDS[0]}"]["wm_sha256"] = "elsewhere"
    with pytest.raises(sc.Refused, match="another model"):
        goal(3, good, rep5=other)
    t = sc.text6(sc.score_job6(PLAN, good, [1, 2, 3], errors()), PLAN)
    assert t.index("GOAL 3, model error") < t.index("GOAL 3, falls")


def test_guards_as_in_t34():
    r = report(dict(B=FEW))
    r["policies"][f"E{SEEDS[2]}@normal"]["speed_ratio"] = 0.79
    x = goal(1, r)["contrasts"]["B vs E"]
    assert x["result"] == "NOT INTERPRETABLE" and x["guard_missed"] == [f"E{SEEDS[2]}@normal"]
    v = sc.score_job6(PLAN, report(dict(B=FEW), dict(B=(9, 8, 2, 2, 2, 2))), [1])                  # START 4: at most 8 falls
    assert v["arms"]["B"]["retention"] == "LOST in 1 pairs" and v["arms"]["B"]["lost"] == [SEEDS[0]] and v["goals"][1]["claim"]
    # twice the test length doubles the slack: 1.25 x 4 + 6 = 11
    r, plan = report(dict(B=FEW), dict(B=(11, 12, 2, 2, 2, 2))), dict(PLAN, exposure_s=dict(new=12800, normal=25600))
    for k, c in r["policies"].items():
        c["exposure_s"] = 25600 if k.endswith("normal") else 12800
    assert sc.score_job6(plan, r, [1])["arms"]["B"]["lost"] == [SEEDS[1]]


def swap(r, a, b, what):
    d = r[what]
    for s in SEEDS[:1]:
        for end in ("@new", "@normal") if what == "policies" else ("",):
            d[f"{a}{s}{end}"], d[f"{b}{s}{end}"] = d[f"{b}{s}{end}"], d[f"{a}{s}{end}"]


@pytest.mark.parametrize("a, b", [("B", "E"), ("B", "F"), ("F", "G"), ("D", "C"), ("A", "D")])
@pytest.mark.parametrize("what", ["policies", "training"])
def test_swapped_label_refused(a, b, what):
    r = report(dict(B=FEW))
    swap(r, a, b, what)
    with pytest.raises(sc.Refused, match="another policy file|wrong label"):
        sc.score_job6(PLAN, r, [1, 2, 3], errors())


@pytest.mark.parametrize("edit, why", [
    (lambda r: r["policies"].pop(f"G{SEEDS[5]}@normal"), "missing cells, no verdict: G7006@normal"),
    (lambda r: r["policies"].pop("START@new"), "START@new"),
    (lambda r: r["policies"][f"B{SEEDS[0]}@new"].update(exposure_s=6400), "the plan fixed 12800 s"),
    (lambda r: r["policies"][f"B{SEEDS[0]}@new"].update(falls=2.5), "falls 2.5"),
    (lambda r: r["policies"][f"B{SEEDS[0]}@new"].update(falls=float("nan")), "falls nan"),
    (lambda r: r["training"][f"F{SEEDS[1]}"].update(wm_sha256="x"), "same model as B"),
    (lambda r: r["training"][f"B{SEEDS[1]}"].update(data_sha256=f"dataB{SEEDS[0]}"), "one data set appears|same data set"),
    (lambda r: r["training"].update(B7999={}), "outside the planned blocks")])
def test_refusals(edit, why):
    r = report()
    edit(r)
    with pytest.raises(sc.Refused, match=why):
        sc.score_job6(PLAN, r, [1, 2])
    with pytest.raises(sc.Refused, match="six different seeds"):
        sc.score_job6(dict(PLAN, seeds=SEEDS[:5]), report(), [1])


def test_job5_refuses_a_missing_arm_and_another_test_set():
    r = errors()
    del r["errors"][f"A{SEEDS[3]}"]
    with pytest.raises(sc.Refused, match="no model error of A7004"):
        sc.score_job5(PLAN, r)
    r = errors()
    r["errors"][f"C{SEEDS[3]}"]["test_sha256"] = "u"
    with pytest.raises(sc.Refused, match="another test set"):
        sc.score_job5(PLAN, r)


def test_command_line(tmp_path, capsys):
    f = {k: tmp_path / f"{k}.json" for k in ("plan", "r5", "r6", "bad")}
    bad = copy.deepcopy(report())
    del bad["policies"][f"B{SEEDS[0]}@new"]
    for k, x in dict(plan=PLAN, r5=errors(), r6=report(dict(D=FEW)), bad=bad).items():
        f[k].write_text(json.dumps(x))
    run = lambda *a: sc.main([str(x) for x in a])
    assert run("job5", "--plan", f["plan"], "--report", f["r5"], "--out", tmp_path / "v5.json") == 0
    assert run("job6", "--plan", f["plan"], "--report", f["r6"], "--goals", 1, 2, 3, "--job5", f["r5"], "--out", tmp_path / "v6.json") == 0
    assert "GOAL 3: SHOWN" in (tmp_path / "v6.txt").read_text() and json.loads((tmp_path / "v6.json").read_text())["report_sha256"]
    assert run("job6", "--plan", f["plan"], "--report", f["bad"], "--goals", 1, "--out", tmp_path / "no.json") == 3
    assert not (tmp_path / "no.json").exists() and "REFUSED" in capsys.readouterr().out


def test_false_positive_rate_when_falls_are_few():
    for kw in (dict(mean=0.5, sd=0), dict(mean=3, sd=1.0), dict(mean=0, sd=0, uniform=True)):
        r = sc.simulate(sims=4000, **kw)
        assert r["win"] < 0.035 and r["either"] < 0.065 and r["both"] < 0.01
