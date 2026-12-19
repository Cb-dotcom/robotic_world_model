"""T35 anchor kill test: labels match the verified counts (5 damaged of 15), the statistics, the gates and the fixed rule."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import t35_anchor_feasibility as t  # noqa: E402


def test_labels_are_the_registered_retention_losses():
    lab = t.labels()
    assert len(lab) == 15
    assert sorted(n for n, x in lab.items() if x["damaged"]) == ["F8001", "F8002", "S8003", "UR6001", "UR6003"]
    names, arm = list(lab), [lab[n]["arm"] for n in lab]
    dmg = [lab[n]["damaged"] for n in lab]
    assert t.concordance(np.zeros(15), dmg, arm)[1] == 17               # Frozen 2 x 4 + Shift-only 3 x 3


def test_auroc_spearman_and_exact_nulls():
    assert t.auroc([2, 3], [0, 1]) == 1.0 and t.auroc([1], [1]) == 0.5
    assert abs(t.spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1.0) < 1e-12
    v, dmg = np.arange(6.0), np.array([0, 0, 0, 0, 1, 1], bool)
    assert abs(t.null_auroc(v, dmg) - 1 / 15) < 1e-12                       # only the top pair reaches 1.0
    arm = ["a", "a", "a", "b", "b", "b"]
    dmg2 = np.array([0, 0, 1, 0, 0, 1], bool)
    assert t.concordance(v, dmg2, arm) == (4.0, 4)
    assert abs(t.null_concordance(v, dmg2, arm) - 1 / 9) < 1e-12


def test_gate_means_use_common_row_thresholds():
    u = np.arange(10.0)
    cue = u[::-1].copy()
    drift = np.stack([np.where(u >= 8, 5.0, 1.0), np.ones(10)])
    D = t.gate_means(drift, u, cue, q=0.2)
    assert np.allclose(D["D_hi"], [5, 1]) and np.allclose(D["D_lo"], [1, 1]) and np.allclose(D["D_cue"], [1, 1])
    assert np.allclose(D["D_all"], [1.8, 1])


def test_rule_passes_only_when_damage_sits_on_high_u_rows():
    lab = t.labels()
    names = list(lab)
    dmg = np.array([lab[n]["damaged"] for n in names])
    flat = np.ones(15)
    good = dict(D_hi=np.where(dmg, 3.0, 1.0) + np.linspace(0, 0.1, 15), D_lo=flat, D_all=flat + 0.01 * np.arange(15),
                D_cue=flat[::-1] + 0.01 * np.arange(15))
    r = t.decide(names, good, lab, sel_share=0.3)
    assert r["verdict"] == "PASS" and r["failed"] == [] and r["n_damaged"] == 5
    assert t.decide(names, good, lab, sel_share=0.6)["failed"] == ["C1"]  # over-conservatism kills
    uniform = dict(good, D_all=good["D_hi"].copy())                       # any anchor would do: not an uncertainty use
    assert "P2" in t.decide(names, uniform, lab, sel_share=0.3)["failed"]
    noise = dict(good, D_hi=np.random.default_rng(0).permutation(np.arange(15.0)))
    assert t.decide(names, noise, lab, sel_share=0.3)["verdict"] == "KILL"


def test_refuses_existing_output_and_bad_pins(tmp_path):
    f = tmp_path / "x.pt"
    f.write_bytes(b"not a model")
    rc = t.main(["--t23", str(tmp_path / "logs/p2/a"), "--t28", str(tmp_path / "logs/p2/b"), "--start", str(f),
                 "--h24", str(f), "--norm", str(f), "--out", str(tmp_path)])
    assert rc == 2


def test_worktree_of_keeps_the_worktree_when_logs_p2_is_a_symlink(tmp_path):
    main, wt = tmp_path / "main", tmp_path / "wt" / "t23"
    (main / "logs" / "p2" / "study").mkdir(parents=True)
    (wt / "logs").mkdir(parents=True)
    (wt / "logs" / "p2").symlink_to(main / "logs" / "p2")
    assert t.worktree_of(wt / "logs" / "p2" / "study") == wt


@pytest.mark.parametrize("hi,other,key", [(0.7, 0.6, "P2"), (0.42, 0.32, "P2"), (0.7, 0.65, "P3"), (0.86, 0.81, "P3")])
def test_a_margin_exactly_at_the_threshold_qualifies(hi, other, key):
    a = dict(D_hi=hi, D_all=other if key == "P2" else 0.0, D_cue=other if key == "P3" else 0.0)
    assert t.criteria(a, 14, 0.5)[key]
    a = dict(D_hi=hi - 0.005, D_all=a["D_all"], D_cue=a["D_cue"])               # one AUROC step short
    assert not t.criteria(a, 14, 0.5)[key]


def test_exploratory_never_changes_the_verdict():
    lab = t.labels()
    names = list(lab)
    rng = np.random.default_rng(0)
    drift, u, cue = rng.random((15, 200)), rng.random(200), rng.random(200)
    D = t.gate_means(drift, u, cue)
    before = t.decide(names, D, lab, 0.2)
    e = t.exploratory(names, D, lab, drift, u)
    assert t.decide(names, D, lab, 0.2) == before
    assert e["within_study"]["pairs"] == 2 * 4 + 3 * 6 and e["within_study_arm"]["pairs"] == 2 + 2 + 2
    assert np.allclose(e["D_bot"], drift[:, u <= np.quantile(u, 0.2)].mean(1))
