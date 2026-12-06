"""T20 (#20): arm matching (run_args) and the on / off / donor scorer under the proposed rule."""
import copy
import json
from pathlib import Path
import sys

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import go2_t20_match as m  # noqa: E402
import go2_t20_score as ts  # noqa: E402
from pre_reset_transitions import sha256  # noqa: E402
from test_go2_d8_match import lane as d8_lane, HEAD  # noqa: E402
from test_go2_d8_qualify_score import cell, policies, ENVS, STEPS  # noqa: E402

SEEDS = [2001, 2002, 2003]


# ---------------------------------------------------------------- run_args match

def run(seed, weight, run_num, trace, bank=None):
    r = d8_lane("h" * 64, run_num)
    r["seed"] = r["args"]["seed"] = seed
    r["resolved_config"]["environment_config"]["uncertainty_penalty_weight"] = weight
    r["args"].update(t20_trace=trace, t20_trace_envs=512, t20_donor_bank=bank,
                     t20_donor_bank_sha256=None if bank is None else "b" * 64, t20_donor_block=None if bank is None else 10)
    return r


EXPECT = dict(head=HEAD, task="go2_flat", mode="paper_warm", init_policy_sha256="p" * 64, wm_sha256="h" * 64,
              startup_resets_sha256="r" * 64, startup_reset_share=0.12, max_iterations=300, rsl_rl_commit="c" * 40,
              t20_trace_envs=512, seeds=SEEDS, donor_bank_sha256="b" * 64)


def arms():
    pairs = [(run(s, -1.0, f"520{k}", f"/t/on{s}"), run(s, 0.0, f"521{k}", f"/t/off{s}")) for k, s in enumerate(SEEDS)]
    don = (run(SEEDS[0], -1.0, "5221", "/t/don", bank=f"/t/on{SEEDS[0]}"), pairs[0][0])
    return pairs, don


def test_matched_arms_pass():
    pairs, don = arms()
    assert m.check(pairs, don, EXPECT) == []


def test_each_mismatch_is_caught():
    cases = []
    p, d = arms(); p[1][1]["resolved_config"]["environment_config"]["uncertainty_penalty_weight"] = -1.0
    cases.append((p, d, "penalty weight"))
    p, d = arms(); p[0][1]["seed"] = 9; cases.append((p, d, "seeds"))
    p, d = arms(); p[2][1]["resolved_config"]["policy_training_config"]["max_iterations"] = 299
    cases.append((p, d, "max_iterations"))
    p, d = arms(); p[0][1]["runtime"]["gpu"] = "other"; cases.append((p, d, "differs outside the penalty"))
    p, d = arms(); p[0][1]["args"]["t20_donor_bank"] = "/t/x"; cases.append((p, d, "has a donor bank"))
    p, d = arms(); p[1][0]["git"]["dirty"] = True; cases.append((p, d, "dirty True"))
    p, d = arms(); p[0][0]["world_model_checkpoint"]["sha256"] = "x" * 64; cases.append((p, d, "wm_sha256"))
    p, d = arms(); d[0]["args"]["t20_donor_bank_sha256"] = "z" * 64; cases.append((p, d, "bank digest"))
    p, d = arms(); d[0]["args"]["t20_donor_bank"] = "/t/on2002"; cases.append((p, d, "not the paired"))
    p, d = arms(); d[0]["data_config"] = {"x": 1}; cases.append((p, d, "outside the donor settings"))
    p, d = arms(); cases.append((p[:2], d, "2 pairs"))
    for pairs, don, text in cases:
        probs = m.check(pairs, don, EXPECT)
        assert any(text in x for x in probs), (text, probs)


def test_match_cli(tmp_path):
    pairs, don = arms()
    args = []
    for k, (on, off) in enumerate(pairs):
        for name, r in ((f"on{k}", on), (f"off{k}", off)):
            (tmp_path / f"{name}.json").write_text(json.dumps(r))
        args += ["--pair", str(tmp_path / f"on{k}.json"), str(tmp_path / f"off{k}.json")]
    (tmp_path / "don.json").write_text(json.dumps(don[0]))
    (tmp_path / "e.json").write_text(json.dumps(EXPECT))
    assert m.main(args + ["--donor", str(tmp_path / "don.json"), str(tmp_path / "on0.json"), "--expect", str(tmp_path / "e.json")]) == 0
    assert m.main(args[:3] + ["--expect", str(tmp_path / "e.json")]) == 1          # one pair for three seeds


# ---------------------------------------------------------------- scorer

RULE = dict(json.loads(ts.RULE_FILE.read_text())["score"], envs=ENVS, steps=STEPS)
TAGS = [f"{a}{s}" for a in ("ON", "OFF") for s in SEEDS] + ["DON2001", "S2E"]


def build(tmp_path, f030, f100=None, kw030=None, tags=TAGS):
    tmp_path.mkdir(parents=True, exist_ok=True)
    ck = policies(tmp_path, tags)
    dirs = {}
    for cond, falls, kw in (("0.3", f030, kw030 or {}), ("1.0", f100 or {}, {})):
        d = tmp_path / f"x{cond}" / "eval"
        for t in tags:
            for s in RULE["conditions"][cond]:
                n = falls.get(t, 2)
                assert cell(d, t, s, n, ck[t], friction=float(cond), startup_falls=n, **kw.get(t, {})) == n
        dirs[cond] = d
    return dirs, {t: sha256(ck[t]) for t in tags}


def falls(on, off, don=8, s2=3):
    f = {f"ON{s}": x for s, x in zip(SEEDS, on)}
    f.update({f"OFF{s}": x for s, x in zip(SEEDS, off)}, DON2001=don, S2E=s2)
    return f


def test_penalty_helps_and_donor_specific(tmp_path):
    dirs, exp = build(tmp_path, falls([2, 2, 2], [6, 7, 6]))
    res = ts.score(dirs, RULE, exp)
    assert res["0.3"]["arms"]["ON"]["falls"] == 12 and res["0.3"]["arms"]["OFF"]["falls"] == 38
    r = ts.readout(res, RULE)
    assert r["verdict"] == "PENALTY HELPS" and r["donor"]["verdict"] == "UNCERTAINTY-SPECIFIC"
    assert "within_40_rows" in res["0.3"]["arms"]["ON"]["startup"]


def test_two_of_three_pairs_is_no_clear_difference(tmp_path):
    dirs, exp = build(tmp_path, falls([1, 1, 7], [6, 6, 6]))
    assert ts.readout(ts.score(dirs, RULE, exp), RULE)["verdict"] == "NO CLEAR DIFFERENCE"


def test_movement_lost_and_nominal_not_retained(tmp_path):
    dirs, exp = build(tmp_path / "a", falls([2, 2, 2], [6, 6, 6]), kw030={"ON2002": dict(speed=0.7)})
    assert ts.readout(ts.score(dirs, RULE, exp), RULE)["verdict"] == "MOVEMENT NOT KEPT (ON)"
    dirs, exp = build(tmp_path / "b", falls([2, 2, 2], [6, 6, 6]), f100=falls([9, 9, 9], [1, 1, 1]))
    assert ts.readout(ts.score(dirs, RULE, exp), RULE)["verdict"] == "PENALTY HELPS AT x0.3 ONLY"


def test_penalty_hurts_size_effect_and_no_donor(tmp_path):
    dirs, exp = build(tmp_path / "a", falls([7, 6, 6], [1, 2, 2], don=1))
    r = ts.readout(ts.score(dirs, RULE, exp), RULE)
    assert r["verdict"] == "PENALTY HURTS" and r["donor"]["verdict"] == "NO CLEAR DIFFERENCE"
    dirs, exp = build(tmp_path / "b", falls([6, 6, 6], [6, 6, 6], don=2))
    assert ts.readout(ts.score(dirs, RULE, exp), RULE)["donor"]["verdict"] == "SIZE EFFECT"
    dirs, exp = build(tmp_path / "c", falls([2, 2, 2], [6, 6, 6]), tags=[t for t in TAGS if t != "DON2001"])
    assert ts.readout(ts.score(dirs, RULE, exp), RULE)["donor"] is None


def test_cli_hashes_and_invalid_cells(tmp_path):
    dirs, exp = build(tmp_path, falls([2, 2, 2], [6, 6, 6]))
    rule = tmp_path / "rule.json"
    rule.write_text(json.dumps(dict(score=RULE)))
    base = ["--cells", "0.30", str(dirs["0.3"]), "--cells", "1", str(dirs["1.0"]), "--rule", str(rule)]
    out = tmp_path / "s.json"
    assert ts.main(base + [f"--expect={t}={h}" for t, h in exp.items()] + ["--out", str(out)]) == 0
    j = json.loads(out.read_text())
    assert j["readout"]["verdict"] == "PENALTY HELPS" and j["rule_sha256"] == sha256(rule)
    bad = dict(exp, OFF2002="0" * 64)
    assert ts.main(base + [f"--expect={t}={h}" for t, h in bad.items()] + ["--out", str(tmp_path / "b.json")]) == 3
    with pytest.raises(FileExistsError):
        ts.main(base + [f"--expect={t}={h}" for t, h in exp.items()] + ["--out", str(out)])
