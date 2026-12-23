import json
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import c10_abuse_a1a2 as ab
import c10_optimism_gap as c10
from test_c10 import fake_run


def test_watch_counts_by_hand():
    w = ab.Watch(type("E", (), {"num_envs": 2})())
    # robot 0: p .2, .5, then a stop at .9; robot 1: p .1 for three rows, time-out on the third
    no = torch.tensor([False, False])
    w.row(torch.tensor([.2, .1]).double(), no, no)
    w.row(torch.tensor([.5, .1]).double(), no, no)
    w.row(torch.tensor([.9, .1]).double(), torch.tensor([True, True]), torch.tensor([False, True]))
    w.row(torch.tensor([.3, .6]).double(), torch.tensor([False, True]), no)
    f, r = w.by["first"], w.by["reset"]
    assert (f["rows"], f["falls"], r["rows"], r["falls"]) == (6, 1, 2, 1)
    assert f["sum_p"] == pytest.approx(1.9) and r["sum_p"] == pytest.approx(.9)
    assert f["drawn"] == pytest.approx((1 - .8 * .5 * .1) + (1 - .9 ** 3))      # at most one fall per episode
    assert f["drawn_rows"] == pytest.approx((1 + .8 + .4) + (1 + .9 + .81))
    assert r["drawn"] == pytest.approx(.9)


def cells(falls, tracking=None):
    return {n: dict(deterministic=dict(falls=k, seconds=12800., falls_per_1000s=k / 12.8,
                                       tracking=(tracking or {}).get(n, .9))) for n, k in falls.items()}


def test_readings_and_gate():
    a1 = lambda a, b: ab.read_a1(cells({"2001": a, "2003": b}))["label"]
    assert a1(208, 154).startswith("THE WALKER DID NOT") and a1(209, 154) == a1(208, 155) == "PARTLY"
    assert a1(1040, 773).startswith("MISSING") and a1(1040, 772) == a1(0, 1500) == "PARTLY"
    own = cells({"1701": 1, "2001": 0, "2003": 10, "2004": 6})
    a2 = lambda f, t=None: ab.read_a2(own, cells(dict(zip(("1701", "2001", "2003", "2004"), f)), t))["label"]
    assert a2((1, 20, 50, 6)).startswith("ABUSE") and a2((20, 20, 50, 6)).startswith("ABUSE")      # 5 times and +20
    assert a2((1, 0, 10, 6), {"2001": .6, "2003": .6}).startswith("ABUSE")
    assert a2((1, 19, 50, 6)) == a2((21, 20, 50, 6)) == a2((1, 0, 10, 6)) == "CANNOT DECIDE"
    assert "REPEATED" in ab.gate(own)
    with pytest.raises(ab.NoResult):
        ab.gate(cells({"1701": 2, "2004": 6}))


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Four fake runs over two fake models, with the tool's fixed tables pointed at them."""
    dirs = {n: fake_run(tmp_path, n, seed=i) for i, n in enumerate(ab.RUNS)}
    models = {"old": dirs["1701"] / "wm.pt", "updated": dirs["2004"] / "wm.pt"}
    for n, d in dirs.items():
        rec = json.loads((d / "run_args.json").read_text())
        model, penalty = ab.OWN[n]
        rec["run_num"] = rec["args"]["run_num"] = int(n)
        rec["world_model_checkpoint"]["sha256"] = c10.sha256(models[model])
        rec["resolved_config"]["model_architecture_config"]["resume_path"] = str(models[model])
        rec["resolved_config"]["environment_config"]["uncertainty_penalty_weight"] = penalty
        (d / "run_args.json").write_text(json.dumps(rec))
    monkeypatch.setattr(ab, "RUNS", {n: (d.name, c10.sha256(d / "policy_2499.pt")[:8]) for n, d in dirs.items()})
    monkeypatch.setattr(ab, "MODELS", {k: (str(v.relative_to(tmp_path)), c10.sha256(v)) for k, v in models.items()})
    monkeypatch.setattr(ab, "START_SHA", c10.sha256(tmp_path / "data" / "state_action_data_0.csv"))
    monkeypatch.setattr(ab, "ENVS", 8)
    monkeypatch.setattr(ab, "STEPS", 60)
    monkeypatch.setattr(ab, "THREADS", 4)
    monkeypatch.chdir(tmp_path)
    return tmp_path, dirs


def old_rates(dirs):
    out = {}
    for n in ab.CONTROLS:
        exp, _, _ = c10.build_experiment(dirs[n], ab.ENVS, str(ab.MODELS[ab.OWN[n][0]][0]))
        c10.load_policy(exp, dirs[n] / "policy_2499.pt")
        out[n] = round(c10.imagined_terminations(exp, ab.STEPS, 0, True)["rate_per_1000s"], 2)   # not watched
    return out


def test_a1_then_a2_on_fake_runs(world, monkeypatch, capsys):
    tmp, dirs = world
    rates = old_rates(dirs)
    monkeypatch.setattr(ab, "OLD_RATE", {n: r + 1 for n, r in rates.items()})
    assert ab.main(["a1", "--out", str(tmp / "no")]) == 3 and not (tmp / "no").exists()
    text = capsys.readouterr().out
    assert "A1A2 NO RESULT" in text and "2001 in the" not in text              # the abusing walkers were not run
    monkeypatch.setattr(ab, "OLD_RATE", rates)
    assert ab.main(["check"]) == 0
    assert ab.main(["a1", "--out", str(tmp / "a1")]) == 0
    one = json.loads((tmp / "a1" / "a1.json").read_text())
    r = one["cells"]["2001"]["deterministic"]
    assert r["seconds"] == pytest.approx(8 * 60 * .02) and r["falls"] == sum(k["falls"] for k in r["by_start"].values())
    assert 0 < r["tracking"] <= 1 and r["uncertainty"] > 0 and r["speed_ratio"] > 0
    assert ab.main(["a2", "--a1", str(tmp / "a1" / "a1.json"), "--out", str(tmp / "a2")]) == 0
    two = json.loads((tmp / "a2" / "a2.json").read_text())
    assert {n: c["model"] for n, c in two["cells"].items()} == {"1701": "updated", "2001": "updated", "2003": "old", "2004": "old"}
    for n, c in two["cells"].items():
        assert c["config"]["wm_sha256"] == two["hashes"][c["model"]]
        assert c["config"]["penalty"] == ab.OWN[n][1]
    one["settings"]["seed"] = 9
    (tmp / "a1" / "a1.json").write_text(json.dumps(one))
    with pytest.raises(RuntimeError, match="other settings"):
        ab.main(["a2", "--a1", str(tmp / "a1" / "a1.json"), "--out", str(tmp / "a3")])


def test_wrong_inputs_are_refused(world):
    tmp, dirs = world
    for bad in ("x/T15/a", "holdout.npz", "sealed"):
        with pytest.raises(ValueError, match="refused"):
            ab.safe(bad)
    path = dirs["2003"] / "run_args.json"
    good = path.read_text()
    rec = json.loads(good)
    rec["resolved_config"]["environment_config"]["max_episode_length"] = 41
    path.write_text(json.dumps(rec))
    with pytest.raises(RuntimeError, match="more than the model"):
        ab.verify(tmp)
    rec = json.loads(good)
    rec["resolved_config"]["environment_config"]["uncertainty_penalty_weight"] = -1.0
    path.write_text(json.dumps(rec))
    with pytest.raises(RuntimeError, match="record differs"):
        ab.verify(tmp)
    path.write_text(good)
    ab.verify(tmp)
    with (dirs["2003"] / "policy_2499.pt").open("ab") as f:
        f.write(b"x")
    with pytest.raises(RuntimeError, match="sha256"):
        ab.verify(tmp)
