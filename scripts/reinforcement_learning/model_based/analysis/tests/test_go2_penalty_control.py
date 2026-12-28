"""Job 4, penalty control: the partner draw, the three sources in a real small training, and that watching changes nothing. CPU, made-up data."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

MB = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(MB), str(MB / "analysis"), str(Path(__file__).resolve().parent)]
pytest.importorskip("rsl_rl.modules")
torch = pytest.importorskip("torch")

import penalty_control as pc  # noqa: E402
from test_go2_zero import DRIVER, data, restore_go2_class  # noqa: E402,F401


@pytest.mark.parametrize("seed", range(20))
def test_partner_is_another_robot_of_the_same_group_and_everybody_is_used_once(seed):
    g = torch.Generator().manual_seed(seed)
    kind, age = torch.randint(0, 2, (4096,), generator=g), torch.randint(0, 256, (4096,), generator=g)
    kind[0] = 1                                                                # first, so that both sides below see the same robots
    age[kind == 1] = age[kind == 1].clamp(max=150)
    age[0] = 200                                                               # alone in its group
    seen = set()
    for _ in range(5):
        i, alone = pc.partner(kind, age, g)
        edges = lambda a: sum((a >= e).long() for e in pc.AGES)
        assert torch.equal(kind[i], kind) and torch.equal(edges(age[i]), edges(age))
        assert sorted(i.tolist()) == list(range(4096)) and alone.nonzero().tolist() == [[0]]
        seen.add(int(i[5]))
    assert len(seen) > 1
    assert [int(sum(a >= e for e in pc.AGES)) for a in (0, 9, 10, 19, 20, 39, 40, 79, 80, 159, 160, 255)] == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    i, alone = pc.partner(torch.tensor([0, 0, 1]), torch.tensor([9, 10, 9]), g)      # three groups of one
    assert i.tolist() == [0, 1, 2] and bool(alone.all())
    assert pc.partner(torch.zeros(2, dtype=torch.long), torch.zeros(2, dtype=torch.long), g)[0].tolist() == [1, 0]


@pytest.mark.parametrize("seed", range(20))
def test_correlation_inside_the_groups_is_small_for_partners_and_1_for_the_own_value(seed):
    from types import SimpleNamespace as N
    g = torch.Generator().manual_seed(seed)
    kind, age = torch.randint(0, 2, (4096,), generator=g), torch.randint(0, 256, (4096,), generator=g)
    own = pc.group(kind, age) * 10. + torch.rand(4096, generator=g)            # the groups differ a lot: only inside them the partner knows nothing
    s = object.__new__(pc.PenaltySource)
    s.env, s.recorder, s.generator, s.kind, s.factor = N(device="cpu", episode_length_buf=age), N(kind=kind), g, "shuffled", 1.0
    s.alg, s.start = N(transition=N(action_mean=torch.zeros(4096, 12), observations=None)), N(act_inference=lambda o: torch.zeros(4096, 12))
    s._zero()
    for _ in range(10):
        paid = s.paid(own)
    r = lambda: float(s.xy / (s.xx * s.yy).sqrt())
    assert abs(r()) < 0.05 and float(torch.corrcoef(torch.stack([own, paid]))[0, 1]) > 0.99
    keep, pc.partner = pc.partner, lambda *a: (torch.arange(4096), torch.zeros(4096, dtype=torch.bool))
    s._zero(); s.paid(own); pc.partner = keep
    assert r() == pytest.approx(1)


def run(tmp, data, jobs):
    (tmp / "driver.py").write_text(DRIVER)
    P = {}
    for name, extra in jobs.items():
        (tmp / name).mkdir()
        P[name] = subprocess.Popen([sys.executable, str(tmp / "driver.py"), str(MB), str(data / "e16.npz"), str(data / "wm.pt"), str(data / "t16/start_data"),
                                    str(data / "t16/reset_states.npz"), "30", "--record-imagination", *extra], cwd=tmp / name, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, env=dict(os.environ, WANDB_MODE="disabled", CUDA_VISIBLE_DEVICES=""))
    out = {}
    for name, p in P.items():
        text = p.communicate(timeout=300)[0]
        out[name] = (p.returncode, text, next((tmp / name).glob("logs/offline/go2_flat/*_7"), None))
    return out


def test_the_sources_in_a_real_small_training(data, tmp_path):  # noqa: F811
    rows = lambda r, f: [json.loads(x) for x in (r[2] / f).read_text().splitlines()]
    a = run(tmp_path, data, dict(plain=[], own=["--penalty-source", "own"], near=["--penalty-source", "near:3.5"]))
    assert all(x[0] == 0 for x in a.values()), [x[1][-1500:] for x in a.values() if x[0]]
    on = a["own"][2] / "imagination_log.jsonl"
    b = run(tmp_path, data, dict(mix=["--penalty-source", f"shuffled:{on}"], const=["--penalty-source", f"const:{on}"]))
    assert b["const"][0] == 0, b["const"][1][-3000:]
    assert b["mix"][0] == 0, b["mix"][1][-3000:]
    same = lambda x, y, i: all(torch.equal(u, v) for u, v in zip(*(torch.load(z[2] / f"policy_{i}.pt", weights_only=False)["model_state_dict"].values() for z in (x, y))))
    assert same(a["plain"], a["own"], 2)                                       # watching draws nothing and changes nothing
    assert not same(a["own"], b["mix"], 2) and not same(a["own"], a["near"], 2)
    ON, S, N = rows(a["own"], "imagination_log.jsonl"), rows(b["mix"], "imagination_log.jsonl"), rows(a["near"], "imagination_log.jsonl")
    PO, PS, PN = (rows(x, "penalty_log.jsonl") for x in (a["own"], b["mix"], a["near"]))
    # the first update starts from one walker with one seed: same own uncertainty in all, distance to the start walker exactly 0
    assert ON[0]["uncertainty"] == S[0]["uncertainty"] == N[0]["uncertainty"] and PO[0]["near_distance"] == PS[0]["near_distance"] == PN[0]["near_distance"] == 0
    assert all(p["near_distance"] > 0 for p in PO[1:]) and N[0]["penalty_per_step"] == 0
    for n, p in zip(N, PN):
        assert n["penalty_per_step"] == pytest.approx(-0.02 * 3.5 * p["near_distance"], rel=1e-5)
    assert PS[0]["factor"] == 1.0
    for j in range(3):                                                         # paid = factor x own mean, factor = ON now / own before
        assert S[j]["penalty_per_step"] == pytest.approx(-0.02 * PS[j]["factor"] * S[j]["uncertainty"], rel=1e-5)
        if j:
            assert PS[j]["factor"] == pytest.approx(ON[j]["uncertainty"] / S[j - 1]["uncertainty"], rel=1e-5)
    assert all(0 <= p["alone"] < 1 for p in PS)
    assert all(abs(p["group_correlation"]) <= 1 for p in PS)
    C = rows(b["const"], "imagination_log.jsonl")
    for j in range(3):                                                         # every robot pays ON's mean of the same update, from the first one on
        assert C[j]["penalty_per_step"] == pytest.approx(-0.02 * ON[j]["uncertainty"], rel=1e-5)
    assert not same(a["own"], b["const"], 2) and all(p["alone"] == 0 for p in rows(b["const"], "penalty_log.jsonl"))
    assert json.loads((b["mix"][2] / "run_args.json").read_text())["args"]["penalty_source"].startswith("shuffled:")
    assert "penalty_source" not in json.loads((a["plain"][2] / "run_args.json").read_text())["args"]


def test_wrong_sources_stop(data, tmp_path):  # noqa: F811
    r = run(tmp_path, data, dict(x=["--penalty-source", "near:0"], y=["--penalty-source", "donor"]))
    assert r["x"][0] and "weight must be above 0" in r["x"][1] and r["y"][0] and "unknown --penalty-source" in r["y"][1]
