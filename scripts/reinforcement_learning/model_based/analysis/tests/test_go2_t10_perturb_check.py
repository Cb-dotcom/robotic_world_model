"""#10 fixed-perturbation check: the dev episodes are provably separate from the #17 scoring episodes, round-0 withheld
and forbidden files; the reading rule (thresholds, combination, decision) and the scale rule behave as written."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

AN = Path(__file__).resolve().parents[1]
for p in (str(AN.parent), str(AN), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

import go2_t10_perturb_check as pk  # noqa: E402
import go2_t17_pool_check as pc  # noqa: E402
import go2_t17_select as sel  # noqa: E402
from test_go2_t17_pool_check import build  # noqa: E402

ALL = dict(pk.RULE, dev_frac=1.0)


@pytest.fixture
def pool(tmp_path, monkeypatch):
    root, out = build(tmp_path, monkeypatch)
    chk = tmp_path / "pool_check.json"
    chk.write_text(json.dumps(pc.check_pool(out, root)))
    return root, out, chk


def test_dev_episodes_are_separate_and_split(pool):
    root, out, chk = pool
    eps, proof = pk.dev_episodes(out, chk, root / "r0" / "round0.npz", root / "r0" / "withheld.json",
                                 [("t15_A", str(root / "r0" / "round0.npz"))], rule=ALL)
    assert proof["ok"] and eps and {e["split"] for e in eps} == {"cal", "eval"}
    for e in eps:
        held = json.loads((out / "prepare" / "data" / e["tag"] / "withheld.json").read_text())
        assert (e["env"], e["first"]) not in {(h["env"], h["first"]) for h in held}
        assert e["last"] - e["first"] + 1 >= 40 and e["step_dt"] == 0.02 and e["tag"][0] == "f"
    again, _ = pk.dev_episodes(out, chk, rule=ALL)
    assert again == eps                                                     # the hash rule is deterministic
    few, _ = pk.dev_episodes(out, chk, rule=dict(pk.RULE, dev_frac=0.0))
    assert few == []


def test_the_proof_catches_scoring_and_forbidden_rows(pool, monkeypatch):
    root, out, chk = pool
    eps, proof = pk.dev_episodes(out, chk, forbid=[("pool", str(out / "record" / "f100k1.npz"))], rule=ALL)
    assert not proof["ok"] and proof["forbid_pool_rows"] > 0
    # a finished 41-row episode is withheld (in memory; the E22 check is bypassed for this), then leaks into the dev set
    recs = sel.pool_recordings
    monkeypatch.setattr(sel, "pool_recordings", lambda *a: [r[:4] + ([(0, 0, 40)] if r[0] == "f100k1" else r[4],)
                                                            for r in recs(*a)])
    monkeypatch.setattr(sel, "check_e22", lambda tr, held: None)
    _, proof = pk.dev_episodes(out, chk, rule=ALL)
    assert proof["ok"]                                                                # excluded while it is withheld
    real = sel.training_episodes
    monkeypatch.setattr(sel, "training_episodes", lambda tr, held: real(tr, []))      # withheld episodes leak in
    _, proof = pk.dev_episodes(out, chk, rule=ALL)
    assert not proof["ok"] and proof["scoring_identity"] > 0 and proof["scoring_rows"] > 0


def test_scale_and_threshold_rules():
    assert pk.choose_scale([.01, .02, .04], [.1, .2, .3], 1.0, .25) == .02
    assert pk.choose_scale([.01], [.5], 1.0, .25) is None
    neg = np.arange(100.0)
    t = pk.threshold(neg, 0.10)
    assert (neg > t).mean() <= 0.10
    assert pk.rates(np.array([5., 95.]), np.array([True, False]), t) == (0.0, 1.0)
    m, s = np.zeros((4, 2, 3)), np.ones((4, 2, 3))
    assert pk.healthy_drift(m, s, np.array([1, 0, 0, 1], bool)) == 1.0


def synthetic(n, seed, informative):
    g = np.random.default_rng(seed)
    tilt, vxy = g.gamma(2, 1, n), g.gamma(2, .05, n)
    big = (tilt > np.quantile(tilt, .9)) | (vxy > np.quantile(vxy, .9))
    d = dict(tilt_err=tilt, vxy_err=vxy, episode=np.arange(n) // 10, cue_now=g.random(n), kin_cue=g.random(n),
             cmd=g.random(n), stock=g.random(n) + .3 * big)
    d["perturbed"] = (g.random(n) + 3 * big) if informative else g.random(n)
    return d


def test_reading_decisions():
    good = pk.read(synthetic(4000, 0, True), synthetic(4000, 1, True), dict(pk.RULE, n_boot=200))
    assert good["decision"] == "PASS" and good["gain_over_best_control"] > .5 and good["gain_ci95"][0] > 0
    assert abs(good["scores"]["cue_now"]["eval_fa"] - .1) < .03
    flat = pk.read(synthetic(4000, 0, False), synthetic(4000, 1, False), dict(pk.RULE, n_boot=200))
    assert flat["decision"] == "KEEP_STOCK"


def test_perturbation_touches_only_the_state_trunk():
    torch = pytest.importorskip("torch")
    rsl = pytest.importorskip("rsl_rl.modules")
    from configs.go2_flat_cfg import Go2FlatConfig
    mac = Go2FlatConfig().model_architecture_config
    sd = rsl.SystemDynamicsEnsemble(45, 12, 0, 8, 1, "cpu", ensemble_size=5, history_horizon=mac.history_horizon,
                                    architecture_config=mac.architecture_config).eval()
    base = {k: v.clone() for k, v in sd.state_dict().items()}
    zero = pk.perturbed(sd, 0.0, 0, 1000).state_dict()
    assert all(torch.equal(zero[k], base[k]) for k in base)
    a, b = pk.perturbed(sd, 0.02, 0, 1000).state_dict(), pk.perturbed(sd, 0.02, 1, 1000).state_dict()
    changed = {k for k in base if not torch.equal(a[k], base[k])}
    assert changed and all(k.startswith("state_base.memory.rnn") and "weight" in k for k in changed)
    assert any(not torch.equal(a[k], b[k]) for k in changed)                 # members differ
    assert all(torch.equal(sd.state_dict()[k], base[k]) for k in base)       # the stock model is unchanged
