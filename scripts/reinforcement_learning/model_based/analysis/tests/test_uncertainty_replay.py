"""T15 uncertainty replay: known answers (perfect model, identical heads), threshold at the target false-alarm rate,
cache reuse, freeze hash and fresh-read ledger, dev runs never touch fresh episodes, policy actions."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
pytest.importorskip("rsl_rl.modules")

import c0_battery as c0  # noqa: E402
import uncertainty_replay as ur  # noqa: E402
from test_c0_battery import _policy_setup, identity_contract, random_trace, real_model  # noqa: E402

STATS = {k: v.float() for k, v in identity_contract().statistics.items()}


class Perfect:
    """Every head returns the true next state of a linear system s' = A s + B a (normalized = physical here)."""
    prediction_type = "single"

    def __init__(self, A, B, heads=5):
        self.ensemble_size = heads
        self.state_base = self.auxiliary_base = lambda xs, xa: torch.cat([xs[:, -1], xa[:, -1]], -1)
        self.state_heads = [lambda b, xs: (b[:, :45] @ A.T + b[:, 45:] @ B.T, torch.ones(len(b), 45))] * heads
        self.auxiliary_heads = [lambda b, xs: (None, torch.zeros(len(b), 8), torch.zeros(len(b), 1))] * heads

    def reset(self):
        pass


def linear_trace(A, B, T=200, N=4, seed=0):
    tr = random_trace(T=T, N=N, falls=((150, 0), (120, 2)), timeouts=((99, 1),), seed=seed)
    s = torch.from_numpy(tr["state"].copy())
    a = torch.from_numpy(tr["action"])
    nxt = torch.empty_like(s)
    for t in range(T):
        nxt[t] = s[t] @ A.T + a[t] @ B.T
        if t + 1 < T:
            keep = torch.from_numpy(~tr["done"][t])
            s[t + 1] = torch.where(keep[:, None], nxt[t], s[t + 1])
    return dict(tr, state=s.numpy(), next_state=nxt.numpy())


def e2e_trace(T=300, N=24, seed=0):
    falls = tuple((110 + (n % 5) * 12, n) for n in range(0, N, 2))
    timeouts = tuple((250, n) for n in range(1, N, 4))
    return random_trace(T=T, N=N, falls=falls, timeouts=timeouts, seed=seed)


def test_tilt_rate_known_answer():
    g, w = np.array([0.0, 0.0, -9.81]), np.array([1.0, 0.0, 0.0])
    assert ur.tilt_deg(g) == pytest.approx(0.0)
    assert ur.tilt_rate(g, w) == pytest.approx(np.degrees(1.0), rel=1e-3)        # rolling at 1 rad/s from upright
    assert ur.tilt_rate(g, np.array([0.0, 0.0, 1.0])) == pytest.approx(0.0, abs=1e-6)   # yaw does not tilt


def test_perfect_model_gives_zero_error_and_zero_spread():
    torch.manual_seed(0)
    A = torch.eye(45) * 0.9 + torch.randn(45, 45) * 0.01
    B = torch.randn(45, 12) * 0.05
    tr = linear_trace(A, B)
    r = ur.grid_rows(tr, "s", "0" * 64, ("dev", "cal", "fresh"))
    o = np.column_stack([r["t"], r["n"]])
    assert len(o) and (r["outcome"] == "fall").any()
    d = ur.derive(ur.rollout(Perfect(A, B), STATS, tr, o), STATS, 0.02)
    err = ur.errors(d, tr, o, STATS)
    assert np.abs(err["tilt"]).max() < 1e-3 and np.abs(err["ang_vel"]).max() < 1e-4
    assert (d["stock"] == 0).all() and all((d["dis_mean"][c] == 0).all() for c in ur.COMPS)
    assert all(np.abs(d["dis_paths"][c]).max() < 1e-4 for c in ur.COMPS)    # paths = batch rows: float32 noise only


def test_identical_heads_zero_spread_and_unanimous_votes():
    model = real_model()
    for heads in (model.state_heads, model.auxiliary_heads):
        for h in heads[1:]:
            h.load_state_dict(heads[0].state_dict())
    tr = random_trace(T=300, N=4, falls=((200, 0), (250, 2)), timeouts=())
    r = ur.grid_rows(tr, "s", "0" * 64, ("dev", "cal", "fresh"))
    d = ur.derive(ur.rollout(model, STATS, tr, np.column_stack([r["t"], r["n"]])), STATS, 0.02)
    assert (d["stock"] == 0).all()
    for c in ur.COMPS:
        assert (d["dis_mean"][c] == 0).all()                  # one batch row: exactly 0
        assert np.abs(d["dis_paths"][c]).max() < 1e-4          # paths are separate batch rows: float32 BLAS noise only
    rule = dict(tilt_deg=30.0, rate_deg_s=float(np.median(d["rate"][0, 0])))
    for h in ur.STEPS:
        v = ur.additions(d, rule)[f"vote/h{h}"]
        assert set(np.unique(v)) <= {0.0, 1.0} and len(np.unique(v)) == 2      # only 0/5 or 5/5, and both occur


def test_threshold_hits_the_target_false_alarm_rate():
    rng = np.random.default_rng(0)
    for n, target in ((1000, 0.1), (400, 0.05), (37, 0.2)):
        neg = rng.normal(size=n)
        thr = ur.threshold_at_fa(neg, target)
        assert (neg > thr).sum() == int(np.floor(target * n))
    # through the unit machinery: surviving episodes, unit = episode
    rows = dict(t=np.arange(200) % 20, episode=np.repeat([f"s/{i}/0" for i in range(10)], 20), outcome=np.full(200, "timeout"),
                lead=np.full(200, -1), source=np.full(200, "s"), split=np.full(200, "cal"), stride=5)
    score = rng.normal(size=200)
    thr, n_units = ur.thresholds({"x": score}, rows, ["x"], "episode", 0.2)
    U = ur.units(rows, "episode")
    assert n_units == 10 and (ur.unit_max(score, U) > thr["x"]).mean() == pytest.approx(0.2)


def test_cache_reuse_returns_identical_arrays(tmp_path):
    model, tr = real_model(), random_trace()
    o = c0.fall_windows(tr)[0] + np.array([10, 0])
    calls = []

    def fn():
        calls.append(1)
        return ur.rollout(model, STATS, tr, o)

    key = dict(version=ur.CACHE_VERSION, model="m", trace="t", rows="r", actions="recorded")
    a, hit_a = ur.cached_rollout(tmp_path, key, fn)
    b, hit_b = ur.cached_rollout(tmp_path, key, fn)
    assert (hit_a, hit_b) == (False, True) and len(calls) == 1
    assert set(a) == set(b) and all(np.array_equal(a[k], b[k]) for k in a)
    _, hit_c = ur.cached_rollout(tmp_path, dict(key, actions="policy"), fn)
    assert not hit_c and len(calls) == 2


def test_policy_actions_follow_the_imagined_path(tmp_path):
    pl, stats, policy, builder, tr, meta = _policy_setup(tmp_path)
    model = real_model()
    o = c0.fall_windows(tr)[0] + np.array([10, 0])
    rec = ur.rollout(model, STATS, tr, o)
    clo = ur.rollout(model, STATS, tr, o, "policy", policy, builder)
    np.testing.assert_allclose(clo["fed"][0], rec["fed"][0], atol=1e-6)      # step 1: history incl. the recorded action at t
    assert not np.allclose(clo["fed"][1], rec["fed"][1])                      # then the policy acts on its own path


def test_holm_and_logistic():
    assert ur.holm([0.01, 0.04, 0.03, 0.005]).tolist() == [True, False, False, True]
    rng = np.random.default_rng(0)
    X = rng.normal(size=(5000, 2))
    y = (rng.random(5000) < 1 / (1 + np.exp(-(1 + 2 * X[:, 0])))).astype(float)
    m = ur.fit_logistic(X, y, l2=1e-6)
    assert m["w"][1] / m["std"][0] == pytest.approx(2.0, abs=0.25) and abs(m["w"][2] / m["std"][1]) < 0.2
    assert ur.auroc([2, 3], [1, 2]) == pytest.approx(0.875)


def test_branch_set_hook():
    with pytest.raises(NotImplementedError, match="#10"):
        ur.load_branch_set("x.pt", "perturbed")


def test_dev_freeze_fresh_ledger(tmp_path, monkeypatch):
    import analyse_transition_fidelity as fidelity
    pl, stats, policy, builder, _, meta = _policy_setup(tmp_path)
    tr = pl.consistent_policy_trace(e2e_trace(), policy, builder, stats)
    tr["metadata"] = np.array(json.dumps(dict(meta, verified_terminal_rows=int(tr["done"].sum()))))
    model = real_model()
    monkeypatch.setattr(fidelity, "load_model", lambda path: (model, identity_contract()))
    p = tmp_path / "t.npz"
    np.savez(p, **tr)
    wm = tmp_path / "wm.pt"
    wm.write_bytes(b"x")
    tsha = ur.sha256(p)
    ep = c0.episode_index(tr["done"])
    seen = []
    inner = ur.rollout

    def spy(model_, stats_, tr_, origins, *a, **k):
        seen.append(origins.copy())
        return inner(model_, stats_, tr_, origins, *a, **k)

    monkeypatch.setattr(ur, "rollout", spy)
    rep = ur.run_dev(str(wm), [("src", p)], tmp_path / "dev", tmp_path / "cache", actions="policy", n_boot=30, target_fa=0.2)
    touched = np.concatenate(seen)
    assert len(touched) and not any(ur.split_of(tsha, n, ep[t, n]) == "fresh" for t, n in touched)   # dev never reads fresh
    assert rep["policies"]["src"]["checks"]["passed"] and rep["pairs"]["src"]["pairs"] > 0
    assert rep["table"]["src"]["fall_units"] > 0 and "stock+vote/h4" in rep["table"]["src"]
    n_dev_rollouts = len(seen)
    ur.run_dev(str(wm), [("src", p)], tmp_path / "dev2", tmp_path / "cache", actions="policy", n_boot=30, target_fa=0.2)
    assert len(seen) == n_dev_rollouts                                          # second dev run: all from the cache
    assert json.loads((tmp_path / "dev2" / "replay_dev.json").read_text())["table"] == \
        json.loads((tmp_path / "dev" / "replay_dev.json").read_text())["table"]

    cfg = tmp_path / "frozen.json"
    h = ur.freeze(tmp_path / "dev", ["stock+vote/h4", "cue/h8"], cfg, target_fa=0.2)
    assert h == ur.sha256(cfg)
    frozen = json.loads(cfg.read_text())
    assert set(frozen["thresholds"]) == {"stock+vote/h4", "cue/h8", "stock/h4", "stock/h8", "tilt_now"}
    ledger = tmp_path / "ledger.json"
    with pytest.raises(ur.Refused, match="not the frozen config"):
        ur.run_fresh(str(wm), [("src", p)], tmp_path / "f0", tmp_path / "cache", cfg, "0" * 64, ledger)
    assert not ledger.exists()
    res = ur.run_fresh(str(wm), [("src", p)], tmp_path / "f1", tmp_path / "cache", cfg, h, ledger)
    assert set(res["passed"]) == {"stock+vote/h4", "cue/h8"}
    assert len(res["hypotheses"]) == 4 and all("rejected_holm" in x for x in res["hypotheses"])
    with pytest.raises(ur.Refused, match="already read"):
        ur.run_fresh(str(wm), [("src", p)], tmp_path / "f2", tmp_path / "cache", cfg, h, ledger)
    with pytest.raises(FileExistsError):                                       # the frozen config is never overwritten
        ur.freeze(tmp_path / "dev", ["cue/h8"], cfg)
