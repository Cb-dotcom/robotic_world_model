"""T15 uncertainty replay: known answers (perfect model, identical heads), threshold at the target false-alarm rate,
cache reuse, freeze hash and fresh-read ledger, dev runs never touch fresh episodes, policy actions."""
import copy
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


def policy_trace(tmp_path, seed=0):
    pl, stats, policy, builder, _, meta = _policy_setup(tmp_path)
    tr = pl.consistent_policy_trace(e2e_trace(seed=seed), policy, builder, stats)
    tr["metadata"] = np.array(json.dumps(dict(meta, verified_terminal_rows=int(tr["done"].sum()))))
    return tr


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


def test_branch_set_rejects_unknown_kind():
    with pytest.raises(ValueError, match="branch set"):
        ur.load_branch_set("x.pt,y.pt", "perturbed")


def test_dev_freeze_fresh_ledger(tmp_path, monkeypatch):
    import analyse_transition_fidelity as fidelity
    tr = policy_trace(tmp_path)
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
    h = ur.freeze(tmp_path / "dev", ["stock+vote/h4", "cue/h8"], cfg, target_fa=0.2, fresh_sources=[f"src={tsha}"])
    assert h == ur.sha256(cfg)
    frozen = json.loads(cfg.read_text())
    assert set(frozen["thresholds"]) == {"stock+vote/h4", "cue/h8", "stock/h4", "stock/h8", "tilt_now"}
    assert frozen["read_before_fresh"][tsha]["splits"] == ["cal", "dev"] and frozen["fa_tolerance"] == 0.02
    assert frozen["planned_fresh_sources"]["src"]["kind"] == "fresh split of a dev trace"
    ledger = tmp_path / "ledger.json"
    with pytest.raises(ur.Refused, match="not the frozen config"):
        ur.run_fresh(str(wm), [("src", p)], tmp_path / "f0", tmp_path / "cache", cfg, "0" * 64, ledger)
    assert not ledger.exists()
    res = ur.run_fresh(str(wm), [("src", p)], tmp_path / "f1", tmp_path / "cache", cfg, h, ledger)
    assert set(res["passed"]) == {"stock+vote/h4", "cue/h8"}
    assert len(res["hypotheses"]) == 4 and all("rejected_holm" in x for x in res["hypotheses"])
    assert set(res["fa_check"]["cue/h8"]) == {"src"} and "FA LIMIT cue/h8 [src]" in (tmp_path / "f1" / "replay_fresh.txt").read_text()
    with pytest.raises(ur.Refused, match="already read"):
        ur.run_fresh(str(wm), [("src", p)], tmp_path / "f2", tmp_path / "cache", cfg, h, ledger)
    with pytest.raises(FileExistsError):                                       # the frozen config is never overwritten
        ur.freeze(tmp_path / "dev", ["cue/h8"], cfg, fresh_sources=[f"src={tsha}"])
    with pytest.raises(ValueError, match="planned fresh sources"):
        ur.freeze(tmp_path / "dev", ["cue/h8"], tmp_path / "nofresh.json")


def test_fresh_read_refuses_old_copied_or_missing_sources_and_enforces_the_fa_limit(tmp_path, monkeypatch):
    import analyse_transition_fidelity as fidelity
    tr = policy_trace(tmp_path)
    model = real_model()
    monkeypatch.setattr(fidelity, "load_model", lambda path: (model, identity_contract()))
    p, wm, cache = tmp_path / "t.npz", tmp_path / "wm.pt", tmp_path / "cache"
    np.savez(p, **tr)
    wm.write_bytes(b"x")
    copy_ = tmp_path / "copy.npz"                                # same episodes, other file (other metadata -> other sha256)
    meta = json.loads(str(tr["metadata"]))
    np.savez(copy_, **dict(tr, metadata=np.array(json.dumps(dict(meta, note="re-saved")))))
    tsha, csha = ur.sha256(p), ur.sha256(copy_)
    assert tsha != csha
    ur.run_dev(str(wm), [("src", p)], tmp_path / "dev", cache, actions="policy", n_boot=20, target_fa=0.2)
    fr = lambda cfg, h, traces, out, fresh=(), ledger="ledger.json": ur.run_fresh(
        str(wm), traces, tmp_path / out, cache, cfg, h, tmp_path / ledger, fresh_traces=fresh)
    # 1. a dev-read trace given whole as a fresh trace
    c1 = tmp_path / "c1.json"
    h1 = ur.freeze(tmp_path / "dev", ["cue/h8"], c1, target_fa=0.2, fresh_sources=[f"src={tsha}"])
    with pytest.raises(ur.Refused, match="only its hashed fresh split"):
        fr(c1, h1, [("src", p)], "o1", fresh=["src"])
    # 2. an old trace planned as a new recording
    c2 = tmp_path / "c2.json"
    h2 = ur.freeze(tmp_path / "dev", ["cue/h8"], c2, target_fa=0.2, fresh_sources=["new=new:policy X, seed 7"])
    with pytest.raises(ur.Refused, match="read by a dev run"):
        fr(c2, h2, [("new", p)], "o2", fresh=["new"])
    # 3. a "new" file that copies dev / calibration episodes
    with pytest.raises(ur.Refused, match="same content"):
        fr(c2, h2, [("new", copy_)], "o3", fresh=["new"])
    # 4. a planned source left out, or an extra one given
    c4 = tmp_path / "c4.json"
    h4 = ur.freeze(tmp_path / "dev", ["cue/h8"], c4, target_fa=0.2, fresh_sources=[f"src={tsha}", "new=new:policy X, seed 7"])
    with pytest.raises(ur.Refused, match=r"missing \['new'\]"):
        fr(c4, h4, [("src", p)], "o4")
    with pytest.raises(ur.Refused, match=r"extra \['other'\]"):
        fr(c1, h1, [("src", p), ("other", copy_)], "o5", fresh=["other"])
    assert not (tmp_path / "ledger.json").exists()                  # every refusal comes before the ledger entry
    # 5. false-alarm limit: a candidate that alarms everywhere detects every fall and still fails
    cfg = json.loads(c1.read_text())
    cfg["thresholds"]["cue/h8"] = -1e30
    c5 = tmp_path / "c5.json"
    c5.write_text(json.dumps(cfg))
    res = fr(c5, ur.sha256(c5), [("src", p)], "o6", ledger="ledger5.json")
    v = res["fa_check"]["cue/h8"]["src"]
    assert v["det"] == 1.0 and v["fa"] == 1.0 and not v["ok"] and res["passed"] == {"cue/h8": False}
    matched = [x for x in res["hypotheses"] if "rethreshold" in x]
    assert matched and all(x["fa_baseline"] < 1.0 for x in matched)      # compared at the baseline's realized FA


def test_scores_use_scoring_time_information_only(tmp_path):
    """Every row after the scoring row is NaN (states, next states, actions, commands): policy-mode scores stay
    finite, and the policy sees the command of the scoring row at every step."""
    pl, stats, policy, builder, tr, meta = _policy_setup(tmp_path)
    o = c0.fall_windows(tr)[0] + np.array([10, 0])
    assert len(np.unique(o[:, 1])) == len(o)                             # one window per env
    clean = ur.rollout(real_model(), STATS, tr, o, "policy", policy, builder)
    poisoned = {k: (v.astype(np.float32, copy=True) if k in ("state", "next_state", "action", "command",
                                                             "previous_action") else v) for k, v in tr.items()}
    for t, n in o:
        for k in ("state", "next_state", "action", "command", "previous_action"):
            poisoned[k][t + 1:, n] = np.nan
    calls = []

    def spy(state, last_a, command):
        calls.append(command.clone())
        return builder(state, last_a, command)

    model = real_model()
    ro = ur.rollout(model, STATS, poisoned, o, "policy", policy, spy)
    for k in clean:
        np.testing.assert_array_equal(ro[k], clean[k])                     # nothing after row t was used
    held = torch.from_numpy(tr["command"][o[:, 0], o[:, 1]]).float().repeat(model.ensemble_size + 1, 1)
    assert len(calls) == ur.H - 1 and all(torch.equal(c, held) for c in calls)
    d = ur.derive(ro, STATS, 0.02)
    rule = dict(tilt_deg=30.0, rate_deg_s=10.0)
    add = ur.additions(d, rule)
    X = ur.probe_features(d)
    params = dict(rule=rule, scales={k: 1.0 for k in add},
                  probe=ur.fit_logistic(np.vstack([X, X + 1]), np.r_[np.zeros(len(X)), np.ones(len(X))]))
    sc = ur.all_scores(d, params)
    assert {"probe", "tilt_now", "stock+cue/h8", "vote/h8"} <= set(sc) and all(np.isfinite(v).all() for v in sc.values())


# ---------------------------------------------------------------- #10 trunk probe
def _grid_origins(tr):
    r = ur.grid_rows(tr, "s", "0" * 64, ("dev", "cal", "fresh"))
    return np.column_stack([r["t"], r["n"]])


def test_perturbed_scale_zero_reproduces_shared_bit_for_bit():
    model = real_model()
    tr = random_trace(T=300, N=4, falls=((200, 0), (250, 2)), timeouts=())
    o = _grid_origins(tr)
    a = ur.rollout(model, STATS, tr, o)
    b = ur.rollout(ur.perturbed_set(model, 0.0, range(5)), STATS, tr, o)
    assert set(a) == set(b) and all(np.array_equal(a[k], b[k]) for k in a)
    c = ur.rollout(ur.perturbed_set(model, 0.05, range(5)), STATS, tr, o)
    assert not np.array_equal(a["fed"], c["fed"]) and (c["u_sum"][0] > 0).all()


def test_perturbation_touches_only_trunk_weights_and_is_seeded():
    model = real_model()
    ref = {k: v.clone() for k, v in model.state_dict().items()}
    s1, s2 = ur.perturbed_set(model, 0.05, [3, 4, 5, 6, 7]), ur.perturbed_set(model, 0.05, [3, 4, 5, 6, 7])
    s3 = ur.perturbed_set(model, 0.05, [9, 4, 5, 6, 7])
    assert all(torch.equal(v, ref[k]) for k, v in model.state_dict().items())          # the checkpoint is untouched
    trunk_w = {n for n in ref if n.startswith("state_base.") and "weight" in n}
    assert trunk_w
    for k, m in enumerate(s1.models):
        sd = m.state_dict()
        orig = lambda n: ref[n.replace("state_heads.0.", f"state_heads.{k}.").replace("auxiliary_heads.0.", f"auxiliary_heads.{k}.")]
        assert {n for n in sd if not torch.equal(sd[n], orig(n))} == trunk_w          # only the state trunk's weights
        assert all(torch.equal(sd[n], s2.models[k].state_dict()[n]) for n in sd)     # same seed, same weights
    assert not torch.equal(s1.models[0].state_dict()[min(trunk_w)], s3.models[0].state_dict()[min(trunk_w)])
    assert all(torch.equal(v, s3.models[1].state_dict()[n]) for n, v in s1.models[1].state_dict().items())


def test_independent_identical_copies_give_zero_spread(tmp_path, monkeypatch):
    import analyse_transition_fidelity as fidelity
    single = real_model(heads=1)
    monkeypatch.setattr(fidelity, "load_model", lambda path: (copy.deepcopy(single), identity_contract()))
    paths = []
    for i in range(5):
        torch.save({"provenance": {"seed": i + 1, "ensemble_size": 1}}, tmp_path / f"m{i}.pt")
        paths.append(str(tmp_path / f"m{i}.pt"))
    model, _, desc = ur.load_branch_set(",".join(paths), "independent")
    assert model.ensemble_size == 5 and desc == dict(kind="independent", members=[ur.sha256(x) for x in paths])
    tr = random_trace(T=300, N=4, falls=((200, 0), (250, 2)), timeouts=())
    d = ur.derive(ur.rollout(model, STATS, tr, _grid_origins(tr)), STATS, 0.02)
    assert (d["stock"] == 0).all() and all((d["dis_mean"][c] == 0).all() for c in ur.COMPS)
    assert all(np.abs(d["dis_paths"][c]).max() < 1e-4 for c in ur.COMPS)
    tsha = ur.sha256(paths[0])                                    # any file works as a "trace" for the manifest scan
    (tmp_path / "manifest.json").write_text(json.dumps({"sources": [{"sha256": tsha}]}))
    chk = ur.check_branches(paths[0], ",".join(paths[1:3]), [("t", paths[0]), ("u", paths[4])], [str(tmp_path / "manifest.json")])
    assert chk["reusable"] and chk["eligible_traces"] == ["u"] and chk["forward_cost_cpu_batch4096"]["ratio"] > 0


def _saved(tmp_path, monkeypatch):
    import analyse_transition_fidelity as fidelity
    model = real_model()
    monkeypatch.setattr(fidelity, "load_model", lambda path: (model, identity_contract()))
    p = tmp_path / "t.npz"
    np.savez(p, **policy_trace(tmp_path))
    wm = tmp_path / "wm.pt"
    wm.write_bytes(b"x")
    return str(wm), [("src", p)]


def test_calibrate_scale_respects_the_cap(tmp_path, monkeypatch):
    wm, traces = _saved(tmp_path, monkeypatch)
    cap = 0.05                                       # random model: own error is large, so the cut falls at 0.1 / 1.0
    rep = ur.calibrate_scale(wm, traces, tmp_path / "scale.json", tmp_path / "cache", grid=(0.001, 0.01, 0.1, 1.0), cap=cap)
    tab = rep["table"]
    assert [t["scale"] for t in tab] == [0.0, 0.001, 0.01, 0.1, 1.0] and tab[0]["drift"] == dict(tilt=0.0, ang_vel=0.0)
    ok = [max(t["relative_drift"].values()) <= cap for t in tab]
    first_bad = ok.index(False) if False in ok else len(ok)
    assert not ok[-1] and 0 < rep["scale"] == tab[first_bad - 1]["scale"]               # largest scale before the first miss
    assert ur.calibrate_scale(wm, traces, tmp_path / "s0.json", tmp_path / "cache", grid=(0.1,), cap=0.0)["scale"] == 0.0
    with pytest.raises(FileExistsError):
        ur.calibrate_scale(wm, traces, tmp_path / "scale.json", tmp_path / "cache")
    # the scale reaches the freeze config only through the calibration file
    kw = dict(actions="policy", n_boot=20, target_fa=0.2)
    fresh = [f"src={ur.sha256(traces[0][1])}"]
    ur.run_dev(wm, traces, tmp_path / "dev_sh", tmp_path / "cache", **kw)
    ur.run_dev(wm, traces, tmp_path / "dev_man", tmp_path / "cache", branch=dict(kind="perturbed", scale=0.01), **kw)
    with pytest.raises(ValueError, match="calibrate-scale"):
        ur.freeze(tmp_path / "dev_man", ["cue/h8"], tmp_path / "cfg_man.json", fresh_sources=fresh)
    r = ur.run_dev(wm, traces, tmp_path / "dev_cal", tmp_path / "cache",
                   branch=dict(kind="perturbed", scale_file=tmp_path / "scale.json"), **kw)
    b = r["model"]["branch"]
    assert b["scale"] == rep["scale"] and b["calibration"]["sha256"] == ur.sha256(tmp_path / "scale.json")
    ur.freeze(tmp_path / "dev_cal", ["cue/h8"], tmp_path / "cfg.json", fresh_sources=fresh)
    frozen = json.loads((tmp_path / "cfg.json").read_text())
    assert frozen["model"]["branch"]["scale"] == rep["scale"]
    assert frozen["read_before_fresh"][ur.sha256(traces[0][1])]["splits"] == ["cal", "dev"]   # dev run + calibration
    text = ur.compare([tmp_path / "dev_sh", tmp_path / "dev_cal"])
    assert "[1] perturbed" in text and "stock/h8" in text
