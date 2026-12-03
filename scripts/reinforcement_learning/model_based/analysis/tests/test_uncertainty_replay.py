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


def test_rate_calibration_uses_only_recorded_dev_negative_rows():
    rows = dict(split=np.array(["dev", "dev", "dev", "dev", "cal", "fresh"]),
                label=np.array([0, 0, 0, 1, 0, 0]))
    n = len(rows["label"])
    shape = (ur.H, 6, n)
    zeros = np.zeros(n)
    spreads = {c: np.zeros((ur.H, n)) for c in ur.COMPS}
    d = dict(rate_now=np.array([4.0, 9.0, 14.0, 200.0, 300.0, 400.0]),
             tilt_now=zeros, wn_now=zeros, penalty_now=zeros, tilt=np.zeros(shape), wn=np.zeros(shape),
             stock=np.zeros((ur.H, n)), dis_mean=spreads, dis_paths=spreads)
    a = dict(d, rate=np.full(shape, 25.7))
    b = dict(d, rate=np.full(shape, 38.4))
    params_a, params_b = (ur.dev_params(rows, x, rate_q=0.9, probe_l2=0.01) for x in (a, b))
    assert params_a["rule"] == params_b["rule"]
    assert params_a["rule"]["rate_source"] == ur.RATE_SOURCE
    assert params_a["rule"]["rate_deg_s"] == pytest.approx(13.0)
    np.testing.assert_array_equal(ur.all_scores(a, params_a)[ur.BASE_CUE], ur.all_scores(b, params_b)[ur.BASE_CUE])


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
    assert rep["table"]["src"]["fall_units"] > 0 and {"stock+vote/h4", ur.COMBINED, ur.CONTROL, "cue_now", "penalty_now"} <= set(rep["table"]["src"])
    assert [(x["candidate"], x["baseline"]) for x in rep["planned_comparisons_dev"]["src"]] == list(ur.PLANNED)
    assert rep["params"]["control_scale"]["scale"] > 0
    assert rep["params"]["combined_scale"]["scale"] > 0 and "PLANNED COMPARISONS src" in (tmp_path / "dev" / "replay_dev.txt").read_text()
    n_dev_rollouts = len(seen)
    ur.run_dev(str(wm), [("src", p)], tmp_path / "dev2", tmp_path / "cache", actions="policy", n_boot=30, target_fa=0.2)
    assert len(seen) == n_dev_rollouts                                          # second dev run: all from the cache
    assert json.loads((tmp_path / "dev2" / "replay_dev.json").read_text())["table"] == \
        json.loads((tmp_path / "dev" / "replay_dev.json").read_text())["table"]

    cfg = tmp_path / "frozen.json"
    h = ur.freeze(tmp_path / "dev", [ur.COMBINED, "cue/h8"], cfg, target_fa=0.2, fresh_sources=[f"src={tsha}"],
                  min_episodes=(1, 1), fa_match_tolerance=0.05)
    assert h == ur.sha256(cfg)
    frozen = json.loads(cfg.read_text())
    assert set(frozen["thresholds"]) == {ur.COMBINED, ur.CONTROL, "cue/h8", "penalty_now", "cue_now", "tilt_now"}
    assert frozen["candidates"][ur.COMBINED] == dict(baselines=["penalty_now", ur.CONTROL], horizon=8,
                                                     scale=frozen["params"]["combined_scale"]["scale"])
    assert frozen["candidates"]["cue/h8"]["baselines"] == ["cue_now", "tilt_now"] and frozen["fa_match_tolerance"] == 0.05
    assert frozen["read_before_fresh"][tsha]["splits"] == ["cal", "dev"] and frozen["fa_tolerance"] == 0.02
    assert frozen["planned_fresh_sources"]["src"]["kind"] == "fresh split of a dev trace"
    ledger = tmp_path / "ledger.json"
    with pytest.raises(ur.Refused, match="not the frozen config"):
        ur.run_fresh(str(wm), [("src", p)], tmp_path / "f0", tmp_path / "cache", cfg, "0" * 64, ledger)
    assert not ledger.exists()
    res = ur.run_fresh(str(wm), [("src", p)], tmp_path / "f1", tmp_path / "cache", cfg, h, ledger)
    assert set(res["passed"]) == {ur.COMBINED, "cue/h8"}
    assert len(res["hypotheses"]) == len(res["secondary"]) == 4 and all("rejected_holm" in x for x in res["hypotheses"])
    assert set(res["fa_check"]["cue/h8"]) == {"src"} and "FA LIMIT cue/h8 [src]" in (tmp_path / "f1" / "replay_fresh.txt").read_text()
    with pytest.raises(ur.Refused, match="already read"):
        ur.run_fresh(str(wm), [("src", p)], tmp_path / "f2", tmp_path / "cache", cfg, h, ledger)
    with pytest.raises(FileExistsError):                                       # the frozen config is never overwritten
        ur.freeze(tmp_path / "dev", ["cue/h8"], cfg, fresh_sources=[f"src={tsha}"], min_episodes=(1, 1), fa_match_tolerance=0.05)
    with pytest.raises(ValueError, match="planned fresh sources"):
        ur.freeze(tmp_path / "dev", ["cue/h8"], tmp_path / "nofresh.json", min_episodes=(1, 1), fa_match_tolerance=0.05)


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
    psha = ur.run_dev(str(wm), [("src", p)], tmp_path / "dev", cache, actions="policy", n_boot=20, target_fa=0.2)["policies"]["src"]["sha256"]
    mins = dict(min_episodes=(1, 1), fa_match_tolerance=0.05)
    fr = lambda cfg, h, traces, out, fresh=(), ledger="ledger.json": ur.run_fresh(
        str(wm), traces, tmp_path / out, cache, cfg, h, tmp_path / ledger, fresh_traces=fresh)
    # 1. a dev-read trace given whole as a fresh trace
    c1 = tmp_path / "c1.json"
    h1 = ur.freeze(tmp_path / "dev", ["cue/h8"], c1, target_fa=0.2, fresh_sources=[f"src={tsha}"], **mins)
    with pytest.raises(ur.Refused, match="only its hashed fresh split"):
        fr(c1, h1, [("src", p)], "o1", fresh=["src"])
    # 2. an old trace planned as a new recording
    c2 = tmp_path / "c2.json"
    h2 = ur.freeze(tmp_path / "dev", ["cue/h8"], c2, target_fa=0.2, fresh_sources=["new=new:policy X, seed 7"],
                   fresh_actors=[f"new={psha}"], **mins)
    with pytest.raises(ur.Refused, match="read by a dev run"):
        fr(c2, h2, [("new", p)], "o2", fresh=["new"])
    # 3. a "new" file that copies dev / calibration episodes
    with pytest.raises(ur.Refused, match="same content"):
        fr(c2, h2, [("new", copy_)], "o3", fresh=["new"])
    # 4. a planned source left out, or an extra one given
    c4 = tmp_path / "c4.json"
    h4 = ur.freeze(tmp_path / "dev", ["cue/h8"], c4, target_fa=0.2, fresh_sources=[f"src={tsha}", "new=new:policy X, seed 7"],
                   fresh_actors=[f"new={psha}"], **mins)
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
    assert res["verdict"]["cue/h8"] == dict(overall="FAIL", sources={"src": "FAIL"})
    assert all(x["fa_candidate"] <= x["fa_baseline"] + 1e-12 for x in res["secondary"])    # secondary: matched realized FA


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
        ur.freeze(tmp_path / "dev_man", ["cue/h8"], tmp_path / "cfg_man.json", fresh_sources=fresh, min_episodes=(1, 1), fa_match_tolerance=0.05)
    r = ur.run_dev(wm, traces, tmp_path / "dev_cal", tmp_path / "cache",
                   branch=dict(kind="perturbed", scale_file=tmp_path / "scale.json"), **kw)
    b = r["model"]["branch"]
    assert b["scale"] == rep["scale"] and b["calibration"]["sha256"] == ur.sha256(tmp_path / "scale.json")
    ur.freeze(tmp_path / "dev_cal", ["cue/h8"], tmp_path / "cfg.json", fresh_sources=fresh, min_episodes=(1, 1), fa_match_tolerance=0.05)
    frozen = json.loads((tmp_path / "cfg.json").read_text())
    assert frozen["model"]["branch"]["scale"] == rep["scale"]
    assert frozen["read_before_fresh"][ur.sha256(traces[0][1])]["splits"] == ["cal", "dev"]   # dev run + calibration
    text = ur.compare([tmp_path / "dev_sh", tmp_path / "dev_cal"])
    assert "[1] perturbed" in text and "stock/h8" in text


# ---------------------------------------------------------------- fresh scorer: calibration-fixed thresholds, coverage
def _fresh_case(fall_cand, n_surv=50, src="s", min_fall=10, min_surv=20, tol=0.02):
    """One fresh source, unit = episode, one row per episode. Fresh surviving maxima of the candidate: 6 of 50 above
    the frozen threshold 0.5 (realized FA 0.12 = the limit 0.1 + 0.02); stock / tilt_now: 5 of 50 (FA 0.10)."""
    fall_cand = np.asarray(fall_cand, float)
    n_f = len(fall_cand)
    neg_c = np.r_[[1.0, 0.98, 0.96, 0.94, 0.92, 0.90], np.full(n_surv - 6, -1.0)]
    neg_b = np.r_[np.ones(5), np.zeros(n_surv - 5)]
    scores = {"cue/h8": np.r_[neg_c, fall_cand],
              "stock/h8": np.r_[neg_b, (np.arange(n_f) < round(0.6 * n_f)).astype(float)],
              "tilt_now": np.r_[neg_b, (np.arange(n_f) < round(0.5 * n_f)).astype(float)]}
    n = n_surv + n_f
    rows = dict(t=np.full(n, 100), n=np.arange(n), episode=np.array([f"{src}/{i}/0" for i in range(n)]),
                outcome=np.array(["timeout"] * n_surv + ["fall"] * n_f), lead=np.r_[np.full(n_surv, -1), np.full(n_f, 10)],
                source=np.full(n, src), split=np.full(n, "fresh"), label=np.r_[np.zeros(n_surv), np.ones(n_f)].astype(int),
                stride=5)
    cfg = dict(target_fa=0.1, fa_tolerance=0.02, fa_match_tolerance=tol, unit="episode", n_boot=300, seed=0,
               thresholds={"cue/h8": 0.5, "stock/h8": 0.5, "tilt_now": 0.5},
               candidates={"cue/h8": dict(baselines=["stock/h8", "tilt_now"])},
               pass_rule=dict(metric="det", margin=0.0, alpha=0.05),
               min_episodes=dict(fall=min_fall, surviving=min_surv),
               planned_fresh_sources={src: dict(kind="new recording", sha256=None, note="")})
    return cfg, scores, rows


def test_primary_reads_fresh_units_at_the_calibration_thresholds_and_needs_matched_fa():
    """Fresh labels never move a threshold. The candidate is within the FA limit (0.12) at its frozen threshold and
    detects every fall there; the baselines are at FA 0.10. With fa_match_tolerance 0 the comparison is INCONCLUSIVE;
    with 0.02 it is read (PASS). The matched-rate secondary (threshold raised to FA 0.10) detects 0.5 only: reported,
    no verdict."""
    falls = np.r_[np.full(15, 0.85), np.full(15, 1.5)]
    cfg, scores, rows = _fresh_case(falls, tol=0.0)
    res = ur.score_fresh(cfg, scores, rows)
    assert all(x["threshold"] == 0.5 and x["det_candidate"] == 1.0 and x["fa_candidate"] == 0.12 for x in res["hypotheses"])
    assert [x["outcome"] for x in res["hypotheses"]] == ["INCONCLUSIVE"] * 2
    assert res["verdict"]["cue/h8"] == dict(overall="INCONCLUSIVE", sources={"s": "INCONCLUSIVE"})
    cfg, scores, rows = _fresh_case(falls)
    res = ur.score_fresh(cfg, scores, rows)
    assert [x["outcome"] for x in res["hypotheses"]] == ["PASS"] * 2 and res["passed"] == {"cue/h8": True}
    v = res["fa_check"]["cue/h8"]["s"]
    assert (v["threshold"], v["fa"], v["det"], v["ok"]) == (0.5, 0.12, 1.0, True)
    sec = {x["baseline"]: x for x in res["secondary"]}
    assert all((x["threshold"], x["fa_candidate"], x["det_candidate"]) == (0.90, 0.10, 0.5) for x in sec.values())
    assert sec["stock/h8"]["diff"] == pytest.approx(-0.1) and not any(x["rejected_holm"] for x in sec.values())
    lo, hi = sec["stock/h8"]["threshold_ci"]
    assert lo < hi                                         # the matched threshold is chosen again in every resample
    # a baseline over the FA limit: that comparison is INCONCLUSIVE, the source too
    scores["stock/h8"][5:7] = 1.0                          # stock FA 0.10 -> 0.14 > 0.12
    res = ur.score_fresh(cfg, scores, rows)
    out = {x["baseline"]: x["outcome"] for x in res["hypotheses"]}
    assert out == {"stock/h8": "INCONCLUSIVE", "tilt_now": "PASS"} and res["verdict"]["cue/h8"]["overall"] == "INCONCLUSIVE"
    # a comparable comparison that is lost decides FAIL even when another is INCONCLUSIVE
    cfg, scores, rows = _fresh_case(np.full(30, -2.0))
    scores["stock/h8"][5:7] = 1.0
    assert ur.score_fresh(cfg, scores, rows)["verdict"]["cue/h8"]["overall"] == "FAIL"


def test_secondary_keeps_the_frozen_threshold_when_it_already_complies():
    cfg, scores, rows = _fresh_case(np.full(30, 1.5))
    scores["cue/h8"][1:6] = -1.0                                         # fresh FA 0.02 at the frozen threshold
    res = ur.score_fresh(cfg, scores, rows)
    v = res["fa_check"]["cue/h8"]["s"]
    assert v["threshold"] == 0.5 and v["fa"] == 0.02 and v["ok"]
    assert all(x["threshold"] == 0.5 and x["fa_candidate"] == 0.02 for x in res["secondary"])
    assert not any(x["comparable"] for x in res["hypotheses"])            # 0.02 vs 0.10: FA not matched


def test_weighted_threshold_matches_the_unweighted_rule():
    rng = np.random.default_rng(1)
    for n, target in ((200, 0.1), (37, 0.2), (10, 0.0), (10, 1.0)):
        v = np.round(rng.normal(size=n), 1)                               # ties included
        assert ur.threshold_at_fa_w(v, np.ones(n), target) == ur.threshold_at_fa(v, target)
        w = rng.integers(0, 4, n)
        assert ur.threshold_at_fa_w(v, w, target) == ur.threshold_at_fa(np.repeat(v, w), target)


def test_penalty_now_is_the_deployed_penalty_and_cue_now_the_current_cue():
    from pre_reset_transitions import gather
    model = real_model()
    tr = random_trace(T=300, N=4, falls=((200, 0), (250, 2)), timeouts=())
    o = _grid_origins(tr)
    d = ur.derive(ur.rollout(model, STATS, tr, o), STATS, 0.02)
    xs, xa = (torch.from_numpy(gather(tr[k], o, -31, 1)).float() for k in ("state", "action"))
    model.reset()
    epi = model(xs, xa)[2].detach().numpy()                                     # SystemDynamicsEnsemble.forward, identity stats
    np.testing.assert_allclose(d["penalty_now"], epi, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(d["stock"][0], epi, rtol=1e-5, atol=1e-6)  # stock/h1 = the same up to float noise
    rule = dict(tilt_deg=30.0, rate_deg_s=50.0)
    sc = ur.all_scores(d, dict(rule=rule, scales={}, combined_scale=dict(scale=2.0), control_scale=dict(scale=3.0)))
    g, w = (tr["state"][o[:, 0], o[:, 1]][:, k].astype(np.float64) for k in (slice(6, 9), slice(3, 6)))
    np.testing.assert_allclose(sc["cue_now"], np.maximum(ur.tilt_deg(g) / 30.0, ur.tilt_rate(g, w) / 50.0), rtol=1e-5)
    np.testing.assert_allclose(sc[ur.COMBINED], sc["penalty_now"] + 2.0 * sc["cue/h8"])
    np.testing.assert_allclose(sc[ur.CONTROL], sc["penalty_now"] + 3.0 * sc["cue_now"])   # same addition, current state
    assert ur.baselines_of(ur.CONTROL) == ["penalty_now"] and (ur.COMBINED, ur.CONTROL) in ur.PLANNED
    assert ur.baselines_of(ur.COMBINED) == ["penalty_now", ur.CONTROL] and ur.baselines_of("cue/h8") == ["cue_now", "tilt_now"]
    assert ur.COMBINED not in ur.all_scores(d, dict(rule=rule, scales={}))   # a v2 dev report: not computed
    assert ur.CONTROL not in ur.all_scores(d, dict(rule=rule, scales={}, combined_scale=dict(scale=2.0)))   # v3: not computed


def test_fresh_coverage_short_is_inconclusive_per_source_and_overall():
    cfg, scores, rows = _fresh_case(np.full(30, 1.5), min_fall=31)
    res = ur.score_fresh(cfg, scores, rows)
    assert res["coverage"]["s"]["ok"] is False and res["coverage"]["s"]["fall_episodes"] == 30
    assert res["verdict"]["cue/h8"] == dict(overall="INCONCLUSIVE", sources={"s": "INCONCLUSIVE"})
    assert res["passed"] == {"cue/h8": False} and not res["hypotheses"]
    cfg, scores, rows = _fresh_case(np.full(30, 1.5), min_surv=51)                  # surviving episodes short
    assert ur.score_fresh(cfg, scores, rows)["verdict"]["cue/h8"]["overall"] == "INCONCLUSIVE"
    # a planned source with no eligible row at all: the covered source passes, the candidate is still INCONCLUSIVE
    cfg, scores, rows = _fresh_case(np.full(30, 1.5))
    cfg["planned_fresh_sources"]["B"] = dict(kind="new recording", sha256=None, note="")
    res = ur.score_fresh(cfg, scores, rows)
    assert res["coverage"]["B"] == dict(fall_episodes=0, surviving_episodes=0, min_fall=10, min_surviving=20, ok=False)
    assert res["verdict"]["cue/h8"] == dict(overall="INCONCLUSIVE", sources={"s": "PASS", "B": "INCONCLUSIVE"})
    assert "SHORT -> INCONCLUSIVE" in ur.report_text(dict(res, kind="t15 fresh", unit="episode", target_fa=0.1,
                                                          settings=dict(actions="policy", stride=5)))


def test_fresh_read_validates_code_config_actors_and_sources_before_the_ledger(tmp_path, monkeypatch):
    import policy_loop
    wm, traces = _saved(tmp_path, monkeypatch)
    cache, ledger = tmp_path / "cache", tmp_path / "ledger.json"
    tsha = ur.sha256(traces[0][1])
    rep = ur.run_dev(wm, traces, tmp_path / "dev", cache, actions="policy", n_boot=20, target_fa=0.2)
    with pytest.raises(ValueError, match="minimum eligible"):
        ur.freeze(tmp_path / "dev", ["cue/h8"], tmp_path / "nomin.json", fresh_sources=[f"src={tsha}"])
    with pytest.raises(ValueError, match="fa_match_tolerance"):
        ur.freeze(tmp_path / "dev", ["cue/h8"], tmp_path / "nomatch.json", fresh_sources=[f"src={tsha}"], min_episodes=(1, 1))
    with pytest.raises(ValueError, match="not a candidate"):
        ur.freeze(tmp_path / "dev", ["penalty_now"], tmp_path / "base.json", fresh_sources=[f"src={tsha}"],
                  min_episodes=(1, 1), fa_match_tolerance=0.05)
    with pytest.raises(ValueError, match="no planned actor"):
        ur.freeze(tmp_path / "dev", ["cue/h8"], tmp_path / "noact.json", fresh_sources=["new=new:x"], min_episodes=(1, 1), fa_match_tolerance=0.05)
    with pytest.raises(ValueError, match="differs from the dev run"):
        ur.freeze(tmp_path / "dev", ["cue/h8"], tmp_path / "badact.json", fresh_sources=[f"src={tsha}"],
                  fresh_actors=["src=" + "0" * 64], min_episodes=(1, 1), fa_match_tolerance=0.05)
    good = tmp_path / "good.json"
    ur.freeze(tmp_path / "dev", ["cue/h8"], good, target_fa=0.2, fresh_sources=[f"src={tsha}"], min_episodes=(1, 1), fa_match_tolerance=0.05)
    frozen = json.loads(good.read_text())
    assert frozen["planned_fresh_sources"]["src"]["actor_sha256"] == rep["policies"]["src"]["sha256"]
    assert frozen["params"]["rule"]["rate_source"] == ur.RATE_SOURCE

    legacy_report = copy.deepcopy(rep)
    legacy_report["params"]["rule"].pop("rate_source")
    legacy_dev = tmp_path / "legacy_dev"
    legacy_dev.mkdir()
    (legacy_dev / "replay_dev.json").write_text(json.dumps(legacy_report))
    with pytest.raises(ValueError, match="rerun dev.*recorded states"):
        ur.freeze(legacy_dev, ["cue/h8"], tmp_path / "legacy.json", fresh_sources=[f"src={tsha}"],
                  min_episodes=(1, 1), fa_match_tolerance=0.05)

    def tampered(name, edit):
        cfg = copy.deepcopy(frozen)
        edit(cfg)
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(cfg))
        return path, ur.sha256(path)

    cases = [("code", lambda c: c.update(code_sha256="0" * 64), "code sha256"),
             ("incomplete", lambda c: c.pop("min_episodes"), "lacking"),
             ("oldrule", lambda c: c.pop("fa_match_tolerance"), "lacking"),
             ("nosecondary", lambda c: c["pass_rule"].pop("secondary"), "lacking"),
             ("actor", lambda c: c["planned_fresh_sources"]["src"].update(actor_sha256="0" * 64), "actor sha256"),
             ("source", lambda c: c["planned_fresh_sources"]["src"].update(sha256="f" * 64), "planned")]
    for name, edit, msg in cases:
        path, h = tampered(name, edit)
        with pytest.raises(ur.Refused, match=msg):
            ur.run_fresh(wm, traces, tmp_path / f"o_{name}", cache, path, h, ledger)

    def no_repro(*a, **k):
        raise policy_loop.PolicyMismatch("policy does not reproduce the recorded actions")

    monkeypatch.setattr(policy_loop, "policy_checks", no_repro)
    with pytest.raises(ur.Refused, match="actor check failed"):
        ur.run_fresh(wm, traces, tmp_path / "o_repro", cache, good, ur.sha256(good), ledger)
    assert not ledger.exists()                                           # nothing was reserved


def test_every_score_is_read_on_the_same_rows():
    """2b: a grid row has its 31 history rows and >= LEAD_MIN future rows (so every horizon 1..8) inside its episode,
    so every score is defined on every row; the table reads all of them and refuses a score missing a row."""
    tr = random_trace(T=300, N=6, falls=((40, 0), (75, 1), (200, 1), (120, 3), (299, 4)), timeouts=((60, 2), (250, 5)))
    r = ur.grid_rows(tr, "s", "0" * 64, ("dev", "cal", "fresh"))
    span = {f"s/{n}/{k}": (s, e) for n, k, s, e, _ in ur.episodes(tr)}
    for t, ep in zip(r["t"], r["episode"]):
        s, e = span[ep]
        assert s <= t - (ur.HISTORY - 1) and t + ur.H - 1 < t + ur.LEAD_MIN <= e
    assert "s/0/0" not in set(r["episode"])                     # 41 rows: too short for history + lead, no row at all
    o = np.column_stack([r["t"], r["n"]])
    d = ur.derive(ur.rollout(real_model(), STATS, tr, o), STATS, 0.02)
    rule = dict(tilt_deg=30.0, rate_deg_s=float(np.median(d["rate"][0, 0])))
    params = dict(rule=rule, scales={k: 1.0 for k in ur.additions(d, rule)}, combined_scale=dict(scale=2.0),
                  control_scale=dict(scale=3.0), probe=ur.fit_logistic(ur.probe_features(d), r["label"].astype(float)))
    sc = ur.all_scores(d, params)
    assert {ur.COMBINED, ur.CONTROL, "probe", "cue/h1", "cue/h8", "stock+cue/h8"} <= set(sc)
    assert all(len(v) == len(o) and np.isfinite(v).all() for v in sc.values())
    rows = dict(r, stride=5)
    thr = {k: float(np.median(v)) for k, v in sc.items()}
    tab, _, _ = ur.table(sc, rows, "segment", thr, sorted(sc), 20, 0)
    assert tab["s"]["rows"] == len(o)
    bad = dict(sc, **{"cue/h8": np.where(np.arange(len(o)) == 0, np.nan, sc["cue/h8"])})
    with pytest.raises(ValueError, match="not defined on every row"):
        ur.table(bad, rows, "segment", thr, sorted(sc), 20, 0)


def test_fresh_copy_in_another_file_is_refused_by_content(tmp_path):
    """2c: the same episodes repackaged in a second file (other metadata, env columns reversed so other episode
    indices, state saved as float64) have the same content hashes: refused within one read and by the ledger."""
    tr = random_trace(T=300, N=4, falls=((200, 0), (150, 2)), timeouts=((99, 1),))
    p1, p2 = tmp_path / "rec1.npz", tmp_path / "rec2.npz"
    np.savez(p1, **tr)
    rev = {k: (v[:, ::-1] if v.ndim >= 2 else v) for k, v in tr.items()}
    rev["state"] = rev["state"].astype(np.float64)
    rev["metadata"] = np.array(json.dumps(dict(json.loads(str(tr["metadata"])), note="re-packaged", seed=7)))
    np.savez(p2, **rev)
    load = lambda p: dict(dict(np.load(p)), _sha=ur.sha256(p))
    a, b = load(p1), load(p2)
    assert a["_sha"] != b["_sha"]
    ca, cb = (sorted(ur.contents(x, ("fresh",), 0, True)) for x in (a, b))
    assert ca == cb and len(set(ca)) == len(ur.episodes(a))
    new = dict(kind="new recording", sha256=None, note="", actor_sha256="0" * 64)
    cfg = lambda *names: dict(planned_fresh_sources={n: new for n in names}, read_before_fresh={}, settings=dict(split_seed=0))
    with pytest.raises(ur.Refused, match="another fresh episode"):
        ur.check_fresh_sources(cfg("r1", "r2"), {"r1": a, "r2": b}, ["r1", "r2"])
    ledger = tmp_path / "ledger.json"
    ur.reserve(ledger, "c1", tmp_path / "o1", ["k1"], ur.check_fresh_sources(cfg("r1"), {"r1": a}, ["r1"]))
    with pytest.raises(ur.Refused, match="content of episodes already read"):
        ur.reserve(ledger, "c2", tmp_path / "o2", ["k2"], ur.check_fresh_sources(cfg("r2"), {"r2": b}, ["r2"]))
    with pytest.raises(ur.Refused, match="already read"):
        ur.reserve(ledger, "c3", tmp_path / "o3", ["k1"], set())
    assert len(json.loads(ledger.read_text())) == 1
