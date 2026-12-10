"""#10 fall-risk probe: learner, episode folds, no own-fold leakage, readout known answers, reading rule, scoring-time
inputs only, and an end-to-end dev run on synthetic traces (dev + cal rows only, the fm rollouts reused)."""
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
pytest.importorskip("rsl_rl.modules")

import c0_battery as c0  # noqa: E402
import fall_risk_probe as fp  # noqa: E402
import uncertainty_followups as uf  # noqa: E402
import uncertainty_replay as ur  # noqa: E402
from test_uncertainty_followups import _spy  # noqa: E402
from test_uncertainty_replay import STATS, Perfect, _saved, linear_trace  # noqa: E402


def _rows(spec, stride=5):
    """spec: [(episode, outcome, source, [leads or ts])] -> rows dict. Fall rows carry their lead; other rows t."""
    rec = []
    for e, outcome, src, vals in spec:
        for v in vals:
            if outcome == "fall":
                rec.append((1000 - v, e, outcome, src, v))
            else:
                rec.append((v, e, outcome, src, -1))
    t, ep, out, src, lead = (np.array(x) for x in zip(*rec))
    return dict(t=t.astype(int), episode=ep, episode_key=ep, outcome=out, source=src, lead=lead.astype(int),
                split=np.full(len(t), "dev"), stride=stride)


def test_logistic_learns_a_weighted_signal_and_ignores_noise():
    rng = np.random.default_rng(0)
    y = (rng.random(4000) < 0.1).astype(float)
    X = np.column_stack([y * 2 + rng.normal(0, 1, len(y)), rng.normal(0, 1, len(y))])
    w = np.where(y == 1, 0.5 * len(y) / y.sum(), 0.5 * len(y) / (1 - y).sum())
    m = fp.fit_logistic(X, y, w, 1.0)
    p = fp.predict(m, X)
    assert ur.auroc(p[y == 1], p[y == 0]) > 0.85 and abs(m["w"][2]) < 0.2 * abs(m["w"][1])
    assert abs(np.average(p, weights=w) - 0.5) < 0.05                      # balanced weights: mean prediction 0.5
    big = fp.fit_logistic(X, y, w, 1e6)
    assert np.abs(big["w"][1:]).max() < 1e-2                                  # a huge penalty shrinks every slope


def test_labels_window_far_and_unused_rows():
    r = _rows([("f", "fall", "A", [10, 50, 55, 100, 105]), ("s", "timeout", "A", [40, 45])])
    y, use = fp.train_labels(r)
    np.testing.assert_array_equal(y, [1, 1, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(use, [1, 1, 0, 0, 1, 1, 1])                # 50 < L <= 100: not used for training
    w = fp.balanced_weights(y, use)
    assert np.isclose(w[y == 1].sum(), w[(y == 0) & use].sum()) and (w[~use] == 0).all()
    part = use & (np.arange(len(y)) != 4)                                      # weights see only the rows given
    assert np.isclose(fp.balanced_weights(y, part)[5], 0.5 * 4 / 2) and fp.balanced_weights(y, part)[4] == 0


def test_held_out_labels_never_move_their_fold_scores():
    """Changing fold k's labels (and which of its rows train) leaves fold k's outer scores and its inner
    (threshold) scores unchanged: every fit, its class weights and its L2 choice see the other folds only."""
    rng = np.random.default_rng(3)
    n = 800
    fold = rng.integers(0, 5, n)
    y = (rng.random(n) < 0.2).astype(float)
    X = np.column_stack([y + rng.normal(0, 1, n), rng.normal(0, 1, n)])
    use = rng.random(n) < 0.9
    t1, in1, _ = fp.cross_fit(X, y, use, fold)
    for k in range(5):
        y2, use2 = y.copy(), use.copy()
        y2[fold == k] = (rng.random((fold == k).sum()) < 0.6)                  # a very different class balance
        use2[fold == k] = rng.random((fold == k).sum()) < 0.5
        t2, in2, _ = fp.cross_fit(X, y2, use2, fold)
        np.testing.assert_array_equal(t1[fold == k], t2[fold == k])
        np.testing.assert_array_equal(in1[k], in2[k])
        assert not np.array_equal(t1[fold != k], t2[fold != k])               # the other folds did train on them


def test_folds_are_per_episode_deterministic_and_cover_all():
    keys = np.array([f"abc/{n}/{k}" for n in range(40) for k in range(3)])
    f1, f2 = fp.fold_of(keys), fp.fold_of(keys.copy())
    np.testing.assert_array_equal(f1, f2)
    assert set(f1) == set(range(fp.N_FOLDS))
    rows_keys = np.repeat(keys, 7)
    f = fp.fold_of(rows_keys)
    for k in keys[:10]:
        assert len(set(f[rows_keys == k])) == 1


def test_cross_fit_never_trains_on_the_scored_fold(monkeypatch):
    rng = np.random.default_rng(1)
    n = 600
    fold = np.repeat(np.arange(5), n // 5)
    y = (rng.random(n) < 0.3).astype(float)
    X = np.column_stack([np.arange(n), y + rng.normal(0, 1, n)]).astype(float)   # column 0 = row id
    w = np.ones(n)
    fits, inner_fold = [], fp.fit_logistic

    def spy(Xf, yf, wf, l2, iters=100):
        fits.append(set(Xf[:, 0].astype(int)))
        return inner_fold(Xf, yf, wf, l2, iters)

    preds = []
    real_predict = fp.predict

    def spy_pred(m, Xp):
        preds.append((fits[-1] if fits else set(), set(Xp[:, 0].astype(int))))
        return real_predict(m, Xp)

    monkeypatch.setattr(fp, "fit_logistic", spy)
    monkeypatch.setattr(fp, "predict", spy_pred)
    test, inner, info = fp.cross_fit(X, y, w > 0, fold)
    assert np.isfinite(test).all() and set(info) == set(range(5))
    for trained, scored in preds:
        assert not trained & scored                               # no model ever scores a row it was fitted on
    for k in range(5):
        assert np.isnan(inner[k][fold == k]).all() and np.isfinite(inner[k][fold != k]).all()
        assert info[k]["l2"] in fp.L2_GRID


def test_readout_known_answer():
    dt = 0.02
    r = _rows([("f1", "fall", "A", [10, 15, 20, 25, 30, 35, 40, 45, 50]),       # alarm at L 30 and 10 -> lead 0.6 s
               ("f2", "fall", "A", [10, 15, 20, 25, 30, 35, 40, 45, 50, 150]),  # missed in the window, alarm at 150
               ("s1", "timeout", "A", list(range(0, 90, 5)))])                  # 18 rows = 2 segments, 1 alarm
    a = np.zeros(len(r["t"]), bool)
    a[(r["episode"] == "f1") & np.isin(r["lead"], [10, 30])] = True
    a[(r["episode"] == "f2") & (r["lead"] == 150)] = True
    a[(r["episode"] == "s1") & (r["t"] == 50)] = True
    U = fp.readout_units(r)
    assert U["pos"].sum() == 2 and (~U["pos"]).sum() == 2 and all(len(i) == 9 for i in U["idx"])
    m, _ = fp.metrics(a, r, U, dt)
    assert m["missed"] == 1 and m["det"] == 0.5 and np.isclose(m["warning_s"], 0.3)
    assert np.isclose(m["lead_median_detected_s"], 0.6) and m["fa"] == 0.5 and m["fa_episode"] == 1.0
    assert m["early_alarm_fall_episodes"] == 1.0                            # f2 alarms at L 150 (> FAR_ROWS)


def _m(fa, warn, det=0.8, missed=2):
    return dict(fa=fa, warning_s=warn, det=det, missed=missed)


def _d(warn, n=200, sd=0.01, seed=0):
    rng = np.random.default_rng(seed)
    return dict(warning_s=warn + rng.normal(0, sd, n), det=np.full(n, 0.8), fa=np.full(n, 0.1))


def test_reading_rule_labels():
    c = fp.compare
    assert c("x", "y", _m(.10, .6), _m(.09, .4), _d(.6), _d(.4, seed=1), True)["label"] == "GAIN"
    assert c("x", "y", _m(.10, .45), _m(.09, .4), _d(.45), _d(.4, seed=1), True)["label"] == "NO GAIN"     # < 0.10 s
    assert c("x", "y", _m(.10, .6), _m(.09, .4), _d(.6, sd=.3), _d(.4, sd=.3, seed=1), True)["label"] == "NO GAIN"
    assert c("x", "y", _m(.14, .6), _m(.09, .4), _d(.6), _d(.4), True)["label"] == "INCONCLUSIVE (FA)"     # gap .05
    assert c("x", "y", _m(.17, .6), _m(.16, .4), _d(.6), _d(.4), True)["label"] == "INCONCLUSIVE (FA)"     # over limit
    assert c("x", "y", _m(.10, .6), _m(.09, .4), _d(.6), _d(.4), False)["label"] == "INCONCLUSIVE (coverage)"


def test_verdict_outcomes():
    def comps(q1_wmd, q1_wm, q2):
        out = [dict(candidate="probe:WMD", reference=r, label=q1_wmd) for r in fp.CONTROLS]
        out += [dict(candidate="probe:WM", reference=r, label=q1_wm) for r in fp.CONTROLS]
        out += [dict(candidate="probe:WMD", reference="probe:WM", label=q2)]
        return {"A": out, "C": out}
    v = fp.verdict(comps("GAIN", "GAIN", "GAIN"))
    assert v["OUTCOME"] == "PASS WITH DISAGREEMENT" and v["Q2"] == "DISAGREEMENT ADDS"
    assert fp.verdict(comps("GAIN", "NO GAIN", "NO GAIN"))["OUTCOME"] == "PASS WITHOUT DISAGREEMENT"
    assert fp.verdict(comps("NO GAIN", "GAIN", "NO GAIN"))["OUTCOME"] == "PASS WITHOUT DISAGREEMENT"
    v = fp.verdict(comps("INCONCLUSIVE (FA)", "NO GAIN", "INCONCLUSIVE (FA)"))
    assert v["Q1"]["probe:WMD"] == "INCONCLUSIVE" and v["Q2"] == "INCONCLUSIVE" and v["OUTCOME"] == "NO PASS"
    one_batch_short = comps("GAIN", "GAIN", "GAIN")
    one_batch_short["C"] = [dict(x, label="INCONCLUSIVE (coverage)") for x in one_batch_short["C"]]
    assert fp.verdict(one_batch_short)["OUTCOME"] == "NO PASS"              # both batches are required


def test_thresholds_come_from_the_other_folds_only():
    spec = [(f"f{i}", "fall", "A", list(range(10, 55, 5))) for i in range(30)] + \
           [(f"s{i}", "timeout", "A", list(range(0, 90, 5))) for i in range(30)]
    r = _rows(spec)
    fold = fp.fold_of(r["episode_key"])
    rng = np.random.default_rng(0)
    s = rng.random(len(r["t"]))
    res, _ = fp.evaluate(r, {"cue_now": s}, fold, {}, 0.02, n_boot=50)
    s2 = s.copy()
    k = fold[0]
    s2[(fold == k) & (r["outcome"] != "fall")] += 100                         # fold k's own surviving rows
    res2, _ = fp.evaluate(r, {"cue_now": s2}, fold, {}, 0.02, n_boot=50)
    assert res["thresholds"]["cue_now"][f"{k}/A"] == res2["thresholds"]["cue_now"][f"{k}/A"]
    other = [kk for kk in np.unique(fold) if kk != k][0]
    assert res["thresholds"]["cue_now"][f"{other}/A"] != res2["thresholds"]["cue_now"][f"{other}/A"]


def test_features_read_only_rows_up_to_t():
    torch.manual_seed(0)
    A = torch.eye(45) * 0.9 + torch.randn(45, 45) * 0.01
    B = torch.randn(45, 12) * 0.05
    tr = linear_trace(A, B, T=300, N=4)
    tr["_meta"] = dict(step_dt=0.02)
    r = ur.grid_rows(tr, "s", "0" * 64, ("dev", "cal", "fresh"))
    ok, _ = uf.prev_pairing(tr, "s", r)
    o = np.column_stack([r["t"], r["n"]])[ok][:1]
    ro = ur.rollout(Perfect(A, B), STATS, tr, o)                              # fixed input (actions of the caller)
    rp = ur.rollout(Perfect(A, B), STATS, tr, o - [1, 0])
    rule = dict(tilt_deg=30.0, rate_deg_s=20.0)
    b1, f1 = fp.feature_blocks(tr, o, ro, rp, STATS, rule, 0.02)
    t, n = o[0]
    tr2 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in tr.items()}
    tr2["state"][t + 1:, n] += 5.0
    tr2["action"][t + 1:, n] += 5.0
    tr2["next_state"][t:, n] += 5.0                                           # next_state[t] = state t+1
    b2, f2 = fp.feature_blocks(tr2, o, ro, rp, STATS, rule, 0.02)
    for g in fp.GROUPS:
        for k in b1[g]:
            np.testing.assert_array_equal(b1[g][k], b2[g][k], err_msg=f"{g}:{k} reads a future row")
    for k in f1:
        np.testing.assert_array_equal(f1[k], f2[k])
    X, names = fp.design(b1, "WMD")
    Xw, names_w = fp.design(b1, "WM")
    assert names[:len(names_w)] == names_w and all(nm.startswith("WMD:") for nm in names[len(names_w):])
    assert not any(nm.startswith("WMD:") or "stock" in nm or "dis_" in nm for nm in names_w)   # WM has no disagreement


def test_end_to_end_dev_rows_only_and_fm_rollouts_reused(tmp_path, monkeypatch):
    wm, traces = _saved(tmp_path, monkeypatch)
    cache = tmp_path / "cache"
    ur.run_dev(wm, traces, tmp_path / "dev", cache, actions="policy", n_boot=20, target_fa=0.2, unit="segment")
    uf.run_fm(wm, traces, tmp_path / "dev", tmp_path / "fm", cache)
    seen = _spy(monkeypatch)
    res = fp.run(wm, traces, tmp_path / "dev", tmp_path / "probe", cache, n_boot=50)
    assert not seen                                                  # every rollout is the cached fm / dev-run one
    assert res["splits_read"] and set(res["splits_read"]) <= {"dev", "cal"}
    z = np.load(tmp_path / "probe" / "probe_rows.npz")
    sha = ur.sha256(traces[0][1])
    tr = np.load(traces[0][1])
    ep = c0.episode_index(tr["done"])
    assert {ur.split_of(sha, n, ep[t, n]) for t, n in zip(z["row/t"], z["row/n"])} <= {"dev", "cal"}
    assert set(res["verdict"]) == {"Q1", "Q2", "OUTCOME"} and set(res["verdict"]["Q1"]) == set(fp.CANDIDATES)
    for g in fp.GROUPS:
        assert len(res["fits"][g]["folds"]) >= 2 and np.isfinite(z[f"score/probe:{g}"]).all()
    txt = (tmp_path / "probe" / "probe.txt").read_text()
    assert "OUTCOME" in txt and "sealed holdout is unspent" in txt and "missed/falls" in txt
    with pytest.raises(SystemExit, match="exists"):
        fp.run(wm, traces, tmp_path / "dev", tmp_path / "probe", cache)
    again = fp.run(wm, traces, tmp_path / "dev", tmp_path / "probe2", cache, n_boot=50, previous=tmp_path / "probe")
    assert again["previous"]["verdict"] == res["verdict"] and again["verdict"] == res["verdict"]
    assert "A" in again["previous"]["labels"] or again["previous"]["labels"]
    txt2 = (tmp_path / "probe2" / "probe.txt").read_text()
    assert "OLD -> CORRECTED" in txt2 and "(was " in txt2 and " = " in txt2      # FA k/n = rate [ci] pairs
    c = again["comparisons"][next(iter(again["comparisons"]))][0]
    assert len(c["fa_ci"]) == 2 and all(len(x) == 2 for x in c["fa_ci"]) and c["segments"][0] > 0
