"""T15 follow-ups F-a / F-b: event groups on recorded data, known answers (perfect model), dev split only, refusals."""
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
import uncertainty_followups as uf  # noqa: E402
import uncertainty_replay as ur  # noqa: E402
from test_c0_battery import random_trace, real_model  # noqa: E402
from test_uncertainty_replay import STATS, Perfect, _saved, linear_trace  # noqa: E402


def _dev_sha(pairs):
    """A trace hash under which every (env, episode) in pairs is in the dev split."""
    for i in range(10000):
        sha = f"{i:064x}"
        if all(ur.split_of(sha, n, k) == "dev" for n, k in pairs):
            return sha
    raise AssertionError


def _spy(monkeypatch):
    seen = []
    inner = ur.rollout

    def spy(model, stats, tr, origins, *a, **k):
        seen.append((tr["done"], origins.copy()))
        return inner(model, stats, tr, origins, *a, **k)

    monkeypatch.setattr(ur, "rollout", spy)
    return seen


def _all_dev(seen, sha):
    for done, o in seen:
        ep = c0.episode_index(done)
        assert all(ur.split_of(sha, n, ep[t, n]) == "dev" for t, n in o)
    return bool(seen)


def test_fa_events_groups_on_recorded_tilt_and_falls():
    T, N = 400, 4
    tr = random_trace(T=T, N=N, falls=((300, 0),), timeouts=(), seed=0)
    tr["state"][..., 0:6] = 0
    tr["state"][..., 6:9] = [0, 0, -1]
    cmd = np.zeros((T, N, 3), np.float32)
    cmd[220:, 0, 0] = 1.0                      # env 0: change of size 1.0 at 220, fall at 300 (80 rows later)
    cmd[100:, 1, 0] = 0.5                      # env 1: change at 100, tilt 25 deg at 150, never falls -> near-fall
    cmd[250:, 1, 0] = 0.6                      #        change of size 0.1 at 250, calm -> non-fall
    cmd[120:, 2, 0] = 0.9                      # env 2: change of size 0.9 at 120, calm -> non-fall (nearest to the fall)
    cmd[380:, 2, 0] = 0.0                      #        change at 380: follow-up not observed -> dropped
    cmd[100:, 3, 0] = 0.4                      # env 3: change at 100, tilted 25 deg from 180 to the window end
    tr["command"] = cmd
    a = np.radians(25)
    tr["state"][150, 1, 6:9] = [np.sin(a), 0, -np.cos(a)]   # one row, then 50 calm rows: recovered
    tr["state"][180:201, 3, 6:9] = [np.sin(a), 0, -np.cos(a)]   # no stable rows left in the window: unresolved
    sha = _dev_sha([(0, 0), (1, 0), (2, 0), (3, 0)])
    ev = uf.match_nonfalls(uf.fa_events(tr, sha))
    got = {(x["n"], x["c"]): x["group"] for x in ev}
    assert got == {(0, 220): "fall", (1, 100): "recovered_near_fall", (1, 250): "nonfall", (2, 120): "matched_nonfall",
                   (3, 100): "unresolved_near_fall"}
    near = next(x for x in ev if x["group"] == "recovered_near_fall")
    assert near["peak_tilt"] == pytest.approx(25.0, abs=1e-4)
    # recovery needs RECOVER_ROWS consecutive stable rows after the last near-fall row
    tilt, rate = np.zeros(60), np.zeros(60)
    tilt[10] = 25
    hi = tilt >= uf.NEAR_TILT_DEG
    assert uf.recovered(tilt, rate, hi)
    tilt[11::uf.RECOVER_ROWS - 1] = uf.STABLE_TILT_DEG          # interrupted every RECOVER_ROWS - 1 rows
    assert not uf.recovered(tilt, rate, hi)


def test_fa_signed_components_do_not_cancel_a_direction_reversal():
    sm = np.zeros(45)
    stats = dict(state_mean=sm, state_std=np.ones(45))
    fed = np.zeros((ur.H, 2, 1, 45))
    fed[..., 0] = 0.5                                          # predicted vx +0.5
    fed[..., 8] = -1.0
    tr = dict(next_state=np.zeros((20, 1, 45)))
    tr["next_state"][..., 0] = -0.5                            # recorded vx -0.5: same speed, opposite direction
    tr["next_state"][..., 8] = -1.0
    e = uf.signed_errors(dict(fed=fed), tr, np.array([[5, 0]]), stats, [[-1.0, 0.0]])
    assert np.allclose(e["velocity"], 0) and np.allclose(e["vx"], 1.0) and np.allclose(e["v_along"], -1.0)


def test_episode_bootstrap_resamples_episodes_together():
    W = uf.episode_weights(["a", "a", "b", "c"], 200)
    assert (W[:, 0] == W[:, 1]).all() and (W[:, [0, 2, 3]].sum(1) == 3).all()       # 3 episodes drawn 3 times


def test_fa_perfect_model_gives_zero_signed_errors_on_dev_rows_only(tmp_path, monkeypatch):
    torch.manual_seed(0)
    A = torch.eye(45) * 0.9 + torch.randn(45, 45) * 0.01
    B = torch.randn(45, 12) * 0.05
    tr = linear_trace(A, B, T=300, N=4)
    cmd = np.zeros_like(tr["command"])
    for c in range(50, 300, 50):
        cmd[c:] += 0.3
    tr["command"] = cmd
    sha = _dev_sha([(n, k) for n in range(4) for k in range(2)])
    tr = dict(tr, _sha=sha, _meta=dict(step_dt=0.02))
    seen = _spy(monkeypatch)
    res = uf.fa_readout(Perfect(A, B), STATS, {"s": tr}, 0, tmp_path / "cache", dict(version=ur.CACHE_VERSION), n_boot=50)
    assert res["s"]["events"]["fall"] > 0 and _all_dev(seen, sha)
    vals = [v for cell in res["s"]["offsets"].values() for v in cell.values()]
    assert vals and all(abs(v["signed_head_mean"]) < 1e-3 and abs(v["signed_mean_path"]) < 1e-3 for v in vals)
    con = [v for cell in res["s"]["contrasts"].values() for v in cell.values()]
    assert con and all(abs(v["diff"]) < 1e-3 and max(map(abs, v["ci"])) < 1e-3 for v in con)


def test_fb_second_most_unstable_known_answer_and_cue_identity():
    tilt = np.zeros((ur.H, 6, 1))
    tilt[3, :, 0] = [0, 3, 30, 6, 15, 9]                  # path 0 = mean path; heads 1..5
    d = dict(tilt=tilt, rate=np.zeros_like(tilt), tilt_now=np.zeros(1), stock=np.zeros((ur.H, 1)))
    s = uf.fb_scores(d, dict(tilt_deg=30.0, rate_deg_s=10.0))
    assert (s["second_path/h8"][0], s["worst_path/h8"][0], s["cue/h8"][0]) == (0.5, 1.0, 0.0)
    assert s["mean_of_paths/h8"][0] == pytest.approx(0.42)
    tr = random_trace(T=300, N=4, falls=((200, 0), (250, 2)), timeouts=())
    r = ur.grid_rows(tr, "s", "0" * 64, ("dev", "cal", "fresh"))
    d = ur.derive(ur.rollout(real_model(), STATS, tr, np.column_stack([r["t"], r["n"]])), STATS, 0.02)
    rule = dict(tilt_deg=30.0, rate_deg_s=float(np.median(d["rate"][0, 0])))
    s, add = uf.fb_scores(d, rule), ur.additions(d, rule)
    np.testing.assert_array_equal(s["cue/h8"], add["cue/h8"])
    np.testing.assert_array_equal(s["mean_rule/h8"], add["mean_rule/h8"])
    assert (s["second_path/h8"] <= s["worst_path/h8"]).all()


def test_followups_read_dev_only_and_refuse_other_splits_and_unread_traces(tmp_path, monkeypatch):
    wm, traces = _saved(tmp_path, monkeypatch)
    cache = tmp_path / "cache"
    ur.run_dev(wm, traces, tmp_path / "dev", cache, actions="policy", n_boot=20, target_fa=0.2)
    sha = ur.sha256(traces[0][1])
    seen = _spy(monkeypatch)
    res = uf.run_fb(wm, traces, tmp_path / "dev", tmp_path / "fb", cache)
    assert _all_dev(seen, sha) and set(res["table"]["src"]) >= set(uf.FB_SCORES)
    assert all(res["table"]["src"][k]["fa"] <= 0.2 + 1e-12 for k in uf.FB_SCORES)      # common budget, one source
    uf.run_fa(wm, traces, tmp_path / "dev", tmp_path / "fa", cache, n_boot=20)
    assert _all_dev(seen, sha) and (tmp_path / "fa" / "followup_fa.txt").exists()
    n_seen = len(seen)
    res = uf.run_fc(wm, traces, tmp_path / "dev", tmp_path / "fc", cache)
    assert len(seen) == n_seen                                        # fc: the dev run's rows, every rollout from the cache
    assert res["recorded_rollouts_in_cache"] == {"src": False} and set(res["table"]["src"]) >= set(uf.FC_SCORES)
    assert "EXPLORATORY, development data only, no claim" in (tmp_path / "fc" / "followup_fc.txt").read_text()
    assert set(res["sources"]["src"]["q2"]) == {f"{c}/h{h}" for c in uf.FC_COMPS for h in ur.STEPS}
    for split in ("fresh", "cal"):
        with pytest.raises(SystemExit, match="dev split only"):
            uf.run_fc(wm, traces, tmp_path / "dev", tmp_path / f"w_{split}", cache, split=split)
        with pytest.raises(SystemExit, match="dev split only"):
            uf.run_fb(wm, traces, tmp_path / "dev", tmp_path / f"x_{split}", cache, split=split)
        with pytest.raises(SystemExit, match="dev split only"):
            uf.run_fa(wm, traces, tmp_path / "dev", tmp_path / f"y_{split}", cache, split=split)
    other = tmp_path / "other.npz"                                    # e.g. a new recording: never read by a dev run
    with np.load(traces[0][1]) as z:
        tr = {k: z[k] for k in z.files}
    tr["metadata"] = np.array(json.dumps(dict(json.loads(str(tr["metadata"])), note="new recording")))
    np.savez(other, **tr)
    with pytest.raises(SystemExit, match="not read by this dev run"):
        uf.run_fa(wm, [("new", other)], tmp_path / "dev", tmp_path / "z", cache)
    with pytest.raises(SystemExit, match="not read by this dev run"):
        uf.run_fc(wm, [("new", other)], tmp_path / "dev", tmp_path / "z", cache)
    assert not (tmp_path / "z").exists() and not list(tmp_path.glob("**/*ledger*"))


# ---------------------------------------------------------------- fc (forecast check)
def test_fc_kinematic_projection_known_answer():
    g, w = np.array([[0.0, 0.0, -1.0]]), np.array([[0.5, 0.0, 0.0]])
    assert ur.tilt_deg(uf.kin_gravity(g, w, 0.4))[0] == pytest.approx(np.degrees(0.2))     # roll 0.5 rad/s for 0.4 s
    np.testing.assert_array_equal(uf.kin_gravity(g, np.zeros((1, 3)), 0.4), g)              # no rotation: unchanged
    rng = np.random.default_rng(0)
    g0, w0 = rng.normal(size=(50, 3)), rng.normal(size=(50, 3))
    ge = g0.copy()
    for _ in range(4000):                                         # g_dot = g x w, small Euler steps
        ge = ge + 1e-4 * np.cross(ge, w0)
    got = uf.kin_gravity(g0, w0, 0.4)
    np.testing.assert_allclose(got, ge, atol=2e-3)
    np.testing.assert_allclose(np.linalg.norm(got, axis=-1), np.linalg.norm(g0, axis=-1))
    dt = 1e-6                                                     # same rule as ur.tilt_rate
    np.testing.assert_allclose((ur.tilt_deg(uf.kin_gravity(g0, w0, dt)) - ur.tilt_deg(g0)) / dt, ur.tilt_rate(g0, w0, dt),
                               rtol=1e-3, atol=1e-3)


def test_fc_strata_top_decile_and_pooled_auroc():
    rng = np.random.default_rng(0)
    cue = rng.random(2000)
    strata = uf.strata_of(cue)
    assert np.bincount(strata).tolist() == [400] * uf.FC_STRATA
    err = 10 * cue + rng.random(2000)
    bad = uf.top_error(err, strata)
    assert [int(bad[strata == s].sum()) for s in range(uf.FC_STRATA)] == [40] * uf.FC_STRATA
    per, pooled = uf.pooled_auroc(err, bad, strata)
    assert per == [1.0] * uf.FC_STRATA and pooled == 1.0
    _, pooled = uf.pooled_auroc(strata.astype(float), bad, strata)        # ranks strata only: 0.5 within them
    assert pooled == 0.5
    shuffled = err.copy()
    for s in range(uf.FC_STRATA):
        shuffled[strata == s] = rng.permutation(err[strata == s])
    assert abs(uf.pooled_auroc(shuffled, bad, strata)[1] - 0.5) < 0.06


def test_fc_near_fall_onsets_strict_and_loose_recovery():
    T, N = 400, 4
    tr = random_trace(T=T, N=N, falls=((180, 3),), timeouts=(), seed=0)
    tr["state"][..., 0:6] = 0
    tr["state"][..., 6:9] = [0, 0, -1]
    tilted = lambda deg: [np.sin(np.radians(deg)), 0, -np.cos(np.radians(deg))]
    tr["state"][100:102, 0, 6:9] = tilted(25)                   # env 0: near-fall, then 12 deg to the window end
    tr["state"][102:300, 0, 6:9] = tilted(12)                   #   -> unresolved (strict 10 deg), recovered (loose 15)
    tr["state"][100, 1, 6:9] = tilted(25)                       # env 1: near-fall, again 10 rows later, then calm
    tr["state"][110, 1, 6:9] = tilted(25)                       #   -> one onset (110 has a near-fall row before it)
    tr["state"][10, 2, 6:9] = tilted(25)                        # env 2: < 25 calm rows before it -> no onset
    tr["state"][350, 2, 6:9] = tilted(25)                       #   follow-up not observed -> no onset
    tr["state"][100, 3, 6:9] = tilted(25)                       # env 3: falls 80 rows later -> not a near-fall
    sha = _dev_sha([(0, 0), (1, 0), (2, 0), (3, 0), (3, 1)])
    got = {(x["n"], x["r"]): x["recovered"] for x in uf.near_fall_onsets(tr, "s", sha)}
    assert got == {(0, 100): dict(strict=False, loose=True), (1, 100): dict(strict=True, loose=True)}
    assert uf.RECOVERY["strict"] == (uf.STABLE_TILT_DEG, uf.STABLE_RATE_DEG_S, uf.RECOVER_ROWS) == (10.0, 60.0, 25)
    assert uf.RECOVERY["loose"] == (15.0, 90.0, 15)


def test_fc_perfect_model_same_rows_zero_wm_error():
    torch.manual_seed(0)
    A = torch.eye(45) * 0.9 + torch.randn(45, 45) * 0.01
    B = torch.randn(45, 12) * 0.05
    tr = linear_trace(A, B, T=300, N=4)
    r = ur.grid_rows(tr, "s", "0" * 64, ("dev", "cal", "fresh"))
    o = np.column_stack([r["t"], r["n"]])
    ro = ur.rollout(Perfect(A, B), STATS, tr, o)                              # recorded actions
    f = uf.fc_source(tr, o, ro, STATS, dict(tilt_deg=30.0, rate_deg_s=50.0), 0.02, rec=ro)
    assert set(f["fc"]) == {"persist", "kin", "wm", "wm_recorded"}
    for h in ur.STEPS:
        for c in uf.FC_COMPS:
            assert all(len(f["fc"][m][h][c]) == len(o) for m in f["fc"])         # every method on the same rows
            assert np.abs(f["fc"]["wm"][h][c] - f["truth"][h][c]).max() < 1e-3
            assert np.abs(f["dis"][h][c]).max() < 1e-3
        assert np.abs(f["fc"]["persist"][h]["vx"] - f["truth"][h]["vx"]).mean() > 1e-2
    assert all(len(v) == len(o) and np.isfinite(v).all() for v in f["scores"].values())
    f["scores"]["cue/h8+u"] = f["scores"]["cue/h8"]
    C, inv = uf.episode_counts(r["episode"], 20)
    out = uf.fc_readout(r, f, [], {k: 0.0 for k in uf.FC_SCORES}, C, inv)
    assert out["rows"] == len(o) and out["subsets"]["fall_zone"] > 0
    assert out["q1"]["wm/h8/tilt"]["all"]["abs"]["mean"] < 1e-3 and out["q1"]["persist/h8/vx"]["all"]["abs"]["mean"] > 1e-2
    assert set(out["near_fall"]["alarm"]["cue_now"]) == {"strict_recovered", "strict_unresolved", "loose_recovered",
                                                         "loose_unresolved"}
