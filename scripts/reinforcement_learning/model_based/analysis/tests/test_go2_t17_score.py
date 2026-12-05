"""T17 scorer: the scoring set is exactly the withheld episodes split by friction; endpoint arithmetic; the verdict
against the frozen bar; the torch episode pass matches go2_g0_replay.episode_context."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

AN = Path(__file__).resolve().parents[1]
for p in (str(AN.parent), str(AN), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

import go2_t17_pool_check as pc  # noqa: E402
import go2_t17_score as sc  # noqa: E402
from test_go2_t17_pool_check import build  # noqa: E402

BAR = dict(metric="vxy_rmse_25", condition="shifted", gain=0.10, guard_mean=1.05, guard_each=1.10, separability=0.5)


def test_scoring_set_is_the_withheld_episodes_by_friction(tmp_path, monkeypatch):
    root, out = build(tmp_path, monkeypatch)
    chk = tmp_path / "pool_check.json"
    chk.write_text(json.dumps(pc.check_pool(out, root)))
    eps = sc.scoring_episodes(out, chk)
    assert {t for t, _, _ in eps["nominal"]} == {"f100k1", "f100k2"} and {t for t, _, _ in eps["shifted"]} == {"f030k1", "f030k2"}
    for cond in eps:
        for tag, _, h in eps[cond]:
            assert h in json.loads((out / "prepare" / "data" / tag / "withheld.json").read_text())


def test_rollout_metrics_arithmetic():
    n, E = 4, 2
    truth = {m: np.zeros((n, 45)) for m in sc.STEPS}
    for m in truth:
        truth[m][:, 8] = -1.0                                     # upright
    kept = {m: np.repeat(truth[m][:, None], E, 1).copy() for m in sc.STEPS}
    kept[25][:, :, 0] = 0.3                                       # vx error 0.3 m/s on every start and head
    kept[25][:, 1, 3] = 0.2                                       # head 1: roll-rate error 0.2 rad/s
    g = np.array([np.sin(np.radians(10)), 0, -np.cos(np.radians(10))])
    kept[50][:, 0, 6:9] = g                                       # head 0 tilted 10 deg at step 50
    r = sc.rollout_metrics(kept, truth)
    assert r["vxy_rmse_25"] == pytest.approx(0.3) and r["vxy_rmse_50"] == 0
    assert r["per_head"]["25"]["angvel_rmse"] == pytest.approx([0, 0.2]) and r["angvel_rmse_25"] == pytest.approx(np.sqrt(.02))
    assert r["per_head"]["50"]["tilt_rmse"] == pytest.approx([10, 0]) and r["tilt_rmse_50"] == pytest.approx(np.sqrt(50))
    assert r["components"]["25"]["lin_vel"] == pytest.approx(np.sqrt(.09 / 3)) and set(r["components"]) == {"1", "8", "25", "50"}


def test_stop_and_spread_rules():
    E = 2
    fall = np.zeros((E, 30))
    fall[0, 25] = .9                                               # head 0 stops in the last 11 rows; head 1 misses
    early = np.zeros((E, 30))
    early[:, 5] = .9                                               # too early: missed by both
    to = np.zeros((E, 40))
    to[1, 10] = .7                                                 # head 1 false stop
    r = sc.stop_metrics([fall, early, to], ["fall", "fall", "time_out"])
    assert r["falls"] == 2 and r["missed_stops"] == pytest.approx(0.75) and r["false_stops"] == pytest.approx(0.5)
    st = sc.by_stage([1, 1, 2], ["fall", "fall", "time_out"], [fall, early, to], [(0, 32), (2, 32), (2, 82)])
    assert st["1"] == dict(episodes=2, starts=1, falls=2, time_outs=0, missed_stops=0.75, false_stops=st["1"]["false_stops"])
    assert st["2"]["starts"] == 2 and st["2"]["false_stops"] == pytest.approx(0.5) and np.isnan(st["1"]["false_stops"])
    s = sc.spread_metrics([np.r_[np.nan, np.ones(29)], np.r_[np.nan, np.zeros(10), 2 * np.ones(30)]], ["time_out", "fall"])
    assert s == dict(disagreement_time_out_rows=1.0, disagreement_pre_fall_25=2.0)


def table(unc, uni, cur, nom_unc=(1., 1., 1.), nom_uni=(1., 1., 1.)):
    mk = lambda sh, no: {str(s): dict(shifted=dict(vxy_rmse_25=a, tilt_rmse_50=1.), nominal=dict(vxy_rmse_25=b, tilt_rmse_50=1.))  # noqa: E731
                         for s, a, b in zip((21, 22, 23), sh, no)}
    return dict(uncertainty=mk(unc, nom_unc), uniform=mk(uni, nom_uni), curriculum=mk(cur, (1., 1., 1.)))


def test_verdict_rules():
    pos = sc.verdict(table((.8, .8, .85), (1, 1, 1), (1, 1, 1)), BAR, 0.1)
    assert pos["verdict"] == "POSITIVE" and pos["gain"]["uniform"]["mean"] == pytest.approx((.2 + .2 + .15) / 3)
    small = sc.verdict(table((.95, .95, .95), (1, 1, 1), (1, 1, 1)), BAR, 0.1)
    assert small["verdict"] == "INCONCLUSIVE"                             # gain below 0.10
    one_bad = sc.verdict(table((.7, .7, 1.05), (1, 1, 1), (1, 1, 1)), BAR, 0.1)
    assert one_bad["verdict"] == "INCONCLUSIVE" and not one_bad["gain"]["uniform"]["all_positive"]
    worse = sc.verdict(table((.8, .8, .8), (1, 1, 1), (.7, .7, .7)), BAR, 0.1)
    assert worse["verdict"] == "NEGATIVE"                                 # curriculum is better
    guard = sc.verdict(table((.5, .5, .5), (1, 1, 1), (1, 1, 1), nom_unc=(1.02, 1.02, 1.2)), BAR, 0.1)
    assert guard["verdict"] == "NEGATIVE" and not guard["guard"]["met"] and guard["guard"]["max"] == pytest.approx(1.2)
    same = sc.verdict(table((.8, .8, .8), (1, 1, 1), (1, 1, 1)), BAR, 0.6)
    assert same["verdict"] == "INCONCLUSIVE" and not same["separable"]   # the two rules picked mostly the same blocks
    same_bad = sc.verdict(table((.8, .8, .8), (1, 1, 1), (.5, .5, .5)), BAR, 0.6)
    assert same_bad["verdict"] == "INCONCLUSIVE"                          # curriculum not read when not separable
    alt = sc.verdict(table((.8, .8, .8), (1, 1, 1), (1, 1, 1)), dict(BAR, metric="tilt_rmse_50"), 0.1)
    assert alt["verdict"] == "NEGATIVE" and alt["gain"]["uniform"]["mean"] == 0      # another frozen metric: no gain
    t = sc.paired_table(table((.8, .8, .8), (1, 1, 1), (1, 1, 1)))
    assert t["shifted"]["vxy_rmse_25"]["uniform"] == pytest.approx([-.2, -.2, -.2])
    with pytest.raises(ValueError, match="unpaired"):
        bad = table((.8, .8, .8), (1, 1, 1), (1, 1, 1))
        del bad["curriculum"]["23"]
        sc.verdict(bad, BAR, 0.1)


def test_cli_verdict(tmp_path):
    t = table((.8, .8, .85), (1, 1, 1), (1, 1, 1))
    for arm, seeds in t.items():
        for s, r in seeds.items():
            (tmp_path / "scores" / f"{arm}_s{s}").mkdir(parents=True)
            (tmp_path / "scores" / f"{arm}_s{s}" / "score.json").write_text(json.dumps(dict(results=r)))
    (tmp_path / "bar.json").write_text(json.dumps(BAR))
    (tmp_path / "cmp.json").write_text(json.dumps(dict(jaccard={"curriculum_s21|uncertainty_s21": 0.2})))
    assert sc.main(["verdict", "--scores", str(tmp_path / "scores"), "--bar", str(tmp_path / "bar.json"),
                    "--compare", str(tmp_path / "cmp.json"), "--out", str(tmp_path / "v")]) == 0
    assert json.loads((tmp_path / "v" / "verdict.json").read_text())["verdict"] == "POSITIVE"


def test_episode_pass_matches_episode_context():
    torch = pytest.importorskip("torch")
    rsl = pytest.importorskip("rsl_rl.modules")
    import go2_g0_replay as rp
    from configs.go2_flat_cfg import Go2FlatConfig
    torch.manual_seed(0)
    mac = Go2FlatConfig().model_architecture_config
    sd = rsl.SystemDynamicsEnsemble(45, 12, 0, 8, 1, "cpu", ensemble_size=5, history_horizon=mac.history_horizon,
                                    architecture_config=mac.architecture_config).eval()
    g = np.random.default_rng(2)

    class Ep:
        S, A, L = g.normal(size=(30, 45)).astype(np.float32), g.normal(size=(30, 12)).astype(np.float32), 30
    P, spread = sc.episode_pass(sd, Ep, "cpu")
    P0, _ = rp.episode_context(sd, Ep, "cpu")
    np.testing.assert_allclose(P[:, 1:], P0[:, 1:], rtol=1e-4, atol=1e-6)
    assert np.isnan(spread[0]) and np.all(spread[1:] > 0)
