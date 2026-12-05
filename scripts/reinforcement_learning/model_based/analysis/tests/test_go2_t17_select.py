"""T17 selection writer on the synthetic T16 launch of test_go2_t17_pool_check: candidates come only from E22 training
episodes, each arm selects as specified, the written folder gives the fitter exactly K x (B - 39) windows next to the
unchanged base segments, and held-out rows are refused."""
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
import go2_t17_select as sel  # noqa: E402
from test_go2_t17_pool_check import build, trace  # noqa: E402

B = 40


@pytest.fixture
def pool(tmp_path, monkeypatch):
    root, out = build(tmp_path, monkeypatch)
    res = pc.check_pool(out, root)
    assert res["ok"]
    chk = tmp_path / "pool_check.json"
    chk.write_text(json.dumps(res))
    base = tmp_path / "d6b"
    (base / "segments").mkdir(parents=True)
    rows = sel.episode_rows(trace(5), 0, 0, 40)[0]
    np.savetxt(base / "segments" / "r0_env000_r00000.csv", rows, delimiter=",", fmt="%.9g")
    (base / "segments" / "manifest.csv").write_text(f"name,steps,rows,num_envs\nr0_env000_r00000,{len(rows)},{len(rows)},1\n")
    (base / "startup.json").write_text(json.dumps(dict(segments=["r0_env000_r00000"])))
    return root, out, chk, base


def test_candidates_cover_training_episodes_only(pool):
    root, out, chk, _ = pool
    cand, meta = sel.candidates(out, chk, B)
    assert meta["windows_per_block"] == 1 and meta["count"] == len(cand["rec"]) > 0
    assert [r["tag"] for r in meta["recordings"]] == ["f100k1", "f030k1", "f100k2", "f030k2"]      # probes never
    for r, rec in enumerate(meta["recordings"]):
        held = {(d["env"], d["first"]) for d in
                json.loads((out / "prepare" / "data" / rec["tag"] / "withheld.json").read_text())}
        mine = {(int(e), int(f)) for e, f in zip(cand["env"][cand["rec"] == r], cand["first"][cand["rec"] == r])}
        assert held and not held & mine
    rows = sel.block_rows(cand, meta, np.arange(meta["count"]))
    # each block: B consecutive prepared rows, no episode end before its last row; startup blocks begin at the reset row
    assert rows.shape == (meta["count"], B, 66) and not (rows[:, :-1, -1] > 0.5).any()
    st = np.flatnonzero(cand["startup"])
    assert len(st) and np.all(rows[st, 0, 33:45] == 0) and np.all(rows[st, 0, 57:] == 0)
    np.testing.assert_allclose(cand["difficulty"], [sel.cue(r[:, :45]).max() for r in rows])


def test_arms_select_as_specified():
    cand = dict(rec=np.zeros(6, np.int16), difficulty=np.array([.1, .9, .5, .9, .2, .3]))
    assert sel.select(cand, "curriculum", 3).tolist() == [1, 2, 3]                       # top 3, ties by index
    u = np.array([5., 1., 1., 0., 9., 2.])
    assert sel.select(cand, "uncertainty", 2, unc=u).tolist() == [0, 4]
    a, b = sel.select(cand, "uniform", 3, seed=21), sel.select(cand, "uniform", 3, seed=22)
    assert a.tolist() == sel.select(cand, "uniform", 3, seed=21).tolist() and len(set(a)) == 3 and a.tolist() != b.tolist()
    for bad in (dict(arm="uniform", k=3), dict(arm="uncertainty", k=2, unc=u[:5]), dict(arm="curriculum", k=7)):
        with pytest.raises(ValueError):
            sel.select(cand, **bad)
    assert sel.jaccard([1, 2, 3], [2, 3, 4]) == 0.5


def test_spread_score_uses_rows_with_full_history():
    m = np.zeros((5, 2, 9, 45))
    m[:, 0, 3:] = np.arange(5)[:, None, None]               # spread only from index 3 (row 4) on
    m[:, 1, :3] = np.arange(5)[:, None, None]               # spread only before
    s = sel.spread_score(m, history=4)
    assert s[0] == pytest.approx(np.std(np.arange(5), ddof=1)) and s[1] == 0


def test_write_selection_gives_the_fitter_k_windows(pool, tmp_path):
    root, out, chk, base = pool
    cand, meta = sel.candidates(out, chk, B)
    k = 3
    idx = sel.select(cand, "curriculum", k)
    groups = sel.held_groups_for(meta, root / "r0" / "round0.npz", root / "r0" / "withheld.json")
    s = sel.write_selection(cand, meta, idx, base, tmp_path / "arm", dict(arm="curriculum"), groups)
    seg = tmp_path / "arm" / "segments"
    man = (seg / "manifest.csv").read_text().splitlines()
    assert man[-1] == f"t17_sel,{B},{k * B},{k}" and (seg / "r0_env000_r00000.csv").is_symlink()
    data = np.loadtxt(seg / "t17_sel.csv", delimiter=",", dtype=np.float32)
    np.testing.assert_allclose(data.reshape(k, B, -1), sel.block_rows(cand, meta, idx), rtol=1e-6, atol=1e-6)
    # the fitter's rule (fit_world_model_go2_pilot_segments): W = steps - seq_len + 1 per env, valid if no end flag
    # in rows [i, i + seq_len - 2]
    w = data.reshape(k, B, -1)[:, :, -1]
    valid = [(w[e, i:i + 39] <= .5).all() for e in range(k) for i in range(B - 40 + 1)]
    assert sum(valid) == s["windows"] == k * meta["windows_per_block"]
    assert (tmp_path / "arm" / "startup.json").read_bytes() == (base / "startup.json").read_bytes()
    assert set(s["split_proof"]) == {"f100k1_withheld", "f030k1_withheld", "f100k2_withheld", "f030k2_withheld",
                                     "round0_withheld"} and not any(g["found"] for g in s["split_proof"].values())
    assert [b["id"] for b in s["blocks"]] == [sel.block_id(cand, meta, c) for c in idx]
    with pytest.raises(FileExistsError):
        sel.write_selection(cand, meta, idx, base, tmp_path / "arm", {}, [])


def test_held_out_rows_are_refused(pool, tmp_path):
    root, out, chk, base = pool
    cand, meta = sel.candidates(out, chk, B)
    idx = np.arange(2)
    rows = sel.block_rows(cand, meta, idx)
    leak = [("leak", dict(sel.load_trace(meta["recordings"][int(cand["rec"][0])]["path"])),
             [(int(cand["env"][0]), int(cand["first"][0]), int(cand["first"][0]) + B - 2)])]
    assert sel.split_proof(rows, leak)["leak"]["found"] > 0
    with pytest.raises(ValueError, match="held-out rows"):
        sel.write_selection(cand, meta, idx, base, tmp_path / "x", {}, leak)


def test_cli_end_to_end_and_compare(pool, tmp_path):
    root, out, chk, base = pool
    c = tmp_path / "cands"
    assert sel.main(["candidates", "--t16-out", str(out), "--pool-check", str(chk), "--block", str(B), "--out", str(c)]) == 0
    cand, meta = sel._load_cands(c)
    u = np.linspace(0, 1, meta["count"])
    np.savez(tmp_path / "u.npz", disagreement=u, info=np.array(json.dumps(dict(candidates_sha256=meta["candidates_sha256"]))))
    dirs = []
    for arm, seed in (("uniform", 21), ("curriculum", 21), ("uncertainty", 21)):
        d = tmp_path / "sel" / f"{arm}_s{seed}"
        assert sel.main(["select", "--candidates", str(c), "--arm", arm, "--k", "2", "--seed", str(seed),
                         "--disagreement", str(tmp_path / "u.npz"), "--base-data", str(base), "--out", str(d)]) == 0
        dirs.append(d)
    assert json.loads((dirs[2] / "selection.json").read_text())["composition"]["blocks"] == 2
    assert sel.main(["compare", *map(str, dirs), "--candidates", str(c), "--disagreement", str(tmp_path / "u.npz"),
                     "--out", str(tmp_path / "compare.json")]) == 0
    r = json.loads((tmp_path / "compare.json").read_text())
    assert set(r["jaccard"]) == {"curriculum_s21|uncertainty_s21", "curriculum_s21|uniform_s21", "uncertainty_s21|uniform_s21"}
    assert r["composition"]["uncertainty_s21"]["mean_disagreement"] == pytest.approx(u[-2:].mean())


def test_head_means_match_the_stepwise_library_forward():
    torch = pytest.importorskip("torch")
    rsl = pytest.importorskip("rsl_rl.modules")
    import go2_g0_replay as rp
    from configs.go2_flat_cfg import Go2FlatConfig
    torch.manual_seed(0)
    mac = Go2FlatConfig().model_architecture_config
    sd = rsl.SystemDynamicsEnsemble(45, 12, 0, 8, 1, "cpu", ensemble_size=5, history_horizon=mac.history_horizon,
                                    architecture_config=mac.architecture_config).eval()
    g = np.random.default_rng(1)
    S, A = g.normal(size=(3, 12, 45)).astype(np.float32), g.normal(size=(3, 12, 12)).astype(np.float32)
    got = sel.head_means(sd, S, A, "cpu")
    import go2_t10_perturb_check as pk
    for m in range(5):                      # a #10 member at scale 0 read through head m = the stock head m
        np.testing.assert_allclose(sel.head_means(pk.perturbed(sd, 0.0, m, 1000), S, A, "cpu", only=m)[0], got[m],
                                   rtol=1e-5, atol=1e-6)
    assert not np.allclose(sel.head_means(pk.perturbed(sd, 0.04, 0, 1000), S, A, "cpu", only=0)[0], got[0])
    sd.reset()
    for t in range(11):
        means, _ = rp.all_heads(sd, torch.from_numpy(S[:, t:t + 1]), torch.from_numpy(A[:, t + 1:t + 2]))
        np.testing.assert_allclose(got[:, :, t], means.numpy(), rtol=1e-4, atol=1e-5)
    sd.reset()


def test_changed_withheld_list_is_refused(pool):
    root, out, chk, _ = pool
    w = out / "prepare" / "data" / "f030k1" / "withheld.json"
    w.write_text(w.read_text() + " ")
    with pytest.raises(ValueError, match="differs from the T16 prepare manifest"):
        sel.candidates(out, chk, B)
