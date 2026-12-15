"""T28 split and draws: the fixed env-stream rule (data-independent, disjoint halves), whole env streams with provenance,
refusal of a wrong friction / another policy / held-out overlap (raw and derived files), the shared source giving
identical training and withheld files in both refits through the real prepare, and the draw replay of a real CPU fit by
source and friction (startup draws included)."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

MB = Path(__file__).resolve().parents[2]
for p in (str(MB), str(MB / "analysis"), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)
import go2_multistage_prepare as mp  # noqa: E402
import go2_t28_launch as L  # noqa: E402
import go2_t28_split as sp  # noqa: E402
from test_go2_startup_prepare import startup_trace  # noqa: E402

ENVS, STEPS, TAKE = 8, 300, 4


def recording(path, seed=0, sha="start", friction=0.3, envs=ENVS):
    tr = startup_trace(seed=seed, T=STEPS, N=envs)
    m = json.loads(str(tr["metadata"]))
    m.update(num_envs=envs, num_steps=STEPS, checkpoint_sha256=sha, seed=seed, push_enabled=False,
             friction_shift=dict(factor=friction, verified=True) if friction != 1.0 else None)
    tr["metadata"] = np.array(json.dumps(m))
    np.savez(path, **tr)
    return path


def block(tmp_path, held=(), **kw):
    x, n = recording(tmp_path / "batch.npz", seed=1), recording(tmp_path / "nominal.npz", seed=2, friction=1.0)
    return sp.split_block(1, x, n, "start", 0.3, ENVS, STEPS, TAKE, list(held), tmp_path / "split", **kw), x, n


def test_the_rule_is_fixed_and_independent_of_the_data():
    a = sp.select(1)
    assert a == sp.select(1) and a != sp.select(2)
    assert a["shared"][:6] == [0, 1, 2, 4, 5, 6] and a["nominal_half"][:6] == [0, 1, 2, 3, 8, 9]   # pinned: block 1
    for b in (1, 2, 3):
        s = sp.select(b)
        assert len(s["shared"]) == len(s["shift_rest"]) == len(s["nominal_half"]) == 32
        assert sorted(s["shared"] + s["shift_rest"]) == list(range(64))
    with pytest.raises(sp.Refused):
        sp.select(1, 64, 30)


def test_whole_streams_with_provenance(tmp_path):
    r, x, n = block(tmp_path, held=[recording(tmp_path / "probe.npz", seed=3)])
    ids = sp.select(1, ENVS, TAKE)
    assert r["env_ids"] == ids and r["audit"]["ok"] and r["fresh_env_steps"] == dict(shift_only=2 * TAKE * STEPS, mixed=2 * TAKE * STEPS)
    for role, src in (("shared", x), ("shift_rest", x), ("nominal_half", n)):
        with np.load(tmp_path / "split" / f"{role}.npz") as z, np.load(src) as s:
            m = json.loads(str(z["metadata"]))
            assert m["num_envs"] == TAKE and m["t28_slice"]["env_ids"] == ids[role] and m["checkpoint_sha256"] == "start"
            assert all(np.array_equal(z[k], s[k][:, ids[role]]) for k in s.files if k != "metadata")
            assert m["verified_terminal_rows"] == int(z["done"].sum())
    assert json.loads((tmp_path / "split" / "provenance.json").read_text())["slices"]["shared"]["source_sha256"] == L.sha256(x)


@pytest.mark.parametrize("what, match", [("x030 friction", "expected x0.3"), ("nominal friction", "friction shift"),
                                         ("policy", "not the start"), ("envs", "expected 8 x 300")])
def test_refuses_a_wrong_source(tmp_path, what, match):
    x = recording(tmp_path / "batch.npz", seed=1, friction=0.5 if what == "x030 friction" else 0.3,
                  sha="other" if what == "policy" else "start", envs=6 if what == "envs" else ENVS)
    n = recording(tmp_path / "nominal.npz", seed=2, friction=0.3 if what == "nominal friction" else 1.0)
    with pytest.raises(sp.Refused, match=match):
        sp.split_block(1, x, n, "start", 0.3, ENVS, STEPS, TAKE, [], tmp_path / "split")
    assert not (tmp_path / "split" / "shared.npz").exists()


def test_refuses_held_out_overlap_with_raw_and_derived_files(tmp_path):
    # a held-out recording that holds two env streams of the x0.30 batch (rows overlap), and one that IS the nominal file
    recording(tmp_path / "batch.npz", seed=1)
    with np.load(tmp_path / "batch.npz") as z:
        tr = {k: (z[k][:, [0, 1]] if k != "metadata" else z[k]) for k in z.files}
    m = json.loads(str(tr["metadata"]))
    m.update(num_envs=2, verified_terminal_rows=int(tr["done"].sum()))
    tr["metadata"] = np.array(json.dumps(m))
    np.savez(tmp_path / "t24_trace.npz", **tr)
    with pytest.raises(sp.Refused, match="overlap") as e:
        block(tmp_path, held=[tmp_path / "t24_trace.npz"])
    a = json.loads((tmp_path / "split" / "provenance.json").read_text())["audit"]["held_out"][0]
    assert a["overlap"]["raw_x030"] > 0 and a["overlap"]["raw_nominal"] == 0 and a["overlap"]["shared"] > 0   # env 0 is shared
    assert "t24_trace" in str(e.value)


def test_refuses_a_held_out_file_that_is_a_fresh_file(tmp_path):
    n = recording(tmp_path / "cal.npz", seed=2, friction=1.0)               # the calibration recording = the nominal batch
    with pytest.raises(sp.Refused, match="overlap"):
        block(tmp_path, held=[n])
    a = json.loads((tmp_path / "split" / "provenance.json").read_text())["audit"]["held_out"][0]
    assert a["same_file"] == ["raw_nominal"]


def pools(tmp_path):
    """The two refits' pools of one block through the real prepare: T16-like source + o1 shared + o2 (rest or nominal)."""
    block(tmp_path)
    k0 = recording(tmp_path / "k0.npz", seed=10)
    d = tmp_path / "split"
    out = {}
    for arm, o2 in (("S", "shift_rest"), ("M", "nominal_half")):
        out[arm] = tmp_path / f"r1{arm}" / "data"
        mp.prepare_multistage([("k0", "k0", k0), ("o1", "o1", d / "shared.npz"), ("o2", "o2", d / f"{o2}.npz")], out[arm],
                              probes=[recording(tmp_path / f"probe_{arm}.npz", seed=3)])
    return out


def test_the_shared_source_gives_identical_splits_in_both_refits(tmp_path):
    out = pools(tmp_path)
    a, b = (json.loads((out[k] / "manifest.json").read_text()) for k in "SM")
    assert L.tree(out["S"] / "o1") == L.tree(out["M"] / "o1") and len(L.tree(out["S"] / "o1")) > 3
    assert a["outputs"]["o1_withheld_sha256"] == b["outputs"]["o1_withheld_sha256"] and a["sources"]["o1"] == b["sources"]["o1"]
    assert a["sources"]["o1"]["counts"]["withheld"] > 0                                    # the E22 split is exercised
    assert a["sources"]["o2"]["sha256"] != b["sources"]["o2"]["sha256"]                     # the arm-specific source differs
    names = lambda d: {p.name for p in (d / "segments").glob("o1_*.csv")}
    assert names(out["S"]) == names(out["M"]) and all(
        L.sha256(out["S"] / "segments" / n) == L.sha256(out["M"] / "segments" / n) for n in names(out["S"]))


def test_draw_replay_of_a_real_fit_by_source_and_friction(tmp_path):
    pytest.importorskip("rsl_rl.modules")
    torch = pytest.importorskip("torch")
    import go2_t16_horizon_pilot as hp
    import go2_t28_draws as dr
    from test_go2_g0 import fake_go2_wm
    pool = pools(tmp_path)["M"]
    stats = dict(state_mean=np.zeros(45, np.float32), state_std=np.ones(45, np.float32),
                 action_mean=np.zeros(12, np.float32), action_std=np.ones(12, np.float32))
    np.savez(tmp_path / "norm.npz", **stats)
    init = fake_go2_wm(tmp_path / "init.pt", stats)
    out = tmp_path / "fit" / "wm.pt"
    sys.argv = ["x", "--data", str(pool / "segments"), "--startup-segments", str(pool / "startup.json"), "--norm",
                str(tmp_path / "norm.npz"), "--init", str(init), "--output", str(out), "--forecast", "24", "--iterations", "4",
                "--num-mini-batches", "5", "--mini-batch-size", "16", "--lr", "1e-3", "--seed", "21", "--device", "cpu"]
    hp.main()
    pj = Path(str(out) + ".pilot.json")
    assert dr.main(["--pool", str(pool), "--pilot", str(pj), "--out", str(tmp_path / "draws")]) == 0
    r = json.loads((tmp_path / "draws" / "draws.json").read_text())
    p = json.loads(pj.read_text())
    assert r["reproduced"] and r["standard_draws"] == p["standard_draws"] and r["startup_minibatches"] == p["startup_minibatches"]
    assert r["startup_draws"] == 16 * p["startup_minibatches"] and r["standard_draws"] + r["startup_draws"] == 4 * 5 * 16
    by = r["by_source"]
    assert set(by) == {"k0", "o1", "o2"} and by["o2"]["friction"] == 1.0 and by["o1"]["friction"] == 0.3
    assert sum(x["standard_windows"] for x in by.values()) == p["standard_windows"]
    assert sum(x["startup_windows"] for x in by.values()) == p["startup_windows"]
    assert r["by_friction"]["nominal"]["standard_draws"] == by["o2"]["standard_draws"]
    # a record that does not match its stream is refused
    bad = dict(p, draws_sha256="0" * 64)
    pj.write_text(json.dumps(bad))
    assert dr.main(["--pool", str(pool), "--pilot", str(pj), "--out", str(tmp_path / "draws2")]) == 1
