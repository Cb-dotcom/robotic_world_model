"""T16 N-source startup prepare: with the two D6 sources it reproduces go2_startup_prepare.prepare_startup file for file;
with more sources it pools in order, keeps probes and withheld episodes out, and writes a fresh normalizer."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

MB = Path(__file__).resolve().parents[2]
for p in (str(MB), str(MB / "analysis"), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

pytest.importorskip("rsl_rl.modules")

import go2_multistage_prepare as mp  # noqa: E402
import go2_startup_prepare as sp  # noqa: E402
from test_go2_g0 import save  # noqa: E402
from test_go2_startup_prepare import startup_trace  # noqa: E402

NEW_KEYS = {"source_order", "probes", "normalizer", "split_check_ok", "code_sha256"}


def files(root):
    return sorted(p.relative_to(root) for p in Path(root).rglob("*") if p.is_file())


@pytest.mark.parametrize("torque", ["zero", "recorded"])
def test_two_sources_reproduce_the_d6_prepare(tmp_path, torque):
    r0 = save(tmp_path / "r0.npz", startup_trace())
    sh = save(tmp_path / "sh.npz", startup_trace(seed=7))
    old = sp.prepare_startup(r0, sh, tmp_path / "old", reset_torque=torque)
    old_start = json.loads((tmp_path / "old" / "start_data" / "start_data.json").read_text())
    new = mp.prepare_multistage([("r0", "r0", r0), ("sh", "shift", sh)], tmp_path / "new", reset_torque=torque,
                                rule=old["rule"], start_text=old_start["sources"])
    o, n = tmp_path / "old", tmp_path / "new"
    assert set(files(o)) <= set(files(n)) and set(files(n)) - set(files(o)) == {Path("split_check.json")}
    assert old["sources"]["r0"]["counts"]["withheld"] > 0                     # the E22 split is exercised
    for rel in files(o):
        if rel.name in ("reset_states.npz", "manifest.json"):
            continue
        assert (o / rel).read_bytes() == (n / rel).read_bytes(), rel
    # np.savez stamps the zip members with the wall clock, so the npz is compared array by array
    with np.load(o / "reset_states.npz") as a, np.load(n / "reset_states.npz") as b:
        assert a.files == b.files
        for k in a.files:
            assert a[k].dtype == b[k].dtype and np.array_equal(a[k], b[k]), k
    strip = lambda m: {k: ({kk: vv for kk, vv in v.items() if kk not in ("reset_states_sha256", "split_check_sha256")}
                           if k == "outputs" else v) for k, v in m.items() if k not in NEW_KEYS}
    assert strip(json.loads((n / "manifest.json").read_text())) == strip(json.loads((o / "manifest.json").read_text()))
    assert new["split_check_ok"] and new["normalizer"] is None


def test_n_sources_pool_in_order_with_probes_and_fresh_normalizer(tmp_path):
    recs = [save(tmp_path / f"k{i}.npz", startup_trace(seed=10 + i)) for i in range(3)]
    probe = save(tmp_path / "probe.npz", startup_trace(seed=99))
    srcs = [(f"n{i + 1}", f"n{i + 1}", p) for i, p in enumerate(recs)]
    r = mp.prepare_multistage(srcs, tmp_path / "d", probes=[probe], normalizer="fresh")
    d = tmp_path / "d"
    assert r["split_check_ok"] and set(json.loads((d / "split_check.json").read_text())["groups"]) == \
        {"n1_withheld", "n2_withheld", "n3_withheld", "probe_0_all_rows"}
    names = [l.split(",")[0] for l in (d / "segments" / "manifest.csv").read_text().splitlines()[1:]]
    assert [n[:2] for n in names] == sorted((n[:2] for n in names), key=lambda t: int(t[1]))   # source order kept
    eps = sum(s["counts"]["training"] for s in r["sources"].values())
    rows = sum(s["counts"]["training_episode_rows"] for s in r["sources"].values())
    assert r["startup_reset_share"] == pytest.approx(min(0.5, 256 / (rows / eps)))
    with np.load(d / "reset_states.npz") as z:
        assert sorted(set(z["source"].tolist())) == [0, 1, 2] and np.all(z["state"][:, 33:45] == 0)
    with np.load(d / "go2_norm.npz") as z:
        assert z["state_mean"].shape == (45,) and z["action_std"].shape == (12,) and np.all(z["state_std"] > 0)
    assert r["outputs"]["go2_norm_sha256"] == mp.sha256(d / "go2_norm.npz")
    # the check finds leaked rows: a fitted source checked as a probe
    leak = mp.split_check(d, [("leak", recs[1], None)])
    assert not leak["ok"] and leak["groups"]["leak"]["found_in_outputs"] > 0
    with pytest.raises(ValueError, match="probe is one of the fitting sources"):
        mp.prepare_multistage(srcs, tmp_path / "e", probes=[recs[0]])
    with pytest.raises(ValueError, match="distinct tags"):
        mp.prepare_multistage([srcs[0], ("n1", "x", recs[1])], tmp_path / "f")
    with pytest.raises(FileExistsError):
        mp.prepare_multistage(srcs, d)
