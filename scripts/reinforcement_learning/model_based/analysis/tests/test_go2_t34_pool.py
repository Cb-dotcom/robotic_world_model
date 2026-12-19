"""T34 old-data pool: T16's sources only, byte-identical to T16's prepare output, zero rows of any fresh recording by row
key; a pool with an extra source, a planted fresh row, a changed T16 source or a fresh file that is a T16 source is
refused or fails the audit. Torch-free (synthetic pre-reset traces), so it runs on the laptop and in the container."""
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

MB = Path(__file__).resolve().parents[2]
for p in (str(MB), str(MB / "analysis")):
    if p not in sys.path:
        sys.path.insert(0, p)
import go2_multistage_prepare as mp  # noqa: E402
import go2_t34_pool as pool  # noqa: E402


def trace(seed=0, T=300, N=6):
    """A valid pre-reset trace: falls and time-outs, joined transitions, a reset at every episode start."""
    rng = np.random.default_rng(seed)
    state = rng.normal(0, .3, (T, N, 45)).astype(np.float32)
    state[:, :, 6:9] += np.array([0, 0, -1], np.float32)
    nxt = np.empty_like(state)
    nxt[:-1], nxt[-1] = state[1:], state[-1]
    done, term = np.zeros((T, N), bool), np.zeros((T, N), bool)
    for t, n in ((150, 0), (60, 3), (9, 5)):
        done[t, n] = term[t, n] = True
    for t, n in ((99, 1), (199, 1), (249, 4)):
        done[t, n] = True
    for t, n in zip(*np.nonzero(done)):
        nxt[t, n] = rng.normal(0, .3, 45)
    step = np.zeros((T, N), np.int64)
    for n in range(N):
        k = 1
        for t in range(T):
            step[t, n], k = k, 1 if done[t, n] else k + 1
    meta = dict(schema="pre_reset_transitions_v1", verified_terminal_rows=int(done.sum()), step_dt=.02, checkpoint_sha256=f"p{seed}")
    return dict(state=state, next_state=nxt, action=rng.normal(0, .5, (T, N, 12)).astype(np.float32), done=done, terminated=term,
                time_out=done & ~term, contact=(rng.random((T, N, 8)) < .5).astype(np.float32),
                termination_observation=term[..., None].astype(np.float32),
                previous_action=rng.normal(0, .5, (T, N, 12)).astype(np.float32), episode_step=step, metadata=np.array(json.dumps(meta)))


def save(path, seed):
    with open(path, "wb") as f:                          # a file handle: np.savez would append .npz to other names
        np.savez(f, **trace(seed))
    return Path(path)


@pytest.fixture
def world(tmp_path):
    """T16: three sources prepared, with a normalizer file as T16 has; two fresh block recordings; one held-out probe."""
    src = [(t, t, save(tmp_path / f"{t}.npz", i)) for i, t in enumerate(("n1", "f1", "n2"))]
    probe = save(tmp_path / "probe913.npz", 50)
    mp.prepare_multistage(src, tmp_path / "t16" / "data", probes=[probe])
    np.savez(tmp_path / "t16" / "data" / "go2_norm.npz", state_mean=np.zeros(45))   # T16 wrote one (the fitter needs pandas)
    fresh = [save(tmp_path / f"fresh_{k}.npz", 100 + i) for i, k in enumerate(("batch", "nominal"))]
    return tmp_path, tmp_path / "t16" / "data" / "manifest.json", fresh, [probe]


def test_the_pool_is_t16s_rows_and_no_fresh_row(world):
    tmp, tm, fresh, held = world
    r = pool.build(tm, tmp / "b", held, fresh)
    assert r["ok"], r["problems"]
    assert r["fresh_rows_found"] == 0 and r["held_out_rows_found"] == 0 and r["fresh_recordings"] == 2
    assert [s["tag"] for s in r["sources"]] == ["n1", "f1", "n2"] and r["files"] > 10
    assert json.loads((tmp / "b" / "pool_audit.json").read_text())["tree_sha256"] == r["tree_sha256"]
    assert not (tmp / "b" / "data" / "go2_norm.npz").exists()
    for g in r["groups"].values():                      # every row of every fresh recording was checked
        assert g["rows_checked"] > 1000 and g["found_in_outputs"] == 0


def test_a_planted_fresh_row_fails_by_bytes_and_by_row_key(world):
    tmp, tm, fresh, held = world
    pool.build(tm, tmp / "b", held, fresh)
    seg = sorted((tmp / "b" / "data" / "segments").glob("n1_*.csv"))[0]
    a = np.loadtxt(seg, delimiter=",", ndmin=2)
    t = trace(101)                                       # = fresh_nominal's arrays
    a[3, :45], a[3, 45:57] = t["next_state"][20, 2], t["action"][20, 2]
    np.savetxt(seg, a, delimiter=",", fmt="%.9g")
    r = pool.audit(tmp / "b" / "data", tm.parent, fresh, held)
    assert not r["ok"] and r["fresh_rows_found"] >= 1
    assert any("differ from T16's" in x for x in r["problems"]) and any("are in the pool" in x for x in r["problems"])


def test_an_extra_source_fails_the_audit(world):
    tmp, tm, fresh, held = world
    m = json.loads(tm.read_text())
    src = [(x["tag"], x["sub"], m["sources"][x["tag"]]["path"]) for x in m["source_order"]] + [("o1", "o1", fresh[0])]
    mp.prepare_multistage(src, tmp / "c" / "data", probes=held)         # a T28-style pool: T16 + one fresh source
    r = pool.audit(tmp / "c" / "data", tm.parent, fresh, held)
    assert not r["ok"] and r["fresh_rows_found"] > 0
    assert any("not exactly T16's" in x for x in r["problems"]) and any("one of the pooled sources" in x for x in r["problems"])


def test_refusals(world, capsys):
    tmp, tm, fresh, held = world
    m = json.loads(tm.read_text())
    assert pool.main(["--t16-manifest", str(tm), "--fresh", m["sources"]["f1"]["path"], "--out", str(tmp / "d")]) == 2
    assert "probe is one of the fitting sources" in capsys.readouterr().out
    assert pool.main(["--t16-manifest", str(tm), *sum((["--fresh", str(p)] for p in fresh), []), "--out", str(tmp / "e")]) == 0
    assert "POOL AUDIT: OK" in capsys.readouterr().out
    assert pool.main(["--t16-manifest", str(tm), "--out", str(tmp / "e")]) == 2                  # never overwrites
    r = pool.audit(tmp / "e" / "data", tm.parent, fresh, fresh[:1])
    assert not r["ok"] and any("both fresh and held out" in x for x in r["problems"])
    shutil.copyfile(fresh[0], m["sources"]["n2"]["path"])                                        # a T16 source changed
    with pytest.raises(ValueError, match="T16 source n2 changed"):
        pool.build(tm, tmp / "f", held, fresh)
    assert pool.main(["--t16-manifest", str(tm), "--out", str(tmp / "e"), "--audit-only"]) == 0  # the pool's rows are unchanged
