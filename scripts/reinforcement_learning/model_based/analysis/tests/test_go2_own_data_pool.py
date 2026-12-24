"""go2_own_data_pool.py on small invented recordings: whole episodes, equal parts, and every rule that must stop it (CPU)."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

MB = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(MB), str(MB / "analysis"), str(Path(__file__).resolve().parent)]
import go2_own_data_pool as P  # noqa: E402
from pre_reset_transitions import SCHEMA  # noqa: E402
from test_go2_t25_fit_pair import write_segments  # noqa: E402

SHA = {w: h + "0" * 52 for w, h in P.WALKERS.items()}
ROWS = 100                                                               # per episode


def recording(path, walker, seed, falls=0.4, floor=0.3):
    """20 robots x 10 episodes of 100 rows: calm (time-out), a fall, or a wobble that ends in a time-out."""
    rng, T, N = np.random.default_rng(seed), 10 * ROWS, 20
    deg, done, fall = rng.uniform(0, 8, (T, N)), np.zeros((T, N), bool), np.zeros((T, N), bool)
    done[ROWS - 1::ROWS] = True
    for n in range(N):
        for a in range(0, T, ROWS):
            u = rng.random()
            if u < falls:
                deg[a + ROWS - 16:a + ROWS, n] = np.linspace(12, 55 + rng.uniform(0, 5), 16)
                fall[a + ROWS - 1, n] = True
            elif u < falls + 0.3:
                k = rng.integers(20, 40)
                deg[a + 40:a + 40 + k, n] = 12 + 26 * np.sin(np.linspace(0, np.pi, k))
    nxt = rng.normal(size=(T, N, 45)).astype(np.float32)
    nxt[..., 6], nxt[..., 7], nxt[..., 8] = 0, np.sin(np.radians(deg)), -np.cos(np.radians(deg))
    state = np.concatenate([nxt[:1], nxt[:-1]])
    step = np.tile(np.arange(T) % ROWS + 1, (N, 1)).T
    state[step == 1] = 0
    state[step == 1, 8] = -1
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(schema=SCHEMA, verified_terminal_rows=int(done.sum()), checkpoint_sha256=SHA[walker], seed=seed, step_dt=0.02,
                friction_shift=dict(factor=floor) if floor != 1 else None)
    np.savez(path, state=state, next_state=nxt, action=rng.normal(size=(T, N, 12)).astype(np.float32),
             previous_action=np.zeros((T, N, 12), np.float32), contact=np.zeros((T, N, 8), bool), termination_observation=fall[..., None],
             done=done, terminated=fall, time_out=done & ~fall, episode_step=step, metadata=json.dumps(meta))
    return path


@pytest.fixture(scope="module")
def night(tmp_path_factory):
    d = tmp_path_factory.mktemp("night")
    listed = [("START", 7301, "training"), ("START", 7302, "training"), ("START", 7307, "test"), ("7101", 7320, "training"), ("s2", 7321, "training")]
    recs = []
    for w, seed, use in listed:
        name = f"{w}_{seed}"
        recording(d / "rec" / name / "trace.npz", w, seed, falls={"START": 0.1}.get(w, 0.4))
        (d / "rec" / name / "summary.json").write_text("{}")
        recs.append(dict(name=name, walker=w, floor="x0.30", seed=seed, use=use, versions=[dict(sha256=SHA[w])]))
    recs.append(dict(recs[0], name="START_7303", seed=7303))                                     # never recorded: the night was cut
    recs.append(dict(recs[0], name="7101_normal", walker="7101", floor="x1.0", seed=7328))       # another floor: not used
    (d / "rec/list.json").write_text(json.dumps(dict(recordings=recs)))
    recording(d / "more/probe.npz", "s2", 913)
    recording(d / "last/trace.npz", "7101", 7201)
    old = d / "old"
    old.mkdir()
    names = write_segments(old / "segments", [(60, "walk")] * 5)
    text = (old / "segments/manifest.csv").read_text().replace("s4,", "o1_env0,")
    (old / "segments/s4.csv").rename(old / "segments/o1_env0.csv")
    (old / "segments/manifest.csv").write_text(text)
    (old / "startup.json").write_text(json.dumps(dict(segments=[*names[:4], "o1_env0"], rule="r")))
    (old / "manifest.json").write_text(json.dumps(dict(split_check_ok=True, sources=dict(f030k6=dict(path="x", sha256="1"), o1=dict(path="y", sha256="2")))))
    return d


def run(d, out, more=(), test=None, old=None):
    P.OLD_FILES = 4
    return P.main(["make", "--recordings", str(d / "rec"), "--s2-more", str(d / "more/probe.npz"), *more, "--test", str(test or d / "last/trace.npz"),
                   "--old", str(old or d / "old"), "--out", str(out)])


@pytest.fixture(scope="module")
def pools(night):
    assert run(night, night / "pools") == 0
    return night / "pools"


def rows(folder):
    return [np.loadtxt(f, delimiter=",", dtype=np.float32) for f in sorted(folder.glob("*.csv"))]


def test_parts_are_whole_episodes_and_equal(night, pools, capsys):
    assert P.main(["check", "--out", str(pools)]) == 0 and "OWN-DATA POOLS OK" in capsys.readouterr().out
    part = {p: rows(pools / "parts" / p) for p in ("calm_s2", "calm_own", "tilted_s2", "tilted_own")}
    tilt = lambda x: np.degrees(np.arccos(-x[:, 8]))
    for p, xs in part.items():
        assert xs and all(len(x) == ROWS + 1 for x in xs)                                        # reset row + the whole episode
        assert all((tilt(x).max() >= 10) == p.startswith("tilted") for x in xs)
        assert all((x[0, 33:45] == 0).all() and x[0, 8] == -1 for x in xs)
    falls = {p: sum(x[-1, -1] > .5 for x in xs) for p, xs in part.items()}
    assert falls["tilted_s2"] == falls["tilted_own"] > 20 and falls["calm_s2"] == falls["calm_own"] == 0
    names = [f.name for f in (pools / "parts/tilted_own").glob("*.csv")]
    start = sum(np.loadtxt(pools / "parts/tilted_own" / n, delimiter=",")[-1, -1] > .5 for n in names if n.startswith("START"))
    assert 2 * start == falls["tilted_own"]
    for lo, hi in ((10, 20), (20, 30), (30, 45)):
        a, b = (sum(((tilt(x) >= lo) & (tilt(x) < hi)).sum() for x in part[p]) for p in ("tilted_s2", "tilted_own"))
        assert abs(a - b) <= 0.05 * max(a, b)
    # a written file is the episode of its recording
    f = next((pools / "parts/calm_own").glob("7101*.csv"))
    env, first = int(f.stem.split("_env")[1][:3]), int(f.stem.split("_r")[1])
    with np.load(night / "rec/7101_7320/trace.npz") as z:
        np.testing.assert_allclose(np.loadtxt(f, delimiter=",")[1:, :45], z["next_state"][first:first + ROWS, env], rtol=1e-6)
    arm = {a: {n for n in json.loads((pools / a / "new.json").read_text())["calm"]} for a in P.ARMS}
    tip = {a: {n for n in json.loads((pools / a / "new.json").read_text())["tilted"]} for a in P.ARMS}
    assert arm["arm1"] == arm["arm2"] != arm["arm0"] and tip["arm0"] == tip["arm1"] != tip["arm2"]
    for a in P.ARMS:
        assert not list((pools / a / "segments").glob("o1*")) and json.loads((pools / a / "startup.json").read_text())["segments"] == ["s0", "s1", "s2", "s3"]
        assert "o1" not in json.loads((pools / a / "manifest.json").read_text())["sources"]


def test_a_recording_in_training_and_test_stops_it(night, tmp_path, capsys):
    assert run(night, tmp_path / "a", test=night / "rec/7101_7320/trace.npz") == 1
    copy = tmp_path / "copy.npz"                                            # another file of the same recording: another sha256, same walker, seed, floor
    with np.load(night / "rec/7101_7320/trace.npz") as z:
        np.savez_compressed(copy, **{k: z[k] for k in z.files})
    assert hashlib.sha256(copy.read_bytes()).hexdigest() != P.sha256(night / "rec/7101_7320/trace.npz")
    assert run(night, tmp_path / "b", test=copy) == 1
    assert capsys.readouterr().out.count("in training and in test") == 2 and not (tmp_path / "a").exists() and not (tmp_path / "b").exists()


def test_wrong_walker_or_a_source_of_the_old_pool_stops_it(night, tmp_path, capsys):
    other = recording(tmp_path / "x.npz", "7101", 5)
    assert run(night, tmp_path / "a", more=["--s2-more", str(other)]) == 1
    assert "another walker" in capsys.readouterr().out
    m = json.loads((night / "old/manifest.json").read_text())
    m["sources"]["f"] = dict(path="x", sha256=P.sha256(night / "more/probe.npz"))
    old = tmp_path / "old"
    old.mkdir()
    (old / "segments").symlink_to(night / "old/segments")
    (old / "startup.json").write_bytes((night / "old/startup.json").read_bytes())
    (old / "manifest.json").write_text(json.dumps(m))
    assert run(night, tmp_path / "b", old=old) == 1
    assert "is in the old pool" in capsys.readouterr().out


def test_check_finds_a_changed_file_and_a_broken_balance(pools, tmp_path, capsys):
    import shutil
    def broken(change, rehash):
        d = tmp_path / f"p{rehash}{change.__name__}"
        shutil.copytree(pools, d, symlinks=True)
        change(d)
        if rehash:
            p = json.loads((d / "pools.json").read_text())
            p["files"] = P.digests(d)
            (d / "pools.json").write_text(json.dumps(p))
        assert P.main(["check", "--out", str(d)]) == 1
        return capsys.readouterr().out

    def fall_label(d):
        f = next(f for f in sorted((d / "parts/tilted_s2").glob("*.csv")) if np.loadtxt(f, delimiter=",")[-1, -1] > .5)
        x = np.loadtxt(f, delimiter=",")
        x[-1, -1] = 0
        np.savetxt(f, x, delimiter=",")

    def swap(d):                                                            # arm 1 gets the parts of arm 2
        for f in ("segments/manifest.csv", "new.json"):
            (d / "arm1" / f).write_bytes((d / "arm2" / f).read_bytes())
    assert "a file of the pools changed" in broken(fall_label, False)
    assert "falls: s2" in broken(fall_label, True)
    assert "arm1: other files than planned" in broken(swap, True)


def test_no_balanced_choice_stops():
    c = np.array([[1, 80, 9, 5, 3, 20]] * 6 + [[1, 80, 90, 5, 3, 100]] * 12)           # own falls carry ten times the rows of 10 to 20 degrees
    w = np.array(["s2"] * 6 + ["START", "7101"] * 6)
    with pytest.raises(ValueError, match="balance rules"):
        P.choose_tilted(c, w)
    c[6:, 2] = 9
    m = P.choose_tilted(c, w)
    assert m[w == "s2"].sum() == 6 and m[w == "START"].sum() == m[w == "7101"].sum() == 3
