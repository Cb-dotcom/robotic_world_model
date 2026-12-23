"""Fall sets on made-up recordings: lineage families, every refusal of build, siblings, the seal and its single opening."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import go2_fall_sets as fs  # noqa: E402
from pre_reset_transitions import SCHEMA  # noqa: E402

REAL = json.loads(fs.REGISTRY.read_text())
W = {f"w{i}": dict(parent=None, checkpoint_sha256=f"{i:08d}", source="x", falls="") for i in range(7)}
W["w0child"] = dict(parent="w0", checkpoint_sha256="c0000000", source="x", falls="")
REG = dict(walkers=W, models=dict(old=dict(trained_on=[dict(family="w1", seeds=[91])]),
                                  refit=dict(parent="old", trained_on=[dict(family="w0", seeds=[92])])))


def recording(path, walker, seed, falls=60, time_outs=5, **meta):
    """falls episodes of 4 rows that end in a fall (10 robots), then time-outs."""
    n, k = 10, -(-(falls + time_outs) // 10)
    T = 4 * k
    done = np.zeros((T, n), bool)
    done[3::4] = True
    fall = np.zeros_like(done)
    fall[3::4] = (np.arange(k * n) < falls).reshape(k, n)
    zero = np.zeros((T, n, 45), np.float32)
    m = dict(schema=SCHEMA, verified_terminal_rows=int(done.sum()), checkpoint_sha256=W[walker]["checkpoint_sha256"] + "f" * 56,
             seed=seed, robot="go2", task="Go2", **meta)
    np.savez(path, state=zero + seed / 1000, next_state=zero + seed / 1000, action=np.zeros((T, n, 12), np.float32), done=done, terminated=fall,
             time_out=done & ~fall, metadata=json.dumps(m))
    return path


@pytest.fixture
def recs(tmp_path):
    return {w: recording(tmp_path / f"{w}.npz", w, 10 + i) for i, w in enumerate(W)}


def go(recs, tmp_path, a=("w0", "w1", "w2"), b=("w3", "w4", "w5"), models=("refit",)):
    return fs.build([recs[w] for w in a], [recs[w] for w in b], list(models), tmp_path / "out", REG)


def test_real_lineages():
    root = lambda n: fs.chain(REAL["walkers"], n)[-1]
    assert root("D7") == root("U8") == root("H24A") == root("T32_U_r2") == "s2" and root("unitree_s1") == "unitree_s1"
    t = fs.table(REAL)
    assert "3 + 3 FAMILIES NOT POSSIBLE" in t and "1 of 6 families" in t and "5 missing" in t
    seen = fs.trained_on(REAL, ["T28_M1"])                                         # the T16 pool, 914 and block 1's own files
    assert {("s2", s) for s in (501, 606, 914, 141, 144, 964)} == {k for k in seen if k[1] in (501, 606, 914, 141, 144, 964)}
    assert ("s2", 913) not in seen and ("s2", 104) not in seen
    assert all(w["source"] and (w["parent"] is None or w["parent"] in REAL["walkers"]) for w in REAL["walkers"].values() if "parent" in w)


def test_build_and_one_opening(recs, tmp_path):
    a, b, known, seal = go(recs, tmp_path)
    assert sum(n for n, _ in a.values()) == sum(n for n, _ in b.values()) == 180 and known == ["w0", "w1"]
    out = tmp_path / "out"
    assert fs.sha256(out / "set_b" / "SEAL.json") == seal
    with pytest.raises(fs.Refused, match="not one of the models"):
        fs.open_b(out, "other", "final score")
    got = fs.open_b(out, "refit", "final score")
    assert sum(len(r["falls"]) for r in got) == 180 and {r["family"] for r in got} == {"w3", "w4", "w5"}
    assert json.loads((out / "set_b" / "OPENED.json").read_text())["reason"] == "final score"
    with pytest.raises(fs.Refused, match="opened before"):
        fs.open_b(out, "refit", "again")
    with pytest.raises(fs.Refused, match="exists"):
        go(recs, tmp_path)


def test_changed_file_is_refused_and_does_not_use_the_opening(recs, tmp_path):
    go(recs, tmp_path)
    old = recs["w4"].read_bytes()
    recs["w4"].write_bytes(old + b"x")
    with pytest.raises(fs.Refused, match="changed after the seal"):
        fs.open_b(tmp_path / "out", "refit", "final")
    recs["w4"].write_bytes(old)
    fs.open_b(tmp_path / "out", "refit", "final")


@pytest.mark.parametrize("kw, why", [
    (dict(b=("w3", "w4", "w5", "w0child")), "family on both sides"),
    (dict(a=("w0", "w0child", "w1")), "180 falls from 2 families"),
    (dict(a=("w0", "w1")), "120 falls from 2 families"),
    (dict(a=("w0", "w1", "w2", "w2")), "given twice"),
    (dict(models=("unknown",)), "not in the family table"),
    (dict(models=()), "name the scored models")])
def test_refusals(recs, tmp_path, kw, why):
    with pytest.raises(fs.Refused, match=why):
        go(recs, tmp_path, **kw)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("walker, seed, model", [("w1", 91, "old"), ("w0child", 92, "refit"), ("w0", 91, None)])
def test_training_recording_refused(recs, tmp_path, walker, seed, model):
    """Also a parent model's recordings count; the same seed number of another family does not."""
    recs[walker] = recording(tmp_path / "trained.npz", walker, seed)
    a = dict(w1=("w0", "w1", "w2"), w0child=("w0child", "w1", "w2"), w0=("w0", "w1", "w2"))[walker]
    if model:
        with pytest.raises(fs.Refused, match=f"model {model} was trained on it"):
            go(recs, tmp_path, a=a)
    else:
        go(recs, tmp_path, a=a)


def branches(recs, tmp_path, name, walker, base, seed):
    col = [dict(robot=n // 5, start=100, branch=n % 5) for n in range(10)]
    return recording(tmp_path / name, walker, seed, columns=col, branch=dict(base_trace_sha256=fs.sha256(recs[base])))


def test_siblings_on_one_side_and_counted_once(recs, tmp_path):
    recs["br"] = branches(recs, tmp_path, "br.npz", "w0", "w0", 50)
    r = fs.read(recs["br"], REG)
    assert fs.counts([r]) == {"w0": [2, 60]}                                       # 60 endings of 2 starts
    recs["other"] = branches(recs, tmp_path, "other.npz", "w6", "w0", 51)            # another walker acts from w0's starts
    for a, b in ((("w0", "w1", "w2"), ("w3", "w4", "w5", "other")), (("w1", "w2", "w6", "br"), ("w3", "w4", "w5", "other"))):
        with pytest.raises(fs.Refused, match="one start on different sides"):
            go(recs, tmp_path, a=a, b=b)


def test_forbidden_paths_and_unknown_walker(recs, tmp_path):
    for name in ("T15", "my_holdout", "SEALED", "anymal_x"):
        d = tmp_path / name
        d.mkdir()
        with pytest.raises(fs.Refused, match="never read"):
            fs.read(recording(d / "r.npz", "w0", 1), REG)
    (tmp_path / "plain.npz").symlink_to(tmp_path / "SEALED" / "r.npz")
    with pytest.raises(fs.Refused, match="never read"):
        fs.read(tmp_path / "plain.npz", REG)
    with pytest.raises(fs.Refused, match="no walker"):
        fs.read(recs["w0"], dict(REG, walkers={}))


def test_command_line(recs, tmp_path, capsys):
    reg = tmp_path / "families.json"
    reg.write_text(json.dumps(REG))
    run = lambda *a: fs.main(["--families", str(reg), *map(str, a)])
    a, b = [recs[w] for w in ("w0", "w1", "w2")], [recs[w] for w in ("w3", "w4", "w5")]
    assert run("table", "--recordings", *a) == 0 and "w1: 60 falls" in capsys.readouterr().out
    assert run("build", "--a", *a, "--b", *b, "--models", "refit", "--out", tmp_path / "o") == 0
    assert run("open-b", tmp_path / "o", "--model", "refit", "--reason", "final") == 0
    assert run("open-b", tmp_path / "o", "--model", "refit", "--reason", "final") == 2 and "opened before" in capsys.readouterr().out
