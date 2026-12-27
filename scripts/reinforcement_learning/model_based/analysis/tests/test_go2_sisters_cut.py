"""The sisters' cut on small invented recordings (CPU): the cut gives the numbers of the whole recordings, what must stop it, the reading, the job."""
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from test_go2_own_data_pool import P, SHA, recording
from test_go2_step_c_trainer import MB, pool  # noqa: F401
import go2_sisters_cut as sc  # noqa: E402

NAMES = {"ON1": "a" * 64, "OFF1": "b" * 64}


def recoveries(f):
    """Robots 0 to 9: rows 0 to 199 become one episode without a fall, calm but for a wobble of up to 30 degrees at rows 90 to 109."""
    z = dict(np.load(f))
    deg = np.full(200, 4.)
    deg[90:110] = 10 + 20 * np.sin(np.linspace(0, np.pi, 20))
    for k in ("done", "terminated", "time_out"):
        z[k][:199, :10] = False
    z["done"][199, :10] = z["time_out"][199, :10] = True
    z["terminated"][199, :10] = False
    z["next_state"][:200, :10, 7:9] = np.stack([np.sin(np.radians(deg)), -np.cos(np.radians(deg))], 1)[:, None]
    z["state"][1:200, :10] = z["next_state"][:199, :10]
    np.savez(f, **z)
    return f


@pytest.fixture
def made(tmp_path, monkeypatch):
    monkeypatch.setattr(sc, "SISTERS", 2)
    monkeypatch.setattr(sc, "RECORDINGS", 4)
    monkeypatch.setitem(SHA, "ON1", NAMES["ON1"])
    monkeypatch.setitem(SHA, "OFF1", NAMES["OFF1"])
    for b, base in enumerate(("one", "two")):
        listed = {}
        for i, w in enumerate(NAMES):
            tag, seed = f"{w}_r{b + 1}", 100 + 10 * b + i
            f = recoveries(recording(tmp_path / base / tag / "trace.npz", w, seed, falls=(.1, .01)[i]))
            (f.parent / "summary.json").write_text(json.dumps(dict(trace_sha256=P.sha256(f))))
            listed[tag] = dict(walker=w, checkpoint_sha256=NAMES[w], recording_seed=seed)
        (tmp_path / base / "list.json").write_text(json.dumps(dict(walkers=listed)))
    return tmp_path


def cut(d, out="cut.npz", bases=("one", "two")):
    return sc.main(["cut", "--sisters", *(str(d / b) for b in bases), "--out", str(d / out)])


def test_the_cut_gives_the_numbers_of_the_whole_recordings(made, pool, monkeypatch, capsys):  # noqa: F811
    import go2_g0_replay as rp
    monkeypatch.setattr(sc, "PIECES", 10 ** 6)                                    # without the cap the recoveries are the same, too
    assert cut(made) == 0, capsys.readouterr().out
    sd, _, norm, _ = rp.load_model(str(pool / "init.pt"), str(pool / "norm.npz"), "cpu")
    meta, data, calm, late = sc.load(made / "cut.npz")
    for w in NAMES:
        whole, ends = sc.R.Set(), []
        for tag, v, x in sorted(sc.find([made / "one", made / "two"])):
            if v == w:
                ends += [N[len(N) - 1 - sc.LATE] for S, A, N, fall in sc.up.episodes(x["path"]) if fall and len(S) >= 52]
                whole.add(sc.up.episodes(x["path"]), tag, ("fall", "recovery"))
        a, b = sc.R.score(sd, norm, whole.pack()), sc.R.score(sd, norm, data[w])
        assert set(a) == set(b) == {"kept", "recovery"} and meta["count"][w]["recovery_pieces"] == 60 and all(np.allclose(a[k], b[k], rtol=1e-5, equal_nan=True) for k in a)
        assert np.array_equal(late[w]["T"], ends) and late[w]["S"].shape[1:] == (32, 45) and late[w]["A"].shape[1:] == (46, 12)
        assert np.array_equal(late[w]["S"], data[w]["fall"]["S"]) and np.isfinite(sc.kept_late(sd, norm, late[w])).any()
        assert calm[w][0].shape == (40, 32, 45) and calm[w][1].shape == (40, 81, 12) and meta["count"][w]["calm"] == 40
    assert meta["use"].startswith("TEST ONLY") and {r["seed"] for r in meta["recordings"].values()} == {100, 101, 110, 111}
    args = ["read", "--cut", str(made / "cut.npz"), "--norm", str(pool / "norm.npz"), "--out", str(made / "r.json")]
    assert sc.main([*args, *sum((["--model", f"{n}={pool / 'init.pt'}"] for n in ("H24", "e1_s7601", "e1_s7602", "e1_s7603")), [])]) == 0
    text = capsys.readouterr().out
    assert "e1 minus H24: 7601 +0.00, 7602 +0.00, 7603 +0.00 -> " in text and "does not count" in text and json.loads((made / "r.json").read_text())["usable"]["ON1"] >= 10


def test_extra_readings(made, pool, monkeypatch, capsys):  # noqa: F811
    assert cut(made) == 0
    monkeypatch.setattr(sc.p3, "H24_SHA", P.sha256(pool / "init.pt"))
    go = lambda *cuts, out="x.json", pt="init.pt": sc.main(["extra", *sum((["--cut", str(made / c)] for c in cuts), []), "--h24", str(pool / pt), "--norm", str(pool / "norm.npz"), "--out", str(made / out)])
    capsys.readouterr()
    assert go("cut.npz") == 0
    text, r = capsys.readouterr().out, json.loads((made / "x.json").read_text())
    on = r["walkers"]["ON1"]                                                         # 10 robots x 2 recordings x 2 of the 3 points of a recovery lie on the way up
    assert 0 <= on["hidden"] <= 1 and on["near"] == 40 and on["spread_top"] >= on["spread_start"] > 0 < on["calm_start"] and "without nan (0)" in text
    meta, data, _, _ = sc.load(made / "cut.npz")                                      # the start row's spread is the one PPO is given
    import torch
    import go2_c0_check as c0
    import go2_g0_replay as rp
    sd, _, norm, _ = rp.load_model(str(pool / "init.pt"), str(pool / "norm.npz"), "cpu")
    x, n = data["ON1"]["fall"], lambda v, k: ((v - norm[f"{k}_mean"]) / norm[f"{k}_std"]).astype(np.float32)
    sd.reset()
    with torch.no_grad():
        u = c0.ppo_spread(rp.all_heads(sd, torch.from_numpy(n(x["S"], "state")), torch.from_numpy(n(x["A"][:, :32], "action")))[0])
    assert float(np.median(u)) == pytest.approx(on["spread_start"], rel=1e-3)
    assert go("cut.npz") == 1 and go("cut.npz", "cut.npz", out="y.json") == 1 and "in both cuts" in capsys.readouterr().out


def test_cousins_are_counted_apart(made, monkeypatch, capsys):
    a = ["cut", "--kind", "cousins", "--sisters", str(made / "one"), str(made / "two"), "--out", str(made / "c.npz")]
    assert sc.main(a) == 1 and "6 of 3 expected" in capsys.readouterr().out
    monkeypatch.setitem(sc.KINDS, "cousins", (2, 4, sc.KINDS["cousins"][2]))
    assert sc.main(a) == 0 and "COUSINS CUT OK" in capsys.readouterr().out and sc.load(made / "c.npz")[0]["use"].startswith("READ ONLY")


def test_limits_and_what_must_stop_it(made, monkeypatch, capsys):
    monkeypatch.setattr(sc, "PIECES", 20)
    monkeypatch.setattr(sc, "CALM", 7)
    assert cut(made) == 0 and cut(made) == 1 and "exists" in capsys.readouterr().out
    n = sc.load(made / "cut.npz")[0]["count"]
    assert all(0 < c["recovery_pieces"] <= 20 < c["recovery_pieces_found"] and c["calm"] == 7 for c in n.values())
    assert cut(made, "x.npz", ("one",)) == 1 and "2 recordings of 2 sisters" in capsys.readouterr().out
    assert cut(made, "x.npz", ("one", "one")) == 1 and "there twice" in capsys.readouterr().out
    monkeypatch.setattr(sc, "MAX_BYTES", 1000)
    assert cut(made, "x.npz") == 1 and "at most 1000 allowed" in capsys.readouterr().out and not (made / "x.npz").exists()
    (made / "one/ON1_r1/summary.json").write_text('{"trace_sha256": "0"}')
    assert cut(made, "x.npz") == 1 and "another file than at its check" in capsys.readouterr().out


@pytest.mark.parametrize("d, h24, said", [((.2, .2, .5), .3, "also reaches"), ((.19, .4, .5), .3, "not decided"), ((.0, .04, .05), .3, "does not reach"), ((.2, .2, .2), .8, "already high")])
def test_reading(d, h24, said):
    v = lambda x: dict(A=x, B=x, C=9.)                                              # C has too few falls: it must not count
    T = sc.reading({"H24": v(h24), **{f"own2_s{s}": v(h24 + x) for s, x in zip(sc.SEEDS, d)}}, dict(A=10, B=30, C=9))
    assert said in T[1] and "2 sisters" in T[0]


def test_reading_of_the_pairs():
    m = lambda arm, *x: {f"{arm}_s{s}": dict(A=v) for s, v in zip(sc.SEEDS, x)}
    T = sc.reading({"H24": dict(A=.1), **m("e0", .5, .5, .5), **m("e1", .5, .5, .55), **m("e5", .6, .7, .8)}, dict(A=10))
    assert "e5 shows more" in T[-2] and "e1 does not show more" in T[-1]
    assert "no reading, 2 of 3" in sc.reading({"H24": dict(A=.1), **m("e5", .6, .7)}, dict(A=10))[-1]


def test_job(tmp_path):
    """Stand-in python and a private repository in a folder: cut once, send, send again without a new commit, keep the cut when the push fails."""
    ws, code = tmp_path / "ws", tmp_path / "ws/wt/cut"
    mb = code / "scripts/reinforcement_learning/model_based"
    mb.mkdir(parents=True)
    shutil.copy(MB / "go2_sisters_cut.sh", mb)
    git = lambda d, *a: subprocess.run(["git", "-C", str(d), "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True, capture_output=True, text=True).stdout.strip()
    far, r = tmp_path / "Uncertainty-Aware-Robotic-World-Model-Go2.git", ws / "Uncertainty-Aware-Robotic-World-Model-Go2"
    r.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", "--bare", str(far)], check=True)
    (r / "old").write_text("x")
    git(r, "init", "-q"), git(r, "add", "-A"), git(r, "commit", "-qm", "x"), git(r, "remote", "add", "origin", str(far)), git(r, "push", "-q", "origin", "HEAD:refs/heads/approvals")
    (ws / "wt/sisters2/logs/p2/sisters_rec_1").mkdir(parents=True)
    (ws / "wt/sisters2/logs/p2/sisters_rec_2").mkdir()
    (ws / "wt/sisters2/logs/p2/sisters_rec_2/list.json").write_text("{}")
    py = tmp_path / "python"
    py.write_text(f'#!/bin/bash\necho "$CUDA_VISIBLE_DEVICES|$*" >> {tmp_path}/calls\nwhile [ "$1" != --out ]; do shift; done; mkdir -p "$(dirname "$2")"; echo cut > "$2"\n')
    py.chmod(0o755)

    def run(**k):
        x = subprocess.run(["bash", str(mb / "go2_sisters_cut.sh")], env={**os.environ, "WS": str(ws), "PY": str(py), "QUEUE_JOB": "x", **k}, capture_output=True, text=True, timeout=60)
        return x.returncode, x.stdout + x.stderr
    assert run(QUEUE_JOB="")[0] == 2
    away = tmp_path / "away"
    far.rename(away)
    assert run()[0] == 1 and (code / "logs/p2/sisters_cut/sisters_cut.npz").exists()
    away.rename(far)
    rc, text = run()
    assert rc == 0 and "SISTERS SENT" in text, text
    head = git(far, "rev-parse", "approvals")
    assert set(git(far, "ls-tree", "-r", "--name-only", "approvals").split()) == {"old", "approvals/sisters_cut_1227/sisters_cut.npz", "approvals/sisters_cut_1227/SHA256SUMS"}
    assert run()[0] == 0 and git(far, "rev-parse", "approvals") == head and git(r, "status", "--porcelain") == ""
    calls = (tmp_path / "calls").read_text().splitlines()
    assert len(calls) == 1 and calls[0].startswith("|") and "sisters_rec_2 " in calls[0] and "sisters_rec_1" not in calls[0] and "sisters_rec_more --out" in calls[0]
    x = subprocess.run(["bash", str(mb / "go2_sisters_cut.sh"), "cousins"], env={**os.environ, "WS": str(ws), "PY": str(py), "QUEUE_JOB": "x"}, capture_output=True, text=True, timeout=60)
    last = (tmp_path / "calls").read_text().splitlines()[-1]
    assert x.returncode == 0 and "COUSINS SENT" in x.stdout and "--kind cousins" in last and "w4_cousins/recordings --out" in last and "sisters_rec" not in last
    assert "approvals/cousins_cut_1227/cousins_cut.npz" in git(far, "ls-tree", "-r", "--name-only", "approvals") and "approvals/sisters_cut_1227/sisters_cut.npz" in git(far, "ls-tree", "-r", "--name-only", "approvals")
