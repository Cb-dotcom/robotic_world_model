"""go2_sisters_own.py with stand-ins only (the toy of test_go2_same_moments.py): choosing the starts, the simulator part, H24, the reading. No simulator, no GPU."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[2])]
from test_go2_same_moments import needs_isaaclab, walker, TOOLS  # noqa: E402
import go2_sisters as g  # noqa: E402
import go2_sisters_own as o  # noqa: E402
import go2_start_own_falls as of  # noqa: E402
sm = o.sm

SIX = list(g.WALKERS)


def rows(n, sim, model):
    """n [6] falls, sim and model [6] shares."""
    ids = [f"{t}_r1/{i}/0/{o.KIND}" for t, k in zip(SIX, n) for i in range(k)]
    v = lambda x: np.repeat(np.array(x, float), n)[None]
    return dict(id=np.array(ids), episode=np.array(ids), sim=v(sim), model=v(model), sim45=v(sim), model45=v(model), low=v([0] * 6))


@pytest.fixture
def own(monkeypatch):
    monkeypatch.setattr(of, "WALKERS", ("own",))


@pytest.mark.parametrize("n,sim,model,counts,say", [
    ([25] * 6, [.9] * 6, [.1] * 6, 6, "START was not luck"), ([25] * 6, [.9] * 6, [.8] * 6, 6, "one unlucky run"),
    ([25] * 6, [.9] * 6, [.8, .8, .8, .1, .1, .1], 6, "The penalty protects"),
    ([25] * 6, [.49, .9, .9, .49, .49, .9], [.1] * 6, 3, "NOT DECIDED"),        # three do not fall again themselves
    ([19, 25, 25, 25, 25, 25], [.5] * 6, [.1] * 6, 5, "START was not luck"), ([0, 25, 25, 25, 25, 25], [.9] * 6, [.1] * 6, 5, "START was not luck")])
def test_reading(own, n, sim, model, counts, say):
    r = o.results(rows(n, sim, model))
    assert sum(r["counts"].values()) == counts and say in r["reading"]
    listed = dict(counts={t: dict(falls=k + 3) for t, k in zip(SIX, n)}, seconds=184320.0)
    T = "\n".join(o.text(r, listed))
    assert "3072 robot minutes" in T and T.count("falls again in under 50 %") == sum(k >= 20 and s < .5 for k, s in zip(n, sim)) and ("NO USABLE FALL" in T) == (0 in n)
    x = r["table"]["ON2002"]
    assert x["gap"]["own"]["p"] == pytest.approx(model[1] - sim[1])


def toy(name, *args):
    """As test_go2_same_moments.toy, but no process carries the recorder's name: a guard of the running laptop job looks for it."""
    a, b = name.split("_", 1)
    code = f"import runpy, sys; sys.argv = ['toy', '{a}' + '_{b}', *sys.argv[1:]]; runpy.run_path({str(Path(__file__).with_name('go2_same_moments_toy.py'))!r}, run_name='__main__')"
    return subprocess.run([sys.executable, "-c", code, *map(str, args)], capture_output=True, text=True, timeout=600, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))


@needs_isaaclab
def test_all_parts_together(tmp_path, capsys, monkeypatch):
    import torch
    two = {"ON2001": .6, "OFF2001": .5}
    monkeypatch.setattr(g, "WALKERS", {t: g.WALKERS[t] for t in two})
    for k, v in dict(ROUNDS=1, ROBOTS=24, STEPS=700).items():
        monkeypatch.setattr(g, k, v)
    monkeypatch.setattr(sm, "RUNS", 4)
    rec, ws = tmp_path / "sisters_rec_1", {}
    rec.mkdir()
    for i, (t, x) in enumerate(two.items()):
        ws[t] = walker(tmp_path / f"{t}.pt", x)
        f = rec / f"{t}_r1"
        r = toy("go2_branch_record.py", "--mode", "level", "--friction-scale", .3, "--num_envs", 24, "--num_steps", 700, "--cmd_resample_s", 10, "--seed", 7341 + i, "--checkpoint", ws[t], "--out", f)
        assert (f / "trace.npz").is_file(), r.stdout[-1500:] + r.stderr[-2500:]
        (f / "summary.json").write_text(json.dumps(dict(trace_sha256=g.sha(f / "trace.npz"))))
    (rec / "list.json").write_text(json.dumps(dict(walkers={f"{t}_r1": dict(walker=t, recording_seed=7341 + i, checkpoint=str(ws[t]), checkpoint_sha256=g.sha(ws[t])) for i, t in enumerate(two)})))
    restore = tmp_path / "restore"
    restore.mkdir()
    pick = lambda out: o.main(["pick", "--base", str(tmp_path), "--restore", str(restore), "--out", str(tmp_path / out)])
    (restore / "report.txt").write_text("RESTORE RESULT: NOT DECIDED\n")
    assert pick("no") == 2 and "did not end with PASS" in capsys.readouterr().out
    (restore / "report.txt").write_text("RESTORE RESULT: PASS\n")
    s = rec / "ON2001_r1/summary.json"
    s.rename(tmp_path / "away")
    assert pick("no") == 2 and "missing: ['ON2001_r1']" in capsys.readouterr().out
    (tmp_path / "away").rename(s)
    assert pick("pick") == 0, capsys.readouterr().out
    j = json.loads((tmp_path / "pick/moments.json").read_text())
    assert sm.WALKERS[0] == "own" and len(sm.WALKERS) == 5 and len(of.WALKERS) == 5                                  # the other tools are as before
    assert {m["kind"] for m in j["moments"]} == {o.KIND} and len(j["moments"]) == sum(n["used"] for n in j["counts"].values()) > 5
    for f in j["files"]:
        r = toy("go2_same_moments_sim.py", "--moments", tmp_path / "pick" / f["file"], "--out", tmp_path / "sim" / f["name"]) if (tmp_path / "sim").mkdir(exist_ok=True) is None else None
        p = tmp_path / "sim" / f["name"] / f"runs_{f['name']}.npz"
        assert p.is_file(), r.stdout[-2000:] + r.stderr[-3000:]
        with np.load(p) as z, np.load(tmp_path / "pick" / f["file"]) as m, np.load(rec / f["name"] / "trace.npz") as t:
            assert all(t["terminated"][a + 24, n] for a, n in zip(m["start_row"], m["env"]))                          # 0.5 s later it fell
            d = {k: z[k] for k in z.files}
            assert list(json.loads(str(z["metadata"]))["walkers"]) == ["own"] and d["max_tilt"].shape == (1, len(m["env"]), 4)
            clean = np.concatenate([m["state"][:, :9], m["command"][:, :3], m["state"][:, 9:33], m["previous_action"]], 1)
            size = np.r_[sm.NOISE[:9], np.zeros(3), sm.NOISE[9:33], np.zeros(12)]                                     # the toy's noise -> the task's noise
            d["first_obs"] = (clean + (d["first_obs"] - clean) / 0.5 * size).astype(np.float32)
        d["first_action"][0] = d["first_obs"][0] @ torch.load(ws[f["name"][:-3]], weights_only=False)["model_state_dict"]["actor.0.weight"].numpy().T
        np.savez(p, **d)
    if not TOOLS:
        pytest.skip("SAME_TOOLS is not set: the model part did not run")
    from test_go2_c0_check import ID
    from test_go2_g0 import fake_go2_wm
    np.savez(tmp_path / "norm.npz", **ID)
    fake_go2_wm(tmp_path / "h24.pt", ID)
    monkeypatch.setattr(sm.p3, "H24_SHA", sm.st.sha(tmp_path / "h24.pt"))
    monkeypatch.setattr(sm.t33, "NORM_PREFIX", sm.st.sha(tmp_path / "norm.npz")[:12])
    args = lambda out: ["score", "--pick", str(tmp_path / "pick"), "--sim", str(tmp_path / "sim"), "--tools", TOOLS, "--h24", str(tmp_path / "h24.pt"), "--norm", str(tmp_path / "norm.npz"),
                        "--out", str(tmp_path / out)]
    capsys.readouterr()
    assert o.main(args("score")) == 0, capsys.readouterr().out
    said, res = capsys.readouterr().out, json.loads((tmp_path / "score/same_moments.json").read_text())
    assert set(res["table"]) == set(two) and res["reading"] in said and "FIVE NUMBERS" in (tmp_path / "score/same_moments.txt").read_text()
    with np.load(tmp_path / "score/rows.npz") as r:
        assert r["sim"].shape == (1, len(j["moments"]))
    j["own_tool_sha256"] = "0"
    (tmp_path / "pick/moments.json").write_text(json.dumps(j))
    assert o.main(args("bad")) == 2 and "another version" in capsys.readouterr().out
