"""go2_start_own_falls.py and its option in go2_same_moments.sh, with stand-ins only (the toy of test_go2_same_moments.py). No simulator, no GPU."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_go2_same_moments import RL, box, needs_isaaclab, toy, walker, TOOLS  # noqa: E402, F401
import go2_same_moments as sm  # noqa: E402
import go2_start_own_falls as so  # noqa: E402


def table(gaps, n=30, sims=(.7, .7, .7, .7, .7), seed=0):
    g = np.random.default_rng(seed)
    kind, ep = np.tile(so.KINDS, n), np.repeat(np.arange(n), 2).astype(str)
    sim = np.clip(np.array(sims)[:, None] + g.normal(0, .05, (5, 2 * n)), 0, 1)
    model = sim + np.array(gaps)[:, None] + g.normal(0, .05, (5, 2 * n))
    return dict(kind=kind, episode=ep, sim=sim, model=model, sim45=sim, model45=model, low=0 * sim)


REAL, STRONG, ANY = "REAL GAP", "STRONG SUPPORT", "ANY UNKNOWN"


@pytest.mark.parametrize("gaps,n,gap,cause", [
    ((-.5, 0, -.1, -.1, -.5), 30, REAL, STRONG), ((-.5, 0, -.5, -.5, 0), 30, REAL, ANY), ((-.5, 0, -.1, -.5, 0), 30, REAL, "NOT DECIDED"),
    ((-.5, 0, -.4, -.4, 0), 30, REAL, "NOT DECIDED"), ((-.02, 0, 0, 0, 0), 30, "NOT SHOWN", "NOT DECIDED (no gap"), ((-.5, 0, 0, 0, 0), 19, "NOT DECIDED (too few: 19", "NOT DECIDED (too few: 19"),
    ((-.5, 0, 0, 0, 0), 20, REAL, STRONG)])
def test_reading(gaps, n, gap, cause):
    r = so.results(table(gaps, n))
    assert r["reading"]["gap"].startswith(gap) and r["reading"]["cause"].startswith(cause)
    x = r["table"]["0.5 s before"]
    assert x["episodes"] == x["moments"] == n and x["lower"]["7102"]["p"] == pytest.approx(x["gap"]["own"]["p"] - x["gap"]["7102"]["p"])
    T = so.text(r)
    assert T[-2].endswith(r["reading"]["gap"]) and T[-1].endswith(r["reading"]["cause"]) and any(" | START | " in t for t in T)


def test_limits_and_only_the_half_second_counts():
    def x(gap=-.5, hi=-.1, d=(-.3, -.3), dhi=(-.1, -.1), r=(-.2, -.2)):
        return dict(episodes=20, gap=dict(own=dict(p=gap, ci=[-1, hi])), lower={w: dict(p=a, ci=[-1, b]) for w, a, b in zip(so.UNKNOWN, d, dhi)},
                    **{"lower ratio": {w: dict(p=a) for w, a in zip(so.UNKNOWN, r)}})
    c = lambda **k: so.reading(x(**k))["cause"]
    assert c(d=(-.15, -.15)).startswith(STRONG) and c(d=(-.149, -.3)) == "NOT DECIDED" == c(dhi=(0, -.1)) == c(r=(0, -.1)) == c(r=(float("nan"), -.1))
    assert c(d=(-.05, .05)).startswith(ANY) and c(d=(-.051, 0)) == "NOT DECIDED"
    assert so.reading(x(gap=-.15))["gap"] == REAL and so.reading(x(gap=-.149))["gap"] == so.reading(x(hi=0))["gap"] == "NOT SHOWN"
    d = table((0,) * 5)
    d["model"][0, 1::2] -= .5                                                   # a gap 9 rows before only
    assert so.results(d)["reading"]["gap"] == "NOT SHOWN"


def test_select():
    T, N = 1100, 7
    z = dict(done=np.zeros((T, N), bool), time_out=np.zeros((T, N), bool), sim_time_left=np.full((T, N), 5.0), sim_episode_length=np.tile(np.arange(T)[:, None], (1, N)))
    for n, t in enumerate((299, 299, 299, 50, 299, 980, 299)):
        z["done"][t, n] = True
    z["sim_time_left"][:276, 1] = 1.5                                           # 1: new command after the start (row 275)
    z["sim_time_left"][:270, 2] = 1.5                                           # 2: new command shortly before the start: it counts here, not in the old filter
    z["sim_time_left"][:, 4] = 1.0                                              # 4: the command would end within the 50 steps
    z["done"][250, 6] = True                                                    # 6: a reset inside the history
    z["terminated"] = z["done"] & ~z["time_out"]
    picks, n = so.select(z, 0.02)
    assert n == dict(falls=8, no_history=2, new_command=1, ends_too_soon=2, used=3)              # robot 5: the episode would end; robot 6: two falls
    assert picks == [(so.KINDS[0], 6, 226, 194), (so.KINDS[1], 6, 241, 194), *[(k, r, t, 243) for r in (0, 2) for k, t in zip(so.KINDS, (275, 290))]]


@needs_isaaclab
def test_all_parts_together(tmp_path, capsys, monkeypatch):
    import torch
    W = dict(start=walker(tmp_path / "start.pt", .6), s2=walker(tmp_path / "s2.pt", 1.0, "s2"), w7102=walker(tmp_path / "a.pt", .9, "a"), w7104=walker(tmp_path / "b.pt", .8, "b"),
             free=walker(tmp_path / "c.pt", 0.0, "c"))
    monkeypatch.setattr(so, "START", sm.st.sha(W["start"])[:12])
    monkeypatch.setattr(so, "GIVEN", {w: (arg, sm.st.sha(W[arg])[:12]) for w, (arg, _) in so.GIVEN.items()})
    monkeypatch.setattr(so, "SEEDS", dict(test=(7307, 7308), training=(7301,)))
    monkeypatch.setattr(sm, "RUNS", 4)
    names = [f"START_x0.30_seed{s}_test" for s in (7307, 7308)]
    (tmp_path / "rec").mkdir()
    for s, n in zip((7307, 7308), names):
        r = toy("go2_branch_record.py", "--mode", "level", "--friction-scale", .3, "--num_envs", 24, "--num_steps", 700, "--cmd_resample_s", 10, "--seed", s,
                "--checkpoint", W["start"], "--out", tmp_path / "rec" / n)
        assert (tmp_path / "rec" / n / "trace.npz").is_file(), r.stdout[-1500:] + r.stderr[-2500:]
        (tmp_path / "rec" / n / "summary.json").write_text('{"use": "test"}')
    pick = lambda out: so.main(["pick", "--recordings", str(tmp_path / "rec"), *[str(x) for k, v in W.items() if k != "start" for x in (f"--{k}", v)], "--out", str(out)])
    out = tmp_path / "pick"
    assert pick(out) == 0, capsys.readouterr().out
    j = json.loads((out / "moments.json").read_text())
    assert [f["name"] for f in j["files"]] == names and j["counts"]["used"] > 5 and sm.WALKERS[2] == "START"             # the other tool is as before
    (tmp_path / "sim").mkdir()
    for f in j["files"]:
        with np.load(out / f["file"]) as m, np.load(tmp_path / "rec" / f["name"] / "trace.npz") as t:
            for n, r, k in zip(m["env"], m["start_row"], m["group"]):
                assert t["terminated"][r + {so.KINDS[0]: 24, so.KINDS[1]: 9}[str(k)], n] and np.array_equal(m["state"][(m["env"] == n) & (m["start_row"] == r)][0], t["state"][r, n])
        r = toy("go2_same_moments_sim.py", "--moments", out / f["file"], "--out", tmp_path / "sim" / f["name"])
        p = tmp_path / "sim" / f["name"] / f"runs_{f['name']}.npz"
        assert p.is_file(), r.stdout[-2000:] + r.stderr[-3000:]
        with np.load(p) as z, np.load(out / f["file"]) as m:                    # the toy's noise -> the task's noise, as in test_go2_same_moments.py
            d = {k: z[k] for k in z.files}
            assert list(json.loads(str(z["metadata"]))["walkers"]) == list(so.WALKERS) and not np.allclose(d["first_action"][0], d["first_action"][4])
            clean = np.concatenate([m["state"][:, :9], m["command"][:, :3], m["state"][:, 9:33], m["previous_action"]], 1)
            size = np.r_[sm.NOISE[:9], np.zeros(3), sm.NOISE[9:33], np.zeros(12)]
            d["first_obs"] = (clean + (d["first_obs"] - clean) / 0.5 * size).astype(np.float32)
        for k, w in enumerate(("start", "s2", "w7102", "w7104", "free")):
            d["first_action"][k] = d["first_obs"][k] @ torch.load(W[w], weights_only=False)["model_state_dict"]["actor.0.weight"].numpy().T
        np.savez(p, **d)
    if not TOOLS:
        pytest.skip("SAME_TOOLS is not set: the model part did not run")
    from test_go2_c0_check import ID
    from test_go2_g0 import fake_go2_wm
    np.savez(tmp_path / "norm.npz", **ID)
    fake_go2_wm(tmp_path / "h24.pt", ID)
    monkeypatch.setattr(sm.p3, "H24_SHA", sm.st.sha(tmp_path / "h24.pt"))
    monkeypatch.setattr(sm.t33, "NORM_PREFIX", sm.st.sha(tmp_path / "norm.npz")[:12])
    args = lambda o: ["score", "--pick", str(out), "--sim", str(tmp_path / "sim"), "--tools", TOOLS, "--h24", str(tmp_path / "h24.pt"), "--norm", str(tmp_path / "norm.npz"), "--out", str(tmp_path / o)]
    capsys.readouterr()
    assert so.main(args("score")) == 0, capsys.readouterr().out
    res, said = json.loads((tmp_path / "score/same_moments.json").read_text()), capsys.readouterr().out
    assert set(res["table"]) == set(so.KINDS) and f"READING, why: {res['reading']['cause']}" in said and "DRY RUN" not in said
    with np.load(tmp_path / "score/rows.npz") as r:
        assert r["walkers"].tolist() == list(so.WALKERS) and r["sim"].shape == (5, len(j["moments"]))
    j["own_tool_sha256"] = "0"
    (out / "moments.json").write_text(json.dumps(j))
    assert so.main(args("bad")) == 2 and "another version" in capsys.readouterr().out
    (tmp_path / "rec" / names[0] / "summary.json").write_text('{"use": "training"}')
    assert pick(tmp_path / "x") == 2 and "is not marked test" in capsys.readouterr().out


def test_launcher_option(box):  # noqa: F811
    d = box.dir
    for f in ("a", "b"):
        (d / f).write_text(f)
    r = box(OWN_FALLS=f"{d}/recordings", W7102=f"{d}/a", W7104=f"{d}/b", ZERO_PENALTY="/nowhere")
    o, = d.glob("start_own_falls_*")
    assert r.returncode == 0 and "SAME MOMENTS END" in (o / "report.txt").read_text(), r.stdout + r.stderr
    assert (o / "calls.txt").read_text().splitlines() == ["go2_start_own_falls.py pick gpu=", *["go2_same_moments_sim.py --moments gpu=0"] * 2, "go2_start_own_falls.py score gpu="]
    assert "no file /nowhere" in box(OWN_FALLS=f"{d}/recordings", W7102="/nowhere", W7104=f"{d}/b").stdout
