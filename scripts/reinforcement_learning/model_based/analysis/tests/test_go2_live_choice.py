"""go2_live_choice.py: the choice on made-up scores, the imagined path against the library's, and the real entry script with the stand-in simulator (CPU)."""
import json

import numpy as np
import pytest

from test_go2_live_arms import collect, model  # noqa: F401  (model is a fixture; sets the paths)
import go2_live_arms as L
import go2_live_choice as G


def run(arm, seed=3, N=40, T=1100, shift=0.0):
    log = []
    imagine = lambda S, A, C, robot, s: (np.abs(C[:, 0] * 3 + C[:, 2] + 7) + shift, np.abs(C[:, 1] * 3 - C[:, 2] + 7))
    c = G.Chooser(arm, seed, N, imagine, log.append)
    for t in range(1, T + 1):
        c.observe(np.zeros((N, 45)), np.zeros((N, 12)), (c.age >= 999) | (np.arange(N) == 0) & (t == 250))
        c.decide(np.zeros((N, 12)))
    return c, log


def test_times_list_and_choice():
    assert set(G.ALLOWED.sum(1)) == {7, 8} and not G.ALLOWED.diagonal().any()
    first = {}
    for arm in G.ARMS:
        c, log = run(arm)
        assert {a for x in log for a in x["age"]} == set(G.TIMES) and c.made == 39 * 6 + 1 + 4             # 39 robots: 5, and 1 in the next episode; robot 0: 1 before its reset, 4 after it
        for x in log:
            for o, n, s, d, u, t in zip(x["old"], x["next"], x[arm], x["random"], x["luck"], x["tilt"]):
                ok = np.flatnonzero(G.ALLOWED[o]).tolist()
                best = sorted(ok, key=lambda j: (s[j], d[j]), reverse=True)
                assert n == best[0 if arm == "random" else int(3 * u)] and [j for j in range(12) if t[j] >= 0] == ok
        first[arm] = log[0]
    assert all(first[a]["old"] == first["random"]["old"] and first[a]["random"] == first["random"]["random"] for a in G.ARMS)   # same start, same draws
    assert len({tuple(first[a]["next"]) for a in G.ARMS}) == 4
    assert run("tilt", shift=5.0)[1][0]["next"] == first["tilt"]["next"]


def test_three_highest_give_the_jump_arm_more_kinds_of_command():
    pairs = {}
    for arm in ("random", "jump"):
        _, log = run(arm, N=96, T=2000)
        pairs[arm] = {(o, n) for x in log for o, n in zip(x["old"], x["next"])}
    assert 40 <= len(pairs["jump"]) <= 46 and len(pairs["random"]) > 85


def test_the_gpu_stays_visible(model):  # noqa: F811
    """In a process of its own: the files hide the GPU only when they are imported for the first time. Card 7 does not exist; everything runs on the processor."""
    import os
    import subprocess
    import sys
    from pathlib import Path
    code = (f"import sys, os; sys.path[:0] = [{str(Path(G.__file__).parent)!r}, {str(Path(G.__file__).parents[1])!r}]; import go2_live_choice as G; "
            f"G.make_imagine({str(model / 'wm.pt')!r}, {str(model / 'n.npz')!r}, None); print('GPU', os.environ['CUDA_VISIBLE_DEVICES'])")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES="7"))
    assert "GPU 7" in r.stdout, r.stderr[-2000:]


def test_imagined_path_is_the_library_s(model):  # noqa: F811
    import torch
    import go2_same_moments as sm
    import go2_t33_causal_ranking as tc
    from go2_g0_replay import load_model
    g, w = np.random.default_rng(0), torch.from_numpy(np.random.default_rng(1).normal(0, .1, (48, 12)).astype(np.float32))
    S, A = g.normal(0, .1, (3, 32, 45)).astype(np.float32), g.normal(0, .1, (3, 32, 12)).astype(np.float32)
    S[..., 8] -= 1
    robot, C = np.array([0, 0, 1, 2]), L.HARD[[0, 4, 4, 8]]
    imagine = G.make_imagine(model / "wm.pt", model / "n.npz", lambda o: o @ w)
    t, u = imagine(S, A, C, robot, [1, 2])
    assert np.array_equal(t, imagine(S, A, C, robot, [1, 2])[0]) and not np.array_equal(t, imagine(S, A, C, robot, [1, 3])[0])
    one = imagine(S[2:], A[2:], C[3:], np.array([0]), [1, 2])
    assert one[0].shape == (1,) and (u > 0).all() and t[0] != t[1]
    # the same path, written out by hand: one model step after the other, no noise
    old, sm.NOISE = sm.NOISE, np.zeros(45)
    try:
        t0, u0 = G.make_imagine(model / "wm.pt", model / "n.npz", lambda o: o @ w)(S, A, C, robot, 0)
    finally:
        sm.NOISE = old
    sd, _, norm, _ = load_model(model / "wm.pt", model / "n.npz", "cpu")
    E, act = len(sd.state_heads), lambda s, a, c: torch.cat([s[:, :9], c, s[:, 9:33], a], 1) @ w      # raw numbers in the order of the policy's 48 inputs
    from go2_c0_check import ppo_spread
    from go2_g0_replay import all_heads
    for k in range(4):
        tilt, spread, c = [], [], torch.from_numpy(C[k:k + 1])
        for e in range(E):
            sd.reset()
            s, a = torch.from_numpy(S[robot[k]][None]), torch.from_numpy(A[robot[k]][None])
            now = act(s[:, -1], a[:, -1], c)
            xs, xa, best, most = s / .5, torch.cat([a[:, 1:], now[:, None]], 1), 0, 0
            for _ in range(G.AFTER):
                with torch.no_grad():
                    m = all_heads(sd, xs, xa)[0]
                x = m[e] * .5
                best, most = max(best, float(np.degrees(np.arctan2(x[0, 6:8].norm(), -x[0, 8])))), max(most, float(ppo_spread(m)[0]))
                now = act(x, now, c)
                xs, xa = x[:, None] / .5, now[:, None]
            tilt.append(best)
            spread.append(most)
        assert t0[k] == pytest.approx(np.mean(tilt), rel=1e-3) and u0[k] == pytest.approx(np.mean(spread), rel=1e-3)


def test_entry_and_table(model, monkeypatch, capsys):  # noqa: F811
    d = model
    for a in G.ARMS:
        collect(monkeypatch, d / f"{a}.npz", a, 2, N=16, T=1100, mode="--choose")
    files = [str(d / f"{a}.npz") for a in G.ARMS]
    code = G.main([*files, "--out", str(d / "t.json")])
    out = capsys.readouterr().out
    assert code == 0, out[-3000:]
    r = json.loads((d / "t.json").read_text())["arms"]
    assert all(r[a]["agree"][a] == 1 and r[a]["changes"] >= 16 * 5 and r[a]["jump_min"] >= L.JUMP - 1e-6 for a in G.ARMS) and r["jump"]["jump_mean"] > r["random"]["jump_mean"]
    with np.load(d / "tilt.npz") as z:
        assert json.loads(str(z["metadata"]))["live_arm"]["arm"] == "tilt"
        assert set(map(tuple, z["command"].reshape(-1, 3).tolist())) <= set(map(tuple, L.HARD.tolist()))
    log = L.log_path(d / "spread.npz")
    lines = log.read_text().splitlines()
    x = json.loads(lines[1])
    x["next"][0] = next(j for j in np.flatnonzero(G.ALLOWED[x["old"][0]]).tolist() if j != x["next"][0])
    log.write_text("\n".join([lines[0], json.dumps(x), *lines[2:]]) + "\n")
    assert G.main([*files, "--out", str(d / "u.json")]) == 1 and "not the arm's choice" in capsys.readouterr().out
    for bad in (dict(arm="tilt", extra=("--commands", "hard")), dict(arm="unsure")):
        with pytest.raises(SystemExit):
            collect(monkeypatch, d / "bad.npz", seed=3, mode="--choose", **bad)
