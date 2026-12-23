"""C2 / C3 / C4 (go2_signal_command.py) on made-up numbers, random weights and synthetic recordings. CPU. Fixtures come from
test_go2_signal_tests.py; SIGNAL_TOOLS as there (end-to-end test). LIVE_ARMS=<go2_live_arms.py>: also plug the signals into the
real collector class."""
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_go2_signal_tests as base  # noqa: E402
from test_go2_signal_tests import ID, L, TOOLS, e2e, ep, folders, gc, model, q, restore_go2_class, rp, st, traces  # noqa: E402,F401
if TOOLS:
    from test_go2_signal_tests import run  # noqa: F401
import go2_signal_command as sc  # noqa: E402

ACT = lambda s, prev, cmd: np.tanh(s[:, :12] + 0.5 * prev + cmd[:, :1]).astype(np.float32)   # noqa: E731


# ------------------------------------------------------------------ C2

def test_change_equals_the_library_and_reads_nothing_after_the_start(tmp_path):
    import torch
    sd, eps, starts = model(tmp_path), [ep(80, 1), ep(90, 2)], [(0, 10), (1, 60)]
    old, new = np.array([[.3, 0, .4], [0, 0, 0]], np.float32), np.array([[.6, 0, 0], [.45, 0, -.4]], np.float32)
    d, u1 = sc.command_change(sd, L, ACT, sc.history(eps, starts), old, new)
    for n, (i, j) in enumerate(starts):
        h, got = min(32, j), []
        for cmd in (old, new):
            total = []
            for k in range(5):
                a = ACT(eps[i].S[j - 1:j], eps[i].A[j - 1:j], cmd[n:n + 1])   # the first action is the policy's under this command
                xs, xa = torch.from_numpy(eps[i].S[j - h:j][None]), torch.from_numpy(np.concatenate([eps[i].A[j - h + 1:j], a])[None])
                sd.reset()
                for m in range(8):
                    mean, _, epi, *_ = sd(xs, xa, torch.full((1, 1, 1), k, dtype=torch.long))
                    total.append(float(epi[0]))
                    a = ACT(mean.detach().numpy(), a, cmd[n:n + 1])
                    xs, xa = mean.detach()[:, None], torch.from_numpy(a)[:, None]
            got.append((np.mean(total), total[0]))
        assert d[n] == pytest.approx(got[1][0] - got[0][0], abs=1e-4 * got[0][0]) and u1[n] == pytest.approx(got[0][1], rel=1e-4)
    sd.reset()
    assert np.abs(d).min() > 0 and not sc.command_change(sd, L, ACT, sc.history(eps, starts), old, old)[0].any()
    g = np.random.default_rng(0)
    for how in ("shuffle", "replace"):
        for (i, j), e in zip(starts, eps):
            for v in (e.S, e.A, e.feat):                                       # also the recorded action at the start itself
                v[j:] = g.permutation(v[j:]) if how == "shuffle" else np.nan
        again = sc.command_change(sd, L, ACT, sc.history(eps, starts), old, new)
        assert np.array_equal(again[0], d) and np.array_equal(again[1], u1)


class Loud(base.PerfectModel):
    """Head k is off by k x the size of the last action, so a command that makes the policy act harder is less certain."""

    def __init__(self):
        super().__init__()
        self.state_base = lambda s, a: __import__("torch").cat([s[:, -1] * 0.9, a[:, -1].norm(dim=1, keepdim=True)], 1)
        self.state_heads = [lambda b, s, k=k: (b[:, :45] + 0.01 * k * b[:, 45:], b[:, :45] * 0 + 0.1) for k in range(5)]


def test_change_has_the_right_sign():
    act = lambda s, prev, cmd: np.repeat(cmd[:, :1], 12, 1).astype(np.float32)  # noqa: E731
    slow, fast = np.zeros((1, 3), np.float32), np.array([[.6, 0, 0]], np.float32)
    h = sc.history([ep(60, 1)], [(0, 40)])
    up, down = (sc.command_change(Loud(), L, act, h, *v)[0][0] for v in ((slow, fast), (fast, slow)))
    assert up > 0.1 and down == pytest.approx(-up)


def files(tmp_path):
    from policy_loop import save_actor
    from test_go2_g0 import fake_go2_wm
    g = np.random.default_rng(0)
    norm = dict(state_mean=g.normal(0, .1, 45), state_std=g.uniform(.5, 2, 45), action_mean=g.normal(0, .1, 12), action_std=g.uniform(.5, 2, 12))
    norm = {k: v.astype(np.float32) for k, v in norm.items()}
    np.savez(tmp_path / "norm.npz", **norm)
    return fake_go2_wm(tmp_path / "wm2.pt", norm), tmp_path / "norm.npz", save_actor(tmp_path / "actor2.pt"), norm


def test_live_interface_gives_the_offline_values(tmp_path):
    import torch
    from policy_loop import ObservationBuilder, Policy
    wm, npz, actor, norm = files(tmp_path)
    g = np.random.default_rng(1)
    S, A = g.normal(0, .3, (6, 32, 45)).astype(np.float32), g.normal(0, .3, (6, 32, 12)).astype(np.float32)
    old, new = sc.COMMANDS[[0, 3, 5, 7, 9, 11]], sc.COMMANDS[[1, 3, 8, 2, 4, 6]]
    f = sc.make_change(wm, npz, actor, clip=1.0)
    d = f(S, A, old, new)
    assert d.shape == (6,) and d[1] == 0 and np.abs(np.delete(d, 1)).min() > 0
    A2 = A.copy()
    A2[:, -1] = 9.0
    assert np.array_equal(f(S, A2, old, new), d)                              # the action taken now is asked again
    n = lambda v, k: ((v - norm[f"{k}_mean"]) / norm[f"{k}_std"]).astype(np.float32)  # noqa: E731
    pol, build = Policy(actor, clip=1.0), ObservationBuilder("go2_flat", norm)
    act = lambda s, p, c: n(pol(build(*map(torch.from_numpy, (np.array(s), np.array(p), np.array(c))))).numpy(), "action")  # noqa: E731
    pad = lambda k: np.full((9, k), np.nan, np.float32)                        # noqa: E731
    e = [SimpleNamespace(S=np.r_[n(s, "state"), pad(45)], A=np.r_[pad(12)[:1], n(a[:-1], "action"), pad(12)]) for s, a in zip(S, A)]
    off = sc.command_change(rp.load_model(wm, npz, "cpu")[0], L, act, sc.history(e, [(i, 32) for i in range(6)]), old, new)[0]
    assert np.allclose(off, d, atol=1e-6)
    t = sc.fit_residual(np.exp(g.normal(size=400)), g.random(400))
    u = lambda s, a, c=None, nc=None: np.abs(s[:, -1, 0]) + 0.1               # noqa: E731
    assert np.array_equal(sc.make_residual(t, u)(S, A, old, new), sc.residual(t, u(S, A), st.sel.cue(S[:, -1])))


@pytest.mark.skipif(not os.environ.get("LIVE_ARMS"), reason="LIVE_ARMS is not set")
def test_both_signals_run_in_the_real_collector(tmp_path):
    spec = importlib.util.spec_from_file_location("go2_live_arms", os.environ["LIVE_ARMS"])
    live = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(live)
    assert np.array_equal(live.COMMANDS, sc.COMMANDS) and live.H == sc.H
    wm, npz, actor, _ = files(tmp_path)
    g = np.random.default_rng(2)
    unsure = live.make_unsure(wm, npz)
    x = g.normal(0, .3, (300, 32, 45)).astype(np.float32)
    assert np.allclose(live.motion(x), st.sel.cue(x[:, -1]), rtol=1e-9)
    table = sc.fit_residual(unsure(x, x[..., :12]), live.motion(x))
    signals = dict(motion=live.motion, unsure=sc.make_change(wm, npz, actor), residual=sc.make_residual(table, unsure))
    lines, N, T = [], 6, 70
    c = live.Collector("random", dict(schedule=live.SCHEDULE), 0, N, signals, lines.append)
    tr = dict(next_state=g.normal(0, .3, (T, N, 45)).astype(np.float32), action=g.normal(0, .3, (T, N, 12)).astype(np.float32),
              done=np.zeros((T, N), bool), command=np.zeros((T, N, 3), np.float32))
    for t in range(T - 1):
        tr["command"][t] = c.command
        c.observe(tr["next_state"][t], tr["action"][t], tr["done"][t])
        c.decide(tr["action"][t + 1])
    assert len(lines) == 2
    for y in lines:                                                           # live value = value recomputed from the recording
        rows, nxt = [(y["t"], n) for n in y["env"]], live.COMMANDS[y["next"]]
        for k, f in signals.items():
            assert np.allclose(live.offline_signal(tr, f, rows, tr["action"][y["t"], y["env"]], nxt), y[k], rtol=1e-5, atol=1e-6)


# ------------------------------------------------------------------ C3, C4

def grid(n_ep=120, rows=95, seed=0):
    g = np.random.default_rng(seed)
    c = np.repeat(np.arange(n_ep), rows)
    age = np.tile(10 + 10 * np.arange(rows), n_ep)
    return g, dict(cluster=np.array([f"r{i % 2}/{i}" for i in c], object), rec=np.array([f"r{i % 2}" for i in c], object), age=age,
                   since=np.where(age >= 500, age - 500, age), fall=c % 10 == 0, motion=np.exp(g.normal(size=len(c))))


def test_near_and_equal_number_of_alarms():
    ep_, step = np.array([0, 0, 0, 1, 1]), np.array([10, 35, 40, 10, 100])
    assert sc.near(np.array([1, 0, 0, 0, 1], bool), ep_, step).tolist() == [True, True, False, False, True]   # 25 yes, 30 no, not across robots
    g, d = grid()
    a, b = sc.fire(d["motion"], d["rec"]), sc.fire(np.zeros(len(d["age"])), d["rec"])
    assert a.sum() == b.sum() == 2 * round(0.1 * len(a) / 2) and d["motion"][a & (d["rec"] == "r0")].min() > d["motion"][~a & (d["rec"] == "r0")].max()


def test_overlap_of_the_same_and_of_independent_signals_and_the_residual_removes_motion():
    g, d = grid()
    cl, m, rec = d["cluster"].astype(str), d["motion"], d["rec"].astype(str)
    o = sc.overlap(m * 2, m, cl, rec, d["age"])
    assert o["share"] == o["other_way"] == o["same_row"] == 1 and o["alarms"][0] == o["alarms"][1]
    o = sc.overlap(g.random(len(m)), m, cl, rec, d["age"])
    assert abs(o["share"] - o["chance"]) < 0.03 and o["chance"] == pytest.approx(1 - 0.9 ** 5, abs=0.03)
    own = g.normal(size=len(m))
    d["unsure"] = np.exp(np.log(m) ** 3 / 5 + 0.1 * own * (1 + m))             # driven by motion, not linear, spread grows with it
    r = sc.score(d, None, 0.02)
    assert r["arm_unsure_uses"] == "residual" and r["overlap"]["unsure"]["same_row"] > 0.6
    assert abs(r["overlap"]["residual"]["same_row"] - 0.1) < 0.04 and np.corrcoef(d["residual"], own)[0, 1] > 0.9
    d["unsure"] = np.exp(own)
    k = sc.score(d, None, 0.02)["overlap"]["unsure"]
    assert k["ci"][0] <= k["chance"] <= k["ci"][1]


def test_the_residual_of_an_episode_comes_from_other_episodes():
    g, d = grid(20, 100)
    d["unsure"] = np.exp(g.normal(size=len(d["age"])))
    sc.score(d, None, 0.02)
    first, me = d["residual"].copy(), d["cluster"] == "r0/0"
    d["unsure"] = np.where(me, d["unsure"] * np.exp(2.0), d["unsure"])
    sc.score(d, None, 0.02)
    fold = st.t33.folds_of(d["cluster"])
    mine = fold == fold[me][0]
    t = sc.fit_residual(d["unsure"][~mine], d["motion"][~mine])
    sd = np.array(t["std"])[np.searchsorted(t["edges"], d["motion"][me], side="right")]
    assert np.allclose(d["residual"][me] - first[me], 2.0 / sd)                # its own table did not move
    assert np.array_equal(d["residual"][mine & ~me], first[mine & ~me]) and not np.allclose(d["residual"][~mine], first[~mine])


def test_time_table_shows_a_signal_that_only_means_just_started():
    g, d = grid()
    v = g.random(len(d["age"]))
    for signal, axis in ((v + 5 * (d["age"] < 50), "age"), (v + 5 * (d["since"] < 50), "since")):
        b = [x["fires"] for x in sc.by_time(signal, d, 0.02)[axis]]
        assert min(b[:2]) > 0.8 and max(x for x in b[2:] if x is not None) < 0.1
    flat = sc.by_time(v, d, 0.02)
    assert all(abs(x["fires"] - 0.1) < 0.05 for a in flat.values() for x in a if x["rows"] > 400)
    assert [x["rows"] for x in flat["age"]] == [120 * n for n in (2, 2, 5, 15, 25, 46)]             # rows 10-20, 30-40, 50-90, ...
    assert [x["rows"] for x in flat["since"]][-1] == 0 and flat["since"][-1]["fires"] is None
    ch, since = sc.command_times(np.array([[0, 0, 0], [0, 0, .05], [.3, 0, .05], [.3, 0, .06], [.3, 0, .4], [.3, 0, .4]]))
    assert ch.tolist() == [2, 4] and since.tolist() == [0, 1, 0, 1, 0, 1]     # a drifting turn command is not a change


def test_c2_reading_finds_a_planted_signal_only():
    g, d = grid(200, 40)
    d["unsure"] = np.exp(g.normal(size=len(d["age"])))
    at = np.arange(5, len(d["age"]), 20)
    big = g.random(len(at)) < 0.12
    e = {k: d[k][at] for k in ("cluster", "rec", "age", "since", "fall", "motion", "unsure")}
    e.update(tilt=np.where(big, 9.0, 1.0) + 0.01 * g.random(len(at)), vxy=np.ones(len(at)), cue_tilt=g.random(len(at)), cue_command_step=g.random(len(at)))
    e["H24|change"] = g.normal(0, 1, len(at)) + 6 * big - 3                     # signed
    r = sc.score(d, e, 0.02)
    v = sc.verdicts(r)
    assert v["change"] == "FINDS MORE" and "FINDS MORE" not in (v["unsure"], v["residual"]) and r["changes"] == len(at)
    e["cue_command_step"] = e["H24|change"] + 4                                # a cue that knows the same takes the claim away
    assert sc.verdicts(sc.score(d, e, 0.02))["change"] != "FINDS MORE"
    assert any("C2 x: change" in t for t in sc.text(dict(x=r)))


def test_every_row_reads_only_its_past(tmp_path):
    cut, out = 70, []
    for change in (False, True):
        g, eps = np.random.default_rng(3), [ep(100, 1), ep(110, 2, "time_out")]
        for e in eps:
            e.fresh, e.feat[:, :3] = True, np.repeat(g.uniform(-1, 1, (4, 3)), 33, 0)[:e.L]   # changes at rows 33, 66, 99
            e.S[:, 8] -= 3.0                                                  # nearly upright
            if change:
                e.S[cut:], e.A[cut + 1:], e.feat[cut + 1:] = e.S[cut:] + 0.5, e.A[cut + 1:] - 1, 9.0
        r = SimpleNamespace(name="r", group="nominal", eps=eps, act=ACT, dt=0.02)
        out.append(sc.rows_of(r, dict(H24=model(tmp_path)), g.normal(size=(60, 57)).astype(np.float32), L, None, ID, dict(gate=True), 0.02,
                              np.random.default_rng(0)))
    for (a, b), sigs in zip(zip(*out), (("motion", "unsure", "change", "heads", "sigma", "distance", "noise"), ("motion", "unsure", "H24|change", "cue_tilt",
                                                                                                                  "cue_command", "cue_command_step"))):
        ka, kb = a["age"] <= cut, b["age"] <= cut
        assert ka.sum() == kb.sum() > 3 and all(np.allclose(a[s][ka], b[s][kb], rtol=1e-5, atol=1e-7, equal_nan=True) for s in sigs)
    a, b = out[0][1], out[1][1]
    assert a["age"].tolist() == [33, 66, 33, 66, 99] and a["H24|change"].all() and not a["since"].any() and (a["cue_command_step"] > 0).all()
    assert not np.allclose(a["tilt"][1], b["tilt"][1])                         # row 66: only the error reads rows 66-73


# ------------------------------------------------------------------ end to end

@pytest.fixture
def held_commands(monkeypatch):
    real = base.random_trace

    def held(*a, **k):
        tr = real(*a, **k)
        tr["command"] = tr["command"][np.arange(len(tr["command"])) // 60 * 60]
        return tr
    monkeypatch.setattr(base, "random_trace", held)


@e2e
def test_end_to_end_on_the_t23_folders(held_commands, folders, tmp_path, capsys, monkeypatch):  # noqa: F811
    monkeypatch.setitem(st.t10.RULE, "cap", 1e9)                              # random weights: any noise size is allowed
    o = tmp_path / "o"
    rc = sc.main([*folders[1], "--out", str(o)])
    text = capsys.readouterr().out
    assert rc == 0, text
    j = json.loads((o / "command.json").read_text())
    r = j["results"]["nominal"]
    assert set(j["results"]) == {"nominal", "x0.30"} and set(r["time"]) == set(sc.ORDER) and len(r["residual_table"]["mean"]) == 20
    assert set(r["change_mean"]) == {"H24", "refit 1", "refit 2", "refit 3"} and r["changes"] > 50 and "signals" in r["detection"]["episodes"]
    assert r["overlap"]["unsure"]["alarms"][0] == r["overlap"]["unsure"]["alarms"][1]
    assert sum(b["rows"] for b in r["time"]["heads"]["age"]) * 2 < sum(b["rows"] for b in r["time"]["unsure"]["age"])
    assert sc.main([*folders[1], "--out", str(o)]) == 2                       # never writes into an old folder
    assert sc.main([*folders[1], "--out", str(tmp_path / "sealed_x")]) == 2
