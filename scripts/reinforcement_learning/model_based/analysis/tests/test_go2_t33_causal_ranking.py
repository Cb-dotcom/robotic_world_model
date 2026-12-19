"""T33-causal ranking on synthetic lanes (laptop: numpy + pytest, no torch). Reuses the T33 test fakes (env T32_DIR, as
there). The world model is a numpy fake that is sequential (each step sees only its inputs), so a faithful transcription of
t31_rekap.roll can stand in for the pinned roll and the closed loop's replay gate is meaningful."""
import json

import numpy as np
import pytest

import test_go2_t33_mechanism as b33
from test_go2_t33_mechanism import fakes  # noqa: F401  (fixture)
import go2_t33_causal_ranking as c

t, opt, base = b33.t, b33.opt, b33.base
E = b33.E


def fake_heads(sd):
    """Every head copies the last input state and tilts it by 0.3 x the first action dim + its own offset (sd.u x k)."""
    def heads(xs, xa):
        last = np.asarray(xs[:, -1], np.float64)
        means = np.repeat(last[None], E, 0)
        tl = base.tilt_deg(last[:, 6:9])[None] + 0.3 * np.asarray(xa[:, -1, 0], np.float64)[None] + sd.u * (np.arange(E)[:, None] - 2)
        means[..., 6:9] = base.grav(tl)
        means = means.astype(np.float32)
        return means, means.std(0, ddof=1).sum(-1).astype(np.float64)
    return heads


def seq_roll(sd, eps, starts, cut, last, H, norm, M=None):
    """t31_rekap.roll transcribed line by line onto fake_heads (cut support for T33's context roll)."""
    assert M is None
    heads, n = fake_heads(sd), len(starts)
    rep = lambda a: np.repeat(a, E, axis=0)
    drive, cols = np.tile(np.arange(E), n), np.arange(n * E)
    xs = rep(np.stack([eps[i].S[j - H:j] for i, j in starts]))
    xa = rep(np.stack([eps[i].A[j - H + 1:j + 1] for i, j in starts]))
    X, U = np.empty((n, E, last, eps[0].S.shape[1]), np.float32), np.empty((n, E, last))
    for m in range(last):
        means, u = heads(xs, xa)
        pred = means[drive, cols]
        X[:, :, m], U[:, :, m] = pred.reshape(n, E, -1), u.reshape(n, E)
        if m + 1 < last:
            xs = rep(np.stack([eps[i].S[j + m:j + m + 1] for i, j in starts])) if m + 1 <= cut else pred[:, None]
            xa = rep(np.stack([eps[i].A[j + m + 1:j + m + 2] for i, j in starts]))
    return X, np.zeros((n, E, last, 6), np.float32), U, np.full((n, E, last), 0.1, np.float32)


def fake_act(s, prev, cmd):
    return (0.5 * prev + 0.05 * s[:, 9:21] + 0.1 * cmd[:, :1]).astype(np.float32)


@pytest.fixture
def seq(fakes, monkeypatch):                                               # noqa: F811
    monkeypatch.setattr(b33, "fake_roll", seq_roll)
    monkeypatch.setattr(base.SD, "reset", lambda self: None, raising=False)
    monkeypatch.setattr(c, "make_heads", lambda sd, L: fake_heads(sd))
    monkeypatch.setattr(c, "make_policy", lambda name, tr, meta, norm, has_cmd, act: (fake_act, dict(fake=True)))


def episodes(seed, n=3, L=80):
    rng = np.random.default_rng(seed)
    eps = []
    for k in range(n):
        ep = base.Ep(rng.normal(0, 0.3, (L, 45)).astype(np.float32), "time_out", f"e{k}")
        ep.S[:, 6:9] = base.grav(rng.normal(5, 2, L))
        ep.A = rng.normal(0, 0.5, (L, 12)).astype(np.float32)
        ep.feat = np.column_stack([rng.normal(0, 1, (L, 3)), np.zeros(L)])
        eps.append(ep)
    return eps


# ----------------------------------------------------------------------------- causality

def test_causal_columns_drop_only_the_future_command_flag(fakes):          # noqa: F811
    assert c.C_COLS == tuple(x for x in t.B_COLS if x != "chg_fwd") and len(c.C_COLS) == len(t.B_COLS) - 1
    rng = np.random.default_rng(0)

    def rows(seed, L=90):
        r = np.random.default_rng(seed)
        ch = r.random(L) < 0.05
        return dict(tilt=r.normal(5, 2, L), w=r.random(L), wxy=r.random(L), v=r.random(L), cxy=r.random(L), cwz=r.random(L),
                    change=ch, since=t.rows_since(ch))
    R = [rows(s) for s in range(4)]
    starts = [(i, j) for i in range(4) for j in (32, 48, 64)]
    f0 = t.window_feats(R, starts)
    for i, j in starts:                                                       # rewrite every row from the window start on
        R2 = [dict(x) for x in R]
        r = R2[i] = {k: v.copy() for k, v in R[i].items()}
        for k in ("tilt", "w", "wxy", "v", "cxy", "cwz"):
            r[k][j:] = rng.normal(50, 10, len(r[k]) - j)
        r["change"][j:] = True
        r["since"] = t.rows_since(r["change"])
        f1 = t.window_feats(R2, [(i, j)])
        for col in c.C_COLS:
            assert f1[col][0] == f0[col][starts.index((i, j))], col
        assert f1["chg_fwd"][0] == 1.0
    assert f0["chg_fwd"].min() == 0.0                                         # it did read the future rows


def test_closed_roll_reads_nothing_after_the_origin(fakes):                # noqa: F811
    sd = base.SD(None, u=0.3)
    sd.reset = lambda: None
    eps, starts = episodes(1), [(0, 32), (1, 40), (2, 60)]
    X, U = c.closed_roll(sd, fake_heads(sd), fake_act, eps, starts, 16, 32)
    Xr, _, Ur, _ = seq_roll(sd, eps, starts, 0, 16, 32, None)
    Xp, Up = c.closed_roll(sd, fake_heads(sd), None, eps, starts, 16, 32)
    assert np.array_equal(Xp, Xr) and np.array_equal(Up, Ur)                   # replay == the roll it mirrors
    assert np.array_equal(U[:, :, 0], Ur[:, :, 0]) and not np.allclose(U[:, :, 1:], Ur[:, :, 1:])
    for (i, j) in starts:                                                     # scramble everything after the origin
        eps[i].S[j:] = 9.0
        eps[i].A[j + 1:] = 9.0
        eps[i].feat[j + 1:] = 9.0
    X2, U2 = c.closed_roll(sd, fake_heads(sd), fake_act, eps, starts, 16, 32)
    assert np.array_equal(X2, X) and np.array_equal(U2, U)
    assert not np.array_equal(c.closed_roll(sd, fake_heads(sd), None, eps, starts, 16, 32)[1], Up)   # replay is not causal
    eps[0].A[32] += 1.0                                                       # the origin action is an input
    assert not np.array_equal(c.closed_roll(sd, fake_heads(sd), fake_act, eps, starts, 16, 32)[1][0], U[0])


# ----------------------------------------------------------------------------- ranking

def ws_ranking(seed=0, n_eps=60, per=5):
    ws = []
    for s in range(3):
        w = b33.lane_w(n_eps, per, [2.0, 3.0, 4.0], 0.5, seed + 10 + s)
        rng = np.random.default_rng(seed + s)
        n = n_eps * per
        big = rng.random(n) < 0.15
        w["M"]["e"][big] += 20.0
        w["chg_fwd"] = (big & (rng.random(n) < 0.7)).astype(np.float64)       # the future flag knows most large errors
        noise = lambda: np.exp(rng.normal(np.log(0.3), 0.05, n))
        w["M"]["u1"], w["M"]["u16m"] = noise(), noise() * np.where(big, 3.0, 1.0)
        w["M"]["ucl4m"], w["M"]["ucl16m"] = noise(), noise() * np.where(big, 3.0, 1.0)
        ws.append(w)
    return ws


def test_ranking_reproduces_the_registered_block_and_reads_the_causal_sets(fakes):   # noqa: F811
    ws = ws_ranking()
    r, rb = c.ranking(ws), t.ranking_block(ws)["tilt"]
    assert r["closed_loop"] and c.same(dict(auroc={k: r["auroc"][k] for k in ("B", "B_u1", "B_u16m")},
                                            delta={k: r["delta"][f"{k}-B"] for k in ("B_u1", "B_u16m")}), rb, 1e-12)
    assert r["n_pos"] == rb["n_pos"]
    d = {k: v["d"] for k, v in r["delta"].items()}
    assert d["B-C"] > 0.1 and r["delta"]["B-C"]["ci"][0] > 0                   # chg_fwd carried information
    assert d["C_ucl16m-C"] > 0.1 and d["C_ucl16m-C_u1"] > 0.1 and d["C_u16m-C"] > 0.1
    assert abs(d["C_u1-C"]) < 0.03 and abs(d["C_ucl4m-C"]) < 0.03
    for w in ws:
        w["M"]["ucl16m"][:] = np.nan                                           # a lane without the closed loop
    r2 = c.ranking(ws)
    assert not r2["closed_loop"] and "C_ucl16m-C" not in r2["delta"] and r2["auroc"]["C"] == r["auroc"]["C"]
    s = c.summary({"1": r, "2": r, "3": r2})
    assert s["B-C"]["up"] == 3 and s["C_ucl16m-C"]["n_blocks"] == 2 and s["C_u1-C"]["not_up"] == 3


# ----------------------------------------------------------------------------- full run

def registered(tmp, mp):
    assert t.main(b33.argv(mp, tmp / "t33")) == 0
    return tmp / "t33" / "t33.json"


def cargv(mp, out, t33j, *extra):
    return ["--manifest", str(mp), "--out", str(out), "--t33-json", str(t33j), "--t32-dir", str(b33.T32_DIR),
            "--t31", str(b33.T32_DIR / "t31_rekap.py"), *extra]


def test_full_run(tmp_path, seq, capsys):
    mp = b33.write(tmp_path, b33.manifest(tmp_path))
    j33 = registered(tmp_path, mp)
    capsys.readouterr()
    assert c.main(cargv(mp, tmp_path / "o", j33)) == 0
    out = capsys.readouterr().out
    assert out.startswith("T33-causal (exploratory): 18 lanes bound; registered T33 9b1689aa5965;") and "T33-causal: OK" in out
    j = json.loads((tmp_path / "o" / "causal.json").read_text())
    assert j["replay_gate_passed"] and j["label"].startswith("EXPLORATORY") and j["dropped_columns"] == ["chg_fwd"]
    reg = json.loads(j33.read_text())
    for f in ("0.3", "1.0"):
        for b in ("1", "2", "3"):
            x = j["blocks"][f][b]
            assert x["closed_loop"] and {"C_u1-C", "C_ucl4m-C", "C_ucl16m-C", "B-C", "C_u16m-C"} <= set(x["delta"])
            assert x["registered"]["auroc"] == reg["blocks"][f][b]["ranking"]["tilt"]["auroc"]
    assert (tmp_path / "o" / "causal.txt").read_text() in out
    assert c.main(cargv(mp, tmp_path / "o", j33)) == 2                         # never overwrites


def test_infeasible_closed_loop_keeps_variants_1_to_3(tmp_path, seq, monkeypatch, capsys):
    mp = b33.write(tmp_path, b33.manifest(tmp_path))
    j33 = registered(tmp_path, mp)

    def pol(name, tr, meta, norm, has_cmd, act):
        c.need(not name.startswith("OFF_1,2@1.0"), f"{name}: the recording lacks ['policy_observation']", c.Infeasible)
        return fake_act, {}
    monkeypatch.setattr(c, "make_policy", pol)
    assert c.main(cargv(mp, tmp_path / "o", j33)) == 1
    j = json.loads((tmp_path / "o" / "causal.json").read_text())
    assert j["problems"] == ["closed loop infeasible: OFF_1,2@1.0/0: the recording lacks ['policy_observation']"]
    b = j["blocks"]["1.0"]
    assert not b["2"]["closed_loop"] and "C_u1-C" in b["2"]["delta"] and "C_ucl16m-C" not in b["2"]["delta"]
    assert b["1"]["closed_loop"] and j["blocks"]["0.3"]["2"]["closed_loop"]
    assert "closed loop: INFEASIBLE" in capsys.readouterr().out


def test_real_make_policy_refuses_a_recording_without_policy_fields(fakes):   # noqa: F811
    with pytest.raises(c.Infeasible, match="lacks"):
        c.make_policy("x", dict(state=0, command=0), {}, None, True, "elu")
    with pytest.raises(c.Infeasible, match="command"):
        c.make_policy("x", {k: 0 for k in c.NEED_KEYS}, {}, None, False, "elu")


@pytest.mark.parametrize("case", ["auroc", "n_windows", "tool", "manifest"])
def test_registered_mismatch(tmp_path, seq, capsys, case):
    mp = b33.write(tmp_path, b33.manifest(tmp_path))
    j = json.loads(registered(tmp_path, mp).read_text())
    if case == "auroc":
        j["blocks"]["0.3"]["3"]["ranking"]["tilt"]["auroc"]["B_u16m"] += 1e-4
    elif case == "n_windows":
        j["lanes"]["F_1,1@0.3"]["n_windows"] -= 1
    elif case == "tool":
        j["tool_sha256"] = "0" * 64
    else:
        j["manifest_sha256"] = "0" * 64
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(j))
    rc = c.main(cargv(mp, tmp_path / "o", bad))
    assert rc == (3 if case in ("auroc", "n_windows") else 2) and not (tmp_path / "o").exists()
    assert ("GATE" if rc == 3 else "REFUSED") in capsys.readouterr().out


def test_replay_gate(tmp_path, seq, monkeypatch, capsys):
    mp = b33.write(tmp_path, b33.manifest(tmp_path))
    j33 = registered(tmp_path, mp)
    real = c.closed_roll

    def off(sd, heads, act, eps, starts, last, H):
        X, U = real(sd, heads, act, eps, starts, last, H)
        return (X + 1e-3, U) if act is None else (X, U)
    monkeypatch.setattr(c, "closed_roll", off)
    assert c.main(cargv(mp, tmp_path / "o", j33)) == 3 and "differs from t31_rekap.roll" in capsys.readouterr().out
