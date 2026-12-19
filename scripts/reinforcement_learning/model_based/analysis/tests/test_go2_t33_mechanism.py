"""T33 mechanism analysis on synthetic lanes (laptop: numpy + pytest, no torch). Needs the frozen T32 folder (env T32_DIR,
default /workspace/approvals/t32_optimism): t32_optimism.py and its test fakes (test_t32_optimism.py,
test_t32_reward_gap.py) are reused; T31's roll() is replaced by a numpy fake with the same signature."""
import json, os, sys
from pathlib import Path

import numpy as np
import pytest

T32_DIR = Path(os.environ.get("T32_DIR", "/workspace/approvals/t32_optimism"))
assert (T32_DIR / "t32_optimism.py").is_file(), f"set T32_DIR to the frozen t32_optimism folder (not found: {T32_DIR})"
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(T32_DIR)]
import go2_t33_mechanism as t  # noqa: E402
import t32_optimism as opt  # noqa: E402
import test_t32_optimism as base  # noqa: E402
import test_t32_reward_gap as rg  # noqa: E402

E, MARK = base.E, base.MARK
NORM = base.NORM


def fake_roll(sd, eps, starts, cut, last, H, norm, M=None):
    """Head h predicts tilt alpha x recorded + offs[h] (alpha = the origin row's marker for a block model, sd.alpha for
    H24); other dims as recorded. u = sd.u x (1 + 0.1 h), halved on every step fed by the model's own state."""
    assert H == 32 and M is None and (cut, last) in ((0, 16), (0, 32), (16, 16))
    rec = np.stack([eps[i].S[j:j + last] for i, j in starts]).astype(np.float64)
    a = np.array([eps[i].S[j - 1, MARK] if sd.alpha is None else sd.alpha for i, j in starts])
    X = np.repeat(rec[:, None], E, 1).astype(np.float32)
    rt = base.tilt_deg(rec[..., 6:9])[:, None]
    pt = a[:, None, None] * rt + sd.offs[None, :, None]
    X[..., 6:9] = base.grav(pt)
    X[..., 3] += 0.01 * (pt - rt)                                   # roll-rate error follows the tilt error
    m = np.arange(last)
    U = sd.u * (1 + 0.1 * np.arange(E))[None, :, None] * np.where((m >= 1) & (m > cut), 0.5, 1.0)[None, None, :]
    U = np.broadcast_to(U, (len(starts), E, last)).copy()
    return X, np.zeros((len(starts), E, last, 6)), U, np.full((len(starts), E, last), sd.p)


def episodes_of(tr, norm, probe):
    """T32's reduced episodes_of (with .feat), plus the normalized recorded actions as go2_g0_replay.Episode keeps them."""
    eps, has = rg.episodes_of(tr, norm, probe)
    for ep in eps:
        n, s = map(int, ep.cluster.rsplit("/", 2)[1:])
        ep.A = ((tr["action"][s:s + ep.L, n] - norm["action_mean"]) / norm["action_std"]).astype(np.float32)
    return eps, has


LIB = type(rg.LIB)(q=rg.LIB.q, gc=type(rg.LIB)(episodes_of=episodes_of), rp=rg.LIB.rp)


@pytest.fixture
def fakes(monkeypatch):
    real = opt.load_t31

    def load(p):
        m = real(p)
        m.roll = fake_roll
        return m
    monkeypatch.setattr(opt, "load_t31", load)
    monkeypatch.setattr(opt, "lib", lambda code: LIB)
    monkeypatch.setattr(t, "NORM_PREFIX", "")                    # the synthetic normalizer is not the registered one
    t.load_opt(T32_DIR)


# ----------------------------------------------------------------------------- synthetic recordings

def trace(path, n_env, friction, mark, seed, change=True):
    """Per env: two 120-row time-outs (tilt ~3 deg, a command change at row 60 of the first), one 96-row fall (tilt
    0 -> 60 deg), then an unfinished 20-row tail. Base velocity 0.5, roll rate 0.2 rad/s, actions = small noise."""
    rng = np.random.default_rng(seed)
    T = 120 + 120 + 96 + 20
    ns = np.zeros((T, n_env, 45), np.float32)
    done, term, tout = (np.zeros((T, n_env), bool) for _ in range(3))
    tl = np.r_[np.full(240, 3.0) + rng.normal(0, 0.3, 240), np.linspace(0, 60, 96), np.zeros(20)]
    ns[..., 6:9] = base.grav(np.repeat(tl[:, None], n_env, 1))
    ns[..., 0], ns[..., 3], ns[..., MARK] = 0.5, 0.2, mark
    for e, kind in ((119, "t"), (239, "t"), (335, "f")):
        done[e], (term if kind == "f" else tout)[e] = True, True
    cmd = np.tile(np.array([1.0, 0.0, 0.0], np.float32), (T, n_env, 1))
    if change:
        cmd[60:120, :, 2] = 0.5
    act = rng.normal(0, 0.1 * (2 - mark), (T, n_env, 12)).astype(np.float32)
    d = dict(state=ns, next_state=ns, action=act, done=done, terminated=term, time_out=tout, command=cmd,
             termination_observation=term[..., None].astype(np.float32))
    meta = dict(step_dt=0.02, friction_shift=None if friction == 1.0 else dict(factor=friction, verified=True), checkpoint="x.pt")
    np.savez_compressed(path, **d, metadata=json.dumps(meta))
    return path


def manifest(tmp, n_env=12):
    norm = tmp / "norm.npz"
    np.savez(norm, **NORM)
    h24 = base.model_file(tmp / "H24.json", 1.0)
    models = {b: base.model_file(tmp / f"M{b}.json", None, u=0.3 + 0.01 * b) for b in (1, 2, 3)}
    for p in (h24, *models.values()):
        os.utime(p, (1e9, 1e9))                                   # models older than every trace
    lanes, seed = [], 0
    for b in (1, 2, 3):
        for fr in (0.3, 1.0):
            for arm in ("ON", "OFF", "F"):
                seed += 1
                rec = trace(tmp / f"r_{b}_{arm}_{fr}.npz", n_env, fr, dict(ON=0.8, OFF=0.5, F=0.6)[arm] + 0.001 * seed, seed)
                lane = dict(name=f"{arm}_1,{b}@{fr}", block=b, arm=arm, friction=fr, recordings=[base.ref(rec)], model=base.ref(models[b]))
                if arm == "F":
                    lane["reference_model"] = base.ref(h24, name="H24")
                lanes.append(lane)
    return dict(norm=base.ref(norm), lanes=lanes)


def write(tmp, man, name="lanes.json"):
    p = tmp / name
    p.write_text(json.dumps(man))
    return p


def run_folder(tmp, text="{}"):
    d = tmp / "run" / "r1" / "prepare" / "r1M" / "data"
    d.mkdir(parents=True)
    (d / "prepare.json").write_text(text)
    return tmp / "run"


def argv(mp, out, *extra):
    return ["--manifest", str(mp), "--out", str(out), "--t32-dir", str(T32_DIR), "--t31", str(T32_DIR / "t31_rekap.py"), *extra]


# ----------------------------------------------------------------------------- statistics helpers

def test_bootstrap_draw_equals_t32_cluster_boot(fakes):
    rng = np.random.default_rng(3)
    v, cl = rng.normal(size=200), np.array([f"e{i // 7}" for i in range(200)], dtype=object)
    mine = t.boot(v, cl, None, np.random.default_rng(0))[0]["bias"]
    assert np.allclose(mine, opt.cluster_boot(v, cl, np.random.default_rng(0)), atol=1e-12)


def test_weighted_statistics():
    v = np.array([-1.0, 2.0, -3.0, 4.0, 12.0, -6.0])
    p = t.point(v)
    assert p["bias"] == pytest.approx(8 / 6) and p["mae"] == pytest.approx(28 / 6)
    assert p["rmse"] == pytest.approx(np.sqrt((v ** 2).mean())) and p["p95"] == 12.0
    assert p["ext5"] == pytest.approx(2 / 6) and p["ext10"] == pytest.approx(1 / 6)
    w = np.array([1, 1, 1, 1, 0, 1.0])                            # weight 0 removes the 12
    q = t.point(v, w)
    assert q["p95"] == 6.0 and q["mae"] == pytest.approx(16 / 5) and q["ext10"] == 0.0


def test_strata_and_rows():
    assert list(t.stratum(np.array([0, 5, 10, 25.0]), np.array([0, 0.5, 1.6, 0]), np.array([0, 0.1, 0.6, 0]),
                          np.array([0, 0.3, 0, 0]))) == [0, ((1 * 3 + 1) * 3 + 1) * 2 + 1, ((2 * 3 + 2) * 3 + 2) * 2, 3 * 18]
    ch = np.array([False, False, True, False, False, True, False])
    assert list(t.rows_since(ch)) == [np.inf, np.inf, 0, 1, 2, 0, 1]
    ep = base.Ep(np.zeros((5, 45), np.float32), "time_out", "c")
    ep.S[:, 6:9] = base.grav(np.zeros(5))
    ep.A = np.array([[0.0] * 12, [3.0] + [0] * 11, [3.0] + [0] * 11, [0.0] * 12, [0.0] * 12], np.float32)
    ep.feat = np.array([[1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0.5, 0], [1, 0, 0.5, 0], [0, 0, 0, 0]], np.float64)
    r = t.episode_rows(ep, NORM, base.tilt_deg)
    assert list(r["change"]) == [False, False, True, False, True] and np.isnan(r["dact"][0])
    assert list(r["dact"][1:]) == [3.0, 0.0, 3.0, 0.0] and r["cwz"][2] == 0.5


def lane_w(n_eps, per, tilts, err_per_deg, seed, u=None):
    """Synthetic lane windows: per window tilt0 from `tilts` (cycled per episode), error = err_per_deg x tilt0."""
    rng = np.random.default_rng(seed)
    n = n_eps * per
    tilt0 = np.array([tilts[(i // per) % len(tilts)] for i in range(n)], np.float64)
    e = np.repeat((err_per_deg * tilt0 + rng.normal(0, 0.1, n))[:, None, None], E, 1).repeat(len(t.HS), 2).astype(np.float32)
    z = np.zeros(n)
    w = dict(cluster=np.array([f"s{seed}/{i // per}" for i in range(n)], dtype=object), tilt0=tilt0, w0=z, wxy0=z, v0=z,
             cxy=np.ones(n), cwz=z, dtilt4=z, kin16=tilt0, since=np.full(n, 50.0), chg_fwd=z, steady=np.ones(n, bool),
             walking=np.ones(n, bool), fall_approach=np.zeros(n, bool))
    w["stratum"] = t.stratum(tilt0, z, w["cxy"], z)
    uu = np.full((n, E, len(t.HS)), 0.3) if u is None else u
    w["M"] = dict(e=e, ori=np.abs(e), ang=np.abs(e), lin=np.abs(e), u=uu, s=np.abs(e[:, 0]), u1=uu[:, :, 0].mean(1),
                  u16m=uu[:, :, 2].mean(1))
    return w


def test_standardization_separates_occupancy(fakes):
    """Same error per degree, OFF spends more episodes tilted: the raw MAE gap is occupancy; standardized ~ 0."""
    off = lane_w(40, 6, [2.0, 2.0, 8.0, 8.0], 0.5, 1)               # half the episodes at 8 deg
    on = lane_w(40, 6, [2.0, 2.0, 2.0, 8.0], 0.5, 2)                # a quarter
    m1, m2 = np.ones(240, bool), np.ones(240, bool)
    wo, wn, info = t.strata_weights(off, on, m1, m2)
    assert info["n_supported"] == 2 and info["adequate"] and info["coverage_on"] == 1.0
    std = t.two_sample(off, on, "M", wo > 0, wn > 0, wo, wn)
    raw = t.point(t.werr(off, "M"))["mae"] - t.point(t.werr(on, "M"))["mae"]
    assert raw > 0.5 and abs(std["mae"]["D"]) < 0.05 and std["mae"]["ci"][0] < 0 < std["mae"]["ci"][1]
    on2 = lane_w(40, 6, [2.0, 2.0, 2.0, 25.0], 0.5, 3)              # ON's tilted stratum differs: no shared support there
    wo, wn, info = t.strata_weights(off, on2, m1, m2)
    assert info["n_supported"] == 1 and info["coverage_off"] == pytest.approx(0.5) and not info["adequate"]
    assert (wo[off["tilt0"] == 8.0] == 0).all()


def test_confidently_wrong_and_ranking(fakes):
    n_eps, per = 60, 5
    ws = []
    for s in range(3):
        w = lane_w(n_eps, per, [2.0, 3.0, 4.0], 0.5, 10 + s)
        rng = np.random.default_rng(s)
        big = rng.random(n_eps * per) < 0.15                       # large errors, not explained by the state
        w["M"]["e"][big] += 20.0
        u = np.full((n_eps * per, E, len(t.HS)), 0.3) + rng.normal(0, 0.01, (n_eps * per, E, len(t.HS)))
        u[big] += 0.5                                              # disagreement flags them
        w["M"]["u"], w["M"]["u16m"], w["M"]["u1"] = u, u[:, :, 2].mean(1), np.full(n_eps * per, 0.3)
        ws.append(w)
    cw = t.cw_block(ws)
    assert cw["tilt"]["cw_share"] < 0.05 and cw["tilt"]["auroc_u"] > 0.95 and len(cw["tilt"]["per_copy"]) == E
    rk = t.ranking_block(ws)["tilt"]
    assert rk["delta"]["B_u16m"]["d"] > 0.2 and rk["delta"]["B_u16m"]["ci"][0] > 0
    assert abs(rk["delta"]["B_u1"]["d"]) < 0.05 and rk["n_pos"] > 0
    assert t.ranking_block(ws)["fall_approach"]["insufficient"] == "insufficient evidence"
    for w in ws:                                                   # now u is unrelated to the errors: confidently wrong
        w["M"]["u"] = np.random.default_rng(5).normal(0.3, 0.01, w["M"]["u"].shape)
        w["M"]["u16m"] = w["M"]["u"][:, :, 2].mean(1)
    cw = t.cw_block(ws)
    assert 0.35 < cw["tilt"]["cw_share"] < 0.65
    assert abs(t.ranking_block(ws)["tilt"]["delta"]["B_u16m"]["d"]) < 0.05


def test_prereg_pin_is_a_sha256():
    assert len(t.PREREG_SHA) == 64 and int(t.PREREG_SHA, 16) >= 0


def test_confidently_wrong_ignores_lane_composition(fakes):
    """OFF-like lane: high u and large errors everywhere; ON-like lane: low u, small errors. Within each lane u is noise,
    so the share must stay near 0.5 (a pooled threshold would give ~0, all high errors sitting at high u)."""
    ws = []
    for i, (u0, err) in enumerate(((0.3, 2.0), (0.15, 0.5), (0.3, 2.0))):
        w = lane_w(60, 5, [2.0, 3.0, 4.0], err, 20 + i)
        w["M"]["e"] += np.random.default_rng(i).normal(0, 1.0, w["M"]["e"].shape).astype(np.float32)
        w["M"]["u"] = np.random.default_rng(10 + i).normal(u0, 0.01, w["M"]["u"].shape)
        ws.append(w)
    assert 0.35 < t.cw_block(ws)["tilt"]["cw_share"] < 0.65


def test_oof_folds_are_by_episode():
    cl = np.array([f"e{i // 4}" for i in range(400)], dtype=object)
    f = t.folds_of(cl)
    assert set(f) == set(range(t.NFOLD)) and all(len(set(f[cl == c])) == 1 for c in set(cl))


# ----------------------------------------------------------------------------- decision rules

def fake_blocks(**kw):
    """Three blocks per friction with every quantity decide() reads; kw overrides lists of 3 per-block values."""
    g = lambda k, d: kw.get(k, [d] * 3)
    B = {}
    for i in range(3):
        cil = lambda lo: [lo, lo + 1.0]
        B[str(i + 1)] = dict(
            errors=dict(M=dict(all=dict(mae=dict(D=g("rawM", 0.3)[i]), p95=dict(D=g("p95", 1.0)[i], ci=cil(g("p95_lo", 0.2)[i])),
                                        bias=dict(ci=cil(g("bias_lo", -0.5)[i])))),
                        H24=dict(all=dict(mae=dict(D=g("rawH", 0.2)[i])))),
            strata=dict(M=dict(all=dict(adequate=g("adequate", True)[i], standardized=dict(mae=dict(D=g("std", 0.1)[i])),
                                        raw=dict(mae=g("rawM", 0.3)[i])))),
            same_trajectory={a: dict(mae=dict(delta=g("ref", 0.5)[i], ci=cil(g("ref_lo", 0.1)[i]))) for a in opt.ARMS},
            confidently_wrong=dict(tilt=dict(cw_share=g("cw", 0.4)[i])),
            ranking=dict(tilt=dict(delta=dict(B_u16m=dict(d=g("dauc", 0.0)[i], ci=[g("dauc", 0.0)[i] - 0.01, g("dauc", 0.0)[i] + 0.01])))),
            occupancy=dict(dact=dict(D=g("dact", 0.1)[i])), n_fall_approach=g("nfa", 6)[i])
    lanes_res, lanes_by = {}, {}
    for b in (1, 2, 3):
        for a in opt.ARMS:
            for f in opt.FRICTIONS:
                lanes_by[b, a, f] = n = f"{a}{b}{f}"
                gm = kw.get("gm", 0.5)
                lanes_res[n] = dict(attenuation=dict(walking={"16": dict(gm_ratio=gm, ci=[gm - 0.05, gm + 0.05])}))
    return {str(f): B for f in opt.FRICTIONS}, lanes_res, lanes_by


OK_SEP = dict(ok=True)


@pytest.mark.parametrize("kw, want", [
    (dict(), dict(H1="supports", H2="supports", H3="supports", H4="supports", H5="supports", ranking="none",
                  attenuation_walking="generic", attenuation_fall_approach="insufficient evidence")),
    (dict(std=[0.28, 0.27, 0.1]), dict(H1="weakens")),                         # the gap persists in comparable states
    (dict(rawM=[-0.1, -0.2, 0.3]), dict(H1="weakens")),
    (dict(adequate=[True, False, False]), dict(H1="insufficient evidence")),
    (dict(std=[0.2, 0.2, 0.2]), dict(H1="insufficient evidence")),             # between 0.5x and 0.8x of raw
    (dict(p95=[-1.0, -1.0, 1.0], p95_lo=[-2.0, -2.0, 0.2]), dict(H2="weakens")),
    (dict(bias_lo=[0.1, 0.2, 0.3]), dict(H2="weakens")),                       # signed bias moved in every block
    (dict(p95_lo=[-0.5, -0.5, 0.2]), dict(H2="insufficient evidence")),
    (dict(ref=[-0.1, -0.1, 0.5]), dict(H3="weakens")),
    (dict(ref_lo=[-0.1, -0.1, 0.1]), dict(H3="insufficient evidence")),
    (dict(cw=[0.1, 0.12, 0.4]), dict(H4="weakens")),
    (dict(cw=[0.2, 0.3, 0.4]), dict(H4="insufficient evidence")),
    (dict(dact=[-0.1, -0.1, 0.1]), dict(H5="weakens")),
    (dict(rawH=[-0.1, -0.1, 0.1]), dict(H5="weakens")),                        # gap specific to the training model
    (dict(dauc=[0.05, 0.05, 0.0]), dict(H5="insufficient evidence", ranking="adds")),
    (dict(gm=1.0), dict(attenuation_walking="absent")),
    (dict(gm=0.9), dict(attenuation_walking="insufficient evidence")),
    (dict(nfa=[20, 25, 30]), dict(attenuation_fall_approach="see lanes")),
])
def test_decision_rules(kw, want):
    blocks, lanes_res, lanes_by = fake_blocks(**kw)
    d = t.decide(blocks, lanes_res, lanes_by, OK_SEP)
    for f in ("0.3", "1.0"):
        for k, v in want.items():
            assert d[f][k] == v, (k, d[f][k], v)
    assert t.decide(blocks, lanes_res, lanes_by, dict(ok=False))["1.0"]["H3"] == "insufficient evidence"


# ----------------------------------------------------------------------------- full run

def test_full_run_with_t32_cross_check(tmp_path, fakes, capsys, monkeypatch):
    mp = write(tmp_path, manifest(tmp_path))
    assert opt.main(["--manifest", str(mp), "--out", str(tmp_path / "t32"), "--t31", str(T32_DIR / "t31_rekap.py")]) == 0
    pre = tmp_path / "PREREG.md"
    pre.write_text("registered\n")
    monkeypatch.setattr(t, "PREREG_SHA", opt.sha(pre))
    rc = t.main(argv(mp, tmp_path / "o", "--run", str(run_folder(tmp_path)), "--t32-json", str(tmp_path / "t32" / "optimism.json"),
                     "--prereg", str(pre)))
    out = capsys.readouterr().out
    assert rc == 0, out
    j = json.loads((tmp_path / "o" / "t33.json").read_text())
    assert (tmp_path / "o" / "t33.txt").read_text() in out and "T33: OK" in out
    assert j["prereg_sha256"] == t.PREREG_SHA and j["fit_separation"]["ok"] and j["t32_cross_check"]["passed"]
    L = j["lanes"]["ON_1,1@0.3"]
    # per env: 2 time-outs x 5 windows (4 long) + 1 fall x 4 windows (3 long: j 32, 48, 64 of 96 rows) -> 12 envs
    assert L["n_windows"] == 12 * 14 and L["n_long"] == 12 * 11
    assert L["attenuation"]["walking"]["16"]["gm_ratio"] == pytest.approx(0.5)          # fake: own-state steps halve u
    assert L["attenuation"]["walking"]["4"]["log_u_ctx"] > L["attenuation"]["walking"]["4"]["log_u_imag"]
    assert L["occupancy"]["changes_per_1000s"] == pytest.approx(12 / (12 * 336 * 0.02) * 1000)   # one change per env
    assert L["errors"]["H24"]["all"]["16"]["mae"] < L["errors"]["M"]["all"]["16"]["mae"]    # H24 alpha 1: exact on average
    assert L["errors"]["M"]["fall_approach"]["16"]["insufficient"] == "insufficient support"
    b = j["blocks"]["1.0"]["1"]
    assert b["errors"]["M"]["all"]["mae"]["D"] > 0                                     # OFF alpha 0.5 vs ON 0.8
    assert b["occupancy"]["act"]["D"] > 0                                              # OFF actions noisier
    assert b["same_trajectory"]["ON"]["mae"]["delta"] < 0 and b["n_fall_approach"] == 3 * 12 * 2   # 2 per fall episode
    d = j["decisions"]["1.0"]
    assert d["H3"] == "weakens" and d["attenuation_walking"] == "generic"
    assert d["attenuation_fall_approach"] == "see lanes" and "auroc" in b["ranking"]["fall_approach"]   # 72 >= 20
    assert t.main(argv(mp, tmp_path / "o")) == 2                                      # never overwrites


def test_fit_separation_problems(tmp_path, fakes, capsys):
    man = manifest(tmp_path, n_env=12)
    mp = write(tmp_path, man)
    sha = man["lanes"][0]["recordings"][0]["sha256"]
    assert t.main(argv(mp, tmp_path / "o", "--run", str(run_folder(tmp_path, json.dumps({"src": sha}))))) == 1
    j = json.loads((tmp_path / "o" / "t33.json").read_text())
    assert any("names trace" in p for p in j["problems"]) and j["decisions"]["1.0"]["H3"] == "insufficient evidence"
    os.utime(man["lanes"][0]["model"]["path"], None)                                   # model now newer than the traces
    sep = t.fit_separation(str(tmp_path / "run"), opt.bind(man)[0], man["lanes"][2]["reference_model"])
    assert not sep["ok"] and any("is not newer" in p for p in sep["problems"])
    assert t.fit_separation(None, [], None) == dict(checked=False, ok=False, problems=["fit separation not verified (no --run)"])


def test_gates(tmp_path, fakes, monkeypatch, capsys):
    man = manifest(tmp_path)
    mp = write(tmp_path, man)
    assert opt.main(["--manifest", str(mp), "--out", str(tmp_path / "t32"), "--t31", str(T32_DIR / "t31_rekap.py")]) == 0
    j32 = json.loads((tmp_path / "t32" / "optimism.json").read_text())
    j32["lanes"]["OFF_1,2@1.0"]["stats"]["kinds"]["all"]["o16"] += 0.01
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(j32))
    assert t.main(argv(mp, tmp_path / "o1", "--t32-json", str(bad))) == 3 and not (tmp_path / "o1").exists()
    real = fake_roll

    def roll32(sd, eps, st, cut, last, H, norm, M=None):
        X, C, U, P = real(sd, eps, st, cut, last, H, norm)
        if last == 32:
            X[..., 9] += 1.0
        return X, C, U, P

    def rollctx(sd, eps, st, cut, last, H, norm, M=None):
        X, C, U, P = real(sd, eps, st, cut, last, H, norm)
        if cut == 16:
            U[:, :, 0] *= 2
        return X, C, U, P
    for i, fn in enumerate((roll32, rollctx)):
        monkeypatch.setattr(sys.modules[__name__], "fake_roll", fn)
        assert t.main(argv(mp, tmp_path / f"g{i}")) == 3 and not (tmp_path / f"g{i}").exists()
        assert "GATE" in capsys.readouterr().out


@pytest.mark.parametrize("case", ["norm_prefix", "lane_missing", "two_h24", "holdout_path", "prereg", "t32_dir", "t32_json", "out_exists"])
def test_refusals(tmp_path, fakes, monkeypatch, case, capsys):
    man = manifest(tmp_path, n_env=2)
    extra = []
    if case == "norm_prefix":
        monkeypatch.setattr(t, "NORM_PREFIX", "379d11fc16f5")
    elif case == "lane_missing":
        man["lanes"] = man["lanes"][1:]
    elif case == "two_h24":
        man["lanes"][-1]["reference_model"] = base.ref(base.model_file(tmp_path / "H24b.json", 1.0, u=0.5), name="H24")
    elif case == "holdout_path":
        p = Path(man["lanes"][0]["recordings"][0]["path"])
        q = p.with_name("anymal_" + p.name)
        p.rename(q)
        man["lanes"][0]["recordings"][0]["path"] = str(q)
    elif case == "prereg":
        (tmp_path / "PREREG.md").write_text("edited\n")
        extra = ["--prereg", str(tmp_path / "PREREG.md")]
    elif case == "t32_dir":
        (tmp_path / "x").mkdir()
        (tmp_path / "x" / "t32_optimism.py").write_text("# not the frozen file\n")
        extra = ["--t32-dir", str(tmp_path / "x")]
    elif case == "t32_json":
        (tmp_path / "other.json").write_text(json.dumps(dict(manifest_sha256="0" * 64)))
        extra = ["--t32-json", str(tmp_path / "other.json")]
    elif case == "out_exists":
        (tmp_path / "o").mkdir()
    mp = write(tmp_path, man)
    assert t.main(argv(mp, tmp_path / "o", *extra)) == 2                      # a repeated --t32-dir: the last wins
    assert "REFUSED" in capsys.readouterr().out
    assert case == "out_exists" or not (tmp_path / "o").exists()
