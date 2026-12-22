"""T38 spawn mechanism on synthetic recordings (laptop: numpy + pytest, no torch). Needs the frozen T32 folder (env T32_DIR,
as the T33 tests). The library (go2_d2_qualify, go2_c0_check, go2_g0_replay), the world model, the recorded policies and the
T29 actors are numpy fakes with the same call signatures; t31_rekap.roll is replaced by a line-by-line transcription onto
the fake model (so the gates compare two independent loops). The fake model has memory (it counts the rows fed since its
last reset), so the startup context's memory handling is tested."""
import json, os, sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

T32_DIR = Path(os.environ.get("T32_DIR", "/workspace/approvals/t32_optimism"))
assert (T32_DIR / "t32_optimism.py").is_file(), f"set T32_DIR to the frozen t32_optimism folder (not found: {T32_DIR})"
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(T32_DIR)]
import go2_t38_spawn_mechanism as t  # noqa: E402

tc, t33 = t.tc, t.t33
E = 5
OFFS = np.array([-0.2, -0.1, 0.0, 0.1, 0.2])
NORM = dict(state_mean=np.zeros(45, np.float32), state_std=np.ones(45, np.float32),
            action_mean=np.zeros(12, np.float32), action_std=np.ones(12, np.float32))


def tilt_deg(g):                                                               # go2_d2_qualify.tilt_deg, verbatim
    g = np.asarray(g, np.float64)
    return np.degrees(np.arccos(np.clip(-g[..., 2] / np.maximum(np.linalg.norm(g, axis=-1), 1e-9), -1.0, 1.0)))


def grav(deg):
    r = np.radians(deg)
    return np.stack([np.sin(r), np.zeros_like(r), -np.cos(r)], -1)


# ----------------------------------------------------------------------------- fake library

class Ep:
    pass


def episodes_of(tr, norm, probe):                                              # go2_c0_check.episodes_of, reduced
    eps, (T, N) = [], tr["done"].shape
    for n in range(N):
        s = 0
        for e in np.flatnonzero(tr["done"][:, n]):
            ep = Ep()
            ep.kind = "fall" if tr["terminated"][e, n] and not tr["time_out"][e, n] else "time_out"
            ep.S = ((tr["next_state"][s:e + 1, n] - norm["state_mean"]) / norm["state_std"]).astype(np.float32)
            ep.A = ((tr["action"][s:e + 1, n] - norm["action_mean"]) / norm["action_std"]).astype(np.float32)
            ep.L, ep.env, ep.first, ep.cluster = e - s + 1, n, s, f"{probe}/{n}/{s}"
            raw = tr["next_state"][s:e + 1, n].astype(np.float64)
            ep.feat = np.column_stack([tr["command"][s:e + 1, n, :3], np.linalg.norm(raw[:, 0:2], axis=1)])
            po = tr.get("policy_observation")
            ep.obs = None if po is None else po[s:e + 1, n].astype(np.float32)
            eps.append(ep)
            s = e + 1
    return eps, True


def q_load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files if k != "metadata"}, json.loads(str(z["metadata"]))


class SD:
    def __init__(self, gain=0.5, u=0.3, mem=0.001):
        self.gain, self.u, self.mem, self.seen, self.state_heads = gain, u, mem, 0, [None] * E

    def reset(self):
        self.seen = 0


def load_model(path, norm_path, device):
    return SD(**json.loads(Path(path).read_text())), 32, NORM, 0.0


LIB = SimpleNamespace(q=SimpleNamespace(load=q_load, tilt_deg=tilt_deg), gc=SimpleNamespace(episodes_of=episodes_of),
                      rp=SimpleNamespace(load_model=load_model))


def fake_heads(sd):
    """Next tilt = last tilt + gain x a[0]; dim 1 = memory (mem x rows fed since reset); head offsets on dim 0 (scaled by
    1 + |a[0]|) give u; stop logit (tilt - 30) / 2."""
    def heads(xs, xa):
        sd.seen += xs.shape[1]
        last = np.asarray(xs[:, -1], np.float64)
        a0 = np.asarray(xa[:, -1, 0], np.float64)
        base = last.copy()
        tl = tilt_deg(last[:, 6:9]) + sd.gain * a0
        base[:, 6:9] = grav(tl)
        base[:, 1] = sd.mem * sd.seen
        means = np.repeat(base[None], E, 0)
        means[..., 0] += OFFS[:, None] * sd.u * (1 + np.abs(a0))[None]
        means = means.astype(np.float32)
        logits = np.repeat(((tl - 30.0) / 2.0)[None], E, 0)
        return means, means.std(0, ddof=1).sum(-1).astype(np.float64), logits
    return heads


def seq_roll(sd, eps, starts, cut, last, H, norm, M=None):
    """t31_rekap.roll transcribed line by line onto fake_heads."""
    assert M is None
    heads, n = fake_heads(sd), len(starts)
    rep = lambda a: np.repeat(a, E, axis=0)
    drive, cols = np.tile(np.arange(E), n), np.arange(n * E)
    xs = rep(np.stack([eps[i].S[j - H:j] for i, j in starts]))
    xa = rep(np.stack([eps[i].A[j - H + 1:j + 1] for i, j in starts]))
    X, U, P = np.empty((n, E, last, eps[0].S.shape[1]), np.float32), np.empty((n, E, last)), np.empty((n, E, last), np.float32)
    sd.reset()
    for m in range(last):
        means, u, lg = heads(xs, xa)
        pred = means[drive, cols]
        X[:, :, m], U[:, :, m] = pred.reshape(n, E, -1), u.reshape(n, E)
        if m + 1 < last:
            xs = rep(np.stack([eps[i].S[j + m:j + m + 1] for i, j in starts])) if m + 1 <= cut else pred[:, None]
            xa = rep(np.stack([eps[i].A[j + m + 1:j + m + 2] for i, j in starts]))
    sd.reset()
    return X, np.zeros((n, E, last, 6), np.float32), U, P


def fake_act(s, prev, cmd):
    return (0.5 * prev + 0.05 * s[:, 9:21] + 0.1 * cmd[:, :1]).astype(np.float32)


def fake_actor(path, clip, activation):
    """A T29 / START actor: a = obs[:, :12] + bias + early_gain x obs[:, 47] (obs 47 = 1 on steps 1..50 in the fakes)."""
    j = json.loads(Path(path).read_text())
    return lambda o: np.asarray(o, np.float64)[:, :12] + j["bias"] + j["early"] * np.asarray(o, np.float64)[:, 47:48]


@pytest.fixture
def fakes(monkeypatch):
    t.opt = t33.load_opt(T32_DIR)
    opt = t.opt
    real = opt.load_t31

    def load(p):
        m = real(p)
        m.roll = seq_roll
        return m
    monkeypatch.setattr(opt, "load_t31", load)
    monkeypatch.setattr(opt, "lib", lambda code: LIB)
    monkeypatch.setattr(t33, "NORM_PREFIX", "")
    monkeypatch.setattr(t, "make_heads", lambda sd, L: fake_heads(sd))
    monkeypatch.setattr(tc, "make_policy", lambda name, tr, meta, norm, has_cmd, act: (fake_act, dict(fake=True)))
    monkeypatch.setattr(t, "load_actor", fake_actor)


# ----------------------------------------------------------------------------- synthetic recordings

def trace(path, eps_per_env, friction=1.0, seed=0, meta_extra=None, start_step=None, obs=True, spawn_shift=0.0):
    """eps_per_env: per env a list of (L, kind). Tilt 2 deg on time-outs, 0 -> 60 deg on falls. Spawn state: random joint
    positions (dims 9..20), stale torque; previous action 0 at spawn. episode_step counts from 1 (start_step: env 0's first
    episode counts from that value instead, i.e. not a physical reset). Policy observation dim 47 = 1 on steps 1..50."""
    rng = np.random.default_rng(seed)
    N = len(eps_per_env)
    T = max(sum(L for L, _ in e) for e in eps_per_env) + 10
    ns, st = np.zeros((T, N, 45), np.float32), np.zeros((T, N, 45), np.float32)
    done, term, tout = (np.zeros((T, N), bool) for _ in range(3))
    step = np.zeros((T, N), np.int64)
    act, prev = rng.normal(0, 0.2, (T, N, 12)).astype(np.float32), np.zeros((T, N, 12), np.float32)
    po = rng.normal(0, 1, (T, N, 48)).astype(np.float32)
    ns[..., 6:9] = grav(np.full((T, N), 2.0))
    for n, eps in enumerate(eps_per_env):
        r = 0
        for k, (L, kind) in enumerate(eps):
            tl = np.linspace(0, 60, L) if kind == "fall" else np.full(L, 2.0) + rng.normal(0, 0.2, L)
            ns[r:r + L, n, 6:9] = grav(tl)
            ns[r:r + L, n, 9:21] = rng.normal(0, 0.1, (L, 12))
            spawn = np.zeros(45, np.float32)
            spawn[6:9] = grav(np.array(1.0))
            spawn[9:21] = rng.normal(spawn_shift, 0.1, 12)
            spawn[33:45] = 5.0                                               # stale torque of the previous episode
            st[r, n] = spawn
            st[r + 1:r + L, n] = ns[r:r + L - 1, n]
            prev[r + 1:r + L, n] = act[r:r + L - 1, n]
            s0 = start_step if (start_step is not None and n == 0 and k == 0) else 1
            step[r:r + L, n] = np.arange(s0, s0 + L)
            po[r:r + L, n, 47] = (np.arange(1, L + 1) <= 50).astype(np.float32)
            act[r:r + L, n] = po[r:r + L, n, :12]                           # START's actor: a = obs[:12]
            done[r + L - 1, n] = True
            (term if kind == "fall" else tout)[r + L - 1, n] = True
            r += L
    cmd = np.tile(np.array([1.0, 0.0, 0.0], np.float32), (T, N, 1))
    d = dict(state=st, next_state=ns, action=act, previous_action=prev, done=done, terminated=term, time_out=tout,
             command=cmd, episode_step=step, termination_observation=term[..., None].astype(np.float32))
    if obs:
        d["policy_observation"] = po
    meta = dict(step_dt=0.02, friction_shift=None if friction == 1.0 else dict(factor=friction, verified=True),
                checkpoint="x.pt", **(meta_extra or {}))
    np.savez_compressed(path, **d, metadata=json.dumps(meta))
    return path


def ref(p, **kw):
    return dict(path=str(p), sha256=t.sha(p), **kw)


def manifest(tmp, n_env=3):
    norm = tmp / "norm.npz"
    np.savez(norm, **NORM)
    (tmp / "H24.json").write_text(json.dumps(dict(gain=0.5, u=0.2)))
    for b in (1, 2, 3):
        (tmp / f"M{b}.json").write_text(json.dumps(dict(gain=0.5, u=0.3 + 0.01 * b)))
    lanes, seed = [], 0
    for b in (1, 2, 3):
        for fr in (0.3, 1.0):
            for arm in ("ON", "OFF", "F"):
                seed += 1
                eps = [[(120, "time_out"), (40, "fall") if arm == "OFF" else (130, "time_out"), (60, "time_out")]
                       for _ in range(n_env)]
                rec = trace(tmp / f"r_{b}_{arm}_{fr}.npz", eps, fr, seed)
                lane = dict(name=f"{arm}_1,{b}@{fr}", block=b, arm=arm, friction=fr, recordings=[ref(rec)],
                            model=ref(tmp / f"M{b}.json"))
                if arm == "F":
                    lane["reference_model"] = ref(tmp / "H24.json", name="H24")
                lanes.append(lane)
    p = tmp / "lanes.json"
    p.write_text(json.dumps(dict(norm=ref(norm), lanes=lanes)))
    return p


def bank_folder(tmp, n=60, seed=7):
    d = tmp / "t16" / "prepare" / "data"
    (d / "segments").mkdir(parents=True)
    rng = np.random.default_rng(seed)
    st = np.zeros((n, 45), np.float32)
    st[:, 6:9] = grav(np.ones(n))
    st[:, 9:21] = rng.normal(0, 0.1, (n, 12))
    np.savez(d / "reset_states.npz", state=st, previous_action=np.zeros((n, 12), np.float32), env=np.arange(n),
             row=np.zeros(n, int), source=np.zeros(n, np.int8))
    names = []
    for i in range(n):
        s1 = np.zeros(45)
        s1[6:9] = grav(np.array(1.5))
        s1[9:21] = rng.normal(0, 0.1, 12)
        rows = np.vstack([np.r_[st[i], np.zeros(12 + 9)], np.r_[s1, rng.normal(0, 1, 12), np.zeros(9)]])
        np.savetxt(d / "segments" / f"r0_env{i:03d}.csv", rows, delimiter=",", fmt="%.9g")
        names.append(f"r0_env{i:03d}")
    (d / "startup.json").write_text(json.dumps(dict(segments=names)))
    (d / "manifest.json").write_text(json.dumps(dict(startup_reset_share=0.25)))
    return d / "reset_states.npz"


def t28_t29(tmp, monkeypatch):
    start = tmp / "start_policy_4298.pt"
    start.write_text(json.dumps(dict(bias=0.0, early=0.0)))
    monkeypatch.setitem(t.PINS, "start", t.sha(start)[:12])
    t28 = tmp / "wt28" / "logs" / "p2" / "t28"
    for b in (1, 2, 3):
        (t28 / "record" / f"r{b}").mkdir(parents=True)
        trace(t28 / "record" / f"r{b}" / "nominal.npz", [[(120, "time_out"), (90, "time_out")] for _ in range(3)], 1.0, 100 + b,
              meta_extra=dict(checkpoint_sha256=t.sha(start), clip_actions=None))
    t29 = tmp / "wt29" / "logs" / "p2" / "t29"
    (t29 / "train").mkdir(parents=True)
    for k, (on, off) in enumerate(t.PAIRS):
        for tag, early in ((on, 0.0), (off, 0.3)):
            rel = Path("logs/p2/t29/runs") / tag / "policy_4597.pt"
            (tmp / "wt29" / rel).parent.mkdir(parents=True)
            (tmp / "wt29" / rel).write_text(json.dumps(dict(bias=0.01 * (k + 1), early=early)))
            (t29 / "train" / f"{tag}.json").write_text(json.dumps(dict(policy=str(rel), policy_sha256=t.sha(tmp / "wt29" / rel))))
    return start, t28, t29


def argv(mp, out, bank, *extra):
    return ["--manifest", str(mp), "--out", str(out), "--bank", str(bank), "--t32-dir", str(T32_DIR),
            "--t31", str(T32_DIR / "t31_rekap.py"), *extra]


# ----------------------------------------------------------------------------- units

def test_tab_segments_and_profiles():
    T = t.Tab()
    v = np.arange(1, 121, dtype=np.float64)                                   # value = step
    v[2] = np.nan
    T.add("x", v)
    T.add("x", np.arange(1, 31, dtype=np.float64))
    S, N = T.arrays("x")
    names = [s[0] for s in t.SEGS]
    assert N[0, names.index("1-5")] == 4 and N[0, names.index("early")] == 49 and N[0, names.index("later")] == 70
    assert N[1, names.index("later")] == 0 and S[1, names.index("6-25")] == sum(range(6, 26))
    p = T.profile("x")
    assert p[0] == 1.0 and p[2] == 3.0 and p[39] == 40.0 and len(p) == t.CL_STEPS     # step 3: only the second episode
    d = t.describe(T)["x"]
    assert d["mean"]["later"] == pytest.approx(np.mean(np.arange(51, 121))) and d["early_minus_later"]["d"] < 0
    T2 = t.Tab()
    T2.add("x", [5.0, 7.0], steps=[33, 41])
    assert T2.arrays("x")[1][0, names.index("26-50")] == 2 and T2.profile("x") is None


def test_falls_by_step_and_hazard():
    f = t.falls_by_step([10, 30, 45, 120, 600, 700], ["fall", "fall", "time_out", "fall", "fall", "time_out"])
    assert f["1-25"] == dict(falls=1, at_risk=6, hazard=1 / 6)
    assert f["26-50"]["falls"] == 1 and f["26-50"]["at_risk"] == 5
    assert f["101-500"]["falls"] == 1 and f[">500"] == dict(falls=1, at_risk=2, hazard=0.5) and f["total"]["falls"] == 4


def test_two_sample_and_describe_intervals():
    rng = np.random.default_rng(0)
    a, b = t.Tab(), t.Tab()
    for _ in range(40):
        a.add("m", rng.normal(1.0, 0.1, 100))
        b.add("m", rng.normal(0.0, 0.1, 100))
    d = t.two_sample(a, b, "m", "early")
    assert d["D"] == pytest.approx(1.0, abs=0.05) and d["ci"][0] > 0.9
    e = t.describe(a)["m"]["early_minus_later"]
    assert abs(e["d"]) < 0.02 and e["ci"][0] < e["d"] < e["ci"][1] and e["ci"][1] - e["ci"][0] < 0.03
    empty = t.Tab()
    empty.add("m", np.arange(5.0))
    assert t.two_sample(a, empty, "m", "early", m_on=np.zeros(1, bool))["D"] is None


def test_spearman_ties_and_coverage():
    assert t.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert t.spearman([1, 1, 2, 2], [1, 2, 3, 4]) == pytest.approx(np.corrcoef([0.5, 0.5, 2.5, 2.5], [0, 1, 2, 3])[0, 1])
    rng = np.random.default_rng(1)
    B = rng.normal(0, 1, (300, 4))
    names = ["a", "b", "c", "d"]
    inside = t.coverage(rng.normal(0, 1, (200, 4)), B, np.ones(4), names)
    assert inside["share_nn_above_bank_p99"] < 0.1 and inside["share_any_dim_outside"] < 0.05
    far = rng.normal(0, 1, (200, 4))
    far[:, 2] += 6.0
    out = t.coverage(far, B, np.ones(4), names)
    assert out["share_nn_above_bank_p99"] > 0.9 and out["dims_outside"]["c"] > 0.9 and list(out["top_smd"])[0] == "c"
    assert out["top_smd"]["c"] > 4
    Bc = B.copy()
    Bc[:, 1] = 0.3 + 1e-12 * rng.normal(size=len(B))                         # a constant bank dimension (float noise)
    Pc = rng.normal(0, 1, (50, 4))
    Pc[:, 1] = 0.5
    cc = t.coverage(Pc, Bc, np.ones(4), names)
    assert cc["top_smd"]["b"] == pytest.approx(0.2) and cc["dims_outside"]["b"] == 1.0   # in normalizer units, not 1e11


def test_spawn_episodes_reset_rule_and_torque(tmp_path, fakes):
    p = trace(tmp_path / "r.npz", [[(60, "time_out"), (50, "fall")], [(70, "time_out")]], start_step=7)
    tr, _ = q_load(p)
    eps, _ = episodes_of(tr, NORM, "x")
    kept, c = t.spawn_episodes(tr, eps, NORM)
    assert c == dict(finished=3, not_physical_reset=1, step_count_mismatch=0, kept=2)
    ep = kept[0]
    assert (ep.spawn_raw[t.TORQUE] == 0).all() and (tr["state"][ep.first, ep.env, t.TORQUE] == 5.0).all()
    assert np.array_equal(ep.R, ep.spawn_raw.astype(np.float32)) and (ep.P == 0).all()
    x = t.Ext(ep)
    assert x.L == ep.L + 1 and np.array_equal(x.S[0], ep.R) and np.array_equal(x.S[1:], ep.S) and np.array_equal(x.A[1:], ep.A)
    assert np.array_equal(x.feat[1], ep.feat[0]) and np.array_equal(x.feat[0], ep.feat[0])
    rows = t.phys_rows(ep, NORM, tilt_deg)
    assert rows["dact"][0] == pytest.approx(np.linalg.norm(ep.A[0])) and len(rows["tilt"]) == ep.L
    assert rows["dact"][5] == pytest.approx(np.linalg.norm(ep.A[5] - ep.A[4]), rel=1e-5)


# ----------------------------------------------------------------------------- model passes

def test_startup_pass_is_causal_and_memory_starts_at_the_spawn(tmp_path, fakes):
    p = trace(tmp_path / "r.npz", [[(80, "time_out")], [(60, "fall")]])
    tr, _ = q_load(p)
    eps, _ = t.spawn_episodes(tr, episodes_of(tr, NORM, "x")[0], NORM)
    sd = SD(gain=0.5, mem=0.001)
    heads = fake_heads(sd)
    k = 60
    X = [t.Ext(e, min(e.L, k)) for e in eps]
    Sx, Ax = t.stack([x.S for x in X], k + 1), t.stack([x.A for x in X], k + 1)
    M, U, G = t.tf_pass(sd, heads, Sx, Ax, 1, k)
    assert M.shape == (2, E, k, 45) and U.shape == (2, k) and G.shape == (2, E, k)
    assert np.allclose(M[:, 0, :, 1], 0.001 * np.arange(1, k + 1))               # memory = rows fed since the spawn
    exp = tilt_deg(eps[0].R[None, 6:9])[0] + 0.5 * eps[0].A[0, 0]                 # step 1: spawn state with a_1
    assert tilt_deg(M[0, 0, 0, 6:9].astype(np.float64)) == pytest.approx(exp, abs=1e-3)
    exp5 = tilt_deg(eps[0].S[3, 6:9].astype(np.float64)) + 0.5 * eps[0].A[4, 0]   # step 5: row 3 with a_5 -> row 4
    assert tilt_deg(M[0, 0, 4, 6:9].astype(np.float64)) == pytest.approx(exp5, abs=1e-3)
    Sx2 = Sx.copy()
    Sx2[:, 10:] = 9.0                                                         # rows from step 10 on: earlier steps unchanged
    M2 = t.tf_pass(sd, heads, Sx2, Ax, 1, k)[0]
    assert np.array_equal(M2[:, :, :9], M[:, :, :9]) and not np.array_equal(M2[:, :, 9:], M[:, :, 9:])
    met = t.errors(M, G, Sx[:, 1:k + 1], NORM, tilt_deg)
    assert set(met) == {"e", "ae", "ang", "nrmse", "p_stop"} and (met["ae"] >= np.abs(met["e"]) - 1e-9).all()


def test_model_tables_std32_rows_and_contexts(tmp_path, fakes):
    p = trace(tmp_path / "r.npz", [[(120, "time_out")], [(45, "fall")], [(20, "time_out")]])
    tr, _ = q_load(p)
    eps, _ = t.spawn_episodes(tr, episodes_of(tr, NORM, "x")[0], NORM)
    sd = SD()
    su, std, same, u_rows = t.model_tables(sd, fake_heads(sd), eps, NORM, tilt_deg, 2)
    names = [s[0] for s in t.SEGS]
    S, N = su.arrays("u")
    assert list(N[:, names.index("early")]) == [50, 45, 20] and N[0, names.index("later")] == 70
    _, Ns = std.arrays("u")
    assert Ns[0].sum() > 0 and Ns[2].sum() == 0                                # L = 20: no 32-row context
    assert Ns[0, names.index("1-5")] == 0 and Ns[0, names.index("26-50")] == 3     # steps 33, 41, 49
    assert Ns[1, names.index("26-50")] == 2                                    # L = 45: steps 33, 41
    _, Nm = same.arrays("u")
    assert np.array_equal(Nm, Ns)                                              # same rows in both contexts
    assert [len(u) for u in u_rows] == [120, 45, 20]
    Sm, _ = same.arrays("nrmse")
    Ss, _ = std.arrays("nrmse")
    assert not np.allclose(Sm[0], Ss[0])                                       # memory differs: 32 rows vs since spawn


def test_gates_pass_and_detect_a_shift(tmp_path, fakes, monkeypatch):
    p = trace(tmp_path / "r.npz", [[(80, "time_out")], [(60, "fall")]])
    tr, _ = q_load(p)
    eps, _ = t.spawn_episodes(tr, episodes_of(tr, NORM, "x")[0], NORM)
    t31 = SimpleNamespace(roll=seq_roll)
    sd = SD()
    assert t.gate_tf(t31, sd, fake_heads(sd), eps, NORM) and t.gate_closed(t31, sd, fake_heads(sd), eps, NORM)
    bad = SimpleNamespace(roll=lambda *a, **k: (lambda X, C, U, P: (X + 1e-3, C, U, P))(*seq_roll(*a, **k)))
    with pytest.raises(t.Gate, match="teacher-forced"):
        t.gate_tf(bad, sd, fake_heads(sd), eps, NORM)
    with pytest.raises(t.Gate, match="closed_roll"):
        t.gate_closed(bad, sd, fake_heads(sd), eps, NORM)


def test_closed_loop_reads_nothing_after_the_spawn(tmp_path, fakes):
    p = trace(tmp_path / "r.npz", [[(80, "time_out")], [(30, "fall")]])
    tr, _ = q_load(p)
    eps, _ = t.spawn_episodes(tr, episodes_of(tr, NORM, "x")[0], NORM)
    sd = SD()
    T, Tc = t.closed_tables(sd, fake_heads(sd), fake_act, eps, NORM, tilt_deg, 8)
    for e in eps:
        e.S[1:] = 30.0
        e.A[1:] = 9.0
        e.feat[1:] = 9.0
    T2, Tc2 = t.closed_tables(sd, fake_heads(sd), fake_act, eps, NORM, tilt_deg, 8)
    for m in ("imag_tilt", "u_cl", "p_stop_cl"):
        assert np.array_equal(T.arrays(m)[0], T2.arrays(m)[0])
    for m in ("stop50", "cum_stop50", "imag_max_tilt_ge20"):
        assert np.array_equal(Tc.arrays(m)[0], Tc2.arrays(m)[0])
    assert not np.array_equal(T.arrays("tilt_gap")[0], T2.arrays("tilt_gap")[0])     # the gap reads the physics rows
    S, N = Tc.arrays("phys_fall_le50")
    assert list(S[:, 0]) == [0.0, 1.0] and list(Tc.arrays("stop50")[1][:, 0]) == [E, E]
    names = [s[0] for s in t.CL_SEGS]
    assert T.arrays("tilt_gap")[1][1, names.index("early")] == 30 and T.arrays("imag_tilt")[1][1, names.index("early")] == 50


# ----------------------------------------------------------------------------- full run

def test_full_run(tmp_path, fakes, monkeypatch, capsys):
    mp = manifest(tmp_path)
    bank = bank_folder(tmp_path)
    start, t28, t29 = t28_t29(tmp_path, monkeypatch)
    (t29 / "report").mkdir()
    (t29 / "report" / "lanes.json").write_text(json.dumps(dict(startup_resets_sha256=t.sha(bank))))
    rc = t.main(argv(mp, tmp_path / "o", bank, "--t28", str(t28), "--t29", str(t29), "--start", str(start)))
    out = capsys.readouterr().out
    assert rc == 0, out
    assert out.startswith("T38: 18 lanes bound;") and "T38: OK" in out and "R4 (START's nominal observations" in out
    j = json.loads((tmp_path / "o" / "t38.json").read_text())
    assert j["gates"]["tf"] and j["gates"]["closed"] and j["label"].startswith("EXPLORATORY")
    assert j["bank"]["n"] == 60 and j["bank"]["q"] == 0.25 and j["bank"]["torque_block_zero"] and j["bank"]["in_t29_records"] is True
    off = j["lanes"]["OFF_1,1@1.0"]
    assert off["falls_by_step"]["26-50"]["falls"] == 3 and off["falls_by_step"]["1-25"]["falls"] == 0
    assert j["lanes"]["ON_1,1@1.0"]["falls_by_step"]["total"]["falls"] == 0
    assert set(off["model"]) == {"M", "H24"} and set(j["lanes"]["START@1.0"]["model"]) == {"H24"}
    assert off["closed_loop"]["M"]["per_copy"]["phys_fall_le50"]["mean"]["all"] == pytest.approx(3 / 9)
    assert len(off["phys"]["profile_1_50"]["tilt"]) == 50
    b = j["blocks"]["1.0"]["1"]
    assert b["phys"]["tilt"]["D"] > 0 and b["falls"]["26-50"] == dict(off=off["falls_by_step"]["26-50"],
                                                                        on=j["lanes"]["ON_1,1@1.0"]["falls_by_step"]["26-50"])
    assert {"spawn x1.0", "spawn x0.30", "spawn START", "step1 x1.0"} <= set(j["coverage"])
    assert j["coverage"]["spawn x1.0"]["share_nn_above_bank_p99"] < 0.5 and "tau_0" not in j["coverage"]["spawn x1.0"]["dims_outside"]
    R4 = j["replay"]
    assert R4["start_action_err"] == 0.0 and len(R4["pairs"]) == 6
    pr = R4["pairs"]["ON2901/OFF2901"]["stats"]
    assert pr["on_minus_off"]["mean"]["early"] > pr["on_minus_off"]["mean"]["later"]
    assert pr["on_minus_off"]["early_minus_later"]["ci"][0] > 0 and pr["off_minus_on_drift"]["mean"]["early"] > 0
    assert (tmp_path / "o" / "t38.txt").read_text() in out
    assert t.main(argv(mp, tmp_path / "o", bank)) == 2                         # never overwrites


def test_run_without_t28_and_infeasible_closed_loop(tmp_path, fakes, monkeypatch, capsys):
    mp = manifest(tmp_path)
    bank = bank_folder(tmp_path)

    def pol(name, tr, meta, norm, has_cmd, act):
        t.need(not name.startswith("OFF_1,2@1.0"), f"{name}: the recording lacks ['policy_observation']", tc.Infeasible)
        return fake_act, {}
    monkeypatch.setattr(tc, "make_policy", pol)
    assert t.main(argv(mp, tmp_path / "o", bank)) == 1
    j = json.loads((tmp_path / "o" / "t38.json").read_text())
    assert j["problems"] == ["closed loop infeasible: OFF_1,2@1.0/0: the recording lacks ['policy_observation']"]
    assert j["lanes"]["OFF_1,2@1.0"]["closed_loop"] == {} and "M" not in j["blocks"]["1.0"]["2"]["closed_loop"]
    assert "START@1.0" not in j["lanes"] and j["replay"]["infeasible"].startswith("not run")
    assert "infeasible" in capsys.readouterr().out


def test_refusals(tmp_path, fakes, monkeypatch, capsys):
    mp = manifest(tmp_path)
    bank = bank_folder(tmp_path)
    start, t28, t29 = t28_t29(tmp_path, monkeypatch)
    sealed = tmp_path / "sealed_bank.npz"
    sealed.write_bytes(bank.read_bytes())
    assert t.main(argv(mp, tmp_path / "o1", sealed)) == 2
    monkeypatch.setitem(t.PINS, "start", "0" * 12)                            # T28 recorder is not START
    assert t.main(argv(mp, tmp_path / "o2", bank, "--t28", str(t28))) == 2
    assert "not recorded by START" in capsys.readouterr().out
    man = json.loads(mp.read_text())
    tr, meta = q_load(man["lanes"][0]["recordings"][0]["path"])
    p = tmp_path / "nostep.npz"
    np.savez_compressed(p, **{k: v for k, v in tr.items() if k != "episode_step"}, metadata=json.dumps(meta))
    man["lanes"][0]["recordings"] = [ref(p)]
    mp2 = tmp_path / "lanes2.json"
    mp2.write_text(json.dumps(man))
    assert t.main(argv(mp2, tmp_path / "o3", bank)) == 2 and "lacks ['episode_step']" in capsys.readouterr().out
    assert not any((tmp_path / f"o{i}").exists() for i in (1, 2, 3))


def test_gate_failure_writes_nothing(tmp_path, fakes, monkeypatch, capsys):
    mp = manifest(tmp_path)
    bank = bank_folder(tmp_path)
    real = t.tf_pass

    def shifted(sd, heads, Sx, Ax, h0, steps):
        M, U, G = real(sd, heads, Sx, Ax, h0, steps)
        return (M + 1e-3, U, G) if h0 == t.H_CTX and steps == 16 else (M, U, G)
    monkeypatch.setattr(t, "tf_pass", shifted)
    assert t.main(argv(mp, tmp_path / "o", bank)) == 3 and not (tmp_path / "o").exists()
    assert "GATE" in capsys.readouterr().out
