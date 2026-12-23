"""A4 / A6 (go2_signal_tests.py) on made-up numbers, random weights and synthetic recordings. CPU.
The three end-to-end tests need the pinned approvals scripts and the repository root as current folder:
  SIGNAL_TOOLS=<folder with t23_replay.py t24_fall_replay.py t25_score.py t30_uncertainty_diag.py t31_rekap.py t32_optimism.py
  test_t24_fall_replay.py test_t30_uncertainty_diag.py> python -m pytest scripts/reinforcement_learning/model_based/analysis/tests/test_go2_signal_tests.py"""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

MB = Path(__file__).resolve().parents[2]
for p in (str(MB), str(MB / "analysis"), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)
import go2_signal_tests as st  # noqa: E402

pytest.importorskip("rsl_rl.modules")
import go2_c0_check as gc  # noqa: E402
import go2_d2_qualify as q  # noqa: E402
import go2_g0_replay as rp  # noqa: E402
from test_c0_battery import random_trace  # noqa: E402
from test_go2_c0_check import ID, ep, model  # noqa: E402
from test_go2_g0 import fake_go2_wm, restore_go2_class  # noqa: E402,F401

L = SimpleNamespace(q=q, gc=gc, rp=rp)
TOOLS = os.environ.get("SIGNAL_TOOLS")
e2e = pytest.mark.skipif(not TOOLS, reason="SIGNAL_TOOLS is not set")


# ------------------------------------------------------------------ statistics

def sets_table(n_sets, extra, seed=0):
    """A4 rows: tilt sees half of the falls; u sees the other half too when extra."""
    g = np.random.default_rng(seed)
    fall = np.tile(np.r_[True, np.zeros(5, bool)], n_sets)
    sid = np.repeat(np.arange(n_sets), 6)
    seen = fall & (sid % 2 == 0)
    v = lambda up: np.exp(0.2 * g.normal(size=len(fall)) + 3.0 * up)
    w = {c: v(seen) for c in ("tilt", "rotation", "joint_speed", "stop")}
    w.update(u=v(fall if extra else np.zeros(len(fall))), fall=fall, set=np.array([f"r{i % 3}/{i}" for i in sid], object),
             rec=np.array([f"r{i % 3}" for i in sid], object))
    w.update({c: w["u"] for c in ("u_first", "u_last")}, **{c: w["tilt"] for c in ("tilt_start", "tilt_end", "tilt_real_end")})
    return w


def test_a4_reading_finds_a_planted_signal_and_nothing_in_noise():
    r = st.score_a4({("nominal", "H24", 16): sets_table(60, True)})["nominal"]["H24"]["16"]
    m = r["detection"]["episodes"]["signals"]["u"]
    assert r["q1"] == "HIGHER" and r["q2"] == "FINDS MORE" and m["main"]["det_simple"] < 0.75 < m["main"]["det"]
    assert m["alone"]["of_these_found"] == m["alone"]["missed_by_simple"] > 10 and m["main"]["fa"] < 0.2
    r = st.score_a4({("nominal", "H24", 16): sets_table(60, False)})["nominal"]["H24"]["16"]
    assert r["q1"] == "NOT SHOWN" and r["q2"] != "FINDS MORE"
    r = st.score_a4({("nominal", "H24", 16): sets_table(12, True)})["nominal"]["H24"]["16"]
    assert r["q2"].startswith("TOO FEW (12")


def test_thresholds_and_label_limits_use_the_other_folds_only():
    g = np.random.default_rng(0)
    n = 400
    fold, y = np.arange(n) % 5, g.random(n) < 0.3
    cue, sig = g.random(n) + y, g.random(n) + 0.1
    seen = []

    def label(tr):
        seen.append(tr.copy())
        return y
    _, a, _ = st.crossfit(dict(c=cue), dict(s=sig), fold, label)
    sig2 = sig.copy()
    sig2[fold == 0] *= 100.0                                                  # changes only fold 0's own scores
    _, b, _ = st.crossfit(dict(c=cue), dict(s=sig2), fold, label)
    assert all(not tr[fold == f].any() and tr[fold != f].all() for f, tr in enumerate(seen[:5]))
    thr = st.t10.threshold(sig[(fold != 0) & ~y], st.FA)
    assert np.array_equal(a["s"][fold == 0], sig[fold == 0] > thr) and b["s"][fold == 0].all()


def test_set_ratio_and_equal_false_alarms():
    w = dict(set=np.array(["a/1"] * 3 + ["b/2"] * 3, object), fall=np.array([1, 0, 0, 1, 0, 0], bool))
    r = st.set_ratio(np.array([3.0, 1.0, 3.0, 1.5, 1.0, 1.0]), w)
    assert r["r"] == pytest.approx(1.5) and r["ci"] == pytest.approx([1.5, 1.5]) and st.higher(r).startswith("TOO FEW")
    ok = dict(n_pos_clusters=20, fa=0.12, fa_simple=0.10, gain=0.10, ci=[0.01, 0.2])
    assert st.finds_more(ok, 0.10) == "FINDS MORE" and st.finds_more(dict(ok, fa=0.13), 0.10) == "FALSE ALARMS NOT EQUAL"
    assert st.finds_more(dict(ok, ci=[-0.01, 0.2]), 0.10) == "NOT SHOWN"


def a6_tables(drop, everywhere=False, error=0.5):
    """100 episodes x 4 points per region; 'heads' marks the large errors, the cues are noise."""
    g = np.random.default_rng(1)
    d, w = [], []
    for grp, kind, n in (("x0.30", "walking", 400), ("nominal", "walking", 400), ("nominal", "t23_walking", 400)):
        big = g.random(n) < 0.12
        err = np.where(big, 10.0, 1.0) * np.exp(0.05 * g.normal(size=n))
        x = dict(kind=np.full(n, kind), group=np.full(n, grp, object), rec=np.array([f"{grp}{i // 4 % 3}" for i in range(n)], object),
                 cluster=np.array([f"{grp}{kind}{i // 4}" for i in range(n)], object))
        u = np.exp(0.1 * g.normal(size=n) + 2.0 * big)
        on = grp == "x0.30"
        t = {f"cue_{c}": g.random(n) + 0.1 for c in ("tilt", "command")}
        full = {}
        for m in ("H24", "refit 1", "refit 2", "refit 3"):
            after = m != "H24"
            t.update({f"{m}|tilt": err * (error if after and on else 1.0), f"{m}|vxy": np.ones(n),
                      **{f"{m}|{s}": u * (drop if after and (on or everywhere) else 1.0) for s in st.SIGNALS}})
            full.update({f"{m}|u50": u * (0.9 if after else 1.0), f"{m}|tilt50": err * (0.4 if after and on else 1.0)})
        d.append(dict(x, **t))
        w.append(dict(x, **full))
    return tuple({c: np.concatenate([y[c] for y in v]) for c in v[0]} for v in (d, w))


def ratio(a, b):                                                              # stands in for t30.ratio
    return dict(median=float(np.median(a / b)))


def test_a6_needs_both_the_errors_and_the_drop():
    t30 = SimpleNamespace(ratio=ratio)
    r = st.score_a6(*a6_tables(0.7), t30, 0.01)
    assert r["signals"]["heads"] == dict(finds={"x0.30": "FINDS MORE", "nominal": "FINDS MORE"}, drop="DROPS", verdict="PASS")
    assert r["improved"] == dict(horizon="error8", refits=["refit 1", "refit 2", "refit 3"]) and not r["t30"]["x0.30"]["refit 1"]["agrees"]
    assert st.score_a6(*a6_tables(0.95), t30, 0.01)["signals"]["heads"]["verdict"] == "NO PASS"        # T30: about -5 %
    assert st.score_a6(*a6_tables(0.7, True), t30, 0.01)["signals"]["sigma"]["drop"] == "DROPS EVERYWHERE"
    r = st.score_a6(*a6_tables(0.7, error=0.95), t30, None)
    assert r["improved"]["horizon"] == "error50" and set(r["signals"]) == {"heads", "distance", "sigma"}
    assert any("A6 heads" in x for x in st.text_a6(r, dict(scale=None)))


# ------------------------------------------------------------------ rolls

def test_closed_loop_from_a_young_robot_equals_the_library_and_reads_no_future(tmp_path):
    import torch
    sd = model(tmp_path)
    act = lambda s, prev, cmd: np.tanh(s[:, :12] + 0.5 * prev + cmd[:, :1]).astype(np.float32)
    eps = [ep(80, 1), ep(90, 2)]
    X, U, SG, LG = st.roll(sd, L, act, eps, [(0, 10), (1, 60)], 4)
    for n, (i, j) in enumerate([(0, 10), (1, 60)]):
        h = min(32, j)
        for k in range(5):
            ids = torch.full((1, 1, 1), k, dtype=torch.long)
            xs, xa = torch.from_numpy(eps[i].S[j - h:j][None]), torch.from_numpy(eps[i].A[j - h + 1:j + 1][None])
            sd.reset()
            for m in range(4):
                mean, al, epi, _, _, term = sd(xs, xa, ids)
                assert np.allclose(X[n, k, m], mean[0].detach(), atol=1e-5) and U[n, k, m] == pytest.approx(float(epi[0]), rel=1e-4)
                assert LG[n, k, m] == pytest.approx(float(term[0]), abs=1e-5) and SG[n, k, m] == pytest.approx(float(al[0]), rel=1e-4)
                a = act(mean.detach().numpy(), xa[:, -1].numpy(), eps[i].feat[j:j + 1, :3].astype(np.float32))
                xs, xa = mean.detach()[:, None], torch.from_numpy(a)[:, None]
    sd.reset()
    for e, j in ((eps[0], 10), (eps[1], 60)):
        e.S[j:], e.A[j + 1:], e.feat[j + 1:] = np.nan, np.nan, np.nan
    assert np.array_equal(st.roll(sd, L, act, eps, [(0, 10), (1, 60)], 4)[0], X)
    Y = st.noisy(sd, L, act, eps, [(1, 60)], 4, 0.0)                           # no noise: member m = the model on copy m
    assert np.allclose(Y[0], X[1, :, 3], atol=1e-5)


class PerfectModel:
    """Stands in for the world model: its one-step rule IS the rule that made the recording (normalized coordinates)."""
    M = np.linalg.qr(np.random.default_rng(3).normal(size=(45, 45)))[0].astype(np.float32) * 0.99
    B = np.random.default_rng(4).normal(0, 0.03, (12, 45)).astype(np.float32)

    def __init__(self):
        import torch
        self.state_base = lambda s, a: s[:, -1] @ torch.from_numpy(self.M) + a[:, -1] @ torch.from_numpy(self.B)
        self.auxiliary_base = self.state_base
        self.state_heads = [lambda b, s: (b, torch.full_like(b, 0.1))] * 5
        self.auxiliary_heads = [lambda b, s: (None, None, b[:, :1])] * 5

    def reset(self):
        pass


def test_a_perfect_model_repeats_the_recording_so_no_row_is_shifted(tmp_path):
    """Recording (own policy, command, normalizer) -> run_a4 and errors(): one wrong row, action or command shows as an error."""
    import torch
    from policy_loop import ObservationBuilder, Policy, save_actor
    g = np.random.default_rng(0)
    norm = dict(state_mean=g.normal(0, .1, 45), state_std=g.uniform(.5, 2, 45), action_mean=g.normal(0, .1, 12), action_std=g.uniform(.5, 2, 12))
    norm = {k: v.astype(np.float32) for k, v in norm.items()}
    pol, build, sd = Policy(save_actor(tmp_path / "actor.pt")), ObservationBuilder("go2_flat", norm), PerfectModel()
    T, N, falls = 150, 8, ((59, 0), (97, 1))
    tr = random_trace(T=T, N=N, falls=falls, timeouts=[(T - 1, n) for n in range(N)])
    tr["command"][:] = g.uniform(-1, 1, (1, N, 3))
    prev, step, tr["episode_step"] = np.zeros((N, 12), np.float32), np.zeros(N, int), np.zeros((T, N), int)
    tr["previous_action"], tr["policy_observation"] = np.zeros((T, N, 12), np.float32), np.zeros((T, N, 48), np.float32)
    nm = lambda x, k: ((x - norm[f"{k}_mean"]) / norm[f"{k}_std"]).astype(np.float32)
    for t in range(T):
        s, step = tr["state"][t], step + 1
        o = build(torch.from_numpy(nm(s, "state")), torch.from_numpy(nm(prev, "action")), torch.from_numpy(tr["command"][t]))
        tr["previous_action"][t], tr["policy_observation"][t], tr["action"][t], tr["episode_step"][t] = prev, o, pol(o), step
        tr["next_state"][t] = (nm(s, "state") @ sd.M + nm(tr["action"][t], "action") @ sd.B) * norm["state_std"] + norm["state_mean"]
        end = tr["done"][t]
        if t + 1 < T:
            tr["state"][t + 1] = np.where(end[:, None], tr["state"][t + 1], tr["next_state"][t])
        prev, step = np.where(end[:, None], 0, tr["action"][t]).astype(np.float32), np.where(end, 0, step)
    meta = dict(json.loads(str(tr["metadata"])), task="Go2", checkpoint=str(tmp_path / "actor.pt"), checkpoint_sha256=pol.sha256)
    np.savez(tmp_path / "rec.npz", **dict(tr, metadata=json.dumps(meta), contact=np.zeros((T, N, 8)),
                                          termination_observation=tr["terminated"][..., None].astype(np.float32)))
    r = st.Recording("r", tmp_path / "rec.npz", "nominal", norm, L)
    assert r.act is not None, r.why
    eps = r.eps
    rows, counts = st.run_a4([(r, dict(H24=sd))], L, None, norm, dict(gate=True), [])
    assert counts["r"]["16"]["falls"] == counts["r"]["16"]["used"] == 2 and counts["r"]["16"]["walkers"] == 7
    tilt = lambda ep, row: q.tilt_deg(st.raw(ep.S[row], norm)[6:9])
    for k in (8, 16, 24):
        w = rows["nominal", "H24", k]
        assert np.allclose(w["tilt_end"], w["tilt_real_end"], atol=0.02) and np.allclose(w["u"], 0, atol=1e-6)
        ends = sorted(tilt(e, e.L - 1) for e in eps if e.kind == "fall")
        assert sorted(w["tilt_real_end"][w["fall"]]) == pytest.approx(ends)                    # step k is the row of the fall
        assert sorted(w["tilt_start"][w["fall"]]) == pytest.approx(sorted(tilt(e, e.L - 1 - k) for e in eps if e.kind == "fall"))
        assert all(abs(tilt(e, e.L - 1) - tilt(e, e.L - 2)) > 1 for e in eps if e.kind == "fall")   # one row off would show
    starts = [(i, j) for i, e in enumerate(eps) for j in (12, 40) if e.L >= j + 8]
    for act in (None, r.act):
        e = st.errors(st.roll(sd, L, act, eps, starts, 8)[0], eps, starts, norm, q.tilt_deg, 8)
        assert e[0].max() < 0.02 and e[1].max() < 1e-3


def test_every_a6_signal_is_known_at_the_start_and_the_cues_are_t10s(tmp_path, monkeypatch):
    sd = model(tmp_path)
    act = lambda s, prev, cmd: np.tanh(s[:, :12] + 0.5 * prev + cmd[:, :1]).astype(np.float32)
    pools = dict(H24=np.random.default_rng(5).normal(size=(60, 57)).astype(np.float32))
    monkeypatch.setitem(st.A6, "origins", (0,))
    monkeypatch.setattr(st, "TILT_MAX", 181.0)
    monkeypatch.setattr(st, "pick_scale", lambda *a: (0.02, dict(healthy_error=1.0)))
    ends = [(0, 89), (1, 95)]                                                 # the windows start at rows 40 and 46

    def run(change):
        eps = [ep(90, 1), ep(130, 2, "time_out")]
        for (i, T), e in zip(ends, eps):
            j = T - 49
            if change:
                e.S[j:], e.A[j + 1:], e.feat[j + 1:] = e.S[j:] + 1, e.A[j + 1:] - 1, 9.0
        r = SimpleNamespace(name="r", group="x0.30", eps=eps, act=act, why=None, dt=0.02, ends=dict(fall=ends[:1], walking=ends[1:]))
        return st.run_a6([r], dict(H24=sd), SimpleNamespace(eps=eps, ends=dict(t23_walking=[])), pools, L, SimpleNamespace(W=50), None,
                         ID, dict(gate=True), [])[0], eps
    (a, eps), (b, _) = run(False), run(True)
    known = [c for c in a if c.startswith("cue_") or c.split("|")[-1] in st.SIGNALS]
    assert len(known) == 10 and all(np.array_equal(a[c], b[c]) for c in known)
    assert not np.allclose(a["H24|tilt"], b["H24|tilt"])                       # the error is what reads the future
    tr = dict(command=np.zeros((90, 1, 3)))                                    # T10's own table of the same episode
    tr["command"][:, 0] = eps[0].feat[:, :3]
    monkeypatch.setattr(st.sel, "load_trace", lambda p: tr)
    monkeypatch.setattr(rp, "Episode", lambda *a: eps[0])
    _, starts, d = st.t10.start_table([dict(path="x", env=0, first=0, last=89, kind="fall", step_dt=0.02)], ID, 40, st.t10.RULE)
    assert starts[0] == (0, 40)
    for mine, his in (("cue_cue_now", "cue_now"), ("cue_kinematic", "kin_cue"), ("cue_command", "cmd")):
        assert a[mine][0] == pytest.approx(d[his][0], rel=1e-6)


def test_walkers_have_the_same_age_and_are_used_once():
    eps = [ep(60, 1), ep(20, 2), ep(100, 3)] + [ep(130, s, "time_out") for s in range(4, 12)] + [ep(70, 20, "time_out")]
    for e in eps:
        e.fresh = True
    eps[2].fresh = False
    sets, c = st.match_sets(eps, 16)
    assert c == dict(falls=3, not_from_reset=1, too_early=1, too_few_walkers=0, used=1, walkers=8)
    assert sets[0][:2] == (0, 44) and sorted(sets[0][2]) == list(range(3, 11))   # the 70-row episode ends too soon after


def test_distance_and_the_nested_share_of_the_training_rows(tmp_path):
    g = np.random.default_rng(0)
    P, Q = g.normal(size=(50, 57)).astype(np.float32), g.normal(size=(3, 57)).astype(np.float32)
    want = np.sort(np.linalg.norm(Q[:, None] - P[None], axis=-1), 1)[:, :10].mean(1)
    assert np.allclose(st.near(Q, P), want, rtol=1e-4)
    names = [f"a_env{i:03d}_r00000" for i in range(40)]
    segments(tmp_path / "s", names)
    segments(tmp_path / "b", names + ["o1_env000_r00000"])
    small, big = st.pool_rows(tmp_path / "s", 0.5, ID), st.pool_rows(tmp_path / "b", 0.5, ID)
    assert 0 < len(small) < 40 * 4 and np.array_equal(big[:len(small)], small)
    d = np.loadtxt(tmp_path / "s" / f"{names[0]}.csv", delimiter=",", dtype=np.float32)
    assert np.allclose(st.pool_rows(tmp_path / "s", 1.0, ID)[0], np.r_[d[0, :45], d[1, 45:57]])


def test_sealed_paths_are_refused(tmp_path):
    for p in ("/x/anymal_h/rec.npz", "logs/p2/t15_cache/a.npz", "/d/Holdout/x.npz", "/d/sealed"):
        with pytest.raises(st.Refuse, match="refused"):
            st.allowed(p)
    (tmp_path / "t15_x").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "t15_x")
    with pytest.raises(st.Refuse):
        st.allowed(tmp_path / "link")


# ------------------------------------------------------------------ end to end, synthetic

def segments(d, names, rows=5):
    d.mkdir(parents=True, exist_ok=True)
    g = np.random.default_rng(len(names))
    for i, n in enumerate(names):
        np.savetxt(d / f"{n}.csv", np.random.default_rng(i).normal(size=(rows, 66)), delimiter=",", fmt="%.9g")
    (d / "manifest.csv").write_text("name,steps,rows,num_envs\n" + "".join(f"{n},{rows},{rows},1\n" for n in names))
    return d


@pytest.fixture
def traces(tmp_path, monkeypatch):
    """trace(path, seed, friction): 3 falls and 13 time-outs, near upright, actions from a small policy without noise."""
    from policy_loop import ObservationBuilder, Policy, consistent_policy_trace, save_actor
    pol = Policy(save_actor(tmp_path / "actor.pt"))

    def trace(path, seed, friction=None, bump=(150, 6)):
        N = 16
        tr = random_trace(T=330, N=N, falls=((200, 0), (240, 2), (150, 4)), timeouts=[(299, n) for n in range(N) if n not in (0, 2, 4)], seed=seed)
        s, nx, done = tr["state"], tr["next_state"], tr["done"]
        s[..., 6:9] = np.array([0, 0, -1], np.float32) + 0.02 * np.random.default_rng(seed).normal(size=s[..., 6:9].shape)
        if bump:
            s[bump[0] + 1, bump[1], 6:9] = [0.5, 0.0, -0.866]
        keep = ~done[:-1]
        nx[:-1][keep] = s[1:][keep]
        step = np.zeros((330, N), np.int64)
        for t in range(330):
            step[t] = 1 if t == 0 else np.where(done[t - 1], 1, step[t - 1] + 1)
        tr.update(contact=np.zeros((330, N, 8), np.float32), termination_observation=tr["terminated"][..., None].astype(np.float32), episode_step=step)
        meta = json.loads(str(tr["metadata"]))
        meta.update(task="Template-Isaac-Velocity-Flat-Unitree-Go2-Start-v0", checkpoint=str(tmp_path / "actor.pt"), checkpoint_sha256=pol.sha256,
                    **(dict(friction_shift=dict(factor=friction)) if friction else {}))
        tr = consistent_policy_trace(tr, pol, ObservationBuilder("go2_flat", ID), ID)
        np.savez(path, **dict(tr, metadata=np.array(json.dumps(meta))))
        return path
    if TOOLS:
        sys.path.insert(0, str(Path(TOOLS).resolve()))
        import test_t24_fall_replay as tt
        import test_t30_uncertainty_diag as t3
        monkeypatch.setattr(tt, "trace", trace)
        monkeypatch.setattr(t3, "trace", trace)
    return trace


@pytest.fixture
def folders(traces, request, tmp_path, monkeypatch):
    """The T23 run, T25 fits and T24 nominal folders of the approvals tests, with the training segments added."""
    import test_t24_fall_replay as tt
    import test_t30_uncertainty_diag as t3
    run = request.getfixturevalue("run")
    mp = tmp_path / "in" / "manifest.json"
    names = [f"a_env{i:03d}_r00000" for i in range(40)]
    seg = segments(tmp_path / "in" / "segments", names)
    tt.write(mp, dict(json.loads(mp.read_text()), outputs=dict(segments_manifest_sha256=st.sha(seg / "manifest.csv"))))
    man = json.loads((run / "launch_manifest.json").read_text())
    man["inputs"]["t16_prepare_manifest"]["sha256"] = st.sha(mp)
    tt.write(run / "launch_manifest.json", man)
    out = {}
    for r in (1, 2, 3):
        rel = f"prepare/r{r}/data/segments"
        out[f"{rel}/manifest.csv"] = st.sha(segments(run / rel, names + [f"o1_env{r:03d}_r00000"]) / "manifest.csv")
    tt.write(run / "status" / "prepare.json", dict(state="done", outputs=out))
    _, fits, nom, shas = t3.setup_run(run, tmp_path)
    real = st.load_t30

    def load(tools):
        m = real(tools)
        m.NOMINAL_SHA = shas
        return m
    monkeypatch.setattr(st, "load_t30", load)
    return run, ["--tools", TOOLS, "--run", str(run), "--fits", str(fits), "--nominal", str(nom)]


if TOOLS:
    sys.path.insert(0, str(Path(TOOLS).resolve()))
    from test_t24_fall_replay import run  # noqa: E402,F401


@e2e
def test_a4_from_the_t23_folders(folders, tmp_path, capsys):
    o = tmp_path / "o4"
    rc = st.main(["a4", *folders[1], "--out", str(o)])
    text = capsys.readouterr().out
    assert rc == 0, text
    j = json.loads((o / "a4.json").read_text())
    assert set(j["results"]) == {"nominal", "x0.30"} and set(j["results"]["nominal"]) == {"H24", "refit 1", "refit 2", "refit 3"}
    c = j["counts"]["UR6001_nominal"]["16"]
    assert c["falls"] == c["used"] == 3 and c["walkers"] == 13
    assert "A4 MAIN READING" in text and "TOO FEW" in j["results"]["nominal"]["H24"]["16"]["q2"]
    assert st.main(["a4", *folders[1], "--out", str(o)]) == 2                 # never writes into an old folder


@e2e
def test_a6_repeats_t30s_numbers(folders, tmp_path, capsys, monkeypatch):
    import torch
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)             # T30 asks for 8 threads; keep OMP_NUM_THREADS
    t30, real, got = st.load_t30(TOOLS), st.run_a6, []

    def once(*a):                                                             # the second main() reads the same tables again
        if got:
            a[-2]["gate"] = True
        else:
            got.append(real(*a))
        return got[0]
    monkeypatch.setattr(st, "run_a6", once)
    assert t30.main([*folders[1], "--out", str(tmp_path / "t30")]) == 0       # T30 itself on the same folders
    rat = json.loads((tmp_path / "t30" / "uncertainty.json").read_text())["ratios"]
    known = {g: tuple(rat[f"refit {r}"][g]["own"]["pooled"]["median"] for r in (1, 2, 3)) for g in ("x0.30", "nominal")}
    monkeypatch.setattr(st, "T30_KNOWN", known)
    monkeypatch.setattr(st, "T30_TOL", 1e-5)
    monkeypatch.setitem(st.t10.RULE, "cap", 1e9)                              # random weights: any noise size is allowed
    capsys.readouterr()
    o = tmp_path / "o6"
    rc = st.main(["a6", *folders[1], "--out", str(o)])
    text = capsys.readouterr().out
    assert rc == 0, text
    j = json.loads((o / "a6.json").read_text())
    assert set(j["results"]["signals"]) == set(st.SIGNALS) and "all 6 logged numbers agree" in text
    assert all(x["agrees"] for v in j["results"]["t30"].values() for x in v.values())
    monkeypatch.setattr(st, "T30_KNOWN", dict(known, nominal=(2.0, 2.0, 2.0)))
    assert st.main(["a6", *folders[1], "--out", str(tmp_path / "o7")]) == 1 and "does not repeat T30" in capsys.readouterr().out


@e2e
def test_a4_from_a_t32_manifest(traces, tmp_path, capsys, monkeypatch):
    f = lambda p: dict(path=str(p), sha256=st.sha(p))
    np.savez(tmp_path / "norm.npz", **ID)
    norm = f(tmp_path / "norm.npz")
    monkeypatch.setattr(st.t33, "NORM_PREFIX", norm["sha256"][:12])
    ref = dict(f(fake_go2_wm(tmp_path / "h24.pt", ID, seed=9)), name="H24")
    lanes = []
    for b in (1, 2, 3):
        m = f(fake_go2_wm(tmp_path / f"m{b}.pt", ID, seed=b))
        for arm in ("ON", "OFF", "F"):
            for fr in (1.0, 0.3):
                n = f"{arm}{b}x{fr}"
                rec = f(traces(tmp_path / f"{n}.npz", len(lanes), friction=fr))
                lanes.append(dict(name=n, block=b, arm=arm, friction=fr, model=m, recordings=[rec], reference_model=ref if arm == "F" else None))
    (tmp_path / "lanes.json").write_text(json.dumps(dict(norm=norm, lanes=lanes)))
    args = ["a4", "--tools", TOOLS, "--manifest", str(tmp_path / "lanes.json"), "--out"]
    rc = st.main([*args, str(tmp_path / "o32")])
    text = capsys.readouterr().out
    assert rc == 0, text
    j = json.loads((tmp_path / "o32" / "a4.json").read_text())
    x = j["results"]["nominal"]["own model"]["16"]
    assert x["falls"] == 27 and len(x["ratio"]["u"]["recordings"]) == 9 and "signals" in x["detection"]["episodes"]
    lanes[0]["recordings"][0]["sha256"] = "0" * 64
    (tmp_path / "lanes.json").write_text(json.dumps(dict(norm=norm, lanes=lanes)))
    assert st.main([*args, str(tmp_path / "o33")]) == 2 and not (tmp_path / "o33").exists()
