"""go2_first_step.py on made-up data, a model that is exactly right, synthetic run folders and (only where the files are) the numbers of
the first look: FIRST_LOOK = folder with h_output.txt and i_output.txt, FIRST_LOGS = the logs/p2 folder it read. For the lean: PILOT_LOOK = folder
with pilot6.txt, PILOT_RESTORE = the folder of the recordings of 7101 and 7102."""
import json
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_go2_signal_tests import ID, L, PerfectModel, fake_go2_wm, model, restore_go2_class, st, traces  # noqa: E402,F401
import go2_first_step as fs  # noqa: E402

LOOK, LOGS, LEAN, RESTORE = (os.environ.get(k) for k in ("FIRST_LOOK", "FIRST_LOGS", "PILOT_LOOK", "PILOT_RESTORE"))


def episode(tilts, kind, name="e"):
    """tilts: one value per row of S (reset state first); the rotation speed is the one that makes these tilts."""
    n, a = len(tilts), np.radians(tilts)
    S = np.random.default_rng(n).normal(0, 0.1, (n, 45)).astype(np.float32)
    S[:, 6:9] = np.column_stack([np.sin(a), 0 * a, -np.cos(a)])
    return SimpleNamespace(S=S, A=np.random.default_rng(1).normal(0, 0.1, (n, 12)).astype(np.float32), L=n - 1, kind=kind, cluster=name)


def test_windows_end_at_the_right_rows():
    f = np.r_[np.zeros(91), np.arange(1, 11) * 5.0]                             # row 100 is the fall row (50 deg), row 90 is 10 rows before it
    b = np.zeros(301)
    b[101:111] = [12, 22, 30, 38, 33, 25, 15, 5, 5, 5]                          # first row >= 20 deg: 102, top: 104
    w = fs.Windows()
    w.add([episode(f, "fall", "f"), episode(b, "time_out", "b"), episode(f[30:], "fall", "s"), episode(np.full(60, 20.0), "open", "o"), episode(np.zeros(301), "time_out", "w")])
    assert w.counts == dict(falls=2, short_falls=1, recoveries=1, walking=1)  # the wobble is too close to the middle of b
    last = lambda k: [round(float(fs.tilt(x[0][-1])), 3) for x in w.targets[k]]
    assert last("fall") == [0] and last("top") == [38] and last("from20") == [5] and last("after") == [0]
    assert np.array_equal(w.targets["from20"][0][0][-1], episode(b, "time_out").S[110]) and np.array_equal(w.targets["after"][0][1][-1], episode(b, "time_out").A[112])
    assert np.array_equal(w.targets["walking"][0][0][-1], episode(np.zeros(301), "time_out").S[151])
    # input rows 10..40 deg (the last input row is one before the end): 7 in each fall, 7 around the wobble (5 before it is calm again), 28 of the open episode
    assert [sum(x[2] == n for x in w.rows["all"]) for n in "fbso"] == [7, 7, 7, 28] and len(w.rows["recovery"]) == 5 and len(w.rows["walking"]) == 5
    assert all(10 <= fs.tilt(x[0][-2]) < 45 for x in w.rows["all"])
    d = w.pack()
    assert d["target", "fall"][0].shape == (1, 48, 45) and d["rows", "all"][1].shape == (49, 33, 12)


def test_episodes_have_the_reset_state_first_and_pair_state_and_action():
    from test_c0_battery import random_trace
    tr = random_trace()
    e = list(fs.episodes(tr, "r"))
    assert [(x.kind, x.L) for x in e] == [("fall", 70), ("open", 90), ("time_out", 100), ("open", 60), ("fall", 121), ("open", 39)]
    x = e[1]
    assert np.array_equal(x.S[0], tr["state"][70, 0]) and np.array_equal(x.S[1:], tr["next_state"][70:, 0]) and np.array_equal(x.A[1:], tr["action"][70:, 0])


class Turning(PerfectModel):
    """Right rotation speed; the shown tilt change is `share` of the real one (gravity turns about the pitch axis)."""

    def __init__(self, share):
        import torch
        super().__init__()

        def head(b, s):
            x = s[:, -1].clone()
            a = torch.atan2(x[:, 6], -x[:, 8]) + share * x[:, 4] * fs.DT
            x[:, 6], x[:, 7], x[:, 8] = torch.sin(a), 0, -torch.cos(a)
            return x, torch.full_like(x, 0.1)
        self.state_base, self.state_heads = (lambda s, a: s[:, -1]), [head] * 5


def turning(n=40):
    """n pieces of 48 rows, each with its own constant pitch speed."""
    g = np.random.default_rng(0)
    S, A = np.zeros((n, 48, 45), np.float32), g.normal(size=(n, 48, 12)).astype(np.float32)
    w = g.uniform(0.3, 1.5, n)
    a = np.radians(12) + w[:, None] * fs.DT * np.arange(48)
    S[..., 4], S[..., 6], S[..., 8] = w[:, None], np.sin(a), -np.cos(a)
    return S, A, np.array([f"e{i // 2}" for i in range(n)])


def test_known_shares_and_the_own_rotation():
    S, A, ep = turning()
    boot = fs.Boot(ep)
    assert fs.geometry(S, A, ep)[0] == pytest.approx(1, abs=0.01)               # the sign of the turn is the recordings' one
    r = fs.before_target(Turning(0.5), S, A, ep, ID, boot)                     # shows half of the turn
    for h in fs.STEPS:
        assert r["kept"][h][0] == pytest.approx(0.5, abs=0.01) and r["kept_own"][h][0] == pytest.approx(1, abs=0.01) and r["speed"][h][0] == pytest.approx(1)
        assert r["error"][h][0] < 0 and r["rmse"][h][0] >= -r["error"][h][0] and len(r["kept"][h]) == 2001
    f = fs.first_step(Turning(0.5), S, A, ep, ID, boot)
    assert f["tilt"][0] == pytest.approx(0.5, abs=0.01) and f["tilt_back"][0] == pytest.approx(2, abs=0.04)        # too weak: real on model above 1


def test_lean_is_split_by_the_input_row():
    S, A, ep = turning(60)
    a = np.radians(np.r_[np.full(20, 15.0), np.full(20, 25.0), np.full(20, 35.0)])[:, None] + (w := S[:, :1, 4] * np.tile([1, -1], 30)[:, None]) * fs.DT * (np.arange(48) - 46)
    S[..., 4], S[..., 6], S[..., 8] = w, np.sin(a), -np.cos(a)               # half of the pieces come back; input row at 15, 25 or 35 deg
    S[1, -1] = S[0, -1]                                                       # the target row tips although the input row comes back: must not change the group
    f = fs.first_step(Turning(0.5), S, A, ep, ID, fs.Boot(ep))
    miss = np.degrees(0.5 * w[:, 0] * fs.DT) - (fs.tilt(S[:, -1]) - fs.tilt(S[:, -2]))
    for i, lo in ((0, 10), (20, 20)):
        assert f["lean", lo, "tipping"][0] == pytest.approx(miss[i:i + 20:2].mean(), abs=1e-3) and miss[i:i + 20:2].mean() < 0
        assert f["lean rows", lo, "tipping"][0] == f["lean rows", lo, "coming back"][0] == 10
        assert f["lean", lo, "coming back"][0] == pytest.approx(miss[i + 1:i + 20:2].mean(), abs=1e-3)


def test_explained_share():
    g = np.random.default_rng(0)
    t = g.normal(size=(100, 2)) + [0, 5]                                      # another mean per column must not count as explained
    p, b = t + g.normal(0, 0.5, t.shape), fs.Boot(np.array([f"e{i // 4}" for i in range(100)]))
    assert b.explained(p, t)[0] == pytest.approx(1 - ((p - t) ** 2).sum() / ((t - t.mean(0)) ** 2).sum()) and b.explained(t.mean(0) + 0 * t, t)[0] == pytest.approx(0)


def test_slope_and_resamples_are_the_plain_ones():
    g = np.random.default_rng(0)
    t, ep = g.normal(size=(200, 2)), np.array([f"e{i // 7}" for i in range(200)])
    p = 0.7 * t + 0.1 + g.normal(0, 0.2, t.shape)
    b = fs.Boot(ep)
    s = b.slope(p, t)
    assert s[0] == pytest.approx(np.polyfit(t.ravel(), p.ravel(), 1)[0])
    ids = np.repeat(np.arange(b.D.shape[1]), b.D[3].astype(int))
    i = np.concatenate([np.flatnonzero(b.inv == k) for k in ids])
    assert s[4] == pytest.approx(np.polyfit(t[i].ravel(), p[i].ravel(), 1)[0])
    assert b.ratio(p[:, 0], 1.0)[4] == pytest.approx(p[i, 0].mean())


def test_the_model_pass_is_the_librarys(tmp_path):
    import torch
    sd = model(tmp_path)
    S, A, _ = turning(3)
    P = fs.roll(sd, S, A, 1, ID)
    sd.reset()
    want = L.rp.all_heads(sd, torch.from_numpy(S[:, 15:47]), torch.from_numpy(A[:, 16:48]))[0].detach().numpy().transpose(1, 0, 2)
    sd.reset()
    assert np.allclose(P, want, atol=1e-5)
    eps = [SimpleNamespace(S=s, A=a, feat=np.zeros((48, 4))) for s, a in zip(S, A)]
    assert np.allclose(fs.roll(sd, S, A, 8, ID), st.roll(sd, SimpleNamespace(gc=L.gc), None, eps, [(i, 40) for i in range(3)], 8)[0][:, :, -1], atol=1e-5)


def test_end_to_end(tmp_path, capsys, monkeypatch, traces):
    """main() with made-up recordings and random models; the binding itself is go2_fresh_data's and has its own tests."""
    import torch
    np.savez(tmp_path / "norm.npz", **ID)
    pol, models = "a" * 64, {}
    for i, n in enumerate(["H24", *fs.SIX["Old"], *fs.SIX["Mixed"]]):
        p = fake_go2_wm(tmp_path / f"{i}.pt", ID, seed=i)
        src = dict(s=dict(checkpoint_sha256=pol)) if n.startswith("Mixed") else {}
        models[n] = dict(path=str(p), sha256=st.sha(p), trained={"u" * 64: "o1"} if n.startswith("Mixed") else {}, stop_set_on="v" * 64 if n == "Old 1" else None, manifest=dict(sources=src))
    ck = torch.load(models["H24"]["path"], weights_only=False)
    ck["provenance"] = dict(args=dict(data="logs/p2/t16_1203/prepare/data/segments", warm_start=False, reference_wm=None))
    torch.save(ck, models["H24"]["path"])
    recs = []
    for i, w in enumerate(fs.WALKERS):
        p = traces(tmp_path / f"{w}.npz", i, friction=0.3 if i < 2 else None)
        h = "u" * 64 if w == "s2" else "v" * 64 if w == "UR6001" else st.sha(p)
        recs.append(dict(walker=w, name=f"{w} r", path=str(p), sha256=h, **fs.use(models, h, pol[:12])))
    real = json.loads(str(np.load(recs[0]["path"])["metadata"]))["checkpoint_sha256"]
    monkeypatch.setattr(fs, "WALKERS", {w: (real[:12], f) for w, (_, f) in fs.WALKERS.items()})
    monkeypatch.setattr(fs, "bind", lambda: (models, dict(t16_norm=(tmp_path / "norm.npz", "")), recs))
    rc = fs.main(["--out", str(tmp_path / "o")])
    t = capsys.readouterr().out
    assert rc == 0, t
    lines = (tmp_path / "o/first_step.txt").read_text().splitlines()
    assert len(lines) < 200 and max(map(len, lines)) < 190
    assert any(re.match(r"  s2     x0.30 s2 r u+: Mixed 1-6 \| none \| Mixed 1-6$", x) for x in lines) and any(": none | Old 1 | Mixed 1-6" in x for x in lines)
    j = json.loads((tmp_path / "o/first_step.json").read_text())
    r = j["results"]["START"]
    assert j["counts"]["START"] == dict(falls=3, short_falls=0, recoveries=1, walking=12) and len(r) == 15
    assert r["Old"]["target|fall|kept|8"][0] == pytest.approx(np.mean([r[n]["target|fall|kept|8"][0] for n in fs.SIX["Old"]]))
    assert fs.main(["--out", str(tmp_path / "o")]) == 2 and fs.main(["--out", str(tmp_path / "sealed_o")]) == 2
    monkeypatch.setattr(fs, "WALKERS", dict(fs.WALKERS, UR6003=("0" * 12, 1.0)))
    assert fs.main(["--out", str(tmp_path / "p")]) == 2 and not (tmp_path / "p").exists() and "not the policy of UR6003" in capsys.readouterr().out


def test_the_recordings_of_s2_and_ur_are_bound_by_hash(tmp_path, monkeypatch):
    run, files = tmp_path / "wt/x/logs/p2/run", {}
    run.mkdir(parents=True)
    for i, n in enumerate(("a", "b", "c", "d")):
        files[n] = run.parent / f"{n}.npz"
        files[n].write_bytes(bytes([i]))
    entry = lambda n: dict(path=f"logs/p2/{n}.npz", sha256=st.sha(files[n]))
    (run / "launch_manifest.json").write_text(json.dumps(dict(inputs=dict(probe_913=entry("a"), calibration_914=entry("b"), h24_model=dict(path="x", sha256="1")))))
    for k, v in dict(T23=str(run), UR=str(run.parent), UR_FILES=dict(UR6001=("c.npz", st.sha(files["c"])[:12]), UR6003=("d.npz", "0" * 12))).items():
        monkeypatch.setattr(fs, k, v)
    models = dict(H24=dict(trained={st.sha(files["a"]): "x"}, stop_set_on=None, manifest=dict(sources={})))
    monkeypatch.setattr(fs.fd, "bind", lambda: (models, dict(h24_model=("x", "1"))))
    monkeypatch.setattr(fs.fd, "recordings", lambda m: [dict(name="q", path="q", sha256="q", left_out=None), dict(name="r", path="r", sha256="r", left_out="training data")])
    with pytest.raises(st.Refuse, match="d.npz is not the recorded file"):
        fs.bind()
    fs.UR_FILES["UR6003"] = ("d.npz", st.sha(files["d"])[:12])
    recs = fs.bind()[2]
    assert [(r["walker"], r["trained"]) for r in recs] == [("START", []), ("s2", ["H24"]), ("s2", []), ("UR6001", []), ("UR6003", [])]


# ------------------------------------------------------------------ the first look

def segments(pattern):
    """Training segments as episodes: rows [state 45, action 12, contact 8, end 1], the reset row first."""
    for f in sorted(Path(LOGS).glob(f"t23_restored_1209_1136/prepare/r1/data/segments/{pattern}")):
        x = np.loadtxt(f, delimiter=",", dtype=np.float32)
        yield SimpleNamespace(S=x[:, :45], A=x[:, 45:57], L=len(x) - 1, kind="fall" if x[-1, 65] > 0.5 else "open", cluster=f.stem)


@pytest.mark.skipif(not (LOOK and LOGS), reason="FIRST_LOOK and FIRST_LOGS are not set")
def test_the_first_look_is_reproduced():
    logs, seen = Path(LOGS), []
    sd, _, norm, _ = L.rp.load_model(str(logs / "t16_horizon_1205_1533/h24/wm.pt"), str(logs / "t16_1203/prepare/data/go2_norm.npz"), "cpu")
    old = dict((x[:46].strip(), [float(v) for v in re.findall(r"(\d+\.\d\d) \[", x)]) for x in (Path(LOOK) / "i_output.txt").read_text().splitlines())
    npz = [e for d in ("a4_d1_probe3", "a4_d1_cal3") for e in fs.episodes(L.q.load(logs / d / "probe.npz")[0], d)]
    for name, eps in (("s2 x0.30, recordings 913/914 (not trained on)", npz), ("START x0.30 (not in H24)", segments("o1_env*"))):
        w = fs.Windows()
        w.add(eps)
        S, A, ep = w.pack()["rows", "all"]
        f = fs.first_step(sd, S, A, ep, norm, fs.Boot(ep))
        seen.append((name, [f["tilt"][0], fs.geometry(S, A, ep)[0], f["speed"][0]], old[name], len(S)))
    block, now = {}, None
    for x in (Path(LOOK) / "h_output.txt").read_text().splitlines():
        if not x.startswith(" "):
            now = x.split(" falls")[0]
        elif m := re.match(r"  target 10 rows before, own steps +(\d+): as is (\S+) .*rotation (\S+) \[.*real (\S+) \|", x):
            block[now, int(m[1])] = [float(m[k]) for k in (2, 3, 4)]
    for name, pattern in (("START x0.30 (unseen)", "o1_env*"), ("s2 final x0.30 (trained on)", "f030k6*")):
        w = fs.Windows()
        w.add(segments(pattern), min_fall=62)                                   # the look took falls with 63 rows and more
        S, A, ep = w.pack()["target", "fall"]
        r = fs.before_target(sd, S, A, ep, norm, fs.Boot(ep))
        seen += [(f"{name}, {h} own steps", [r[k][h][0] for k in ("kept", "kept_own", "speed")], block[name, h], len(S)) for h in fs.STEPS]
    for name, new, was, n in seen:
        print(f"{name:52s} n {n:4d}  now {' '.join(f'{v:.3f}' for v in new)}  look {was}")
    assert all(abs(a - b) < 0.0051 for _, new, was, _ in seen for a, b in zip(new, was, strict=True))


@pytest.mark.skipif(not (LEAN and LOGS and RESTORE), reason="PILOT_LOOK, FIRST_LOGS and PILOT_RESTORE are not set")
def test_the_lean_of_the_laptop_is_reproduced():
    logs, eps = Path(LOGS), {"START x0.30": lambda: segments("o1_env*")}
    rec = lambda paths: (e for p in paths for e in fs.episodes(L.q.load(p)[0], str(p)))
    eps.update({"s2 new x0.30": lambda: rec(logs / d / "probe.npz" for d in ("a4_d1_probe3", "a4_d1_cal3")), "7102 normal": lambda: rec(Path(RESTORE) / f"x1.0_{i}/trace.npz" for i in (1, 2, 3, 4)),
                "7101 x0.30": lambda: rec([Path(RESTORE) / "x0.30_1/trace.npz"])})
    was = {(m[1].strip(), int(m[2]), m[3]): (int(m[4]), float(m[5])) for x in (Path(LEAN) / "pilot6.txt").read_text().splitlines()
           if (m := re.match(r"(.{14}) (\d+)-\d+ (tipping|coming back) +n +(\d+) .*H24 (\S+) \|", x))}
    paths = {"H24": logs / "t16_horizon_1205_1533/h24/wm.pt", **{f"Mixed {b}": logs / (f"t28_retention_1215_1733/retrain/r{b}M" if b < 4 else f"t32_repeated_1218_1531/r1/retrain/r{b - 3}M") / "run/t19u_wm.pt" for b in range(1, 7)}}
    models = {m: L.rp.load_model(str(p), str(logs / "t16_1203/prepare/data/go2_norm.npz"), "cpu") for m, p in paths.items()}
    for w, get in eps.items():
        win = fs.Windows()
        win.add(get())
        n = len(win.rows["all"])
        S, A, ep = win.pack()["rows", "all"]
        boot, r = fs.Boot(ep), {}
        for m, (sd, _, norm, _) in models.items():
            r[m] = fs.first_step(sd, S, A, ep, norm, boot)
        for lo, hi, way in fs.LEAN:
            k = ("lean", lo, way)
            print(f"{w:13s} {lo}-{hi} {way:11s} pilot {was[w, lo, way][1]:+.2f}  tool " + " ".join(f"{m} {v[k][0]:+.3f}" for m, v in r.items()))
            assert n > fs.CAP or abs(r["H24"][k][0] - was[w, lo, way][1]) < 0.0051                 # above the cap the drawn rows differ
            assert abs(r["H24"][k][0] - was[w, lo, way][1]) < 0.06
        f = r["H24"]
        print(f"{w:13s} {n} rows; model on real / real on model / explained: " + "; ".join(f"{q} {f[q][0]:.2f} / {f[q + '_back'][0]:.2f} {np.round(fs.t33.ci(f[q + '_back'][1:]), 2)} / {f[q + '_explained'][0]:.2f}" for q in ("tilt", "speed")))
