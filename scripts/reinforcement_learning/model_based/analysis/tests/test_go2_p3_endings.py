"""go2_p3_endings.py on made-up numbers, a linear stand-in model and synthetic recordings. CPU. SIGNAL_TOOLS as in test_go2_signal_tests.py."""
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_go2_signal_tests import ID, L, TOOLS, PerfectModel, e2e, folders, restore_go2_class, st, traces  # noqa: E402,F401
if TOOLS:
    from test_go2_signal_tests import run  # noqa: F401
import go2_p3_endings as p3  # noqa: E402


def path(L_, *tilted):
    t = np.zeros(L_)
    for a, b in tilted:
        t[a:b] = 25.0
    return t


def test_every_event_is_taken_with_its_own_ending():
    assert p3.events(path(300, (49, 50), (99, 100))) == []                     # 49 calm rows before each: no event
    assert p3.events(path(300, (50, 51))) == [(50, 51)]                        # exactly 50
    assert p3.events(path(400, (60, 70), (100, 110), (200, 210))) == [(60, 110), (200, 210)]   # the wobble at 100 belongs to the first
    assert p3.events(path(300, (60, 61), (111, 300))) == [(60, 61), (111, None)]               # 50 calm rows after the first
    assert p3.events(path(300, (60, 61), (110, 300))) == [(60, None)]                          # only 49


def episode(tilt, kind, seed=0, fresh=True):
    g, n = np.random.default_rng(seed), len(tilt)
    S = g.normal(0, 0.1, (n, 45)).astype(np.float32)
    a = np.radians(tilt)
    S[:, 6:9] = np.column_stack([np.sin(a), 0 * a, -np.cos(a)])
    return SimpleNamespace(S=S, A=g.normal(0, 0.1, (n, 12)).astype(np.float32), feat=g.normal(size=(n, 4)), L=n, kind=kind, cluster=f"r/{seed}", fresh=fresh)


def test_starts_labels_and_counts():
    eps = [episode(path(120, (100, 120)), "fall"), episode(path(400, (60, 70), (380, 400)), "fall", 1), episode(path(400, (60, 70)), "time_out", 2),
           episode(path(400, (380, 400)), "time_out", 3), episode(path(101, (100, 101)), "fall", 4), episode(path(30, (20, 30)), "fall", 5),
           episode(path(400, (60, 400)), "fall", 6), episode(path(300), "time_out", 7)]
    s, kind, c = p3.pick(eps, ID, L.q.tilt_deg)
    F, R, W = p3.FALL, p3.RECOVERY, p3.WALKING
    assert list(zip(s, kind)) == [((0, 101), F), ((1, 61), R), ((1, 381), F), ((2, 61), R), ((2, 200), W), ((3, 200), W), ((6, 61), F), ((7, 150), W)]
    assert c == dict(falls=5, falls_with_event=4, over_at_start=1, unresolved=1, used_falls=3, recoveries=2, walking=3)


class Tip(PerfectModel):
    """A model that is exactly right: the episodes below follow its rule. Its stop output fires above 60 degrees."""

    def __init__(self):
        import torch
        super().__init__()
        self.auxiliary_heads = [lambda b, s: (None, None, 0.5 + b[:, 8:9] / torch.linalg.norm(b[:, 6:9], dim=-1, keepdim=True))] * 5


def test_a_perfect_model_gives_the_recorded_ending_and_no_row_is_shifted():
    sd, act = Tip(), lambda s, prev, cmd: np.tanh(s[:, :12] + 0.5 * prev + cmd[:, :1]).astype(np.float32)
    c, s_ = np.cos(np.radians(3.0)), np.sin(np.radians(3.0))
    sd.M, sd.B = np.zeros((45, 45), np.float32), PerfectModel.B.copy()
    sd.M[6, 6], sd.M[8, 8], sd.M[6, 8], sd.M[8, 6] = c, c, s_, -s_              # row vector @ M: turns gravity by 3 deg per step
    sd.B[:, 6:9] = 0
    e = episode(np.zeros(118), "fall")
    e.feat[:] = e.feat[0]
    e.S[:100, 6:9] = [0, 0, -1]
    for t in range(1, e.L):
        now = act(e.S[t - 1:t], e.A[t - 1:t], e.feat[t:t + 1, :3].astype(np.float32))
        e.A[t] = now[0]
        nxt = e.S[t - 1] @ sd.M + e.A[t] @ sd.B
        if t < 98:
            nxt[6:9] = [0, 0, -1]
        e.S[t] = nxt
    tilt = L.q.tilt_deg(e.S[:, 6:9])
    assert tilt[97] == 0 and tilt[104] == pytest.approx(21, abs=0.01) and tilt[117] == pytest.approx(60, abs=0.01)
    r = SimpleNamespace(name="r", group="x0.30", eps=[e], act=act, dt=0.02, trained=p3.SIM)
    d, _ = p3.rows_of(r, dict(H24=sd), L, None, ID, dict(gate=True))
    assert d["left"].tolist() == [13] and d["tilt_start"][0] == pytest.approx(21, abs=0.01)
    assert d["cue_tilt_change"][0] == pytest.approx(12, abs=0.01)
    X = st.roll(sd, L, act, [e], [(0, 105)], 13)[0]
    assert np.allclose(X[0, 0], e.S[105:118], atol=1e-4)                        # step m of the model is row 104 + m of the recording
    X = st.roll(sd, L, None, p3.padded([e]), [(0, 105)], 50)[0]
    assert np.allclose(X[0, 0, :13], e.S[105:118], atol=1e-4)
    # up to the real fall the tilt is 60 deg, the stop needs more: "neither"; one step more and the model falls
    assert d["H24|recorded|fell"][0] == d["H24|same time|fell"][0] == 0 and d["H24|same time|up"][0] == 0 and d["H24|alone|fell"][0] == 1


def test_the_three_endings_of_a_copy():
    X = np.zeros((3, 2, 4, 45), np.float32)
    X[..., 8] = -1.0
    X[1, 0, 3, 6:9] = [1, 0, -1]                                                # event 1, copy 0: 45 deg at the last step
    LG = np.full((3, 2, 4), -1.0)
    LG[0, 1, 1], LG[2, :, 3] = 0.1, 0.1
    fell, up = p3.ends(X, LG, np.array([4, 4, 4]), ID, L.q.tilt_deg)
    assert fell.tolist() == [0.5, 0, 1] and up.tolist() == [0.5, 0.5, 0]
    fell, up = p3.ends(X, LG, np.array([1, 3, 3]), ID, L.q.tilt_deg)            # steps after the known ones are not read
    assert fell.tolist() == [0, 0, 0] and up.tolist() == [1, 1, 1]


def test_reading_of_goal_1():
    n = 60
    d = dict(kind=np.r_[np.ones(n, int), np.zeros(30, int)], slow=np.zeros(n + 30, bool), cluster=np.array([f"e{i}" for i in range(n + 30)], object),
             trained=np.array([p3.SIM] * 40 + [p3.MOD] * 20 + [p3.SIM] * 30, object))
    for a in ("alone", "same time", "recorded"):
        d[f"M|{a}|fell"], d[f"M|{a}|up"] = np.r_[np.zeros(40), np.ones(50)], np.r_[np.arange(40) % 4 > 0, np.zeros(50)].astype(float)
    r = p3.goal1(d, "M", "x0.30")
    x = r["groups"][f"falls, {p3.SIM}"]["alone"]
    assert r["reading"] == "BLIND" and x["n"] == 40 and x["up"]["p"] == 0.75 and x["neither"]["p"] == 0.25
    assert r["groups"][f"falls, {p3.MOD}"]["alone"]["fell"]["p"] == 1 and r["groups"]["recoveries"]["alone"]["fell"]["p"] == 1
    assert p3.goal1(d, "M", "nominal")["reading"] == "DESCRIPTION ONLY"
    o = lambda p, lo, e=30: dict(episodes=e, up=dict(p=p, ci=[lo, 0.9]))
    assert [p3.healing(o(*v)) for v in ((0.5, 0.26), (0.5, 0.25), (0.249, 0.1), (0.25, 0.1))] == ["BLIND", "NOT DECIDED", "HEALS LITTLE", "NOT DECIDED"]
    assert p3.healing(o(0.9, 0.8, 19)).startswith("NOT DECIDED (too few") and p3.healing(None).startswith("NOT DECIDED")
    d["slow"][:40] = True                                                       # slow falls leave the main table
    assert p3.goal1(d, "M", "x0.30")["reading"].startswith("NOT DECIDED (too few: 0") and p3.goal1(d, "M", "x0.30")["reading_with_slow"] == "BLIND"


def table(signal, motion, n=(160, 60, 100), seed=0, by_rec=False):
    g = np.random.default_rng(seed)
    kind = np.repeat([p3.FALL, p3.RECOVERY, p3.WALKING], n)
    fall, rec = kind == p3.FALL, g.integers(0, 3, len(kind))
    if by_rec:                                                                  # the recordings differ in falls and in the signal, nothing else
        rec = np.where(g.random(len(kind)) < 0.85, np.where(fall, 0, 1), np.where(fall, 1, 0))
    v = lambda up: g.normal(size=len(kind)) + up
    u = v(3.0 * (rec == 0)) if by_rec else v(signal * fall)
    d = dict(kind=kind, cluster=np.array([f"e{i}" for i in range(len(kind))], object), rec=np.array([f"r{i}" for i in rec], object))
    d.update({"M|u": np.exp(u), "cue_tilt": v(-motion * fall), "cue_command": v(0), "M|im_tilt": v(0.5 * motion * fall), "M|im_stop": v(0)})
    return d


def test_goal_2_gain_no_gain_and_not_decided():
    r = p3.goal2(table(3.0, 0.5), "M")
    assert r["alone"]["verdict"] == r["added"]["verdict"] == "gain" and r["alone"]["gain"] > 0.15 and r["alone"]["same_recording"] > 0.15
    assert r["found"]["alone"]["falls"] > 0.8 and r["found"]["alone"]["recoveries"] < 0.2 and r["found"]["alone"]["walking"] < 0.2
    r = p3.goal2(table(0.0, 3.0), "M")                                          # tilt separates, with the opposite sign
    assert r["auroc"]["motion"]["a"] > 0.95 and r["alone"]["verdict"] == r["added"]["verdict"] == "no gain" and abs(r["added"]["gain"]) < 0.02 and r["added"]["ci"][0] < r["added"]["ci"][1]
    assert p3.goal2(table(1.0, 1.0, (60, 25, 0)), "M")["alone"]["verdict"] == "not decided"
    assert p3.goal2(table(3.0, 0.5, (60, 19, 10)), "M")["alone"]["verdict"].startswith("not decided (too few: 19")
    assert "insufficient" in p3.goal2(table(3.0, 0.5, (60, 0, 10)), "M") and p3.goal2(dict(), "M")["insufficient"]
    assert [p3.verdict(c, 30) for c in ((0.01, 0.04), (0.01, 0.05), (-0.1, 0.05), (-0.1, 0.04))] == ["no gain", "gain", "not decided", "no gain"]
    d = table(1.5, 1.5, (300, 120, 50))                                         # equally good and independent: together they are better
    r = p3.goal2(d, "M")
    assert r["added"]["verdict"] == "gain" and r["added"]["gain"] > 0.04 and r["alone"]["verdict"] != "gain"
    r = p3.goal2(table(0, 0, by_rec=True), "M")                                 # a signal that only knows the recording
    assert r["alone"]["gain"] > 0.2 and abs(r["alone"]["same_recording"]) < 0.15


def test_the_choice_of_motion_never_sees_the_scored_fold():
    d = table(0.0, 1.0)
    cues = {k: v for k, v in d.items() if k.startswith("cue_")}
    a, _ = p3.best_motion(cues, d["kind"], d["cluster"])
    te = st.t33.folds_of(d["cluster"]) == 0
    k2 = np.where(te & (d["kind"] != p3.WALKING), 1 - d["kind"], d["kind"])     # turn the labels of fold 0 round
    b, _ = p3.best_motion(cues, k2, d["cluster"])
    assert np.array_equal(a[te], b[te]) and not np.array_equal(a[~te], b[~te])
    walk = {k: np.where(d["kind"] == p3.WALKING, 99.0, v) for k, v in cues.items()}
    c, _ = p3.best_motion(walk, d["kind"], d["cluster"])
    assert np.array_equal(a[d["kind"] != p3.WALKING], c[d["kind"] != p3.WALKING])


def test_a_policy_needs_its_hash_and_a_missing_one_is_only_left_out_of_alone(tmp_path):
    f = tmp_path / "r.npz"
    for h, want in (("c9602925006d" + "0" * 52, ("H24A", p3.MOD, True, 0)), ("f" * 64, ("f" * 12, "unknown", True, 1)), (None, ("unknown", "unknown", False, 2))):
        np.savez(f, metadata=json.dumps(dict(checkpoint_sha256=h) if h else {}))
        r, problems = SimpleNamespace(name="r", act=print, why=None), []
        p3.label_walker(r, f, problems)
        assert (r.walker, r.trained, r.act is not None, len(problems)) == want
    a, b = dict(kind=np.ones(2, int), x=np.ones(2)), dict(kind=np.zeros(1, int), x=np.ones(1))
    a.update({"M|u": np.ones(2)})
    j = p3.join([b, a])
    assert np.isnan(j["M|u"][0]) and j["M|u"][1:].tolist() == [1, 1] and j["kind"].tolist() == [0, 1, 1]


# ------------------------------------------------------------------ end to end

@pytest.fixture
def tipping(monkeypatch):
    """The made-up falls tip in their last 12 rows (30 deg), so that they have an event."""
    import policy_loop
    real = policy_loop.consistent_policy_trace

    def tip(tr, *a):
        for t, n in np.argwhere(tr["terminated"]):
            tr["next_state"][t - 12:t + 1, n, 6:9] = tr["state"][t - 11:t + 1, n, 6:9] = [0.5, 0.0, -0.866]
        return real(tr, *a)
    monkeypatch.setattr(policy_loop, "consistent_policy_trace", tip)


@pytest.fixture
def t28(tipping, folders, tmp_path, monkeypatch):  # noqa: F811
    import test_t30_uncertainty_diag as t3
    from test_go2_g0 import fake_go2_wm
    man = json.loads((folders[0] / "launch_manifest.json").read_text())
    o = t3.t28_run(tmp_path, Path(man["inputs"]["h24_model"]["path"]), man["inputs"]["t16_norm"]["sha256"])
    outs = {}
    for r in (1, 2, 3):
        d = o / f"retrain/r{r}M/run"
        d.mkdir(parents=True)
        outs[f"retrain/r{r}M/run/t19u_wm.pt"] = st.sha(fake_go2_wm(d / "t19u_wm.pt", ID, seed=60 + r))
        (d / "option1.json").write_text(json.dumps(dict(wm_sha256=st.sha(o / f"refit/r{r}M/wm.pt"))))
    (o / "status" / "retrain.json").write_text(json.dumps(dict(state="done", outputs=outs)))
    monkeypatch.setattr(p3, "MIXED", {r: outs[f"retrain/r{r}M/run/t19u_wm.pt"][:12] for r in (1, 2, 3)})
    with np.load(folders[0] / "record/r1/probe.npz") as z:
        monkeypatch.setattr(p3, "WALKERS", {json.loads(str(z["metadata"]))["checkpoint_sha256"][:12]: ("actor", p3.SIM)})
    return o, [*folders[1], "--t28", str(o)]


@e2e
def test_end_to_end_on_the_t23_and_t28_folders(t28, tmp_path, capsys, monkeypatch):
    o, args = t28
    rc = p3.main([*args, "--out", str(tmp_path / "o")])
    text = capsys.readouterr().out
    assert rc == 0, text
    j = json.loads((tmp_path / "o" / "endings.json").read_text())
    assert set(j["models"]) == set(j["results"]["x0.30"]["goal1"]) == {"H24", "Mixed 1", "Mixed 2", "Mixed 3"} and len(j["counts"]) == 7
    c = j["counts"]["block 1 probe"]
    assert c["falls"] == c["used_falls"] == 3 and c["recoveries"] == 1 and c["walking"] == 12 and c["alone"]   # the bump is in the middle of one
    g = j["results"]["x0.30"]["goal1"]["H24"]["groups"][f"falls, {p3.SIM}"]
    assert g["alone"]["n"] == g["recorded"]["n"] == 15 and "says nothing about averaging" in text and "P3 GOAL 2 x0.30 H24 (main)" in text
    assert j["results"]["nominal"]["goal1"]["H24"]["reading"] == "DESCRIPTION ONLY"
    assert p3.main([*args, "--out", str(tmp_path / "o")]) == 2 and p3.main([*args, "--out", str(tmp_path / "sealed_x")]) == 2
    # one policy cannot be bound: its recording leaves the "alone" part and nothing else
    real = st.Recording

    class NoPolicy(real):
        def __init__(self, name, *a):
            super().__init__(name, *a)
            if name == "block 1 probe":
                self.act, self.why = None, "made up"
    monkeypatch.setattr(st, "Recording", NoPolicy)
    assert p3.main([*args, "--out", str(tmp_path / "o2")]) == 1 and "PROBLEM: block 1 probe: left out of the 'policy alone' part" in capsys.readouterr().out
    g = json.loads((tmp_path / "o2" / "endings.json").read_text())["results"]["x0.30"]["goal1"]["H24"]["groups"][f"falls, {p3.SIM}"]
    assert g["alone"]["n"] == 12 and g["recorded"]["n"] == 15
    monkeypatch.setattr(st, "Recording", real)
    shutil.copy(o / "retrain/r1M/run/t19u_wm.pt", o / "retrain/r2M/run/t19u_wm.pt")
    assert p3.main([*args, "--out", str(tmp_path / "o3")]) != 0 and not (tmp_path / "o3").exists() and "r2M" in capsys.readouterr().out
