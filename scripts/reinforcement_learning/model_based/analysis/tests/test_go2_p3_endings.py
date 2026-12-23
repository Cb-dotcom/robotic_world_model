"""go2_p3_endings.py on made-up numbers, a linear stand-in model and synthetic recordings. CPU. SIGNAL_TOOLS as in test_go2_signal_tests.py.
COPY_FALLS=<go2_copy_falls.py> and COPY_TOOLS=<folder with t24_fall_replay.py and t26_horizon_replay.py>: Kept against that tool's own numbers."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_go2_signal_tests import ID, L, TOOLS, PerfectModel, e2e, folders, model, restore_go2_class, st, traces  # noqa: E402,F401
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
    assert c == dict(falls=5, first_second=1, falls_with_event=4, over_at_start=1, unresolved=1, falls_below_45=4, recoveries_to_45=0,
                     used_falls=3, recoveries=2, walking=3)


def test_first_check_warns_when_45_degrees_do_not_separate_the_real_endings():
    high = path(400, (60, 70))
    high[65] = 50.0
    eps = [episode(np.r_[np.zeros(80), 50.0, 60.0], "fall"), episode(path(30, (20, 30)), "fall", 1), episode(path(400, (60, 70)), "time_out", 2)]
    tag = dict(floor="x0.30", trained=p3.NEW)
    good = dict(p3.pick(eps, ID, L.q.tilt_deg)[2], **tag)
    assert good["falls_below_45"] == good["recoveries_to_45"] == 0 and p3.first_check(dict(a=good))[0].startswith("45 deg check")   # the early fall is not in the check
    bad = dict(p3.pick([*eps, episode(path(120, (100, 120)), "fall", 3), episode(high, "time_out", 4)], ID, L.q.tilt_deg)[2], **tag)
    t, = p3.first_check(dict(a=good, b=bad))
    assert t.startswith("WARNING") and "2 of 3 real falls" in t and "1 of 3 real recoveries" in t and p3.NEW in t
    c = lambda falls, low, rec, up: p3.first_check(dict(a=dict(tag, falls=falls, first_second=0, falls_below_45=low, recoveries=rec, recoveries_to_45=up)))[0]
    assert c(10, 1, 10, 1).startswith("45 deg check") and c(10, 2, 10, 1).startswith("WARNING") and c(10, 1, 10, 2).startswith("WARNING")      # 90 % and 10 % pass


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
    r = SimpleNamespace(name="r", group="x0.30", eps=[e], act=act, dt=0.02, trained=p3.KNOWN, walker="s2")
    d, _ = p3.rows_of(r, dict(H24=sd), L, None, ID, dict(gate=True))
    assert d["left"].tolist() == [13] and d["tilt_start"][0] == pytest.approx(21, abs=0.01)
    assert d["cue_tilt_change"][0] == pytest.approx(12, abs=0.01)
    X = st.roll(sd, L, act, [e], [(0, 105)], 13)[0]
    assert np.allclose(X[0, 0], e.S[105:118], atol=1e-4)                        # step m of the model is row 104 + m of the recording
    X = st.roll(sd, L, None, p3.padded([e]), [(0, 105)], 50)[0]
    assert np.allclose(X[0, 0, :13], e.S[105:118], atol=1e-4)
    # up to the real fall the tilt is 60 deg, the stop needs more: it tips and does not stop; one step more and the model stops too
    v = lambda arm: {k: d[f"H24|{arm}|{k}"][0] for k in p3.MEASURES}
    assert v("recorded") == v("same time") == dict(tip=1, up=0, between=0, only=0, stop=0) and v("alone")["stop"] == v("alone")["tip"] == 1
    assert all(abs(d[f"H24|error|{k}"][0]) < 0.02 for k in p3.ERRORS)
    k = p3.kept_rows(r, dict(H24=sd), L, ID)
    assert k["D8"][0] == pytest.approx(24, abs=0.01) and abs(k["H24|e8"][0]) < 0.01 and k["H24|no stop"][0] == 0 and k["tilt"][0] == 0
    assert p3.kept(k, "H24", np.ones(1, bool))["8"]["c"] == pytest.approx(1, abs=1e-3)


def test_errors_are_read_ten_steps_before_the_fall_and_at_it():
    e = SimpleNamespace(S=np.zeros((60, 45), np.float32))
    e.S[:, 8] = -1.0
    e.S[:, 3] = np.arange(60)
    X = np.zeros((2, 5, 50, 45), np.float32)
    X[..., 8] = -1.0
    X[..., 3] = np.arange(5, 55)                                                # equal to rows 5..54
    X[0, :, 11, 6:9] = [1, 0, -1]                                               # row 16 of start 0: 45 deg off
    X[0, 0, 21, 3] += np.sqrt(3) * 5
    r = p3.errors(X, [e], [(0, 5), (0, 5)], np.array([22, 9]), ID, L.q.tilt_deg)
    assert r["tilt before"][0] == pytest.approx(45) and np.isnan(r["tilt before"][1]) and np.isnan(r["rotation before"][1])
    assert r["tilt end"].tolist() == [0, 0] and r["rotation end"] == pytest.approx([1, 0]) and r["rotation before"][0] == 0
    d = {f"M|error|{k}": v for k, v in r.items()}
    d["cluster"] = np.array(["a", "b"], object)
    assert p3.error(d, "M", np.ones(2, bool))["tilt before"]["n"] == 1 and p3.error(d, "M", np.array([False, True]))["tilt before"] is None


def test_the_measures_of_a_copy_do_not_mix_body_and_stop_output():
    X = np.zeros((3, 2, 4, 45), np.float32)
    X[..., 8] = -1.0
    X[1, 0, 3, 6:9] = [1.001, 0, -1]                                            # event 1, copy 0: 45 deg at the last step
    X[2, 0, 1, 6:9], X[2, 1, 3, 6:9] = [2, 0, -1], [0.5, 0, -0.866]             # event 2: one copy tips and comes back, one ends at 30 deg
    LG = np.full((3, 2, 4), -1.0)
    LG[0, 1, 1], LG[2, :, 3] = 0.1, 0.1
    r = p3.ends(X, LG, np.array([4, 4, 4]), ID, L.q.tilt_deg)
    assert r["stop"].tolist() == [0.5, 0, 1] and r["tip"].tolist() == [0, 0.5, 0.5]
    assert r["up"].tolist() == [1, 0.5, 0.5]                                    # event 0 stopped, but its body is upright: healed
    assert r["only"].tolist() == [0.5, 0, 0.5] and r["between"].tolist() == [0, 0, 0.5]
    r = p3.ends(X, LG, np.array([1, 3, 3]), ID, L.q.tilt_deg)                   # steps after the known ones are not read
    assert r["stop"].tolist() == [0, 0, 0] and r["up"].tolist() == [1, 1, 1] and r["tip"].tolist() == [0, 0, 0.5]


def test_reading_of_goal_1_comes_from_the_unknown_simulator_only_group():
    n = 60
    d = dict(kind=np.r_[np.ones(n, int), np.zeros(30, int)], slow=np.zeros(n + 30, bool), cluster=np.array([f"e{i}" for i in range(n + 30)], object),
             trained=np.array([p3.NEW] * 40 + [p3.MOD] * 20 + [p3.KNOWN] * 30, object))
    for a in ("alone", "same time", "recorded"):
        d.update({f"M|{a}|{k}": np.zeros(n + 30) for k in p3.MEASURES})
        d[f"M|{a}|tip"][40:], d[f"M|{a}|up"][:40] = 1, np.arange(40) % 4 > 0
        d[f"M|{a}|between"][:40] = np.arange(40) % 4 == 0
        d[f"M|{a}|stop"][:] = 1                                                 # the stop output fires everywhere and changes nothing
    r = p3.goal1(d, "M", "x0.30")
    x = r["groups"][p3.NEW]["later falls"]["alone"]
    assert r["reading"] == "BLIND" and x["n"] == 40 and x["up"]["p"] == 0.75 and x["between"]["p"] == 0.25 and x["tip"]["p"] == 0
    assert r["groups"][p3.MOD]["later falls"]["alone"]["tip"]["p"] == 1 and r["groups"][p3.KNOWN]["recoveries"]["alone"]["tip"]["p"] == 1
    assert r["groups"][p3.KNOWN]["later falls"]["alone"] is None and p3.goal1(d, "M", "nominal")["reading"] == "DESCRIPTION ONLY"
    assert p3.goal1(dict(d, trained=np.where(d["trained"] == p3.NEW, p3.KNOWN, d["trained"])), "M", "x0.30")["reading"].startswith("NOT DECIDED (too few: 0")
    o = lambda p, lo, e=30: dict(episodes=e, up=dict(p=p, ci=[lo, 0.9]))
    assert [p3.healing(o(*v)) for v in ((0.5, 0.26), (0.5, 0.25), (0.249, 0.1), (0.25, 0.1))] == ["BLIND", "NOT DECIDED", "HEALS LITTLE", "NOT DECIDED"]
    assert p3.healing(o(0.9, 0.8, 19)).startswith("NOT DECIDED (too few") and p3.healing(None).startswith("NOT DECIDED")
    d["slow"][:40] = True                                                       # slow falls leave the main rows
    r = p3.goal1(d, "M", "x0.30")
    assert r["reading"].startswith("NOT DECIDED (too few: 0") and r["reading_with_slow"] == "BLIND"


def test_reading_of_kept_pools_the_two_new_walkers_and_nobody_else():
    x = lambda c, n=20: dict(n=n, **{"8": dict(c=c)})
    assert [p3.kept_reading(x(c)) for c in (0.649, 0.65, 0.799, 0.80)] == [
        "LOSES UNKNOWN WALKERS", "NOT DECIDED", "NOT DECIDED", "CARRIES OVER, LOSS BELONGS TO WALKERS TRAINED IN THE MODEL"]
    two = lambda a, b: p3.kept_reading(x(0.6), [x(a, 5), x(b, 30)])
    assert two(0.64, 0.80) == two(0.9, 0.5) == "NOT DECIDED (the two floors disagree)" and two(0.64, 0.79) == two(0.65, 0.9) == "LOSES UNKNOWN WALKERS"
    assert p3.kept_reading(x(0.6), [x(0.6), dict(n=0)]) == "LOSES UNKNOWN WALKERS"
    assert p3.kept_reading(x(0.1, 19)).startswith("NOT DECIDED (too few: 19") and p3.kept_reading(dict(n=0)).startswith("NOT DECIDED")
    w, f, g = np.repeat(["7101", "7102", "s2", "UR6001"], 12), np.repeat(["x0.30", "nominal", "x0.30", "nominal"], 12), np.repeat([p3.NEW, p3.NEW, p3.KNOWN, p3.MOD], 12)
    k = dict(walker=w, group=f, trained=g, D8=np.full(48, 10.0), D40=np.full(48, 20.0), speed=np.ones(48), tilt=np.ones(48))
    k.update({"H24|e8": -10 * np.repeat([0.2, 0.6, 0.0, 0.9], 12), "H24|e40": np.zeros(48), "H24|no stop": np.ones(48), **{f"H24|{e}": np.ones(48) for e in p3.ERRORS}})
    t = p3.kept_table(k, ["H24", "Mixed 1"])
    assert t["H24"][f"{p3.NEW}, both floors"]["8"]["c"] == pytest.approx(0.6) and t["H24"][f"{p3.NEW}, both floors"]["n"] == 24
    assert t["H24"][f"{p3.KNOWN}, x0.30"]["8"]["c"] == 1 and t["H24"][f"{p3.MOD}, nominal"]["8"]["c"] == pytest.approx(0.1) and t["H24"]["walker 7101, x0.30"]["n"] == 12
    assert t["H24"][f"{p3.KNOWN}, nominal"] == dict(n=0) and t["Mixed 1"][f"{p3.NEW}, both floors"] == dict(n=0)


@pytest.mark.skipif(not os.environ.get("COPY_FALLS"), reason="COPY_FALLS and COPY_TOOLS are not set")
def test_kept_is_the_number_of_the_copy_falls_tool(tmp_path):
    def load(p):
        spec = importlib.util.spec_from_file_location(p.stem, p)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m
    cf = load(Path(os.environ["COPY_FALLS"]))
    hr, t24 = (load(Path(os.environ["COPY_TOOLS"]) / f) for f in ("t26_horizon_replay.py", "t24_fall_replay.py"))
    norm = {"state_mean": np.linspace(-0.1, 0.1, 45, dtype=np.float32), "state_std": np.linspace(0.5, 1.5, 45, dtype=np.float32),
            "action_mean": np.zeros(12, np.float32), "action_std": np.ones(12, np.float32)}
    g = np.random.default_rng(0)
    sd, eps = model(tmp_path), []
    for n, L_ in enumerate((81, 82, 83, 140, 200)):
        e = episode(np.r_[np.zeros(L_ - 20), np.linspace(2, 60, 20)] + g.random(L_), "fall", n)
        e.S = ((e.S - norm["state_mean"]) / norm["state_std"]).astype(np.float32)
        e.held = False
        eps.append(e)
    ends = cf.fall_ends(eps, False, t24)
    c = cf.cell([cf.replay(sd, eps, ends, norm, t24, hr)], hr)
    r = SimpleNamespace(name="r", group="x0.30", walker="w", trained=p3.NEW, eps=eps)
    k = p3.kept_rows(r, dict(H24=sd), L, norm)
    x = p3.kept(k, "H24", np.ones(4, bool))
    assert c["n"] == x["n"] == 4 and x["8"]["c"] == pytest.approx(cf.kept8(c), rel=1e-4) and x["40"]["c"] == pytest.approx(c["kept"][40][40], rel=1e-4)
    assert x["8"]["ci"] == pytest.approx(c["kept8_ci"], rel=1e-4) and x["no stop"] == pytest.approx(c["missed"])
    assert (p3.LOSES, p3.CARRIES, p3.KEEP, p3.OWN) == (cf.BAD, cf.GOOD, cf.KEEP, cf.H8)


def table(signal, motion, n=(160, 60, 100), seed=0, by_rec=False):
    g = np.random.default_rng(seed)
    kind = np.repeat([p3.FALL, p3.RECOVERY, p3.WALKING], n)
    fall, rec = kind == p3.FALL, g.integers(0, 3, len(kind))
    if by_rec:                                                                  # the recordings differ in falls and in the signal, nothing else
        rec = np.where(g.random(len(kind)) < 0.85, np.where(fall, 0, 1), np.where(fall, 1, 0))
    v = lambda up: g.normal(size=len(kind)) + up
    u = v(3.0 * (rec == 0)) if by_rec else v(signal * fall)
    d = dict(kind=kind, cluster=np.array([f"e{i}" for i in range(len(kind))], object), name=np.array([f"r{i}" for i in rec], object),
             trained=np.full(len(kind), p3.KNOWN, object))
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
    for h, want in (("c9602925006d" + "0" * 52, ("START", p3.MOD, True, 0)), ("f" * 64, ("f" * 12, "unknown", True, 1)), (None, ("unknown", "unknown", False, 2))):
        np.savez(f, metadata=json.dumps(dict(checkpoint_sha256=h) if h else {}))
        r, problems = SimpleNamespace(name="r", act=print, why=None), []
        p3.label_walker(r, f, problems)
        assert (r.walker, r.trained, r.act is not None, len(problems)) == want
    r, problems = SimpleNamespace(name="r", act=print, why=None), []
    np.savez(f, metadata=json.dumps(dict(checkpoint_sha256="f" * 64)))
    p3.label_walker(r, f, problems, {"f" * 12: ("7101", p3.NEW)})
    assert (r.walker, r.trained, problems) == ("7101", p3.NEW, []) and "f" * 12 not in p3.WALKERS
    a, b = dict(name=np.array(["a"] * 2), kind=np.ones(2, int), x=np.ones(2)), dict(name=np.array(["b"]), kind=np.zeros(1, int), x=np.ones(1))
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
        monkeypatch.setattr(p3, "WALKERS", {json.loads(str(z["metadata"]))["checkpoint_sha256"][:12]: ("actor", p3.KNOWN)})
    return o, [*folders[1], "--t28", str(o)]


@e2e
def test_end_to_end_on_the_t23_and_t28_folders(t28, tmp_path, capsys, monkeypatch):
    o, args = t28
    rc = p3.main([*args, "--out", str(tmp_path / "o")])
    text = capsys.readouterr().out
    assert rc == 0, text
    j = json.loads((tmp_path / "o" / "endings.json").read_text())
    assert set(j["models"]) == set(j["results"]["floors"]["x0.30"]["goal1"]) == {"H24", "Mixed 1", "Mixed 2", "Mixed 3"} and len(j["counts"]) == 7
    c = j["counts"]["block 1 probe"]
    assert c["falls"] == c["used_falls"] == 3 and c["recoveries"] == 1 and c["walking"] == 12 and c["alone"]   # the bump is in the middle of one
    g = j["results"]["floors"]["x0.30"]["goal1"]["H24"]["groups"][p3.KNOWN]["later falls"]
    assert g["alone"]["n"] == g["recorded"]["n"] == 15 and text.startswith("inputs bound") and "WARNING, 45 deg" in text and "says nothing about averaging" in text and "P3 GOAL 2 x0.30 H24 (main)" in text
    assert j["results"]["floors"]["nominal"]["goal1"]["H24"]["reading"] == "DESCRIPTION ONLY"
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
    g = json.loads((tmp_path / "o2" / "endings.json").read_text())["results"]["floors"]["x0.30"]["goal1"]["H24"]["groups"][p3.KNOWN]["later falls"]
    assert g["alone"]["n"] == 12 and g["recorded"]["n"] == 15
    monkeypatch.setattr(st, "Recording", real)
    shutil.copy(o / "retrain/r1M/run/t19u_wm.pt", o / "retrain/r2M/run/t19u_wm.pt")
    assert p3.main([*args, "--out", str(tmp_path / "o3")]) != 0 and not (tmp_path / "o3").exists() and "r2M" in capsys.readouterr().out


@pytest.fixture
def night(tipping, traces, tmp_path, monkeypatch):  # noqa: F811
    """A made-up restore folder as go2_restore_laptop.sh leaves it: 7101 on x0.30 (two recordings), 7102 on the normal floor."""
    import policy_loop
    from test_go2_g0 import fake_go2_wm
    o, rng, pt = tmp_path / "restore_1224_030000", np.random.default_rng(0), {}
    for w in ("7101", "7102"):
        pt[w] = tmp_path / f"run_laptop_w{w}" / "model_1999.pt"
        pt[w].parent.mkdir()
        policy_loop.save_actor(pt[w], seed=int(w))
    for i, (sub, w, friction) in enumerate((("x0.30_1", "7101", 0.3), ("x0.30_2", "7101", 0.3), ("x1.0_1", "7102", None))):
        d = o / sub
        d.mkdir(parents=True)
        traces(d / "raw.npz", 70 + i, friction)
        with np.load(d / "raw.npz") as z:
            tr = {k: z[k] for k in z.files}
        pol = policy_loop.Policy(pt[w])
        meta = json.loads(str(tr.pop("metadata")))
        meta.update(p3.RECORDER, checkpoint=str(pt[w]), checkpoint_sha256=pol.sha256, push_enabled=False, policy_noise=True, side_load=None, command_list=None,
                    seed=7200 + i, friction_shift=dict(factor=friction) if friction else None)
        tr = policy_loop.consistent_policy_trace(tr, pol, policy_loop.ObservationBuilder("go2_flat", ID), ID)
        tr["sim_root_pose"] = rng.normal(size=(*tr["done"].shape, 7)).astype(np.float32)
        np.savez_compressed(d / "trace.npz", **tr, metadata=json.dumps(meta))
        (d / "trace.json").write_text(json.dumps(dict(meta, trace_sha256=st.sha(d / "trace.npz"))))
        (d / "raw.npz").unlink()
        (o / f"{sub}.log").write_text("log\n")
    h = {w: st.sha(p) for w, p in pt.items()}
    (o / "report.txt").write_text(f"RESTORE start 2026-12-24 03:00 code 8b25a8d, walker for x0.30 {h['7101']}  {pt['7101']}, for the normal floor "
                                  f"{h['7102']}  {pt['7102']}, stops at 05:00, GPU free 1 MiB, memory 1 MiB, out {o}\n")
    np.savez(tmp_path / "norm.npz", **ID)
    wm = fake_go2_wm(tmp_path / "h24.pt", ID)
    monkeypatch.setattr(p3, "H24_SHA", st.sha(wm))
    monkeypatch.setattr(p3.t33, "NORM_PREFIX", st.sha(tmp_path / "norm.npz")[:12])
    return o, pt, ["--tools", str(TOOLS), "--restore", str(o), "--h24", str(wm), "--norm", str(tmp_path / "norm.npz")]


def test_restore_recordings_are_bound_to_the_walkers_of_the_night(night):
    o, pt, _ = night
    problems = []
    data, new = p3.bind_restore(o, problems)
    assert [n for n, _, _ in data["x0.30"]] == ["night x0.30_1", "night x0.30_2"] and [n for n, _, _ in data["nominal"]] == ["night x1.0_1"]
    assert new == {st.sha(pt["7101"])[:12]: ("7101", p3.NEW), st.sha(pt["7102"])[:12]: ("7102", p3.NEW)} and problems == []
    r = st.Recording(*data["x0.30"][0][:2], "x0.30", ID, L)
    assert r.act is not None and r.friction == 0.3 and sum(e.kind == "fall" for e in r.eps) == 3
    (o / "x0.30_3").mkdir()                                                     # stopped by a time limit
    (o / "x0.30_3" / "trace.npz").write_bytes(b"half")
    assert len(p3.bind_restore(o, problems)[0]["x0.30"]) == 2 and problems == ["x0.30_3: no complete recording, left out"]
    f = o / "x1.0_1" / "trace.npz"

    def change(**kw):
        with np.load(f) as z:
            d = {k: z[k] for k in z.files}
        d["metadata"] = json.dumps(dict(json.loads(str(d["metadata"])), **kw))
        np.savez(f, **d)
        f.with_suffix(".json").write_text(json.dumps(dict(trace_sha256=st.sha(f))))
    keep = f.read_bytes(), f.with_suffix(".json").read_text()
    for kw in (dict(checkpoint_sha256="0" * 64), dict(branch=dict(history=48)), dict(recorder_sha256="x"), dict(side_load=dict(kg=2))):
        change(**kw)
        with pytest.raises(p3.t33.Refuse, match=next(iter(kw))):
            p3.bind_restore(o, [])
        f.write_bytes(keep[0])
        f.with_suffix(".json").write_text(keep[1])
    f.write_bytes(keep[0] + b"x")
    with pytest.raises(p3.t33.Refuse, match="not the file its record names"):
        p3.bind_restore(o, [])
    f.write_bytes(keep[0])
    pt["7102"].write_bytes(b"other")
    with pytest.raises(p3.t33.Refuse, match="not the file of the night's report"):
        p3.bind_restore(o, [])


@e2e
def test_two_machines_and_one_table(night, t28, tmp_path, capsys):  # noqa: F811
    o, _, args = night
    assert p3.main([*args, "--out", str(tmp_path / "c"), "--check"]) == 0 and not (tmp_path / "c").exists()
    assert "LOADING CHECK ONLY" in capsys.readouterr().out
    assert p3.main([*args, "--out", str(tmp_path / "laptop")]) == 0
    text = capsys.readouterr().out
    j = json.loads((tmp_path / "laptop" / "endings.json").read_text())
    assert set(j["models"]) == {"H24"} and j["counts"]["night x0.30_1"]["trained"] == p3.NEW and j["counts"]["night x1.0_1"]["walker"] == "7102"
    assert j["results"]["kept"]["H24"][f"{p3.NEW}, both floors"]["n"] == 9 and "ABUSE, H24, 7101 and 7102, kept after 8 own steps: NOT DECIDED (too few: 9" in text
    g = j["results"]["floors"]["x0.30"]
    assert g["goal1"]["H24"]["reading"].startswith("NOT DECIDED (too few: 6 ") and "insufficient" in g["unknown"]["H24"]["groups"][p3.NEW]
    assert p3.main([*t28[1], "--out", str(tmp_path / "ws")]) == 0
    capsys.readouterr()
    rows = [str(tmp_path / k / "rows.npz") for k in ("ws", "laptop")]
    assert p3.main(["--merge", *rows, "--out", str(tmp_path / "all")]) == 0
    text = capsys.readouterr().out
    m, w = (json.loads((tmp_path / k / "endings.json").read_text()) for k in ("all", "ws"))
    assert len(m["counts"]) == len(w["counts"]) + 3 and "UNKNOWN WALKER? H24 known (" in text
    a, b = (x["results"]["floors"]["x0.30"]["goal1"] for x in (m, j))
    assert a["H24"]["groups"][p3.NEW] == b["H24"]["groups"][p3.NEW] and a["H24"]["reading"] == b["H24"]["reading"]                 # the merge changes no group
    assert a["Mixed 1"]["groups"][p3.NEW]["later falls"]["alone"] is None and a["Mixed 1"]["groups"][p3.KNOWN] == w["results"]["floors"]["x0.30"]["goal1"]["Mixed 1"]["groups"][p3.KNOWN]
    assert m["results"]["kept"]["H24"][f"{p3.NEW}, both floors"] == j["results"]["kept"]["H24"][f"{p3.NEW}, both floors"]
    x = m["results"]["floors"]["x0.30"]["unknown"]["H24"]["groups"][p3.NEW]
    assert x["known"] > 20 and x["unknown"] > 10 and 0 <= x["auroc"]["uncertainty"]["a"] <= 1
    assert p3.main(["--merge", rows[1], rows[1], "--out", str(tmp_path / "x")]) == 2 and "in two rows files" in capsys.readouterr().out
    assert p3.main(["--merge", rows[0], "--check", "--out", str(tmp_path / "x")]) == 2 and p3.main(["--out", str(tmp_path / "x")]) == 2


def test_uncertainty_against_motion_for_an_unknown_walker():
    d = table(0.0, 0.0, (60, 30, 200))
    walk = d["kind"] == p3.WALKING
    d["trained"] = np.where(np.arange(len(walk)) % 2 == 0, p3.KNOWN, p3.NEW).astype(object)
    new = d["trained"] == p3.NEW
    d["M|u"] = np.where(new, 3.0, 1.0) * d["M|u"] ** 0.2
    d.update({f"M|im_{k}": np.ones(len(walk)) for k in ("rotation", "joint_speed")})
    x = p3.unknown(d, "M")
    g = x["groups"][p3.NEW]
    assert g["known"] == g["unknown"] == 100 and g["auroc"]["uncertainty"]["a"] > 0.95 and abs(g["auroc"]["motion"]["a"] - 0.5) < 0.12
    assert g["difference_ci"][0] > 0.2 and "insufficient" in x["groups"][p3.MOD]
    assert x["medians"][f"{p3.NEW}, walking"]["u"] > 2 * x["medians"][f"{p3.KNOWN}, walking"]["u"]
