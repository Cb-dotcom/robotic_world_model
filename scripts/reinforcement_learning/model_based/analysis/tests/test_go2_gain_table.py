"""go2_gain_table.py on made-up data. Only where the files are: the signals against their first race (GAIN_RACE = npz with the four signals and
the combined score on the 6,000 s2 windows, GAIN_LOGS = the logs/p2 folder it read)."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_go2_signal_tests import ID, L, fake_go2_wm, restore_go2_class, st, traces  # noqa: E402,F401
import go2_gain_table as gt  # noqa: E402

RACE, LOGS = os.environ.get("GAIN_RACE"), os.environ.get("GAIN_LOGS")
MODELS = [f"{g} {b}" for g in ("Old", "Mixed") for b in gt.fd.BLOCKS]


def table(n=12000, seed=0, size=1.0, noise=0.3, hidden=1.0):
    """Windows whose gain grows with the tilt and with a hidden part that no simple cue sees; 40 windows per episode."""
    g = np.random.default_rng(seed)
    d = dict(tilt=np.abs(g.normal(2, 1, n)), rate=g.normal(0, 8, n), cluster=np.array([f"r/{i // 40}" for i in range(n)], object))
    d.update(motion=np.maximum(d["tilt"] / 30, np.abs(d["rate"]) / 17.47), **{k: g.uniform(-1, 1, n) for k in ("forward", "sideways", "turn")})
    h = g.exponential(1, n)
    gain = size * (0.3 * d["tilt"] + hidden * h)
    for b in gt.fd.BLOCKS:
        d[f"tilt Mixed {b}"] = np.abs(g.normal(0, noise, n))
        d[f"tilt Old {b}"] = d[f"tilt Mixed {b}"] + gain + g.normal(0, noise, n)
    return dict(d, **{"small models": h, "mirror check": d["tilt"] + g.normal(0, 0.5, n), "four together": g.normal(size=n), "five heads": h + g.normal(0, 1, n), "surprise": g.normal(size=n), "falls": np.zeros(n, bool)})


def test_planted_signals_get_their_readings():
    r = gt.score(table())
    s, share = r["signals"], r["share"]
    assert r["can_rank"] and r["gain"]["v"] == pytest.approx(0.6 + 1, abs=0.05)
    assert s["small models"]["part1"] == "BETTER THAN MOTION AND TILT" and s["small models"]["part2"] == "HIGHER THAN RANDOM"
    # a noisy copy of the tilt: better than blind, but no more than random windows with the same tilt
    assert share["tilt"]["v"] > share["mirror check"]["v"] > 0.28 and s["mirror check"]["match"]["good"]
    assert s["mirror check"]["part1"] == s["mirror check"]["part2"] == "NOT SHOWN" and abs(s["mirror check"]["same"]["v"]) < 0.02
    assert share["four together"]["v"] == pytest.approx(0.25, abs=0.02) and s["four together"]["part1"] == "NOT SHOWN"
    assert r["won"] == ["small models"] and r["named"] == "small models"
    # shares are the plain ones
    d = table()
    g = np.mean([d[f"tilt Old {b}"] - d[f"tilt Mixed {b}"] for b in gt.fd.BLOCKS], 0)
    p = gt.chosen(d["small models"], gt.groups(d))
    assert share["small models"]["v"] == pytest.approx(g[p].sum() / g.sum()) and s["small models"]["shared_with_motion"] < 0.35
    q = gt.chosen(d["tilt"], gt.groups(d))
    assert s["small models"]["over"]["tilt"]["v"] == pytest.approx((g[p].sum() - g[q].sum()) / g.sum(), abs=1e-3)


def test_nothing_to_rank_and_the_named_signal_without_a_winner():
    r = gt.score(table(size=0.0))
    assert not r["can_rank"] and {x[k] for x in r["signals"].values() for k in ("part1", "part2")} == {"NOT DECIDED"} and r["named"] in gt.CANDIDATES
    d = table(n=720)                                                            # 18 episodes
    assert not gt.score(d)["can_rank"]
    d = table()
    d["small models"], d["five heads"] = d["four together"].copy(), d["small models"]            # only the reference is good
    r = gt.score(d)
    assert r["won"] == [] and r["named"] == "mirror check"                       # nearly the tilt: the best of the three, never the reference
    T = gt.text(dict(main=r, calm=r, speed=r), [dict(left_out=None), dict(left_out="x")], 5)
    assert T[-1].startswith("NAMED FOR THE ARM UNSURE: mirror check (no signal won") and any(x.startswith("NOTE: the reference") for x in T)


def test_verdict():
    x = lambda v, lo, hi, pairs=6: dict(v=v, ci=[lo, hi], pairs=pairs)
    good = x(0.05, 0.001, 0.2)
    assert gt.verdict([good, good], "W") == "W" and gt.verdict([good], "W", False) == gt.verdict([None], "W", False) == "NOT DECIDED"
    for bad in (x(0.049, 0.001, 0.2), x(0.1, 0.0, 0.2), x(0.1, 0.05, 0.2, 5)):
        assert gt.verdict([good, bad], "W") == "NOT DECIDED"
    assert gt.verdict([good, x(0.01, -0.02, 0.049)], "W") == "NOT SHOWN" and gt.verdict([x(0.01, -0.02, 0.05)], "W") == "NOT DECIDED"
    assert gt.LEVEL == pytest.approx(98.75, abs=1e-3)


def test_choice_is_a_quarter_inside_each_command_group():
    d = dict(forward=np.repeat([-0.5, 0.0, 0.5], 40), sideways=np.tile([0.0, 0.9], 60))
    g, v = gt.groups(d), np.arange(120.0)
    p = gt.chosen(v, g)
    assert len(set(g)) == 6 and all(p[g == k].sum() == 5 for k in set(g)) and all(v[p & (g == k)].min() > v[~p & (g == k)].max() for k in set(g))


def test_partners_have_the_same_motion_and_another_episode():
    n = 8
    d = dict(tilt=np.array([5, 5.4, 5.1, 5.6, 20, 20.9, 21.1, 5]), rate=np.array([0, 2, 0, 0, 0, 0, 0, 3.1]), cluster=np.array(list("abacdefg"), object),
             **{k: np.zeros(n) for k in ("forward", "sideways", "turn")})
    a, b, m = gt.partners(d, np.array([1, 0, 0, 0, 1, 0, 0, 0], bool))
    assert a.tolist() == [1, 0, 0, 0, 1, 0, 0, 0] and b.tolist() == [0, 1, 0, 0, 0, 1, 0, 0]       # row 2: same episode; 3, 6: tilt; 7: tilt speed
    assert m["covered"] == 1 and (m["tilted"], m["covered_tilted"]) == (1, 1) and m["off"]["forward"] == 0
    d["turn"][[1, 5]] = 0.51
    a, b, m = gt.partners(d, np.array([1, 0, 0, 0, 1, 0, 0, 0], bool))
    assert not a.any() and not b.any() and m["covered"] == 0 and m["off"] == {}
    d = table(3000)
    d["tilt"][:300] += 100                                                      # these have no partner, and they hold much of the gain
    for b in gt.fd.BLOCKS:
        d[f"tilt Old {b}"][:30] += 1000
    d["small models"][:30] = 1e6
    d["cluster"][:300] = "one"
    x = gt.score(d)["signals"]["small models"]
    assert x["match"]["covered"] > 0.8 and x["match"]["gain"] < 0.5 and not x["match"]["good"] and x["part2"] == "NOT DECIDED"


def test_mirror_and_loss_of_no_information():
    s = np.random.default_rng(0).normal(size=(3, 45)).astype(np.float32)
    m = gt.mirror(s)
    assert np.array_equal(gt.mirror(m), s) and np.array_equal(gt.fs.tilt(m), gt.fs.tilt(s))
    assert m[0, 9] == -s[0, 10] and m[0, 13] == s[0, 14] and m[0, 0] == s[0, 0] and m[0, 1] == -s[0, 1]


def test_a_small_model_learns_a_plain_rule():
    import torch
    g, x = np.random.default_rng(0), gt.Signals.__new__(gt.Signals)
    x.torch, x.sm, x.ss, x.am, x.as_ = torch, *(np.full(n, v, np.float32) for n, v in ((45, 0), (45, 1), (12, 0), (12, 1)))
    S, A = (g.normal(size=(6000, 32, n)).astype(np.float32) for n in (45, 12))
    N = S[:, -1].copy()
    N[:, 4] += 0.5 * S[:, -1, 7] + A[:, -1, 2]
    N[:, gt.PART] += 0.01 * g.normal(size=(6000, 5))
    f = x.small(S[:5000], A[:5000], N[:5000], 0)(S[5000:], A[5000:])
    assert np.corrcoef(f[:, 4] - S[5000:, -1, 4], N[5000:, 4] - S[5000:, -1, 4])[0, 1] > 0.9 and np.array_equal(f[:, :3], S[5000:, -1, :3])


# ------------------------------------------------------------------ files

def tipping(rng, n=60):
    """Rows of a robot that stands and then tips to 40 degrees in the last 15 rows."""
    S = rng.normal(0, 0.1, (n + 1, 45)).astype(np.float32)
    a = np.radians(np.r_[np.zeros(n - 14), np.linspace(2, 40, 15)])
    S[:, 6:9] = np.column_stack([np.sin(a), 0 * a, -np.cos(a)])
    return S, rng.normal(0, 0.1, (n + 1, 12)).astype(np.float32)


@pytest.fixture
def world(traces, tmp_path, monkeypatch):
    """13 random models, two START recordings, two s2 recordings and the old segments, bound as in the tool."""
    monkeypatch.setattr(gt.Signals, "small", lambda self, S, A, N, seed: lambda s, a: s[:, -1] * (1 + 0.01 * seed))      # training has its own test
    np.savez(tmp_path / "norm.npz", **ID)
    models = {n: dict(path=str(fake_go2_wm(tmp_path / f"{i}.pt", ID, seed=i)), manifest={}) for i, n in enumerate(["H24", *MODELS])}
    recs = [dict(name=f"r{i}", path=str(traces(tmp_path / f"r{i}.npz", i, friction=0.3)), left_out=None, falls=3) for i in range(2)]
    recs.append(dict(name="sealed_never_opened", path="/nowhere/sealed", left_out="training data of Mixed 1", falls=9))
    for x in recs[:2]:                                                          # commands are held, with one change at row 100
        with np.load(x["path"]) as z:
            a = {k: z[k] for k in z.files}
        a["command"][:100], a["command"][100:] = a["command"][:1].copy(), a["command"][100:101].copy()
        np.savez(x["path"], **a)
    s2, rng = [], np.random.default_rng(0)
    for i in range(2):
        p = Path(traces(tmp_path / f"s{i}.npz", 10 + i, friction=0.3))
        with np.load(p) as z:
            a = {k: z[k] for k in z.files}
        for n in range(16):
            S, _ = tipping(rng, 330)
            a["state"][:, n], a["next_state"][:, n] = S[:-1], S[1:]
        np.savez(p, **a)
        s2.append(("s2", f"s{i}", p, st.sha(p)))
    seg = tmp_path / "segments"
    seg.mkdir()
    for w in (*gt.OLD_WALKERS, "o1", "f030k2"):
        S, A = tipping(rng)
        np.savetxt(seg / f"{w}_env0_1.csv", np.hstack([S, A, np.zeros((len(S), 9))]), delimiter=",")
    h = gt.hashlib.sha256("".join(f"{w}_env0_1.csv {st.sha(seg / f'{w}_env0_1.csv')}\n" for w in gt.OLD_WALKERS).encode()).hexdigest()
    monkeypatch.setattr(gt, "SEGMENTS", str(seg))
    monkeypatch.setattr(gt, "SEGMENTS_SHA", h)
    monkeypatch.setattr(gt.fd, "bind", lambda: (models, dict(t16_norm=(tmp_path / "norm.npz", ""))))
    monkeypatch.setattr(gt.fd, "recordings", lambda m: recs)
    monkeypatch.setattr(gt.fs, "s2_and_ur", lambda inp: [*s2, ("UR6001", "u", Path("/nowhere"), "0")])
    return SimpleNamespace(models=models, recs=recs, s2=s2, seg=seg, norm=str(tmp_path / "norm.npz"))


def test_end_to_end_and_what_is_refused(world, tmp_path, capsys, monkeypatch):
    go = lambda n: (gt.main(["--out", str(tmp_path / n)]), capsys.readouterr().out)
    rc, t = go("o")
    assert rc == 0, t
    lines = (tmp_path / "o/gain_table.txt").read_text().splitlines()
    assert len(lines) < 45 and lines[-1].startswith("NAMED FOR THE ARM UNSURE: ") and "USED 2 recordings that no compared model used, 6 falls; LEFT OUT 1" in t
    j, z, c = json.loads((tmp_path / "o/gain_table.json").read_text()), np.load(tmp_path / "o/rows.npz"), np.load(tmp_path / "o/rows_calm.npz")
    assert j["results"]["calm"]["windows"] == len(c["age"]) > 0 and j["results"]["main"]["windows"] == len(z["age"]) > 0 and set(z["age"]) == {99} and set(MODELS) == {k[5:] for k in z.files if k[:5] == "tilt "}
    assert go("o")[0] == 2 and go("sealed_o")[0] == 2
    world.recs[0]["left_out"] = world.recs[1]["left_out"] = "training data"
    rc, t = go("p")
    assert rc == 2 and "no START recording is free" in t and not (tmp_path / "p").exists()
    world.recs[0]["left_out"] = None
    with open(world.seg / "f030k4_env0_1.csv", "a") as f:
        f.write("\n")
    rc, t = go("p")
    assert rc == 2 and "are not the expected ones" in t
    world.s2[0] = (*world.s2[0][:3], "0" * 64)
    rc, t = go("p")
    assert rc == 2 and "is not the recorded file" in t and not (tmp_path / "p").exists()


def test_rows_are_the_recorded_ones_and_errors_the_known_ones(world):
    """Alignment against the recording itself, error and five heads against go2_signal_tests.roll (as the earlier signal tests)."""
    load = lambda n: L.rp.load_model(world.models[n]["path"], world.norm, "cpu")
    sd, _, norm, _ = load("H24")
    tr, _ = L.q.load(world.recs[0]["path"])
    seen = {}

    def signals(S, A):
        seen.update(S=S, A=A)
        return real(S, A)
    s2 = [e for x in world.s2 for e in gt.trace_episodes(L.q.load(x[2])[0])]
    real = gt.Signals(sd, L, norm, gt.old_episodes(gt.SEGMENTS, gt.SEGMENTS_SHA), s2)
    one = {"Old 1": load("Old 1")[0]}
    d = gt.rows_of("r", tr, sd, one, signals, norm, L, np.random.default_rng(0), False)
    eps = L.gc.episodes_of(tr, norm, "r")[0]
    by = {e.cluster: i for i, e in enumerate(eps)}
    starts = [(by[c], int(j)) for c, j in zip(d["cluster"], d["age"])]
    assert min(d["age"]) == 50 and all((j - 50) % 25 == 0 and j + 8 <= eps[i].L for i, j in starts) and len(starts) == len(set(starts))
    for k in (0, len(starts) // 2, len(starts) - 1):
        (i, j), e = starts[k], eps[starts[k][0]]
        assert np.allclose(seen["S"][k], tr["next_state"][e.first + j - 32:e.first + j, e.env], atol=1e-5)
        assert np.allclose(seen["A"][k], tr["action"][e.first + j - 31:e.first + j + 1, e.env], atol=1e-5)
        assert [d[q][k] for q in ("forward", "sideways", "turn")] == pytest.approx(tr["command"][e.first + j, e.env, :3])
    X = st.roll(load("Old 1")[0], L, None, eps, starts, 8)[0]
    assert np.allclose(d["tilt Old 1"], st.errors(X, eps, starts, norm, L.q.tilt_deg, 8)[0], atol=1e-3)
    assert np.allclose(d["five heads"], st.roll(sd, L, None, eps, starts, 1)[1][:, 0, 0], rtol=1e-4)
    assert all((c := gt.sc.command_times(eps[i].feat[:, :3])[1][j]) == j or c >= 110 for i, j in starts)
    back = [(i, j - 8) for i, j in starts]
    assert np.allclose(d["surprise"], st.errors(st.roll(sd, L, None, eps, back, 8)[0], eps, back, norm, L.q.tilt_deg, 8)[0], atol=1e-3)
    # before a command change: the signal reads the last row before it, the gain the rows after it
    d = gt.rows_of("r", tr, sd, one, signals, norm, L, np.random.default_rng(0), True)
    starts = [(by[c], int(j)) for c, j in zip(d["cluster"], d["age"])]
    assert starts and {j for _, j in starts} == {99}
    for k, (i, j) in enumerate(starts):
        e, f = eps[i], eps[i].first
        assert np.allclose(seen["S"][k, -1], tr["state"][f + 99, e.env], atol=1e-5) and np.allclose(seen["A"][k, -1], tr["action"][f + 99, e.env], atol=1e-5)
        assert d["forward"][k] == pytest.approx(tr["command"][f + 99, e.env, 0]) and (tr["command"][f + 99, e.env] != tr["command"][f + 100, e.env]).any()
        n = min(gt.AFTER, e.L - 100)
        X = st.roll(one["Old 1"], L, None, eps, [(i, 100)], n)[0]
        want = np.mean([st.errors(X, eps, [(i, 100)], norm, L.q.tilt_deg, h)[0][0] for h in range(1, n + 1)])
        assert d["tilt Old 1"][k] == pytest.approx(want, rel=1e-3) and d["falls"][k] == (e.kind == "fall" and e.L - 100 <= gt.AFTER)


def test_a_real_surprise_is_a_fifth_arm_and_never_the_unsure_signal():
    d = table()
    d["surprise"], d["small models"] = d["small models"], d["surprise"]
    r = gt.score(d)
    assert r["won"] == ["surprise"] and r["named"] in gt.CANDIDATES
    T = gt.text(dict(main=r, calm=r, speed=r), [dict(left_out=None)], 5)
    assert "SURPRISE as a fifth arm of the live test: YES" in T and "no signal won" in T[-1]


@pytest.mark.skipif(not (RACE and LOGS), reason="GAIN_RACE and GAIN_LOGS are not set")
def test_the_signals_are_those_of_the_first_race():
    logs, race = Path(LOGS), np.load(RACE)
    sd, _, norm, _ = L.rp.load_model(str(logs / "t16_horizon_1205_1533/h24/wm.pt"), str(logs / "t16_1203/prepare/data/go2_norm.npz"), "cpu")
    s2 = [e for x in ("a4_d1_probe3", "a4_d1_cal3") for e in gt.trace_episodes(L.q.load(logs / x / "probe.npz")[0])]
    s = gt.Signals(sd, L, norm, gt.old_episodes(logs / "t23_restored_1209_1136/prepare/r1/data/segments", gt.SEGMENTS_SHA), s2)
    for k in gt.FOUR:
        was = race[("separate " * (k == "small models") + k).replace(" ", "_")]
        assert np.allclose(np.log(s.s2[k] + 1e-6), np.log(was + 1e-6), atol=1e-3), k
    now = s.fit(np.c_[np.tile(s.motion_mean, (len(was), 1)), s.log4(s.s2)])
    assert np.allclose(now, race["together"], atol=1e-2)
