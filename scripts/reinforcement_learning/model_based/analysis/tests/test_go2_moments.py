"""Start moments: definitions, balance, file formats, no look ahead, and the baseline against baseline plus uncertainty."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

MB = Path(__file__).resolve().parents[2]
for p in (str(MB), str(MB / "analysis"), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

pytest.importorskip("rsl_rl.modules")

import go2_moments as mo  # noqa: E402
from policy_loop import save_actor  # noqa: E402
from test_go2_alone_score import ID, ends, fake_go2_wm, restore_go2_class, toy_trace  # noqa: E402,F401

T, N = 1100, 6


def full_trace(policy=None, seed=0, falls=((99, 0), (599, 1), (1050, 0))):
    """Robot 0 falls at step 100, robot 1 at 600; robot 2 stumbles at row 300 of its time-out episode, 3..5 walk."""
    tilt = np.full((T, N), 2.0)
    tilt[300:304, 2] = 30.0
    done, fall = ends(T, N, falls=falls, timeouts=[(999, n) for n in range(2, N)])
    tr, meta = toy_trace(tilt, done, fall, policy, seed)
    shapes = dict(root_pose=7, root_vel=6, joint_pos=12, joint_vel=12, joint_vel_target=12, torque=12, foot_height=4)
    g = np.random.default_rng(seed)
    tr.update({f"sim_{k}": g.normal(size=(T, N, w)).astype(np.float32) for k, w in shapes.items()})
    tr.update({k: np.zeros((T, N), np.float32) for k in ("sim_heading_target", "sim_is_heading_env", "sim_is_standing_env", "sim_command_counter")})
    tr["sim_episode_length"] = tr["episode_step"] - 1
    tr["sim_time_left"] = (10.0 - 0.02 * (tr["sim_episode_length"] % 500)).astype(np.float32)
    tr.update({k: np.zeros((T, N, 4), np.float32) for k in mo.TIMERS})
    if policy is None:
        tr.update(previous_action=np.zeros((T, N, 12), np.float32), policy_observation=np.zeros((T, N, 48), np.float32))
    return tr, meta


def test_definitions():
    tr, _ = full_trace()
    got, n = mo.candidates(tr, 0.02, 24, 32, np.random.default_rng(0))
    # the fall at row 99 is step number 24 after row 76; robot 0's second fall (row 1050) has its own episode
    assert got["fall"] == [(0, 76, 0, 99), (0, 1027, 100, 1050), (1, 576, 0, 599)]
    assert got["recovery"] == [(2, 277, 0, 300)]
    assert [(w[0], w[2], w[3]) for w in got["walking"]] == [(3, 0, -1), (4, 0, -1), (5, 0, -1)]
    for _, t0, s, _ in got["walking"]:
        assert t0 - s >= 32 and t0 + 50 + 25 <= 1000 and tr["sim_time_left"][t0, 3] > 51 * .02
    assert n["falls"] == 3 and n["recoveries"] == 1 and n["time_outs"] == 3
    episodes = [(w[0], w[2]) for g in mo.GROUPS for w in got[g]]
    assert len(episodes) == len(set(episodes))                               # no episode twice, so no overlap


def test_what_is_left_out():
    tr, _ = full_trace(falls=((40, 0), (499, 1)))
    got, n = mo.candidates(tr, 0.02, 24, 32, np.random.default_rng(0))
    assert not got["fall"] and n["too_early"] == 1 and n["new_command"] == 1 # row 476: a new command comes in 24 steps
    assert len(mo.candidates(tr, 0.02, 24, 5, np.random.default_rng(0))[0]["fall"]) == 1
    tr, _ = full_trace(falls=((989, 1),))
    assert mo.candidates(tr, 0.02, 24, 32, np.random.default_rng(0))[1]["time_out_near"] == 1


def test_quotas_are_equal():
    q = mo.quotas(list("abcdefg"), 200, np.random.default_rng(0))
    assert sum(q.values()) == 200 and set(q.values()) == {28, 29}


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    """Four policies, one recording each."""
    d = tmp_path_factory.mktemp("study")
    for k in range(4):
        (d / f"rec{k}").mkdir()
        falls = ((99, 0), (599, 1), (1050, 0)) if k else ((99, 0),)
        tr, meta = full_trace(save_actor(d / f"p{k}.pt", seed=k), k, falls)
        np.savez(d / f"rec{k}/trace.npz", **tr, metadata=json.dumps(meta))
        np.savez(d / f"rec{k}/constants.npz", masses=np.ones((N, 5)) * k, coms=np.zeros((N, 5, 7)), materials=np.ones((N, 5, 3)))
    (d / "manifest.json").write_text(json.dumps(dict(sources=dict(a=dict(sha256="0" * 64, checkpoint_sha256="1" * 64)))))
    return d


def select(d, out, order=(0, 1, 2, 3), extra=()):
    rec = [x for k in order for x in ("--recording", f"r{k}={d}/rec{k}/trace.npz")]
    return mo.main(["select", *rec, "--trained-on", f"{d}/manifest.json", "--per-group", "8", "--out", str(out), *extra])


def read(p):
    with np.load(p) as z:
        return {k: z[k] for k in z.files}


def test_select_is_balanced_reproducible_and_reports_shortfalls(study, tmp_path, capsys):
    assert select(study, tmp_path / "a") == 0
    out = capsys.readouterr().out
    assert "fall 7 of 8 (SHORTFALL 1)" in out and "recovery 4 of 8 (SHORTFALL 4)" in out and "walking 8 of 8" in out
    j = json.loads((tmp_path / "a/moments.json").read_text())
    for g in mo.GROUPS:
        assert {t[g]["asked"] for t in j["by_policy"].values()} == {2} and max(t[g]["taken"] for t in j["by_policy"].values()) <= 2
    assert select(study, tmp_path / "b", (3, 1, 0, 2)) == 0
    assert select(study, tmp_path / "c", extra=("--seed", "5")) == 0
    ids = {x: np.concatenate([read(tmp_path / x / f"r{k}.npz")["moment_id"] for k in range(4)]).tolist() for x in "abc"}
    assert ids["a"] == ids["b"] != ids["c"] and len(set(ids["a"])) == 19


def test_the_file_holds_the_start_and_nothing_later(study, tmp_path):
    select(study, tmp_path / "a")
    m, tr = read(tmp_path / "a/r1.npz"), read(study / "rec1/trace.npz")
    for i, (n, t0) in enumerate(zip(m["env"], m["start_row"])):
        for k in mo.FULL:
            np.testing.assert_array_equal(m[k][i], tr[k][t0, n])
        np.testing.assert_array_equal(m["hist_state"][i, -1], tr["state"][t0, n])
        np.testing.assert_array_equal(m["hist_action"][i, -1], tr["action"][t0, n])
        np.testing.assert_array_equal(m["hist_action"][i, -2], m["previous_action"][i])
        picks = [("fall", n, t0, m["episode_first_row"][i], m["event_row"][i])]
        later = {k: v.copy() for k, v in tr.items() if k != "metadata"}
        for k, v in later.items():
            v[t0 + (k != "next_state"):] = 0                                 # next_state[t0] is already the future
        for k, v in mo.rows_of(later, picks, "r1").items():
            np.testing.assert_array_equal(v[0], mo.rows_of(tr, picks, "r1")[k][0])
    np.testing.assert_array_equal(m["masses"], np.ones((N, 5)))


def test_select_refuses(study, tmp_path, capsys):
    psha = json.loads(str(read(study / "rec2/trace.npz")["metadata"]))["checkpoint_sha256"]
    (tmp_path / "t.json").write_text(json.dumps(dict(sources=dict(a=dict(sha256="0" * 64, checkpoint_sha256=psha)))))
    r = lambda p, t: mo.main(["select", "--recording", f"x={p}", "--trained-on", str(t), "--out", str(tmp_path / "x")])
    assert r(study / "rec2/trace.npz", tmp_path / "t.json") == 2 and "was trained on" in capsys.readouterr().out
    tr = read(study / "rec2/trace.npz")
    del tr["sim_root_pose"]
    np.savez(tmp_path / "plain.npz", **tr)
    assert r(tmp_path / "plain.npz", study / "manifest.json") == 2 and "sim_root_pose" in capsys.readouterr().out
    (tmp_path / "old.json").write_text(json.dumps(dict(sources=dict(a=dict(sha256="0" * 64)))))
    assert r(study / "rec1/trace.npz", tmp_path / "old.json") == 2 and "names no policy" in capsys.readouterr().out
    assert r(tmp_path / "holdout/trace.npz", study / "manifest.json") == 2


def fake_simulator(folder, out, seed=0, **change):
    g, files = np.random.default_rng(seed), []
    for f in sorted(folder.glob("*.npz")):
        m = read(f)
        p = np.array([dict(fall=.9, recovery=.3, walking=.0)[x] for x in m["group"]])
        fs = np.where(g.random((len(p), 16)) < p[:, None], g.integers(15, 40, (len(p), 16)), 0)
        a = dict(fall_step=fs, start_gap=np.zeros(fs.shape), constants_equal=True, variation=dict(policy_noise=True), **{})
        a.update(change)
        files.append(str(out / f"runs_{f.stem}.npz"))
        mo.write_runs(files[-1], f, **a)
    return files


def test_returned_runs_are_checked(study, tmp_path):
    select(study, tmp_path / "a")
    moments = {}
    for f in (tmp_path / "a").glob("*.npz"):
        z = read(f)
        moments[f.stem] = (f, z, json.loads(str(z["metadata"])))
    good = fake_simulator(tmp_path / "a", tmp_path)
    assert set(mo.load_runs(good, moments)) == set(moments)
    for bad, msg in ((dict(constants_equal=False), "mass"), (dict(start_gap=np.full((5, 16), .1)), "restored|wants"),
                     (dict(fall_step=np.zeros((5, 15), int)), "wants")):
        (tmp_path / msg).mkdir()
        with pytest.raises(mo.Refuse, match=msg):
            mo.load_runs(fake_simulator(tmp_path / "a", tmp_path / msg, **bad), moments)
    with pytest.raises(mo.Refuse, match="no returned runs"):
        mo.load_runs(good[:-1], moments)


def test_score_command(study, tmp_path, capsys, monkeypatch):
    select(study, tmp_path / "a")
    runs = fake_simulator(tmp_path / "a", tmp_path)
    np.savez(tmp_path / "n.npz", **ID)
    wm = fake_go2_wm(tmp_path / "wm.pt", ID)
    base = ["score", "--moments", str(tmp_path / "a"), "--runs", *runs, "--norm", str(tmp_path / "n.npz"), "--model", f"m={wm}",
            "--trained-on", str(study / "manifest.json"), "--draws", "2"]
    assert mo.main([*base, "--out", str(tmp_path / "s1")]) == 0
    assert "TOO FEW" in capsys.readouterr().out                               # 7 falls are not enough
    monkeypatch.setattr(mo, "MIN_POS", 2)
    assert mo.main([*base, "--sample", "m", "--out", str(tmp_path / "s2")]) == 0
    out = capsys.readouterr().out
    assert "both at exactly 10 % false alarms" in out and "mixed" in out
    j = json.loads((tmp_path / "s2/moments_score.json").read_text())
    assert not set(j["fit_policies"]) & set(j["test_policies"]) and j["moments"] == 19 and j["models"]["m"]["sampled"]
    assert mo.main([*base, "--family", "r0,r1,r2", "--out", str(tmp_path / "s3")]) == 0
    assert "TOO FEW" in capsys.readouterr().out                               # one family and one policy: 1 + 1 units


def made_up(n=600, policies=10, gain=2.0, seed=0, shift=0.0):
    """The baseline knows a, uncertainty knows b; a fall needs a + gain x b."""
    g = np.random.default_rng(seed)
    pol = np.array([f"p{i % policies}" for i in range(n)], object)
    a, b = g.normal(size=n), g.normal(size=n)
    y = (a + gain * b + g.normal(0, .3, n) > 1.0).astype(float)
    fit = mo.split(pol, np.random.default_rng(0))
    return np.column_stack([a + shift * ~fit, g.normal(size=n), b]), y, fit, pol, np.arange(n).astype(str)


def test_uncertainty_that_helps_passes_and_noise_does_not():
    r = mo.compare(*made_up())
    assert r["verdict"] == "PASS" and r["gain"] > .3 and r["ci_policies"][0] > 0 and r["of_these_found"] > r["falls_lost"]
    r = mo.compare(*made_up(gain=0.0))
    assert r["verdict"] == "NOT SHOWN" and abs(r["gain"]) < .05


def test_realised_false_alarms_and_matched_rate_are_different_numbers():
    F, y, fit, pol, start = made_up(shift=1.0)                                # the baseline cue is higher in the test policies
    r = mo.compare(F, y, fit, pol, start)
    assert r["baseline"]["false_alarms"] > .2
    te = ~fit
    s = F[te, 0]
    P, Q = y[te], 1 - y[te]
    cut = np.quantile(s[Q > 0], .9)
    assert mo.found_at(s, P, Q) == pytest.approx((s[P > 0] > cut).mean(), abs=.02)
    assert mo.found_at(np.zeros(len(P)), P, Q) == pytest.approx(.1)          # a constant finds as many falls as it alarms


def test_the_test_half_does_not_touch_fit_or_threshold():
    F, y, fit, pol, start = made_up()
    a = mo.compare(F, y, fit, pol, start)
    F2 = F.copy()
    i = np.flatnonzero(~fit)
    F2[i[0]] = 1e3
    b = mo.compare(F2, y, fit, pol, start)
    np.testing.assert_array_equal(a["test_alarm"]["plus_u"][1:], b["test_alarm"]["plus_u"][1:])


def test_sixteen_runs_are_one_row():
    """Copying every run does not make the interval narrower; starts of one policy that are alike make it wider."""
    F, y, fit, pol, start = made_up(300, 20)
    one = mo.compare(F, y, fit, pol, start)
    k = np.repeat(np.arange(300), 16)
    many = mo.compare(F[k], y[k], fit[k], pol[k], start[k])
    w = lambda r, u: r[f"ci_{u}"][1] - r[f"ci_{u}"][0]
    assert w(many, "starts") == pytest.approx(w(one, "starts"), rel=.25)
    assert w(many, "policies") == pytest.approx(w(one, "policies"), rel=.25)
    F, y, fit, pol, start = made_up(2000, 20)
    bad = [p for half in (fit, ~fit) for p in sorted(set(pol[half]))[::2]]    # uncertainty says nothing in half of the policies
    F[:, -1] = np.where(np.isin(pol, bad), np.random.default_rng(1).normal(size=2000), F[:, -1])
    r = mo.compare(F, y, fit, pol, start)
    assert w(r, "policies") > w(r, "starts")


def test_share_of_runs_as_label():
    F, y, fit, pol, start = made_up()
    r = mo.compare(F, np.clip(y, .125, .875), fit, pol, start)
    assert r["test"]["falls"] == pytest.approx(np.clip(y, .125, .875)[~fit].sum()) and r["gain"] > .1
