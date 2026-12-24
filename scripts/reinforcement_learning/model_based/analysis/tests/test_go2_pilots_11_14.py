"""go2_pilots_11_14.py on made-up data and (only where the files are) every number of the laptop pilots:
PILOT_LOOK = folder with pilot11.txt ... pilot14.txt, FIRST_LOGS = the logs/p2 folder and PILOT_RESTORE = the folder of the recordings of 7101 and 7102 they read."""
import json
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_go2_signal_tests import ID, L, fake_go2_wm, model, st, traces  # noqa: E402,F401
import go2_first_step as fs  # noqa: E402
import go2_pilots_11_14 as pt  # noqa: E402

LOOK, LOGS, RESTORE = (os.environ.get(k) for k in ("PILOT_LOOK", "FIRST_LOGS", "PILOT_RESTORE"))


def episode(tilts, fall, name="e", speed=0.0):
    """tilts: one per state row; the rotation speed raises the tilt by `speed` deg/s."""
    n, a = len(tilts), np.radians(tilts)
    S = np.random.default_rng(n).normal(0, .1, (n + 1, 45)).astype(np.float32)
    S[:, 3:6] = [0, np.radians(speed), 0]
    S[:-1, 6:9] = np.column_stack([np.sin(a), 0 * a, -np.cos(a)])
    S[-1, 6:9] = S[-2, 6:9]
    g = np.random.default_rng(1)
    return SimpleNamespace(S=S[:-1], N=S[1:], A=g.normal(0, .1, (n, 12)).astype(np.float32), C=g.random((n, 8)) > .5, fall=fall, cluster=name)


def test_the_cases_start_at_the_right_rows():
    t = np.zeros(300)
    t[200] = t[210] = 10
    e = episode(t, False, speed=40)
    assert pt.tipping(e.S)[200] == pytest.approx(40, abs=.5) and pt.find([e])["recovery"] == [(0, 200)]                # the first one only
    calm = [j for _, j in pt.find([e])["calm"]]
    assert calm == [32, 72, 112, 152, 232, 272]                               # 192 meets the 10 deg rows
    assert pt.find([episode(t, False, speed=20)])["recovery"] == []            # tips too slowly
    f = pt.find([episode(t[:275], True, speed=40), episode(np.zeros(50), True), episode(np.zeros(51), True)])
    assert f["fall"] == [(0, 256), (2, 32)] and f["recovery"] == [(0, 200)] and max(j for i, j in f["calm"] if i == 0) == 152
    assert pt.find([episode(t[:269], True, speed=40)])["recovery"] == []       # in the last 70 rows before the fall
    assert pt.find([episode(t[:217], False, speed=40)])["recovery"] == [] and pt.find([episode(t[:218], False, speed=40)])["recovery"] == [(0, 200)]


def test_episodes_pair_state_action_and_contact():
    from test_c0_battery import random_trace
    tr = random_trace()
    tr["contact"] = np.random.default_rng(0).random((160, 3, 8)) > .5
    e = pt.episodes(tr, "r")
    assert [(len(x.S), x.fall) for x in e] == [(70, True), (90, False), (100, False), (60, False), (121, True), (39, False)]
    assert np.array_equal(e[1].N, tr["next_state"][70:, 0]) and np.array_equal(e[1].C, tr["contact"][70:, 0]) and np.array_equal(e[1].S[1:], e[1].N[:-1])


def cases(n=6):
    e = [episode(np.r_[np.zeros(60 + i), np.linspace(1, 50, 25)], True, f"e{i}", 40) for i in range(n)]
    return pt.collect([lambda: e[:2], lambda: e[2:]]), e


def test_own_steps_equal_the_library_and_real_values_are_given_back(tmp_path):
    import torch
    sd = model(tmp_path)
    (S, A, N, C, _), e = cases()[0]["fall"], cases()[1]
    assert np.array_equal(S[3, -1], e[3].S[len(e[3].S) - 19]) and np.array_equal(N[3, 0], e[3].S[len(e[3].S) - 18]) and np.array_equal(A[3, 31], e[3].A[len(e[3].S) - 19])

    def plain(back):                                                          # the pilots' own loop: one copy, hidden state carried
        gru, aux, k = sd.state_base.memory.rnn, sd.auxiliary_base.memory.rnn, 2
        T = torch.from_numpy
        X, Q = [], []
        with torch.no_grad():
            i = torch.cat([T(S), T(A[:, :32])], -1)
            (o, h), (oa, ha) = gru(i), aux(i)
            x = T(S[:, -1:])
            for t in range(16):
                p = sd.state_heads[k](o[:, -1], x)[0].numpy().copy()
                X.append(p.copy())
                Q.append(torch.sigmoid(sd.auxiliary_heads[k](oa[:, -1], x)[1]).numpy())
                p[:, back] = N[:, t][:, back]
                x = T(p)[:, None]
                i = torch.cat([x, T(A[:, 32 + t:33 + t])], -1)
                (o, h), (oa, ha) = gru(i, h), aux(i, ha)
        return np.stack(X, 1), np.stack(Q, 1)
    for back in ([], list(range(3, 9)), list(range(45))):
        P, Q = pt.free(sd, ID, S, A, N, back)
        want = plain(back)
        assert np.allclose(P[2], want[0], atol=1e-5) and np.allclose(Q[2], want[1], atol=1e-5)
    assert not np.allclose(pt.free(sd, ID, S, A, N)[0][:, :, 5], P[:, :, 5], atol=1e-3)


def test_calm_windows_are_drawn_over_all_recordings_and_one_case_per_episode():
    e = [[episode(np.zeros(2000), False, f"{r}/{i}") for i in range(5)] for r in range(3)]
    d = pt.collect([lambda r=r: e[r] for r in range(3)])
    assert len(d["calm"][0]) == 400 and len(set(d["calm"][4])) == 15 and "fall" not in d
    where = [(r, i, j) for r in range(3) for i, j in pt.find(e[r])["calm"]]
    r, i, j = where[np.random.default_rng(0).permutation(len(where))[7]]
    assert np.array_equal(d["calm"][0][7], e[r][i].S[j - 31:j + 1]) and np.array_equal(d["calm"][3][7], e[r][i].C[j:j + 16])
    x = episode(np.r_[np.zeros(80), np.linspace(1, 50, 25)], True, "same")
    with pytest.raises(st.Refuse, match="two fall cases"):
        pt.collect([lambda: [x, x]])


def test_foot_speed_of_a_body_that_slides_and_turns():
    s = np.zeros((2, 45))
    s[:, 8] = -1
    s[0, 0] = 0.7
    s[1, 5] = 2.0                                                             # turning: speed = 2 x distance of the foot from the axis
    v = pt.foot_speed(s)
    import torch
    from envs.go2_kinematics import foot_positions_and_velocities as fk
    r = fk(torch.zeros(1, 12, dtype=torch.float64), torch.zeros(1, 12, dtype=torch.float64))[0][0].numpy()
    assert np.allclose(v[0], .7) and np.allclose(v[1], 2 * np.linalg.norm(r[:, :2], axis=1))


def fake_numbers(slow, pull, wrong=1):
    return dict(p11=dict(falls=9, missing=np.full(16, 30.), single=np.full(16, 9.), ci16=[25, 35]), p12=dict(groups={"tilt vector (deg)": dict(wrong_from=wrong)}),
                p13=dict(feet_slower_1_to_6=slow, step1=[-1, -2, 0]), p14=dict(step1=pull, cases=9))


def test_readings():
    r = lambda a, b: " ".join(pt.readings({"START new": fake_numbers(*a), "s2": fake_numbers(*b)}))
    t = r((.31, [-12, -14, -9]), (.0, [0, -1, 1]))
    assert "FALSE GRIP" in t and "-> SPECIAL TO START" in t and "(30 %)" in t
    t = r((.29, [-12, -14, -.5]), (.0, [0, -1, 1]))                           # below 0, but it overlaps s2's interval
    assert "NOT FROM GRIP" in t and "NOT SPECIAL TO START" in t
    assert "NOT FROM GRIP" in r((.4, [-1, -3, 1]), (.35, [5, 4, 6])) and "NOT SPECIAL TO START" in r((.4, [-1, -3, 1]), (.35, [5, 4, 6]))


def test_end_to_end(tmp_path, capsys, monkeypatch, traces):
    """main() with made-up recordings and a random model; the binding is go2_first_step's and has its own tests."""
    np.savez(tmp_path / "norm.npz", **ID)
    wm, recs = fake_go2_wm(tmp_path / "wm.pt", ID), []
    # rows with a tilt of 10 deg and more only at the bump: calm windows are easy, recoveries come from the bump
    for i, w in enumerate(("START", "START", "s2", "UR6001", "UR6003")):
        p = traces(tmp_path / f"{i}.npz", i, friction=0.3 if i < 3 else None)
        recs.append(dict(walker=w, name=f"{w} r{i}", path=str(p), sha256=st.sha(p)))
    real = json.loads(str(np.load(recs[0]["path"])["metadata"]))["checkpoint_sha256"]
    monkeypatch.setattr(fs, "WALKERS", {w: (real[:12], f) for w, (_, f) in fs.WALKERS.items()})
    monkeypatch.setattr(fs, "bind", lambda: (dict(H24=dict(path=str(wm), sha256=st.sha(wm))), dict(t16_norm=(tmp_path / "norm.npz", "")), recs))
    assert pt.main(["--out", str(tmp_path / "o")]) == 2 and "expected 220 falls" in capsys.readouterr().out and not (tmp_path / "o").exists()
    monkeypatch.setattr(pt, "FALLS", 6)
    monkeypatch.setattr(pt, "RECOVERIES", 2)
    monkeypatch.setattr(pt, "SEEN", recs[1]["sha256"][:12])
    # the made-up robots are all alike: give every walker's recovery set its falls
    real_collect = pt.collect
    monkeypatch.setattr(pt, "collect", lambda x: (lambda d: dict(d, recovery=d["fall"]))(real_collect(x)))
    rc = pt.main(["--out", str(tmp_path / "o")])
    t = capsys.readouterr().out
    assert rc == 0, t
    short, full = ((tmp_path / "o" / n).read_text().splitlines() for n in ("pilots_short.txt", "pilots.txt"))
    assert len(short) < 110 and max(map(len, short)) < 420 and len(full) > len(short)
    assert any("IS one of them (START r1" in x for x in short) and sum(x.startswith("P14") for x in full) == 5
    j = json.loads((tmp_path / "o/pilots.json").read_text())["results"]
    assert {w: v["p11"]["falls"] for w, v in j.items()} == {"START new": 3, "s2": 3, "UR6001": 3, "UR6003": 3, "START all": 6}
    assert pt.main(["--out", str(tmp_path / "o")]) == 2 and pt.main(["--out", str(tmp_path / "sealed_o")]) == 2


# ------------------------------------------------------------------ the laptop pilots, number by number

def segments(pattern):
    """Training segments as episodes: rows [state 45, action 12, contact 8, end 1], the reset row first."""
    for f in sorted(Path(LOGS).glob(f"t23_restored_1209_1136/prepare/r1/data/segments/{pattern}")):
        x = np.loadtxt(f, delimiter=",", dtype=np.float32)
        if len(x) >= 35:
            yield SimpleNamespace(S=x[:-1, :45], N=x[1:, :45], A=x[1:, 45:57], C=x[1:, 57:65], fall=bool(x[-1, 65] > .5), cluster=f.stem)


def recording(p):
    with np.load(p) as z:
        return pt.episodes({k: z[k] for k in ("state", "next_state", "action", "contact", "done", "terminated", "time_out")}, str(p))


def numbers(lines):
    """[(text, value, half unit of the last digit)] of all printed numbers."""
    return [(x, float(x), .5 * 10. ** -len(x.partition(".")[2])) for y in lines for x in re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?", y)]


@pytest.mark.skipif(not (LOOK and LOGS and RESTORE), reason="PILOT_LOOK, FIRST_LOGS and PILOT_RESTORE are not set")
def test_the_laptop_pilots_are_reproduced():
    logs, res, look = Path(LOGS), Path(RESTORE), lambda n: (Path(LOOK) / f"pilot{n}.txt").read_text().splitlines()
    sd, _, norm, _ = L.rp.load_model(str(logs / "t16_horizon_1205_1533/h24/wm.pt"), str(logs / "t16_1203/prepare/data/go2_norm.npz"), "cpu")
    import torch
    for h in sd.auxiliary_heads:                                              # the library trains the contact layers with ReLU; the laptop pilots read them with ELU
        assert isinstance(h.contact_layers[1], torch.nn.ReLU)
        h.contact_layers[1] = torch.nn.ELU()
    S2, A, B, START = names = ("s2 new x0.30", "7101 x0.30", "7102 normal", "START x0.30")
    get = {S2: [lambda p=logs / f"a4_d1_{d}/probe.npz": recording(p) for d in ("probe3", "cal3")], A: [lambda: recording(res / "x0.30_1/trace.npz")],
           B: [lambda i=i: recording(res / f"x1.0_{i}/trace.npz") for i in (1, 2, 3, 4)], START: [lambda: list(segments("o1_env*"))]}
    data = {w: pt.collect(get[w]) for w in names}
    T, J = pt.run(sd, norm, data, [START, A, S2, B], names)
    pairs = []
    block = lambda x: [y for y in x if y.strip() and not re.fullmatch(r"\d+s", y)]
    want, now = block(look(11)), [y.removeprefix("P11 ") for w in names for y in T[w]["p11"]]
    pairs.append(("P11", want, now))
    for w in names:
        old = next(x for i in (1, 2, 3, 4) for x in [block(look(f"12_{i}"))] if w in x[0])
        pairs.append((f"P12 {w}", old, [y.removeprefix("P12 ") for y in T[w]["p12"]]))
    old = block(look(13))
    with np.load(res / "x0.30_1/trace.npz") as z:
        pairs.append(("P13 foot check", old[:1], [pt.foot_check({k: z[k] for k in ("sim_root_pose", "state", "contact")}).removeprefix("P13 ")]))
    ends = [i for i, y in enumerate(old) if y.startswith("###")] + [len(old) - 1]
    order = [(START, "p13"), (A, "p13"), (A, "p13_same_tilt"), (S2, "p13"), (S2, "p13_same_tilt"), (B, "p13"), (START, "p13_recovery")]
    for (w, k), a, b in zip(order, ends[:-1], ends[1:], strict=True):
        new = [T[w][k][0].partition(": ")[2], *T[w][k][1:-1]]
        pairs.append((f"P13 {w} {k}", [old[a].partition(": ")[2], *old[a + 1:b]], new))
    assert old[-1].startswith("highest") and round(J[START]["p13_recovery"]["top"]) == int(re.search(r"median (\d+)", old[-1])[1])
    old = block(look(14))
    pairs.append(("P14", old[:4], [T[w]["p14"][0].removeprefix("P14 ") for w in names]))
    seen, off, big = 0, [], []
    for name, a, b in pairs:
        a, b = numbers(a), numbers(b)
        assert len(a) == len(b), (name, len(a), len(b))
        seen += len(a)
        off += [(name, i, x[0], y[0]) for i, (x, y) in enumerate(zip(a, b)) if x[0].lstrip("-") != y[0].lstrip("-")]
        big += [(name, i, x[0], y[0]) for i, (x, y) in enumerate(zip(a, b)) if abs(x[1] - y[1]) > 2.02 * x[2]]
    j, p = json.loads(old[4]), J[START]["p12"]
    for k, v in (("tip_real", p["tipping speed, real / model (deg/s)"][0]), ("tip_model", p["tipping speed, real / model (deg/s)"][1]), ("tilt_real", p["tilt, real / model (deg)"][0]), ("tilt_model", p["tilt, real / model (deg)"][1]),
                 ("joint", p["groups"]["joint angles (deg)"]["error"]), ("joint_calm", p["groups"]["joint angles (deg)"]["calm"]), ("torque", p["groups"]["motor torques (Nm)"]["error"]), ("torque_calm", p["groups"]["motor torques (Nm)"]["calm"])):
        assert np.abs(np.array(j[k]) - v).max() < .11, k
    print(f"{seen} printed numbers compared, {len(off)} differ in the last digit: {off}")
    print("\n".join(pt.summary(J)))
    assert not big, big
