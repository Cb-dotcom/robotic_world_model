"""go2_gap_again.py on made-up data (CPU): every row of the page's table, few falls, the falls of a cut recording against the reader's own windows, a whole run."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import go2_gap_again as g  # noqa: E402

OWN = {f"C{k}": f"m{k}" for k in range(6)}


def table(own, other, noise=.01, start=.9):
    """kept of START everywhere `start`; of a walker start + own in its model, start + other in the others"""
    r = np.random.default_rng(0)
    v = lambda x: np.r_[x, x + noise * r.normal(size=400)]
    return {**{("START", m): v(start) for m in OWN.values()}, **{(w, m): v(start + (own if OWN[w] == m else other)) for w in OWN for m in OWN.values()}}


@pytest.mark.parametrize("own, other, noise, result", [(-.2, 0., .01, ("yes", "yes")), (-.2, -.2, .01, ("yes", "no sign")), (0., 0., .01, ("no sign", "no sign")), (-.08, 0., .01, ("no sign", "yes")),
                                                      (-.2, -.16, .06, ("yes", "not decided")), (-.09, 0., .08, ("not decided", "yes")), (-.09, -.05, .15, ("not decided", "not decided"))])
def test_every_row_of_the_page(own, other, noise, result):
    x = g.lines(table(own, other, noise), dict.fromkeys(OWN, 10), OWN)
    assert (x["result"][1], x["result"][2]) == result and x["words"] == g.WORDS.get(result, "not decided")
    assert x["lines"][1][0] == pytest.approx(own) and x["lines"][2][0] == pytest.approx(own - other)


def test_few_falls_and_a_model_that_is_simply_worse():
    K = table(-.2, 0.)
    assert "not decided" in g.lines(K, {**dict.fromkeys(OWN, 4), "C0": 90}, OWN)["words"] and "lines" not in g.lines(K, dict.fromkeys(OWN, 6), OWN)
    assert g.lines(K, {**dict.fromkeys(OWN, 10), "C5": 4}, OWN)["walkers"] == list(OWN)[:5]
    K = {k: v - (.5 if k[1] == "m2" else 0) for k, v in table(0., 0.).items()}                  # one bad model is not a finding
    assert g.lines(K, dict.fromkeys(OWN, 10), OWN)["result"] == {1: "no sign", 2: "no sign"}


def recording(f, seed, falls=8, T=400, whole=False):
    """256 robots; the first `falls` of them tip over at row 200, 30 rows after a new command; robot 200 falls 20 rows after a start"""
    r, n = np.random.default_rng(seed), 256
    N = r.normal(0, .01, (T, n, 45)).astype(np.float32)
    N[..., 8] = -1
    ramp = np.radians(np.linspace(5, 65, 15))
    done = np.zeros((T, n), bool)
    for e, end in [*((e, 200) for e in range(falls)), (200, 20)]:
        N[end - 14:end + 1, e, 7], N[end - 14:end + 1, e, 8] = np.sin(ramp), -np.cos(ramp)
        done[end, e] = True
    C = np.zeros((T, n, 3), np.float32)
    C[170:] = 1
    z = dict(next_state=N, action=r.normal(size=(T, n, 12)).astype(np.float32), command=C, done=done, terminated=done.copy(), time_out=np.zeros_like(done))
    if whole:
        z["state"] = np.concatenate([N[:1], N[:-1]])
        z["state"][1:][done[:-1]] = 0.5
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, metadata="{}", **z)


def test_the_cut_recording_gives_the_readers_own_windows(tmp_path):
    recording(tmp_path / "a.npz", 1, whole=True)
    x, why = g.falls_of([tmp_path / "a.npz"])
    s = g.O.Set()
    s.add(g.O.up.episodes(str(tmp_path / "a.npz")), "a", ("fall",))
    y = s.pack()["fall"]
    assert len(x["S"]) == 8 and all(np.array_equal(x[k], y[k]) for k in "SAT") and list(x["robot"]) == list(range(8)) and why == dict(command=8, start=1, neither=0)


def test_whole_run(tmp_path, monkeypatch, capsys):
    W = [("START", "START", 0), *((f"{x}{9400 + k}", x, k) for x in "ABC" for k in range(1, 7)), *((f"{x}{3700 + k}", x, k) for x in ("ON", "OFF") for k in range(1, 7))]
    root, t34, R = tmp_path / "exam", tmp_path / "t34", []
    for w, x, k in W:
        for f, seeds in g.FLOORS.values():
            for s in seeds:
                R.append(dict(name=f"{w}_hard_{f}_s{s}", walker=w, group=x, pair=k, floor=f, seed=s, sha256=w))
                recording(root / R[-1]["name"] / "trace.npz", s, whole=w == "START")
    (root / "list.json").write_text(json.dumps(dict(recordings=R)))
    (t34 / "logs/p2/t34_control_1222_1226/train").mkdir(parents=True)
    for w, x, _ in W:
        if x in "BC":
            (t34 / f"run_{w}").mkdir()
            (t34 / f"{w}.pt").write_text(w)
            (t34 / f"run_{w}/run_args.json").write_text(json.dumps(dict(world_model_checkpoint=dict(sha256=g.sha(t34 / f"{w}.pt")))))
            (t34 / f"logs/p2/t34_control_1222_1226/train/{w}.json").write_text(json.dumps(dict(policy_sha256=w, world_model=f"{w}.pt", run_dir=f"run_{w}")))
    for n in ("H24", "TA", "TB"):
        (tmp_path / n).write_text(n)
        monkeypatch.setitem(g.PINNED, n, g.sha(tmp_path / n)[:12])
    import go2_fixed_checks as fc
    import go2_g0_replay as rp
    monkeypatch.setattr(rp, "load_model", lambda f, *a: (Path(f).name, g.O.H, None, None))
    monkeypatch.setattr(fc, "replay", lambda sd, norm, S, A: np.zeros((5, len(S))))
    monkeypatch.setattr(g, "DRAWS", 200)

    def shown(sd, norm, x):                                                       # C models show half of every fall
        real = g.O.up.tilt(x["T"]) - g.O.up.tilt(x["S"][:, -1])
        return real * (.5 if sd.startswith("C") else .2), real
    monkeypatch.setattr(g, "tips", shown)
    a = ["read", "--exam", str(root), "--t34", str(t34), "--h24", str(tmp_path / "H24"), "--twin-a", str(tmp_path / "TA"), "--twin-b", str(tmp_path / "TB"), "--norm", "n", "--out", str(tmp_path / "o.json")]
    assert g.main(a) == 1 and "comes after it" in capsys.readouterr().out
    (root / "exam31.json").write_text("{}")
    assert g.main(a) == 0
    t, d = capsys.readouterr().out, json.loads((tmp_path / "o.json").read_text())
    assert "READING C, slippery: No sign that the gap opens again" in t and t.count("READING C, slippery") == t.count("READING") == 2 and d["slippery"]["falls"]["C9401"] == 16 and d["slippery"]["C"]["lines"]["1"] == pytest.approx([0, 0, 0])
    assert d["slippery"]["kept"]["C9401 | model of C9402"][0] == pytest.approx(.5) and "within 1.5 s after a new command 89 %" in t
    (t34 / "C9403.pt").write_text("another model")
    assert g.main([*a[:-1], str(tmp_path / "o2.json")]) == 1 and "is not the model its training read" in capsys.readouterr().out
