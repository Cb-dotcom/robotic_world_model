"""Own-falls family: the pools, the within-stratum sampler (--new-falls) and its draws, on small invented data (CPU). That the trainer without the option is the
old one, draw for draw and weight for weight, is tested in test_go2_new_share.py and test_go2_step_c_trainer.py against older commits, and here with the new part."""
import json
import shutil

import numpy as np
import pytest

from test_go2_own_data_dose import dose  # noqa: F401
from test_go2_own_data_pool import P, night, pools  # noqa: F401
from test_go2_step_c_trainer import F, H, MB, fit, hp, options, pool, torch  # noqa: F401
from test_go2_new_share import OLD_EPS, make
import go2_family_draws as draws  # noqa: E402
import go2_own_falls_family as fam  # noqa: E402


@pytest.fixture(scope="module")
def family(night, dose):  # noqa: F811
    was, fam.FEW = fam.FEW, 1                                            # the invented pools have few falls
    assert fam.main(["make", "--dose", str(dose), "--out", str(night / "family")]) == 0
    yield night / "family"
    fam.FEW = was


def tilted(d, arm):
    return set(json.loads((d / arm / "new.json").read_text())["tilted"])


def test_arms(pools, dose, family, capsys):  # noqa: F811
    assert fam.main(["check", "--out", str(family)]) == 0 and "FAMILY POOLS OK" in capsys.readouterr().out
    fell = {f.stem for f in (pools / "parts").glob("tilted_*/*.csv") if np.loadtxt(f, delimiter=",")[-1, -1] > .5}
    fall = {a: tilted(family, a) & fell for a in fam.ARMS}
    rest = {a: tilted(family, a) - fell for a in fam.ARMS}
    parent = {a: set(json.loads((pools / a / "new.json").read_text())["tilted"]) for a in ("arm1", "arm2")}
    assert tilted(family, "e0") == parent["arm1"] and tilted(family, "e5") == parent["arm2"]                    # e0, e5 = the pools of own1, own2
    assert all(rest[a] == rest["e5"] for a in fam.ARMS[1:]) and rest["e0"] == parent["arm1"] - fell and fall["e1"] == fall["e0"]
    assert fall["e4"] == {n for n in tilted(dose, "arm25") if not n.startswith("s2s")} & fell
    assert not fall["e2"] & fall["e2b"] and fall["e2"] | fall["e2b"] == fall["e3"] <= fall["e4"] < fall["e5"]
    for a, k in (("e2", 1), ("e2b", 1), ("e3", 2)):
        assert [sum(n.startswith(w) for n in fall[a]) for w in fam.OWN] == [k, k]


def test_check_finds_changes(pools, family, tmp_path, capsys):  # noqa: F811
    def broken(change, rehash=True):
        d = tmp_path / f"{change.__name__}{rehash}"
        shutil.copytree(family, d, symlinks=True)
        change(d)
        if rehash:
            p = json.loads((d / "family.json").read_text())
            (d / "family.json").write_text(json.dumps(dict(p, files=fam.digests(d))))
        assert fam.main(["check", "--out", str(d)]) == 1
        return capsys.readouterr().out

    def swap(d):
        (d / "e2/new.json").write_bytes((d / "e2b/new.json").read_bytes())

    def other_file(d):                                                       # the right name on another episode
        a, b = sorted((d / "e2/segments").glob("START*.csv"))[:2]
        a.unlink()
        a.symlink_to(b.resolve())

    def test_source(d):
        m = json.loads((d / "e5/manifest.json").read_text())
        m["sources"]["START7307"] = json.loads((pools / "pools.json").read_text())["test"][0]
        (d / "e5/manifest.json").write_text(json.dumps(m))
    assert "a file of the arms changed" in broken(swap, False)
    assert "e2: other files than planned" in broken(swap) and "e2: other files than planned" in broken(other_file)
    assert "e5: a test recording" in broken(test_source)


NEW = dict(few=[(400, "walk"), (150, "fallrec@120"), (170, "rec@90")],
           many=[(400, "walk"), (150, "fallrec@120"), (90, "fallrec@60"), (300, "fallrec@200"), (170, "rec@90"), (170, "rec@120")])


def test_same_share_of_fall_windows_counted_from_the_rows(pool, tmp_path, monkeypatch):  # noqa: F811
    runs = {}
    for arm, new in NEW.items():
        folder, parts = make(tmp_path / arm, pool, new)
        kind = {f"s{i}": k for i, (_, k) in enumerate(OLD_EPS + new) if i >= len(OLD_EPS)}
        segs = F.read_segments(folder / "segments", 45, 12, 0, 8, 1)[0]
        where = {tuple(v): (n, i) for n, _, x, _ in segs for i, v in enumerate(x[:, :2].tolist())}
        length = {n: k for n, k, _, _ in segs}
        seen, real = [], F.LazyWindows.__getitem__
        monkeypatch.setattr(F.LazyWindows, "__getitem__", lambda self, ids: (lambda b: (seen.append(b), b)[1])(real(self, ids)))
        zero = torch.zeros(())
        monkeypatch.setattr(F.SystemDynamicsEnsemble, "compute_state_loss", lambda self, head, s, a: (sum(p.sum() for p in head.parameters()) * 0, zero, zero, zero))
        _, j = fit(folder, tmp_path / f"out_{arm}", options("e2", NEW=str(folder / "new.json")), its=20, mbs=20, batch=64, load=False)
        monkeypatch.undo()
        got = {f: np.zeros(3, int) for f in (1, 4, 8, 24)}                     # calm, recovery, fall
        for b in seen:
            f = b.shape[1] - H
            if f not in got or b.shape[0] != 64 * 56 // b.shape[1]:
                continue
            for row in b:
                n, first = where[tuple(row[0, :2].tolist())]
                if n not in kind:
                    continue
                g = row[H:, 6:9]
                deg = np.degrees(np.arccos(np.clip(-g[:, 2] / g.norm(dim=-1), -1, 1)))
                if kind[n] == "walk":
                    got[f][0] += 1
                    continue
                assert float(deg.max()) >= 10
                if kind[n].startswith("fall"):
                    assert first + H + f - 1 >= length[n] - 25                    # a target row among the last 25 rows
                got[f][2 if kind[n].startswith("fall") else 1] += 1
        for f, v in got.items():
            n = j["new_draws"][str(f)]
            assert n[3] == 0 and [n[1], n[2], n[4]] == v.tolist()
            assert abs(n[4] / sum(n) - 0.05) < 0.015 and abs(n[2] / sum(n) - 0.05) < 0.015 and abs(n[0] / sum(n) - 0.8) < 0.025
        runs[arm] = j
    a, b = runs.values()
    assert a["fall_share_group"] == pytest.approx(b["fall_share_group"], abs=1e-12) and all(v > 0.05 for v in a["fall_share_group"].values())
    assert a["startup_sha256"] == b["startup_sha256"] and all(a["groups"][k]["updates"] == b["groups"][k]["updates"] for k in a["groups"])


def test_off_draws_and_learns_as_before(pool, tmp_path):  # noqa: F811
    """The commit before the option (09bd384), own-data arm with a new part: same weights, same draws, same record."""
    import importlib.util
    import subprocess
    show = subprocess.run(["git", "-C", str(MB), "show", "09bd384:./go2_t16_horizon_pilot.py"], capture_output=True, text=True, check=True)
    (tmp_path / "before.py").write_text(show.stdout)
    spec = importlib.util.spec_from_file_location("before", tmp_path / "before.py")
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    folder, _ = make(tmp_path / "p", pool, NEW["many"])
    extra = options("own2", NEW=str(folder / "new.json"))
    assert "--new-falls" not in extra
    w0, j0 = fit(folder, tmp_path / "old", extra, module=old, its=3, mbs=8)
    w1, j1 = fit(folder, tmp_path / "new", extra, its=3, mbs=8)
    assert all(torch.equal(w0[k], w1[k]) for k in w0)
    same = set(j0) - {"wall_s", "s_per_it", "log", "script_sha256"}
    assert {"draws_sha256", "new_draws", "groups", "fall_share_expected"} <= same and {k: j0[k] for k in same} == {k: j1[k] for k in same}
    w2, j2 = fit(folder, tmp_path / "on", [*extra, "--new-falls", "0.05"], its=3, mbs=8)
    assert j2["draws_sha256"] != j1["draws_sha256"] and any(not torch.equal(w1[k], w2[k]) for k in w1)


def test_refusals_and_options(pool, tmp_path):  # noqa: F811
    folder, parts = make(tmp_path / "a", pool, [(400, "walk"), (170, "rec@90")])                                       # no new fall
    extra = options("e5", NEW=str(folder / "new.json"))
    assert all(options(a, NEW="x") == [*options("own2", NEW="x"), "--new-falls", "0.05"] for a in fam.ARMS)
    with pytest.raises(SystemExit, match="no window"):
        fit(folder, tmp_path / "o", [*extra, "--draws-only"], load=False)
    for bad in (["--new-falls", "0.1"], ["--new-falls", "0"]):
        with pytest.raises(SystemExit, match="share between"):
            fit(folder, tmp_path / "o", [*extra, *bad, "--draws-only"], load=False)
    with pytest.raises(SystemExit, match="needs --new-segments"):
        fit(folder, tmp_path / "o", [*options("closed"), "--new-falls", "0.05", "--draws-only"], load=False)


def test_draws_of_the_family(pool, family, tmp_path, capsys, monkeypatch):  # noqa: F811
    monkeypatch.setattr(draws, "LIMIT", 0.10)                                                                     # 600 updates instead of 6,000, most of them startup
    args = ["--family", str(family), "--seed", "3", "--h24", str(pool / "init.pt"), "--norm", str(pool / "norm.npz"), "--iterations", "30"]
    assert draws.main([*args, "--arms", "e0 e2 e5", "--out", str(tmp_path / "d")]) == 0
    s = json.loads((tmp_path / "d/shares.json").read_text())
    assert s["ok"] and s["arms"] == "e0 e2 e5" and "SHARES OK" in capsys.readouterr().out and s["seed"] == 3
    r = {k: dict(v) for k, v in s["runs"].items()}
    assert r["e2"]["drawn_new_falls"]["1"][0] == 2 and r["e2"]["drawn_new_falls"]["1"][1] > 3 * r["e5"]["drawn_new_falls"]["1"][1]     # few falls are repeated
    for v in r.values():
        v["startup_sha256"] = "x"
    assert draws.table(r)[1] == []
    r["e2"]["new_draws"]["8"] = [800, 100, 40, 0, 60]
    r["e5"]["fall_share_group"] = dict(r["e5"]["fall_share_group"], **{"4": 0.07})
    bad = "; ".join(draws.table(r)[1])
    assert "e2, group 8: fall windows 0.0600, planned 0.0500" in bad and "e5: group 4 0.07" in bad
