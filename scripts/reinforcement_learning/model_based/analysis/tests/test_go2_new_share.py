"""--new-segments (own-data test): off = the trainer of 48c7dee draw for draw; on = 80 / 10 / 10 in every group, counted from the rows that the
loss gets, and the same startup updates whatever the new part is (CPU, synthetic data)."""
import importlib.util
import json
import subprocess

import numpy as np
import pytest
from test_go2_step_c_trainer import CLOSED, F, H, IDENT, MB, fit, hp, pool, torch  # noqa: F401
from test_go2_t25_fit_pair import write_segments

BEFORE = "48c7dee"
OLD_EPS = [(200, "walk"), (120, "fall"), (90, "fall"), (47, "fall"), (20, "fall"), (150, "rec@100"), (300, "walk")]
NEW = dict(a=[(400, "walk"), (150, "fallrec@120"), (170, "rec@90")], b=[(90, "walk"), (80, "walk"), (300, "fallrec@200")])


def make(folder, base, new):
    folder.mkdir()
    names = write_segments(folder / "segments", OLD_EPS + new)
    old, new_names = names[:len(OLD_EPS)], names[len(OLD_EPS):]
    (folder / "startup.json").write_text(json.dumps({"segments": old}))
    parts = {k: [n for n, (_, kind) in zip(new_names, new) if (kind == "walk") == (k == "calm")] for k in ("calm", "tilted")}
    (folder / "new.json").write_text(json.dumps(parts))
    for f in ("norm.npz", "init.pt"):
        (folder / f).write_bytes((base / f).read_bytes())
    return folder, parts


def test_off_is_the_trainer_before_the_option(pool, tmp_path):  # noqa: F811
    show = subprocess.run(["git", "-C", str(MB), "show", f"{BEFORE}:./go2_t16_horizon_pilot.py"], capture_output=True, text=True, check=True)
    (tmp_path / "before.py").write_text(show.stdout)
    spec = importlib.util.spec_from_file_location("before", tmp_path / "before.py")
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    w0, j0 = fit(pool, tmp_path / "old", CLOSED, module=old)
    w1, j1 = fit(pool, tmp_path / "new", CLOSED)
    assert all(torch.equal(w0[k], w1[k]) for k in w0)
    same = set(j0) - {"wall_s", "s_per_it", "log", "script_sha256"}
    assert {"starts_sha256", "draws_sha256"} <= same and {k: j0[k] for k in same} == {k: j1[k] for k in same}
    assert j1["new_draws"] is None


def test_shares_counted_from_the_rows(pool, tmp_path, monkeypatch):  # noqa: F811
    runs = {}
    for arm, new in NEW.items():
        folder, parts = make(tmp_path / arm, pool, new)
        segs = F.read_segments(folder / "segments", 45, 12, 0, 8, 1)[0]
        key = {tuple(v): (0 if n not in sum(parts.values(), []) else 1 if n in parts["calm"] else 2) for n, _, x, _ in segs for v in x[:, :2].tolist()}
        seen, real = [], F.LazyWindows.__getitem__
        monkeypatch.setattr(F.LazyWindows, "__getitem__", lambda self, ids: (lambda b: (seen.append(b), b)[1])(real(self, ids)))
        zero = torch.zeros(())
        monkeypatch.setattr(F.SystemDynamicsEnsemble, "compute_state_loss",
                            lambda self, head, s, a: (sum(p.sum() for p in head.parameters()) * 0, zero, zero, zero))
        _, j = fit(folder, tmp_path / f"out_{arm}", [*CLOSED, "--new-segments", str(folder / "new.json")], its=20, mbs=20, batch=64, load=False)
        monkeypatch.undo()
        got = {f: np.zeros(3) for f in (1, 4, 8, 24)}
        for b in seen:
            if b.shape[1] < H + 1 or b.shape[1] - H not in got or b.shape[0] != 64 * 56 // b.shape[1]:
                continue                                                     # a startup shape of another length
            kind = np.array([key[tuple(v)] for v in b[:, 0, :2].tolist()])
            got[b.shape[1] - H] += np.bincount(kind, minlength=3)
            g = b[torch.from_numpy(kind == 2)][:, H:, 6:9]
            assert (np.degrees(np.arccos(np.clip(-g[..., 2] / g.norm(dim=-1), -1, 1))) >= 10).any(1).all()       # a tilted target
        for f, v in got.items():
            assert j["new_draws"][str(f)][1:] == [*v[1:].astype(int), 0]
            v[0] = j["new_draws"][str(f)][0]                                 # startup windows of the same shape are counted in got, too: all old
            assert v.sum() > 1500 and np.abs(v / v.sum() - [.8, .1, .1]).max() < 0.025
        assert j["fall_share_expected"] == pytest.approx(sum(t["fall_windows"] for t in j["groups"].values()) / j["standard_draws"], rel=0.15)
        runs[arm] = j
    a, b = runs.values()
    assert a["startup_p"] == b["startup_p"] and a["startup_sha256"] == b["startup_sha256"] and all(
        a["groups"]["startup"][k] == b["groups"]["startup"][k] for k in ("updates", "windows", "rows", "fall_rows"))
    assert [a["groups"][str(f)]["updates"] for f in (1, 4, 8, 24)] == [b["groups"][str(f)]["updates"] for f in (1, 4, 8, 24)]


def test_refusals(pool, tmp_path):  # noqa: F811
    folder, parts = make(tmp_path / "a", pool, NEW["a"])
    run = lambda extra: fit(folder, tmp_path / "o", [*extra, "--new-segments", str(folder / "new.json"), "--draws-only"], load=False)
    with pytest.raises(SystemExit, match="needs --forecast-groups"):
        run([])
    (folder / "new.json").write_text(json.dumps(dict(calm=parts["calm"], tilted=[*parts["tilted"], "nobody"])))
    with pytest.raises(SystemExit, match="missing in the pool"):
        run(CLOSED)
    (folder / "new.json").write_text(json.dumps(dict(calm=parts["calm"], tilted=["s1"])))
    with pytest.raises(SystemExit, match="startup segment"):
        run(CLOSED)
    (folder / "new.json").write_text(json.dumps(dict(calm=parts["calm"], tilted=[])))
    with pytest.raises(SystemExit, match="no window"):
        run(CLOSED)


def test_launcher_gives_the_three_arms_the_same_options():
    from test_go2_step_c_trainer import options
    want = [*CLOSED, "--new-segments", "x.json"]
    assert options("own0", NEW="x.json") == options("own1", NEW="x.json") == options("own2", NEW="x.json") == want
    assert options("own2n", NEW="x.json") == CLOSED
    assert options("own25", NEW="x.json") == options("own50", NEW="x.json") == want
