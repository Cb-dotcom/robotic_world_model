"""go2_own_data_read.py --dose on invented recordings, pools and models: the old output does not change, the new table, links to several fits folders (CPU)."""
import importlib.util
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest

import test_go2_own_data_pool as made
from test_go2_own_data_pool import P, night, run  # noqa: F401
import go2_own_data_read as R  # noqa: E402
import go2_same_moments as sm  # noqa: E402
import go2_start_own_falls as so  # noqa: E402
from test_go2_c0_check import ID  # noqa: E402
from test_go2_g0 import fake_go2_wm  # noqa: E402

OLD = "df5573f"                                                          # the readout of the three-seed test


def fit(folder, name, new, seed):
    d = folder / name
    (d / "stop").mkdir(parents=True)
    fake_go2_wm(d / "stop/wm_stop.pt", ID, seed=seed)
    (d / "stop/reload_ok").touch()
    (d / "wm.pt.pilot.json").write_text(json.dumps(dict(new_segments_sha256=P.sha256(new), draws_only=False)))


def with_recoveries(path):
    """A wobble to 30 degrees in rows 80 to 110 of every episode of 200 rows without a fall: calm for 50 rows on both sides."""
    with np.load(path) as f:
        z = {k: f[k] for k in f.files}
    a = np.radians(5 + 25 * np.sin(np.linspace(0, np.pi, 30)))
    for t, n in zip(*np.nonzero(z["time_out"])):
        z["next_state"][t - 199:t + 1, n, 6:9] = 0, np.sin(np.radians(5)), -np.cos(np.radians(5))
        z["next_state"][t - 119:t - 89, n, 7:9] = np.stack([np.sin(a), -np.cos(a)], 1)
        z["state"][t - 198:t + 1, n] = z["next_state"][t - 199:t, n]
    np.savez(path, **z)
    return str(path)


@pytest.fixture(scope="module")
def box(night, tmp_path_factory):  # noqa: F811
    d = tmp_path_factory.mktemp("box")
    made.ROWS = 200                                                      # test episodes long enough for a recovery
    try:
        tests = [with_recoveries(made.recording(d / w / "trace.npz", w, s)) for w, s in (("START", 7308), ("7101", 7202), ("s2", 914))]
    finally:
        made.ROWS = 100
    pools = d / "pools"
    assert run(night, pools, more=[x for t in tests for x in ("--test", t)]) == 0
    own = json.loads((pools / "arm2/new.json").read_text())
    label = lambda n: float((pools / "parts/tilted_own" / f"{n}.csv").read_text().strip().split(",")[-1]) > .5
    part, falls = {}, {}
    for arm, k in (("arm25", 2), ("arm50", 4)):                          # k falls of each walker; the s2 part does not matter here
        part[arm] = [n for w in R.WALKERS for n in [n for n in own["tilted"] if n.startswith(w) and label(n)][:k]] + [n for n in own["tilted"] if not label(n)][:3]
        (d / "dose" / arm).mkdir(parents=True)
        (d / "dose" / arm / "new.json").write_text(json.dumps(dict(own, tilted=part[arm])))
    (d / "dose/dose.json").write_text(json.dumps(dict(pools_sha256=P.sha256(pools / "pools.json"))))
    falls = {w: sum(label(n) for n in own["tilted"] if n.startswith(w)) for w in R.WALKERS}
    for i, (night_, arm, s) in enumerate((n, a, s) for n, s in (("first", 7601), ("second", 7602)) for a in ("own0", "own1", "own2")):
        fit(d / night_, f"{arm}_s{s}", pools / f"arm{arm[3]}/new.json", i + 1)
    for i, arm in enumerate(R.DOSE):
        fit(d / "third", f"{arm}_s7601", d / "dose" / f"arm{arm[3:]}" / "new.json", i + 11)
    for x in ("own1", "own2"):                                            # night6_dose.sh leaves the bare records of arms 1 and 2 beside its fits
        (d / "third" / f"{x}_s7601").mkdir()
        (d / "third" / f"{x}_s7601/wm.pt.pilot.json").write_text("{}")
    fake_go2_wm(d / "h24.pt", ID)
    np.savez(d / "norm.npz", **ID)
    return d, falls


@pytest.fixture
def scores(monkeypatch):
    """The two simulator comparisons are stand-ins; each number depends on the model."""
    def table(keys, h24):
        v = lambda i: dict(p=(int(sm.st.sha(h24)[:4], 16) % 100 + i) / 200, ci=[0.0, 0.5])
        return {c: {k: v(i + j) for i, k in enumerate(keys)} for j, c in enumerate(("sim", "model", "gap"))}

    def write(out, t):
        Path(out).mkdir(parents=True)
        (Path(out) / "same_moments.json").write_text(json.dumps(dict(table=t)))
    monkeypatch.setattr(sm, "score", lambda a: write(a.out, {"x0.30, before a fall": table(("own", "s2", "START"), a.h24)}))

    def main(argv):
        a = dict(zip(argv[1::2], argv[2::2]))
        write(a["--out"], {so.KINDS[0]: table(("own",), a["--h24"])})
        return 0
    monkeypatch.setattr(so, "main", main)


def read(tool, d, fits, out, *more):
    return tool.main(["--fits", str(fits), "--pools", str(d / "pools"), "--h24", str(d / "h24.pt"), "--norm", str(d / "norm.npz"), "--out", str(out),
                      "--same-moments", "m", "--start-own-falls", "o", "--tools", "t", *more])


def links(folder, *fits):
    folder.mkdir()
    for f in fits:
        (folder / f.name).symlink_to(f)
    return folder


def test_old_arms_give_the_same_bytes(box, scores, tmp_path, capsys):
    d, _ = box
    old = tmp_path / "old.py"
    old.write_bytes(subprocess.run(["git", "show", f"{OLD}:./go2_own_data_read.py"], cwd=Path(R.__file__).parent, capture_output=True, check=True).stdout)
    spec = importlib.util.spec_from_file_location("old_read", old)
    was = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(was)
    fits = links(tmp_path / "fits", *sorted((d / "first").iterdir()), *sorted((d / "second").iterdir()))       # two fits folders behind one folder of links
    said = []
    for name, tool, more in (("a", was, ()), ("b", R, ()), ("c", R, ("--dose", str(d / "dose")))):
        assert read(tool, d, fits, tmp_path / name, *more) == 0
        said.append(capsys.readouterr().out)
    assert said[0] == said[1] == said[2] and "READING arm 2" in said[0] and "own2_s7602" in said[0] and "HOW MUCH" not in said[0]
    text = [(tmp_path / x / "own_data.txt").read_bytes() for x in "abc"]
    assert text[0] == text[1] == text[2]
    js = [(tmp_path / x / "own_data.json").read_text() for x in "abc"]
    assert js[0].replace(P.sha256(old), "TOOL") == js[1].replace(P.sha256(R.__file__), "TOOL") == js[2].replace(P.sha256(R.__file__), "TOOL")    # only the hash of the tool itself


def test_dose_side_by_side_through_links(box, scores, tmp_path, capsys):
    d, falls = box
    fits = links(tmp_path / "fits", *sorted((d / "first").iterdir()), *sorted((d / "second").iterdir()), *sorted((d / "third").glob("own[25][05]_s7601")))
    assert read(R, d, fits, tmp_path / "out", "--dose", str(d / "dose")) == 0
    T = (tmp_path / "out/own_data.txt").read_text().splitlines()
    at = next(i for i, t in enumerate(T) if t.startswith("HOW MUCH OWN DATA, seed 7601"))
    assert not any(w in t for t in T for w in ("READING", "->", "PASS", "FAIL")) and len(T) == at + 13          # title, 2 x (head + 5 models)
    J = json.loads((tmp_path / "out/own_data.json").read_text())
    names = ["H24", "own1_s7601", "own25_s7601", "own50_s7601", "own2_s7601"]
    for k, w in enumerate(R.WALKERS):
        rows = T[at + 2 + 6 * k:at + 7 + 6 * k]
        assert [r.split()[0] for r in rows] == names and [int(r.split()[1]) for r in rows] == [0, 0, 2, 4, falls[w]]
        for n, r in zip(names, rows):
            assert r.split(" | ")[1] == "{:.2f} [{:.2f}, {:.2f}]".format(*J["numbers"][n][f"test|{w}"]["kept"])
            one = J["start_own_falls"][n] if w == "START" else J["alone"][n]["7101"]
            assert r.split(" | ")[5].startswith(f"{100 * one['sim']['p']:.0f} / {100 * one['model']['p']:.0f} /")
        assert len({r.split(" | ", 1)[1] for r in rows}) == 5                                                    # five different models were read
    assert any(t.startswith("  own2_s7602") for t in T)


def test_refusals(box, scores, tmp_path):
    d, _ = box
    third = sorted((d / "third").glob("own[25][05]_s7601"))
    first = [d / "first" / f"{x}_s7601" for x in ("own1", "own2")]
    fits = links(tmp_path / "a", *first, *third)
    with pytest.raises(SystemExit, match="own25_s7601 needs --dose"):
        read(R, d, fits, tmp_path / "x")
    other = tmp_path / "dose"
    (other / "arm25").mkdir(parents=True)
    (other / "arm25/new.json").write_text("{}")
    (other / "dose.json").write_bytes((d / "dose/dose.json").read_bytes())
    with pytest.raises(SystemExit, match="own25_s7601 was not fitted on these pools"):
        read(R, d, fits, tmp_path / "x", "--dose", str(other))
    (other / "dose.json").write_text('{"pools_sha256": "0"}')
    with pytest.raises(SystemExit, match="not made from these pools"):
        read(R, d, fits, tmp_path / "x", "--dose", str(other))
    with pytest.raises(SystemExit, match="of the same seed"):
        read(R, d, links(tmp_path / "b", *(d / "second" / f"{x}_s7602" for x in ("own1", "own2")), *third), tmp_path / "x", "--dose", str(d / "dose"))
    assert not (tmp_path / "x").exists()
