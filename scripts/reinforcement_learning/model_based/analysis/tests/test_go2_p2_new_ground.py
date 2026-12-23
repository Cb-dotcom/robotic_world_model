"""go2_p2_new_ground.py on made-up numbers and synthetic recordings. CPU. SIGNAL_TOOLS as in test_go2_signal_tests.py."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_go2_signal_tests import ID, L, TOOLS, e2e, folders, restore_go2_class, segments, st, traces  # noqa: E402,F401
if TOOLS:
    from test_go2_signal_tests import run  # noqa: F401
import go2_p2_new_ground as p2  # noqa: E402


def rows(strength, seed=0, n_ep=240, k=25, by_walker=False):
    """Made-up rows. 'heads' knows the large errors with the given strength; by_walker: errors come from two walkers and heads knows only them."""
    g = np.random.default_rng(seed)
    n, c = n_ep * k, np.repeat(np.arange(n_ep), k)
    walker = np.array([f"w{i % 6}" for i in c], object)
    big = g.random(n) < (np.where(c % 6 < 2, 0.25, 0.01) if by_walker else 0.08)
    v = lambda up=0.0: np.exp(g.normal(size=n) + up)                          # noqa: E731
    return dict(cluster=np.array([f"r{i % 6}/{i}" for i in c], object), walker=walker, age=np.tile(60 + 30 * np.arange(k), n_ep), since=np.tile(60 + 30 * np.arange(k), n_ep),
                heads=np.exp(0.1 * g.normal(size=n) + 3.0 * (c % 6 < 2)) if by_walker else v(strength * big), noise=v(), distance=v(),
                err_tilt=np.where(big, 9.0, 1.0) + 0.01 * g.random(n), err_vxy=np.ones(n), cue_tilt=g.random(n), cue_command=g.random(n))


def pair(h24, d6b, **k):
    a, b = rows(h24, 1, **k), rows(d6b, 2, **k)
    b.update({c: a[c] for c in ("cluster", "age", "since", "walker", "cue_tilt", "cue_command")})
    return dict(H24=a, D6b=b)


def test_the_prediction_is_read_from_the_difference_of_the_gains():
    r = p2.score(pair(0.0, 4.0), {"w5"})
    x = r["inside"]
    assert x["verdicts"] == dict(H24=dict.fromkeys(p2.SIGNALS, "NOT SHOWN"), D6b=dict(heads="FINDS MORE", noise="NOT SHOWN", distance="NOT SHOWN"))
    d = x["difference"]
    assert [d[s]["alone"]["verdict"] for s in p2.SIGNALS] == ["LARGER", "NOT SHOWN", "NOT SHOWN"] and d["heads"]["added"]["verdict"] == "LARGER"
    one = {n: x["models"][n]["signals"]["heads"]["alone"] for n in p2.MODELS}
    assert d["heads"]["alone"]["gain"] == pytest.approx(one["D6b"]["gain"] - one["H24"]["gain"])
    assert r["inside, new walkers only"]["episodes"] == 200 and x["episodes"] == 240 and r["outside"]["insufficient"] == "no row"
    assert p2.score(pair(4.0, 0.0), set())["inside"]["difference"]["heads"]["alone"]["verdict"] == "SMALLER"
    T = p2.text({"x0.30": r}, {"w5"})
    assert any(t.startswith("P2 x0.30, inside (main): heads: gain in D6b LARGER, D6b FINDS MORE, H24 NOT SHOWN") for t in T)


def test_the_bootstrap_repeats_the_pinned_interval_and_different_rows_are_refused():
    ds = pair(1.0, 3.0)
    m = np.ones(len(ds["H24"]["age"]), bool)
    y, al, _ = p2.alarms(ds["D6b"], m)
    cl = ds["D6b"]["cluster"]
    D, inv = st.t33.draw(cl, np.random.default_rng(st.t33.SEED))
    assert st.t33.ci(p2.boot_gain(al["heads"], al["simple"], y, D, inv)) == pytest.approx(st.compare(al["heads"], al["simple"], y, cl)["ci"])
    ds["D6b"]["age"] = ds["D6b"]["age"] + 30
    with pytest.raises(ValueError, match="different rows"):
        p2.score(ds, set())


def test_a_signal_that_only_knows_the_walker_does_not_win():
    ds = pair(0, 0, by_walker=True)
    x = p2.score(ds, set())["inside"]
    a = x["models"]["D6b"]["signals"]["heads"]["alone"]
    assert a["gain"] < 0.05 and x["verdicts"]["D6b"]["heads"] != "FINDS MORE" and "mix" in x["models"]["D6b"]["best_simple"]


@pytest.fixture
def p2_folders(folders, traces, tmp_path, monkeypatch):  # noqa: F811
    """Four T16 recordings with withheld lists in T23's prepare folder, and a D6b run with another normalizer."""
    import go2_round0_prepare as prep
    from test_go2_g0 import fake_go2_wm
    run_, args = folders
    mf = run_ / "launch_manifest.json"
    man = json.loads(mf.read_text())
    mp = Path(man["inputs"]["t16_prepare_manifest"]["path"])
    m = json.loads(mp.read_text())
    m.update(sources={}, source_order=[])
    for i, tag in enumerate(("f100k1", "f030k1", "f100k2", "f030k2")):
        p = traces(tmp_path / f"{tag}.npz", 40 + i, friction=0.3 if tag.startswith("f030") else None)
        with np.load(p) as z:
            tr, ck = {k: z[k] for k in z.files if k != "metadata"}, json.loads(str(z["metadata"]))["checkpoint_sha256"]
        eps = prep.episodes(tr["done"])
        kind = lambda n, e, fin: "unfinished" if not fin else "fall" if tr["terminated"][e, n] and not tr["time_out"][e, n] else "time_out"  # noqa: E731
        held = [dict(env=int(n), first=int(s), last=int(e), kind=kind(n, e, fin)) for n, s, e, fin in (eps[j] for j in sorted(prep.withheld_set(eps, 0.1, 101)))]
        w = mp.parent / tag / "withheld.json"
        w.parent.mkdir()
        w.write_text(json.dumps(held))
        m["sources"][tag] = dict(path=str(p), sha256=st.sha(p), checkpoint_sha256=ck)
        m["source_order"].append(dict(tag=tag, sub=tag))
        m["outputs"][f"{tag}_withheld_sha256"] = st.sha(w)
    mp.write_text(json.dumps(m))
    man["inputs"]["t16_prepare_manifest"]["sha256"] = st.sha(mp)
    mf.write_text(json.dumps(man))
    d6, norm = tmp_path / "d6b", {k: (v * 1.5 if k.endswith("std") else v + 0.1).astype(np.float32) for k, v in ID.items()}
    (d6 / "option1/run").mkdir(parents=True)
    np.savez(tmp_path / "d2_norm.npz", **norm)
    wm = fake_go2_wm(d6 / "option1/run/d6s_wm_seed2.pt", norm, seed=77)
    seg = segments(d6 / "data/segments", [f"r0_env{i:03d}_r00000" for i in range(40)])
    data = dict(sources=dict(r0=dict(sha256="1" * 64, checkpoint_sha256=ck)), outputs=dict(segments_manifest_sha256=st.sha(seg / "manifest.csv")))
    (d6 / "data/manifest.json").write_text(json.dumps(data))
    monkeypatch.setattr(p2, "D6B", dict(model=st.sha(wm), data=st.sha(d6 / "data/manifest.json"), norm=st.sha(tmp_path / "d2_norm.npz")))
    monkeypatch.setitem(st.t10.RULE, "cap", 1e9)                              # random weights: any noise size is allowed
    return d6, data, ck, [*args, "--d6b", str(d6), "--d6b-norm", str(tmp_path / "d2_norm.npz")]


@e2e
def test_end_to_end_and_the_bindings(p2_folders, tmp_path, capsys, monkeypatch):
    d6, data, ck, args = p2_folders
    seen, real = {}, p2.score

    def look(ds, known):
        seen.update(ds)
        return real(ds, known)
    monkeypatch.setattr(p2, "score", look)
    rc = p2.main([*args, "--out", str(tmp_path / "o")])
    text = capsys.readouterr().out
    assert rc == 0, text
    j = json.loads((tmp_path / "o" / "new_ground.json").read_text())
    assert j["known_walkers"] == [ck[:12]] and len(j["inputs"]) == 4 and set(j["results"]) == {"x0.30", "nominal"}
    a, b = seen["H24"], seen["D6b"]
    at = np.isfinite(a["cue_tilt"])
    assert np.allclose(a["cue_tilt"][at], b["cue_tilt"][at], atol=0.05) and np.allclose(a["cue_rotation"][at], b["cue_rotation"][at], atol=1e-4)
    assert not np.allclose(a["heads"][at], b["heads"][at]) and not np.allclose(a["distance"][at], b["distance"][at])   # physical cues equal, signals own
    assert p2.main([*args, "--out", str(tmp_path / "o")]) == 2
    # a T16 recording inside D6b's own data, then another model file: refused, nothing written
    data["sources"]["r0"]["sha256"] = j["inputs"][0]["sha256"]
    (d6 / "data/manifest.json").write_text(json.dumps(data))
    monkeypatch.setitem(p2.D6B, "data", st.sha(d6 / "data/manifest.json"))
    assert p2.main([*args, "--out", str(tmp_path / "o2")]) == 2 and "D6b training data" in capsys.readouterr().out
    monkeypatch.setitem(p2.D6B, "model", "0" * 64)
    assert p2.main([*args, "--out", str(tmp_path / "o2")]) == 2 and not (tmp_path / "o2").exists()
