"""go2_fresh_data.py on made-up numbers, a model that is exactly right, and synthetic run folders. CPU, from the repository root.
SIGNAL_TOOLS = folder with the pinned approvals scripts (list in go2_fresh_data.sh)."""
import json
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_go2_p3_endings import Tip, episode  # noqa: E402
from test_go2_signal_tests import ID, L, PerfectModel, fake_go2_wm, restore_go2_class, st, traces  # noqa: E402,F401
import go2_fresh_data as fd  # noqa: E402
from go2_multistage_prepare import prepare_multistage  # noqa: E402
import go2_t28_split as split  # noqa: E402

TOOLS = os.environ["SIGNAL_TOOLS"]
cf, sha = fd.cf, st.sha
hr, _, t24 = cf.old_tools(TOOLS)
sys.path[:0] = st.LIB


# ------------------------------------------------------------------ reading and numbers

def test_reading():
    r = fd.reading
    ok = [0.15] * 6
    assert r(ok, [0.01, 0.3], 20) == "FRESH DATA REPAIRS PART OF ITS FALLS" and r(ok, [0.01, 0.3], 19).startswith("NOT DECIDED (only 19")
    assert r([0.9, 0, 0.5, 0.5, 0.5, 0.5], [0.1, 0.6], 99) == r(ok, [0.0, 0.3], 99) == r([0.14] * 6, [0.1, 0.2], 99) == r([0.05] * 6, [0.01, 0.1], 99) == "NOT DECIDED"
    assert r([0.049] * 6, [0.01, 0.1], 99) == r([-0.3] * 6, [-0.4, -0.1], 99) == "NOT THE DATA"
    assert fd.warning(dict(falls=0.9, recoveries=0.1)) == fd.warning(dict(falls=None, recoveries=None)) == []
    assert "89 % of the real falls" in fd.warning(dict(falls=0.89, recoveries=0.0))[0] and "11 % of the real recoveries" in fd.warning(dict(falls=1.0, recoveries=0.11))[0]


def table(monkeypatch, old, mixed, n=40, seed=0):
    """n falls and 10 recoveries; every fall changes by about 30 deg; the model shows the share old / mixed of it."""
    g = np.random.default_rng(seed)
    kind, D = np.r_[np.full(n, fd.FALL), np.full(10, fd.RECOVERY)], np.r_[30 + g.normal(0, 5, n), np.full(10, np.nan)]
    base = dict(kind=kind, cluster=np.array([f"e{i}" for i in range(n + 10)], object), real=np.r_[np.full(n, 70.0), np.full(10, 25.0)], D8=D, D40=D)
    cols = {}
    for m in ("H24", *(f"{k} {b}" for k in ("Old", "Mixed") for b in fd.BLOCKS)):
        keep = {"H": old[0], "O": old[int(m[-1]) - 1], "M": mixed[int(m[-1]) - 1]}[m[0]]
        e = (keep - 1) * D[:, None] + g.normal(0, 3, (n + 10, 1)) + np.array([-1, -.5, 0, .5, 1])
        cols[m] = dict(e8=e, e40=e, err_40=e, err_50=np.nan_to_num(e), missed=D * 0, **{k: np.full(n + 10, 0.4) for k in ("tips", "healed", "stops", "stop_only")})
    kept = lambda m: float(1 + np.nanmean(cols[m]["e8"].mean(1)) / np.nanmean(D))
    monkeypatch.setattr(cf, "cell", lambda c, _: dict(n=n, kept={cf.T: {8: kept(c), 40: kept(c)}}, err8=0.5, missed=0.0))
    return base, cols, {m: m for m in cols}


def test_planted_gain_no_gain_and_one_bad_block(monkeypatch):
    old = [0.3] * 6
    r = fd.score(*table(monkeypatch, old, [0.6] * 6), None)
    assert r["reading"] == "FRESH DATA REPAIRS PART OF ITS FALLS" and r["mean"] == pytest.approx(0.3, abs=0.04) and r["ci"][0] < r["mean"] < r["ci"][1]
    assert r["models"]["Old 2"]["falls"]["kept8"]["v"] == pytest.approx(0.3, abs=0.05) and r["n"] == dict(falls=40, recoveries=10, walking=0) and r["episodes"] == 40
    assert r["models"]["H24"]["recoveries"]["tips"]["v"] == pytest.approx(0.4) and r["reach_45"] == dict(falls=1.0, recoveries=0.0)
    assert fd.score(*table(monkeypatch, old, old), None)["reading"] == "NOT THE DATA"
    r = fd.score(*table(monkeypatch, old, [0.9] * 5 + [0.2]), None)
    assert r["reading"] == "NOT DECIDED" and r["mean"] > 0.3 and r["blocks"][5] < 0
    assert fd.score(*table(monkeypatch, old, [0.6] * 6, n=19), None)["reading"].startswith("NOT DECIDED (only 19")
    base, cols, cells = table(monkeypatch, old, [0.6] * 6)
    monkeypatch.setattr(cf, "cell", lambda c, _: dict(n=40, kept={cf.T: {8: 0.5, 40: 0.5}}, err8=0.5, missed=0.0))
    with pytest.raises(st.Gate, match="go2_copy_falls"):
        fd.score(base, cols, cells, None)


def test_outcomes_ignore_the_stop_output_for_the_body():
    tilt, LG = np.full((3, 2, 50), 10.0), np.full((3, 2, 50), -1.0)
    tilt[0, 0, 20], tilt[1, :, 49], LG[1, 0, 3], LG[2, :, 7] = 45.0, 44.9, 0.1, 0.1
    o = fd.outcomes(tilt, LG)
    assert o["tips"].tolist() == [0.5, 0, 0] and o["healed"].tolist() == [1, 0, 1] and o["stops"].tolist() == [0, 0.5, 1] and o["stop_only"].tolist() == [0, 0.5, 1]


def test_a_model_that_is_exactly_right_keeps_all_and_tips_with_the_recording(monkeypatch):
    """The recordings follow the model's own rule, so one wrong row, action or start shows as an error."""
    sd, act = Tip(), lambda s, prev, cmd: np.tanh(s[:, :12] + 0.5 * prev + cmd[:, :1]).astype(np.float32)
    c, s_ = np.cos(np.radians(3.0)), np.sin(np.radians(3.0))
    sd.M, sd.B = np.zeros((45, 45), np.float32), PerfectModel.B.copy()
    sd.M[6, 6], sd.M[8, 8], sd.M[6, 8], sd.M[8, 6] = c, c, s_, -s_
    sd.B[:, 6:9] = 0
    eps = []
    for n, (rows, begin) in enumerate(((118, 98), (150, 134))):                 # ends at 60 and 48 deg
        e = episode(np.zeros(rows), "fall", n)
        e.feat[:] = e.feat[0]
        e.S[:, 6:9] = [0, 0, -1]
        for t in range(1, rows):
            e.A[t] = act(e.S[t - 1:t], e.A[t - 1:t], e.feat[t:t + 1, :3].astype(np.float32))[0]
            e.S[t] = e.S[t - 1] @ sd.M + e.A[t] @ sd.B
            if t < begin:                                                       # upright until here: the model cannot know when it begins
                e.S[t, 6:9] = [0, 0, -1]
        eps.append(e)
    eps.append(episode(np.zeros(81), "fall", 3))                                # one row too short
    ID64 = {k: np.asarray(v) for k, v in ID.items()}
    base, cols = fd.score_recording("r", eps, act, dict(H24=sd), ID64, L, t24, hr, None, dict(gate=True))
    x = cols["H24"]
    assert base["kind"].tolist() == [fd.FALL] * 2 and base["real"] == pytest.approx([60, 48], abs=0.01)
    # target row 40 of the window = L - 11: 30 and 18 deg; the 8 rows before it hold 24 and 18 deg of change, all after the start of the tilt
    assert base["D8"] == pytest.approx([24, 18], abs=0.01) and base["D40"] == pytest.approx([30, 18], abs=0.01)
    assert np.allclose(x["e8"][0], 0, atol=0.02)                                # first fall: tilting already when its own steps begin
    assert not np.allclose(x["e40"], 0, atol=5)                                 # 40 steps before, the robot was upright in the recording
    tilt = L.q.tilt_deg(st.roll(sd, L, act, eps, [(0, 68)], 50)[0][..., 6:9])
    assert x["tips"].tolist() == [1, 1] and tilt[0, 0, 0] == pytest.approx(3, abs=0.01)     # first imagined row = 50th before the end, one 3 deg turn


def test_kept_is_t26s_own_number(traces, tmp_path, monkeypatch):
    """T26's analyse() and stats() on the recording file against score_recording and score."""
    import torch
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)               # T26 asks for 8
    p = traces(tmp_path / "r.npz", 5, friction=0.3)
    np.savez(tmp_path / "norm.npz", **ID)
    wm = {m: str(fake_go2_wm(tmp_path / f"{m[0]}{m[-1]}.pt", ID, seed=i)) for i, m in enumerate(("H24", "Old 1", "Mixed 1"))}
    arr, _ = hr.analyse(wm, {"x0.30": [("r", str(p), "0")]}, str(tmp_path / "norm.npz"), t24)
    sds = {m: L.rp.load_model(f, str(tmp_path / "norm.npz"), "cpu")[0] for m, f in wm.items()}
    norm = {k: np.asarray(v, np.float32) for k, v in ID.items()}
    tr, meta = L.q.load(p)
    eps, has = L.gc.episodes_of(tr, norm, "r")
    act, _ = st.tc.make_policy("r", tr, meta, norm, has, "elu")
    opt = st.t33.load_opt(TOOLS)
    state = {}
    d = fd.score_recording("r", eps, act, sds, norm, L, t24, hr, opt.load_t31(str(Path(TOOLS) / "t31_rekap.py")), state)
    assert state["gate"]
    d[1].update({f"{m[:-1]}{b}": d[1][m] for m in ("Old 1", "Mixed 1") for b in fd.BLOCKS})      # three models are enough here
    d[1]["cell"].update({f"{m[:-1]}{b}": d[1]["cell"][m] for m in ("Old 1", "Mixed 1") for b in fd.BLOCKS})
    r = fd.score(*fd.join([d, d]), hr)
    assert r["n"]["falls"] == 6 and r["n"]["recoveries"] == 2 and r["n"]["walking"] > 0
    for m in wm:
        want = hr.stats(arr[m]["x0.30"]["fall"])[40]["h"]
        got = r["models"][m]["falls"]
        for h in (8, 40):
            assert got[f"kept{h}"]["v"] == pytest.approx(want[h]["c"], rel=1e-5)
        assert got["tilt_error_40"] == pytest.approx(want[40]["rmse"], rel=1e-4) and got["err8"] == pytest.approx(want[8]["rmse"] / want[8]["pers"], rel=1e-5)


# ------------------------------------------------------------------ run folders

def write(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(x))
    return p


def stage(run, name, *rels):
    write(run / "status" / f"{name}.json", dict(state="done", outputs={r: sha(run / r) for r in rels}))


@pytest.fixture
def runs(traces, tmp_path, monkeypatch):
    """The six run folders, with real pools (go2_multistage_prepare) and slices (go2_t28_split). seed -> recording."""
    real = split.write_slice
    seeds = iter(range(1, 999))

    def rec(path, friction=0.3):
        s = next(seeds)
        path.parent.mkdir(parents=True, exist_ok=True)
        with np.load(traces(path, s, friction=friction)) as z:
            a = {k: z[k] for k in z.files}
        meta = json.loads(str(a["metadata"]))
        meta.update(seed=s, num_envs=16, num_steps=330)
        if friction:
            meta["friction_shift"] = dict(factor=friction, verified=True)
        else:
            meta.pop("friction_shift", None)
        a["metadata"] = np.array(json.dumps(meta))
        np.savez(path, **a)
        return path
    base = {n: tmp_path / f"wt/{n}/logs/p2/{n}_run" for n in ("a18", "a19", "a23", "a28", "a32", "old")}
    s2 = []
    for i, f in enumerate((None, 0.3)):                                         # T16's pool: another policy, by its recorded hash
        p = rec(tmp_path / f"in/s2_{i}.npz", f)
        with np.load(p) as z:
            a = {k: z[k] for k in z.files}
        a["metadata"] = np.array(json.dumps(dict(json.loads(str(a["metadata"])), checkpoint_sha256="b" * 64)))
        np.savez(p, **a)
        s2.append((f"s{i}", f"s{i}", p))
    prepare_multistage(s2, tmp_path / "in/t16", frac=0.3, normalizer=None)
    np.savez(tmp_path / "in/norm.npz", **ID)
    pol = tmp_path / "actor.pt"
    inputs = dict(start_policy=pol, h24_model=Path(fake_go2_wm(tmp_path / "in/h24.pt", ID, seed=0)), t16_norm=tmp_path / "in/norm.npz", t16_prepare_manifest=tmp_path / "in/t16/manifest.json")
    inputs = {k: dict(path=str(v), sha256=sha(v)) for k, v in inputs.items()}

    def model(run, r, pool, cal, seed, fit):
        raw, wm = run / f"refit/r{r}/wm.pt", run / f"retrain/r{r}/run/t19u_wm.pt"
        for p, s in ((raw, seed), (wm, seed + 100)):
            p.parent.mkdir(parents=True, exist_ok=True)
            fake_go2_wm(p, ID, seed=s)
        man = json.loads((pool / "manifest.json").read_text())
        write(Path(str(raw) + ".pilot.json"), dict({k: 1 for k in fd.FIT_KEYS}, init_sha256=inputs["h24_model"]["sha256"], norm_sha256=inputs["t16_norm"]["sha256"],
                                                   seed=fit, startup_segments_sha256=man["outputs"]["startup_json_sha256"]))
        write(wm.parent / "option1.json", dict(wm_sha256=sha(raw), chosen_w=10.0, calibration_sha256=cal))
        return [f"refit/r{r}/wm.pt", f"refit/r{r}/wm.pt.pilot.json"], [f"retrain/r{r}/run/t19u_wm.pt", f"retrain/r{r}/run/option1.json"]
    rels = dict(a18=["probe", "batch"], a19=["r1/probe"], a23=["r1/probe", "r1/batch"])
    for n, names in rels.items():
        for x in names:
            rec(base[n] / f"record/{x}.npz")
        stage(base[n], "record", *(f"record/{x}.npz" for x in names))
    for j, n in enumerate(("a28", "a32")):
        run, out = base[n], dict(record=[], split=[], prepare=[], refit=[], retrain=[])
        for b in (1, 2, 3):
            f = {k: rec(run / f"record/r{b}/{k}.npz", None if k == "nominal" else 0.3) for k in ("probe", "batch", "nominal", "calibration")}
            out["record"] += [f"record/r{b}/{k}.npz" for k in f]
            d, sl = run / f"split/r{b}", {}
            d.mkdir(parents=True)
            for role, src, ids in (("shared", "batch", range(0, 8)), ("shift_rest", "batch", range(8, 16)), ("nominal_half", "nominal", range(0, 8))):
                sl[role] = real(f[src], list(ids), d / f"{role}.npz", role, b)
            write(d / "provenance.json", dict(slices=sl))
            out["split"].append(f"split/r{b}/provenance.json")
            pool = run / f"prepare/r{b}M/data"
            pool.parent.mkdir(parents=True)
            prepare_multistage([*s2, ("o1", "o1", d / "shared.npz"), ("o2", "o2", d / "nominal_half.npz")], pool, frac=0.3, normalizer=None)
            out["prepare"].append(f"prepare/r{b}M/data/manifest.json")
            for k, v in zip(("refit", "retrain"), model(run, f"{b}M", pool, sha(f["calibration"]), 10 * j + b, 50 + 3 * j + b)):
                out[k] += v
        for k, v in out.items():
            stage(run, k, *v)
    run, out = base["old"], dict(refit=[], retrain=[])
    (run / "prepare/pool").mkdir(parents=True)
    prepare_multistage(s2, run / "prepare/pool/data", frac=0.3, normalizer=None)
    for b in fd.BLOCKS:
        for k, v in zip(out, model(run, f"{b}B", run / "prepare/pool/data", "9" * 64, 30 + b, 50 + b)):
            out[k] += v
    stage(run, "prepare", "prepare/pool/data/manifest.json")
    for k, v in out.items():
        stage(run, k, *v)
    for n in ("a28", "a32", "old"):
        write(base[n] / "launch_manifest.json", dict(inputs=inputs))
    for k, v in dict(START=sha(pol)[:12], H24=inputs["h24_model"]["sha256"][:12], NORM=inputs["t16_norm"]["sha256"][:12], T28=str(base["a28"]), T32=str(base["a32"]),
                     OLD=str(base["old"]), RECORDED={n: str(base[n]) for n in ("a18", "a19", "a23", "a28", "a32")}).items():
        monkeypatch.setattr(fd, k, v)
    return base


def edit(run, name, rel, change):
    """Change a recorded JSON file and record its new hash."""
    j = json.loads((run / rel).read_text())
    change(j)
    write(run / rel, j)
    s = json.loads((run / f"status/{name}.json").read_text())
    s["outputs"][rel] = sha(run / rel)
    write(run / f"status/{name}.json", s)


def test_end_to_end_and_what_is_refused(runs, tmp_path, capsys, monkeypatch):
    go = lambda n: (fd.main(["--tools", TOOLS, "--out", str(tmp_path / n)]), capsys.readouterr().out)
    real, first = fd.score_recording, []

    def once(name, eps, *a):                                                    # the first recording is scored, the others repeat its rows (time)
        if not first:
            first.append(real(name, eps, *a))
        base, cols = first[0]
        return dict(base, cluster=np.array([f"{name}/{c.split('/', 1)[1]}" for c in base["cluster"]], object)), cols
    monkeypatch.setattr(fd, "score_recording", once)
    rc, text = go("o")
    assert rc == 0, text
    j = json.loads((tmp_path / "o/fresh_data.json").read_text())
    why = {x["name"]: x["left_out"] for x in j["recordings"]}
    used = [n for n, w in why.items() if w is None]
    assert used == ["a18 probe", "a18 batch", "a19 r1/probe", "a23 r1/probe", "a23 r1/batch", *(f"{r} r{b}/probe" for r in ("a28", "a32") for b in (1, 2, 3))]
    assert why["a28 r2/batch"] == why["a28 r2/nominal"] == "training data of Mixed 2" and why["a32 r1/calibration"] == "set the stop output of Mixed 4"
    assert len(j["models"]) == 13 and j["results"]["n"]["falls"] == 3 * len(used) and j["results"]["n"]["recoveries"] == len(used)
    assert text.count("START's falls") and "FRESH DATA READING (EXPLORATORY):" in text and "WARNING: only " in text
    assert (tmp_path / "o/fresh_data.txt").read_text().startswith("WARNING") and j["pools"]["Old 3"] == {}
    # the pool counts, from the segment files themselves
    m, pool = j["pools"]["Mixed 5"], runs["a32"] / "prepare/r2M/data/segments"
    for floor, tag in (("x0.30", "o1"), ("nominal", "o2")):
        seg = [p.read_text().splitlines() for p in pool.glob(f"{tag}_env*.csv")]
        fell = [len(s) for s in seg if float(s[-1].split(",")[-1]) > 0.5]
        assert (m[floor]["falls"], m[floor]["falls_56"], m[floor]["falls_82"]) == (len(fell), sum(r >= 56 for r in fell), sum(r >= 82 for r in fell))
        assert (m[floor]["walking_episodes"], m[floor]["walking_rows"]) == (len(seg) - len(fell), sum(map(len, seg)) - sum(fell)), "manifest counts"
    assert go("o")[0] == 2 and go("sealed_x")[0] == 2

    def refused(what, name, rel, change):
        keep = {f: (runs[name] / f).read_bytes() for f in (rel, f"status/{what}.json")}
        edit(runs[name], what, rel, change)
        rc, t = go("bad")
        assert rc == 2 and not (tmp_path / "bad").exists(), t
        for f, b in keep.items():
            (runs[name] / f).write_bytes(b)
        return t
    assert "fit settings" in refused("refit", "a28", "refit/r2M/wm.pt.pilot.json", lambda x: x.update(iterations=2))
    assert "ONLY 5 OF 6" in refused("refit", "old", "refit/r4B/wm.pt.pilot.json", lambda x: x.update(startup_segments_sha256="0" * 64))
    assert "START data in the Old pool" in refused("prepare", "old", "prepare/pool/data/manifest.json", lambda x: x["sources"]["s1"].update(checkpoint_sha256=fd.START))
    # a slice that is not traced back to its recording must not let that recording pass as unused
    assert "Mixed 1: its training recordings are not found" in refused("split", "a28", "split/r1/provenance.json", lambda x: x["slices"]["shared"].update(source_sha256="0" * 64))
    shutil.copy(runs["old"] / "retrain/r1B/run/t19u_wm.pt", runs["old"] / "retrain/r6B/run/t19u_wm.pt")
    rc, t = go("bad")
    assert rc == 2 and "ONLY 5 OF 6" in t and "r6B" in t
    (runs["old"] / "status/retrain.json").unlink()
    assert "ONLY 0 OF 6" in go("bad")[1]
