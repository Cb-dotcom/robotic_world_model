"""A1 / A3 (go2_copy_falls.py) on synthetic recordings and fake library models. GO2_COPY_TOOLS = the folder with the pinned
t24 / t25 / t26 tools and test_t24_fall_replay.py (approvals branch). Run from the worktree root, CPU."""
import json, os, sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
TOOLS = Path(os.environ["GO2_COPY_TOOLS"])
for p in (str(HERE.parents[1]), str(HERE.parent), str(HERE), str(TOOLS)):
    if p not in sys.path:
        sys.path.insert(0, p)
pytest.importorskip("rsl_rl.modules")
import torch  # noqa: E402

import fit_world_model_go2_pilot_segments as F  # noqa: E402
import go2_copy_falls as cf  # noqa: E402
import go2_t16_horizon_pilot as hp  # noqa: E402
from go2_multistage_prepare import prepare_multistage  # noqa: E402
from test_go2_c0_check import ID  # noqa: E402
from test_go2_g0 import fake_go2_wm, restore_go2_class  # noqa: E402,F401
from test_t24_fall_replay import run, trace, write  # noqa: E402,F401

sha = cf.sha256


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)          # the old tools ask for 8


def recording(path, seed, friction, name, ends):
    """10 envs x 260 rows; ends: fall row per env (env 9 starts mid-episode, without a physical reset); others time out."""
    from test_c0_battery import random_trace
    T, N = 260, 10
    tr = random_trace(T=T, N=N, falls=[(r, n) for n, r in ends.items()], timeouts=[(255, n) for n in range(N) if n not in ends], seed=seed)
    g = np.random.default_rng(seed)
    st, nx, done = tr["state"], tr["next_state"], tr["done"]
    st[..., 6:9] = np.array([0, 0, -1], np.float32) + 0.02 * g.normal(size=st[..., 6:9].shape)
    for n, r in ends.items():                                              # the last 30 rows tip over
        a = np.radians(np.linspace(0, 60, min(30, r + 1)))
        st[r + 1 - len(a):r + 1, n, 6:9] = np.stack([np.sin(a), 0 * a, -np.cos(a)], -1)
    nx[:-1][~done[:-1]] = st[1:][~done[:-1]]
    for n, r in ends.items():
        nx[r, n, 6:9] = [np.sin(1.1), 0, -np.cos(1.1)]
    tr["contact"] = np.zeros((T, N, 8), np.float32)
    tr["termination_observation"] = tr["terminated"][..., None].astype(np.float32)
    tr["previous_action"] = np.zeros((T, N, 12), np.float32)
    step = np.ones((T, N), np.int64)
    step[0, 9] = 40
    for t in range(1, T):
        step[t] = np.where(done[t - 1], 1, step[t - 1] + 1)
    tr["episode_step"] = step
    meta = json.loads(str(tr["metadata"]))
    meta.update(checkpoint=f"/x/{name}.pt", checkpoint_sha256=name * 8, **(dict(friction_shift=dict(factor=friction)) if friction != 1 else {}))
    tr["metadata"] = np.array(json.dumps(meta))
    np.savez(path, **tr)
    return path


ENDS = {0: 200, 1: 99, 2: 43, 3: 28, 4: 69, 5: 119, 6: 81, 7: 50, 9: 35}           # fall rows; episode rows = +1, + 1 reset row but env 9


@pytest.fixture
def world(run, tmp_path):  # noqa: F811
    """The T24 test's run folder plus T16's pool, the block-1 pool, two old models and one Mixed launch."""
    recs = [("f100k1", recording(tmp_path / "a.npz", 1, 1.0, "model_50", ENDS)), ("f030k1", recording(tmp_path / "b.npz", 2, 0.3, "model_50", ENDS)),
            ("o1", recording(tmp_path / "c.npz", 3, 0.3, "policy_9", {(n + 1) % 9 if n < 9 else 9: r for n, r in ENDS.items()}))]
    t16 = tmp_path / "t16data"
    prepare_multistage([(t, t, p) for t, p in recs[:2]], t16, frac=0.3, normalizer=None)
    pool = run / "prepare/r1/data"
    pool.parent.mkdir(parents=True)
    prepare_multistage([(t, t, p) for t, p in recs], pool, frac=0.3, normalizer=None)
    man = json.loads((run / "launch_manifest.json").read_text())
    old = json.loads(Path(man["inputs"]["t16_prepare_manifest"]["path"]).read_text())
    p = write(tmp_path / "in/t16man.json", dict(json.loads((t16 / "manifest.json").read_text()), probes=old["probes"]))
    man["inputs"]["t16_prepare_manifest"] = dict(path=str(p), sha256=sha(p))
    write(run / "launch_manifest.json", man)
    write(run / "status/prepare.json", dict(state="done", outputs={f"prepare/r1/data/{f}": sha(pool / f) for f in ("manifest.json", "segments/manifest.csv")}))
    mixed = tmp_path / "mixed"
    outs = {}
    for rel, src in (("retrain/r1M/run/t19u_wm.pt", None), ("prepare/r1M/data/manifest.json", t16 / "manifest.json")):
        (mixed / rel).parent.mkdir(parents=True)
        fake_go2_wm(mixed / rel, ID, seed=21) if src is None else (mixed / rel).write_bytes(src.read_bytes())
        outs[rel] = sha(mixed / rel)
    for st in ("retrain", "prepare"):
        write(mixed / f"status/{st}.json", dict(state="done", outputs=outs))
    old_argv, sys.argv = sys.argv, ["x", "--data", str(pool / "segments"), "--startup-segments", str(pool / "startup.json"), "--norm", man["inputs"]["t16_norm"]["path"],
                                    "--init", man["inputs"]["h24_model"]["path"], "--output", str(tmp_path / "ref/wm.pt"), "--forecast", "24", "--iterations", "5",
                                    "--num-mini-batches", "4", "--mini-batch-size", "64", "--lr", "1e-4", "--seed", "3", "--device", "cpu", "--draws-only"]
    hp.main()
    sys.argv = old_argv
    write(run / "refit/r1/wm.pt.pilot.json", (tmp_path / "ref/wm.pt.pilot.json").read_text())
    return dict(run=run, pool=pool, tmp=tmp_path, man=man, mixed=mixed,
                old={n: (str(fake_go2_wm(tmp_path / f"{n}.pt", ID, seed=30 + i)), sha(tmp_path / f"{n}.pt")) for i, n in enumerate(("T16", "H8"))})


def counts(pool, tags):
    """Independent count from the segment files: (falls, of >= 82 rows, of 40-55 rows)."""
    rows = [len(p.read_text().splitlines()) for p in (pool / "segments").glob("*_env*.csv")
            if p.name.split("_env")[0] in tags and float(p.read_text().splitlines()[-1].split(",")[-1]) > 0.5]
    return len(rows), sum(r >= 82 for r in rows), sum(40 <= r <= 55 for r in rows)


def test_hidden_is_what_the_fitters_windows_leave_out(tmp_path):
    z, o = (lambda d: torch.zeros(1, 1, d)), (lambda d: torch.ones(1, 1, d))
    for reset in (True, False):
        for n in range(3, 90):
            x = np.zeros((n, 66), np.float32)
            x[:, 0] = np.arange(n)                                          # row number; last row = the fall row
            x[-1, -1] = 1
            segs, last = [("s", n, x, 1)], set()
            if n >= 56:
                w = F.build_segment_windows(segs, 45, 12, 8, 1, 32, 24, "cpu", z(45), o(45), z(12), o(12), lazy=True, skip_short=[])
                last |= set(w[torch.arange(w.shape[0])][:, 32:, 0].reshape(-1).tolist())
            if reset:
                for (h, f), w in F.build_startup_groups(segs, ["s"], 45, 12, 32, 8, "cpu", z(45), o(45), z(12), o(12)).items():
                    last |= set(w[torch.arange(w.shape[0])][:, h:, 0].reshape(-1).tolist())
            assert (n - 1 in last) is not cf.hidden(n, reset), (n, reset)
    assert [cf.bin_of(n) for n in (3, 39, 40, 55, 56, 81, 82, 900)] == ["<40", "<40", "40-55", "40-55", "56-81", "56-81", ">=82", ">=82"]


def test_a3_counts_and_total_check(world, tmp_path, monkeypatch, capsys):
    n, x = counts(world["pool"], ["f100k1"]), counts(world["pool"], ["f030k1", "o1"])
    want = {"nominal": n[:2], "x0.30": x[:2]}
    assert want["nominal"][0] >= 4                                          # some falls are withheld, most are not
    args = ["a3", "--run", str(world["run"]), "--tools", str(TOOLS), "--out"]
    assert cf.main(args + [str(tmp_path / "o")]) == 3 and not (tmp_path / "o").exists()        # not T25's totals
    monkeypatch.setattr(cf, "FALLS", want)
    capsys.readouterr()
    assert cf.main(args + [str(tmp_path / "o")]) == 0
    j = json.loads((tmp_path / "o/a3.json").read_text())
    assert [s["walker"] for s in j["sources"]] == ["model_50 model_", "model_50 model_", "policy_9 policy"]
    for s in j["sources"]:
        assert sum(s[b[2]] for b in cf.BINS) == s["falls"]
    t = j["totals"]["nominal"]
    man = json.loads((world["pool"] / "manifest.json").read_text())
    assert t["falls"] == man["sources"]["f100k1"]["counts"]["training_falls"] and t[">=82"] == want["nominal"][1]
    assert n[2] + x[2] > 0 and j["share_40_55"] == pytest.approx((n[2] + x[2]) / (n[0] + x[0]))
    out = capsys.readouterr().out
    assert f"hole 2 is {'IMPORTANT' if j['share_40_55'] >= 0.05 else 'small'}" in out and "came back" in out and "model_50" not in out.split("B2 falls")[1]
    # B2 against the recordings: steps after the start of every fall = the fall row + 1 (env 9 starts at step 40)
    steps = {}
    for x in cf.pool_sources(world["pool"]):
        ends = ENDS if x["tag"] != "o1" else {(k + 1) % 9 if k < 9 else 9: r for k, r in ENDS.items()}
        steps[x["tag"]] = sorted(r + 1 if k < 9 else 40 + r for k, r in ends.items())
    for f, tags in (("nominal", ["f100k1"]), ("x0.30", ["f030k1", "o1"])):
        c = j["steps"][f"{f}, ALL"]
        assert {b: c[b]["recorded"] + c[b]["withheld"] for b in c} == {b[2]: sum(b[0] <= v <= b[1] for t in tags for v in steps[t]) for b in cf.STEP_BINS}
        assert sum(v["recorded"] for v in c.values()) == want[f][0]
        for v in c.values():
            assert v["today"][:1] == v["T23 refit 1"][:1] and v["closed"][0] == v["3w"][0] >= v["today"][0] and all(v[k][1] <= v[k][0] for k in j["fits"])
        assert all(c[b]["closed"][0] == c[b]["recorded"] for b in ("39-50", "51-54"))
    hole = [c[b] for c in (j["steps"]["nominal, ALL"], j["steps"]["x0.30, ALL"]) for b in ("39-50", "51-54")]
    assert sum(c["recorded"] for c in hole) > 0 == sum(c["today"][0] for c in hole)
    ref = world["run"] / "refit/r1/wm.pt.pilot.json"
    write(ref, dict(json.loads(ref.read_text()), draws_sha256="0"))
    assert cf.main(args + [str(tmp_path / "o2")]) == 3 and "do not come back" in capsys.readouterr().out


def test_paths_of_the_kept_back_data_are_refused(tmp_path, capsys):
    real = tmp_path / "x_HOLDOUT_x"
    real.mkdir()
    (tmp_path / "link").symlink_to(real)
    for bad in ("logs/p2/t15_b/rec.npz", "/a/ANYmal/x.npz", "logs/p2/e1v_fb_1113_1713/batch_A.npz", str(tmp_path / "link")):
        assert cf.main(["a3", "--pool", bad, "--tools", str(TOOLS), "--out", str(tmp_path / "o")]) == 1
        assert "names a sealed holdout" in capsys.readouterr().out
    assert not (tmp_path / "o").exists()


def test_the_gpu_is_refused(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert cf.main(["a3", "--tools", str(TOOLS), "--out", str(tmp_path / "o")]) == 1
    assert "never uses the GPU" in capsys.readouterr().out


def test_readings():
    c = lambda k, err=0.3: dict(n=5, kept={40: {8: k}}, err8=err)
    none = dict(n=0)
    assert cf.reading(c(0.85), c(0.5)) == "KNOWS ITS FALLS, NEEDS OTHER FALLS" and cf.reading(c(0.85), c(0.7)) == "KNOWS ITS FALLS"
    assert cf.reading(c(0.85), none) == "KNOWS ITS FALLS" and cf.reading(c(0.5), c(0.5)) == "CANNOT COPY ITS OWN FALLS"
    assert cf.reading(c(0.7), c(0.2)) == "UNCLEAR" and cf.reading(none, none) == "NO FALLS"
    for wrong in (c(1.5), c(1.0, err=0.9)):                                  # tips too much; tips on average but on the wrong falls
        assert cf.reading(wrong, c(0.5)) == "TIPS, BUT NOT LIKE THE RECORDING"
        assert not cf.copies(wrong)
    pair = lambda t, k: dict(today=t, closed=k)
    read = lambda t, k, ot=0.1, ok=0.1: cf.b1_reading(pair(c(t), c(k)), pair(c(ot), c(ok)))[0]
    assert read(0.5, 0.64) == "1" and read(0.5, 0.85) == "2" and read(0.79, 0.8) == "2" and read(0.8, 0.9, 0.79, 0.1) == "3"
    assert read(0.8, 0.9, 0.85, 0.1) == read(0.9, 0.5) == read(0.7, 0.7) == read(0.5, 0.7) == "4"
    assert cf.b1_reading(pair(c(0.5), c(0.9, err=0.9)), pair(c(0.1), c(0.1)))[0] == "4" and cf.b1_reading(pair(none, none), pair(none, none))[0] == "4"
    assert cf.b1_reading(pair(c(0.9), c(0.9)), pair(none, none))[0] == "4"
    assert cf.still_falling([dict(state_loss=v) for v in (9, 6, 4, 3)]) and not cf.still_falling([dict(state_loss=v) for v in (9, 3, 2, 2)])
    assert cf.worst_gap({"a": [1.0, None]}, {"a": [1.0, None]})[0] == 0 and cf.worst_gap({"a": 2.0}, {"a": 2.2})[0] == pytest.approx(0.2 / 2.2)
    with pytest.raises(cf.Gate, match="other entries"):
        cf.worst_gap({"a": 1.0}, {"b": 1.0})


@pytest.fixture
def tools(world, monkeypatch):
    """The pinned tools with T25's fits replaced by two fake models: H24 and A11 (= T23's refit 1 file)."""
    hr, sc, t24 = cf.old_tools(TOOLS)
    paths = t24.models(world["run"])[0]
    t25 = {"H24": paths["H24"], "A11": paths["refit 1"]}
    monkeypatch.setattr(sc, "bind_fits", lambda *a: (t25, {11: dict(A="A11", B="A11")}, 24, False, {}, {}))
    monkeypatch.setattr(hr, "load_scorer", lambda tools: sc)
    monkeypatch.setattr(cf, "old_tools", lambda tools: (hr, sc, t24))
    return hr, sc, t24, t25


@pytest.fixture
def old_t26(world, tools, tmp_path, monkeypatch):
    """T25's score and T26's result for the fake models, written by T26's own main; the arguments that read them."""
    hr, sc, t24, t25 = tools
    nom = tmp_path / "nom"
    for k, (_, p) in enumerate(sc.NOMINAL):
        (nom / p).parent.mkdir(parents=True)
        trace(nom / p, 50 + k)
    norm = world["man"]["inputs"]["t16_norm"]["path"]
    M = {n: {} for n in t25}
    man = json.loads((world["run"] / "launch_manifest.json").read_text())
    for g, ds in (("nominal", t24.datasets(world["run"], man, [f"{n}={nom / p}" for n, p in sc.NOMINAL], only=True)[0]),
                  ("x0.30", t24.datasets(world["run"], man)[0])):
        r = t24.replay(t25, ds, norm)[1]
        for n in t25:
            M[n][g] = sc.t24_metrics(r[n]["pooled"]["own"])
    score = dict(model_sha256={n: sha(p) for n, p in t25.items()}, metrics=M)
    sp = write(tmp_path / "score.json", score)
    # T26's own main writes the old result
    assert hr.main(["--run", str(world["run"]), "--fits", "x", "--score", str(sp), "--nominal", str(nom), "--tools", str(TOOLS), "--out", str(tmp_path / "t26")]) == 0
    t26 = tmp_path / "t26/horizon.json"
    row = json.loads(t26.read_text())["results"]["H24"]["UR6001_nominal"]["fall"]["40"]["h"]
    monkeypatch.setattr(cf, "NOMINAL_SHA", {n: sha(nom / p)[:12] for n, p in sc.NOMINAL})
    monkeypatch.setattr(cf, "LOGGED_H24", ("UR6001_nominal", {h: row[h]["c"] for h in ("1", "4", "8", "40")}, row["40"]["e"]))
    monkeypatch.setattr(cf, "OLD", world["old"])
    monkeypatch.setattr(cf, "MIXED", [("Mixed 1", str(world["mixed"]), 1)])
    monkeypatch.setattr(cf, "FALLS", {"nominal": counts(world["pool"], ["f100k1"])[:2], "x0.30": counts(world["pool"], ["f030k1", "o1"])[:2]})
    return SimpleNamespace(args=["--run", str(world["run"]), "--fits", str(tmp_path), "--score", str(sp), "--nominal", str(nom), "--tools", str(TOOLS)],
                           t26=t26, sp=sp, score=score, M=M, norm=norm)


def test_a1_self_check_and_table(world, tools, old_t26, tmp_path, capsys):
    hr, sc, t24, t25 = tools
    args, t26, sp, score, M, norm = ["a1", *old_t26.args], old_t26.t26, old_t26.sp, old_t26.score, old_t26.M, old_t26.norm
    capsys.readouterr()
    assert cf.main(args + ["--t26", str(t26), "--out", str(tmp_path / "o")]) == 0
    screen = capsys.readouterr().out
    assert "SELF-CHECK OK" in screen and "A1 READING" in screen and "per walker" not in screen
    j = json.loads((tmp_path / "o/a1.json").read_text())
    assert set(j["models"]) == {"T16", "H8", "H24", "A11", "Mixed 1"} and set(j["readings"]) == {"H24", "A11", "Mixed 1"}
    # the pooled cell is T26's and T24's own readout of the same windows; training and withheld falls are kept apart
    sds, nm = cf.load_models({"H24": t25["H24"]}, norm, t24)
    x = cf.pool_sources(world["pool"])[0]
    eps, f, w = cf.load_source(x, nm)
    assert f == "nominal" and w.startswith("model_50")
    for split, held in (("training", False), ("withheld", True)):
        ends = cf.fall_ends(eps, held, t24)
        assert all(eps[i].held == held and eps[i].L >= 82 for i, _ in ends)
        c = j["results"]["H24"]["nominal"][split]["all"]
        assert c["n"] == len(ends)
        if ends:
            s = hr.stats(hr.window_arrays(sds["H24"], eps, ends, nm, t24))
            st = t24.stats(t24.replay_kind(sds["H24"], eps, ends, nm, "cpu")["own"], fall=True)
            for h in (1, 4, 8, 24):
                assert c["kept"]["40"][str(h)] == pytest.approx(s[40]["h"][h]["c"]) and c["kept"]["50"][str(h)] == pytest.approx(s[50]["h"][h]["c"])
            assert c["missed"] == pytest.approx(np.mean(st["missed_last11"]))
            assert c["err8"] == pytest.approx(s[40]["h"][8]["rmse"] / s[40]["h"][8]["pers"])
    assert sum(j["results"]["H24"]["nominal"][s]["all"]["n"] for s in ("training", "withheld")) == 4       # env 6: 82 recorded rows
    # B3: the short falls are the ones that the old replay leaves out, and a fall is in one bin only
    assert "B3 short episodes, nominal floor, training falls" in screen
    for split, held in (("training", False), ("withheld", True)):
        b = j["short"]["H24"]["nominal"][split]
        assert b["all"]["n"] + b["too_short"] == sum(ep.kind == "fall" and ep.held == held and ep.L < 82 for ep in eps)
        assert sum(c["n"] for c in b["steps"].values()) == b["all"]["n"]
    # the block-1 batch: only A11 was trained on it, and it never enters the pooled row
    b = {n: j["results"][n]["x0.30"]["training"]["walkers"]["policy_9 policy"] for n in j["models"]}
    assert {n for n, c in b.items() if c["trained_on"]} == {"A11"} and b["A11"]["n"] > 0
    per = j["results"]["A11"]["x0.30"]["training"]
    assert per["all"]["n"] == per["walkers"]["model_50 model_"]["n"]
    # a changed old number, or another missed-fall count, stops before any result
    bad = json.loads(t26.read_text())
    bad["results"]["A11"]["x0.30"]["fall"]["40"]["h"]["8"]["e"] += 0.01
    b26 = write(tmp_path / "bad26.json", bad)
    assert cf.main(args + ["--t26", str(b26), "--out", str(tmp_path / "p")]) == 3
    assert "A1 STOP, no result: self-check" in capsys.readouterr().out and not (tmp_path / "p").exists()
    M["A11"]["x0.30"]["missed"] -= 0.2
    write(sp, score)
    assert cf.main(args + ["--t26", str(t26), "--out", str(tmp_path / "p")]) == 3 and not (tmp_path / "p").exists()
    assert "A11 misses" in capsys.readouterr().out
    # a model whose fit withheld other episodes of the same recordings is refused
    mp = world["mixed"] / "prepare/r1M/data/manifest.json"
    m = json.loads(mp.read_text())
    m["outputs"]["f100k1_withheld_sha256"] = "0" * 64
    write(mp, m)
    for st in ("retrain", "prepare"):
        r = json.loads((world["mixed"] / f"status/{st}.json").read_text())
        r["outputs"]["prepare/r1M/data/manifest.json"] = sha(mp)
        write(world["mixed"] / f"status/{st}.json", r)
    assert cf.main(args + ["--t26", str(t26), "--out", str(tmp_path / "p")]) == 1
    assert "same withheld episodes: ['Mixed 1']" in capsys.readouterr().out


@pytest.mark.parametrize("kind", ["long", "short"])
def test_copy_pool_fits_and_score(world, tools, old_t26, tmp_path, monkeypatch, capsys, kind):
    base, m = old_t26.args, tmp_path / "mem"
    pool = ["pool", *base, "--t26", str(old_t26.t26), "--kind", kind, "--out", str(m)]
    assert cf.main([*pool, "--falls", "99"]) == 1 and not m.exists()
    if kind == "long":
        bad = json.loads(old_t26.t26.read_text())
        bad["results"]["A11"]["x0.30"]["fall"]["40"]["h"]["8"]["e"] += 0.01
        b26 = str(write(tmp_path / "bad26.json", bad))
        assert cf.main([*(b26 if x == str(old_t26.t26) else x for x in pool), "--falls", "2"]) == 3 and not m.exists()
    else:
        monkeypatch.setattr(cf, "self_check", lambda *a: dict(ok=True, worst_gap=0.0))
    assert cf.main([*pool, "--falls", "2", "--other", "1"]) == 0                    # the old T26 numbers came back first
    rec = json.loads((m / "pool.json").read_text())
    assert len(rec["names"]) == 2 and len(rec["other"]) == 1 and not set(rec["other"]) & set(rec["names"]) and rec["kind"] == kind
    for n in rec["names"]:
        a, b = ((d / "segments" / f"{n}.csv").read_text().splitlines() for d in (world["pool"], m))
        assert b == (a if n == rec["whole"] or kind == "short" else a[-82:]) and float(b[-1].split(",")[-1]) == 1
    if kind == "short":
        assert all(len((m / "segments" / f"{n}.csv").read_text().splitlines()) < 83 for n in rec["names"])
    wms = []
    for arm in ("today", "closed"):
        monkeypatch.setattr(sys, "argv", ["x", "--data", str(m / "segments"), "--startup-segments", str(m / "startup.json"), "--norm", rec["norm"], "--init",
                                         rec["h24"], "--output", str(tmp_path / arm / "wm.pt"), "--forecast", "24", "--iterations", "2" if kind == "long" else "8", "--num-mini-batches", "2",      # most short windows are startup windows, equal in both
                                        
                                         "--mini-batch-size", "4", "--lr", "1e-3", "--seed", "5", "--log-interval", "1", "--device", "cpu", *cf.options(arm)])
        hp.main()
        wms.append(f"{arm}={tmp_path / arm / 'wm.pt'}")
    score = ["copy", *base, "--copy-pool", str(m), "--wm", *wms, "--out"]
    capsys.readouterr()
    assert cf.main(score + [str(tmp_path / "s")]) == 0
    out = capsys.readouterr().out
    assert cf.RULE in out and ("B1 READING: " if kind == "long" else "description only") in out
    r = json.loads((tmp_path / "s/copy.json").read_text())["results"]
    assert {g: c["today"]["n"] for g, c in r.items()}["same falls"] == 2 and r["other falls"]["closed"]["n"] == 1
    k = {n: c["kept"]["40"]["8"] for n, c in r["same falls"].items()}
    assert len(set(k.values())) == 3                                               # H24, today and closed are three models
    swapped = [*score[:-3], f"today={tmp_path / 'closed/wm.pt'}", f"closed={tmp_path / 'today/wm.pt'}", "--out", str(tmp_path / "s2")]
    assert cf.main(swapped) == 1 and "not the two versions" in capsys.readouterr().out
    f = tmp_path / "today/wm.pt.pilot.json"
    write(f, dict(json.loads(f.read_text()), init_sha256="0" * 64))
    assert cf.main(score + [str(tmp_path / "s2")]) == 1 and "was not trained from H24" in capsys.readouterr().out


def test_drawn_states_give_different_futures_from_one_start(world, tools):
    """Order A6: with the average fed back, one start has one future per head; with drawn states it has many. T26's gate still holds."""
    hr, sc, t24, t25 = tools
    path = world["man"]["inputs"]["t16_norm"]["path"]
    sds, norm = cf.load_models({"a": t25["H24"], "b": t25["H24"]}, path, t24)
    hp.open_spread(sds["b"], 0.5)
    eps = cf.load_source(cf.pool_sources(world["pool"])[0], norm)[0]
    i = max(range(len(eps)), key=lambda k: eps[k].L)
    one = [(i, 60)] * 4                                                             # four times the same start
    mean = hr.rollout(sds["a"], eps, one, 0, 8, t24.H)
    assert np.allclose(mean, mean[:1], atol=1e-5)
    drawn = hr.rollout(cf.draw_states(sds["b"]), eps, one, 0, 8, t24.H)
    tilt = lambda X: np.unique(np.round(X[:, 0, 7, 6:9], 5), axis=0)
    assert len(tilt(mean)) == 1 and len(tilt(drawn)) == 4
    assert np.array_equal(drawn, hr.rollout(sds["b"], eps, one, 0, 8, t24.H))
    hr.rollouts(sds["b"], eps, one, t24.H, t24.W)                                   # raises Gate if the recorded prefix differs


def test_short_falls_known_shares_and_rows(world, tools, monkeypatch):
    """Exact stand-in model: all of the tipping is kept, from the right history (the reset row included), for every short fall."""
    hr, sc, t24, _ = tools
    import go2_g0_replay as rp
    norm = cf.raw_norm(world["man"]["inputs"]["t16_norm"]["path"])
    x = cf.pool_sources(world["pool"])[0]
    eps = cf.load_source(x, norm)[0]
    short = [ep for held in (False, True) for ep in cf.short_ends(eps, held)[0]]
    lost = sum(cf.short_ends(eps, held)[1] for held in (False, True))
    assert sorted(ep.step for ep in short) == [29, 44, 51, 70] and lost == 1          # env 9 starts at step 40 with 36 rows: 18 before the forecast
    segs = {n: d for n, _, d, _ in F.read_segments(world["pool"] / "segments", 45, 12, 0, 8, 1)[0]}
    for ep in short:
        if not ep.held:                                                             # identity normalizer: the training segment, bit for bit
            d = segs[cf.segment_name(x["tag"], ep)]
            assert np.array_equal(ep.full.S, d[:, :45]) and np.array_equal(ep.full.A, d[:, 45:57])
    rest = [c for c in range(45) if not 6 <= c < 9]
    row = {ep.full.S[r][rest].tobytes(): (ep, r) for ep in short for r in range(ep.rows)}
    for exact, kept in ((True, 1), (False, 0)):
        def all_heads(sd, xs, xa):
            xs, xa = xs.numpy(), xa.numpy()
            mean = xs[:, -1].copy()
            for b in range(len(xs)):
                ep, r = row[xs[b, -1][rest].tobytes()]
                assert np.array_equal(xa[b], ep.full.A[r + 2 - len(xa[b]):r + 2]) and (len(xs[b]) == 1 or len(xs[b]) == r + 1)
                mean[b, rest] = ep.full.S[r + 1][rest]
                if exact:
                    mean[b, 6:9] = ep.full.S[r + 1][6:9]
            return torch.from_numpy(mean).expand(5, -1, -1), None
        monkeypatch.setattr(rp, "all_heads", all_heads)
        parts = [cf.short_arrays(SimpleNamespace(state_heads=range(5), reset=lambda: None), short, norm, hr)]
        c = cf.short_cell(parts)
        assert c["n"] == 4 and all(c["kept"][t][h] == pytest.approx(kept, abs=1e-5) for t in (40, 50) for h in cf.SHORT_HS)
        assert [cf.short_cell(parts, *b[:2])["n"] for b in cf.STEP_BINS] == [0, 1, 1, 1, 1, 0]


def test_known_models_give_known_shares(world, tools, monkeypatch):
    """Stand-in models that look the last fed row up in the recording. Exact = all of the tipping kept. A body that stays as it was in
    the last RECORDED row = nothing kept at any h; one row of offset or one future row fed would change that."""
    hr, sc, t24, _ = tools
    import go2_g0_replay as rp
    norm = cf.raw_norm(world["man"]["inputs"]["t16_norm"]["path"])
    eps = cf.load_source(cf.pool_sources(world["pool"])[0], norm)[0]
    ends = cf.fall_ends(eps, False, t24) + cf.fall_ends(eps, True, t24)
    rest = [c for c in range(45) if not 6 <= c < 9]                        # all but gravity: identifies the row
    row = {ep.S[r][rest].tobytes(): (i, r) for i, ep in enumerate(eps) for r in range(ep.L)}

    def model(exact, stop_at):
        def all_heads(sd, xs, xa):
            xs, xa = xs.numpy(), xa.numpy()
            mean, logit = xs[:, -1].copy(), np.full(len(xs), -9, np.float32)
            for b in range(len(xs)):
                i, r = row[xs[b, -1][rest].tobytes()]
                assert np.array_equal(xa[b], eps[i].A[r + 2 - len(xa[b]):r + 2])           # each state with the action that follows it
                mean[b, rest] = eps[i].S[r + 1][rest]
                if exact:
                    mean[b, 6:9] = eps[i].S[r + 1][6:9]
                if r + 1 == eps[i].L - stop_at:
                    logit[b] = 9
            return torch.from_numpy(mean).expand(5, -1, -1), torch.from_numpy(logit).expand(5, -1)
        return all_heads

    sd = SimpleNamespace(state_heads=range(5), reset=lambda: None)
    assert len(ends) == 4
    for exact, stop_at, kept, missed in ((True, 11, 1, 0), (False, 12, 0, 1)):       # row L - 11 is the first of the last 11
        monkeypatch.setattr(rp, "all_heads", model(exact, stop_at))
        c = cf.cell([cf.replay(sd, eps, ends, norm, t24, hr)], hr)
        assert c["n"] == 4 and c["missed"] == c["missed_rec"] == missed
        for t in (40, 50):
            assert [c["kept"][t][h] for h in cf.SHOW] == pytest.approx([kept] * 4, abs=1e-6)
        assert c["err8"] == pytest.approx(0 if exact else 1, abs=1e-6) and cf.copies(c) == exact
        assert c["kept8_ci"] == pytest.approx([kept] * 2, abs=1e-6)


def test_memory_pool_is_the_tested_rows_and_holds_no_withheld_row(world, tools, tmp_path, monkeypatch):
    hr, sc, t24, _ = tools
    m = tmp_path / "mem"
    monkeypatch.setattr(cf, "self_check", lambda *a: dict(ok=True, worst_gap=0.0))
    assert cf.main(["pool", "--run", str(world["run"]), "--fits", str(tmp_path), "--tools", str(TOOLS), "--t26", "x", "--falls", "3", "--other", "1", "--out", str(m)]) == 0
    norm = cf.raw_norm(world["man"]["inputs"]["t16_norm"]["path"])             # identity: recorded rows come back bit for bit
    falls = {x["name"]: x for x in cf.nominal_falls(SimpleNamespace(pool=world["pool"]), norm, t24, "long")}
    segs = F.read_segments(m / "segments", 45, 12, 0, 8, 1)[0]
    assert len(segs) == 3
    for name, _, data, _ in segs:
        x = falls[name]
        last = x["ep"].L - 1
        first = last - t24.W + 1 - t24.H                                    # the replay's first history row
        assert not x["held"] and np.array_equal(data[-82:, :45], x["ep"].S[first:last + 1])
        assert np.array_equal(data[-82:, 45:57], x["ep"].A[first:last + 1]) and data[-1, -1] == 1 and not data[:-1, -1].any()
    held = {r.tobytes() for s in cf.pool_sources(world["pool"]) for ep in cf.load_source(s, norm)[0] if ep.held for r in ep.S}
    assert held and not held & {r.tobytes() for _, _, data, _ in segs for r in np.ascontiguousarray(data[:, :45])}
