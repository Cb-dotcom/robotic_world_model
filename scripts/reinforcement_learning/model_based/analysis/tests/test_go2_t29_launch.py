"""T29 launcher (CPU, synthetic, no Isaac Sim): the dry plan (6 blocks, 12 trainings, 52 cells, fresh seeds and runs),
the checkpoint inventory (each refusal named; six separate refits; no substitute), the real-mode lock (T28 record,
approval, inventory digest; nothing written), the launch's commands (per-lane penalty, one model per block, START),
the match stage (run_args, rollout before the first update, realized penalty), the verdict stage and completion."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

MB = Path(__file__).resolve().parents[2]
for p in (str(MB), str(MB / "analysis"), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)
import go2_t19_launch as t19  # noqa: E402
import go2_t28_launch as t28  # noqa: E402
import go2_t29_launch as L  # noqa: E402
import test_go2_t18_launch as h  # noqa: E402
import test_go2_t32_launch as h32  # noqa: E402
import test_go2_t29_score as hs  # noqa: E402

H24, NORM, START = "7393a4f2b1d6" + "a" * 52, "379d11fc16f5" + "b" * 52, "c9602925006d" + "c" * 52


@pytest.fixture(autouse=True)
def no_prefixes(monkeypatch):
    monkeypatch.setattr(t28, "INPUTS", {k: (v[0], None) for k, v in t28.INPUTS.items()})
    monkeypatch.setattr(t19, "INPUTS", {k: (v[0], None) for k, v in t19.INPUTS.items()})
    monkeypatch.delenv("D8_PYTHONPATH", raising=False)


# ---------------------------------------------------------------- the plan
def test_dry_run_plans_six_pairs_twelve_trainings_52_cells(tmp_path, capsys):
    out = tmp_path / "dry"
    assert L.main(["--dry-run", "--out", str(out)]) == 0
    P = json.loads((out / "plan.json").read_text())
    assert P["counts"] == dict(trainings=12, cells=52, start_cells=4, blocks=6) and sorted(p.name for p in out.iterdir()) == ["plan.json", "plan.txt"]
    assert [b["seed"] for b in P["blocks"]] == [2901, 2902, 2903, 2904, 2905, 2906] and P["eval_seeds"] == [92, 93]
    runs = [r for b in P["blocks"] for r in b["runs"].values()]
    assert runs == list(range(6401, 6413)) and all(b["penalty"] == dict(ON=-1.0, OFF=0.0) for b in P["blocks"])
    assert [b["source"][:3] for b in P["blocks"]] == ["T28"] * 3 + ["T32"] * 3
    assert P["blocks"][0]["model"] == f"{L.T28_RUN}/retrain/r1M/run/t19u_wm.pt"
    assert P["blocks"][5]["model"] == f"{L.T32_RUN}/r1/retrain/r3M/run/t19u_wm.pt"
    assert P["start_optimizer"] == dict(iteration=4298, adam_steps=6000, lr="2.562891e-04") and P["rule_sha256"] == L.score.rule_sha256()
    g = P["budget"]
    assert abs(g["t32_shared_h"] - (12 * 1486.7 / 3 + 52 * 2387.4 / 12) / 3600) < 1e-9
    assert abs(g["t28_measured_h"] - (12 * 2577 / 9 + 52 * 4452 / 40) / 3600) < 1e-9
    assert abs(g["planned_low_h"] - (12 * 1400 + 52 * 410) / 3600) < 1e-9 and abs(g["planned_high_h"] - (12 * 2260 + 52 * 560) / 3600) < 1e-9
    assert "COUNTS: 6 blocks, 12 trainings, 52 evaluation cells (4 START)" in capsys.readouterr().out
    assert L.main(["--dry-run", "--out", str(out)]) == 2                      # never into an existing folder


def test_seeds_and_runs_are_fresh(monkeypatch):
    L.check_plan()
    u = L.used_by_t32()
    assert {9101, 9203} <= u["ppo"] and {90, 91} == u["eval"] and {6201, 6215, 6301, 6303} <= u["runs"]
    for kw, match in ((dict(ppo=(9101, 2902, 2903, 2904, 2905, 2906)), "PPO seeds"), (dict(ppo=(8001,) + L.PPO_SEEDS[1:]), "PPO seeds"),
                      (dict(ppo=(2901,) * 6), "PPO seeds"), (dict(ev=(90, 93)), "evaluation"), (dict(ev=(80, 81)), "evaluation"),
                      (dict(ev=(3101, 93)), "evaluation"), (dict(runs=list(range(6301, 6313))), "run IDs"),
                      (dict(runs=list(range(5801, 5813))), "run IDs")):
        with pytest.raises(L.StageError, match=match):
            L.check_plan(**kw)


# ---------------------------------------------------------------- the inventory
def fake_launch(f, seeds, tag, top=None):
    """A complete launch folder with three recalibrated first-round Mixed refits (as T19 / T28 record them)."""
    f = Path(f)
    outs = dict(refit={}, retrain={}, e3_after={})
    for k in (1, 2, 3):
        r = f"{k}M"
        files = dict(model=f / "retrain" / f"r{r}" / "run" / "t19u_wm.pt", option1=f / "retrain" / f"r{r}" / "run" / "option1.json",
                     pilot=f / "refit" / f"r{r}" / "wm.pt.pilot.json", data=f / "prepare" / f"r{r}" / "data" / "manifest.json")
        for x in files.values():
            x.parent.mkdir(parents=True, exist_ok=True)
        files["model"].write_bytes(f"model {tag}{k}".encode())
        files["option1"].write_text(json.dumps(dict(chosen_w=10)))
        files["pilot"].write_text(json.dumps(dict(init_sha256=H24, norm_sha256=NORM, seed=seeds[k - 1], event_weight=None,
                                                  draws_sha256=f"draws {tag}{k}")))
        files["data"].write_text(json.dumps(dict(sources=dict(o1=dict(sha256=f"o1 {tag}{k}"), o2=dict(sha256=f"o2 {tag}{k}")))))
        outs["refit"][f"refit/r{r}/wm.pt.pilot.json"] = L.sha256(files["pilot"])
        outs["retrain"].update({f"retrain/r{r}/run/t19u_wm.pt": L.sha256(files["model"]),
                                f"retrain/r{r}/run/option1.json": L.sha256(files["option1"])})
    (f / "status").mkdir(exist_ok=True)
    for s, o in outs.items():
        (f / "status" / f"{s}.json").write_text(json.dumps(dict(state="done", outputs=o)))
    (f / "launch_manifest.json").write_text(json.dumps(dict(inputs=dict(start_policy=dict(sha256=START), h24_model=dict(sha256=H24),
                                                                        t16_norm=dict(sha256=NORM)), settings=dict(refit_seeds=list(seeds)))))
    (f / "completion.json").write_text(json.dumps(dict(complete=True, problems=[])))
    if top:
        Path(top).mkdir(parents=True, exist_ok=True)
        (Path(top) / "completion.json").write_text(json.dumps(dict(complete=True, problems=[], stopped_early=None)))


def fake_sources(tmp_path):
    v, sha, root = h32.t28_record(tmp_path)                    # verify.json naming <root>/logs/p2/t28_retention_1215_1830
    f28 = root / "logs/p2/t28_retention_1215_1830"
    fake_launch(f28, (55, 56, 57), "t28")
    top = tmp_path / "t32run"
    fake_launch(top / "r1", (311, 312, 313), "t32", top=top)
    srcs = tuple(dict(block=k, source="T28 Mixed", launch=str(f28), refit=f"{k}M") for k in (1, 2, 3)) + \
        tuple(dict(block=3 + k, source="T32 round 1 Mixed", launch=str(top / "r1"), top=str(top), refit=f"{k}M") for k in (1, 2, 3))
    return srcs, dict(t28_verified=str(v), t28_sha=sha, t28_root=str(root))


def test_inventory_binds_six_separate_refits(tmp_path):
    srcs, t = fake_sources(tmp_path)
    p, recs, digest = L.inventory(srcs, **t)
    assert p == [] and len(recs) == 6 and len(digest) == 64 and L.inventory(srcs, **t)[2] == digest
    assert [r["refit_seed"] for r in recs] == [55, 56, 57, 311, 312, 313] and len({r["sha256"] for r in recs}) == 6
    assert recs[3]["path"].endswith("t32run/r1/retrain/r1M/run/t19u_wm.pt") and recs[0]["chosen_w"] == 10


def edit_json(p, **kw):
    x = json.loads(Path(p).read_text())
    x.update(kw)
    Path(p).write_text(json.dumps(x))


@pytest.mark.parametrize("what, match", [
    ("model bytes", "is not the retrain stage's recorded output"), ("model missing", "No such file"),
    ("retrain error", "stage retrain is error"), ("e3 gate", "stage e3_after is gate_failed"),
    ("init", "refit record init_sha256"), ("norm", "refit record norm_sha256"), ("seed", "refit record seed"),
    ("weighted", "refit record event_weight"), ("no stop weight", "was not recalibrated"),
    ("incomplete", "does not record a complete launch"), ("t32 top incomplete", "does not record a complete launch"),
    ("start", "input start_policy"), ("duplicate", "share sha256"), ("same data", "share o1_sha256"),
    ("t28 sha", "T28 verify.json"), ("t28 run", "not the verified launch"), ("no sources", "no fresh sources")])
def test_each_inventory_refusal_is_named(tmp_path, what, match):
    srcs, t = fake_sources(tmp_path)
    f28, f32 = Path(srcs[0]["launch"]), Path(srcs[3]["launch"])
    m28 = f28 / "retrain/r2M/run/t19u_wm.pt"
    if what == "model bytes":
        m28.write_bytes(b"other")
    elif what == "model missing":
        m28.unlink()
    elif what == "retrain error":
        edit_json(f28 / "status/retrain.json", state="error")
    elif what == "e3 gate":
        edit_json(f32 / "status/e3_after.json", state="gate_failed")
    elif what in ("init", "norm", "seed", "weighted"):
        key = dict(init="init_sha256", norm="norm_sha256", seed="seed", weighted="event_weight")[what]
        pj = f32 / "refit/r2M/wm.pt.pilot.json"
        edit_json(pj, **{key: 3.0 if what == "weighted" else 999 if what == "seed" else "x" * 64})
        edit_json(f32 / "status/refit.json", outputs={"refit/r2M/wm.pt.pilot.json": L.sha256(pj)})
    elif what == "no stop weight":
        o = f28 / "retrain/r1M/run/option1.json"
        o.write_text(json.dumps(dict(chosen_w=None)))
        st = json.loads((f28 / "status/retrain.json").read_text())
        st["outputs"]["retrain/r1M/run/option1.json"] = L.sha256(o)
        (f28 / "status/retrain.json").write_text(json.dumps(st))
    elif what == "incomplete":
        edit_json(f28 / "completion.json", complete=False)
    elif what == "t32 top incomplete":
        edit_json(Path(srcs[3]["top"]) / "completion.json", problems=["x"])
    elif what == "start":
        m = json.loads((f32 / "launch_manifest.json").read_text())
        m["inputs"]["start_policy"]["sha256"] = "d" * 64                    # a round-2 start, not H24A
        (f32 / "launch_manifest.json").write_text(json.dumps(m))
    elif what == "duplicate":                                                  # the same refit offered twice
        shutil.copyfile(f28 / "retrain/r1M/run/t19u_wm.pt", f32 / "retrain/r1M/run/t19u_wm.pt")
        st = json.loads((f32 / "status/retrain.json").read_text())
        st["outputs"]["retrain/r1M/run/t19u_wm.pt"] = L.sha256(f32 / "retrain/r1M/run/t19u_wm.pt")
        (f32 / "status/retrain.json").write_text(json.dumps(st))
    elif what == "same data":
        shutil.copyfile(f28 / "prepare/r1M/data/manifest.json", f32 / "prepare/r3M/data/manifest.json")
    elif what == "t28 sha":
        t["t28_sha"] = "0" * 64
    elif what == "t28 run":
        srcs = tuple(dict(s, launch=srcs[3]["launch"]) if s["block"] == 1 else s for s in srcs)
    elif what == "no sources":
        (f32 / "prepare/r1M/data/manifest.json").write_text(json.dumps(dict(sources={})))
    p, _, digest = L.inventory(srcs, **t)
    assert digest is None and any(match in x for x in p), p


# ---------------------------------------------------------------- the real-mode lock
def fake_inventory(monkeypatch, problems=(), digest="e" * 64):
    recs = [dict(block=b, path=f"/m/{b}.pt", sha256=f"{b}" * 64) for b in range(1, 7)]
    monkeypatch.setattr(L, "inventory", lambda *a, **k: (list(problems), recs, None if problems else digest))
    monkeypatch.setattr(L.T29Confirm, "init", classmethod(lambda *a, **k: pytest.fail("a launch was initialized")))


def real(tmp_path, *extra):
    v, sha, root = h32.t28_record(tmp_path)
    return ["--t28-verified", str(v), "--t28-sha256", sha, "--t28-root", str(root), "--out", str(tmp_path / "real"), *extra]


@pytest.mark.parametrize("extra, want", [
    ((), ["--approval is missing", "--inventory-sha256 <the inventory digest"]),
    (("--inventory-sha256", "e" * 64), ["--approval is missing or empty"]),
    (("--approval", "<approval>", "--inventory-sha256", "e" * 64), ["is a placeholder"]),
    (("--approval", "2026-12-21 T29 confirmation launch approved"), ["--inventory-sha256 <the inventory digest"]),
    (("--approval", "2026-12-21 T29 confirmation launch approved", "--inventory-sha256", "f" * 64), ["is not the inventory computed now"])])
def test_real_mode_is_locked_and_names_what_is_missing(tmp_path, capsys, monkeypatch, extra, want):
    fake_inventory(monkeypatch)
    assert L.main(real(tmp_path, *extra)) == 2
    text = capsys.readouterr().out
    assert "REFUSED" in text and all(w in text for w in want), text
    assert not (tmp_path / "real").exists()


def test_preflight_lock_check_blocks_only_on_the_approval(tmp_path, capsys, monkeypatch):
    fake_inventory(monkeypatch)
    assert L.main(real(tmp_path, "--inventory-sha256", "e" * 64)) == 2
    assert capsys.readouterr().out.strip() == "[t29] REFUSED (real mode is locked): --approval is missing or empty"


def test_inventory_problems_refuse_the_launch(tmp_path, capsys, monkeypatch):
    fake_inventory(monkeypatch, problems=["block 5 (T32 round 1 Mixed r2M): FileNotFoundError"])
    assert L.main(real(tmp_path, "--approval", "2026-12-21 approved", "--inventory-sha256", "e" * 64)) == 2
    assert "block 5 (T32 round 1 Mixed r2M): FileNotFoundError" in capsys.readouterr().out
    assert L.main(["--validate-only", "--out", str(tmp_path / "inv")]) == 2
    assert json.loads((tmp_path / "inv" / "inventory.json").read_text())["ok"] is False


def test_validate_only_prints_the_digest(tmp_path, capsys, monkeypatch):
    fake_inventory(monkeypatch)
    assert L.main(["--validate-only"]) == 0
    assert capsys.readouterr().out.strip().endswith("T29 INVENTORY sha256 " + "e" * 64)


# ---------------------------------------------------------------- the launch
def repo(tmp_path, monkeypatch):
    root, paths = h32.repo(tmp_path, monkeypatch)
    for rel in set(L.CODE) - set(L.t32.CODE):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(f"# {rel}\n")
    subprocess.run(h.GIT + ["add", "-A"], cwd=root, check=True)
    subprocess.run(h.GIT + ["commit", "-qm", "t29"], cwd=root, check=True)
    return root, paths


def launch(tmp_path, monkeypatch, lock_inventory=None):
    """A CPU-only launch (no lock), or one with a lock whose inventory digest is lock_inventory ("same": the real one)."""
    root, paths = repo(tmp_path, monkeypatch)
    srcs, t = fake_sources(tmp_path)
    p, recs, digest = L.inventory(srcs, **t)
    assert p == []
    lock = None
    if lock_inventory:
        lock = dict(t28_verified=t["t28_verified"], t28_sha256=t["t28_sha"], t28_root=t["t28_root"], recipe="M",
                    approval="2026-12-21 T29 confirmation launch approved", inventory_sha256=digest if lock_inventory == "same" else lock_inventory,
                    t28=L.t32.t28_evidence(t["t28_verified"], t["t28_root"], "M")[1])
    P = L.plan(root / "t29")
    s = L.launch_settings(P, recs, digest, srcs, t)
    L.T29Confirm.init(root / "t29", lock, paths, s, root=root, rsl_root=root.parent / "rsl_rl_rwm")
    return L.T29Confirm(root / "t29", root=root), P, root, paths


def arg(c, flag):
    return c[c.index(flag) + 1]


def test_launch_trains_twelve_lanes_with_their_penalty_in_their_blocks_model(tmp_path, monkeypatch):
    lc, P, root, paths = launch(tmp_path, monkeypatch)
    assert lc.arms() == tuple(t for k in range(2901, 2907) for t in (f"ON{k}", f"OFF{k}")) and lc.rounds() == []
    assert [n for n, _ in lc.STAGES] == ["import_check", "preflight", "validate", "train", "match", "eval", "report", "verdict"]
    c = lc.commands()
    assert set(c) <= {n for n, _ in lc.STAGES} and not {"record", "refit", "split", "prepare"} & set(c)
    assert any("test_go2_t29_launch.py" in x for x in c["preflight"][0]) and any("test_go2_t32_launch.py" in x for x in c["preflight"][0])
    pairs = lc.S("t29")["pairs"]
    for k, (on, off) in enumerate(zip(c["train"][::2], c["train"][1::2])):
        assert arg(on, "--penalty-weight") == "-1.0" and arg(off, "--penalty-weight") == "0.0"
        assert [i for i, (a, b) in enumerate(zip(on, off)) if a != b] == [on.index("--penalty-weight") + 1, on.index("paper_warm") + 1]
        assert arg(on, "--wm-checkpoint") == pairs[k]["model"] and arg(on, "--seed") == str(2901 + k)
        assert arg(on, "--init-policy-checkpoint") == paths["start_policy"] and "--init-policy-optimizer" in on
        assert (arg(on, "paper_warm"), arg(off, "paper_warm")) == (str(6401 + 2 * k), str(6402 + 2 * k))
    assert len(c["eval"]) == 52 and sum("/START_cmd10_s" in arg(x, "--out_csv") for x in c["eval"]) == 4
    assert {arg(x, "--seed") for x in c["eval"]} == {"92", "93"}
    assert not lc.manifest["gpu_allowed"]                                     # CPU-only init (no lock)
    Path(pairs[4]["model"]).write_bytes(b"changed")
    with pytest.raises(L.StageError, match="block 5: .* is not the validated checkpoint"):
        lc.guard()


def test_validate_stage_recomputes_the_inventory(tmp_path, monkeypatch):
    lc, P, root, paths = launch(tmp_path, monkeypatch)
    (lc.out / "validate").mkdir()
    outs, note = lc.stage_validate()
    assert "six separate refits" in note and json.loads(outs[0].read_text())["ok"]
    d = Path(lc.S("t29")["sources"][3]["launch"])
    edit_json(d / "status/e3_after.json", state="error")
    with pytest.raises(L.StageError, match="stage e3_after is error"):
        lc.stage_validate()


def test_the_lock_binds_the_inventory_at_init_and_before_gpu_stages(tmp_path, monkeypatch):
    for d in ("a", "b"):
        (tmp_path / d).mkdir()
    with pytest.raises(L.StageError, match="T29 lock: --inventory-sha256 f+ is not the inventory computed now"):
        launch(tmp_path / "a", monkeypatch, lock_inventory="f" * 64)
    lc, *_ = launch(tmp_path / "b", monkeypatch, lock_inventory="same")
    assert lc.manifest["gpu_allowed"] and lc.check_approval() is None
    m = json.loads((lc.out / "launch_manifest.json").read_text())
    m["approval"]["inventory_sha256"] = "f" * 64
    (lc.out / "launch_manifest.json").write_text(json.dumps(m))
    with pytest.raises(L.StageError, match="is not the inventory computed now"):
        L.T29Confirm(lc.out, root=lc.root).check_approval()


def rows(u=0.2, pen=-0.004, n=300, first=None):
    r = [{"Imagination/epistemic_uncertainty": u, "Imagination/uncertainty": pen, "Imagination/track_lin_vel_xy_exp": 0.7,
          "Imagination/num_valid_imagination_envs": 4096, "Train/mean_episode_length": 900.0, "Train/mean_reward": 20.0 + pen,
          "Loss/surrogate": pen} for _ in range(n)]
    if first:
        r[0].update(first)
    return r


def trained(lc, root, P, edit=None, hist=None, monkeypatch=None):
    (lc.out / "train").mkdir()
    (lc.out / "match").mkdir()
    hist = hist or {}
    for p in lc.S("t29")["pairs"]:
        for a, w in (("ON", -1.0), ("OFF", 0.0)):
            tag, run = p[a], lc.S("runs")[p[a]]
            d = root / "logs" / "offline" / "go2_flat" / f"2026-12-22_{run}"
            d.mkdir(parents=True)
            ra = dict(created_utc=f"2026-12-22T0{run % 10}:00", run_num=run, seed=p["seed"], task="go2_flat", mode="paper_warm",
                      git=dict(commit=lc.manifest["head"], dirty=False),
                      args=dict(run_num=run, startup_resets_sha256=L.sha256(lc.bank(1)[1]), startup_reset_share=lc._q()),
                      initial_policy_checkpoint=dict(sha256=lc.manifest["inputs"]["start_policy"]["sha256"]),
                      world_model_checkpoint=dict(sha256=p["model_sha256"]),
                      resolved_config=dict(policy_training_config=dict(max_iterations=300), environment_config=dict(uncertainty_penalty_weight=w)),
                      runtime=dict(rsl_rl=dict(git=dict(commit=lc.manifest["rsl_rl_rwm"]["head"], dirty=False))))
            if edit:
                edit(tag, ra)
            (d / "run_args.json").write_text(json.dumps(ra))
            (lc.out / "train" / f"{tag}.json").write_text(json.dumps(dict(run_dir=str(d))))
            (lc.out / "train" / f"{tag}.log").write_text(h32.train_log(run=f"/ws/wandb/offline-run-{tag}"))
            hist.setdefault(tag, rows(pen=-0.004 if w else 0.0))
    monkeypatch.setattr(L, "wandb_rows", lambda r: hist[r.rsplit("-", 1)[-1]])


def test_match_passes_with_equal_rollouts_and_the_penalty_paid(tmp_path, monkeypatch):
    lc, P, root, _ = launch(tmp_path, monkeypatch)
    trained(lc, root, P, monkeypatch=monkeypatch)
    outs, note = lc.stage_match()
    assert "6 pairs differ only in the penalty weight" in note
    j = json.loads((lc.out / "match" / "penalty.json").read_text())
    assert j["ok"] and all(j["rollout_before_first_update"][str(k)]["exact"] for k in range(1, 7))   # json keys are strings
    pen = j["realized_penalty"]
    assert pen["ON2901"]["penalty_per_step_mean"] == pytest.approx(-1.0 * 0.2 * 0.02) and pen["OFF2901"]["penalty_per_step_mean"] == 0
    assert pen["ON2901"]["logged_episode_penalty_mean"] == pytest.approx(-0.004) and pen["ON2906"]["updates"] == 300
    assert lc.pipeline_checks() == dict(checkpoints_validated=False, run_args_match=True, rollout_and_penalty=True)


@pytest.mark.parametrize("case, match", [
    ("rollout", "rollout before the first update: Imagination/epistemic_uncertainty"),
    ("valid envs", "rollout before the first update: Imagination/num_valid_imagination_envs"),
    ("off paid", "OFF2903 realized penalty: penalty OFF but a logged episode penalty is non-zero"),
    ("on free", "ON2903 realized penalty: penalty ON but the logged episode penalty"),
    ("on positive", "ON2903 realized penalty: penalty ON but the logged episode penalty"),
    ("short", "ON2903 realized penalty: 299 logged"),
    ("run_args", "OFF: penalty_weight = -1.0"), ("model", "OFF: wm_sha256")])
def test_match_failures_are_named(tmp_path, monkeypatch, case, match):
    lc, P, root, _ = launch(tmp_path, monkeypatch)
    hist = {}
    if case == "rollout":
        hist["OFF2903"] = rows(pen=0.0, first={"Imagination/epistemic_uncertainty": 0.202})
    elif case == "valid envs":
        hist["OFF2903"] = rows(pen=0.0, first={"Imagination/num_valid_imagination_envs": 4000})
    elif case == "off paid":
        hist["OFF2903"] = rows(pen=-1e-9)
    elif case == "on free":
        hist["ON2903"] = rows(pen=0.0)
    elif case == "on positive":
        hist["ON2903"] = rows(first={"Imagination/uncertainty": 1e-6})
    elif case == "short":
        hist["ON2903"] = rows(n=299)

    def edit(tag, ra):
        if tag == "OFF2903" and case == "run_args":
            ra["resolved_config"]["environment_config"]["uncertainty_penalty_weight"] = -1.0
        if tag == "OFF2903" and case == "model":
            ra["world_model_checkpoint"]["sha256"] = "x" * 64
    trained(lc, root, P, edit=edit, hist=hist, monkeypatch=monkeypatch)
    with pytest.raises(L.StageError, match="ON2903 vs OFF2903"):
        lc.stage_match()
    assert match in (lc.out / "match" / "pair_OFF2903.log").read_text()
    assert "MATCH: True" in (lc.out / "match" / "pair_OFF2901.log").read_text()


@pytest.mark.parametrize("weight", [-1.0, 0.0])
def test_penalty_requires_all_updates_and_paired_history(weight):
    h = rows(pen=0.004 * weight)
    assert not L.realized_penalty(h + [{"other": 1}], weight, 300)[0]
    for row in h[1:]:
        del row[L.PEN_KEY]
    assert any("1 logged " + L.PEN_KEY in p for p in L.realized_penalty(h, weight, 300)[0])
    h = rows(pen=0.004 * weight)
    h.append({L.PEN_KEY: h[35].pop(L.PEN_KEY)})
    assert any("paired" in p for p in L.realized_penalty(h, weight, 300)[0])


@pytest.mark.parametrize("key,bad", [(L.U_KEY, float("inf")), (L.PEN_KEY, float("-inf"))])
def test_penalty_rejects_non_finite_history(key, bad):
    h = rows()
    h[20][key] = bad
    assert any("non-finite" in p for p in L.realized_penalty(h, -1.0, 300)[0])


def test_rollout_tolerance_and_history_parsing(tmp_path, monkeypatch):
    p, rec = L.first_rollout_problems(rows(), rows(pen=0.0, first={"Imagination/epistemic_uncertainty": 0.2 * (1 + 5e-4),
                                                                   "Train/mean_episode_length": 850.0}))
    assert p == [] and not rec["exact"] and rec["max_rel_diff"] == pytest.approx(5e-4, rel=1e-3)
    assert {"Imagination/uncertainty", "Train/mean_reward", "Train/mean_episode_length", "Loss/surrogate"}.isdisjoint(rec["keys"])
    assert L.first_rollout_problems(rows(), rows(first={"Imagination/epistemic_uncertainty": 0.2 * 1.002}))[0]
    ok_first = rows(first={"Imagination/uncertainty": 0.0})                # no imagined episode ended before update 1
    assert L.realized_penalty(ok_first, -1.0, 300)[0] == []
    assert "299 logged" in L.realized_penalty(rows(first={"Imagination/epistemic_uncertainty": {"_type": "histogram"}}), -1.0, 300)[0][0]
    assert L.first_rollout_problems([], rows())[0] == ["no logged update"]
    lc, P, root, _ = launch(tmp_path, monkeypatch)
    (lc.out / "train").mkdir()
    (lc.out / "train" / "ON2901.log").write_text(h32.train_log(run=None))
    with pytest.raises(L.StageError, match="names 0 wandb offline runs"):
        lc.history("ON2901")
    with pytest.raises(L.StageError, match="0 run-\\*.wandb files"):
        L.wandb_rows(tmp_path)


def test_verdict_stage_and_completion(tmp_path, monkeypatch):
    lc, P, root, _ = launch(tmp_path, monkeypatch)
    pol = hs.pol([0, 2, 4, 1, 2, 3], [5, 12, 17, 9, 10, 14])
    (lc.out / "report").mkdir()
    (lc.out / "verdict").mkdir()
    (lc.out / "report" / "report.json").write_text(json.dumps(dict(policies=pol, validated_cells=[{}] * 52)))
    outs, note = lc.stage_verdict()
    v = json.loads((lc.out / "verdict" / "verdict.json").read_text())
    assert v["outcome"] == "CONFIRMED" and note == v["label"] and v["rule_sha256"] == lc.S("t29")["rule_sha256"]
    for n, _ in lc.STAGES:
        lc.status_path(n).write_text(json.dumps(dict(state="done", outputs={})))
    assert L.completion(lc) == [] and json.loads((lc.out / "completion.json").read_text())["outcome"] == "CONFIRMED"
    (lc.out / "report" / "report.json").write_text(json.dumps(dict(policies=pol, validated_cells=[{}] * 48)))
    assert L.completion(lc) == ["report validated 48 cells, not 52"]
    monkeypatch.setattr(L.score, "rule_sha256", lambda: "0" * 64)
    with pytest.raises(L.StageError, match="is not the launch's"):
        lc.stage_verdict()


def test_rollout_check_uses_the_first_update_not_a_lone_leading_record():
    lead = {"Data/num_terminations": 3, "_step": 0}
    on, off = [dict(lead)] + rows(), [dict(lead)] + rows(pen=0.0)
    p, rec = L.first_rollout_problems(on, off)
    assert p == [] and rec["exact"] and len(rec["keys"]) == 3
    off[1]["Imagination/track_lin_vel_xy_exp"] = 0.8                      # a real difference in the first update still fails
    assert L.first_rollout_problems(on, off)[0]
    assert L.first_rollout_problems([dict(lead)], [dict(lead)])[0]        # no update logged at all still fails


def _stopped(tmp_path, n_pairs=2):
    src = tmp_path / "logs" / "p2" / "t29_confirm_1219_1642"
    (src / "status").mkdir(parents=True)
    (src / "train").mkdir()
    (src / "match").mkdir()
    settings = dict(t29=dict(pairs=[{}] * n_pairs), cells=[str(src / "eval" / "x")], runs={"ON2901": 6401})
    man = dict(head=L.ADOPT_HEAD, settings=settings, inputs=dict(h24_model=dict(path="h", sha256="ab")))
    (src / "launch_manifest.json").write_text(json.dumps(man))
    (src / "train" / "ON2901.json").write_text("{}")
    (src / "status" / "train.json").write_text(json.dumps(dict(state="done", head=L.ADOPT_HEAD,
                                                               outputs={"train/ON2901.json": L.sha256(src / "train" / "ON2901.json")})))
    (src / "status" / "match.json").write_text(json.dumps(dict(state="error")))
    for k in range(n_pairs):
        (src / "match" / f"pair_OFF290{k + 1}.log").write_text(f"{L.ADOPT_LINE}\nMATCH: False\n")
    new_out = tmp_path / "logs" / "p2" / "t29_adopt_1220_1000"
    new = json.loads(json.dumps(man).replace(str(src), str(new_out)))
    new["settings"]["adopt"] = dict(out=str(src), head=L.ADOPT_HEAD)
    return src, new, new_out


def test_adopt_accepts_only_the_stopped_launch_as_recorded(tmp_path):
    src, man, out = _stopped(tmp_path)
    assert L.adopt_problems(src, man, out) == []
    bad = json.loads(json.dumps(man))
    bad["settings"]["runs"]["ON2901"] = 6413
    assert any("settings differ" in x for x in L.adopt_problems(src, bad, out))
    bad = json.loads(json.dumps(man))
    bad["inputs"]["h24_model"]["sha256"] = "cd"
    assert any("inputs differ" in x for x in L.adopt_problems(src, bad, out))
    (src / "match" / "pair_OFF2902.log").write_text(f"{L.ADOPT_LINE}\n[t29-match] ON2902 realized penalty: x\nMATCH: False\n")
    assert any("pair_OFF2902" in x for x in L.adopt_problems(src, man, out))


@pytest.mark.parametrize("damage", ["train_output", "eval_started", "head", "missing_log"])
def test_adopt_refuses_a_changed_or_evaluated_launch(tmp_path, damage):
    src, man, out = _stopped(tmp_path)
    if damage == "train_output":
        (src / "train" / "ON2901.json").write_text('{"policy": "other"}')
    elif damage == "eval_started":
        (src / "status" / "eval.json").write_text("{}")
    elif damage == "head":
        m = json.loads((src / "launch_manifest.json").read_text())
        m["head"] = "1813e52" + "0" * 33
        (src / "launch_manifest.json").write_text(json.dumps(m))
    else:
        (src / "match" / "pair_OFF2902.log").unlink()
    assert L.adopt_problems(src, man, out)


def test_adopt_stage_list_and_run_check(monkeypatch):
    assert dict(L.T29Adopt.STAGES)["train"] == "cpu" and [n for n, _ in L.T29Adopt.STAGES] == [n for n, _ in L.STAGES]
    assert {n: k for n, k in L.T29Adopt.STAGES if n != "train"} == {n: k for n, k in L.STAGES if n != "train"}
    seen = []
    monkeypatch.setattr(L.T29Confirm, "tables", classmethod(lambda cls: dict(check=lambda s, root=".": seen.append(s["runs"]))))
    L.T29Adopt.tables()["check"](dict(runs={"ON2901": 6401}, other=1))
    assert seen == [{}]                    # only the run-folder refusal is lifted: the adopted runs exist by design


@pytest.mark.parametrize("wrong_commit", [False, True])
def test_adopt_training_then_match_keeps_training_and_evaluation_commits_separate(tmp_path, monkeypatch, wrong_commit):
    # Simulate the original 12 training runs and their first (metadata-only) W&B row.
    old, plan, root, paths = launch(tmp_path, monkeypatch)
    old.manifest["head"] = L.ADOPT_HEAD
    (old.out / "launch_manifest.json").write_text(json.dumps(old.manifest))
    hist = {tag: [{"Data/num_terminations": 0}] + rows(pen=-0.004 if tag.startswith("ON") else 0.0)
            for tag in old.arms()}

    def set_commit(tag, ra):
        if wrong_commit and tag == "OFF2902":
            ra["git"]["commit"] = "f" * 40

    trained(old, root, plan, edit=set_commit, hist=hist, monkeypatch=monkeypatch)
    for tag in old.arms():
        record = old.out / "train" / f"{tag}.json"
        run_dir = Path(json.loads(record.read_text())["run_dir"])
        policy = run_dir / "policy_4597.pt"
        policy.write_text(tag)
        record.write_text(json.dumps(dict(run_dir=str(run_dir), policy=str(policy), policy_sha256=L.sha256(policy))))
        with (old.out / "train" / f"{tag}.log").open("a") as log:
            log.write(f"Training completed. Policy saved to {run_dir.relative_to(root)}.\n")
        if tag.startswith("OFF"):
            (old.out / "match" / f"pair_{tag}.log").write_text(f"{L.ADOPT_LINE}\nMATCH: False\n")
    digests = {str(f.relative_to(old.out)): L.sha256(f) for f in (old.out / "train").iterdir()}
    (old.out / "status" / "train.json").write_text(json.dumps(dict(state="done", head=L.ADOPT_HEAD, outputs=digests)))
    (old.out / "status" / "match.json").write_text(json.dumps(dict(state="error")))

    out = root / "adopt"
    s = json.loads(json.dumps(old.S("t29")))
    settings = json.loads(json.dumps(old.manifest["settings"]).replace(str(old.out), str(out)))
    settings["adopt"] = dict(out=str(old.out), head=L.ADOPT_HEAD)
    L.T29Adopt.init(out, None, paths, settings, root=root, rsl_root=root.parent / "rsl_rl_rwm")
    lc = L.T29Adopt(out, root=root)
    assert lc.manifest["head"] != L.ADOPT_HEAD
    (out / "train").mkdir()
    (out / "match").mkdir()
    lc.stage_train()
    if wrong_commit:
        with pytest.raises(L.StageError, match="lanes differ"):
            lc.stage_match()
        assert "f" * 40 in (out / "match" / "pair_OFF2902.log").read_text()
    else:
        lc.stage_match()
        assert lc.pipeline_checks()["run_args_match"] and lc.pipeline_checks()["rollout_and_penalty"]
        for pair in s["pairs"]:
            expected = json.loads((out / "match" / ("expect_" + pair["OFF"] + ".json")).read_text())
            assert expected["head"] == L.ADOPT_HEAD
        assert len(lc.commands()["eval"]) == 52
    assert not (out / "eval").exists()
