"""T32 launcher (CPU, synthetic, no Isaac Sim): the real-mode lock (both parts named when missing, nothing written), the
dry-run plan (two rounds, a matched control per round, round 2 chained from round 1's policy, model and optimizer), distinct
seeds and run IDs (T28's and earlier ones refused), fresh-folder refusals, the sub-launches' commands (T28's launcher with
one recipe; chained start and model; no START in later rounds), the chain check on round 1's files, and the protocol's
round / stop flow."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

MB = Path(__file__).resolve().parents[2]
for p in (str(MB), str(MB / "analysis"), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)
import go2_t19_launch as t19  # noqa: E402
import go2_t28_launch as t28  # noqa: E402
import go2_t32_launch as L  # noqa: E402
import test_go2_t18_launch as h  # noqa: E402
import test_go2_t19_launch as h19  # noqa: E402


@pytest.fixture(autouse=True)
def no_prefixes(monkeypatch):
    monkeypatch.setattr(t28, "INPUTS", {k: (v[0], None) for k, v in t28.INPUTS.items()})
    monkeypatch.setattr(t19, "INPUTS", {k: (v[0], None) for k, v in t19.INPUTS.items()})
    monkeypatch.delenv("D8_PYTHONPATH", raising=False)


def t28_record(tmp_path, complete=True):
    p = tmp_path / "t28_completion.json"
    p.write_text(json.dumps(dict(complete=complete, problems=[])))
    return p, L.sha256(p)


def lock_args(tmp_path, approval="2026-12-20 10:00 T32 launch approved (Charbel)"):
    p, sha = t28_record(tmp_path)
    return ["--t28-verified", str(p), "--t28-sha256", sha, "--approval", approval]


# ---------------------------------------------------------------- the lock
@pytest.mark.parametrize("drop, want", [
    (("--t28-verified", "--t28-sha256", "--approval"), ["--t28-verified", "--t28-sha256 is missing", "--approval is missing"]),
    (("--approval",), ["--approval is missing"]),
    (("--t28-verified",), ["--t28-verified <path to T28 completion.json> is missing"]),
    (("--t28-sha256",), ["--t28-sha256 is missing"])])
def test_real_mode_refuses_without_both_parts_and_names_them(tmp_path, capsys, monkeypatch, drop, want):
    monkeypatch.setattr(L.T32Round, "init", lambda *a, **k: pytest.fail("a sub-launch was initialized"))
    args = lock_args(tmp_path)
    for flag in drop:
        i = args.index(flag)
        del args[i:i + 2]
    out = tmp_path / "real"
    assert L.main(args + ["--out", str(out)]) == 2
    text = capsys.readouterr().out
    assert "REFUSED" in text and all(w in text for w in want), text
    assert not out.exists()


@pytest.mark.parametrize("approval", ["", "   ", "<approval row>", "PLACEHOLDER", "approved placeholder text"])
def test_placeholder_approvals_are_refused(tmp_path, capsys, approval):
    out = tmp_path / "real"
    assert L.main(lock_args(tmp_path, approval) + ["--out", str(out)]) == 2
    assert "--approval" in capsys.readouterr().out and not out.exists()


def test_t28_record_must_match_its_hash_and_be_complete(tmp_path):
    p, sha = t28_record(tmp_path)
    ok = "2026-12-20 T32 launch approved"
    assert L.lock_problems(str(p), sha, ok) == [] and L.lock_problems(str(p), sha.upper(), ok) == []
    assert "!= --t28-sha256" in L.lock_problems(str(p), "0" * 64, ok)[0]
    assert "no such file" in L.lock_problems(str(tmp_path / "nope.json"), sha, ok)[0]
    p.write_text(json.dumps(dict(complete=False)))
    assert "not record a complete" in L.lock_problems(str(p), L.sha256(p), ok)[0]
    p.write_text("not json")
    assert "not a T28 completion.json" in L.lock_problems(str(p), L.sha256(p), ok)[0]


# ---------------------------------------------------------------- the dry-run plan
def dry(tmp_path, *extra):
    out = tmp_path / "dry"
    assert L.main(["--dry-run", "--out", str(out), *extra]) == 0
    return json.loads((out / "plan.json").read_text()), out


def test_dry_run_binds_two_rounds_with_matched_controls_and_chains_round_2(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(L.T32Round, "__init__", lambda *a, **k: pytest.fail("a launch was opened in a dry run"))
    P, out = dry(tmp_path)
    text = capsys.readouterr().out
    assert sorted(p.name for p in out.iterdir()) == ["plan.json", "plan.txt"]
    assert [r["round"] for r in P["rounds"]] == [1, 2] and P["settings"]["recipe"] == "S"
    r1, r2 = P["rounds"]
    assert [la["name"] for la in r1["launches"]] == ["r1"]
    assert [la["name"] for la in r2["launches"]] == [f"r2_b{k}_{c}" for k in (1, 2, 3) for c in "UF"]
    assert "verdict" not in r1["launches"][0]["stages"] and "refit" not in r2["launches"][1]["stages"]
    assert (r1["start_optimizer"], r2["start_optimizer"]) == (dict(iteration=4298, adam_steps=6000), dict(iteration=4597, adam_steps=12000))
    for b1, b2 in zip(r1["blocks"], r2["blocks"]):
        k = b1["block"]
        l1, l2 = ({x["arm"]: x for x in b["lanes"]} for b in (b1, b2))
        assert set(l1) == {"U", "F"} and set(l2) == {"U", "C", "F"}                   # C_1 = F_1
        assert b1["pair"] == dict(F=l1["F"]["tag"], U=l1["U"]["tag"]) and b2["pair"] == dict(F=l2["C"]["tag"], U=l2["U"]["tag"])
        assert l1["U"]["start"] == l1["F"]["start"] == "H24A (input start_policy)" and b1["refit"]["init"] == "H24 (input h24_model)"
        # every lane of a block-round: one PPO seed, the optimizer of the policy it starts from
        for lanes, b in ((l1, b1), (l2, b2)):
            assert {x["ppo_seed"] for x in lanes.values()} == {b["seed"]}
            assert all(x["optimizer"] == f"Adam state + learning rate restored from {x['start']}" for x in lanes.values())
            assert all(x["updates"] == 300 for x in lanes.values())
        # round 2 starts from round 1's outputs: U_1's policy (U_2, C_2), F_1's policy (F_2), M_1 (C_2's model, U_2's refit init)
        assert l2["U"]["start"] == l2["C"]["start"] and l1["U"]["record"] in l2["U"]["start"]
        assert l1["F"]["record"] in l2["F"]["start"] and l1["U"]["record"] not in l2["F"]["start"]
        assert b2["refit"]["init"] == b1["refit"]["recalibrated"] and l2["C"]["model"].endswith(b1["refit"]["recalibrated"])
        assert l2["U"]["model"].endswith(b2["refit"]["recalibrated"]) and "H24" in l2["F"]["model"]
        assert b1["refit"]["recalibrated"].startswith(str(out / "r1")) and b2["refit"]["recalibrated"].startswith(str(out / f"r2_b{k}_U"))
        u_rec = [x for x in b2["recordings"] if x["chain"] == "U"]
        f_rec = [x for x in b2["recordings"] if x["chain"] != "U"]
        assert {x["policy"] for x in u_rec} == {l2["U"]["start"]} and {x["policy"] for x in f_rec} == {l2["F"]["start"]}
        assert [x["seed"] for x in u_rec] == [x["seed"] for x in f_rec] and len(u_rec) == 4   # shadow on the same seeds
        assert [x["kind"] for x in b1["recordings"]] == list(t28.KINDS)                      # round 1: one shared collection
        for x in b1["lanes"] + b2["lanes"]:                                                  # every run and seed printed
            assert f"lane {x['tag']} run {x['run']} seed {x['ppo_seed']}" in text
        assert all(f"seed {x['seed']}" in text and x["out"] in text for x in b1["recordings"] + b2["recordings"])
    assert all(c in text for c in P["start_cells"]) and "START" not in json.dumps([b["cells"] for b in r2["blocks"]])
    g = P["budget"]
    assert g["counts"] == dict(record=36, refit=6, lane=15, cell=64, retrain=6) and 19 < g["low_h"] < g["high_h"] < 27
    assert f"GPU estimate {g['low_h']:.1f}-{g['high_h']:.1f} h" in text and "[default, UNRESOLVED]" in text


def test_dry_run_settings_are_flags(tmp_path):
    P, _ = dry(tmp_path, "--recipe", "M", "--blocks", "2", "--rounds", "3", "--no-shadow", "--ppo-iterations", "100",
               "--eval-seeds", "92,93,94,95", "--eval-steps", "5000", "--friction", "0.5")
    s = P["settings"]
    assert (s["recipe"], s["blocks"], s["rounds"], s["shadow"], s["eval_seeds"], s["friction"]) == ("M", 2, 3, False, [92, 93, 94, 95], 0.5)
    assert "recipe" not in s["defaulted"] and "run_base" in s["defaulted"]
    assert len(P["rounds"]) == 3 and all(len(r["blocks"]) == 2 for r in P["rounds"])
    assert all(x["chain"] == "U" for r in P["rounds"] for b in r["blocks"] for x in b["recordings"])
    assert P["rounds"][0]["blocks"][0]["refit"]["data"].endswith("r1M/data") and P["rounds"][2]["start_optimizer"]["adam_steps"] == 10000
    assert P["rounds"][0]["blocks"][0]["recordings"][0]["friction"] == 0.5
    assert P["budget"]["exposure_multiple"] == 1.0 and P["quorum"] == 2


def test_dry_run_without_out_uses_a_fresh_temp_folder(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(L.tempfile, "tempdir", str(tmp_path))
    assert L.main(["--dry-run"]) == 0
    out = Path(capsys.readouterr().out.strip().splitlines()[-1].rpartition(" ")[2])
    assert out.name == "plan" and out.parent.name.startswith("t32_dry_") and out.parent.parent == tmp_path
    assert sorted(p.name for p in out.iterdir()) == ["plan.json", "plan.txt"]


# ---------------------------------------------------------------- seeds, runs, folders
def test_run_ids_and_seeds_are_distinct_and_new():
    P = L.plan(L.config(out="x"))
    runs = list(P["runs"].values())
    assert len(runs) == len(set(runs)) == 15 and not set(runs) & L.RESERVED_RUNS
    ppo = [b["seed"] for r in P["rounds"] for b in r["blocks"]]
    rec = [x["seed"] for r in P["rounds"] for b in r["blocks"] for x in b["recordings"] if x["chain"] == "U"]
    assert len(set(ppo)) == 6 and len(set(rec)) == len(rec) == 24 and not set(rec) & L.RESERVED_SEEDS
    assert not set(P["settings"]["eval_seeds"]) & (L.EVAL_USED | set(rec))
    assert {8001, 141, 961, 55, 80, 5801} <= L.RESERVED_PPO_SEEDS | L.RESERVED_SEEDS | L.RESERVED_REFIT_SEEDS | L.EVAL_USED | L.RESERVED_RUNS


@pytest.mark.parametrize("bad, match", [
    (dict(ppo_seeds=[[9101, 9102, 9103], [9201, 9202, 9101]]), "PPO seeds"),       # reused across rounds
    (dict(ppo_seeds=[[8001, 9102, 9103], [9201, 9202, 9203]]), "PPO seeds"),       # T28's
    (dict(ppo_seeds=[[6001, 9102, 9103], [9201, 9202, 9203]]), "PPO seeds"),       # T23's
    (dict(probe_seeds=[[961, 3102, 3103], [3201, 3202, 3203]]), "recording seeds"),
    (dict(batch_seeds=[[3101, 3112, 3113], [3211, 3212, 3213]]), "recording seeds"),   # = a probe seed
    (dict(refit_seeds=[[55, 312, 313], [321, 322, 323]]), "refit seeds"),
    (dict(refit_seeds=[[311, 312, 313], [321, 322, 311]]), "refit seeds"),
    (dict(eval_seeds=[80, 91]), "evaluation seeds"), (dict(eval_seeds=[70, 91]), "evaluation seeds"),
    (dict(eval_seeds=[90]), "evaluation seeds"), (dict(eval_seeds=[90, 91, 92]), "evaluation seeds"),
    (dict(eval_seeds=[90, 3101]), "evaluation seeds"), (dict(run_base=5800), "reuse"), (dict(run_base=5401), "reuse"),
    (dict(ppo_seeds=[[9101, 9102], [9201, 9202]]), "rounds x"), (dict(rounds=1), "rounds must be"),
    (dict(recipe="X"), "recipe"), (dict(update_rule="cumulative"), "not implemented|only 'warm'")])
def test_bad_settings_are_refused(bad, match):
    with pytest.raises(L.StageError, match=match):
        L.plan(L.config(out="x", **bad))


def test_existing_output_folders_are_refused(tmp_path, capsys):
    out = tmp_path / "taken"
    out.mkdir()
    (out / "keep.txt").write_text("x")
    assert L.main(["--dry-run", "--out", str(out)]) == 2
    assert L.main(lock_args(tmp_path) + ["--out", str(out)]) == 2
    assert capsys.readouterr().out.count("exists") == 2 and [p.name for p in out.iterdir()] == ["keep.txt"]
    assert L.main(lock_args(tmp_path) + ["--out", str(tmp_path / "none"), "--resume"]) == 2       # nothing to resume


# ---------------------------------------------------------------- sub-launches: T28's launcher, bound by the plan
def repo(tmp_path, monkeypatch):
    root, paths = h19.repo(tmp_path, monkeypatch)
    for rel in set(L.CODE) - set(t19.CODE):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(f"# {rel}\n")
    subprocess.run(h.GIT + ["add", "-A"], cwd=root, check=True)
    subprocess.run(h.GIT + ["commit", "-qm", "t32"], cwd=root, check=True)
    for k in t28.EXTRA_HELD:
        p = root / "logs" / "in" / f"{k}.npz"
        p.write_bytes(k.encode())
        paths[k] = str(p)
    for k in ("u1", "f1", "m1"):
        (root / "logs" / "in" / f"{k}.pt").write_bytes(k.encode())
    return root, paths


def sub(root, paths, cls, name, r, blocks, chain, lock=None, **inputs):
    P = L.plan(L.config(out=str(root / "t32")))
    held = {str(root / "logs" / "in" / "u1.pt"): L.sha256(root / "logs" / "in" / "u1.pt")} if r > 1 else {}
    cls.init(root / "t32" / name, lock, dict(paths, **inputs), L.launch_settings(P, r, blocks, chain, held), root=root,
             rsl_root=root.parent / "rsl_rl_rwm")
    return cls(root / "t32" / name, root=root), P


def arg(c, flag):
    return c[c.index(flag) + 1]


def test_round_1_is_t28_with_one_recipe(tmp_path, monkeypatch):
    root, paths = repo(tmp_path, monkeypatch)
    lc, P = sub(root, paths, L.T32Round, "r1", 1, [1, 2, 3], "U")
    assert lc.arms() == ("F9101", "U9101", "F9102", "U9102", "F9103", "U9103") and lc.rounds() == ["1S", "2S", "3S"]
    assert lc.S("runs") == {t: P["runs"][t] for t in lc.arms()} and not lc.manifest["gpu_allowed"]
    c = lc.commands()
    assert "verdict" not in c and any("test_go2_t32_launch.py" in x for x in c["preflight"][0])
    assert [arg(x, "--seed") for x in c["record"]] == [str(s) for k in (1, 2, 3) for s in (3100 + k, 3110 + k, 3120 + k, 3130 + k)]
    assert {arg(x, "--checkpoint") for x in c["record"]} == {paths["start_policy"]}
    assert [arg(x, "--init") for x in c["refit"]] == [paths["h24_model"]] * 3 and [arg(x, "--seed") for x in c["refit"]] == ["311", "312", "313"]
    assert all(arg(x, "--start-sha256") == lc.manifest["inputs"]["start_policy"]["sha256"] for x in c["split"])
    for f, u in zip(c["train"][::2], c["train"][1::2]):
        assert "--init-policy-optimizer" in f and "--init-policy-optimizer" in u and arg(f, "--init-policy-checkpoint") == paths["start_policy"]
        assert [i for i, (a, b) in enumerate(zip(f, u)) if a != b] == [f.index("--wm-checkpoint") + 1, f.index("paper_warm") + 1]
        assert arg(f, "--wm-checkpoint") == paths["h24_model"] and arg(u, "--wm-checkpoint").endswith("run/t19u_wm.pt")
    assert len(c["eval"]) == (1 + 6) * 2 * 2 and len(c["match"]) == 3
    assert len(c["prepare"]) == 3 and all("shift_rest.npz" in " ".join(x) and "nominal_half.npz" not in " ".join(x) for x in c["prepare"])


def test_round_2_launches_start_from_round_1s_policy_model_and_optimizer(tmp_path, monkeypatch):
    root, paths = repo(tmp_path, monkeypatch)
    u1, f1, m1 = (str(root / "logs" / "in" / f"{k}.pt") for k in ("u1", "f1", "m1"))
    lu, _ = sub(root, paths, L.T32Chain, "r2_b2_U", 2, [2], "U", start_policy=u1, h24_model=m1)
    c = lu.commands()
    assert lu.arms() == ("C9202", "U9202") and lu.rounds() == ["2S"] and lu.S("start_optimizer") == [4597, 12000]
    assert {arg(x, "--checkpoint") for x in c["record"]} == {u1} and [arg(x, "--seed") for x in c["record"]] == ["3202", "3212", "3222", "3232"]
    assert [arg(x, "--init") for x in c["refit"]] == [m1] and arg(c["refit"][0], "--seed") == "322"
    cc, uu = c["train"]
    assert arg(cc, "--wm-checkpoint") == m1 and arg(uu, "--wm-checkpoint") == str(lu.round_model("2S"))
    assert arg(cc, "--init-policy-checkpoint") == arg(uu, "--init-policy-checkpoint") == u1 and "--init-policy-optimizer" in cc
    assert arg(cc, "--seed") == arg(uu, "--seed") == "9202"
    assert len(c["eval"]) == 2 * 2 * 2 and not any("START" in arg(x, "--out_csv") for x in c["eval"])
    assert u1 in lu.held_out() and "START" not in [t for t in lu.arms()]
    lf, _ = sub(root, paths, L.T32Shadow, "r2_b2_F", 2, [2], "F", start_policy=f1)
    c = lf.commands()
    assert lf.arms() == ("F9202",) and lf.rounds() == [] and [n for n, _ in lf.STAGES] == \
        ["import_check", "preflight", "record", "train", "eval", "report"]
    assert {arg(x, "--checkpoint") for x in c["record"]} == {f1} and [arg(x, "--seed") for x in c["record"]] == ["3202", "3212", "3222", "3232"]
    (t,) = c["train"]
    assert arg(t, "--wm-checkpoint") == paths["h24_model"] and arg(t, "--init-policy-checkpoint") == f1 and arg(t, "--seed") == "9202"
    assert len(c["eval"]) == 4 and lf.lane_q("F9202") == lf._q()


def test_gpu_stages_need_the_lock_and_it_is_rechecked(tmp_path, monkeypatch):
    root, paths = repo(tmp_path, monkeypatch)
    calls = []
    fake = {n: (lambda n=n: calls.append(n) or ([], "ok")) for n, _ in L.T32Round.STAGES}
    lc, _ = sub(root, paths, L.T32Round, "cpu", 1, [1, 2, 3], "U")
    assert lc.run(stages=fake) == "needs_approval:record" and calls == ["import_check", "preflight"]
    p, sha = t28_record(tmp_path)
    lock = dict(t28_verified=str(p), t28_sha256=sha, approval="2026-12-20 T32 launch approved")
    with pytest.raises(L.StageError, match="placeholder"):
        sub(root, paths, L.T32Round, "bad", 1, [1, 2, 3], "U", lock=dict(lock, approval="<row>"))
    assert not (root / "t32" / "bad").exists()
    lc, _ = sub(root, paths, L.T32Round, "gpu", 1, [1, 2, 3], "U", lock=lock)
    assert lc.manifest["gpu_allowed"]
    lc.check_approval()
    p.write_text(json.dumps(dict(complete=True, edited=1)))
    with pytest.raises(L.StageError, match="T32 lock"):
        lc.check_approval()


def test_chain_inputs_come_from_round_1s_checked_files(tmp_path, monkeypatch):
    root, paths = repo(tmp_path, monkeypatch)
    lc, P = sub(root, paths, L.T32Round, "r1", 1, [1, 2, 3], "U")
    pol = {}
    for tag in lc.arms():
        run = root / "logs" / "offline" / "go2_flat" / f"2026-12-21_{P['runs'][tag]}"
        run.mkdir(parents=True)
        (run / "policy_4597.pt").write_bytes(tag.encode())
        (lc.out / "train").mkdir(exist_ok=True)
        (lc.out / "train" / f"{tag}.log").write_text(f"Learning iteration 4597/4597\nTraining completed. Policy saved to "
                                                     f"logs/offline/go2_flat/{run.name}.\n")
        (lc.out / "train" / f"{tag}.json").write_text(json.dumps(dict(policy=str(run / "policy_4597.pt"),
                                                                      policy_sha256=L.sha256(run / "policy_4597.pt"))))
        pol[tag] = str(run / "policy_4597.pt")
    m = lc.round_model("2S")
    m.parent.mkdir(parents=True)
    m.write_bytes(b"M_1,2")
    for n, _ in lc.STAGES:
        outs = {"retrain/r2S/run/t19u_wm.pt": L.sha256(m)} if n == "retrain" else {}
        lc.status_path(n).write_text(json.dumps(dict(state="done", outputs=outs)))
    (lc.out / "report").mkdir()
    (lc.out / "report" / "report.json").write_text(json.dumps(dict(validated_cells=[0] * 28)))
    pr = L.Protocol(P, None, root=root)
    ch = pr.chain_inputs(2, 2)
    assert ch == dict(U=(pol["U9102"], L.sha256(pol["U9102"])), F=(pol["F9102"], L.sha256(pol["F9102"])), M=(str(m), L.sha256(m)))
    m.write_bytes(b"changed")
    with pytest.raises(L.StageError, match="retrain stage's recorded output|outputs changed"):
        pr.chain_inputs(2, 2)
    m.write_bytes(b"M_1,2")
    lc.status_path("retrain").write_text(json.dumps(dict(state="done", outputs={})))      # the model is not a recorded output
    with pytest.raises(L.StageError, match="retrain stage's recorded output"):
        pr.chain_inputs(2, 2)
    (lc.out / "report" / "report.json").write_text(json.dumps(dict(validated_cells=[0] * 27)))
    with pytest.raises(L.StageError, match="not complete"):
        pr.chain_inputs(2, 2)


# ---------------------------------------------------------------- the protocol's flow (sub-launches faked)
def protocol(tmp_path, monkeypatch, states=None, readouts=None):
    P = L.plan(L.config(out=str(tmp_path / "t32")))
    (tmp_path / "t32" / "status").mkdir(parents=True)
    calls = []

    def fake_sub(self, name, cls, settings, paths, expect=None):
        calls.append(dict(name=name, cls=cls.__name__, blocks=[x["block"] for x in settings["lanes"]], paths=paths, expect=expect,
                          lanes=settings["lanes"]))
        return (states or {}).get(name, ("done", "complete"))
    chain = lambda self, r, k: dict(U=(f"u{r - 1}{k}.pt", "su"), F=(f"f{r - 1}{k}.pt", "sf"), M=(f"m{r - 1}{k}.pt", "sm"))
    seen = []

    def fake_score(self, r, gates):
        seen.append((r, dict(gates)))
        return dict(outcome="SCORED", reasons=[], quorum=2, **(readouts or {}).get(r, dict(continuing=[1, 2, 3], next_round=True)))
    monkeypatch.setattr(L.Protocol, "sub", fake_sub)
    monkeypatch.setattr(L.Protocol, "chain_inputs", chain)
    monkeypatch.setattr(L.Protocol, "score", fake_score)
    code = L.Protocol(P, dict(t28_sha256="x"), paths=dict(e16_asset="e")).run()
    return code, calls, seen, json.loads((tmp_path / "t32" / "completion.json").read_text())


def test_protocol_runs_round_1_then_chains_every_block(tmp_path, monkeypatch):
    code, calls, seen, comp = protocol(tmp_path, monkeypatch)
    assert code == 0 and comp["complete"] and comp["stopped_early"] is None and comp["final_round"] == 2
    assert [c["name"] for c in calls] == ["r1"] + [f"r2_b{k}_{x}" for k in (1, 2, 3) for x in "UF"]
    assert calls[0]["blocks"] == [1, 2, 3] and calls[0]["paths"] == dict(e16_asset="e")
    for k in (1, 2, 3):
        u, f = calls[2 * k - 1], calls[2 * k]
        assert (u["cls"], f["cls"]) == ("T32Chain", "T32Shadow")
        assert u["paths"] == dict(e16_asset="e", start_policy=f"u1{k}.pt", h24_model=f"m1{k}.pt") and u["expect"] == dict(start_policy="su", h24_model="sm")
        assert f["paths"] == dict(e16_asset="e", start_policy=f"f1{k}.pt") and f["expect"] == dict(start_policy="sf")
        assert u["lanes"] == [dict(block=k, seed=9200 + k, F=f"C{9200 + k}", U=f"U{9200 + k}")]
        assert f["lanes"] == [dict(block=k, seed=9200 + k, F=f"F{9200 + k}", U=None)]
    assert seen == [(1, {}), (2, {})]


def test_protocol_stops_on_gates_and_on_the_stop_rule(tmp_path, monkeypatch):
    code, calls, seen, comp = protocol(tmp_path / "a", monkeypatch, states={"r1": ("gate_failed", "gate_failed:e3_after: Q1")})
    assert code == 3 and comp["complete"] and "STOP-GATE in round 1" in comp["stopped_early"] and [c["name"] for c in calls] == ["r1"]
    code, calls, seen, comp = protocol(tmp_path / "b", monkeypatch, readouts={1: dict(continuing=[2], next_round=False)})
    assert code == 3 and "stop rule after round 1" in comp["stopped_early"] and [c["name"] for c in calls] == ["r1"]
    code, calls, seen, comp = protocol(tmp_path / "c", monkeypatch, readouts={1: dict(continuing=[1, 3], next_round=True)},
                                       states={"r2_b1_U": ("gate_failed", "NO_STOP_WEIGHT")})
    assert code == 0 and [c["name"] for c in calls] == ["r1", "r2_b1_U", "r2_b3_U", "r2_b3_F"]   # no F_2 for a stopped block
    assert seen[-1] == (2, {"r2b1": "NO_STOP_WEIGHT"})
    code, calls, seen, comp = protocol(tmp_path / "d", monkeypatch, states={"r2_b2_F": ("error", "blocked:train")})
    assert code == 1 and not comp["complete"] and "r2_b2_F" in comp["problems"][0]


def test_swapped_restores_module_globals():
    before = t28.ARMS
    with pytest.raises(RuntimeError):
        with L.swapped(t28, ARMS=("F",)):
            assert t28.ARMS == ("F",)
            raise RuntimeError
    assert t28.ARMS == before
