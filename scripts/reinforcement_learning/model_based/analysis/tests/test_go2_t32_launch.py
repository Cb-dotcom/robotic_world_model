"""T32 launcher (CPU, synthetic, no Isaac Sim): the real-mode lock (both parts named when missing, nothing written), the
dry-run plan (two rounds, a matched control per round, round 2 chained from round 1's policy, model and optimizer), distinct
seeds and run IDs (T28's and earlier ones refused), fresh-folder refusals, the sub-launches' commands (T28's launcher with
one recipe; chained start and model; no START in later rounds), the chain check on round 1's files, and the protocol's
round / stop flow, the round >= 2 optimizer expectation from round r-1's log (no checkpoint fallback), the round >= 2
saved-optimizer check on the scheduled saves (first scheduled and final checkpoint), CALIBRATION_DEGENERATE in rounds >= 2
(stop / reuse-previous; round 1 unchanged), the lock bound to the T28 verifier's verify.json, T28's verdict and the recipe's
pass flag (re-checked at every GPU stage and on resume), and the cost of every attempted sub-launch, stopped ones included."""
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


def t28_record(tmp_path, passes=None, run="logs/p2/t28_retention_1215_1830", report_sha=None, comp=True, **verify):
    """A synthetic verified T28 launch: its folder under <tmp>/t28root (completion, verdict on its report, arms' pass
    flags) and the verifier's verify.json naming it relative to that root, as approvals/t28_verify.py writes it."""
    root = tmp_path / "t28root"
    folder = root / run
    for d in ("verdict", "report"):
        (folder / d).mkdir(parents=True, exist_ok=True)
    (folder / "launch_manifest.json").write_text(json.dumps(dict(head="1cc4dd1")))
    (folder / "completion.json").write_text(json.dumps(dict(complete=comp, problems=[] if comp else ["x"])))
    (folder / "report" / "report.json").write_text(json.dumps(dict(policies={})))
    passes = dict(S=False, M=True) if passes is None else passes          # T28's verified outcome
    (folder / "verdict" / "verdict.json").write_text(json.dumps(dict(
        outcome="SHIFT_ONLY_RETAINS", report_sha256=report_sha or L.sha256(folder / "report" / "report.json"),
        arms={k: dict(passes=v) for k, v in passes.items()})))
    v = tmp_path / "t28_verify" / "verify.json"
    v.parent.mkdir(exist_ok=True)
    v.write_text(json.dumps(dict(dict(run=run, ok=True, complete=True, problems=[], tool_sha256=L.T28_VERIFIER_SHA256), **verify)))
    return v, L.sha256(v), root


def make_lock(tmp_path, recipe="M", approval="2026-12-20 T32 launch approved", **kw):
    v, sha, root = t28_record(tmp_path, **kw)
    lock = dict(t28_verified=str(v), t28_sha256=sha, t28_root=str(root), recipe=recipe, approval=approval)
    return dict(lock, t28=L.t28_evidence(v, root, recipe)[1])


def lock_args(tmp_path, approval="2026-12-20 10:00 T32 launch approved (Charbel)", **kw):
    p, sha, root = t28_record(tmp_path, **kw)
    return ["--t28-verified", str(p), "--t28-sha256", sha, "--t28-root", str(root), "--approval", approval]


# ---------------------------------------------------------------- the lock
@pytest.mark.parametrize("drop, want", [
    (("--t28-verified", "--t28-sha256", "--approval"), ["--t28-verified", "--t28-sha256 is missing", "--approval is missing"]),
    (("--approval",), ["--approval is missing"]),
    (("--t28-verified",), ["--t28-verified <path to the T28 verifier's verify.json> is missing"]),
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


OK = "2026-12-20 T32 launch approved"


def problems(tmp_path, recipe="M", **kw):
    v, sha, root = t28_record(tmp_path, **kw)
    return L.lock_problems(dict(t28_verified=str(v), t28_sha256=sha, t28_root=str(root), recipe=recipe, approval=OK))


def test_verified_t28_record_passes_and_is_recorded(tmp_path):
    assert problems(tmp_path) == [] and problems(tmp_path, recipe="S", passes=dict(S=True, M=False)) == []
    v, sha, root = t28_record(tmp_path)
    assert L.lock_problems(dict(t28_verified=str(v), t28_sha256=sha.upper(), t28_root=str(root), recipe="M", approval=OK)) == []
    q, rec = L.t28_evidence(v, root, "M")
    folder = root / "logs/p2/t28_retention_1215_1830"
    assert q == [] and rec == dict(verify_sha256=sha, run=str(folder), outcome="SHIFT_ONLY_RETAINS", recipe="M", recipe_passes=True,
                                   **{f"{k}_sha256": L.sha256(folder / f) for k, f in L.T28_FILES.items()})
    v2 = tmp_path / "abs.json"                                                      # an absolute run folder needs no root
    v2.write_text(json.dumps(dict(json.loads(v.read_text()), run=str(folder))))
    assert L.t28_evidence(v2, "/nowhere", "M")[0] == []


@pytest.mark.parametrize("kw, match", [
    (dict(ok=False), "ok is False"), (dict(ok=1), "ok is 1"), (dict(complete=False), "complete is False"),
    (dict(problems=["x"]), "problems is"), (dict(tool_sha256="0" * 64), "tool_sha256"),
    (dict(run="logs/p2/elsewhere"), "no launch_manifest.json"),
    (dict(comp=False), "does not record a complete T28 launch"),
    (dict(report_sha="a" * 64), "is not report.json's"),
    (dict(passes=dict(S=True, M=False)), "arms.M.passes is False"),                 # the other recipe passed: still refused
    (dict(passes=dict(S=True)), "without arms.M"),
    (dict(passes=dict(M="true")), "arms.M.passes is 'true'")])
def test_each_t28_refusal_is_named(tmp_path, kw, match):
    if "run" in kw:                                                                 # verify.json names a folder that is not there
        v, sha, root = t28_record(tmp_path)
        v.write_text(json.dumps(dict(json.loads(v.read_text()), run=kw["run"])))
        got = L.lock_problems(dict(t28_verified=str(v), t28_sha256=L.sha256(v), t28_root=str(root), recipe="M", approval=OK))
    else:
        got = problems(tmp_path, **kw)
    assert any(match in x for x in got), got


def test_t28_record_must_match_its_hash_and_parse(tmp_path):
    v, sha, root = t28_record(tmp_path)
    lock = dict(t28_verified=str(v), t28_sha256=sha, t28_root=str(root), recipe="M", approval=OK)
    assert "!= --t28-sha256" in L.lock_problems(dict(lock, t28_sha256="0" * 64))[0]
    assert "no such file" in L.lock_problems(dict(lock, t28_verified=str(tmp_path / "nope.json")))[0]
    assert "no launch_manifest.json" in L.lock_problems(dict(lock, t28_root=str(tmp_path / "other")))[0]   # wrong --t28-root
    v.write_text("not json")
    assert "not a T28 verify.json" in L.lock_problems(dict(lock, t28_sha256=L.sha256(v)))[0]


def test_recipe_that_failed_is_refused_by_main_even_if_the_other_passed(tmp_path, capsys):
    out = tmp_path / "real"
    assert L.main(lock_args(tmp_path, passes=dict(S=True, M=False)) + ["--out", str(out)]) == 2      # default recipe M
    assert "arms.M.passes is False" in capsys.readouterr().out and not out.exists()
    assert L.main(lock_args(tmp_path, passes=dict(S=False, M=True)) + ["--recipe", "S", "--out", str(out)]) == 2
    assert "arms.S.passes is False" in capsys.readouterr().out and not out.exists()


def test_main_records_the_t28_evidence_in_the_lock_and_resume_rechecks_it(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(L.Protocol, "run", lambda self: seen.append(self.lock) or 0)
    out = tmp_path / "real"
    args = lock_args(tmp_path) + ["--out", str(out)]
    assert L.main(args) == 0
    lock = json.loads((out / "t32_manifest.json").read_text())["lock"]
    assert lock == seen[0] and lock["recipe"] == "M" and lock["t28"]["recipe_passes"] is True
    assert set(lock["t28"]) >= {f"{k}_sha256" for k in ("verify", "launch_manifest", "completion", "verdict", "report")}
    assert L.main(args + ["--resume"]) == 0
    folder = Path(lock["t28"]["run"])
    (folder / "launch_manifest.json").write_text("{}")                             # T28's manifest edited after the launch
    assert L.main(args + ["--resume"]) == 2 and len(seen) == 2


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
    assert [r["round"] for r in P["rounds"]] == [1, 2] and P["settings"]["recipe"] == "M"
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
    assert f"core protocol only: {g['low_h']:.1f}-{g['high_h']:.1f} h" in text and "UNRESOLVED" not in text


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
    assert len(runs) == len(set(runs)) == 18 and not set(runs) & L.RESERVED_RUNS
    assert sorted(runs) == list(range(6201, 6216)) + [6301, 6302, 6303]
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


OPT2 = [4597, 12000, "2.400000e-04"]          # round 2's expected start optimizer, as round 1's log would record it


def sub(root, paths, cls, name, r, blocks, chain, lock=None, cal="stop", prev=None, **inputs):
    P = L.plan(L.config(out=str(root / "t32"), cal_degenerate=cal))
    held = {str(root / "logs" / "in" / "u1.pt"): L.sha256(root / "logs" / "in" / "u1.pt")} if r > 1 else {}
    cls.init(root / "t32" / name, lock, dict(paths, **inputs),
             L.launch_settings(P, r, blocks, chain, held, OPT2 if r > 1 else None, prev), root=root, rsl_root=root.parent / "rsl_rl_rwm")
    return cls(root / "t32" / name, root=root), P


def arg(c, flag):
    return c[c.index(flag) + 1]


def test_round_1_is_t28_with_one_recipe(tmp_path, monkeypatch):
    root, paths = repo(tmp_path, monkeypatch)
    lc, P = sub(root, paths, L.T32Round, "r1", 1, [1, 2, 3], "U")
    assert lc.arms() == ("F9101", "U9101", "F9102", "U9102", "F9103", "U9103") and lc.rounds() == ["1M", "2M", "3M"]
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
    assert len(c["prepare"]) == 3 and all("nominal_half.npz" in " ".join(x) and "shift_rest.npz" not in " ".join(x) for x in c["prepare"])


def test_round_2_launches_start_from_round_1s_policy_model_and_optimizer(tmp_path, monkeypatch):
    root, paths = repo(tmp_path, monkeypatch)
    u1, f1, m1 = (str(root / "logs" / "in" / f"{k}.pt") for k in ("u1", "f1", "m1"))
    lu, _ = sub(root, paths, L.T32Chain, "r2_b2_U", 2, [2], "U", start_policy=u1, h24_model=m1)
    c = lu.commands()
    assert lu.arms() == ("C9202", "U9202") and lu.rounds() == ["2M"] and lu.S("start_optimizer") == OPT2
    assert {arg(x, "--checkpoint") for x in c["record"]} == {u1} and [arg(x, "--seed") for x in c["record"]] == ["3202", "3212", "3222", "3232"]
    assert [arg(x, "--init") for x in c["refit"]] == [m1] and arg(c["refit"][0], "--seed") == "322"
    cc, uu = c["train"]
    assert arg(cc, "--wm-checkpoint") == m1 and arg(uu, "--wm-checkpoint") == str(lu.round_model("2M"))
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
    lock = make_lock(tmp_path)
    for bad, match, name in ((dict(lock, approval="<row>"), "placeholder", "bad"), (dict(lock, recipe="S"), "recipe S", "bad2"),
                             ({k: v for k, v in lock.items() if k != "t28"}, "no T28 record", "bad3")):
        with pytest.raises(L.StageError, match=match):
            sub(root, paths, L.T32Round, name, 1, [1, 2, 3], "U", lock=bad)
        assert not (root / "t32" / name).exists()
    lc, _ = sub(root, paths, L.T32Round, "gpu", 1, [1, 2, 3], "U", lock=lock)
    assert lc.manifest["gpu_allowed"] and lc.manifest["approval"]["t28"] == lock["t28"]
    lc.check_approval()
    verdict = Path(lock["t28"]["run"]) / "verdict" / "verdict.json"
    good = verdict.read_text()
    verdict.write_text(good.replace('"outcome"', '"note": 1, "outcome"'))       # still passes, but not the recorded file
    with pytest.raises(L.StageError, match="T32 lock: the T28 record changed since the launch: verdict_sha256"):
        lc.check_approval()
    verdict.write_text(good)
    lc.check_approval()
    Path(lock["t28_verified"]).write_text("{}")
    with pytest.raises(L.StageError, match="T32 lock"):
        lc.check_approval()


RUN = "/workspace/wt/t32/wandb/offline-run-20261218_090000-abcd1234"


def train_log(start=4298, n=300, steps=6000, run=RUN):
    """A round-1 lane's log as e1_train writes it: wandb's closing lines (with its colour codes) name the offline run."""
    L_ = [f"[t22] optimizer continued from /x/policy_{start}.pt: learning rate 2.562891e-04, Adam steps [{steps}]"]
    L_ += [f" Learning iteration {start + i}/{start + n - 1} " for i in range(n)]
    if run:
        L_ += ["\x1b[1;34mwandb\x1b[0m: You can sync this run to the cloud by running:",
               f"\x1b[1;34mwandb\x1b[0m: \x1b[1mwandb sync {run}\x1b[0m",
               f"\x1b[1;34mwandb\x1b[0m: Find logs at: \x1b[1;35m{run.split('/workspace/wt/t32/')[-1]}/logs\x1b[0m"]
    return "\n".join(L_) + "\n"


def test_recorded_optimizer_reads_the_log_and_its_wandb_run(tmp_path, monkeypatch):
    runs, lrs = [], {RUN: [2.5e-4] * 299 + [2.4e-4]}
    monkeypatch.setattr(L, "wandb_lrs", lambda r: runs.append(r) or lrs.get(r, []))
    p = tmp_path / "t.log"
    p.write_text(train_log())
    assert L.recorded_optimizer(p) == OPT2 and runs == [RUN]
    lrs[RUN] = [2.5e-4, 2.5e-4, 1.23456789e-4]
    p.write_text(train_log(n=3, steps=12000))
    assert L.recorded_optimizer(p) == [4300, 12060, "1.234568e-04"]
    for text, match in ((train_log(run=None), "names 0 wandb offline runs"), ("", "no unique restored-optimizer line"),
                        (train_log() + f"wandb sync {RUN}x\n", "names 2 wandb offline runs"),
                        (train_log(n=4, steps=12000), "3 learning rates for 4 logged iterations")):
        p.write_text(text)
        with pytest.raises(L.StageError, match=match):
            L.recorded_optimizer(p)
    with pytest.raises(L.StageError, match="no unique"):
        L.recorded_optimizer(tmp_path / "missing.log")


def test_wandb_lrs_needs_exactly_one_run_file(tmp_path):
    with pytest.raises(L.StageError, match="0 run-\\*.wandb files"):
        L.wandb_lrs(tmp_path)
    P = L.plan(L.config(out="x"))
    with pytest.raises(L.StageError, match="round 1's training log"):
        L.launch_settings(P, 2, [1], "U", {})


def test_chain_inputs_come_from_round_1s_checked_files(tmp_path, monkeypatch):
    root, paths = repo(tmp_path, monkeypatch)
    lc, P = sub(root, paths, L.T32Round, "r1", 1, [1, 2, 3], "U")
    monkeypatch.setattr(L, "wandb_lrs", lambda r: [2.5e-4] * 299 + [2.4e-4])
    pol = {}
    for tag in lc.arms():
        run = root / "logs" / "offline" / "go2_flat" / f"2026-12-21_{P['runs'][tag]}"
        run.mkdir(parents=True)
        (run / "policy_4597.pt").write_bytes(tag.encode())
        (lc.out / "train").mkdir(exist_ok=True)
        (lc.out / "train" / f"{tag}.log").write_text(train_log() + f"Training completed. Policy saved to logs/offline/go2_flat/{run.name}.\n")
        (lc.out / "train" / f"{tag}.json").write_text(json.dumps(dict(policy=str(run / "policy_4597.pt"),
                                                                      policy_sha256=L.sha256(run / "policy_4597.pt"))))
        pol[tag] = str(run / "policy_4597.pt")
    m = lc.round_model("2M")
    m.parent.mkdir(parents=True)
    m.write_bytes(b"M_1,2")
    for n, _ in lc.STAGES:
        outs = {"retrain/r2M/run/t19u_wm.pt": L.sha256(m)} if n == "retrain" else {}
        lc.status_path(n).write_text(json.dumps(dict(state="done", outputs=outs)))
    (lc.out / "report").mkdir()
    (lc.out / "report" / "report.json").write_text(json.dumps(dict(validated_cells=[0] * 28)))
    pr = L.Protocol(P, None, root=root)
    ch = pr.chain_inputs(2, 2)
    assert ch == dict(U=(pol["U9102"], L.sha256(pol["U9102"])), F=(pol["F9102"], L.sha256(pol["F9102"])), M=(str(m), L.sha256(m)),
                      opt=dict(U=OPT2, F=OPT2), cal=None)                  # no recorded stop_settings.json: no reuse later
    log = lc.out / "train" / "F9102.log"
    good = log.read_text()
    log.write_text(good.replace("Adam steps [6000]", "Adam steps [5000]"))       # round 1 restored another optimizer
    with pytest.raises(L.StageError, match="the plan expects 4597 / 12000"):
        pr.chain_inputs(2, 2)
    log.write_text(train_log(run=None) + good.splitlines(True)[-1])              # the log names no wandb run: stop
    with pytest.raises(L.StageError, match="names 0 wandb offline runs"):
        pr.chain_inputs(2, 2)
    log.write_text(good)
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
                          lanes=settings["lanes"], opt=settings["start_optimizer"], cal=settings["cal_degenerate"]))
        return (states or {}).get(name, ("done", "complete"))
    chain = lambda self, r, k: dict(U=(f"u{r - 1}{k}.pt", "su"), F=(f"f{r - 1}{k}.pt", "sf"), M=(f"m{r - 1}{k}.pt", "sm"),
                                    opt=dict(U=OPT2, F=[4597, 12000, "9.000000e-05"]))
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
    assert calls[0]["opt"] == [4298, 6000, "2.562891e-04"] and {c["cal"] for c in calls} == {"reuse-previous"}
    assert [c["opt"] for c in calls[1:3]] == [OPT2, [4597, 12000, "9.000000e-05"]]     # each chain's own round-1 log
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


def test_a_chain_without_a_recorded_learning_rate_stops_before_round_2(tmp_path, monkeypatch):
    def no_lr(self, r, k):
        raise L.StageError("x.log: names 0 wandb offline runs ('wandb sync' lines), expected 1")
    monkeypatch.setattr(L.Protocol, "chain_inputs", no_lr)
    P = L.plan(L.config(out=str(tmp_path / "t32")))
    (tmp_path / "t32" / "status").mkdir(parents=True)
    names = []
    monkeypatch.setattr(L.Protocol, "sub", lambda self, name, *a, **k: names.append(name) or ("done", "complete"))
    monkeypatch.setattr(L.Protocol, "score", lambda self, r, g: dict(outcome="SCORED", reasons=[], quorum=2, continuing=[1, 2, 3],
                                                                     next_round=True))
    assert L.Protocol(P, dict(t28_sha256="x")).run() == 1 and names == ["r1"]
    comp = json.loads((tmp_path / "t32" / "completion.json").read_text())
    assert not comp["complete"] and "round 2 block 1: x.log: names 0 wandb offline runs" in comp["problems"][0]


# ---------------------------------------------------------------- the cost of every attempt, stopped ones included
def npz(path, envs=64, steps=5000):
    import numpy as np
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, metadata=np.array(json.dumps(dict(num_envs=envs, num_steps=steps))))


def gate_stopped_launch(folder):
    """A sub-launch stopped by the calibration gate after one failed record attempt: the retried record stage wrote its
    four recordings and collection log, then raised CALIBRATION_DEGENERATE; the first attempt left one recording and
    one cut-off file, no log."""
    (folder / "status").mkdir(parents=True)
    for name, state, wall in (("import_check", "done", 4.0), ("preflight", "done", 30.0), ("record.attempt1", "error", 500.0),
                              ("record", "gate_failed", 1400.0)):
        (folder / "status" / f"{name}.json").write_text(json.dumps(dict(stage=name, state=state, wall_s=wall)))
    for k in t28.KINDS:
        npz(folder / "record" / "r1" / f"{k}.npz")
    entries = [dict(kind=k, file=str(folder / "record" / "r1" / f"{k}.npz"), env_steps=320000, exposure_s=6400.0, falls=f,
                    resets=200 + f) for k, f in zip(t28.KINDS, (3, 2, 0, 0))]
    (folder / "record" / "collection_log.json").write_text(json.dumps(t19.collection_log(entries)))
    npz(folder / "record.attempt1" / "r1" / "probe.npz")
    (folder / "record.attempt1" / "r1" / "batch.npz").write_bytes(b"cut off")


def test_launch_cost_of_a_gate_stopped_sub_launch(tmp_path):
    gate_stopped_launch(tmp_path / "r2_b1_U")
    c = L.launch_cost(tmp_path / "r2_b1_U")
    assert c["recordings"] == 6 and [x["folder"] for x in c["record"]] == ["record", "record.attempt1"]
    assert c["record"][0] == dict(folder="record", recordings=4, logged=4, env_steps=1_280_000, exposure_s=25600.0, falls=5, resets=805,
                                  per_kind=c["record"][0]["per_kind"])
    assert c["record"][1]["files"] == {"record.attempt1/r1/batch.npz": None, "record.attempt1/r1/probe.npz": 320000}
    assert c["env_steps"] is None and c["falls"] is None                     # the cut-off file's size is unknown
    assert c["stages"]["record"] == dict(state="gate_failed", kind="gpu", wall_s=1400.0) and c["stages"]["record.attempt1"]["kind"] == "gpu"
    assert (c["wall_s"], c["gpu_wall_s"], c["refits"], c["lanes"]) == (1934.0, 1900.0, 0, 0)


@pytest.mark.parametrize("stopped", ["r1", "r2_b1_U"])
def test_gate_stopped_blocks_are_listed_with_their_cost(tmp_path, monkeypatch, stopped):
    P = L.plan(L.config(out=str(tmp_path / "t32")))
    (tmp_path / "t32" / "status").mkdir(parents=True)
    pr = L.Protocol(P, dict(t28_sha256="x"))

    def fake_sub(self, name, cls, settings, paths, expect=None):
        if name == stopped:
            gate_stopped_launch(self.out / name)
            self.write_status(name, state="gate_failed", note="gate_failed:record: CALIBRATION_DEGENERATE")
            return "gate_failed", "gate_failed:record: CALIBRATION_DEGENERATE"
        (self.out / name / "status").mkdir(parents=True)
        self.write_status(name, state="done", note="complete")
        return "done", "complete"
    scored = []
    monkeypatch.setattr(L.Protocol, "sub", fake_sub)
    monkeypatch.setattr(L.Protocol, "chain_inputs", lambda self, r, k: dict(U=("u", "su"), F=("f", "sf"), M=("m", "sm"), opt=dict(U=OPT2, F=OPT2)))
    monkeypatch.setattr(L.Protocol, "score", lambda self, r, g: scored.append(self.costs()) or dict(
        outcome="SCORED", reasons=[], quorum=2, continuing=[1, 2, 3], next_round=True))
    assert pr.run() == (3 if stopped == "r1" else 0)
    comp = json.loads((tmp_path / "t32" / "completion.json").read_text())
    assert list(comp["stopped"]) == [stopped] and comp["stopped"][stopped]["state"] == "gate_failed"
    assert comp["stopped"][stopped]["recordings"] == 6 and comp["stopped"][stopped]["stages"]["record"]["wall_s"] == 1400.0
    assert comp["cost_totals"]["recordings"] == 6 and comp["cost_totals"]["stopped"] == [stopped]
    if stopped == "r2_b1_U":                                   # the round-2 readout already counts the stopped block
        assert scored[-1][stopped]["recordings"] == 6 and "r2_b1_F" not in comp["costs"]


def test_a_protocol_error_still_writes_the_costs(tmp_path, monkeypatch):
    P = L.plan(L.config(out=str(tmp_path / "t32")))
    (tmp_path / "t32" / "status").mkdir(parents=True)

    def boom(self, name, *a, **k):
        gate_stopped_launch(self.out / name)
        raise L.StageError("r1: chained inputs changed")
    monkeypatch.setattr(L.Protocol, "sub", boom)
    (tmp_path / "t32" / "t32_manifest.json").write_text(json.dumps(dict(plan=P, lock=dict(t28_sha256="x"))))
    assert L.start_real(P, dict(t28_sha256="x"), resume=True) == 1
    comp = json.loads((tmp_path / "t32" / "completion.json").read_text())
    assert "protocol stopped: r1: chained inputs changed" in comp["problems"][0] and comp["costs"]["r1"]["recordings"] == 6
    assert comp["costs"]["r1"]["state"] == "not run by the protocol"


# ---------------------------------------------------------------- the round >= 2 optimizer check at the swap
def train_stage(tmp_path, monkeypatch, restored, ckpts=None, shadow=False):
    """A round-2 launch whose training (T18's stage) is faked: each lane's log and record as e1_train / T18 write them,
    and the saved policies' optimizer read through a fake t23.adam_steps (no torch): the first scheduled save of a
    start at 4597 is policy_4600.pt (4 updates), the last policy_4896.pt (300 updates)."""
    root, paths = repo(tmp_path, monkeypatch)
    u1, m1, f1 = (str(root / "logs" / "in" / f"{k}.pt") for k in ("u1", "m1", "f1"))
    if shadow:
        lu, _ = sub(root, paths, L.T32Shadow, "r2_b1_F", 2, [1], "F", start_policy=f1)
    else:
        lu, _ = sub(root, paths, L.T32Chain, "r2_b1_U", 2, [1], "U", start_policy=u1, h24_model=m1)
    start = f1 if shadow else u1
    run = tmp_path / "run"
    run.mkdir()
    (lu.out / "train").mkdir(exist_ok=True)
    for arm in lu.arms():
        (lu.out / "train" / f"{arm}.json").write_text(json.dumps(dict(run_dir=str(run))))
        (lu.out / "train" / f"{arm}.log").write_text(f"[t22] optimizer continued from {start}: learning rate 2.400000e-04, "
                                                      "Adam steps [12000]\n[e1] saved optimizer\n; saved optimizer\n")
    ck = {start: restored, str(run / "policy_4600.pt"): (4600, {12080}, 2.4e-4), str(run / "policy_4896.pt"): (4896, {18000}, 2.4e-4)}
    ck.update(ckpts or {})
    for f, v in ck.items():
        if f != start and v is not None:
            Path(f).write_bytes(b"pt")
    seen = []
    monkeypatch.setattr(L.t23, "adam_steps", lambda p: ck[str(p)] if Path(p).is_file() else pytest.fail(f"read {p}"))
    monkeypatch.setattr(L.t18.T18Launch, "stage_train", lambda self: seen.append("trained") or ([], "trained"))
    monkeypatch.setattr(t28.T28Launch, "stage_train", lambda self: pytest.fail("T28's check reads policy_<it0 + 2>.pt"))
    return lu, seen, run


@pytest.mark.parametrize("shadow", [False, True])
def test_round_2_train_matches_the_recorded_optimizer_and_the_save_schedule(tmp_path, monkeypatch, shadow):
    lu, seen, _ = train_stage(tmp_path, monkeypatch, (4597, {12000}, 2.4e-4), shadow=shadow)
    outs, note = lu.stage_train()
    assert seen == ["trained"] and note.startswith("trained; restored optimizer and Adam steps checked at 4 and 300 updates")
    assert "policy_4600.pt, policy_4896.pt; save interval 50" in note and L.save_interval() == 50
    assert all(json.loads((lu.out / "train" / f"{a}.json").read_text())["optimizer"] == "restored" for a in lu.arms())
    assert t28.START_OPTIMIZER == (4298, {6000}, "2.562891e-04")


@pytest.mark.parametrize("ckpts, match", [
    ({"policy_4600.pt": (4600, {12081}, 2.4e-4)}, "policy_4600.pt has iteration 4600 and Adam steps \\[12081\\], expected 4600 and 12080"),
    ({"policy_4600.pt": (4599, {12080}, 2.4e-4)}, "policy_4600.pt has iteration 4599"),
    ({"policy_4896.pt": (4896, {17980}, 2.4e-4)}, "policy_4896.pt has iteration 4896 and Adam steps \\[17980\\], expected 4896 and 18000"),
    ({"policy_4600.pt": None}, "policy_4600.pt is missing"),
    ({"policy_4896.pt": None}, "policy_4896.pt is missing")])
def test_round_2_train_stops_on_a_wrong_or_missing_scheduled_checkpoint(tmp_path, monkeypatch, ckpts, match):
    lu, seen, _ = train_stage(tmp_path, monkeypatch, (4597, {12000}, 2.4e-4), {str(tmp_path / "run" / k): v for k, v in ckpts.items()})
    with pytest.raises(L.StageError, match=match):                   # a StageError, never FileNotFoundError
        lu.stage_train()


def test_round_2_train_stops_on_a_log_without_the_restore_line(tmp_path, monkeypatch):
    lu, seen, _ = train_stage(tmp_path, monkeypatch, (4597, {12000}, 2.4e-4))
    log = lu.out / "train" / f"{lu.arms()[0]}.log"
    log.write_text(log.read_text().replace("Adam steps [12000]", "Adam steps [6000]"))
    with pytest.raises(L.StageError, match="the log does not show the restored optimizer"):
        lu.stage_train()


@pytest.mark.parametrize("restored", [(4597, {12000}, 2.5e-4), (4597, {12020}, 2.4e-4), (4598, {12000}, 2.4e-4),
                                      (4597, {12000}, 2.400005e-4)])
def test_round_2_train_stops_on_an_optimizer_mismatch(tmp_path, monkeypatch, restored):
    lu, seen, _ = train_stage(tmp_path, monkeypatch, restored)
    with pytest.raises(L.StageError, match="round 1's training log recorded iteration 4597, Adam steps 12000, lr 2.400000e-04"):
        lu.stage_train()
    assert seen == []


def test_round_2_train_within_t28s_tolerance(tmp_path, monkeypatch):
    lu, seen, _ = train_stage(tmp_path, monkeypatch, (4597, {12000}, 2.4000001e-4))   # equal at %.6e, as T28 compares
    lu.stage_train()
    assert seen == ["trained"]


def test_save_interval_is_go2_flat_cfgs():
    from configs.go2_flat_cfg import Go2FlatConfig
    assert L.save_interval() == Go2FlatConfig().policy_training_config.save_interval == 50


# ---------------------------------------------------------------- CALIBRATION_DEGENERATE: stop / reuse-previous
DEGENERATE = dict(file="cal.npz", sha256="c", falls=0, surviving=40)


def record_stage(monkeypatch, counts):
    """T28's record stage reduced to its calibration gate call (the part T32 changes)."""
    def fake(self):
        t19.calibration_gate(counts, self.blocks()[0]["round"])
        return [], "recorded"
    monkeypatch.setattr(t28.T28Launch, "stage_record", fake)


@pytest.mark.parametrize("cal", ["stop", "reuse-previous"])
def test_round_1_keeps_t28s_calibration_gate(tmp_path, monkeypatch, cal):
    root, paths = repo(tmp_path, monkeypatch)
    lc, _ = sub(root, paths, L.T32Round, "r1", 1, [1, 2, 3], "U", cal=cal)
    record_stage(monkeypatch, DEGENERATE)
    with pytest.raises(L.t18.StageGate, match="CALIBRATION_DEGENERATE"):
        lc.stage_record()
    monkeypatch.setattr(t28.T28Launch, "stage_retrain", lambda self: ([], "T28 retrain"))
    assert lc.stage_retrain() == ([], "T28 retrain")


def chained(tmp_path, monkeypatch, cal, prev="ok"):
    """A round-2 U launch of block 1; prev: round 1's recorded stop calibration of M_1 ('ok': a chosen stop weight for
    the h24_model this launch hashes), None or a dict replacing it."""
    root, paths = repo(tmp_path, monkeypatch)
    u1, m1 = (str(root / "logs" / "in" / f"{k}.pt") for k in ("u1", "m1"))
    good = dict(model=m1, model_sha256=L.sha256(m1), chosen_w=0.7, stop_settings="r1/retrain/stop_settings.json")
    lu, _ = sub(root, paths, L.T32Chain, "r2_b1_U", 2, [1], "U", cal=cal, prev=good if prev == "ok" else
                (dict(good, **prev) if prev else None), start_policy=u1, h24_model=m1)
    return lu, m1


def test_stop_mode_halts_the_block(tmp_path, monkeypatch):
    lu, _ = chained(tmp_path, monkeypatch, "stop")
    record_stage(monkeypatch, DEGENERATE)
    with pytest.raises(L.t18.StageGate, match="CALIBRATION_DEGENERATE"):
        lu.stage_record()
    calls = []
    fake = {n: (lambda n=n: calls.append(n) or ([], "ok")) for n, _ in lu.STAGES}
    fake["record"] = lu.stage_record
    lu.manifest["gpu_allowed"] = True
    monkeypatch.setattr(L.T32Round, "check_approval", lambda self: None)
    monkeypatch.setattr(L.T32Round, "guard", lambda self: None)
    (lu.out / "status" / "import_check.json").write_text(json.dumps(dict(state="done", outputs={})))
    assert lu.run(stages=fake) == "gate_failed:record" and "refit" not in calls and "train" not in calls


def reuse_files(lu, digest="d" * 64):
    (lu.out / "record").mkdir(exist_ok=True)
    (lu.out / "record" / "calibration_counts.json").write_text(json.dumps(dict(r1=DEGENERATE)))
    (lu.out / "refit" / "r1M").mkdir(parents=True)
    (lu.out / "refit" / "r1M" / "wm.pt").write_bytes(b"refit: M_2 dynamics, M_1 stop branch")
    (lu.out / "refit" / "r1M" / "wm.pt.pilot.json").write_text(json.dumps(dict(aux_sha256=digest)))
    (lu.out / "retrain").mkdir(exist_ok=True)


def test_reuse_previous_continues_and_is_recorded(tmp_path, monkeypatch):
    lu, m1 = chained(tmp_path, monkeypatch, "reuse-previous")
    record_stage(monkeypatch, DEGENERATE)
    outs, note = lu.stage_record()
    assert note == "recorded; FALLBACK calibration: reused from round 1 (0 complete falls, 40 surviving episodes in cal.npz)"
    reuse_files(lu)
    monkeypatch.setattr(L, "stop_branch_digest", lambda p: "d" * 64)
    monkeypatch.setattr(t28.T28Launch, "stage_retrain", lambda self: pytest.fail("option 1 ran on a degenerate calibration"))
    outs, note = lu.stage_retrain()
    m2 = lu.round_model("1M")
    assert m2.read_bytes() == b"refit: M_2 dynamics, M_1 stop branch" and m2 in outs
    assert "calibration: reused from round 1 (0 complete falls" in note
    rec = json.loads((lu.out / "retrain" / "calibration_reuse.json").read_text())
    assert rec["stop_branch_from"] == m1 and rec["counts"]["falls"] == 0 and rec["model_sha256"] == L.sha256(m2)
    assert rec["fallback"].startswith("reuse-previous (decided 2026-12-18)") and rec["conditions"]["stop_branch_kept"] is True
    assert rec["conditions"]["prev_calibration"]["chosen_w"] == 0.7 and rec["conditions"]["surviving"] == 40
    assert json.loads((lu.out / "retrain" / "stop_settings.json").read_text())["chosen_w"] == {"r1M": None}
    assert L.calibration_note(lu.out).startswith("calibration: reused from round 1 (0 complete falls")
    assert L.calibration_note(tmp_path / "nothing") == "none: no refit"


@pytest.mark.parametrize("prev, counts, why", [
    ("ok", dict(DEGENERATE, surviving=0), "0 complete surviving"),                      # 0 falls and 0 survivors
    ("ok", dict(DEGENERATE, falls=3, surviving=0), "3 complete falls and 0"),           # no survivor
    (None, DEGENERATE, "reuse-previous refused: no record of round r-1's stop calibration"),
    (dict(chosen_w=None), DEGENERATE, "reuse-previous refused: round r-1 chose no stop weight"),   # M_1 itself reused
    (dict(model_sha256="0" * 64), DEGENERATE, "reuse-previous refused: round r-1's calibrated model 000000000000 is not")])
def test_reuse_previous_refused_cases_stop_at_the_gate_as_before(tmp_path, monkeypatch, prev, counts, why):
    lu, _ = chained(tmp_path, monkeypatch, "reuse-previous", prev)
    record_stage(monkeypatch, counts)
    with pytest.raises(L.t18.StageGate, match="CALIBRATION_DEGENERATE") as e:
        lu.stage_record()
    assert why in str(e.value)
    if counts["falls"] == 0 and counts["surviving"] > 0:                    # retrain never reuses without the record either
        reuse_files(lu)
        with pytest.raises(L.StageError, match="reuse-previous is not allowed"):
            lu.stage_retrain()


def fake_recorder(monkeypatch, bad=None, cls=L.T32Chain):
    """The recorder replaced by a writer of T28-format metadata and termination arrays (64 envs x 5000 steps, 0 falls:
    every episode times out at 1000 steps); bad = (kind, field, value) corrupts one recording's metadata, or (kind,
    'missing', None) writes none."""
    import numpy as np

    def call(self, stage, tag, cmd, gpu=False, need_mb=8192):
        out, kind = Path(arg(cmd, "--out")), Path(arg(cmd, "--out")).stem
        f = float(arg(cmd, "--friction-scale"))
        log = self.out / stage / f"{tag}.log"
        log.write_text("[friction] verified in the simulator: ok\n" if f != 1.0 else "nominal\n")
        if bad and bad[0] == kind and bad[1] == "missing":
            return 1, log
        envs, steps = int(arg(cmd, "--num_envs")), int(arg(cmd, "--num_steps"))
        meta = dict(num_envs=envs, num_steps=steps, step_dt=0.02, checkpoint_sha256=L.sha256(arg(cmd, "--checkpoint")),
                    seed=int(arg(cmd, "--seed")), friction_shift=dict(factor=f, verified=True) if f != 1.0 else None,
                    command_resampling_s=[10.0, 10.0])
        if bad and bad[0] == kind:
            meta[bad[1]] = bad[2]
        n = meta["num_steps"]
        tout = np.zeros((n, envs), bool)
        tout[999::1000] = True
        np.savez(out, metadata=np.array(json.dumps(meta)), terminated=tout.copy(), time_out=tout, done=tout.copy())
        return 0, log
    monkeypatch.setattr(cls, "call", call)


@pytest.mark.parametrize("bad, match", [(None, None), (("calibration", "seed", 1), "seed 1, expected 64 x 5000 seed 3231"),
                                        (("calibration", "num_steps", 4999), "64 x 4999"),
                                        (("calibration", "missing", None), "the recorder wrote no")])
def test_reuse_needs_a_valid_recording_first(tmp_path, monkeypatch, bad, match):
    """T28's real record stage: an invalid or truncated calibration recording stops the stage with an error before the
    calibration gate (no reuse); a valid 0-fall recording with survivors is reused and logged."""
    lu, _ = chained(tmp_path, monkeypatch, "reuse-previous")
    fake_recorder(monkeypatch, bad)
    if match is None:
        outs, note = lu.stage_record()
        c = json.loads((lu.out / "record" / "calibration_counts.json").read_text())["r1"]
        assert (c["falls"], c["surviving"]) == (0, 320) and "FALLBACK calibration: reused from round 1 (0 complete falls, 320" in note
        return
    monkeypatch.setattr(t19, "calibration_gate", lambda *a: pytest.fail("the gate ran on an invalid recording"))
    with pytest.raises(L.StageError, match=match):
        lu.stage_record()


def test_reuse_previous_refuses_a_stop_branch_that_is_not_m_r_minus_1s(tmp_path, monkeypatch):
    lu, _ = chained(tmp_path, monkeypatch, "reuse-previous")
    reuse_files(lu, digest="e" * 64)
    monkeypatch.setattr(L, "stop_branch_digest", lambda p: "d" * 64)
    with pytest.raises(L.StageError, match="stop branch is not M_r-1's"):
        lu.stage_retrain()
    assert not lu.round_model("1M").exists()


def test_reuse_previous_with_a_normal_calibration_recalibrates(tmp_path, monkeypatch):
    lu, _ = chained(tmp_path, monkeypatch, "reuse-previous")
    reuse_files(lu)
    (lu.out / "record" / "calibration_counts.json").write_text(json.dumps(dict(r1=dict(DEGENERATE, falls=4))))
    monkeypatch.setattr(t28.T28Launch, "stage_retrain", lambda self: ([], "T28 retrain"))
    assert lu.stage_retrain() == ([], "T28 retrain") and not (lu.out / "retrain" / "calibration_reuse.json").exists()


def test_score_and_status_record_calibration_per_block(tmp_path, monkeypatch):
    P = L.plan(L.config(out=str(tmp_path / "t32"), cal_degenerate="reuse-previous"))
    out = tmp_path / "t32"
    for name in ("r1", "r2_b1_U", "r2_b1_F", "r2_b2_U", "r2_b2_F", "r2_b3_U", "r2_b3_F"):
        (out / name / "report").mkdir(parents=True)
        (out / name / "report" / "report.json").write_text(json.dumps(dict(policies={}, collection=dict(per_kind={}))))
    (out / "status").mkdir()
    (out / "r1" / "bar.json").write_text(json.dumps(t28.score.BAR))
    for name in ("r1", "r2_b1_U", "r2_b2_U", "r2_b3_U"):
        (out / name / "retrain").mkdir()
    (out / "r2_b2_U" / "retrain" / "calibration_reuse.json").write_text(json.dumps(dict(calibration=L.reuse_text(2, DEGENERATE))))
    pr = L.Protocol(P, None)
    pr.ran, pr.reports = {1: [1, 2, 3], 2: [1, 2, 3]}, {"r1", "r2_b1_U", "r2_b1_F", "r2_b2_U", "r2_b2_F", "r2_b3_U", "r2_b3_F"}
    seen = []
    monkeypatch.setattr(L.score, "readout", lambda *a, costs=None: seen.append(costs) or dict(
        outcome="SCORED", reasons=[], rounds=[], quorum=2, continuing=[1, 2, 3], next_round=False, exposure_multiple=1, bars={},
        start={}, costs=costs))
    monkeypatch.setattr(L.score, "text", lambda v: "NEXT ROUND: no\n")
    pr.score(2, {})
    cal = json.loads((out / "score" / "r2.json").read_text())["calibration"]
    assert cal["r2b2"] == "calibration: reused from round 1 (0 complete falls, 40 surviving episodes in cal.npz)"
    assert cal["r2b1"] == cal["r1b1"] == "fresh: recalibrated on this round's calibration" and len(cal) == 6
    assert sorted(seen[0]) == ["r1", "r2_b1_F", "r2_b1_U", "r2_b2_F", "r2_b2_U", "r2_b3_F", "r2_b3_U"]       # every attempt's cost
    assert json.loads((out / "score" / "r2.json").read_text())["costs"]["r2_b2_U"]["recordings"] == 0


def test_swapped_restores_module_globals():
    before = t28.ARMS
    with pytest.raises(RuntimeError):
        with L.swapped(t28, ARMS=("F",)):
            assert t28.ARMS == ("F",)
            raise RuntimeError
    assert t28.ARMS == before


# ---------------------------------------------------------------- decided settings, the T29 OFF pilot, traces, budgets
def test_dry_run_marks_decided_and_inherited_settings(tmp_path, capsys):
    P, _ = dry(tmp_path)
    text = capsys.readouterr().out
    for k, v in (("recipe", '"M"'), ("rounds", "2"), ("blocks", "3"), ("update_rule", '"warm"'), ("shadow", "true"),
                 ("cal_degenerate", '"reuse-previous"'), ("traces", '"on"')):
        assert f"  {k} = {v} [decided 2026-12-18]" in text
    for k, v in (("ppo_iterations", "300"), ("eval_seeds", "[90, 91]"), ("eval_envs", "32"), ("eval_steps", "10000"),
                 ("friction", "0.3"), ("run_base", "6201"), ("trace_seeds", "[[3051, 3052, 3053], [3061, 3062, 3063]]")):
        assert f"  {k} = {v} [inherited default]" in text
    assert "restored in every lane [decided 2026-12-18; not a flag]" in text
    assert "UNRESOLVED" not in text and "UNRESOLVED" not in L.__doc__
    _, _ = dry(tmp_path / "s", "--recipe", "S", "--traces", "off")
    text = capsys.readouterr().out
    assert '  recipe = "S" [set: NOT the decided 2026-12-18 value "M"]' in text
    assert '  traces = "off" [set: NOT the decided 2026-12-18 value "on"]' in text


def test_off_pilot_lanes_differ_from_u_1_only_in_the_penalty_and_run(tmp_path):
    P, _ = dry(tmp_path)
    off, b1 = P["side"][0], P["rounds"][0]["blocks"]
    assert (off["name"], off["cls"], off["stages"]) == ("r1_off", "T32Off", ["import_check", "preflight", "train", "match", "eval", "report"])
    for x, b in zip(off["lanes"], b1):
        u = next(y for y in b["lanes"] if y["arm"] == "U")
        assert (x["tag"], x["run"], x["pair"]) == (f"OFF{b['seed']}", 6300 + b["block"], u["tag"])
        assert {k: x[k] for k in ("ppo_seed", "start", "optimizer", "model", "updates")} == {k: u[k] for k in ("ppo_seed", "start", "optimizer", "model", "updates")}
        assert (x["penalty_weight"], x["penalty_weight_U"]) == (0.0, -1.0)
        assert [c.replace("r1_off/eval", "E").replace(x["tag"], "T") for c in x["cells"]] == \
            [c.replace("r1/eval", "E").replace(u["tag"], "T") for c in b["cells"][u["tag"]]]      # same seeds and frictions
    assert set(P["runs"][x["tag"]] for x in off["lanes"]).isdisjoint(set(P["runs"][t] for t in P["runs"] if not t.startswith("OFF")))
    tr = P["side"][1]
    assert tr["enabled"] and len(tr["recordings"]) == 18 and {x["seed"] for x in tr["recordings"]} == {3051, 3052, 3053, 3061, 3062, 3063}
    assert {(x["tag"][:1], x["friction"]) for x in tr["recordings"]} == {(a, f) for a in "UOF" for f in (0.3, 1.0)}
    seeds = {x["seed"] for r in P["rounds"] for b in r["blocks"] for x in b["recordings"]} | set(P["settings"]["eval_seeds"])
    assert not {x["seed"] for x in tr["recordings"]} & (seeds | L.RESERVED_SEEDS | L.EVAL_USED)


def test_off_penalty_zero_removes_the_penalty_term():
    """The value that turns the 0.02 x u per-step penalty off, read from the code that applies it."""
    base, e1 = (MB / "envs" / "base.py").read_text(), (MB / "e1_train.py").read_text()
    assert base.count("self.uncertainty_penalty_weight * penalty * self._step_dt") == 2          # reward and its episode sum
    assert "rewards += self.uncertainty_penalty_weight * penalty * self._step_dt" in base
    assert "cfg.environment_config.uncertainty_penalty_weight = float(known.penalty_weight)" in e1 and "0.0 = lambda 0" in e1
    assert "step_dt: float = 0.02" in (MB / "configs" / "base_cfg.py").read_text()
    assert "step_dt" not in (MB / "configs" / "go2_flat_cfg.py").read_text()                   # Go2 keeps 0.02
    assert L.OFF_PENALTY == 0.0 and t28.SETTINGS["penalty_weight"] == -1.0                       # ON: -1.0 x u x 0.02


def test_budget_includes_the_off_pilot_and_traces_at_both_rates(tmp_path, capsys):
    P, _ = dry(tmp_path)
    text = capsys.readouterr().out
    g = P["budget"]
    off, on = g["variants"]["traces off"], g["variants"]["traces on"]
    assert g["parts"]["off_pilot"] == dict(record=0, refit=0, retrain=0, lane=3, cell=12) and g["parts"]["traces"]["record"] == 18
    assert off["counts"] == dict(record=36, refit=6, retrain=6, lane=18, cell=76) and on["counts"]["record"] == 54
    per = dict(record=937 / 12, refit=5199 / 6, retrain=432 / 6, lane=2577 / 9, cell=4452 / 40)
    assert abs(off["t28_measured_h"] - sum(off["counts"][k] * per[k] for k in per) / 3600) < 1e-9
    assert abs(on["t28_measured_h"] - off["t28_measured_h"] - 18 * per["record"] / 3600) < 1e-9
    assert abs(off["planned_low_h"] - (g["low_h"] + (3 * 1400 + 12 * 410) / 3600)) < 1e-9
    assert abs(on["planned_high_h"] - (g["high_h"] + (3 * 2260 + 12 * 560 + 18 * 340) / 3600)) < 1e-9
    assert "traces on [selected]: planning rates" in text and "traces off: planning rates" in text
    assert "record 937 / 12 = 78.1 s" in text and "hours = sum over k of n_k x (T28 wall_k / T28 units_k) / 3600" in text


def r1_trained(tmp_path, monkeypatch):
    """Round 1 finished up to training: every lane trained (log, record, run_args.json), M_1,k recorded by retrain,
    e3_after passed; returns the r1 launch, the plan, the paths and the run_args of U_1,1."""
    root, paths = repo(tmp_path, monkeypatch)
    lc, P = sub(root, paths, L.T32Round, "r1", 1, [1, 2, 3], "U")
    outs = {}
    for k in (1, 2, 3):
        m = lc.round_model(f"{k}M")
        m.parent.mkdir(parents=True)
        m.write_bytes(f"M_1,{k}".encode())
        outs[f"retrain/r{k}M/run/t19u_wm.pt"] = L.sha256(m)
    (lc.out / "train").mkdir()
    ra = {}
    for tag in lc.arms():
        run = root / "logs" / "offline" / "go2_flat" / f"2026-12-21_{P['runs'][tag]}"
        run.mkdir(parents=True)
        (run / "policy_4597.pt").write_bytes(tag.encode())
        ra[tag] = run_args(tag, P, lc)
        (run / "run_args.json").write_text(json.dumps(ra[tag]))
        (lc.out / "train" / f"{tag}.log").write_text(train_log() + f"Training completed. Policy saved to logs/offline/go2_flat/{run.name}.\n")
        (lc.out / "train" / f"{tag}.json").write_text(json.dumps(dict(policy=str(run / "policy_4597.pt"), run_dir=str(run),
                                                                      world_model=lc.models()[tag], policy_sha256=L.sha256(run / "policy_4597.pt"))))
    for n in ("retrain", "e3_after", "train"):
        lc.status_path(n).write_text(json.dumps(dict(state="done", outputs=outs if n == "retrain" else {})))
    return lc, P, root, paths, ra


def run_args(tag, P, lc, penalty=-1.0):
    seed = int(tag.lstrip("UFCOFF"))
    return dict(created_utc="2026-12-21T10:00", run_num=P["runs"][tag], seed=seed, task="go2_flat", mode="paper_warm",
                git=dict(commit=lc.manifest["head"], dirty=False),
                args=dict(run_num=P["runs"][tag], startup_resets_sha256=L.sha256(lc.bank(1)[1]), startup_reset_share=lc._q()),
                initial_policy_checkpoint=dict(sha256=lc.manifest["inputs"]["start_policy"]["sha256"]),
                world_model_checkpoint=dict(sha256=L.sha256(lc.models()[tag])),
                resolved_config=dict(policy_training_config=dict(max_iterations=300), environment_config=dict(uncertainty_penalty_weight=penalty)),
                runtime=dict(rsl_rl=dict(git=dict(commit=lc.manifest["rsl_rl_rwm"]["head"], dirty=False))))


def off_launch(tmp_path, monkeypatch):
    lc, P, root, paths, ra = r1_trained(tmp_path, monkeypatch)
    pr = L.Protocol(P, None, root=root, paths=paths, rsl_root=root.parent / "rsl_rl_rwm")
    s = pr.off_settings()
    L.T32Off.init(root / "t32" / "r1_off", None, paths, s, root=root, rsl_root=root.parent / "rsl_rl_rwm")
    return lc, L.T32Off(root / "t32" / "r1_off", root=root), P, root, ra


def test_off_launch_trains_u_1s_lane_with_the_penalty_off(tmp_path, monkeypatch):
    lc, lo, P, root, _ = off_launch(tmp_path, monkeypatch)
    assert lo.arms() == ("OFF9101", "OFF9102", "OFF9103") and lo.rounds() == [] and lo.S("penalty_weight") == 0.0
    assert lo.S("runs") == {"OFF9101": 6301, "OFF9102": 6302, "OFF9103": 6303}
    cu = {arg(c, "paper_warm"): c for c in lc.commands()["train"]}
    for c, (k, b) in zip(lo.commands()["train"], enumerate(P["rounds"][0]["blocks"])):
        u = cu[str(P["runs"][b["tags"]["U"]])]
        diff = [(u[i], c[i]) for i in range(len(c)) if u[i] != c[i]]
        assert len(c) == len(u) and diff == [("-1.0", "0.0"), (str(P["runs"][b["tags"]["U"]]), str(6301 + k))]
    ev, eu = lo.commands()["eval"], [c for c in lc.commands()["eval"] if "/U9" in arg(c, "--out_csv")]
    strip = lambda c: [x for i, x in enumerate(c) if c[i - 1] not in ("--checkpoint", "--out_csv")]
    assert len(ev) == len(eu) == 12 and [strip(c) for c in ev] == [strip(c) for c in eu]
    m = Path(lo.S("off")["models"]["OFF9102"][0])
    m.write_bytes(b"changed")
    with pytest.raises(L.StageError, match="OFF9102: M_1 .* is not round 1's recorded model"):
        lo.guard()


def test_off_match_passes_only_when_the_penalty_and_run_identity_differ(tmp_path, monkeypatch):
    lc, lo, P, root, ra = off_launch(tmp_path, monkeypatch)
    (lo.out / "train").mkdir()
    (lo.out / "match").mkdir()
    for b in lo.blocks():
        u = ra[f"U{b['seed']}"]
        off = dict(json.loads(json.dumps(u)), created_utc="2026-12-22T01:00", run_num=lo.S("runs")[b["F"]])
        off["args"]["run_num"] = off["run_num"]
        off["resolved_config"]["environment_config"]["uncertainty_penalty_weight"] = 0.0
        run = root / "logs" / "offline" / "go2_flat" / f"2026-12-22_{off['run_num']}"
        run.mkdir(parents=True)
        (run / "run_args.json").write_text(json.dumps(off))
        (lo.out / "train" / f"{b['F']}.json").write_text(json.dumps(dict(run_dir=str(run))))
    outs, note = lo.stage_match()
    assert note == "3 pairs (U_1 vs OFF_1) differ only in the penalty weight and the run identity"
    assert "MATCH: True" in (lo.out / "match" / "pair_OFF9101.log").read_text() and lo.pipeline_checks() == dict(run_args_match=True)
    e = json.loads((lo.out / "match" / "expect_OFF9101.json").read_text())
    assert (e["penalty_on"], e["penalty_off"], e["seed"], e["wm_sha256"]) == (-1.0, 0.0, 9101, L.sha256(lc.round_model("1M")))
    base = json.loads((Path(json.loads((lo.out / "train" / "OFF9102.json").read_text())["run_dir"]) / "run_args.json").read_text())
    u2 = ra["U9102"]
    expect = dict(e, seed=9102, wm_sha256=L.sha256(lc.round_model("2M")))
    assert L.off_match_problems(u2, base, expect) == []
    for edit, match in ((lambda x: x["world_model_checkpoint"].update(sha256="other"), "OFF: wm_sha256"),
                        (lambda x: x["resolved_config"]["environment_config"].update(uncertainty_penalty_weight=-1.0), "OFF: penalty_weight = -1.0"),
                        (lambda x: x["resolved_config"]["policy_training_config"].update(max_iterations=299), "OFF: max_iterations"),
                        (lambda x: x["resolved_config"].update(policy_algorithm_config=dict(lr=1)), "differ beyond the penalty and the run identity"),
                        (lambda x: x.update(seed=9103), "OFF: seed"), (lambda x: x["git"].update(dirty=True), "OFF: commit")):
        bad = json.loads(json.dumps(base))
        edit(bad)
        assert any(match in p for p in L.off_match_problems(u2, bad, expect)), match
    assert any("do not differ" in p for p in L.off_match_problems(u2, base, dict(expect, penalty_off=-1.0)))
    (Path(lo.S("off")["pairs"]["OFF9103"]["run_args"])).write_text("{}")       # U_1's record edited after the setup
    with pytest.raises(L.StageError, match="U9101 vs OFF9101|U9103 vs OFF9103"):
        lo.stage_match()


def test_off_settings_need_round_1s_recorded_model_gate_and_u_lane(tmp_path, monkeypatch):
    lc, P, root, paths, _ = r1_trained(tmp_path, monkeypatch)
    pr = L.Protocol(P, None, root=root, paths=paths)
    s = pr.off_settings()
    assert s["off"]["models"]["OFF9101"] == [str(lc.round_model("1M")), L.sha256(lc.round_model("1M"))]
    assert s["penalty_weight"] == 0.0 and s["t32"] == dict(round=1, chain="OFF") and s["off"]["penalty_on"] == -1.0
    lc.round_model("2M").write_bytes(b"changed")
    with pytest.raises(L.StageError, match="retrain stage is done with changed outputs"):
        pr.off_settings()
    lc.status_path("retrain").write_text(json.dumps(dict(state="done", outputs={})))     # M_1,k not a recorded output
    with pytest.raises(L.StageError, match="is not the retrain stage's recorded output"):
        pr.off_settings()
    lc.status_path("e3_after").write_text(json.dumps(dict(state="gate_failed", outputs={})))
    with pytest.raises(L.StageError, match="round 1's e3_after stage is gate_failed"):
        pr.off_settings()


def side_protocol(tmp_path, monkeypatch, off_state=("done", "complete"), off_settings=lambda self: {}, r1=("done", "complete"),
                  traces="off"):
    P = L.plan(L.config(out=str(tmp_path / "t32"), traces=traces))
    (tmp_path / "t32" / "status").mkdir(parents=True)
    calls = []

    def fake_sub(self, name, cls, settings, paths, expect=None):
        calls.append((name, cls.__name__))
        st = dict(r1=r1, r1_off=off_state).get(name, ("done", "complete"))
        if isinstance(st, Exception):
            raise st
        self.write_status(name, state=st[0], note=st[1])
        return st
    monkeypatch.setattr(L.Protocol, "sub", fake_sub)
    monkeypatch.setattr(L.Protocol, "off_settings", off_settings)
    monkeypatch.setattr(L.Protocol, "off_readout", lambda self: dict(label="T29 off (faked)"))
    monkeypatch.setattr(L.Protocol, "chain_inputs", lambda self, r, k: dict(U=("u", "su"), F=("f", "sf"), M=("m", "sm"),
                                                                            opt=dict(U=OPT2, F=OPT2), cal=None))
    monkeypatch.setattr(L.Protocol, "score", lambda self, r, g: dict(outcome="SCORED", reasons=[], quorum=2, continuing=[1, 2, 3],
                                                                     next_round=True))
    code = L.Protocol(P, dict(t28_sha256="x")).run()
    return code, calls, json.loads((tmp_path / "t32" / "completion.json").read_text())


def boom(self):
    raise L.StageError("round 1's retrain stage is error")


@pytest.mark.parametrize("off_state, off_settings, kind", [
    (("done", "complete"), lambda self: {}, None), (("error", "blocked:train"), lambda self: {}, "side launch error"),
    (RuntimeError("CUDA lost"), lambda self: {}, "side launch error"), (("done", "complete"), boom, "side launch skipped")])
def test_the_off_pilot_runs_after_round_1_and_never_stops_the_core(tmp_path, monkeypatch, off_state, off_settings, kind):
    code, calls, comp = side_protocol(tmp_path, monkeypatch, off_state, off_settings)
    names = [c[0] for c in calls]
    assert code == 0 and comp["complete"] and names[0] == "r1" and names[-6:] == [f"r2_b{k}_{x}" for k in (1, 2, 3) for x in "UF"]
    assert (("r1_off", "T32Off") in calls) == (off_settings is not boom) and names.index("r1_off" if "r1_off" in names else "r1") <= 1
    fb = [x for x in comp["fallbacks"] if x["launch"] == "r1_off"]
    assert [x["kind"] for x in fb] == ([kind] if kind else [])
    if off_settings is boom:
        assert comp["side"]["r1_off"] == "skipped" and "no verified M_1,k with a trained U_1,k" in fb[0]["note"]
    if isinstance(off_state, Exception):
        assert "RuntimeError: CUDA lost" in fb[0]["note"] and comp["side"]["r1_off"] == "error"


def test_the_off_pilot_runs_even_when_round_1_stops_at_a_gate(tmp_path, monkeypatch):
    code, calls, comp = side_protocol(tmp_path, monkeypatch, r1=("gate_failed", "gate_failed:e3_after: Q1"))
    assert code == 3 and [c[0] for c in calls] == ["r1", "r1_off"] and comp["side"] == dict(r1_off="done", r1_traces="not run")
    monkeypatch.setattr(L.Protocol, "trace_pilot", lambda self: self.sub("r1_traces", L.T32Traces, {}, {}))
    code, calls, comp = side_protocol(tmp_path / "t", monkeypatch, traces="on")
    assert [c[0] for c in calls][:3] == ["r1", "r1_off", "r1_traces"] and comp["side"]["r1_traces"] == "done"


def test_traces_record_round_1_policies_with_t28s_recorder(tmp_path, monkeypatch):
    lc, P, root, paths, _ = r1_trained(tmp_path, monkeypatch)
    P = L.plan(L.config(out=str(root / "t32"), traces="on"))
    pr = L.Protocol(P, None, root=root, paths=paths, rsl_root=root.parent / "rsl_rl_rwm")
    got = []
    monkeypatch.setattr(L.Protocol, "sub", lambda self, name, cls, s, paths, expect=None: got.append((name, cls, s)) or ("done", "ok"))
    assert pr.trace_pilot() == ("done", "ok")
    name, cls, s = got[0]
    assert (name, cls) == ("r1_traces", L.T32Traces) and len(s["traces"]) == 12                  # OFF not trained: U and F only
    assert pr.events[0]["kind"] == "traces: policies not trained, not traced" and "OFF9101" in pr.events[0]["note"]
    cls.init(root / "t32" / name, None, paths, s, root=root, rsl_root=root.parent / "rsl_rl_rwm")
    lt = cls(root / "t32" / name, root=root)
    assert [n for n, _ in lt.STAGES] == ["import_check", "record"] and lt.arms() == ()
    rec = lc.commands()["record"][3]                                                            # T28's calibration record command
    for c, x in zip(lt.commands()["record"], s["traces"]):
        assert [a for i, a in enumerate(c) if c[i - 1] not in ("--checkpoint", "--seed", "--friction-scale", "--out")] == \
            [a for i, a in enumerate(rec) if rec[i - 1] not in ("--checkpoint", "--seed", "--friction-scale", "--out")]
        assert (arg(c, "--checkpoint"), arg(c, "--seed"), float(arg(c, "--friction-scale"))) == (x["policy"], str(x["seed"]), x["friction"])
    fake_recorder(monkeypatch, cls=L.T32Traces)
    outs, note = lt.stage_record()
    log = json.loads((lt.out / "record" / "collection_log.json").read_text())
    assert note == "12 traces of 6 round-1 policies (descriptive only)" and log["total_env_steps"] == 12 * 320000
    assert set(log["per_kind"]) == {"trace x0.3", "trace x1"} and L.launch_cost(lt.out)["recordings"] == 12
    assert not set(pr.held_out_now()) & {x["out"] for x in s["traces"]}                         # never held out or fitted
    Path(s["traces"][0]["policy"]).write_bytes(b"other")
    with pytest.raises(L.StageError, match="is not the policy round 1 trained"):
        lt.stage_record()


def test_every_fallback_is_in_the_status_file_completion_and_readout(tmp_path, monkeypatch):
    P = L.plan(L.config(out=str(tmp_path / "t32")))
    out = tmp_path / "t32"
    (out / "status").mkdir(parents=True)

    class Reused:
        STAGES = ()

        def __init__(self, folder, root="."):
            self.out, self.manifest = Path(folder), dict(inputs={})

        @classmethod
        def init(cls, folder, *a, **k):
            (folder / "retrain").mkdir(parents=True)
            (folder / "status").mkdir()
            (folder / "launch_manifest.json").write_text("{}")
            (folder / "retrain" / "calibration_reuse.json").write_text(json.dumps(dict(calibration=L.reuse_text(2, DEGENERATE))))
            (folder / "status" / "record.attempt1.json").write_text(json.dumps(dict(state="error", note="recorder crashed", wall_s=3.0)))

        def run(self, retry=None):
            return "gate_failed:e3_after"

        def status(self, n):
            return dict(note="Q1 failed")
    pr = L.Protocol(P, None)
    assert pr.sub("r2_b2_U", Reused, {}, {}) == ("gate_failed", "gate_failed:e3_after: Q1 failed")
    st = pr.status("r2_b2_U")
    assert [x["kind"] for x in st["fallbacks"]] == ["calibration reuse-previous", "stage retried"]
    assert st["calibration"].startswith("calibration: reused from round 1")
    pr.write_status("r1_off", state="skipped", note="round 1's retrain stage is error")
    pr.event("side launch skipped", "r1_off", "round 1's retrain stage is error")
    assert pr.finish(stop="x") == 3
    comp = json.loads((out / "completion.json").read_text())
    kinds = [x["kind"] for x in comp["fallbacks"]]
    assert kinds == ["side launch skipped", "calibration reuse-previous", "stage retried"]
    text = (out / "readout.txt").read_text()
    assert "FALLBACKS (3):" in text and "calibration reuse-previous [r2_b2_U]: calibration: reused from round 1 (0 complete falls" in text


def test_block_rows_and_the_final_readouts(tmp_path, monkeypatch):
    import test_go2_t32_score as hs
    P = L.plan(L.config(out=str(tmp_path / "t32")))
    out = tmp_path / "t32"
    (out / "status").mkdir(parents=True)
    pol = hs.policies()
    for name, tags in (("r1", ["START"] + [f"{a}91{k:02d}" for k in (1, 2, 3) for a in "UF"]),
                       ("r2_b1_U", ["U9201", "C9201"]), ("r2_b1_F", ["F9201"])):
        (out / name / "report").mkdir(parents=True)
        (out / name / "report" / "report.json").write_text(json.dumps(dict(policies={f"{t}@{f}": pol[f"{t}@{f}"] for t in tags for f in ("0.3", "1")})))
        (out / name / "status").mkdir()
    (out / "r1" / "bar.json").write_text(json.dumps(t28.score.BAR))
    pr = L.Protocol(P, None)
    for name, state, note in (("r1", "done", "complete"), ("r2_b1_U", "done", "complete"), ("r2_b1_F", "done", "complete"),
                              ("r2_b2_U", "done", "complete"), ("r2_b2_F", "error", "blocked:train: OOM")):
        pr.write_status(name, state=state, note=note)
    pr.ran, pr.reports, pr.decided = {1: [1, 2, 3], 2: [1, 2]}, {"r1", "r2_b1_U", "r2_b1_F"}, {1: {3: ["STOP-RETENTION"]}}
    rows = pr.block_rows(2, pr.costs())
    assert [(r["status"], r["detail"]) for r in rows] == [
        ("complete", ""), ("failed", "r2_b2_U done (complete); r2_b2_F error (blocked:train: OOM)"),
        ("not run", "block stopped after round 1 (STOP-RETENTION)")]
    assert pr.finish(error="r2_b2_F: blocked:train") == 1
    comp = json.loads((out / "completion.json").read_text())
    assert comp["readouts"]["R1"]["label"] == "R1 on 3 of 3 blocks: PASS" and comp["readouts"]["R2"]["label"].startswith(
        "R2 on 1 of 3 blocks: PARTIAL, DESCRIPTIVE ONLY") and comp["readouts"]["R2"]["scientific_pass"] is False
    assert comp["readouts"]["R3"]["label"].startswith("R3 on 1 of 3 blocks: x0.3 NO CLEAR INCREMENT")      # 1 block < 2
    assert [x["kind"] for x in comp["fallbacks"]] == ["R2 on fewer blocks", "R3 on fewer blocks", "side launch not run"]
    assert "protocol stopped (r2_b2_F: blocked:train)" in comp["fallbacks"][2]["note"]
    text = (out / "readout.txt").read_text()
    assert "block 2 seed 9202: failed (r2_b2_U done (complete); r2_b2_F error (blocked:train: OOM))" in text
    assert "block 3 seed 9203: not run (block stopped after round 1 (STOP-RETENTION))" in text and "R1 on 3 of 3 blocks: PASS" in text


def test_traces_on_dry_plan_counts_and_real_mode_refuses_traces_off(tmp_path, capsys, monkeypatch):
    """Decision 2026-12-18: --traces on. 54 recordings (36 core incl. 24 r2 + shadow, 18 dedicated traces), 6 refits,
    18 PPO lanes (15 core + 3 OFF), 76 evaluation cells (64 core + 12 OFF); real mode refuses traces off."""
    P, _ = dry(tmp_path)
    text = capsys.readouterr().out
    assert P["settings"]["traces"] == "on" and P["side"][1]["enabled"] and P["budget"]["selected"] == "traces on"
    n = P["budget"]["variants"]["traces on"]["counts"]
    assert n == dict(record=54, refit=6, retrain=6, lane=18, cell=76) and len(P["side"][1]["recordings"]) == 18
    assert "GPU estimate with the T29 OFF pilot, traces on [selected]:" in text and "(54 recordings, 6 refits, 6 retrains, 18 lanes, 76 cells)" in text
    assert "NOT RUN (--traces off)" not in text and text.count("    trace ") == 18
    seen = []
    monkeypatch.setattr(L.Protocol, "run", lambda self: seen.append(self.P["settings"]["traces"]) or 0)
    out = tmp_path / "real"
    assert L.main(lock_args(tmp_path) + ["--traces", "off", "--out", str(out)]) == 2 and not out.exists()
    assert "--traces 'off' is not the decided 2026-12-18 value 'on'" in capsys.readouterr().out and not seen
    assert L.main(lock_args(tmp_path) + ["--traces", "on", "--out", str(out)]) == 0 and seen == ["on"]
    assert json.loads((out / "t32_manifest.json").read_text())["plan"]["settings"]["traces"] == "on"
