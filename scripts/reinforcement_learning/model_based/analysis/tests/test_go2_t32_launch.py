"""T32 launcher (CPU, synthetic, no Isaac Sim): the real-mode lock (both parts named when missing, nothing written), the
dry-run plan (two rounds, a matched control per round, round 2 chained from round 1's policy, model and optimizer), distinct
seeds and run IDs (T28's and earlier ones refused), fresh-folder refusals, the sub-launches' commands (T28's launcher with
one recipe; chained start and model; no START in later rounds), the chain check on round 1's files, and the protocol's
round / stop flow, the round >= 2 optimizer expectation from round r-1's log (no checkpoint fallback), and
CALIBRATION_DEGENERATE in rounds >= 2 (stop / reuse-previous; round 1 unchanged)."""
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


OPT2 = [4597, 12000, "2.400000e-04"]          # round 2's expected start optimizer, as round 1's log would record it


def sub(root, paths, cls, name, r, blocks, chain, lock=None, cal="stop", **inputs):
    P = L.plan(L.config(out=str(root / "t32"), cal_degenerate=cal))
    held = {str(root / "logs" / "in" / "u1.pt"): L.sha256(root / "logs" / "in" / "u1.pt")} if r > 1 else {}
    cls.init(root / "t32" / name, lock, dict(paths, **inputs), L.launch_settings(P, r, blocks, chain, held, OPT2 if r > 1 else None),
             root=root, rsl_root=root.parent / "rsl_rl_rwm")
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
    assert lu.arms() == ("C9202", "U9202") and lu.rounds() == ["2S"] and lu.S("start_optimizer") == OPT2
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
    assert ch == dict(U=(pol["U9102"], L.sha256(pol["U9102"])), F=(pol["F9102"], L.sha256(pol["F9102"])), M=(str(m), L.sha256(m)),
                      opt=dict(U=OPT2, F=OPT2))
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
    assert calls[0]["opt"] == [4298, 6000, "2.562891e-04"] and {c["cal"] for c in calls} == {"stop"}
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


# ---------------------------------------------------------------- the round >= 2 optimizer check at the swap
def train_stage(tmp_path, monkeypatch, restored):
    root, paths = repo(tmp_path, monkeypatch)
    u1, m1 = (str(root / "logs" / "in" / f"{k}.pt") for k in ("u1", "m1"))
    lu, _ = sub(root, paths, L.T32Chain, "r2_b1_U", 2, [1], "U", start_policy=u1, h24_model=m1)
    seen = []
    monkeypatch.setattr(L.t23, "adam_steps", lambda p: restored if p == u1 else pytest.fail(p))
    monkeypatch.setattr(t28.T28Launch, "stage_train", lambda self: seen.append(t28.START_OPTIMIZER) or ([], "trained"))
    return lu, seen


def test_round_2_train_matches_the_recorded_optimizer(tmp_path, monkeypatch):
    lu, seen = train_stage(tmp_path, monkeypatch, (4597, {12000}, 2.4e-4))
    assert lu.stage_train() == ([], "trained") and seen == [(4597, {12000}, "2.400000e-04")]
    assert t28.START_OPTIMIZER == (4298, {6000}, "2.562891e-04")                      # restored after the call


@pytest.mark.parametrize("restored", [(4597, {12000}, 2.5e-4), (4597, {12020}, 2.4e-4), (4598, {12000}, 2.4e-4),
                                      (4597, {12000}, 2.400005e-4)])
def test_round_2_train_stops_on_an_optimizer_mismatch(tmp_path, monkeypatch, restored):
    lu, seen = train_stage(tmp_path, monkeypatch, restored)
    with pytest.raises(L.StageError, match="round 1's training log recorded iteration 4597, Adam steps 12000, lr 2.400000e-04"):
        lu.stage_train()
    assert seen == []


def test_round_2_train_within_t28s_tolerance(tmp_path, monkeypatch):
    lu, seen = train_stage(tmp_path, monkeypatch, (4597, {12000}, 2.4000001e-4))   # equal at %.6e, as T28 compares
    lu.stage_train()
    assert seen == [(4597, {12000}, "2.400000e-04")]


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


def chained(tmp_path, monkeypatch, cal):
    root, paths = repo(tmp_path, monkeypatch)
    u1, m1 = (str(root / "logs" / "in" / f"{k}.pt") for k in ("u1", "m1"))
    lu, _ = sub(root, paths, L.T32Chain, "r2_b1_U", 2, [1], "U", cal=cal, start_policy=u1, h24_model=m1)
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
    (lu.out / "refit" / "r1S").mkdir(parents=True)
    (lu.out / "refit" / "r1S" / "wm.pt").write_bytes(b"refit: M_2 dynamics, M_1 stop branch")
    (lu.out / "refit" / "r1S" / "wm.pt.pilot.json").write_text(json.dumps(dict(aux_sha256=digest)))
    (lu.out / "retrain").mkdir(exist_ok=True)


def test_reuse_previous_continues_and_is_recorded(tmp_path, monkeypatch):
    lu, m1 = chained(tmp_path, monkeypatch, "reuse-previous")
    record_stage(monkeypatch, DEGENERATE)
    outs, note = lu.stage_record()
    assert note == "recorded; calibration: reused from round 1 (0 complete falls, 40 surviving episodes in cal.npz)"
    record_stage(monkeypatch, dict(DEGENERATE, falls=3, surviving=0))                 # no survivor: still T28's gate
    with pytest.raises(L.t18.StageGate, match="CALIBRATION_DEGENERATE"):
        lu.stage_record()
    reuse_files(lu)
    monkeypatch.setattr(L, "stop_branch_digest", lambda p: "d" * 64)
    monkeypatch.setattr(t28.T28Launch, "stage_retrain", lambda self: pytest.fail("option 1 ran on a degenerate calibration"))
    outs, note = lu.stage_retrain()
    m2 = lu.round_model("1S")
    assert m2.read_bytes() == b"refit: M_2 dynamics, M_1 stop branch" and m2 in outs
    assert "calibration: reused from round 1 (0 complete falls" in note
    rec = json.loads((lu.out / "retrain" / "calibration_reuse.json").read_text())
    assert rec["stop_branch_from"] == m1 and rec["counts"]["falls"] == 0 and rec["model_sha256"] == L.sha256(m2)
    assert json.loads((lu.out / "retrain" / "stop_settings.json").read_text())["chosen_w"] == {"r1S": None}
    assert L.calibration_note(lu.out).startswith("calibration: reused from round 1 (0 complete falls")
    assert L.calibration_note(tmp_path / "nothing") == "none: no refit"


def test_reuse_previous_refuses_a_stop_branch_that_is_not_m_r_minus_1s(tmp_path, monkeypatch):
    lu, _ = chained(tmp_path, monkeypatch, "reuse-previous")
    reuse_files(lu, digest="e" * 64)
    monkeypatch.setattr(L, "stop_branch_digest", lambda p: "d" * 64)
    with pytest.raises(L.StageError, match="stop branch is not M_r-1's"):
        lu.stage_retrain()
    assert not lu.round_model("1S").exists()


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
    monkeypatch.setattr(L.score, "readout", lambda *a: dict(outcome="SCORED", reasons=[], rounds=[], quorum=2, continuing=[1, 2, 3],
                                                             next_round=False, exposure_multiple=1, bars={}, start={}))
    monkeypatch.setattr(L.score, "text", lambda v: "NEXT ROUND: no\n")
    pr.score(2, {})
    cal = json.loads((out / "score" / "r2.json").read_text())["calibration"]
    assert cal["r2b2"] == "calibration: reused from round 1 (0 complete falls, 40 surviving episodes in cal.npz)"
    assert cal["r2b1"] == cal["r1b1"] == "fresh: recalibrated on this round's calibration" and len(cal) == 6


def test_swapped_restores_module_globals():
    before = t28.ARMS
    with pytest.raises(RuntimeError):
        with L.swapped(t28, ARMS=("F",)):
            assert t28.ARMS == ("F",)
            raise RuntimeError
    assert t28.ARMS == before
