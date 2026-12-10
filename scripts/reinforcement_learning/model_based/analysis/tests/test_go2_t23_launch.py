"""T23 launcher: fresh seeds and runs (everything #18-T22 used is refused), three arms per block with the restored optimizer
in FR and UR only, FR / UR differing only in the model and FR / FN only in the optimizer, the optimizer line and Adam step
counts checked after every lane (a new optimizer in FR, or a restored one in FN, stops the stage), 300-update cells for
START / FR / UR at both frictions and 53-update cells for FR / UR / FN at nominal only, the report on exactly those cells
and the verdict on the frozen T23 bar."""
import json
import sys
from pathlib import Path

import pytest

MB = Path(__file__).resolve().parents[2]
for p in (str(MB), str(MB / "analysis"), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)
import go2_t19_launch as t19  # noqa: E402
import go2_t23_launch as L  # noqa: E402
import go2_t23_score as score  # noqa: E402
import test_go2_t18_launch as h  # noqa: E402
import test_go2_t19_launch as h19  # noqa: E402

RECORD = "2026-12-12 10:00 T23 settings and bar frozen"


@pytest.fixture(autouse=True)
def no_prefixes(monkeypatch):
    monkeypatch.setattr(L, "INPUTS", {k: (v[0], None) for k, v in L.INPUTS.items()})
    monkeypatch.setattr(t19, "INPUTS", {k: (v[0], None) for k, v in t19.INPUTS.items()})
    monkeypatch.delenv("D8_PYTHONPATH", raising=False)


def repo(tmp_path, monkeypatch):
    root, paths = h19.repo(tmp_path, monkeypatch)
    for rel in set(L.CODE) - set(t19.CODE):
        (root / rel).write_text(f"# {rel}\n")
    h19.subprocess.run(h.GIT + ["add", "-A"], cwd=root, check=True)
    h19.subprocess.run(h.GIT + ["commit", "-qm", "t23"], cwd=root, check=True)
    log = Path(paths["_log"])
    log.write_text(log.read_text() + "| 2026-12-12 decision | **T23 launch approved** (Charbel, 10:00 Rome): x | x | Charbel | chat |\n")
    return root, paths


def init(root, paths, out="t23", settings=None, approval="default"):
    approval = dict(log=paths["_log"], date="2026-12-12", time="10:00") if approval == "default" else approval
    return L.T23Launch.init(root / out, approval, paths, settings, RECORD, h19.GATE, root=root, rsl_root=root.parent / "rsl_rl_rwm")


def test_guards(tmp_path, monkeypatch):
    root, paths = repo(tmp_path, monkeypatch)
    for bad, match in ((dict(ppo_seeds=[1001, 6002, 6003]), "PPO seeds"), (dict(ppo_seeds=[2003, 6002, 6003]), "PPO seeds"),
                       (dict(ppo_seeds=[6001, 6002]), "PPO seeds"), (dict(probe_seeds=[918, 932, 933]), "recording seeds"),
                       (dict(batch_seeds=[106, 112, 113]), "recording seeds"), (dict(calibration_seeds=[931, 935, 936]), "recording seeds"),
                       (dict(refit_seeds=[2, 6, 7]), "refit seeds"), (dict(eval_seeds=[50, 71]), "evaluation seeds"),
                       (dict(eval_seeds=[62, 71]), "evaluation seeds"), (dict(run_base=5031), "reuse"), (dict(run_base=5319), "reuse"),
                       (dict(design="shared"), "per_pair"), (dict(early_updates=103), "update counts"), (dict(ppo_iterations=200), "update counts"),
                       (dict(bar=dict(score.BAR, confirm=dict(score.BAR["confirm"], min_kept=0))), "bar")):
        with pytest.raises(L.StageError, match=match):
            init(root, paths, out="bad", settings=bad)
    assert not (root / "bad").exists()


def test_arms_runs_and_commands(tmp_path, monkeypatch):
    root, paths = repo(tmp_path, monkeypatch)
    init(root, paths)
    lc = L.T23Launch(root / "t23", root=root)
    assert lc.manifest["settings"]["runs"] == {f"{a}{s}": 5401 + 3 * i + j for i, s in enumerate((6001, 6002, 6003)) for j, a in enumerate(("FR", "UR", "FN"))}
    assert lc.arms() == tuple(f"{a}{s}" for s in (6001, 6002, 6003) for a in ("FR", "UR", "FN"))
    c = lc.commands()
    assert [x[x.index("--seed") + 1] for x in c["record"][:3]] == ["931", "111", "934"] and [x[x.index("--seed") + 1] for x in c["refit"]] == ["5", "6", "7"]
    tr = c["train"]
    for k in range(3):
        fr, ur, fn = tr[3 * k: 3 * k + 3]
        assert "--init-policy-optimizer" in fr and "--init-policy-optimizer" in ur and "--init-policy-optimizer" not in fn
        d = [i for i, (a, b) in enumerate(zip(fr, ur)) if a != b]
        assert [fr[i] for i in d] == [paths["h24_model"], str(5401 + 3 * k)] and ur[d[0]] == str(lc.round_model(k + 1))
        assert [x for x in fr if x not in ("--init-policy-optimizer", str(5401 + 3 * k))] == [x for x in fn if x != str(5403 + 3 * k)]
        assert fr[fr.index("--seed") + 1] == fn[fn.index("--seed") + 1] == str(6001 + k)
    ev = c["eval"]
    cell = lambda x: (Path(x[x.index("--out_csv") + 1]).parent.name, x[x.index("--friction-scale") + 1])
    got = sorted(cell(x) for x in ev)
    want = sorted([(f"{t}_cmd10_s{s}", f) for f in ("0.3", "1.0") for t in ["START"] + [f"{a}{b}" for b in (6001, 6002, 6003) for a in ("FR", "UR")]
                   for s in (70, 71)] + [(f"{a}{b}i53_cmd10_s{s}", "1.0") for b in (6001, 6002, 6003) for a in ("FR", "UR", "FN") for s in (70, 71)])
    assert len(ev) == 46 and got == want
    assert "go2_t23_score.py" in " ".join(c["verdict"][0])
    text = lc.plan_text()
    assert "FN 5403" in text and "(C) eval_seeds = [70, 71]" in text and "9 lanes, 46 cells" in text


def ppo(tmp_path, monkeypatch, bad=None):
    """Every stage but train faked; e1_train faked: writes the log with the optimizer line for restored arms and the
    policies at 3, 53 and 300 updates (a JSON stand-in read by the patched adam_steps). bad = {arm: what to break}."""
    root, paths = repo(tmp_path, monkeypatch)
    start = paths["start_policy"]
    Path(start).write_text(json.dumps(dict(iter=4298, step=6000, lr=2.562891e-4)))
    h.evidence(tmp_path, L.sha256(start), monkeypatch)
    init(root, paths)
    monkeypatch.setattr(L, "adam_steps", lambda p: (lambda d: (d["iter"], {d["step"]}, d["lr"]))(json.loads(Path(p).read_text())))
    tags = {}

    def runner(cmd, log, gpu):
        run, q = cmd[cmd.index("paper_warm") + 1], cmd[cmd.index("--startup-share") + 1]
        arm = next(a for a, r in lc.S("runs").items() if str(r) == run)
        restored = "--init-policy-optimizer" in cmd
        rel = f"logs/offline/go2_flat/2026-12-12_00-00-00_{run}"
        (root / rel).mkdir(parents=True)
        base = 6000 if restored != (bad or {}).get(arm, {}).get("flip", False) else 0
        for k in (3, 53, 300):
            (root / rel / f"policy_{4297 + k}.pt").write_text(json.dumps(dict(iter=4297 + k, step=base + 20 * k, lr=1e-4)))
        line = f"[t22] optimizer continued from {Path(start).resolve()}: learning rate 2.562891e-04, Adam steps [6000]\n"
        its = "".join(f"Learning iteration {k}/4598\nMean episode startup_reset_fraction: {q}\n" for k in range(4298, 4598))
        Path(log).write_text((line if restored != (bad or {}).get(arm, {}).get("line", False) else "") +
                             f"[go2] initial policy x sha256 y; {'saved' if restored else 'new'} optimizer\n"
                             f"[go2] reward contract s2: 16 terms\n[d6] startup resets: share {q}\nwarm_start_resets= True\n"
                             f"{its}Training completed. Policy saved to {rel}.\n")
        return 0
    lc = L.T23Launch(root / "t23", root=root, runner=runner, gpu_free_mb=lambda: 49152, sleep=lambda s: None)
    stages = {n: (lambda: ([], "ok")) for n, _ in L.STAGES} | {"train": lc.stage_train}
    return lc, stages


def test_train_checks_the_optimizer_of_every_lane(tmp_path, monkeypatch):
    lc, stages = ppo(tmp_path, monkeypatch)
    assert lc.run(stages=stages) == "complete", lc.status("train")
    r = json.loads((lc.out / "train" / "FN6002.json").read_text())
    assert r["optimizer"] == "new" and r["early_policy"].endswith("policy_4350.pt") and r["early_policy_sha256"] == L.sha256(r["early_policy"])
    assert json.loads((lc.out / "train" / "UR6003.json").read_text())["optimizer"] == "restored"
    assert "Adam steps checked at 3, 53 and 300 updates" in lc.status("train")["note"]


@pytest.mark.parametrize("arm, what, text", [("FR6001", "flip", "Adam steps [60]"), ("UR6002", "line", "does not show the restored"),
                                             ("FN6003", "line", "does not show a new"), ("FN6001", "flip", "Adam steps [6060]")])
def test_a_wrong_optimizer_stops_the_stage(tmp_path, monkeypatch, arm, what, text):
    lc, stages = ppo(tmp_path, monkeypatch, bad={arm: {what: True}})
    assert lc.run(stages=stages) == "error:train"
    assert arm in lc.status("train")["note"] and text in lc.status("train")["note"], lc.status("train")["note"]


def test_fr_and_fn_may_differ_only_in_the_optimizer_option():
    fr = dict(seed=6001, run_num=5401, created_utc="a", git=dict(dirty=False), args=dict(run_num=5401, init_policy_optimizer=True, seed=6001))
    fn = dict(seed=6001, run_num=5403, created_utc="b", git=dict(dirty=False), args=dict(run_num=5403, seed=6001))
    assert L.fn_match_problems(fr, fn, 6001) == []
    assert any("startup" in p for p in L.fn_match_problems(fr, dict(fn, args=dict(fn["args"], startup_reset_share=0.5)), 6001))
    assert any("optimizer option" in p for p in L.fn_match_problems(fr, dict(fn, args=dict(fn["args"], init_policy_optimizer=True)), 6001))
    assert any("seed" in p for p in L.fn_match_problems(fr, dict(fn, seed=6002), 6001))


def finished(lc, start_sha):
    """Every stage done; train records with final and 53-update policies; valid cells for exactly the T23 cells."""
    from test_go2_d8_score import write_cell
    o, root = lc.out, lc.root
    h.pooled_copy(lc.t16_data(), o / "prepare" / "data", start_sha)
    for d in ("match", "e3_after", "train", "eval"):
        (o / d).mkdir(exist_ok=True)
    (o / "e3_after" / "compare.json").write_text(json.dumps(dict(before_after={"probe_913.Q1": [True, True]})))
    for b in lc.blocks():
        (o / "match" / f"pair_{b['seed']}.log").write_text("MATCH: True\n")
        (o / "match" / f"fn_{b['seed']}.log").write_text("MATCH: True\n")
    ck = dict(START=Path(lc.inp("start_policy")))
    for a in lc.arms():
        rel = f"logs/offline/go2_flat/2026-12-12_00-00-00_{lc.S('runs')[a]}"
        (root / rel).mkdir(parents=True)
        fin, ear = root / rel / "policy_4597.pt", root / rel / "policy_4350.pt"
        fin.write_bytes(f"final {a}".encode()); ear.write_bytes(f"early {a}".encode())
        ck[a], ck[lc.early(a)] = fin, ear
        (o / "train" / f"{a}.log").write_text(f"Learning iteration 4596/4598\nLearning iteration 4597/4598\nTraining completed. Policy saved to {rel}.\n")
        (o / "train" / f"{a}.json").write_text(json.dumps(dict(policy=str(fin), policy_sha256=L.sha256(fin), early_policy=str(ear),
                                                               early_policy_sha256=L.sha256(ear), optimizer="new" if a.startswith("FN") else "restored",
                                                               wall_s=1500.0, realized_startup_share=0.39)))
    for t, path in ck.items():
        if t.startswith("FN") and "i" not in t:
            continue
        for f in lc.frictions_of(t):
            for s in lc.S("eval_seeds"):
                cell = lc.cell(t, f, s)
                write_cell(cell, envs=h.ENVS, steps=h.STEPS, n_falls=3, seed=s, friction=f, seed_data=s + len(t))
                summ = json.loads((cell / "episodes_summary.json").read_text())
                summ["checkpoint"] = str(path)
                if f == 1.0:
                    summ["friction_shift"] = None
                (cell / "episodes_summary.json").write_text(json.dumps(summ))
                (cell / "eval.log").write_text("[eval_ep] wrote\n" if f == 1.0 else "[friction] verified in the simulator\n")
    (o / "eval" / "cells.json").write_text(json.dumps(dict(wall_s={"x": 500.0})))
    entries = []
    for r in lc.rounds():
        d = lc.data(r)
        d.mkdir(parents=True, exist_ok=True)
        (d / "manifest.json").write_text(json.dumps(dict(split_check_ok=True)))
        (d.parent / "reproduction.json").write_text(json.dumps(dict(ok=True)))
        lc.rec(r).mkdir(parents=True)
        entries += [t19.collection_entry(h19.trace(lc.rec(r) / f"{k}.npz", sha=start_sha), k, r) for k in t19.KINDS]
    (o / "record").mkdir(exist_ok=True)
    (o / "record" / "collection_log.json").write_text(json.dumps(t19.collection_log(entries)))
    (o / "prepare" / "leak_coverage.json").write_text(json.dumps(dict(ok=True)))
    for n, _ in lc.STAGES:
        if n not in ("report", "verdict", "eval"):
            lc._write_status(n, dict(stage=n, state="done", wall_s=1.0, outputs={}, note=""))
    h.record_eval(lc)
    (o / "report").mkdir()


def test_report_and_verdict(tmp_path, monkeypatch):
    root, paths = repo(tmp_path, monkeypatch)
    init(root, paths, settings=dict(eval_envs=h.ENVS, eval_steps=h.STEPS))
    lc = L.T23Launch(root / "t23", root=root)
    finished(lc, L.sha256(paths["start_policy"]))
    outs, note = lc.stage_report()
    rep = json.loads((lc.out / "report" / "report.json").read_text())
    assert note == "pipeline PASS; start gate MET" and len(rep["validated_cells"]) == 46 and len(rep["blocks"]) == 3
    assert "FN6001@0.3" not in rep["policies"] and "FN6001i53@1" in rep["policies"] and "FR6001i53@0.3" not in rep["policies"]
    v = score.verdict(rep["policies"], rep["blocks"], json.loads((lc.out / "bar.json").read_text()))
    assert v["outcome"] == "NEGATIVE" and v["t22_confirmation"]["result"].startswith("EARLY LOSS NOT REPRODUCED")   # equal synthetic falls
    # a 53-update policy changed after training, or an extra cell: refused
    (lc.out / "eval" / "f030" / "FN6001_cmd10_s70").mkdir()
    with pytest.raises(L.StageError, match="unexpected"):
        lc.stage_report()
    (lc.out / "eval" / "f030" / "FN6001_cmd10_s70").rmdir()
    Path(json.loads((lc.out / "train" / "UR6002.json").read_text())["early_policy"]).write_bytes(b"changed")
    with pytest.raises(L.StageError, match="53-update policy changed"):
        lc.stage_report()


def test_main_uses_the_t23_launcher_and_restores_t19(tmp_path, monkeypatch, capsys):
    root, paths = repo(tmp_path, monkeypatch)
    monkeypatch.chdir(root)
    assert L.main(["init", "t23", "--approval-log", "none", "--start-policy", paths["start_policy"],
                   *[x for k, v in paths.items() if k not in ("_log", "start_policy") for x in (f"--{k.replace('_', '-')}", v)],
                   "--start-gate-record", h19.GATE, "--rsl-root", str(root.parent / "rsl_rl_rwm")]) == 0
    m = json.loads((root / "t23" / "launch_manifest.json").read_text())
    assert m["protocol"].startswith("T23") and m["settings"]["ppo_seeds"] == [6001, 6002, 6003] and m["settings"]["early_updates"] == 53
    assert json.loads((root / "t23" / "bar.json").read_text()) == score.BAR
    assert L.main(["plan", "t23"]) == 0 and "blocks: seed 6001: FR 5401 / UR 5402 / FN 5403" in capsys.readouterr().out
    assert t19.T19Launch.__name__ == "T19Launch" and t19.SETTINGS["ppo_seeds"] == [1001, 1002, 1003]


def test_completion_after_a_complete_run_does_not_recurse(tmp_path, monkeypatch, capsys):
    root, paths = repo(tmp_path, monkeypatch)
    init(root, paths)
    monkeypatch.chdir(root)
    seen = []
    monkeypatch.setattr(L, "T19_COMPLETION", lambda launch: seen.append(launch) or [])
    monkeypatch.setattr(L.T23Launch, "run", lambda self, until=None, retry=None: "complete")
    monkeypatch.setattr(L, "cells_of", lambda s: dict(final=0, early=0))
    (root / "t23" / "report").mkdir()
    (root / "t23" / "report" / "report.json").write_text(json.dumps(dict(validated_cells=[])))
    assert L.main(["run", "t23"]) == 0 and len(seen) == 1 and "[t19] COMPLETE" in capsys.readouterr().out
    assert json.loads((root / "t23" / "completion.json").read_text()) == dict(complete=True, problems=[])


def test_preflight_runs_the_t23_test_list(tmp_path, monkeypatch):
    root, paths = repo(tmp_path, monkeypatch)
    init(root, paths)
    pf = L.T23Launch(root / "t23", root=root).commands()["preflight"][0]
    assert pf[-len(L.TESTS):] == L.TESTS and any("test_go2_t23_launch.py" in x for x in pf)
