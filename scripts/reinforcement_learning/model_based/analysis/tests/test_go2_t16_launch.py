"""T16 launcher: approval refusal (a D8 row does not approve T16), stage order / resume / retry / gate, the checkpoint
stage selector (by iteration and by logged return), the run-number and seed guards, the plan output, the recorded
PYTHONPATH and import check, and the recorder smoke (approval scope, output never read later, trace checks)."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

MB = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MB))
import go2_t16_launch as L  # noqa: E402

GIT = ["git", "-c", "user.email=t@t", "-c", "user.name=t"]
ITERS = list(range(0, 4000, 50)) + [3999]


def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    for rel in L.CODE:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(f"# {rel}\n")
    (root / ".gitignore").write_text("logs/\nt16/\n")
    for c in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "base"]):
        subprocess.run((GIT if c[0] != "init" else ["git"]) + c, cwd=root, check=True)
    run = root / L.S2_RUN
    run.mkdir(parents=True)
    for it in ITERS:
        (run / f"model_{it}.pt").write_bytes(f"policy {it}".encode())
    paths = {"s2_policy": str(run / "model_3999.pt")}
    for name in L.INPUTS:
        if name == "s2_policy":
            continue
        p = root / "logs" / "in" / f"{name}.bin"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(name.encode())
        paths[name] = str(p)
    (root / "logs" / "d7eval").mkdir()
    paths["d7_eval"] = str(root / "logs" / "d7eval")
    fake_rsl(tmp_path / "rsl_rl_rwm")
    log = tmp_path / "decisions-log.ai.md"
    log.write_text("| Date | Decision | Why | Who | Source |\n|---|---|---|---|---|\n"
                   "| 2026-11-26 decision | **D8 launch approved** (Charbel, 10:15 Rome): preflight green | x | Charbel | chat |\n"
                   "| 2026-12-09 decision | **T16 launch approved** (Charbel, 09:30 Rome): rules 1-8 frozen | x | Charbel | chat |\n"
                   "| 2026-12-03 decision | **T16 record smoke approved** (Charbel, 14:00 Rome): one short slot | x | Charbel | chat |\n")
    paths["_log"] = str(log)
    return root, paths


def fake_rsl(rsl):
    """A clean git checkout holding a fake rsl_rl package."""
    (rsl / "rsl_rl").mkdir(parents=True)
    (rsl / "rsl_rl" / "__init__.py").write_text("\n")
    for c in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "rsl"]):
        subprocess.run((GIT if c[0] != "init" else ["git"]) + c, cwd=rsl, check=True)
    return rsl


@pytest.fixture(autouse=True)
def no_prefixes(monkeypatch):
    monkeypatch.setattr(L, "INPUTS", {k: (v[0], None) for k, v in L.INPUTS.items()})
    monkeypatch.delenv("D8_PYTHONPATH", raising=False)


APPROVAL = lambda paths, date="2026-12-09", time="09:30": dict(log=paths["_log"], date=date, time=time)
SMOKE_APPROVAL = lambda paths: dict(log=paths["_log"], date="2026-12-03", time="14:00", scope="smoke")
RECORD = "2026-12-09 09:30 T16 rules 1-8"


def init(root, paths, approval="default", out="t16", settings=None, rule_record=RECORD, rsl_root=None):
    approval = APPROVAL(paths) if approval == "default" else approval
    return L.T16Launch.init(root / out, approval, paths, settings, rule_record, root=root, rsl_root=rsl_root)


def fake_stages(calls, fail=None, gate=None):
    def make(name):
        def f():
            calls.append(name)
            if name == fail:
                raise L.StageError(f"{name} broke")
            if name == gate:
                raise L.StageGate(f"{name} gate failed")
            return [], f"{name} ok"
        return f
    return {n: make(n) for n, _ in L.STAGES}


def test_approval_refusal(tmp_path):
    root, paths = repo(tmp_path)
    # no approval: CPU stages run, the first GPU stage is refused
    init(root, paths, approval=None, out="cpu")
    calls = []
    assert L.T16Launch(root / "cpu", root=root).run(stages=fake_stages(calls)) == "needs_approval:record_smoke"
    assert calls == ["import_check", "preflight", "list_checkpoints"]
    # D8's approval row does not approve T16; a wrong time or format is refused; GPU needs the dated rule record
    with pytest.raises(L.StageError, match="T16 launch approved"):
        init(root, paths, approval=APPROVAL(paths, "2026-11-26", "10:15"), out="a")
    with pytest.raises(L.StageError, match="expected one row"):
        init(root, paths, approval=APPROVAL(paths, time="09:31"), out="b")
    with pytest.raises(L.StageError, match="YYYY-MM-DD"):
        init(root, paths, approval=APPROVAL(paths, date="9 Dec"), out="c")
    for rec in (None, "T16 rules frozen"):
        with pytest.raises(L.StageError, match="frozen T16 rules"):
            init(root, paths, out="d", rule_record=rec)
    assert not any((root / x).exists() for x in "abcd")
    # approved: the row is re-checked before each GPU stage
    man = init(root, paths)
    assert man["gpu_allowed"] and "T16 launch approved" in man["approval"]["row"] and man["rule_record"] == RECORD
    Path(paths["_log"]).write_text(Path(paths["_log"]).read_text().replace("T16 launch approved", "T16 launch held"))
    calls = []
    with pytest.raises(L.StageError, match="expected one row"):
        L.T16Launch(root / "t16", root=root).run(stages=fake_stages(calls))
    assert calls == ["import_check", "preflight", "list_checkpoints"]


def test_stage_order_resume_retry_and_gate(tmp_path):
    root, paths = repo(tmp_path)
    init(root, paths)
    launch, calls = L.T16Launch(root / "t16", root=root), []
    assert launch.run(stages=fake_stages(calls, fail="fit")) == "error:fit"
    assert calls == ["import_check", "preflight", "list_checkpoints", "record_smoke", "record", "prepare", "fit"]
    calls.clear()
    assert launch.run(stages=fake_stages(calls)).startswith("blocked:fit") and calls == []
    (root / "t16" / "fit" / "fit.log").write_text("attempt 1\n")
    assert launch.run(stages=fake_stages(calls, gate="qualify"), retry="fit") == "gate_failed:qualify"
    assert calls == ["fit", "retrain", "qualify"]
    assert (root / "t16" / "fit.attempt1" / "fit.log").read_text() == "attempt 1\n"
    assert launch.run(stages=fake_stages(calls), retry="qualify") == "gate_failed:qualify"     # a gate is not retried
    assert "train" not in calls
    log = (root / "t16" / "queue.log").read_text()
    assert "[t16 fit] error: fit broke" in log and "[t16 qualify] gate_failed" in log and "[d8" not in log
    # a code change between stages stops the next stage
    init(root, paths, out="t16b")
    lb = L.T16Launch(root / "t16b", root=root)
    assert lb.run(stages=fake_stages([]), until="record") == "stopped"
    (root / L.CODE[2]).write_text("edited\n")
    with pytest.raises(L.StageError, match="tree changed"):
        lb.run(stages=fake_stages([]))


def test_select_stages_by_iteration_and_return():
    assert L.select_stages(ITERS, "iteration", [50, 250, 500, 1000, 2000, 3999]) == [50, 250, 500, 1000, 2000, 3999]
    with pytest.raises(L.StageError, match=r"no checkpoint for iterations \[275\]"):
        L.select_stages(ITERS, "iteration", [50, 275])
    with pytest.raises(L.StageError, match="no checkpoints"):
        L.select_stages([], "iteration", [50])
    # logged return grows linearly from -5 to 35 over 4000 iterations (logged every iteration); final = 35
    ret = {i: -5 + 40 * i / 3999 for i in range(4000)}
    picks = L.select_stages(ITERS, "return", fractions=[0.10, 0.25, 0.50, 0.75, 0.90], returns=ret)
    final = ret[3999]
    assert picks[-1] == 3999 and len(picks) == 6
    for f, it in zip([0.10, 0.25, 0.50, 0.75, 0.90], picks):
        assert ret[it] >= f * final and (it == 0 or ret[it - 50] < f * final)   # the FIRST saved checkpoint reaching it
    # sparse logging: the value at a checkpoint is the last one logged before it
    sparse = {0: 1.0, 1000: 5.0, 3000: 9.0, 3999: 10.0}
    assert L.select_stages(ITERS, "return", fractions=[0.5], returns=sparse) == [1000, 3999]
    with pytest.raises(L.StageError, match="repeated or unordered"):
        L.select_stages(ITERS, "return", fractions=[0.5, 0.45], returns=sparse)
    with pytest.raises(L.StageError, match="not positive"):
        L.select_stages(ITERS, "return", fractions=[0.5], returns={0: -3.0, 3999: -1.0})
    with pytest.raises(L.StageError, match="needs the logged returns"):
        L.select_stages(ITERS, "return", fractions=[0.5], returns=None)


def test_read_returns_from_tensorboard(tmp_path):
    from torch.utils.tensorboard import SummaryWriter
    w = SummaryWriter(str(tmp_path))
    for i in (0, 50, 100):
        w.add_scalar("Train/mean_reward", i / 10, i)
    w.close()
    assert L.read_returns(tmp_path, "Train/mean_reward") == {0: 0.0, 50: 5.0, 100: 10.0}
    assert L.read_returns(tmp_path, "Train/other") is None and L.read_returns(tmp_path / "none", "x") is None


def test_run_number_and_seed_guards(tmp_path):
    root, paths = repo(tmp_path)
    for runs, msg in ((dict(a=4003, b=5002), "not D8's"), (dict(a=5001, b=4004), "not D8's"),
                      (dict(a=5001, b=5001), "distinct")):
        with pytest.raises(L.StageError, match=msg):
            init(root, paths, approval=None, out="x", settings=dict(runs=runs))
    (root / "logs" / "offline" / "go2_flat" / "2026-12-10_01-00-00_5002").mkdir(parents=True)
    with pytest.raises(L.StageError, match="run IDs already used"):
        init(root, paths, approval=None, out="x")
    (root / "logs" / "offline" / "go2_flat" / "2026-12-10_01-00-00_5002").rmdir()
    assert init(root, paths, approval=None, out="ok")["settings"]["runs"] == dict(a=5001, b=5002)
    with pytest.raises(L.StageError, match="seeds must be distinct and new"):
        init(root, paths, approval=None, out="x", settings=dict(probe_seed_base=910))          # p2 -> 912, p4 -> 914
    with pytest.raises(L.StageError, match="seeds must be distinct and new"):
        init(root, paths, approval=None, out="x", settings=dict(record_seed_bases=[500, 500]))
    with pytest.raises(L.StageError, match="1..6"):
        init(root, paths, approval=None, out="x", settings=dict(leave_out_stage=7))
    assert not (root / "x").exists()


def test_list_checkpoints_record_commands_and_plan(tmp_path, capsys, monkeypatch):
    root, paths = repo(tmp_path)
    init(root, paths)
    launch = L.T16Launch(root / "t16", root=root)
    monkeypatch.chdir(root)
    st = dict(fake_stages([]), list_checkpoints=launch.stage_list_checkpoints)
    assert launch.run(stages=st, until="list_checkpoints") == "stopped"
    s = json.loads((root / "t16" / "list_checkpoints" / "stages.json").read_text())
    assert s["count"] == 81 and [x["iteration"] for x in s["stages"]] == [50, 250, 500, 1000, 2000, 3999]
    assert s["stages"][-1]["sha256"] == launch.manifest["inputs"]["s2_policy"]["sha256"]
    c = launch.commands()
    rec = [x for x in c["record"] if "record_pre_reset_transitions.py" in x[1]]
    assert len(rec) == 6 * 2 + 2
    first = rec[0]
    assert first[first.index("--checkpoint") + 1] == f"{L.S2_RUN}/model_50.pt"
    assert [r[r.index("--seed") + 1] for r in rec] == \
        ["501", "601", "502", "602", "503", "603", "504", "604", "505", "605", "506", "606", "702", "704"]
    prep = c["prepare"][0]
    assert prep.count("--source") == 12 and prep.count("--probe") == 2
    a, b = c["train"]
    assert "--init-policy-checkpoint" in a and "--init-policy-checkpoint" not in b
    assert a[a.index("paper_warm") + 1] == "5001" and b[b.index("paper_warm") + 1] == "5002"
    assert a[a.index("--max-iterations") + 1] == "300" and b[b.index("--max-iterations") + 1] == "2500"
    assert "--warm_start" not in c["fit"][0]
    assert c["fit"][0][c["fit"][0].index("--norm_stats") + 1].endswith("prepare/data/go2_norm.npz")
    # leaving a whole stage out moves its recordings from --source to --probe
    flags = [x for k, v in paths.items() if not k.startswith("_") for x in (f"--{k.replace('_', '-')}", v)]
    assert L.main(["init", "t16lo", "--approval-log", "none", "--leave-out-stage", "3", "--probe-stages", "",
                   "--run-b", "5003", *flags]) == 0                                  # the CLI wiring (cwd = repo root)
    lo = L.T16Launch(root / "t16lo", root=root)
    assert lo.manifest["settings"]["runs"] == dict(a=5001, b=5003) and not lo.manifest["gpu_allowed"]
    p2 = lo.commands()["prepare"][0]
    assert p2.count("--source") == 10 and p2.count("--probe") == 2 and any("f030k3.npz" in x for x in p2)
    # plan: settings with (C), every stage with its estimate, the total
    assert L.main(["plan", str(root / "t16")]) == 0
    out = capsys.readouterr().out
    assert "(C) stage_rule = \"iteration\"" in out and "(C) runs = {\"a\": 5001, \"b\": 5002}" in out
    for stage, _ in L.STAGES:
        assert f"[{stage}]" in out
    assert "estimate ~1.5-2.8 h GPU" in out and L.TOTAL in out and "GPU stages allowed (2026-12-09 09:30)" in out


def test_wrapper_pythonpath_is_the_recorded_rsl_root(tmp_path, monkeypatch):
    root, paths = repo(tmp_path)
    other = fake_rsl(tmp_path / "elsewhere" / "rsl_rl_rwm")          # not root/../rsl_rl_rwm (D8's wrapper path)
    man = init(root, paths, approval=None, rsl_root=other)
    assert man["pythonpath"] == f"{L.OMNI}:{other.resolve()}" and man["rsl_rl_rwm"]["path"] == str(other.resolve())
    launch, log = L.T16Launch(root / "t16", root=root), tmp_path / "pp.log"
    monkeypatch.setenv("PYTHONPATH", "/shell/value")                 # the shell's PYTHONPATH is replaced
    assert launch._run_cmd([sys.executable, "-c", "import os; print(os.environ['PYTHONPATH'])"], log, False) == 0
    assert log.read_text().strip() == f"{L.OMNI}:{other.resolve()}"
    monkeypatch.setenv("D8_PYTHONPATH", "/somewhere/else")            # an override not recorded at init is refused
    with pytest.raises(L.StageError, match="not the launch's recorded PYTHONPATH"):
        launch._run_cmd([sys.executable, "-c", "pass"], log, False)


def test_import_check(tmp_path, monkeypatch):
    root, paths = repo(tmp_path)
    monkeypatch.setenv("PY", sys.executable)                          # the wrapper's interpreter
    rsl = (tmp_path / "rsl_rl_rwm").resolve()
    init(root, paths, approval=None)
    ok = L.T16Launch(root / "t16", root=root)
    assert ok.run(stages={"import_check": ok.stage_import_check}, until="import_check") == "stopped"
    rec = json.loads((root / "t16" / "import_check" / "import_check.json").read_text())
    assert rec["rsl_rl_file"] == str(rsl / "rsl_rl" / "__init__.py") and rec["python"] == sys.executable
    assert rec["rsl_rl_rwm"] == dict(path=str(rsl), head=ok.manifest["rsl_rl_rwm"]["head"])
    assert rec["pythonpath"] == f"{L.OMNI}:{rsl}"
    # a recorded override that puts a shadow rsl_rl first: the import resolves elsewhere and the stage fails
    shadow = tmp_path / "shadow"
    (shadow / "rsl_rl").mkdir(parents=True)
    (shadow / "rsl_rl" / "__init__.py").write_text("\n")
    monkeypatch.setenv("D8_PYTHONPATH", f"{shadow}{os.pathsep}{rsl}")
    init(root, paths, approval=None, out="shadowed")
    bad = L.T16Launch(root / "shadowed", root=root)
    assert bad.manifest["pythonpath"] == f"{shadow}{os.pathsep}{rsl}"
    assert bad.run(stages={"import_check": bad.stage_import_check}) == "error:import_check"
    assert str(shadow / "rsl_rl" / "__init__.py") in bad.status("import_check")["note"]
    # set at run time only: refused before anything is imported
    monkeypatch.delenv("D8_PYTHONPATH")
    init(root, paths, approval=None, out="late")
    monkeypatch.setenv("D8_PYTHONPATH", f"{shadow}{os.pathsep}{rsl}")
    late = L.T16Launch(root / "late", root=root)
    assert late.run(stages={"import_check": late.stage_import_check}) == "error:import_check"
    assert "not the launch's recorded PYTHONPATH" in late.status("import_check")["note"]


def test_gpu_stages_need_the_import_check(tmp_path):
    root, paths = repo(tmp_path)
    init(root, paths)
    calls = []
    st = {k: v for k, v in fake_stages(calls).items() if k != "import_check"}
    assert L.T16Launch(root / "t16", root=root).run(stages=st) == "needs_import_check:record_smoke"
    assert calls == ["preflight", "list_checkpoints"]


def test_record_smoke_approval_and_isolation(tmp_path):
    root, paths = repo(tmp_path)
    # a smoke row allows record_smoke only; no rule record needed; a smoke row is not a launch row and vice versa
    man = init(root, paths, approval=SMOKE_APPROVAL(paths), out="smoke", rule_record=None)
    assert man["gpu_allowed"] and man["approval"]["scope"] == "smoke" and "record smoke approved" in man["approval"]["row"]
    calls = []
    assert L.T16Launch(root / "smoke", root=root).run(stages=fake_stages(calls)) == "needs_approval:record"
    assert calls == ["import_check", "preflight", "list_checkpoints", "record_smoke"]
    with pytest.raises(L.StageError, match="T16 launch approved"):
        init(root, paths, approval=dict(SMOKE_APPROVAL(paths), scope="launch"), out="x")
    with pytest.raises(L.StageError, match="T16 record smoke approved"):
        init(root, paths, approval=dict(APPROVAL(paths), scope="smoke"), out="x")
    # the smoke command is the record stage's recorder, stage 1 checkpoint, tiny; no later stage reads record_smoke/
    init(root, paths)
    c = L.T16Launch(root / "t16", root=root).commands()
    smoke, first = c["record_smoke"][0], c["record"][0]
    assert smoke[:2] == first[:2] and smoke[smoke.index("--checkpoint") + 1] == f"{L.S2_RUN}/model_50.pt"
    assert [smoke[smoke.index(f) + 1] for f in ("--num_envs", "--num_steps", "--friction-scale")] == ["4", "200", "0.3"]
    assert [x for x in smoke if x.startswith("--")] == [x for x in first if x.startswith("--")]
    assert smoke[-1].endswith("t16/record_smoke/smoke.npz")
    folder = str(root / "t16" / "record_smoke")
    assert not [k for k, v in c.items() if k != "record_smoke" for cmd in v for x in cmd if folder in x]


def fake_trace(out, checkpoint, sha, steps=200, envs=4, drop=None):
    meta = dict(schema="pre_reset_transitions_v1", verified_terminal_rows=0, task=L.TASK, num_envs=envs,
                num_steps=steps, checkpoint=checkpoint, checkpoint_sha256=sha, friction_shift=dict(static=0.3))
    arr = dict(state=np.zeros((steps, envs, 45), np.float32), next_state=np.zeros((steps, envs, 45), np.float32),
               action=np.zeros((steps, envs, 12), np.float32), done=np.zeros((steps, envs), bool),
               terminated=np.zeros((steps, envs), bool), time_out=np.zeros((steps, envs), bool),
               contact=np.zeros((steps, envs, 8), np.float32), command=np.zeros((steps, envs, 3), np.float32),
               reward_terms=np.zeros((steps, envs, 16), np.float32), metadata=json.dumps(meta))
    arr.pop(drop, None)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arr)


def test_record_smoke_stage_checks_the_trace(tmp_path, monkeypatch):
    root, paths = repo(tmp_path)
    monkeypatch.chdir(root)
    ck = (root / L.S2_RUN / "model_50.pt").resolve()

    def runner(sha=None, drop=None):
        def run(cmd, log, gpu):
            assert gpu and cmd[1].endswith("record_pre_reset_transitions.py")
            Path(log).write_text("[friction] verified in the simulator: x\n")
            fake_trace(Path(cmd[cmd.index("--out") + 1]), str(ck), sha or L.sha256(ck), drop=drop)
            return 0
        return run
    for out, kw, want in (("good", {}, "done"), ("badsha", dict(sha="0" * 64), "error"),
                          ("noreward", dict(drop="reward_terms"), "error")):
        init(root, paths, out=out)
        la = L.T16Launch(root / out, root=root, runner=runner(**kw), gpu_free_mb=lambda: 1 << 20)
        st = dict(fake_stages([]), list_checkpoints=la.stage_list_checkpoints, record_smoke=la.stage_record_smoke)
        assert la.run(stages=st, until="record_smoke") == ("stopped" if want == "done" else "error:record_smoke")
        assert la.status("record_smoke")["state"] == want
    s = json.loads((root / "good" / "record_smoke" / "smoke.json").read_text())
    assert s["checkpoint"] == str(ck) and s["checkpoint_sha256"] == L.sha256(ck) and s["iteration"] == 50
    assert s["state_shape"] == [200, 4, 45]
    assert "checkpoint_sha256" in L.T16Launch(root / "badsha", root=root).status("record_smoke")["note"]
    assert "lacks ['reward_terms']" in L.T16Launch(root / "noreward", root=root).status("record_smoke")["note"]
