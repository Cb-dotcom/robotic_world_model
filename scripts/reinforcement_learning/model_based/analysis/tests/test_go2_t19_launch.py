"""T19 launcher: seed, run and design guards (PPO seed 1000, seeds 42-49, 917, 105, 914 refused; at least 3 pairs; both
frictions), a scored launch only with the start gate MET, bar.json written and guarded, rounds and pairs (per_pair vs
shared), matched pair commands, fresh probe and calibration per round with a leak check covering every held-out
recording, the collection log (kinds never pooled, cumulative interaction), and the report + verdict on validated cells;
a calibration with no complete fall or no survivor is the named gated stop CALIBRATION_DEGENERATE (at record and before
the stop retraining); final completion needs the validated report, the scorer's outputs on it and the unchanged
start-gate evidence, otherwise run exits non-zero; a CUDA out-of-memory is named, only that error is retried by
--retry oom, finished PPO lanes are kept, a partial run folder is moved aside and one with a saved policy stops."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

MB = Path(__file__).resolve().parents[2]
for p in (str(MB), str(MB / "analysis"), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)
import go2_t18_launch as t18  # noqa: E402
import go2_t19_launch as L  # noqa: E402
import go2_t19_score as score  # noqa: E402
import test_go2_t18_launch as h  # noqa: E402

RECORD, GATE = "2026-12-11 10:00 T19 settings and bar frozen", "2026-12-05 23:37 H24A CONFIRMED (seeds 46 + 47)"
BASES = iter(range(5400, 6000, 10))


@pytest.fixture(autouse=True)
def no_prefixes(monkeypatch):
    monkeypatch.setattr(L, "INPUTS", {k: (v[0], None) for k, v in L.INPUTS.items()})
    monkeypatch.delenv("D8_PYTHONPATH", raising=False)


def repo(tmp_path, monkeypatch):
    root, paths = h.repo(tmp_path)
    for rel in set(L.CODE) - set(t18.CODE):
        (root / rel).write_text(f"# {rel}\n")
    subprocess.run(h.GIT + ["add", "-A"], cwd=root, check=True)
    subprocess.run(h.GIT + ["commit", "-qm", "t19"], cwd=root, check=True)
    log = Path(paths["_log"])
    log.write_text(log.read_text() + "| 2026-12-11 decision | **T19 replication approved** (Charbel, 10:00 Rome): x | x | Charbel | chat |\n")
    h.evidence(tmp_path, t18.sha256(paths["start_policy"]), monkeypatch)
    return root, paths


def init(root, paths, out="t19", approval="default", settings=None, gate_record=GATE, base=None):
    approval = dict(log=paths["_log"], date="2026-12-11", time="10:00") if approval == "default" else approval
    s = dict(settings or {})
    s.setdefault("run_base", base or next(BASES))
    return L.T19Launch.init(root / out, approval, paths, s, RECORD, gate_record, root=root, rsl_root=root.parent / "rsl_rl_rwm")


def test_guards(tmp_path, monkeypatch):
    root, paths = repo(tmp_path, monkeypatch)
    for bad, match in ((dict(ppo_seeds=[1000, 1001, 1002]), "PPO seeds"), (dict(ppo_seeds=[1001, 1002]), "PPO seeds"),
                       (dict(probe_seeds=[917, 919, 920]), "recording seeds"), (dict(batch_seeds=[105, 107, 108]), "recording seeds"),
                       (dict(calibration_seeds=[914, 922, 923]), "recording seeds"),
                       (dict(calibration_seeds=[918, 922, 923]), "recording seeds"),          # = a probe seed
                       (dict(eval_seeds=[48, 50]), "42-49"), (dict(eval_seeds=[50]), "evaluation seeds"),
                       (dict(eval_frictions=[0.3]), "nominal"), (dict(run_base=5021), "reuse"),
                       (dict(design="both"), "design"), (dict(calibration="913"), "calibration"),
                       (dict(refit_seeds=[2, 3]), "refit_seeds"),
                       (dict(bar=dict(score.BAR, min_pairs=2)), "min_pairs")):
        with pytest.raises(L.StageError, match=match):
            init(root, paths, out="bad", settings=bad)
    # a scored launch needs the start gate MET; without an approval the CPU stages may still be prepared
    with pytest.raises(L.StageError, match="start gate MET"):
        init(root, paths, out="bad", gate_record=None)
    (Path(L.t18.QUALIFIED_STARTS[next(iter(L.t18.QUALIFIED_STARTS))]["evidence"]) / "score_f1.0.json").unlink()
    with pytest.raises(L.StageError, match="missing"):
        init(root, paths, out="bad")
    init(root, paths, out="cpu", approval=None)
    assert not (root / "bad").exists()


def test_bar_written_and_guarded_and_stage_order(tmp_path, monkeypatch):
    root, paths = repo(tmp_path, monkeypatch)
    man = init(root, paths)
    assert json.loads((root / "t19" / "bar.json").read_text()) == score.BAR and man["bar_sha256"] == t18.sha256(root / "t19" / "bar.json")
    launch, calls = L.T19Launch(root / "t19", root=root), []
    assert launch.run(stages=h.fake_stages(calls, gate="e3_after") | {"verdict": h.fake_stages(calls)["report"]}) == \
        "gate_failed:e3_after" and calls[-1] == "e3_after" and "train" not in calls
    init(root, paths, out="t19b")
    (root / "t19b" / "bar.json").write_text(json.dumps(dict(score.BAR, min_pairs=4)))
    with pytest.raises(L.StageError, match="bar.json changed"):
        L.T19Launch(root / "t19b", root=root).run(stages=h.fake_stages([]))
    calls = []
    fake = {n: (lambda n=n: (calls.append(n), ([], "ok"))[1]) for n, _ in L.STAGES}
    init(root, paths, out="t19c")
    assert L.T19Launch(root / "t19c", root=root).run(stages=fake) == "complete" and calls[-2:] == ["report", "verdict"]


def test_rounds_pairs_and_commands(tmp_path, monkeypatch):
    root, paths = repo(tmp_path, monkeypatch)
    init(root, paths, base=5031)
    launch = L.T19Launch(root / "t19", root=root)
    assert launch.manifest["settings"]["runs"] == dict(F1001=5031, U1001=5032, F1002=5033, U1002=5034, F1003=5035, U1003=5036)
    assert [ln[4] for ln in launch.lanes()] == [1, 2, 3]
    c = launch.commands()
    rec = c["record"]
    assert len(rec) == 9 and [x[x.index("--seed") + 1] for x in rec[:3]] == ["918", "106", "921"]
    assert all(x[x.index("--checkpoint") + 1] == paths["start_policy"] for x in rec)
    tr = c["train"]
    for k in range(3):                                         # within a pair: only the model and the run ID differ
        f, u = tr[2 * k], tr[2 * k + 1]
        diff = [i for i, (a, b) in enumerate(zip(f, u)) if a != b]
        assert [f[i] for i in diff] == [paths["h24_model"], str(5031 + 2 * k)]
        assert u[diff[0]] == str(launch.round_model(k + 1)) and f[f.index("--seed") + 1] == str(1001 + k)
    assert tr[0][tr[0].index("--start-data") + 1] == str(Path(paths["t16_start_data_json"]).parent)
    rt = c["retrain"]
    assert [x[x.index("--calibration") + 1] for x in rt] == [str(launch.rec(r) / "calibration.npz") for r in (1, 2, 3)]
    assert [x[x.index("--seed") + 1] for x in c["refit"]] == ["2", "3", "4"]
    held = launch.held_out()
    for pc in c["prepare"]:
        probes = [pc[i + 1] for i, x in enumerate(pc) if x == "--probe"]
        assert probes == held
    assert {paths["probe_913"], paths["calibration_914"], paths["round0"]} <= set(held)
    assert {str(launch.rec(r) / k) for r in (1, 2, 3) for k in ("probe.npz", "calibration.npz")} <= set(held)
    assert not any("batch.npz" in p for p in held)
    ev = c["eval"]
    assert len(ev) == 28 and {x[x.index("--seed") + 1] for x in ev} == {"50", "51"}
    assert len(c["match"]) == 3 and len(c["e3_before"]) == len(c["e3_after"]) == 12
    text = launch.plan_text()
    assert "design per_pair:" in text and "design shared:" in text and "(C) ppo_seeds = [1001, 1002, 1003]" in text
    b = launch.budget()
    assert b["per_pair"]["rounds"] == 3 and b["shared"]["rounds"] == 1 and b["per_pair"]["total_h"] > b["shared"]["total_h"]
    # shared design: one round, every U uses round 1; calibration 914: no calibration recordings
    init(root, paths, out="sh", settings=dict(design="shared", calibration="914"))
    sh = L.T19Launch(root / "sh", root=root)
    c = sh.commands()
    assert len(c["record"]) == 2 and len(c["refit"]) == 1 and {ln[4] for ln in sh.lanes()} == {1}
    assert c["retrain"][0][c["retrain"][0].index("--calibration") + 1] == paths["calibration_914"]
    assert {sh.models()[u] for *_, u, _ in sh.lanes()} == {str(sh.round_model(1))}


def trace(path, envs=4, steps=50, falls=3, outs=2, sha="start", seed=918, friction=0.3):
    term, tout = np.zeros((steps, envs), bool), np.zeros((steps, envs), bool)
    term[10:10 + falls, 0] = True
    tout[40:40 + outs, 1] = True
    term[40:40 + outs, 1] = True                               # a time-out is not a fall even if flagged terminated
    meta = dict(num_envs=envs, num_steps=steps, step_dt=0.02, checkpoint_sha256=sha, seed=seed,
                friction_shift=dict(factor=friction, verified=True), command_resampling_s=[10.0, 10.0])
    np.savez(path, terminated=term, time_out=tout, done=term | tout, metadata=np.array(json.dumps(meta)))
    return path


def test_collection_log(tmp_path):
    e1 = L.collection_entry(trace(tmp_path / "p.npz"), "probe", 1)
    e2 = L.collection_entry(trace(tmp_path / "b.npz", falls=5, steps=100), "batch", 1)
    assert (e1["falls"], e1["time_outs"], e1["resets"], e1["exposure_s"]) == (3, 2, 5, 4 * 50 * 0.02)
    assert "x0.3 friction (verified True)" in e1["protocol"] and e1["deployed_policy_sha256"] == "start"
    log = L.collection_log([e1, e2])
    assert log["per_kind"]["probe"]["falls"] == 3 and log["per_kind"]["batch"]["falls"] == 5
    assert e2["cumulative_env_steps"] == 200 + 400 and log["total_exposure_s"] == pytest.approx(12.0)
    np.savez(tmp_path / "bad.npz", terminated=np.zeros((3, 4), bool), time_out=np.zeros((3, 4), bool), done=np.zeros((3, 4), bool),
             metadata=np.array(json.dumps(dict(num_envs=4, num_steps=50, step_dt=0.02))))
    with pytest.raises(L.StageError, match="do not match"):
        L.collection_entry(tmp_path / "bad.npz", "probe", 1)


def test_leak_coverage():
    g = lambda p, n=0: dict(path=p, found_in_outputs=n)
    check = dict(groups=dict(a=g("/x/p1.npz"), b=g("/x/c1.npz"), c=g("/x/src.npz")))
    assert L.leak_coverage_problems(check, ["/x/p1.npz", "/x/c1.npz"]) == []
    assert L.leak_coverage_problems(check, ["/x/p1.npz", "/x/c2.npz"]) == ["/x/c2.npz not covered by the split check"]
    check["groups"]["b"]["found_in_outputs"] = 2
    assert "2 rows in the outputs" in L.leak_coverage_problems(check, ["/x/c1.npz"])[0]


def test_report_and_verdict_on_validated_cells(tmp_path, monkeypatch):
    root, paths = repo(tmp_path, monkeypatch)
    start_sha = t18.sha256(paths["start_policy"])
    init(root, paths, settings=dict(eval_envs=h.ENVS, eval_steps=h.STEPS))
    launch = L.T19Launch(root / "t19", root=root)
    h.finished(launch, start_sha, tags=("START",) + launch.arms())
    entries = []
    for r in launch.rounds():
        d = launch.data(r)
        d.mkdir(parents=True)
        (d / "manifest.json").write_text(json.dumps(dict(split_check_ok=True)))
        (d.parent / "reproduction.json").write_text(json.dumps(dict(ok=True)))
        launch.rec(r).mkdir(parents=True)
        entries += [L.collection_entry(trace(launch.rec(r) / f"{k}.npz", sha=start_sha), k, r) for k in L.KINDS]
    (launch.out / "record" / "collection_log.json").write_text(json.dumps(L.collection_log(entries)))
    (launch.out / "prepare" / "leak_coverage.json").write_text(json.dumps(dict(ok=True)))
    for _, seed, *_ in launch.lanes():
        (launch.out / "match" / f"pair_{seed}.log").write_text("MATCH: True\n")
    v = t18.verdicts(launch)
    assert v["pipeline"] == "PASS" and v["start_gate"] == "MET", v
    (launch.out / "report").mkdir()                          # run() creates it before the stage
    outs, note = launch.stage_report()
    rep = json.loads((launch.out / "report" / "report.json").read_text())
    assert note == "pipeline PASS; start gate MET" and len(rep["validated_cells"]) == 28 and len(rep["pairs"]) == 3
    assert rep["collection"]["per_kind"]["calibration"]["recordings"] == 3
    text = (launch.out / "report" / "report.txt").read_text()
    assert "r2 calibration: 3 falls" in text and "evaluation (validated cells)" in text
    sv = score.verdict(rep["policies"], rep["pairs"], json.loads((launch.out / "bar.json").read_text()))
    assert sv["outcome"] == "NEGATIVE"                       # synthetic cells: equal falls in F and U
    # a recording changed after the record stage: the report refuses
    p = launch.rec(2) / "batch.npz"
    trace(p, falls=9, sha=start_sha)
    with pytest.raises(L.StageError, match="recording changed"):
        launch.stage_report()


def test_calibration_without_falls_or_survivors_is_a_named_gate(tmp_path, monkeypatch):
    # trace(): env 0 falls at row 10 (one complete fall of 11 rows), env 1 times out at row 40 (one survivor)
    assert {k: v for k, v in L.calibration_counts(trace(tmp_path / "c.npz")).items() if k in ("falls", "surviving")} == \
        dict(falls=1, surviving=1)
    for name, kw in (("no_falls", dict(falls=0)), ("no_survivors", dict(outs=0))):
        c = L.calibration_counts(trace(tmp_path / f"{name}.npz", **kw))
        with pytest.raises(L.StageGate, match="CALIBRATION_DEGENERATE: round 2"):
            L.calibration_gate(c, 2)
    L.calibration_gate(L.calibration_counts(trace(tmp_path / "ok.npz")), 1)
    # in the launcher: the record stage stops with the named result once the recordings exist ...
    root, paths = repo(tmp_path, monkeypatch)
    start_sha = t18.sha256(paths["start_policy"])
    init(root, paths)
    launch = L.T19Launch(root / "t19", root=root)

    def recorder(stage, tag, cmd, **kw):
        out = Path(cmd[cmd.index("--out") + 1])
        trace(out, sha=start_sha, outs=0 if tag == "r2_calibration" else 2, seed=int(cmd[cmd.index("--seed") + 1]))
        log = launch.out / stage / f"{tag}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("[friction] verified in the simulator\n")
        return 0, log
    monkeypatch.setattr(launch, "call", recorder)
    with pytest.raises(L.StageGate, match="CALIBRATION_DEGENERATE: round 2 .* 0 complete surviving"):
        launch.stage_record()
    counts = json.loads((launch.out / "record" / "calibration_counts.json").read_text())
    assert counts["r1"]["surviving"] == 1 and counts["r2"]["surviving"] == 0
    # ... and the stop retraining refuses before option 1 runs (no crash, no silent pass)
    monkeypatch.setattr(launch, "call", lambda *a, **k: pytest.fail("option 1 ran on a degenerate calibration"))
    (launch.rec(1) / "calibration.npz").chmod(0o644)                # the record stage leaves recordings read-only
    trace(launch.rec(1) / "calibration.npz", falls=0, sha=start_sha)
    with pytest.raises(L.StageGate, match="CALIBRATION_DEGENERATE: round 1 .* 0 complete falls"):
        launch.stage_retrain()


def scored_launch(tmp_path, monkeypatch):
    """A launch with every stage done through the real report and verdict stages (the scorer run in-process)."""
    root, paths = repo(tmp_path, monkeypatch)
    start_sha = t18.sha256(paths["start_policy"])
    init(root, paths, settings=dict(eval_envs=h.ENVS, eval_steps=h.STEPS))
    launch = L.T19Launch(root / "t19", root=root)
    h.finished(launch, start_sha, tags=("START",) + launch.arms())
    entries = []
    for r in launch.rounds():
        d = launch.data(r)
        d.mkdir(parents=True)
        (d / "manifest.json").write_text(json.dumps(dict(split_check_ok=True)))
        (d.parent / "reproduction.json").write_text(json.dumps(dict(ok=True)))
        launch.rec(r).mkdir(parents=True)
        entries += [L.collection_entry(trace(launch.rec(r) / f"{k}.npz", sha=start_sha), k, r) for k in L.KINDS]
    (launch.out / "record" / "collection_log.json").write_text(json.dumps(L.collection_log(entries)))
    (launch.out / "prepare" / "leak_coverage.json").write_text(json.dumps(dict(ok=True)))
    for _, seed, *_ in launch.lanes():
        (launch.out / "match" / f"pair_{seed}.log").write_text("MATCH: True\n")

    def scorer(stage, tag, cmd, **kw):
        log = launch.out / stage / f"{tag}.log"
        log.write_text("scored\n")
        return score.main(cmd[2:]), log
    monkeypatch.setattr(launch, "call", scorer)
    return root, launch


def test_final_completion_needs_report_scorer_and_unchanged_evidence(tmp_path, monkeypatch):
    root, launch = scored_launch(tmp_path, monkeypatch)
    assert launch.run(stages={"report": launch.stage_report, "verdict": launch.stage_verdict}) == "complete"
    assert L.completion_problems(launch) == [] and json.loads((launch.out / "completion.json").read_text())["complete"]
    v = json.loads((launch.out / "verdict" / "verdict.json").read_text())
    assert v["report_sha256"] == t18.sha256(launch.out / "report" / "report.json")
    # the start-gate evidence changes after init: not complete
    ev = Path(launch.manifest["start_gate_evidence"]["dir"]) / "score_f1.0.json"
    keep = ev.read_bytes()
    ev.write_bytes(keep + b" ")
    assert any("start-gate evidence changed" in p for p in L.completion_problems(launch))
    ev.write_bytes(keep)
    # the scorer's text output missing, or the verdict scored on another report: not complete
    txt = launch.out / "verdict" / "verdict.txt"
    txt.unlink()
    assert any("verdict.txt" in p for p in L.completion_problems(launch))
    rp = launch.out / "report" / "report.json"
    rp.write_text(rp.read_text().replace("T19 replicated", "T19 edited"))
    assert any("not computed on this report" in p for p in L.completion_problems(launch))
    assert not json.loads((launch.out / "completion.json").read_text())["complete"]


def test_run_exit_codes(tmp_path, monkeypatch):
    root, launch = scored_launch(tmp_path, monkeypatch)
    out = str(launch.out)
    monkeypatch.chdir(root)
    for res, code in (("gate_failed:retrain", 3), ("stopped", 4), ("error:train", 1), ("complete", 1)):
        monkeypatch.setattr(L.T19Launch, "run", lambda self, until=None, retry=None, res=res: res)
        assert L.main(["run", out]) == code, res          # "complete" without report and verdict is not complete


OOM_LINE = "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 11.03 GiB. GPU 0 has 6.65 GiB free"


def ppo_launch(tmp_path, monkeypatch, die):
    """Every stage but train faked; e1_train faked: lane n (0-based, over all attempts) in die {n: (text, saved policy)}
    makes its run folder and dies, the others write a complete log and the final policy. The free-memory read is
    12 GiB once, then 24 GiB."""
    root, paths = repo(tmp_path, monkeypatch)
    init(root, paths, settings=dict(ppo_iterations=4))
    ran, waits, free = [], [], iter([12288])

    def runner(cmd, log, gpu):
        i, run, q = len(ran), cmd[cmd.index("paper_warm") + 1], cmd[cmd.index("--startup-share") + 1]
        ran.append(run)
        rel = f"logs/offline/go2_flat/2026-12-11_00-00-{i:02d}_{run}"
        (root / rel).mkdir(parents=True)
        text, saved = die.get(i, (None, True))
        if saved:
            (root / rel / "policy_4302.pt").write_bytes(f"{run} {i}".encode())
        its = "".join(f"Learning iteration {k}/4303\nMean episode startup_reset_fraction: {q}\n" for k in range(4299, 4303))
        Path(log).write_text(text or f"[go2] reward contract s2: 16 terms\n[d6] startup resets: share {q}\nwarm_start_resets= True\n"
                             f"{its}Training completed. Policy saved to {rel}.\n")
        return 1 if text else 0
    launch = L.T19Launch(root / "t19", root=root, runner=runner, gpu_free_mb=lambda: next(free, 24576), sleep=waits.append)
    stages = {n: (lambda: ([], "ok")) for n, _ in L.STAGES} | {"train": launch.stage_train}
    return root, launch, stages, ran, waits


def test_oom_is_named_and_the_retry_keeps_finished_lanes(tmp_path, monkeypatch):
    root, launch, stages, ran, waits = ppo_launch(tmp_path, monkeypatch, {2: (OOM_LINE, False)})
    runs = [str(launch.S("runs")[a]) for a in launch.arms()]
    assert launch.oom_stage() is None
    assert launch.run(stages=stages) == "error:train" and ran == runs[:3] and waits == [300]   # 12 GiB free is not enough
    note = launch.status("train")["note"]
    assert note.startswith("CUDA OUT OF MEMORY in train/F1002") and "11.03 GiB" in note and "20480 MiB" in note
    first = json.loads((launch.out / "train" / "F1001.json").read_text())
    assert launch.run(stages=stages).startswith("blocked:train") and launch.oom_stage() == "train"
    assert launch.run(stages=stages, retry=launch.oom_stage()) == "complete"
    assert ran == runs[:3] + runs[2:]                          # F1001 and U1001 are not trained again
    assert json.loads((launch.out / "train" / "F1001.json").read_text()) == first
    note = launch.status("train")["note"]
    assert "F1001 kept from an earlier attempt" in note and f"_{runs[2]}.partial" in note
    off = root / "logs" / "offline" / "go2_flat"
    assert len(list(off.glob(f"*_{runs[2]}.partial"))) == 1 and all(len(list(off.glob(f"*_{r}"))) == 1 for r in runs)
    assert all(t18.trained_policy(launch, a) for a in launch.arms()) and launch.oom_stage() is None


def test_a_saved_policy_stops_the_retry(tmp_path, monkeypatch):
    root, launch, stages, ran, _ = ppo_launch(tmp_path, monkeypatch, {1: (OOM_LINE, True)})
    assert launch.run(stages=stages) == "error:train" and launch.oom_stage() == "train"
    before = sorted((root / "logs" / "offline" / "go2_flat").rglob("*"))
    assert launch.run(stages=stages, retry="train") == "error:train" and len(ran) == 2
    assert "U1001: an unfinished earlier run saved a policy" in launch.status("train")["note"]
    assert sorted((root / "logs" / "offline" / "go2_flat").rglob("*")) == before
    assert launch.oom_stage() is None                          # a decision is needed: --retry oom does not repeat it


def test_retry_oom_leaves_other_errors_alone(tmp_path, monkeypatch):
    root, launch, stages, *_ = ppo_launch(tmp_path, monkeypatch, {0: ("Traceback: KeyError", False)})
    assert launch.run(stages=stages) == "error:train" and launch.oom_stage() is None
    monkeypatch.chdir(root)
    assert L.main(["run", str(launch.out), "--retry", "oom"]) == 1 and launch.status("train")["state"] == "error"
    seen = []
    monkeypatch.setattr(L.T19Launch, "oom_stage", lambda self: "train")
    monkeypatch.setattr(L.T19Launch, "run", lambda self, until=None, retry=None: seen.append(retry) or "error:train")
    assert L.main(["run", str(launch.out), "--retry", "oom"]) == 1 and seen == ["train"]


def test_every_dataset_command_waits_for_20_gib(tmp_path, monkeypatch):
    root, paths = repo(tmp_path, monkeypatch)
    init(root, paths)
    monkeypatch.setattr(t18, "INPUTS", L.INPUTS)                # without the registered hashes
    h.init(root, paths)
    for launch in (L.T19Launch(root / "t19", root=root), t18.T18Launch(root / "t18", root=root)):
        need = {}

        def call(stage, tag, cmd, gpu=False, need_mb=8192):
            need[stage] = need_mb
            raise L.StageError("stop here")
        monkeypatch.setattr(launch, "call", call)
        monkeypatch.setattr(L, "calibration_counts", lambda npz: dict(file=str(npz), falls=1, surviving=1))
        for s in ("record", "refit", "retrain", "train"):
            with pytest.raises(L.StageError, match="stop here"):
                getattr(launch, f"stage_{s}")()
        assert need == dict(record=8192, refit=20480, retrain=20480, train=20480)
