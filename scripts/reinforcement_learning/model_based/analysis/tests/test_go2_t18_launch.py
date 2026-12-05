"""T18 dry-run launcher: approval and settings guards (seeds 42-47 and used runs refused), stage order / resume / gate,
matched arms (train commands differ only in the world model and the run ID), the identical E3 suite before and after,
the T16 reproduction check, the two verdicts, and the descriptive report on validated cells. The last test (torch,
container only) chains the refit (horizon pilot from an H24-like checkpoint) into the option-1 stop retrain."""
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
import go2_t18_launch as L  # noqa: E402

GIT = ["git", "-c", "user.email=t@t", "-c", "user.name=t"]
ENVS, STEPS = 4, 2000
RECORD = "2026-12-09 09:30 T18 settings frozen"
GATE_RECORD = "2026-12-05 23:37 H24A passed both frictions"


def t16_data(d, n_sources=2, seed=0):
    """A fake T16 prepare/data folder (manifest, segments, startup.json, start bank, resets) and its recordings."""
    rng = np.random.default_rng(seed)
    (d / "segments").mkdir(parents=True)
    (d / "start_data").mkdir()
    rec = d.parent.parent / "record"
    rec.mkdir(parents=True, exist_ok=True)
    order, sources, outputs, lines, names = [], {}, {}, ["name,steps,rows,num_envs"], []
    for i in range(n_sources):
        tag = f"f030k{i + 1}"
        (rec / f"{tag}.npz").write_bytes(f"recording {tag}".encode())
        (d / tag).mkdir()
        (d / tag / "withheld.json").write_text(json.dumps([dict(env=0, first=i, last=i + 9)]))
        for j in range(2):
            name = f"{tag}_e{j}"
            np.savetxt(d / "segments" / f"{name}.csv", rng.normal(size=(5, 3)), delimiter=",")
            lines.append(f"{name},5,5,1")
            names.append(name)
        order.append(dict(tag=tag, sub=tag, source_index=i))
        sources[tag] = dict(path=str(rec / f"{tag}.npz"), sha256=L.sha256(rec / f"{tag}.npz"), checkpoint_sha256="x",
                            counts=dict(training=9, training_falls=1, withheld=1))
        outputs[f"{tag}_withheld_sha256"] = L.sha256(d / tag / "withheld.json")
    (d / "segments" / "manifest.csv").write_text("\n".join(lines) + "\n")
    (d / "startup.json").write_text(json.dumps(dict(segments=names[::2])))
    (d / "start_data" / "start_data.json").write_text("{}")
    (d / "reset_states.npz").write_bytes(b"resets")
    (rec / "p2.npz").write_bytes(b"probe 2")
    (d / "manifest.json").write_text(json.dumps(dict(
        source_order=order, sources=sources, outputs=outputs, segments=len(names), startup_reset_share=0.3905,
        probes=[dict(path=str(rec / "p2.npz"), sha256=L.sha256(rec / "p2.npz"))], split_check_ok=True)))
    return d


def pooled_copy(t16, new, start_sha="start"):
    """What the prepare stage should write: T16's files unchanged + the batch (o1) last."""
    import shutil
    shutil.copytree(t16, new)
    m = json.loads((new / "manifest.json").read_text())
    (new / "o1").mkdir()
    (new / "o1" / "withheld.json").write_text("[]")
    np.savetxt(new / "segments" / "o1_e0.csv", np.ones((5, 3)), delimiter=",")
    with (new / "segments" / "manifest.csv").open("a") as f:
        f.write("o1_e0,5,5,1\n")
    m["source_order"].append(dict(tag="o1", sub="o1", source_index=len(m["source_order"])))
    m["sources"]["o1"] = dict(path="batch", sha256="b", checkpoint_sha256=start_sha,
                              counts=dict(training=9, training_falls=1, withheld=1))
    m["outputs"]["o1_withheld_sha256"] = L.sha256(new / "o1" / "withheld.json")
    (new / "manifest.json").write_text(json.dumps(m))
    return new


def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    for rel in L.CODE:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(f"# {rel}\n")
    (root / ".gitignore").write_text("logs/\nt18*/\n")
    for c in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "base"]):
        subprocess.run((GIT if c[0] != "init" else ["git"]) + c, cwd=root, check=True)
    data = t16_data(root / "logs" / "p2" / "t16" / "prepare" / "data")
    paths = dict(t16_prepare_manifest=str(data / "manifest.json"), t16_reset_states=str(data / "reset_states.npz"),
                 t16_start_data_json=str(data / "start_data" / "start_data.json"))
    for name in L.INPUTS:
        if name not in paths:
            p = root / "logs" / "in" / f"{name}.bin"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(name.encode())
            paths[name] = str(p)
    rsl = tmp_path / "rsl_rl_rwm"
    (rsl / "rsl_rl").mkdir(parents=True)
    (rsl / "rsl_rl" / "__init__.py").write_text("\n")
    for c in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "rsl"]):
        subprocess.run((GIT if c[0] != "init" else ["git"]) + c, cwd=rsl, check=True)
    log = tmp_path / "decisions-log.ai.md"
    log.write_text("| Date | Decision | Why | Who | Source |\n|---|---|---|---|---|\n"
                   "| 2026-12-04 decision | **T16 launch approved** (Charbel, 00:33 Rome): x | x | Charbel | chat |\n"
                   "| 2026-12-09 decision | **T18 dry run approved** (Charbel, 09:30 Rome): settings frozen | x | Charbel | chat |\n")
    paths["_log"] = str(log)
    return root, paths


@pytest.fixture(autouse=True)
def no_prefixes(monkeypatch):
    monkeypatch.setattr(L, "INPUTS", {k: (v[0], None) for k, v in L.INPUTS.items()})
    monkeypatch.delenv("D8_PYTHONPATH", raising=False)


APPROVAL = lambda paths, date="2026-12-09", time="09:30": dict(log=paths["_log"], date=date, time=time)


def init(root, paths, approval="default", out="t18", settings=None, rule_record=RECORD, gate_record=GATE_RECORD):
    approval = APPROVAL(paths) if approval == "default" else approval
    return L.T18Launch.init(root / out, approval, paths, settings, rule_record, gate_record, root=root,
                            rsl_root=root.parent / "rsl_rl_rwm")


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


def test_approval_and_settings_guards(tmp_path):
    root, paths = repo(tmp_path)
    init(root, paths, approval=None, out="cpu")
    calls = []
    assert L.T18Launch(root / "cpu", root=root).run(stages=fake_stages(calls)) == "needs_approval:record"
    assert calls == ["import_check", "preflight"]
    with pytest.raises(L.StageError, match="T18 dry run approved"):          # a T16 row does not approve T18
        init(root, paths, approval=APPROVAL(paths, "2026-12-04", "00:33"), out="a")
    with pytest.raises(L.StageError, match="frozen T18 settings"):
        init(root, paths, out="b", rule_record="settings frozen")
    with pytest.raises(L.StageError, match="start-gate-record"):
        init(root, paths, out="c", gate_record="H24A passed")
    for bad, match in ((dict(eval_seeds=[46, 48]), "42-47"), (dict(eval_seeds=[48, 48]), "evaluation seeds"),
                       (dict(probe_seed=916), "recording seeds"), (dict(batch_seed=506), "recording seeds"),
                       (dict(eval_seeds=[105], batch_seed=105), "evaluation seeds"),
                       (dict(runs=dict(F18=5011, U18=5022)), "arm runs"), (dict(runs=dict(F18=5021, U18=5021)), "arm runs"),
                       (dict(start_bank="mixed"), "start bank"), (dict(eval_frictions=[1.0]), "target"),
                       (dict(ppo_gate=["Q9"]), "PPO gate")):
        with pytest.raises(L.StageError, match=match):
            init(root, paths, out="d", settings=bad)
    (root / "logs" / "offline" / "go2_flat" / "2026-12-10_00-00-00_5021").mkdir(parents=True)
    with pytest.raises(L.StageError, match="already used"):
        init(root, paths, out="e")
    assert not any((root / x).exists() for x in "abcde")


def test_stage_order_resume_retry_and_gate(tmp_path):
    root, paths = repo(tmp_path)
    init(root, paths)
    launch, calls = L.T18Launch(root / "t18", root=root), []
    assert launch.run(stages=fake_stages(calls, fail="refit")) == "error:refit"
    assert calls == ["import_check", "preflight", "record", "prepare", "e3_before", "refit"]
    calls.clear()
    assert launch.run(stages=fake_stages(calls)).startswith("blocked:refit") and calls == []
    (root / "t18" / "refit" / "refit.log").write_text("attempt 1\n")
    assert launch.run(stages=fake_stages(calls, gate="e3_after"), retry="refit") == "gate_failed:e3_after"
    assert calls == ["refit", "retrain", "e3_after"] and "train" not in calls
    assert (root / "t18" / "refit.attempt1" / "refit.log").read_text() == "attempt 1\n"
    log = (root / "t18" / "queue.log").read_text()
    assert "[t18 refit] error: refit broke" in log and "[t18 e3_after] gate_failed" in log
    v = L.verdicts(launch)
    assert v["pipeline"].startswith("FAIL at e3_after (gate_failed") and v["start_gate"] == "NOT MET"
    # the approval row is re-checked before each GPU stage
    init(root, paths, out="t18b")
    Path(paths["_log"]).write_text(Path(paths["_log"]).read_text().replace("T18 dry run approved", "T18 dry run held"))
    with pytest.raises(L.StageError, match="expected one row"):
        L.T18Launch(root / "t18b", root=root).run(stages=fake_stages([]))


def test_matched_arms_e3_suite_eval_cells_and_plan(tmp_path):
    root, paths = repo(tmp_path)
    init(root, paths)
    launch = L.T18Launch(root / "t18", root=root)
    c = launch.commands()
    f, u = c["train"]
    diff = [i for i, (a, b) in enumerate(zip(f, u)) if a != b]
    assert len(f) == len(u) and [f[i] for i in diff] == [paths["h24_model"], "5021"] and \
        [u[i] for i in diff] == [str(root / "t18" / "retrain" / "run" / "t18u_wm.pt"), "5022"]
    assert f[f.index("--init-policy-checkpoint") + 1] == paths["start_policy"]
    assert f[f.index("--start-data") + 1] == str(Path(paths["t16_start_data_json"]).parent)      # H24A recipe
    assert f[f.index("--startup-resets") + 1] == paths["t16_reset_states"] and launch._q() == 0.3905
    assert f[f.index("--max-iterations") + 1] == "300" and f[f.index("--seed") + 1] == "1000"
    # E3: the same commands before and after, apart from the model and the output folder
    b, a = (" ".join(map(" ".join, c[k])) for k in ("e3_before", "e3_after"))
    assert b.replace(paths["h24_model"], "WM").replace("e3_before", "E3") == \
        a.replace(str(root / "t18" / "retrain" / "run" / "t18u_wm.pt"), "WM").replace("e3_after", "E3")
    # prepare: T16's sources in order, then the batch; every probe, 913 and round 0 checked; no new normalizer
    p = c["prepare"][0]
    assert [p[i + 1].split(":")[0] for i, x in enumerate(p) if x == "--source"] == ["f030k1", "f030k2", "o1"]
    probes = [p[i + 1] for i, x in enumerate(p) if x == "--probe"]
    assert paths["probe_913"] in probes and paths["round0"] in probes and probes[-1].endswith("record/probe.npz")
    assert p[p.index("--normalizer") + 1] == "none"
    r = c["refit"][0]
    assert r[r.index("--init") + 1] == paths["h24_model"] and r[r.index("--forecast") + 1] == "24" and \
        r[r.index("--norm") + 1] == paths["t16_norm"]
    # eval: 3 policies x 2 frictions x seeds 48 + 49, never 42-47
    ev = c["eval"]
    assert len(ev) == 12 and {e[e.index("--seed") + 1] for e in ev} == {"48", "49"}
    assert {e[e.index("--friction-scale") + 1] for e in ev} == {"0.3", "1.0"}
    assert sum(e[e.index("--checkpoint") + 1] == paths["start_policy"] for e in ev) == 4
    text = launch.plan_text()
    assert "(C) eval_seeds = [48, 49]" in text and "[refit] GPU; estimate" in text and L.TOTAL in text
    # the pooled start bank switches both arms together
    init(root, paths, out="t18p", settings=dict(start_bank="pooled"))
    f2, u2 = L.T18Launch(root / "t18p", root=root).commands()["train"]
    assert f2[f2.index("--start-data") + 1] == u2[u2.index("--start-data") + 1] == str(root / "t18p" / "prepare" / "data" / "start_data")


def test_t16_reproduction_check(tmp_path):
    t16 = t16_data(tmp_path / "t16" / "prepare" / "data")
    assert L.reproduction_problems(t16, pooled_copy(t16, tmp_path / "ok")) == []
    bad = pooled_copy(t16, tmp_path / "seg")
    np.savetxt(bad / "segments" / "f030k1_e0.csv", np.zeros((5, 3)), delimiter=",")
    assert "T16 segments differ" in L.reproduction_problems(t16, bad)[0]
    bad = pooled_copy(t16, tmp_path / "held")
    m = json.loads((bad / "manifest.json").read_text())
    m["outputs"]["f030k2_withheld_sha256"] = "changed"
    m["source_order"][:2] = m["source_order"][1::-1]
    (bad / "manifest.json").write_text(json.dumps(m))
    probs = L.reproduction_problems(t16, bad)
    assert "source order differs from T16's" in probs and "f030k2: withheld episodes differ from T16's" in probs
    bad = pooled_copy(t16, tmp_path / "startup")
    (bad / "startup.json").write_text(json.dumps(dict(segments=["o1_e0"])))
    assert L.reproduction_problems(t16, bad) == ["T16's startup segments are not the first entries of the pooled startup.json"]


def finished(launch, start_sha):
    """Every stage done with the files the verdicts read, and 12 valid evaluation cells."""
    from test_go2_d8_score import write_cell
    o = launch.out
    pooled_copy(launch.t16_data(), o / "prepare" / "data", start_sha)
    (o / "prepare" / "reproduction.json").write_text(json.dumps(dict(ok=True)))
    (o / "match").mkdir(parents=True)
    (o / "match" / "match.log").write_text("MATCH: True\n")
    (o / "e3_after").mkdir()
    (o / "e3_after" / "compare.json").write_text(json.dumps(dict(before_after={"probe_913.Q1": [True, True]})))
    (o / "train").mkdir()
    ck = dict(START=launch.inp("start_policy"))
    for a in L.ARMS:
        ck[a] = o / "train" / f"{a}.pt"
        ck[a].write_bytes(f"policy {a}".encode())
        (o / "train" / f"{a}.json").write_text(json.dumps(dict(policy_sha256=L.sha256(ck[a]), wall_s=2000.0,
                                                               realized_startup_share=0.39)))
    for f in launch.S("eval_frictions"):
        for tag in L.EVAL_TAGS:
            for s in launch.S("eval_seeds"):
                cell = launch.cell(tag, f, s)
                write_cell(cell, envs=ENVS, steps=STEPS, n_falls=3, seed=s, friction=f, seed_data=s + len(tag))
                summ = json.loads((cell / "episodes_summary.json").read_text())
                summ["checkpoint"] = str(ck["U18" if (tag, f, s) == finished.swap else tag])
                if f == 1.0:
                    summ["friction_shift"] = None
                (cell / "episodes_summary.json").write_text(json.dumps(summ))
                (cell / "eval.log").write_text("[eval_ep] wrote\n" if f == 1.0 else "[friction] verified in the simulator\n")
    (o / "eval" / "cells.json").write_text(json.dumps(dict(wall_s={"f030/F18_cmd10_s48": 600.0})))
    for n, _ in L.STAGES:
        if n != "report":
            launch._write_status(n, dict(stage=n, state="done", wall_s=1.0, outputs={}, note=""))


finished.swap = None                                       # (tag, friction, seed) of a cell that evaluated U18 instead


def test_verdicts_and_report(tmp_path, monkeypatch):
    root, paths = repo(tmp_path)
    start_sha = L.sha256(paths["start_policy"])
    monkeypatch.setattr(L, "QUALIFIED_STARTS", {start_sha[:12]: "fake start passed both frictions"})
    init(root, paths, settings=dict(eval_envs=ENVS, eval_steps=STEPS))
    launch = L.T18Launch(root / "t18", root=root)
    assert L.verdicts(launch)["pipeline"].startswith("FAIL at import_check (not run")
    finished(launch, start_sha)
    v = L.verdicts(launch)
    assert v["pipeline"] == "PASS" and v["start_gate"] == "MET" and all(v["checks"].values())
    (root / "t18" / "report").mkdir()                          # run() creates it before the stage
    outs, note = launch.stage_report()
    rep = json.loads((root / "t18" / "report" / "report.json").read_text())
    assert note == "pipeline PASS; start gate MET" and len(rep["policies"]) == 6
    assert rep["policies"]["U18@0.3"]["falls"] == 6 and "START@1" in rep["policies"]
    assert "PIPELINE: PASS" in (root / "t18" / "report" / "report.txt").read_text()
    # a broken leak record fails the pipeline even if every stage says done
    (root / "t18" / "prepare" / "reproduction.json").write_text(json.dumps(dict(ok=False)))
    assert L.verdicts(launch)["pipeline"] == "FAIL (t16_reproduced)"
    # no start-gate record, or a start that is not qualified: NOT MET (the pipeline can still pass)
    init(root, paths, out="t18n", gate_record=None)
    assert "no dated start-gate record" in L.verdicts(L.T18Launch(root / "t18n", root=root))["start_gate_detail"]
    monkeypatch.setattr(L, "QUALIFIED_STARTS", {"c9602925006d": "H24A"})
    assert L.verdicts(launch)["start_gate"] == "NOT MET"
    # a cell that evaluated the wrong policy stops the report
    init(root, paths, out="t18w", settings=dict(eval_envs=ENVS, eval_steps=STEPS))
    wrong = L.T18Launch(root / "t18w", root=root)
    monkeypatch.setattr(finished, "swap", ("F18", 1.0, 49))
    finished(wrong, start_sha)
    with pytest.raises(L.StageError, match="F18 cells at x1 evaluated another policy"):
        wrong.stage_report()


def test_refit_checkpoint_feeds_the_stop_retrain(tmp_path):
    """Container only (torch, rsl_rl): the refit stage's script on an H24-like checkpoint writes the record the launcher
    checks, keeps the stop branch, and its output loads in the option-1 stop retrain."""
    pytest.importorskip("rsl_rl.modules")
    torch = pytest.importorskip("torch")
    import go2_round0_prepare as prep
    import go2_stop_retrain as st
    import go2_t16_horizon_pilot as hp
    from test_go2_g0 import fake_go2_wm, round0_trace, save
    r0 = save(tmp_path / "r0.npz", round0_trace(seed=0))
    prep.prepare(r0, tmp_path / "m", frac=0.1, seed=101)
    seg, norm = tmp_path / "m" / "segments", tmp_path / "m" / "go2_norm.npz"
    names = [ln.split(",")[0] for ln in (seg / "manifest.csv").read_text().splitlines()[1:] if ln]
    (tmp_path / "startup.json").write_text(json.dumps({"segments": names}))
    with np.load(norm) as z:
        stats = {k: z[k] for k in z.files}
    h24 = fake_go2_wm(tmp_path / "h24.pt", stats)
    out = tmp_path / "refit" / "wm.pt"
    sys.argv = ["x", "--data", str(seg), "--startup-segments", str(tmp_path / "startup.json"), "--norm", str(norm),
                "--init", str(h24), "--output", str(out), "--forecast", "24", "--iterations", "2", "--num-mini-batches", "2",
                "--mini-batch-size", "8", "--lr", "1e-4", "--seed", "2", "--device", "cpu", "--log-interval", "1"]
    hp.main()
    p = json.loads(Path(str(out) + ".pilot.json").read_text())
    want = dict(init_sha256=L.sha256(h24), norm_sha256=L.sha256(norm), forecast=24, iterations=2, lr=1e-4, seed=2)
    assert {k: p[k] for k in want} == want                                   # the keys stage_refit compares
    ref = torch.load(h24, map_location="cpu", weights_only=False)["system_dynamics_state_dict"]
    assert p["aux_sha256"] == hp.aux_digest(ref)
    cal = round0_trace(seed=9)
    meta = json.loads(str(cal["metadata"]))
    meta["friction_shift"] = {"factor": 0.3, "verified": True}
    cal["metadata"] = np.array(json.dumps(meta))
    rec = st.run(out, norm, seg, save(tmp_path / "cal.npz", cal), tmp_path / "retrain", steps=5, weights=(1.0, 100.0),
                 model_name="t18u_wm.pt")
    assert len(rec["candidates"]) == 2
