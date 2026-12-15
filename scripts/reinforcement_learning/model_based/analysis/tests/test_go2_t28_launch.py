"""T28 launcher: fresh seeds and runs (everything #16-T25 registered is refused), the x0.30 friction and 320,000 fresh
transitions per arm enforced, three arms per block from H24A with the restored optimizer (F vs S and F vs M differ only in
the world model), recordings refused at a wrong friction or from another policy, the split stage refusing held-out
overlap, unequal fresh-data counts refused before any prepare, the shared source's identical splits, the optimizer and
Adam steps after every lane, resume over the T28 stage list, and the report + scorer (INCOMPLETE on a missing cell)."""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

MB = Path(__file__).resolve().parents[2]
for p in (str(MB), str(MB / "analysis"), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)
import go2_t19_launch as t19  # noqa: E402
import go2_t28_launch as L  # noqa: E402
import go2_t28_score as score  # noqa: E402
import go2_t28_split as split  # noqa: E402
import test_go2_t18_launch as h  # noqa: E402
import test_go2_t19_launch as h19  # noqa: E402
from test_go2_t28_split import recording  # noqa: E402

RECORD = "2026-12-16 10:00 T28 settings and bar frozen"
SMALL = dict(envs_record=8, batch_steps=300, nominal_steps=300, probe_steps=300, calibration_steps=300, split_envs=4)


@pytest.fixture(autouse=True)
def no_prefixes(monkeypatch):
    monkeypatch.setattr(L, "INPUTS", {k: (v[0], None) for k, v in L.INPUTS.items()})
    monkeypatch.setattr(t19, "INPUTS", {k: (v[0], None) for k, v in t19.INPUTS.items()})
    monkeypatch.delenv("D8_PYTHONPATH", raising=False)


def repo(tmp_path, monkeypatch, valid_held_out=False):
    root, paths = h19.repo(tmp_path, monkeypatch)
    for rel in set(L.CODE) - set(t19.CODE):
        (root / rel).write_text(f"# {rel}\n")
    h19.subprocess.run(h.GIT + ["add", "-A"], cwd=root, check=True)
    h19.subprocess.run(h.GIT + ["commit", "-qm", "t28"], cwd=root, check=True)
    for k in L.EXTRA_HELD:
        p = root / "logs" / "in" / f"{k}.npz"
        p.write_bytes(k.encode())
        paths[k] = str(p)
    if valid_held_out:                                         # the split tool reads every held-out recording
        held = [paths[k] for k in ("probe_913", "calibration_914", "round0", *L.EXTRA_HELD)] + \
               [x["path"] for x in json.loads(Path(paths["t16_prepare_manifest"]).read_text())["probes"]]
        for i, p in enumerate(held):
            recording(Path(p).with_suffix(".tmp.npz"), seed=100 + i)
            os.replace(Path(p).with_suffix(".tmp.npz"), p)
    log = Path(paths["_log"])
    log.write_text(log.read_text() + "| 2026-12-16 decision | **T28 launch approved** (Charbel, 10:00 Rome): x | x | Charbel | chat |\n")
    return root, paths


def init(root, paths, out="t28", settings=None, approval="default"):
    approval = dict(log=paths["_log"], date="2026-12-16", time="10:00") if approval == "default" else approval
    return L.T28Launch.init(root / out, approval, paths, settings, RECORD, h19.GATE, root=root, rsl_root=root.parent / "rsl_rl_rwm")


def test_guards(tmp_path, monkeypatch):
    root, paths = repo(tmp_path, monkeypatch)
    for bad, match in ((dict(friction=0.5), "friction"), (dict(eval_frictions=[0.3]), "friction"),
                       (dict(ppo_seeds=[6001, 8002, 8003]), "PPO seeds"), (dict(ppo_seeds=[2999, 8002, 8003]), "PPO seeds"),
                       (dict(ppo_seeds=[8001, 8002]), "PPO seeds"), (dict(probe_seeds=[931, 962, 963]), "recording seeds"),
                       (dict(batch_seeds=[111, 142, 143]), "recording seeds"), (dict(nominal_seeds=[953, 145, 146]), "recording seeds"),
                       (dict(calibration_seeds=[951, 965, 966]), "recording seeds"), (dict(nominal_seeds=[141, 145, 146]), "recording seeds"),
                       (dict(refit_seeds=[5, 56, 57]), "refit seeds"), (dict(refit_seeds=[11, 56, 57]), "refit seeds"),
                       (dict(refit_seeds=[21, 56, 57]), "refit seeds"), (dict(refit_seeds=[55, 55, 57]), "refit seeds"), (dict(eval_seeds=[70, 81]), "evaluation seeds"),
                       (dict(eval_seeds=[51, 81]), "evaluation seeds"), (dict(eval_seeds=[62, 81]), "evaluation seeds"),
                       (dict(eval_seeds=[80, 961]), "evaluation seeds"), (dict(run_base=5407), "reuse"), (dict(run_base=5297), "reuse"),
                       (dict(nominal_steps=4000), "320000"), (dict(split_envs=30), "320000"), (dict(batch_steps=4000), "320000"),
                       (dict(ppo_iterations=200), "300 PPO"), (dict(design="shared"), "per_pair"),
                       (dict(bar=dict(score.BAR, joint=dict(score.BAR["joint"], vs_start="UNCLEAR"))), "bar")):
        with pytest.raises(L.StageError, match=match):
            init(root, paths, out="bad", settings=bad)
    assert not (root / "bad").exists()


def test_a_mismatched_checkpoint_is_refused_at_init(tmp_path, monkeypatch):
    root, paths = repo(tmp_path, monkeypatch)
    base = dict(L.INPUTS)
    for name, prefix in (("start_policy", "c9602925006d"), ("h24_model", "7393a4f2b1d6")):
        monkeypatch.setattr(L, "INPUTS", dict(base, **{name: (base[name][0], prefix)}))
        with pytest.raises(L.StageError, match=f"input {name}: sha256 .* does not start with {prefix}"):
            init(root, paths, out="bad")


def test_blocks_runs_and_commands(tmp_path, monkeypatch):
    root, paths = repo(tmp_path, monkeypatch)
    init(root, paths)
    lc = L.T28Launch(root / "t28", root=root)
    runs = lc.manifest["settings"]["runs"]
    assert runs == {f"{a}{s}": 5801 + 3 * i + j for i, s in enumerate((8001, 8002, 8003)) for j, a in enumerate("FSM")}
    assert lc.rounds() == ["1S", "1M", "2S", "2M", "3S", "3M"] and lc.arms()[:3] == ("F8001", "S8001", "M8001")
    c = lc.commands()
    rec = [(x[x.index("--seed") + 1], x[x.index("--friction-scale") + 1], Path(x[x.index("--out") + 1]).name) for x in c["record"]]
    assert rec[:4] == [("961", "0.3", "probe.npz"), ("141", "0.3", "batch.npz"), ("144", "1.0", "nominal.npz"),
                       ("964", "0.3", "calibration.npz")] and len(rec) == 12 and rec[-1][0] == "966"
    assert [x[x.index("--seed") + 1] for x in c["refit"]] == ["55", "55", "56", "56", "57", "57"]   # paired within a block
    src = lambda x: [v for k, v in zip(x, x[1:]) if k == "--source"][-2:]
    s1, m1 = src(c["prepare"][0]), src(c["prepare"][1])
    assert s1[0] == m1[0] == f"o1:o1:{lc.split_dir(1) / 'shared.npz'}"
    assert s1[1].endswith("r1/shift_rest.npz") and m1[1].endswith("r1/nominal_half.npz")
    probes = [v for k, v in zip(c["prepare"][0], c["prepare"][0][1:]) if k == "--probe"]
    held = [v for k, v in zip(c["split"][0], c["split"][0][1:]) if k == "--held-out"]
    assert probes == held == lc.held_out() and all(paths[k] in held for k in L.EXTRA_HELD)
    assert str(lc.rec(3) / "calibration.npz") in held and str(lc.rec(2) / "probe.npz") in held
    assert all(str(lc.rec(b) / f) not in held for b in (1, 2, 3) for f in ("batch.npz", "nominal.npz"))
    e3 = " ".join(c["e3_before"][2])
    assert f"o1_withheld={lc.split_dir(1) / 'shared.npz'}:{lc.data('1S') / 'o1' / 'withheld.json'}" in e3 and "batch.npz" not in e3
    tr = c["train"]
    for k in range(3):
        f, s, m = tr[3 * k: 3 * k + 3]
        assert all("--init-policy-optimizer" in x for x in (f, s, m))
        for u, r in ((s, f"{k + 1}S"), (m, f"{k + 1}M")):
            d = [i for i, (a, b) in enumerate(zip(f, u)) if a != b]
            assert [f[i] for i in d] == [paths["h24_model"], str(5801 + 3 * k)] and u[d[0]] == str(lc.round_model(r))
        assert f[f.index("--seed") + 1] == m[m.index("--seed") + 1] == str(8001 + k)
    assert [x[x.index("--u8") + 1] for x in c["match"]] == [f"{{{a}{s}_run_args}}" for s in (8001, 8002, 8003) for a in "SM"]
    assert len(c["eval"]) == 40 and "go2_t28_score.py" in " ".join(c["verdict"][0])
    assert [n for n, _ in lc.STAGES][2:6] == ["record", "split", "prepare", "e3_before"] and ("draws", "cpu") in lc.STAGES
    g = lc.budget()["per_pair"]
    assert g["counts"] == dict(record=12, refit=6, retrain=6, train=9, eval=40)
    assert (round(g["low_h"], 2), round(g["total_h"], 2)) == (12.28, 16.1)
    text = lc.plan_text()
    assert "blocks: seed 8001: F 5801 / S 5802 / M 5803" in text and "split rule: block b" in text and "12.3-16.1 h" in text


def write_trace(path, sha, seed, friction, envs=4, steps=50):
    h19.trace(path, envs=envs, steps=steps, sha=sha, seed=seed, friction=friction)
    if friction is None:
        with np.load(path) as z:
            d = {k: z[k] for k in z.files}
        m = json.loads(str(d["metadata"]))
        m["friction_shift"] = None
        d["metadata"] = np.array(json.dumps(m))
        np.savez(path, **d)


@pytest.mark.parametrize("bad, match", [(None, None), ("r1_nominal:friction", "nominal recording has friction x0.3"),
                                        ("r2_batch:log", "friction read-back"), ("r1_probe:policy", "recorded policy"),
                                        ("r3_calibration:seed", "expected 4 x 50 seed 966")])
def test_record_refuses_a_wrong_friction_or_another_policy(tmp_path, monkeypatch, bad, match):
    monkeypatch.setattr(L, "FRESH_PER_ARM", 200)
    root, paths = repo(tmp_path, monkeypatch)
    sha = L.sha256(paths["start_policy"])
    init(root, paths, settings=dict(envs_record=4, batch_steps=50, nominal_steps=50, probe_steps=50, calibration_steps=50, split_envs=2))
    lc = L.T28Launch(root / "t28", root=root)
    tag, what = (bad or ":").split(":")

    def recorder(stage, t, cmd, **kw):
        nominal = cmd[cmd.index("--friction-scale") + 1] == "1.0"
        f = None if nominal else 0.3
        write_trace(Path(cmd[cmd.index("--out") + 1]), "other" if (t, what) == (tag, "policy") else sha,
                    int(cmd[cmd.index("--seed") + 1]) + ((t, what) == (tag, "seed")), 0.3 if (t, what) == (tag, "friction") else f)
        log = lc.out / stage / f"{t}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("" if nominal or (t, what) == (tag, "log") else "[friction] verified in the simulator\n")
        return 0, log
    monkeypatch.setattr(lc, "call", recorder)
    if bad is None:
        outs, note = lc.stage_record()
        e = json.loads((lc.out / "record" / "collection_log.json").read_text())["entries"]
        assert len(e) == 12 and [x["friction"] for x in e[:4]] == [0.3, 0.3, None, 0.3] and "nominal: " in note
        return
    with pytest.raises(L.StageError, match=match):
        lc.stage_record()


def split_launch(tmp_path, monkeypatch, leak=None):
    """Record stage faked (valid recordings in record/r<b>), the split stage run with the real tool in-process."""
    monkeypatch.setattr(L, "FRESH_PER_ARM", 2400)
    root, paths = repo(tmp_path, monkeypatch, valid_held_out=True)
    sha = L.sha256(paths["start_policy"])
    if leak == "t24":                                           # a T24 trace holding env streams of block 2's nominal batch
        recording(tmp_path / "n.npz", seed=2002, friction=1.0, sha=sha)
        with np.load(tmp_path / "n.npz") as z:
            tr = {k: (z[k][:, [1, 2]] if k != "metadata" else z[k]) for k in z.files}
        m = json.loads(str(tr["metadata"]))
        m.update(num_envs=2, verified_terminal_rows=int(tr["done"].sum()))
        tr["metadata"] = np.array(json.dumps(m))
        np.savez(paths["t24_nominal_ur6001"], **tr)
    init(root, paths, settings=SMALL)
    lc = L.T28Launch(root / "t28", root=root)
    entries = []
    for b in (1, 2, 3):
        lc.rec(b).mkdir(parents=True)
        for i, (k, f) in enumerate((("probe", 0.3), ("batch", 0.3), ("nominal", 1.0), ("calibration", 0.3))):
            p = recording(lc.rec(b) / f"{k}.npz", seed=1000 * b + i, friction=f, sha=sha)
            entries.append(t19.collection_entry(p, k, b))
        if leak == "calibration" and b == 3:
            shutil.copyfile(lc.rec(3) / "batch.npz", lc.rec(3) / "calibration.npz")
    (lc.out / "record" / "collection_log.json").write_text(json.dumps(t19.collection_log(entries)))

    def runner(cmd, log, gpu):
        assert not gpu and cmd[1].endswith("go2_t28_split.py")
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = split.main(cmd[2:])
        Path(log).write_text(buf.getvalue())
        return code
    lc = L.T28Launch(root / "t28", root=root, runner=runner)
    return lc


def test_split_stage_and_unequal_fresh_counts(tmp_path, monkeypatch):
    lc = split_launch(tmp_path, monkeypatch)
    outs, note = lc.stage_split()
    pv = json.loads((lc.split_dir(2) / "provenance.json").read_text())
    assert pv["env_ids"] == split.select(2, 8, 4) and pv["audit"]["ok"] and len(pv["audit"]["held_out"]) == len(lc.held_out())
    assert "provenance and overlap audit ok" in note
    # unequal fresh data between arms: refused before any prepare runs
    p = lc.split_dir(2) / "nominal_half.npz"
    p.chmod(0o644)
    recording(p.with_suffix(".x.npz"), seed=5, friction=1.0, envs=6)
    os.replace(p.with_suffix(".x.npz"), p)
    monkeypatch.setattr(lc, "call", lambda *a, **k: pytest.fail("prepare ran"))
    with pytest.raises(L.StageError, match="fresh recorded transitions per arm must all be 2400.*'2M': 3000"):
        lc.stage_prepare()


@pytest.mark.parametrize("leak, match", [("t24", "block 2: the split refused"), ("calibration", "block 3: the split refused")])
def test_split_stage_refuses_held_out_data_in_a_pool(tmp_path, monkeypatch, leak, match):
    lc = split_launch(tmp_path, monkeypatch, leak=leak)
    with pytest.raises(L.StageError, match=match):
        lc.stage_split()
    assert "T28 SPLIT REFUSED" in (lc.out / "split" / f"r{2 if leak == 't24' else 3}.log").read_text()


def test_resume_skips_done_stages_and_rechecks_inputs(tmp_path, monkeypatch):
    root, paths = repo(tmp_path, monkeypatch)
    init(root, paths)
    lc, calls = L.T28Launch(root / "t28", root=root), []

    def stages(fail=None):
        def make(n):
            def f():
                calls.append(n)
                if n == fail:
                    raise L.StageError(f"{n} broke")
                (lc.out / n / "out.txt").write_text(n)
                return [lc.out / n / "out.txt"], "ok"
            return f
        return {n: make(n) for n, _ in L.STAGES if n not in ("eval", "report", "verdict")}
    assert lc.run(stages=stages(fail="draws")) == "error:draws"
    assert calls == ["import_check", "preflight", "record", "split", "prepare", "e3_before", "refit", "draws"]
    calls.clear()
    assert lc.run(stages=stages(), retry="draws") == "complete" and calls == ["draws", "retrain", "e3_after", "train", "match"]
    calls.clear()
    assert lc.run(stages=stages()) == "complete" and calls == []                    # every done stage skipped
    (lc.out / "split" / "out.txt").write_text("changed")
    with pytest.raises(L.StageError, match="split: recorded outputs changed"):
        lc.run(stages=stages())
    (lc.out / "split" / "out.txt").write_text("split")
    lc._write_status("match", dict(stage="match", state="error", note="x"))
    Path(paths["t24_nominal_ur6003"]).write_bytes(b"changed")                       # inputs are re-hashed before a stage
    with pytest.raises(L.StageError, match="input t24_nominal_ur6003 changed"):
        lc.run(stages=stages(), retry="match")


def ppo(tmp_path, monkeypatch, bad=None, start=(4298, 6000, 2.562891e-4)):
    """T23's PPO harness with every T28 lane restored: e1_train faked (log with the optimizer line, policies at 3 and 300
    updates as JSON stand-ins read by the patched adam_steps). bad = {arm: what to break}."""
    root, paths = repo(tmp_path, monkeypatch)
    sp = paths["start_policy"]
    Path(sp).write_text(json.dumps(dict(iter=start[0], step=start[1], lr=start[2])))
    h.evidence(tmp_path, L.sha256(sp), monkeypatch)
    init(root, paths)
    monkeypatch.setattr(L, "adam_steps", lambda p: (lambda d: (d["iter"], {d["step"]}, d["lr"]))(json.loads(Path(p).read_text())))

    def runner(cmd, log, gpu):
        run, q = cmd[cmd.index("paper_warm") + 1], cmd[cmd.index("--startup-share") + 1]
        arm = next(a for a, r in lc.S("runs").items() if str(r) == run)
        rel = f"logs/offline/go2_flat/2026-12-16_00-00-00_{run}"
        (root / rel).mkdir(parents=True)
        base = 0 if (bad or {}).get(arm) == "new" else 6000
        for k in (3, 300):
            (root / rel / f"policy_{4297 + k}.pt").write_text(json.dumps(dict(iter=4297 + k, step=base + 20 * k + ((bad or {}).get(arm) == "steps"), lr=1e-4)))
        line = f"[t22] optimizer continued from {Path(sp).resolve()}: learning rate 2.562891e-04, Adam steps [6000]\n"
        its = "".join(f"Learning iteration {k}/4598\nMean episode startup_reset_fraction: {q}\n" for k in range(4298, 4598))
        Path(log).write_text(("" if (bad or {}).get(arm) == "new" else line) +
                             f"[go2] initial policy x sha256 y; {'new' if (bad or {}).get(arm) == 'new' else 'saved'} optimizer\n"
                             f"[go2] reward contract s2: 16 terms\n[d6] startup resets: share {q}\nwarm_start_resets= True\n"
                             f"{its}Training completed. Policy saved to {rel}.\n")
        return 0
    lc = L.T28Launch(root / "t28", root=root, runner=runner, gpu_free_mb=lambda: 49152, sleep=lambda s: None)
    return lc, {n: (lambda: ([], "ok")) for n, _ in L.STAGES} | {"train": lc.stage_train}


def test_train_checks_the_restored_optimizer_of_every_lane(tmp_path, monkeypatch):
    lc, stages = ppo(tmp_path, monkeypatch)
    assert lc.run(stages=stages) == "complete", lc.status("train")
    assert all(json.loads((lc.out / "train" / f"{a}.json").read_text())["optimizer"] == "restored" for a in lc.arms())
    assert "restored optimizer and Adam steps checked at 3 and 300 updates" in lc.status("train")["note"]


@pytest.mark.parametrize("bad, start, text", [({"S8002": "new"}, None, "S8002: the log does not show the restored"),
                                              ({"M8003": "steps"}, None, "M8003: policy_4300.pt has iteration 4300 and Adam steps [6061], expected 6060"),
                                              ({}, (4298, 5999, 2.562891e-4), "Adam steps [5999]"),
                                              ({}, (4298, 6000, 1e-4), "lr 1.000000e-04")])
def test_a_wrong_optimizer_state_stops_the_stage(tmp_path, monkeypatch, bad, start, text):
    lc, stages = ppo(tmp_path, monkeypatch, bad=bad, start=start or (4298, 6000, 2.562891e-4))
    assert lc.run(stages=stages) == "error:train"
    assert text in lc.status("train")["note"], lc.status("train")["note"]
    if start:
        assert not (lc.out / "train" / "F8001.log").exists()                        # refused before any lane trained


def finished(lc, start_sha):
    """Every stage done with the files the report reads; valid cells for exactly the T28 cells."""
    from test_go2_d8_score import write_cell
    o, root = lc.out, lc.root
    for d in ("match", "e3_after", "train", "eval", "draws", "retrain", "prepare", "record", "report"):
        (o / d).mkdir(exist_ok=True)
    (o / "e3_after" / "compare.json").write_text(json.dumps(dict(before_after={"probe_913.Q1": [True, True]})))
    for _, _, _, U, _ in lc.lanes():
        (o / "match" / f"pair_{U}.log").write_text("MATCH: True\n")
    ck = dict(START=Path(lc.inp("start_policy")))
    for a in lc.arms():
        rel = f"logs/offline/go2_flat/2026-12-16_00-00-00_{lc.S('runs')[a]}"
        (root / rel).mkdir(parents=True)
        ck[a] = root / rel / "policy_4597.pt"
        ck[a].write_bytes(f"final {a}".encode())
        (o / "train" / f"{a}.log").write_text(f"Learning iteration 4596/4598\nLearning iteration 4597/4598\nTraining completed. Policy saved to {rel}.\n")
        (o / "train" / f"{a}.json").write_text(json.dumps(dict(policy=str(ck[a]), policy_sha256=L.sha256(ck[a]), optimizer="restored",
                                                               wall_s=1500.0, realized_startup_share=0.39)))
    for t, path in ck.items():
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
    for b in lc.blocks():
        r = b["round"]
        lc.rec(r).mkdir(parents=True)
        entries += [t19.collection_entry(h19.trace(lc.rec(r) / f"{k}.npz", sha=start_sha), k, r) for k in L.KINDS]
        lc.split_dir(r).mkdir(parents=True)
        for k in ("shared", "shift_rest", "nominal_half"):
            h19.trace(lc.split_dir(r) / f"{k}.npz", envs=32, steps=5000, sha=start_sha)
        (lc.split_dir(r) / "provenance.json").write_text(json.dumps(dict(audit=dict(ok=True))))
    (o / "record" / "collection_log.json").write_text(json.dumps(t19.collection_log(entries)))
    for r in lc.rounds():
        d = lc.data(r)
        d.mkdir(parents=True)
        src = dict(path="x", sha256="y", checkpoint_sha256=start_sha, counts=dict(training=9))
        (d / "manifest.json").write_text(json.dumps(dict(split_check_ok=True, sources=dict(o1=src, o2=src), startup_reset_share=0.4)))
        (d.parent / "reproduction.json").write_text(json.dumps(dict(ok=True)))
    for f in ("leak_coverage.json", "shared_split.json"):
        (o / "prepare" / f).write_text(json.dumps(dict(ok=True)))
    (o / "draws" / "summary.json").write_text(json.dumps(dict(ok=True, fits={})))
    (o / "retrain" / "stop_settings.json").write_text(json.dumps(dict(chosen_w={"r1S": 10})))
    for n, _ in lc.STAGES:
        if n not in ("report", "verdict", "eval"):
            lc._write_status(n, dict(stage=n, state="done", wall_s=1.0, outputs={}, note=""))
    h.record_eval(lc)


def test_report_scorer_and_incomplete(tmp_path, monkeypatch):
    root, paths = repo(tmp_path, monkeypatch)
    init(root, paths, settings=dict(eval_envs=h.ENVS, eval_steps=h.STEPS))
    lc = L.T28Launch(root / "t28", root=root)
    finished(lc, L.sha256(paths["start_policy"]))
    outs, note = lc.stage_report()
    rep = json.loads((lc.out / "report" / "report.json").read_text())
    assert note == "pipeline PASS; start gate MET" and len(rep["validated_cells"]) == 40 and len(rep["blocks"]) == 3
    assert rep["admitted"]["r2M"]["fresh_transitions"] == 320_000 and set(rep["policies"]) >= {"M8003@1", "S8001@0.3", "START@0.3"}
    bar = json.loads((lc.out / "bar.json").read_text())
    v = score.verdict(rep["policies"], rep["blocks"], bar)
    assert v["outcome"] == "MIXED TRADE-OFF" and any("Mixed vs Frozen at x0.30 NOT IMPROVED" in x for x in v["reasons"])   # equal falls
    del rep["policies"]["S8002@1"]
    assert score.verdict(rep["policies"], rep["blocks"], bar)["outcome"] == "INCOMPLETE"
    # an extra cell, or a policy changed after training: refused
    (lc.out / "eval" / "f030" / "X_cmd10_s80").mkdir()
    with pytest.raises(L.StageError, match="unexpected"):
        lc.stage_report()
    (lc.out / "eval" / "f030" / "X_cmd10_s80").rmdir()
    Path(json.loads((lc.out / "train" / "M8002.json").read_text())["policy"]).write_bytes(b"changed")
    with pytest.raises(L.StageError, match="M8002: train record"):
        lc.stage_report()


def test_completion_refuses_an_incomplete_verdict(tmp_path, monkeypatch):
    root, paths = repo(tmp_path, monkeypatch)
    init(root, paths)
    lc = L.T28Launch(root / "t28", root=root)
    monkeypatch.setattr(L, "T19_COMPLETION", lambda launch: [])
    for d in ("report", "verdict"):
        (lc.out / d).mkdir()
    (lc.out / "report" / "report.json").write_text(json.dumps(dict(validated_cells=[0] * 40)))
    (lc.out / "verdict" / "verdict.json").write_text(json.dumps(dict(outcome="INCOMPLETE")))
    assert L.completion_problems(lc) == ["outcome INCOMPLETE is not a T28 readout"]
    (lc.out / "verdict" / "verdict.json").write_text(json.dumps(dict(outcome="REPAIR SUPPORTED")))
    assert L.completion_problems(lc) == [] and json.loads((lc.out / "completion.json").read_text())["complete"]


def test_main_uses_the_t28_launcher_and_restores_t19(tmp_path, monkeypatch, capsys):
    root, paths = repo(tmp_path, monkeypatch)
    monkeypatch.chdir(root)
    assert L.main(["init", "t28", "--approval-log", "none", *[x for k, v in paths.items() if k != "_log" for x in (f"--{k.replace('_', '-')}", v)],
                   "--start-gate-record", h19.GATE, "--rsl-root", str(root.parent / "rsl_rl_rwm")]) == 0
    m = json.loads((root / "t28" / "launch_manifest.json").read_text())
    assert m["protocol"].startswith("T28") and m["settings"]["ppo_seeds"] == [8001, 8002, 8003] and m["settings"]["nominal_seeds"] == [144, 145, 146]
    assert json.loads((root / "t28" / "bar.json").read_text()) == score.BAR and set(L.EXTRA_HELD) <= set(m["inputs"])
    assert L.main(["plan", "t28"]) == 0 and "blocks: seed 8001: F 5801 / S 5802 / M 5803" in capsys.readouterr().out
    assert t19.T19Launch.__name__ == "T19Launch" and t19.SETTINGS["ppo_seeds"] == [1001, 1002, 1003] and "t24_nominal_ur6001" not in t19.INPUTS


def test_preflight_runs_the_t28_test_list(tmp_path, monkeypatch):
    root, paths = repo(tmp_path, monkeypatch)
    init(root, paths)
    pf = L.T28Launch(root / "t28", root=root).commands()["preflight"][0]
    assert pf[-len(L.TESTS):] == L.TESTS and all(t in " ".join(pf) for t in ("test_go2_t28_launch.py", "test_go2_t23_launch.py"))


def test_prepare_and_refit_post_checks(tmp_path, monkeypatch):
    """After T19's prepare: o1 must be byte-identical (training and withheld files) in both refits of a block, o1 / o2 the
    arm's fresh files from the start policy. After T19's refit: identical fit compute, uniform draw, paired seed."""
    lc = split_launch(tmp_path, monkeypatch)
    lc.stage_split()
    sha = lc.manifest["inputs"]["start_policy"]["sha256"]
    for r in lc.rounds():
        d = lc.data(r)
        (d / "o1" / "segments").mkdir(parents=True)
        (d / "o1" / "segments" / "o1_env000_r00000.csv").write_text("1,2\n")
        (d / "o1" / "withheld.json").write_text("[]")
        src = {t: dict(path=str(p), sha256=L.sha256(p), checkpoint_sha256=sha) for t, p in zip(("o1", "o2"), lc.fresh(r))}
        (d / "manifest.json").write_text(json.dumps(dict(sources=src, outputs=dict(o1_withheld_sha256=L.sha256(d / "o1" / "withheld.json")))))
    monkeypatch.setattr(t19.T19Launch, "stage_prepare", lambda self: ([], "t19 prepare ok"))
    outs, note = lc.stage_prepare()
    assert "shared source identical in both refits of 3 blocks" in note
    assert json.loads((lc.out / "prepare" / "shared_split.json").read_text())["blocks"]["r2"]["ok"]
    (lc.data("2M") / "o1" / "segments" / "o1_env000_r00000.csv").write_text("1,3\n")
    with pytest.raises(L.StageError, match="block 2: the shared source's training / withheld files differ"):
        lc.stage_prepare()
    # refit records
    monkeypatch.setattr(t19.T19Launch, "stage_refit", lambda self: ([], "t19 refit ok"))
    keys = dict(eligible_forecast=24, startup_forecast=8, num_mini_batches=20, mini_batch_size=2048, max_grad_norm=1.0,
                script_sha256="s", event_weight=None, init_sha256="h24", norm_sha256="n", forecast=24, iterations=300, lr=1e-4)
    for r in lc.rounds():
        (lc.out / "refit" / f"r{r}").mkdir(parents=True)
        (lc.out / "refit" / f"r{r}" / "wm.pt.pilot.json").write_text(json.dumps(dict(keys, seed=20 + L.blk(r))))
    assert "fit compute identical" in lc.stage_refit()[1]
    (lc.out / "refit" / "r3M" / "wm.pt.pilot.json").write_text(json.dumps(dict(keys, seed=23, event_weight=24.0)))
    with pytest.raises(L.StageError, match="fit compute or use a weighted draw"):
        lc.stage_refit()
    (lc.out / "refit" / "r3M" / "wm.pt.pilot.json").write_text(json.dumps(dict(keys, seed=24)))
    with pytest.raises(L.StageError, match="block 3: the two refits use different seeds"):
        lc.stage_refit()
