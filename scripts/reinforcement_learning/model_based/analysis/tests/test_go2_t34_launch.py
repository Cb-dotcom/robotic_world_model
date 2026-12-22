"""T34 launcher: the dry-run plan's counts, run IDs, rule sha256 and GPU estimate (T34 alone); settings guards (archived
refit seeds only, fresh PPO and evaluation seeds, free run IDs, the pinned rule); every command equal to T28's except the
named data, model, calibration, seed and run tokens; the checkpoint inventory (each C model and fresh recording bound by
sha256 to its archived launch's recorded outputs, the shared inputs byte-identical to what each launch recorded, every
substitute refused, the digest pinned at init with the approval); the old-data separation of arm B (refit, draws,
recalibration and gate read old data only, by path and by sha256; a fresh or sham calibration refused before anything
runs; option1.json must name 914); the prepare stage; e3_after's gate; match (A vs B, C vs B differ only in the model
and the run identity); report and completion; GPU stages refused without a T34 approval row."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

MB = Path(__file__).resolve().parents[2]
for p in (str(MB), str(MB / "analysis"), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)
import go2_multistage_prepare as mp  # noqa: E402
import go2_t19_launch as t19  # noqa: E402
import go2_t28_launch as t28  # noqa: E402
import go2_t34_launch as L  # noqa: E402
import go2_t34_pool as pool  # noqa: E402
import test_go2_t18_launch as h  # noqa: E402
import test_go2_t19_launch as h19  # noqa: E402
from test_go2_t34_pool import save  # noqa: E402

RECORD = "2026-12-20 10:00 T34 settings and bar frozen"
N = 6


@pytest.fixture(autouse=True)
def no_prefixes(monkeypatch):
    for m in (L, t28, t19):
        monkeypatch.setattr(m, "INPUTS", {k: (v[0], None) for k, v in m.INPUTS.items()})
    monkeypatch.delenv("D8_PYTHONPATH", raising=False)


# ---------------------------------------------------------------- the pure plan
def test_dry_run_plan_counts_and_budget(tmp_path, capsys):
    P = L.plan(None, tmp_path / "p")
    assert len(P["blocks"]) == N and [b["seed"] for b in P["blocks"]] == list(range(9401, 9407))
    lanes = [x for b in P["blocks"] for x in b["lanes"]]
    assert len(lanes) == 18 and sorted(x["run"] for x in lanes) == list(range(6501, 6519))
    assert [x["arm"] for x in P["blocks"][0]["lanes"]] == ["A", "B", "C"] and {x["ppo_seed"] for x in P["blocks"][2]["lanes"]} == {9403}
    assert [b["refit"]["seed"] for b in P["blocks"]] == [55, 56, 57, 311, 312, 313]
    assert P["cells"] == 76 == len(P["start_cells"]) + sum(len(x["cells"]) for x in lanes)
    assert sum(len(b["fresh_checked_absent"]) for b in P["blocks"]) == 24
    g = P["budget"]
    assert set(g) == {"alone"} and g["alone"]["counts"] == dict(record=0, refit=6, retrain=6, lane=18, cell=76)
    assert P["rule_sha256"] == L.score.rule_sha256() == P["settings"]["rule_sha256"]
    assert g["alone"]["low_h"] == pytest.approx((6 * 866 + 6 * 72 + 18 * 286 + 76 * 111) / 3600)
    assert g["alone"]["high_h"] == pytest.approx((6 * 1260 + 6 * 88 + 18 * 495 + 76 * 200) / 3600)
    assert "standalone, 6 blocks 1x, rule v3" in P["protocol"]
    for variant in (dict(blocks=L.SETTINGS["blocks"][:3], ppo_seeds=[9401, 9402, 9403]),                   # withdrawn 22 Dec
                    dict(blocks=L.SETTINGS["blocks"][:3], ppo_seeds=[9401, 9402, 9403], eval_seeds=[94, 95, 96, 97])):
        with pytest.raises(L.StageError, match="exactly the six archived Mixed blocks"):
            L.plan(variant, tmp_path / "q")
    assert L.main(["dry-run", "--out", str(tmp_path / "d")]) == 0
    assert json.loads((tmp_path / "d" / "plan.json").read_text())["cells"] == 76 and "GPU alone" in capsys.readouterr().out
    assert L.main(["dry-run", "--out", str(tmp_path / "d")]) == 2                        # never overwrites a plan


@pytest.mark.parametrize("bad, match", [
    (dict(blocks=[dict(b, refit_seed=58) if b["block"] == 1 else b for b in L.SETTINGS["blocks"]]), "paired Mixed refit"),
    (dict(blocks=L.SETTINGS["blocks"][:2], ppo_seeds=[9401, 9402]), "blocks"),
    (dict(blocks=L.SETTINGS["blocks"][:3] + [dict(block=7, source="x", refit_seed=1)], ppo_seeds=[9401, 9402, 9403, 9404]), "blocks"),
    (dict(ppo_seeds=[9101, 9402, 9403, 9404, 9405, 9406]), "PPO seeds"),          # T32 round 1
    (dict(ppo_seeds=[8001, 9402, 9403, 9404, 9405, 9406]), "PPO seeds"),          # T28
    (dict(ppo_seeds=[9401] * 6), "PPO seeds"), (dict(ppo_seeds=[9401, 9402]), "PPO seeds"),
    (dict(eval_seeds=[90, 91]), "evaluation seeds"), (dict(eval_seeds=[80, 95]), "evaluation seeds"),
    (dict(eval_seeds=[94]), "evaluation seeds"), (dict(eval_seeds=[3051, 95]), "evaluation seeds"),   # a T32 trace seed
    (dict(run_base=6201), "reuse"), (dict(run_base=6401), "reuse"), (dict(run_base=6410), "reuse"),
    (dict(eval_seeds=[92, 93]), "evaluation seeds"), (dict(ppo_seeds=[2901, 9402, 9403, 9404, 9405, 9406]), "PPO seeds"), (dict(run_base=5801), "reuse"), (dict(ppo_iterations=200), "300 PPO"),
    (dict(eval_frictions=[0.3]), "friction"), (dict(rule_sha256="0" * 64), "rule sha256"),
    (dict(ppo_seeds=[9411, 9412, 9413, 9414, 9415, 9416]), "planned blocks"), (dict(ppo_seeds=[9402, 9401, 9403, 9404, 9405, 9406]), "planned blocks"),
    (dict(blocks=L.SETTINGS["blocks"][::-1]), "exactly the six"),
    (dict(inventory_sha256="abc"), "inventory_sha256")])
def test_guards(tmp_path, bad, match):
    with pytest.raises(L.StageError, match=match):
        L.plan(bad, tmp_path)


# ---------------------------------------------------------------- a fake repository with six archived Mixed launches
APPROVAL_ROW = "| 2026-12-20 decision | **T34 launch approved** (Charbel, 10:00 Rome): x | x | Charbel | chat |\n"


def archived(root, paths):
    """Six archived launches as T28 / T32 r1 leave them (manifest with inputs, status with recorded outputs, refit record,
    option1.json, recordings + collection log, completion; T32's protocol folder complete). Returns the block table."""
    blocks, rel = [], lambda f, x: str(Path(x).relative_to(f))
    t16 = Path(paths["t16_prepare_manifest"]).parents[2]                 # the T16 launch: its prepare outputs recorded
    norm = t16 / L.T16_FILES["t16_norm"]
    if not norm.exists():
        norm.write_bytes(Path(paths["t16_norm"]).read_bytes())
    paths["t16_norm"] = str(norm)
    (t16 / "status").mkdir(exist_ok=True)
    (t16 / "status" / "prepare.json").write_text(json.dumps(dict(state="done", outputs={
        rel_: L.sha256(t16 / rel_) for rel_ in L.T16_FILES.values()})))
    for b in L.C_BLOCKS:
        k, r = b["block"], b["round"]
        f = root / "logs" / "arch" / ("t28" if k <= 3 else "t32/r1")
        run = f / "retrain" / f"r{r}M" / "run"
        run.mkdir(parents=True, exist_ok=True)
        (run / "t19u_wm.pt").write_bytes(f"mixed model {k}".encode())
        (run / "option1.json").write_text(json.dumps(dict(chosen_w=10.0)))
        pilot = f / "refit" / f"r{r}M" / "wm.pt.pilot.json"
        pilot.parent.mkdir(parents=True, exist_ok=True)
        pilot.write_text(json.dumps(dict(fit(paths), seed=b["refit_seed"], draws_sha256=f"draws{k}")))
        (f / "record" / f"r{r}").mkdir(parents=True, exist_ok=True)
        recs = {kind: save(f / "record" / f"r{r}" / f"{kind}.npz", 200 + 10 * k + i) for i, kind in enumerate(L.KINDS)}
        (f / "status").mkdir(exist_ok=True)
        for stage, files in (("record", list(recs.values())), ("refit", [pilot]), ("retrain", [run / "t19u_wm.pt", run / "option1.json"]),
                             ("e3_after", [])):
            st = f / "status" / f"{stage}.json"
            old = json.loads(st.read_text())["outputs"] if st.is_file() else {}
            st.write_text(json.dumps(dict(state="done", outputs=dict(old, **{rel(f, x): L.sha256(x) for x in files}))))
        (f / "completion.json").write_text(json.dumps(dict(complete=True, problems=[])))
        log = f / "record" / "collection_log.json"
        ent = json.loads(log.read_text())["entries"] if log.is_file() else []
        log.write_text(json.dumps(dict(entries=ent + [dict(file=str(x), sha256=L.sha256(x)) for x in recs.values()])))
        paths.update({f"c{k}_model": str(run / "t19u_wm.pt"), f"c{k}_pilot": str(pilot)}, **{f"c{k}_{kind}": str(x) for kind, x in recs.items()})
        blocks.append(dict(b, launch=str(f), top=str(f.parent) if k > 3 else None))
    for f, seeds in ((root / "logs" / "arch" / "t28", [55, 56, 57]), (root / "logs" / "arch" / "t32" / "r1", [311, 312, 313])):
        (f / "launch_manifest.json").write_text(json.dumps(dict(
            inputs={n: dict(path=paths[n], sha256=L.sha256(paths[n])) for n in L.SHARED}, settings=dict(refit_seeds=seeds))))
    (root / "logs" / "arch" / "t32" / "completion.json").write_text(json.dumps(dict(complete=True, problems=[])))
    return blocks


def fit(paths):
    return dict(eligible_forecast=24, startup_forecast=8, num_mini_batches=20, mini_batch_size=2048, max_grad_norm=1.0,
                script_sha256="fitter", event_weight=None, init_sha256=L.sha256(paths["h24_model"]),
                norm_sha256=L.sha256(paths["t16_norm"]), forecast=24, iterations=300, lr=1e-4)


def real_t16(root, paths):
    """A real (synthetic-trace) T16 prepare folder, so the pool builder and the reproduction check run for real."""
    (root / "logs" / "t16rec").mkdir(parents=True, exist_ok=True)
    src = [(t, t, save(root / "logs" / "t16rec" / f"{t}.npz", i)) for i, t in enumerate(("n1", "f1"))]
    probe = save(root / "logs" / "t16rec" / "p.npz", 77)
    d = root / "logs" / "t16real" / "prepare" / "data"
    mp.prepare_multistage(src, d, probes=[probe])
    paths.update(t16_prepare_manifest=str(d / "manifest.json"), t16_reset_states=str(d / "reset_states.npz"),
                 t16_start_data_json=str(d / "start_data" / "start_data.json"))
    for k in ("probe_913", "calibration_914", "round0", *t28.EXTRA_HELD):     # held-out recordings the split check reads
        save(Path(paths[k]), 300 + len(k))


def repo(tmp_path, monkeypatch, real=False):
    """test_go2_t28_launch.repo (not imported: its split fixtures need rsl_rl) plus T32 / T34's files; the six archived
    launches registered in place of the workstation's (C_BLOCKS) and the T28 verifier record accepted."""
    root, paths = h19.repo(tmp_path, monkeypatch)
    for rel in set(L.CODE) - set(t19.CODE):
        (root / rel).write_text(f"# {rel}\n")
    for k in t28.EXTRA_HELD:
        p = root / "logs" / "in" / f"{k}.npz"
        p.write_bytes(k.encode())
        paths[k] = str(p)
    h19.subprocess.run(h.GIT + ["add", "-A"], cwd=root, check=True)
    h19.subprocess.run(h.GIT + ["commit", "-qm", "t34"], cwd=root, check=True)
    if real:
        real_t16(root, paths)
    monkeypatch.setattr(L, "C_BLOCKS", archived(root, paths))
    monkeypatch.setattr(L, "t28_bound", lambda blocks, **kw: ([], dict(run=str(root / "logs" / "arch" / "t28"))))
    Path(paths["_log"]).write_text(Path(paths["_log"]).read_text() + APPROVAL_ROW)
    return root, paths


def init(root, paths, cls=L.T34Launch, out="logs/t34", approval=None, settings=None):
    cls.init(root / out, approval, paths, settings, RECORD, h19.GATE, root=root, rsl_root=root.parent / "rsl_rl_rwm")
    return cls(root / out, root=root)


def diff(a, b):
    assert len(a) == len(b), (a, b)
    return {a[i - 1]: (x, y) for i, (x, y) in enumerate(zip(a, b)) if x != y}


def in_process(lc, monkeypatch, run):
    """lc.call runs the stage's command with run(stage, tag, cmd) in-process (returns an exit code) and logs it."""
    def call(stage, tag, cmd, gpu=False, need_mb=0):
        log = lc.out / stage / f"{tag}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        code = run(stage, tag, cmd, log)
        if not log.is_file():
            log.write_text(f"exit {code}\n")
        return code, log
    monkeypatch.setattr(lc, "call", call)


def test_commands_are_t28s_except_the_named_tokens(tmp_path, monkeypatch):
    root, paths = repo(tmp_path, monkeypatch)
    lc, l28 = init(root, paths), init(root, paths, t28.T28Launch, "logs/t28x")
    c, c28 = lc.commands(), l28.commands()
    P = L.plan(None, tmp_path / "plan")
    n = P["budget"]["alone"]["counts"]
    assert (len(c["refit"]), len(c["retrain"]), len(c["train"]), len(c["eval"])) == (n["refit"], n["retrain"], n["lane"], n["cell"])
    assert len(c["match"]) == 2 * N and len(c["e3_after"]) == 3 * N and len(c["draws"]) == N and "record" not in c
    assert sorted(lc.S("runs").values()) == sorted(P["runs"].values())
    # refit: T28's 1M command with B's pool and output only (same seed 55, init, norm, fit compute)
    d = diff(c28["refit"][1], c["refit"][0])
    assert set(d) == {"--data", "--startup-segments", "--output"} and d["--data"][1] == str(lc.data() / "segments")
    assert [x[x.index("--seed") + 1] for x in c["refit"]] == ["55", "56", "57", "311", "312", "313"]
    # stop recalibration: the historical 914 and B's own segments
    d = diff(c28["retrain"][1], c["retrain"][0])
    assert set(d) == {"--wm", "--segments", "--calibration", "--out"} and d["--calibration"][1] == paths["calibration_914"]
    assert {x[x.index("--calibration") + 1] for x in c["retrain"]} == {paths["calibration_914"]}
    # PPO: A, B, C of a block differ only in the model and the run ID; C vs T28's M8001 also in the PPO seed
    for k in range(N):
        a, b, cc = c["train"][3 * k: 3 * k + 3]
        assert set(diff(a, b)) == set(diff(a, cc)) == {"--wm-checkpoint", "paper_warm"}
        assert a[a.index("--wm-checkpoint") + 1] == paths["h24_model"] and cc[cc.index("--wm-checkpoint") + 1] == paths[f"c{k + 1}_model"]
        assert b[b.index("--wm-checkpoint") + 1] == str(lc.round_model(f"{k + 1}B")) and "--init-policy-optimizer" in a
    assert set(diff(c28["train"][2], c["train"][2])) == {"--wm-checkpoint", "paper_warm", "--seed"}
    assert set(diff(c28["eval"][0], c["eval"][0])) == {"--seed", "--out_csv"}
    # leakage: a fresh recording appears only as a --fresh argument of the pool audit
    fresh = {paths[f"c{b['block']}_{k}"] for b in L.C_BLOCKS for k in L.KINDS}
    pre = c["prepare"][0]
    assert {v for k, v in zip(pre, pre[1:]) if k == "--fresh"} == fresh and "--source" not in pre
    assert not fresh & {v for k, v in zip(pre, pre[1:]) if k == "--held-out"}
    assert not any(x in fresh for s, cmds in c.items() if s != "prepare" for cmd in cmds for x in cmd)
    e3 = " ".join(c["e3_after"][1])
    assert "o1_withheld" not in e3 and "start_new" not in e3 and "qnew" not in " ".join(sum(c["e3_after"], []))
    plan = lc.plan_text()
    assert "NOT allowed" in plan and "GPU alone" in plan


# ---------------------------------------------------------------- checkpoint provenance
def test_inventory_binds_every_start_and_its_digest_is_pinned_at_init(tmp_path, monkeypatch):
    root, paths = repo(tmp_path, monkeypatch)
    q, recs, digest = L.inventory(paths)
    assert q == [] and len(recs) == N and len(digest) == 64
    assert [r["refit_seed"] for r in recs] == [55, 56, 57, 311, 312, 313] and all(r["chosen_w"] == 10.0 for r in recs)
    assert recs[3]["fresh"]["calibration"] == L.sha256(paths["c4_calibration"])
    assert L.inventory(paths)[2] == digest                                               # deterministic
    assert L.main(["validate", "--out", str(tmp_path / "inv"), *[x for k, v in paths.items() if k in L.INPUTS
                                                                for x in (f"--{k.replace('_', '-')}", v)]]) == 0
    assert json.loads((tmp_path / "inv" / "inventory.json").read_text())["digest"] == digest
    appr = dict(log=paths["_log"], date="2026-12-20", time="10:00")
    for pin in (None, "f" * 64):                                                          # a GPU launch needs the digest now
        with pytest.raises(L.StageError, match="checkpoint inventory"):
            init(root, paths, out=f"logs/bad{pin is None}", approval=appr, settings=dict(inventory_sha256=pin))
    lc = init(root, paths, out="logs/gpu", approval=appr, settings=dict(inventory_sha256=digest))
    assert lc.manifest["gpu_allowed"] and lc.S("inventory_sha256") == digest


@pytest.mark.parametrize("edit, match", [
    ("seed", "block 5 (T32 round 1 block 2 (PPO 9102)): refit record seed = 999"),
    ("model_bytes", "block 2 (T28 block 2 (PPO 8002)): retrain/r2M/run/t19u_wm.pt"),
    ("substitute", "block 1 (T28 block 1 (PPO 8001)): input c1_model / c1_pilot are not the bytes"),
    ("unlogged", "block 6 (T32 round 1 block 3 (PPO 9103)): input c6_calibration is not record/r3/calibration.npz"),
    ("incomplete", "t32/completion.json does not record a complete launch"),
    ("gate", "block 3 (T28 block 3 (PPO 8003)): stage e3_after is gate_failed"),
    ("shared", "input calibration_914"), ("h24", "input h24_model"), ("no_w", "no stop weight chosen"), ("missing", "FileNotFoundError"),
    ("t16_norm", "input t16_norm"), ("t16_status", "is not the recorded prepare output prepare/data/reset_states.npz")])
def test_inventory_refuses_every_unbound_or_substituted_file(tmp_path, monkeypatch, edit, match):
    root, paths = repo(tmp_path, monkeypatch)
    arch = root / "logs" / "arch"
    if edit == "seed":
        Path(paths["c5_pilot"]).write_text(json.dumps(dict(fit(paths), seed=999, draws_sha256="draws5")))
    elif edit == "model_bytes":
        Path(paths["c2_model"]).write_bytes(b"another model")                      # the input still points there
    elif edit == "substitute":
        other = root / "logs" / "copy.pt"
        other.write_bytes(b"a substitute")
        paths["c1_model"] = str(other)
    elif edit == "unlogged":
        x = Path(paths["c6_calibration"])
        save(x, 999)                                                                # rewritten after the record stage
    elif edit == "incomplete":
        (arch / "t32" / "completion.json").write_text(json.dumps(dict(complete=False, problems=["r2 not run"])))
    elif edit == "gate":
        (arch / "t28" / "status" / "e3_after.json").write_text(json.dumps(dict(state="gate_failed", outputs={})))
    elif edit == "shared":
        save(Path(paths["calibration_914"]), 4242)                                  # not the 914 the launches recorded
    elif edit == "h24":                                                           # H24: bytes T28 / T32 did not record
        Path(paths["h24_model"]).write_bytes(b"another H24")
    elif edit == "no_w":
        (arch / "t28" / "retrain" / "r1M" / "run" / "option1.json").write_text(json.dumps(dict(chosen_w=None)))
        st = arch / "t28" / "status" / "retrain.json"
        s = json.loads(st.read_text())
        s["outputs"]["retrain/r1M/run/option1.json"] = L.sha256(arch / "t28" / "retrain" / "r1M" / "run" / "option1.json")
        st.write_text(json.dumps(s))
    elif edit == "t16_norm":                                                       # a normalizer copy, not T16's file
        other = root / "logs" / "norm_copy.npz"
        other.write_bytes(Path(paths["t16_norm"]).read_bytes())
        paths["t16_norm"] = str(other)
    elif edit == "t16_status":
        st = Path(paths["t16_prepare_manifest"]).parents[2] / "status" / "prepare.json"
        x = json.loads(st.read_text())
        x["outputs"]["prepare/data/reset_states.npz"] = "0" * 64
        st.write_text(json.dumps(x))
    elif edit == "missing":
        (arch / "t32" / "r1" / "refit" / "r1M" / "wm.pt.pilot.json").unlink()
    q, _, digest = L.inventory(paths)
    assert digest is None and any(match in x for x in q), q
    assert L.main(["validate", *[x for k, v in paths.items() if k in L.INPUTS for x in (f"--{k.replace('_', '-')}", v)]]) == 2


# ---------------------------------------------------------------- old-data separation (arm B)
def test_b_reads_old_data_only_and_a_fresh_or_sham_calibration_is_refused(tmp_path, monkeypatch):
    root, paths = repo(tmp_path, monkeypatch)
    lc = init(root, paths)
    assert lc.old_data_problems() == []
    files, dirs = lc.old_data_allowed()
    c = lc.commands()
    reads = {x for st in L.B_STAGES for cmd in c[st] for t in cmd[2:] for x in t.split("=", 1)[-1].split(":") if "/" in x}
    assert {L.os.path.abspath(paths[k]) for k in ("calibration_914", "h24_model", "t16_norm", "probe_913")} <= {L.os.path.abspath(x) for x in reads}
    assert not reads & {paths[f"c{b['block']}_{k}"] for b in L.C_BLOCKS for k in L.KINDS}
    # 1. B recalibrated on a block's fresh calibration (path): refused before the stage runs anything
    monkeypatch.setattr(lc, "calibration", lambda r: Path(paths["c1_calibration"]))
    p = lc.old_data_problems()
    assert p and all("retrain" in x and "fresh data or inside an archived Mixed launch" in x for x in p)
    monkeypatch.setattr(lc, "call", lambda *a, **k: pytest.fail("a command ran"))
    with pytest.raises(L.StageError, match="arm B would read data other than old data"):
        lc.stage_retrain()
    # 2. the same fresh calibration copied under another name and registered as "914": caught by sha256
    copy = root / "logs" / "in" / "not914.npz"
    copy.write_bytes(Path(paths["c2_calibration"]).read_bytes())
    lc2 = init(root, dict(paths, calibration_914=str(copy)), out="logs/t34b")
    assert any("has the bytes of a fresh recording" in x for x in lc2.old_data_problems())
    # 3. the sham refit: B's stop layers trained on C's segments (inside an archived Mixed launch)
    lc3 = init(root, paths, out="logs/t34c")
    real = lc3.commands
    sham = root / "logs" / "arch" / "t28" / "prepare" / "r1M" / "data" / "segments"

    def commands():
        x = real()
        x["retrain"][0][x["retrain"][0].index("--segments") + 1] = str(sham)
        return x
    monkeypatch.setattr(lc3, "commands", commands)
    assert lc3.old_data_problems() == [f"retrain: {sham} is fresh data or inside an archived Mixed launch"]
    # 4. any other file is named
    monkeypatch.setattr(lc3, "commands", lambda: dict(real(), e3_after=[["py", "s.py", "--probe", "/elsewhere/x.npz"]]))
    assert lc3.old_data_problems() == ["e3_after: /elsewhere/x.npz is not an old-data input of arm B"]


def test_recalibration_must_name_914_and_bs_own_refit(tmp_path, monkeypatch):
    root, paths = repo(tmp_path, monkeypatch)
    lc = init(root, paths)
    for b in lc.blocks():
        r = b["round"]
        (lc.out / "refit" / f"r{r}").mkdir(parents=True)
        (lc.out / "refit" / f"r{r}" / "wm.pt").write_bytes(f"B refit {r}".encode())
        (lc.out / "retrain" / f"r{r}" / "run").mkdir(parents=True)
        (lc.out / "retrain" / f"r{r}" / "run" / "option1.json").write_text(json.dumps(dict(
            calibration_sha256=L.sha256(paths["calibration_914"]), wm_sha256=L.sha256(lc.out / "refit" / f"r{r}" / "wm.pt"), chosen_w=30.0)))
    assert lc.recalibration_problems() == []
    o = lc.out / "retrain" / "r4B" / "run" / "option1.json"
    o.write_text(json.dumps(dict(json.loads(o.read_text()), calibration_sha256=L.sha256(paths["c4_calibration"]))))
    o2 = lc.out / "retrain" / "r2B" / "run" / "option1.json"
    o2.write_text(json.dumps(dict(json.loads(o2.read_text()), wm_sha256=L.sha256(paths["c2_model"]))))
    p = lc.recalibration_problems()
    assert len(p) == 2 and "r4B: recalibrated on" in p[1] and "r2B: the recalibrated model is not B's own refit" in p[0]


# ---------------------------------------------------------------- prepare, e3_after, match, report
def test_prepare_binds_and_builds_the_pool_then_gpu_refuses(tmp_path, monkeypatch):
    root, paths = repo(tmp_path, monkeypatch, real=True)
    lc = init(root, paths)
    in_process(lc, monkeypatch, lambda stage, tag, cmd, log: pool.main(cmd[2:]))
    outs, note = lc.stage_prepare()
    a = json.loads((lc.out / "prepare" / "pool" / "pool_audit.json").read_text())
    b = json.loads((lc.out / "prepare" / "bind.json").read_text())
    assert a["ok"] and a["fresh_rows_found"] == 0 and a["fresh_recordings"] == 24 and b["ok"] and len(b["blocks"]) == N
    assert b["blocks"]["block4"]["fit"]["seed"] == 311 and "0 rows of 24 fresh" in note
    assert b["inventory_sha256"] == L.inventory(paths)[2] and b["pinned"] is None
    monkeypatch.setattr(lc, "stage_import_check", lambda: ([], "ok"))
    monkeypatch.setattr(lc, "stage_preflight", lambda: ([], "ok"))
    monkeypatch.setattr(lc, "stage_prepare", lambda: ([], "ok"))
    assert lc.run() == "needs_approval:refit"


def test_prepare_refuses_a_digest_other_than_the_pinned_one(tmp_path, monkeypatch):
    root, paths = repo(tmp_path, monkeypatch, real=True)
    lc = init(root, paths, settings=dict(inventory_sha256="e" * 64))
    in_process(lc, monkeypatch, lambda stage, tag, cmd, log: pool.main(cmd[2:]))
    with pytest.raises(L.StageError, match="is not the pinned " + "e" * 64):
        lc.stage_prepare()
    assert not json.loads((lc.out / "prepare" / "bind.json").read_text())["ok"]


def qualify(log_dir, passes):
    (log_dir / "q913").mkdir(parents=True, exist_ok=True)
    (log_dir / "startup").mkdir(parents=True, exist_ok=True)
    (log_dir / "read").mkdir(parents=True, exist_ok=True)
    (log_dir / "q913" / "d2_qualify.json").write_text(json.dumps(dict(results=dict(rules={k: dict(pass_=None, **{"pass": passes.get(k, True)})
                                                                                         for k in ("Q1", "Q1b", "Q2", "Q3")}))))
    (log_dir / "startup" / "startup_check.json").write_text(json.dumps(dict(q4_pass=True)))
    (log_dir / "read" / "pilot_read.json").write_text("{}")


@pytest.mark.parametrize("fail", [None, "Q3"])
def test_e3_after_gates_every_b_model_on_old_probes(tmp_path, monkeypatch, fail):
    root, paths = repo(tmp_path, monkeypatch)
    lc = init(root, paths)
    for b in lc.blocks():
        lc.round_model(b["round"]).parent.mkdir(parents=True)
        lc.round_model(b["round"]).write_bytes(f"B {b['round']}".encode())
    seen = []

    def run(stage, tag, cmd, log):
        seen.append(cmd)
        r = tag.split("_")[0]
        qualify(lc.out / "e3_after" / r, {"Q3": False} if fail and r == "r5B" else {})
        return 0
    in_process(lc, monkeypatch, run)
    if fail:
        with pytest.raises(L.StageGate, match="r5B"):
            lc.stage_e3_after()
        assert not json.loads((lc.out / "e3_after" / "gate.json").read_text())["ok"]
        return
    outs, note = lc.stage_e3_after()
    g = json.loads((lc.out / "e3_after" / "gate.json").read_text())
    assert g["ok"] and g["gate"] == ["Q1", "Q3"] and len(g["after"]) == N and len(seen) == 3 * N
    assert not any(paths[f"c{b['block']}_{k}"] in cmd for b in L.C_BLOCKS for k in L.KINDS for cmd in seen)


def run_args(lc, arm, model, seed, edit=None):
    r = dict(git=dict(commit=lc.manifest["head"], dirty=False), seed=seed, task="go2_flat", mode="paper_warm", run_num=lc.S("runs")[arm],
             created_utc="now", initial_policy_checkpoint=dict(sha256=lc.manifest["inputs"]["start_policy"]["sha256"]),
             args=dict(startup_resets_sha256=L.sha256(lc.bank()[1]), startup_reset_share=lc._q(), run_num=lc.S("runs")[arm],
                       wm_checkpoint=str(model)),
             resolved_config=dict(policy_training_config=dict(max_iterations=300), environment_config=dict(uncertainty_penalty_weight=-1.0),
                                  model_architecture_config=dict(resume_path=str(model))),
             runtime=dict(rsl_rl=dict(git=dict(commit=lc.manifest["rsl_rl_rwm"]["head"], dirty=False))),
             world_model_checkpoint=dict(sha256=L.sha256(model), path=str(model)))
    for k, v in (edit or {}).items():
        r[k] = v
    d = lc.out.parent / "runs" / arm
    d.mkdir(parents=True, exist_ok=True)
    (d / "run_args.json").write_text(json.dumps(r))
    for x in ("train", "match"):
        (lc.out / x).mkdir(exist_ok=True)
    (lc.out / "train" / f"{arm}.json").write_text(json.dumps(dict(run_dir=str(d))))


@pytest.mark.parametrize("edit, match", [(None, None), (dict(seed=1), "C9403 vs B9403"),
                                         (dict(task="go2_rough"), "C9403 vs B9403")])
def test_match_paired_lanes_differ_only_in_the_model(tmp_path, monkeypatch, edit, match):
    import go2_d8_match as m8
    root, paths = repo(tmp_path, monkeypatch)
    lc = init(root, paths)
    models = lc.models()
    for b in lc.blocks():
        lc.round_model(b["round"]).parent.mkdir(parents=True)
        lc.round_model(b["round"]).write_bytes(f"B {b['round']}".encode())
        for a in ("A", "B", "C"):
            run_args(lc, b[a], models[b[a]], b["seed"], edit if (edit and b["seed"] == 9403 and a == "C") else None)

    def run(stage, tag, cmd, log):
        import contextlib, io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = m8.main(cmd[2:])
        log.write_text(buf.getvalue())
        return code
    in_process(lc, monkeypatch, run)
    monkeypatch.setattr(lc, "history", lambda arm: history())
    if match:
        with pytest.raises(L.StageError, match=match):
            lc.stage_match()
        return
    outs, note = lc.stage_match()
    assert "12 pairs" in note and "all 18 lanes paid penalty -1" in note and lc.pipeline_checks()["run_args_match"]
    pen = json.loads((lc.out / "match" / "penalty.json").read_text())
    assert pen["ok"] and set(pen["realized_penalty"]) == set(lc.arms()) and lc.pipeline_checks()["realized_penalty"]
    assert pen["realized_penalty"]["B9402"]["u_first"] == 2.0 and pen["realized_penalty"]["B9402"]["updates"] == 300
    e = json.loads((lc.out / "match" / "expect_C9401_B9401.json").read_text())
    assert e["wm_f8_sha256"] == L.sha256(paths["c1_model"]) and e["wm_u8_sha256"] == L.sha256(lc.round_model("1B"))
    assert json.loads((lc.out / "match" / "expect_A9405_B9405.json").read_text())["wm_f8_sha256"] == L.sha256(paths["h24_model"])


def history(u=2.0, pen=-0.04, n=300, lone_first=True):
    """A lane's wandb history: wandb's first record can be a lone Data/num_terminations row (T29 launch 19 Dec)."""
    rows = [{"Data/num_terminations": 3}] if lone_first else []
    return rows + [{L.U_KEY: u + i * 1e-3, L.PEN_KEY: pen, "Loss/policy_learning_rate": 2.5e-4} for i in range(n)]


@pytest.mark.parametrize("rows, match", [
    (history(), None), (history(lone_first=False), None),
    (history(pen=0.0), "never negative"),                                  # a lane that trained with the penalty off
    (history(n=299), "299 logged"), (history(u=0.0), "not positive"),
    (history()[:5] + [{L.U_KEY: 2.0}, {L.PEN_KEY: -0.04}] + history()[6:], "one paired"),    # u and penalty in separate rows
    (history()[:-1] + [{L.U_KEY: float("nan"), L.PEN_KEY: -0.04}], "non-finite")])
def test_realized_penalty_every_lane_minus_one(rows, match):
    q, rec = L.realized_penalty(rows, -1.0, 300)
    if match is None:
        assert q == [] and rec["u_first"] == 2.0 and rec["penalty_per_step_mean"] == pytest.approx(-1.0 * rec["u_mean"] * 0.02)
    else:
        assert any(match in x for x in q), q


def test_match_refuses_a_lane_that_did_not_pay_the_penalty(tmp_path, monkeypatch):
    root, paths = repo(tmp_path, monkeypatch)
    lc = init(root, paths)
    for b in lc.blocks():
        lc.round_model(b["round"]).parent.mkdir(parents=True)
        lc.round_model(b["round"]).write_bytes(f"B {b['round']}".encode())
        for a in ("A", "B", "C"):
            run_args(lc, b[a], lc.models()[b[a]], b["seed"])
    in_process(lc, monkeypatch, lambda stage, tag, cmd, log: log.write_text("MATCH: True\n") or 0)
    monkeypatch.setattr(lc, "history", lambda arm: history(pen=0.0) if arm == "B9404" else history())
    with pytest.raises(L.StageError, match="realized penalty: B9404: penalty ON but"):
        lc.stage_match()
    assert not json.loads((lc.out / "match" / "penalty.json").read_text())["ok"] and not lc.pipeline_checks()["realized_penalty"]


def test_match_refuses_a_lane_whose_model_is_not_the_bound_one(tmp_path, monkeypatch):
    root, paths = repo(tmp_path, monkeypatch)
    lc = init(root, paths)
    Path(paths["c3_model"]).write_bytes(b"changed after init")
    with pytest.raises(L.StageError, match="C9403: .* is not the bound model"):
        lc.stage_match()


def test_report_verdict_and_completion(tmp_path, monkeypatch):
    import test_go2_t34_score as ts
    root, paths = repo(tmp_path, monkeypatch)
    lc = init(root, paths, settings=dict(inventory_sha256="d" * 64))
    o = lc.out
    (o / "report").mkdir()
    for rel, body in (("prepare/bind.json", dict(ok=True, inventory_sha256="d" * 64, blocks={})),
                      ("prepare/pool/pool_audit.json", dict(ok=True, groups={}, fresh_rows_found=0)),
                      ("draws/summary.json", dict(ok=True, fits={})), ("retrain/stop_settings.json", dict(chosen_w={})),
                      ("e3_after/gate.json", dict(ok=True)), ("eval/cells.json", dict(wall_s=[])),
                      ("match/penalty.json", dict(ok=True, realized_penalty={}))):
        (o / rel).parent.mkdir(parents=True, exist_ok=True)
        (o / rel).write_text(json.dumps(body))
    for a in lc.arms():
        (o / "train").mkdir(exist_ok=True)
        (o / "train" / f"{a}.json").write_text(json.dumps(dict(policy="p", policy_sha256="s", wall_s=1, realized_startup_share=0.39,
                                                                 world_model="m", optimizer="restored")))
    blocks6 = [dict(seed=s, A=f"A{s}", B=f"B{s}", C=f"C{s}") for s in range(9401, 9407)]
    pol = ts.policies()
    monkeypatch.setattr(lc, "policies", lambda: {t: ("p", "s") for t in ["START", *lc.arms()]})
    monkeypatch.setattr(L.t23, "validated_cells", lambda L_, want: (pol, ["c"] * 76))
    monkeypatch.setattr(lc, "old_data_problems", lambda stages=None: [])
    monkeypatch.setattr(lc, "recalibration_problems", lambda: [])
    monkeypatch.setattr(L.t18, "verdicts", lambda L_: dict(pipeline="PASS", start_gate="MET", start_gate_detail="x"))
    outs, note = lc.stage_report()
    rep = json.loads((o / "report" / "report.json").read_text())
    assert rep["inventory_sha256"] == "d" * 64 and rep["rule_sha256"] == L.score.rule_sha256() and "groups" not in rep["pool_audit"]
    assert [b["seed"] for b in rep["blocks"]] == list(range(9401, 9407)) and rep["old_data_problems"] == []
    assert rep["realized_penalty"]["ok"]
    (o / "bar.json").write_text(json.dumps(L.score.BAR))
    v = o / "verdict" / "verdict.json"
    assert L.score.main(["--report", str(o / "report" / "report.json"), "--bar", str(o / "bar.json"), "--out", str(v)]) == 0
    assert json.loads(v.read_text())["outcome"] == "FRESH DATA ADDS VALUE"
    for n, _ in L.STAGES:
        (o / "status" / f"{n}.json").write_text(json.dumps(dict(state="done", outputs={})))
    assert L.completion_problems(lc) == [] and json.loads((o / "completion.json").read_text())["complete"]
    v.write_text(json.dumps(dict(json.loads(v.read_text()), rule_sha256="0" * 64)))
    assert any("pinned rule" in x for x in L.completion_problems(lc))
    monkeypatch.setattr(L.t23, "validated_cells", lambda L_, want: (pol, ["c"] * 75))
    with pytest.raises(L.StageError, match="75 validated cells, 76 planned"):
        lc.stage_report()
    monkeypatch.setattr(L.score, "rule_sha256", lambda: "1" * 64)
    with pytest.raises(L.StageError, match="is not the launch's"):
        lc.stage_verdict()
