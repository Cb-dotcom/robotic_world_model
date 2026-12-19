"""T34 launcher: the dry-run plan's counts, run IDs and GPU estimate; settings guards (archived refit seeds only, fresh PPO
and evaluation seeds, free run IDs); every command equal to T28's except the named data, model, calibration, seed and run
tokens; no command reads a fresh recording except the pool audit; the prepare stage building the pool, binding the six
Mixed models and refusing a mismatched refit record; GPU stages refused without a T34 approval row."""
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
    assert g["alone"]["counts"] == dict(record=0, refit=6, retrain=6, lane=18, cell=76)
    assert g["shared_with_t29"]["counts"] == dict(record=0, refit=6, retrain=6, lane=12, cell=48)
    assert g["factorial_add_on"]["counts"] == dict(record=0, refit=0, retrain=0, lane=6, cell=24)
    assert g["alone"]["low_h"] == pytest.approx((6 * 866 + 6 * 72 + 18 * 286 + 76 * 111) / 3600)
    assert g["alone"]["high_h"] == pytest.approx((6 * 1260 + 6 * 88 + 18 * 495 + 76 * 200) / 3600)
    three = L.plan(dict(blocks=L.SETTINGS["blocks"][:3], ppo_seeds=[9401, 9402, 9403]), tmp_path / "q")
    assert three["cells"] == 40 and three["budget"]["alone"]["counts"]["lane"] == 9
    two_x = L.plan(dict(blocks=L.SETTINGS["blocks"][:3], ppo_seeds=[9401, 9402, 9403], eval_seeds=[94, 95, 96, 97]), tmp_path / "r")
    assert two_x["cells"] == 80 and two_x["budget"]["shared_with_t29"]["counts"]["cell"] == 48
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
    (dict(eval_frictions=[0.3]), "friction")])
def test_guards(tmp_path, bad, match):
    with pytest.raises(L.StageError, match=match):
        L.plan(bad, tmp_path)


# ---------------------------------------------------------------- a fake repository with six archived Mixed launches
def archived(root, paths):
    """Six archived launches as T28 / T32 r1 leave them: model, refit record, status, completion, recordings + log."""
    for b in L.C_BLOCKS:
        k, r = b["block"], b["round"]
        launch = root / "logs" / "arch" / ("t28" if k <= 3 else "t32r1")
        model = launch / "retrain" / f"r{r}M" / "run" / "t19u_wm.pt"
        model.parent.mkdir(parents=True, exist_ok=True)
        model.write_bytes(f"mixed model {k}".encode())
        pilot = launch / "refit" / f"r{r}M" / "wm.pt.pilot.json"
        pilot.parent.mkdir(parents=True, exist_ok=True)
        pilot.write_text(json.dumps(dict(fit(paths), seed=b["refit_seed"])))
        st = launch / "status" / "retrain.json"
        st.parent.mkdir(parents=True, exist_ok=True)
        old = json.loads(st.read_text())["outputs"] if st.is_file() else {}
        st.write_text(json.dumps(dict(state="done", outputs=dict(old, **{f"retrain/r{r}M/run/t19u_wm.pt": L.sha256(model)}))))
        (launch / "completion.json").write_text(json.dumps(dict(complete=True, problems=[])))
        (launch / "record" / f"r{r}").mkdir(parents=True, exist_ok=True)
        recs = {kind: save(launch / "record" / f"r{r}" / f"{kind}.npz", 200 + 10 * k + i) for i, kind in enumerate(L.KINDS)}
        log = launch / "record" / "collection_log.json"
        ent = json.loads(log.read_text())["entries"] if log.is_file() else []
        log.write_text(json.dumps(dict(entries=ent + [dict(file=str(p), sha256=L.sha256(p)) for p in recs.values()])))
        paths.update({f"c{k}_model": str(model), f"c{k}_pilot": str(pilot)}, **{f"c{k}_{kind}": str(p) for kind, p in recs.items()})


def fit(paths):
    return dict(eligible_forecast=24, startup_forecast=8, num_mini_batches=20, mini_batch_size=2048, max_grad_norm=1.0,
                script_sha256="fitter", event_weight=None, init_sha256=L.sha256(paths["h24_model"]),
                norm_sha256=L.sha256(paths["t16_norm"]), forecast=24, iterations=300, lr=1e-4)


def real_t16(root, paths):
    """A real (synthetic-trace) T16 prepare folder, so the pool builder and the reproduction check run for real."""
    (root / "logs" / "t16rec").mkdir(parents=True, exist_ok=True)
    src = [(t, t, save(root / "logs" / "t16rec" / f"{t}.npz", i)) for i, t in enumerate(("n1", "f1"))]
    probe = save(root / "logs" / "t16rec" / "p.npz", 77)
    d = root / "logs" / "t16real" / "data"
    mp.prepare_multistage(src, d, probes=[probe])
    paths.update(t16_prepare_manifest=str(d / "manifest.json"), t16_reset_states=str(d / "reset_states.npz"),
                 t16_start_data_json=str(d / "start_data" / "start_data.json"))
    for k in ("probe_913", "calibration_914", "round0", *t28.EXTRA_HELD):     # held-out recordings the split check reads
        save(Path(paths[k]), 300 + len(k))


def repo(tmp_path, monkeypatch, real=False):
    """test_go2_t28_launch.repo (not imported: its split fixtures need rsl_rl) plus T32 / T34's files."""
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
    archived(root, paths)
    return root, paths


def init(root, paths, cls=L.T34Launch, out="logs/t34"):
    cls.init(root / out, None, paths, None, RECORD, h19.GATE, root=root, rsl_root=root.parent / "rsl_rl_rwm")
    return cls(root / out, root=root)


def diff(a, b):
    assert len(a) == len(b), (a, b)
    return {a[i - 1]: (x, y) for i, (x, y) in enumerate(zip(a, b)) if x != y}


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


def test_prepare_binds_and_builds_the_pool_then_gpu_refuses(tmp_path, monkeypatch):
    root, paths = repo(tmp_path, monkeypatch, real=True)
    lc = init(root, paths)

    def call(stage, tag, cmd, gpu=False, need_mb=0):           # the stage's own command, run in-process
        log = lc.out / stage / f"{tag}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        code = pool.main(cmd[2:])
        log.write_text(f"exit {code}\n")
        return code, log
    monkeypatch.setattr(lc, "call", call)
    outs, note = lc.stage_prepare()
    a = json.loads((lc.out / "prepare" / "pool" / "pool_audit.json").read_text())
    b = json.loads((lc.out / "prepare" / "bind.json").read_text())
    assert a["ok"] and a["fresh_rows_found"] == 0 and a["fresh_recordings"] == 24 and b["ok"] and len(b["blocks"]) == N
    assert b["blocks"]["block4"]["fit"]["seed"] == 311 and "0 rows of 24 fresh" in note
    # GPU stages need the T34 approval row; the unimplemented CPU stages refuse
    monkeypatch.setattr(lc, "stage_import_check", lambda: ([], "ok"))
    monkeypatch.setattr(lc, "stage_preflight", lambda: ([], "ok"))
    monkeypatch.setattr(lc, "stage_prepare", lambda: ([], "ok"))
    assert lc.run() == "needs_approval:refit"
    for s in ("e3_after", "match", "report"):
        with pytest.raises(L.StageError, match="not implemented before the design review"):
            getattr(lc, f"stage_{s}")()


def test_prepare_refuses_a_mismatched_refit_record(tmp_path, monkeypatch):
    root, paths = repo(tmp_path, monkeypatch, real=True)
    Path(paths["c5_pilot"]).write_text(json.dumps(dict(fit(paths), seed=999)))
    st = Path(paths["c2_model"]).parents[3] / "status" / "retrain.json"
    s = json.loads(st.read_text())
    s["outputs"]["retrain/r2M/run/t19u_wm.pt"] = "0" * 64
    st.write_text(json.dumps(s))
    lc = init(root, paths)
    _, problems = lc.bind_problems()
    assert any("block 5: refit record" in p and "seed 999" in p for p in problems)
    assert any("block 2:" in p and "did not record these model bytes" in p for p in problems)
    assert len(problems) == 2
