"""T17 launcher: the GPU stage needs both dated rows (protocol frozen + fits approved naming the protocol and the
settings digest); commands follow U8's update recipe, seed-major; finished fits survive a retry; a fit waits for other
project GPU jobs."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

MB = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MB))
import go2_t17_launch as L  # noqa: E402

GIT = ["git", "-c", "user.email=t@t", "-c", "user.name=t"]


def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    for rel in L.CODE:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(f"# {rel}\n")
    (root / ".gitignore").write_text("logs/\nt17/\n")
    for c in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "base"]):
        subprocess.run((GIT if c[0] != "init" else ["git"]) + c, cwd=root, check=True)
    paths = {}
    for name, (default, _) in L.INPUTS.items():
        p = root / default
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(dict(ok=True)) if name == "pool_check" else name)
        paths[name] = None
    rsl = tmp_path / "rsl_rl_rwm"
    (rsl / "rsl_rl").mkdir(parents=True)
    (rsl / "rsl_rl" / "__init__.py").write_text("\n")
    for c in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "rsl"]):
        subprocess.run((GIT if c[0] != "init" else ["git"]) + c, cwd=rsl, check=True)
    return root, paths, rsl


def log(tmp_path, digest, approval_extra=""):
    f = tmp_path / "decisions-log.ai.md"
    f.write_text("| Date | Decision | Why | Who | Source |\n|---|---|---|---|---|\n"
                 "| 2026-12-08 decision | **T17 protocol frozen** (Charbel, 10:00 Rome): K 4000 | x | Charbel | #17 |\n"
                 f"| 2026-12-09 decision | **T17 fits approved** (Charbel, 11:00 Rome): protocol 2026-12-08 10:00, "
                 f"settings {digest}{approval_extra} | x | Charbel | #17 |\n"
                 "| 2026-12-09 decision | **T16 launch approved** (Charbel, 11:00 Rome) | x | Charbel | #16 |\n")
    return f


@pytest.fixture(autouse=True)
def no_prefixes(monkeypatch):
    monkeypatch.setattr(L, "INPUTS", {k: (v[0], None) for k, v in L.INPUTS.items()})
    monkeypatch.delenv("D8_PYTHONPATH", raising=False)


def approval(f, **kw):
    return dict(dict(log=str(f), date="2026-12-09", time="11:00", protocol_date="2026-12-08", protocol_time="10:00"), **kw)


def init(tmp_path, appr="ok", out="t17", settings=None):
    root, paths, rsl = repo(tmp_path) if not (tmp_path / "repo").exists() else (tmp_path / "repo", {k: None for k in L.INPUTS}, tmp_path / "rsl_rl_rwm")
    digest = L.settings_digest(dict(L.SETTINGS, **(settings or {})))
    a = approval(log(tmp_path, digest)) if appr == "ok" else appr
    return L.T17Launch.init(root / out, a, paths, settings, root=root, rsl_root=rsl, pool_check_sha="" if a is None else
                            L.sha256(root / L.INPUTS["pool_check"][0])[:8]), root


def test_approval_needs_both_rows_the_protocol_time_and_the_settings_digest(tmp_path):
    man, root = init(tmp_path)
    assert man["gpu_allowed"] and "T17 protocol frozen" in man["approval"]["protocol_row"]
    d = L.settings_digest(L.SETTINGS)
    for digest, kw, match in ((d, dict(protocol_time="09:00"), "expected one row"), ("000000000000", {}, "settings"),
                              (d, dict(date="2026-12-10"), "expected one row")):
        with pytest.raises(L.StageError, match=match):
            L.T17Launch.init(root / "x", approval(log(tmp_path, digest), **kw), {}, root=root,
                             rsl_root=tmp_path / "rsl_rl_rwm", pool_check_sha="a")
    # other numbers -> another digest -> the same approval row no longer approves them
    with pytest.raises(L.StageError, match="settings"):
        L.T17Launch.init(root / "y", approval(log(tmp_path, d)), {}, dict(k_blocks=3000), root=root,
                         rsl_root=tmp_path / "rsl_rl_rwm", pool_check_sha="a")
    with pytest.raises(L.StageError, match="pool-check-sha"):
        L.T17Launch.init(root / "z", approval(log(tmp_path, d)), {}, root=root, rsl_root=tmp_path / "rsl_rl_rwm")
    cpu, _ = init(tmp_path, appr=None, out="cpu")
    assert not cpu["gpu_allowed"]


def test_commands_follow_the_u8_recipe_seed_major(tmp_path):
    man, root = init(tmp_path)
    Lx = L.T17Launch(root / "t17", root=root)
    c = Lx.commands()
    fits = c["fit"]
    assert [f[f.index("--seed") + 1] for f in fits] == ["21"] * 3 + ["22"] * 3 + ["23"] * 3
    assert [Path(f[f.index("--data") + 1]).parent.name for f in fits[:3]] == ["uniform_s21", "curriculum_s21", "uncertainty_s21"]
    f = fits[0]
    for flag, val in (("--iterations", "500"), ("--lr", "0.0001"), ("--num_mini_batches", "20"), ("--mini_batch_size", "2048"),
                      ("--reference_wm", man["inputs"]["d6b_model"]["path"]), ("--norm_stats", man["inputs"]["d2_norm"]["path"])):
        assert f[f.index(flag) + 1] == val, flag
    assert {"--warm_start", "--lazy_windows", "--skip_short_segments"} <= set(f)
    assert len(c["select"]) == 10 and c["select"][-1][2] == "compare" and len(c["score"]) == 10
    assert all(s[s.index("--k") + 1] == "4000" for s in c["select"][:9])
    assert "settings " + man["settings_digest"] in Lx.plan_text() and "--perturb-scale" not in c["disagreement"][0]
    pman, _ = init(tmp_path, out="pert", settings=dict(uncertainty_score="perturbed:0.04"))
    pc = L.T17Launch(root / "pert", root=root).commands()["disagreement"][0]
    assert pc[pc.index("--perturb-scale") + 1] == "0.04" and pman["settings_digest"] != man["settings_digest"]
    for bad in ("perturbed:0", "perturbed", "pert:0.04"):
        with pytest.raises(L.StageError, match="uncertainty_score"):
            L.perturb_scale(bad)


def test_gpu_stage_gating(tmp_path):
    _, root = init(tmp_path, appr=None, out="cpu")
    Lx = L.T17Launch(root / "cpu", root=root)
    done = lambda: ([], "ok")                                                    # noqa: E731
    stages = {n: done for n, _ in L.STAGES}
    assert Lx.run(stages=stages) == "needs_approval:fit"
    man, _ = init(tmp_path, out="gpu")
    Lg = L.T17Launch(root / "gpu", root=root)
    stages.pop("import_check")
    assert Lg.run(stages=stages) == "needs_import_check:fit"


def test_finished_fits_are_kept_on_retry_and_fits_wait_for_other_jobs(tmp_path, monkeypatch):
    man, root = init(tmp_path)
    Lx = L.T17Launch(root / "t17", root=root, gpu_free_mb=lambda: 10 ** 6, sleep=lambda s: None)
    ran, fail = [], dict(tag="curriculum_s22")

    def call(stage, tag, cmd, gpu=False, need_mb=0):
        Lx.gpu_wait(need_mb, tag)
        ran.append(tag)
        if tag == fail["tag"]:
            return 1, Lx.out / "fit" / "x.log"
        out = Path(cmd[cmd.index("--output") + 1])
        out.parent.mkdir(exist_ok=True)
        out.write_bytes(tag.encode())
        log = Lx.out / "fit" / f"{tag}.log"
        log.parent.mkdir(exist_ok=True)
        log.write_text(f"normalizer loaded from x {man['inputs']['d2_norm']['sha256']}\nwarm-started from reference WM\n")
        return 0, log
    monkeypatch.setattr(Lx, "call", call)
    monkeypatch.setattr(Lx, "fit_provenance", lambda p: dict(iter=500, b3_reset_per_head=True, init_mode="warm_start",
                                                             normalized=True, seed=int(Path(p).stem.rsplit("_s", 1)[1]),
                                                             startup_windows_positive=True))
    for seed, arm in L.fit_order(man["settings"]):
        d = Lx.sel_dir(arm, seed)
        d.mkdir(parents=True)
        (d / "selection.json").write_text(json.dumps(dict(set_sha256="s", t17_sel_sha256="t")))
    busy = iter([["[e]1_train.py"], ["[e]1_train.py"]] + [[]] * 100)
    monkeypatch.setattr(Lx, "other_gpu_jobs", lambda: next(busy))
    with pytest.raises(L.StageError, match="curriculum_s22"):
        Lx.stage_fit()
    assert ran == ["uniform_s21", "curriculum_s21", "uncertainty_s21", "uniform_s22", "curriculum_s22"]
    assert "waiting before uniform_s21" in (Lx.out / "queue.log").read_text()
    ran.clear()
    fail["tag"] = None
    outs, note = Lx.stage_fit()
    assert ran == ["curriculum_s22", "uncertainty_s22", "uniform_s23", "curriculum_s23", "uncertainty_s23"]  # 4 kept
    assert json.loads((Lx.out / "models" / "uniform_s21.json").read_text())["seed"] == 21 and "9 fits" in note
