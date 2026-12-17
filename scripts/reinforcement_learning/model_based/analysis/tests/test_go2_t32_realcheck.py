"""T32 realcheck (CPU, no torch: checkpoint loading, digests and the optimizer reader are faked): refusals (existing --out,
half a model pair, missing files, an empty glob, nothing to check) write nothing; (a) runs the launcher's reuse-previous
stage on the pair and rejects the in-memory perturbation; (b) compares recorded_optimizer with the final checkpoint, and
falls back to direct checks naming what could not run when a log has no restore line."""
import json
from pathlib import Path
import sys

import pytest

MB = Path(__file__).resolve().parents[2]
for p in (str(MB), str(MB / "analysis"), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)
import go2_t32_realcheck as R  # noqa: E402
from test_go2_t32_launch import RUN, train_log  # noqa: E402

L = R.L


@pytest.fixture
def models(tmp_path, monkeypatch):
    """Two 'checkpoints' whose stop branch is their text; a loaded one is a dict, perturbed by changing that text."""
    prev, new = tmp_path / "h24.pt", tmp_path / "refit.pt"
    prev.write_text("stop-A")
    new.write_text("stop-A")
    (tmp_path / "refit.pt.pilot.json").write_text(json.dumps(dict(aux_sha256="stop-A")))
    monkeypatch.setattr(R, "load", lambda p: dict(system_dynamics_state_dict={"auxiliary_base.w": Path(p).read_text()}))
    monkeypatch.setattr(R, "aux_keys", lambda c: sorted(c["system_dynamics_state_dict"]))
    monkeypatch.setattr(R, "perturb", lambda c: (dict(system_dynamics_state_dict={"auxiliary_base.w": "stop-B"}), "auxiliary_base.w"))
    monkeypatch.setattr(L, "stop_branch_digest", lambda c: (c if isinstance(c, dict) else R.load(c))["system_dynamics_state_dict"]["auxiliary_base.w"])
    return prev, new


@pytest.mark.parametrize("args, match", [
    (["--prev-model", "x.pt"], "go together"), (["--prev-model", "x.pt", "--new-model", "y.pt"], "no such file"),
    (["--train-log", "missing.log"], "no such file"), (["--train-log-glob", "nothing/*.log"], "matches nothing"),
    ([], "nothing to check")])
def test_refusals_write_nothing(tmp_path, capsys, monkeypatch, args, match):
    monkeypatch.chdir(tmp_path)
    assert R.main(["--out", "out", *args]) == 2
    assert match in capsys.readouterr().out and not (tmp_path / "out").exists()


def test_existing_out_is_refused(tmp_path, capsys, models):
    (tmp_path / "out").mkdir()
    assert R.main(["--out", str(tmp_path / "out"), "--prev-model", str(models[0]), "--new-model", str(models[1])]) == 2
    assert "exists" in capsys.readouterr().out and list((tmp_path / "out").iterdir()) == []


def test_reuse_pair_accepted_by_the_launchers_stage_and_perturbation_rejected(tmp_path, capsys, models):
    prev, new = models
    out = tmp_path / "out"
    assert R.main(["--out", str(out), "--prev-model", str(prev), "--new-model", str(new)]) == 0
    text = capsys.readouterr().out
    assert "stop-branch digest keys in prev (1): auxiliary_base.w" in text and "stage_retrain (reuse-previous): ACCEPTED" in text
    assert "perturbed in memory: rejected" in text and "T32 REALCHECK: OK" in text
    rep = json.loads((out / "realcheck.json").read_text())
    assert rep["ok"] and rep["reuse"]["perturbed_rejected"] and rep["reuse"]["pilot_checked"]
    assert json.loads((out / "launch" / "retrain" / "calibration_reuse.json").read_text())["stop_branch_from"] == str(prev)
    assert prev.read_text() == new.read_text() == "stop-A"                        # the inputs are untouched


def test_changed_stop_branch_is_a_problem(tmp_path, capsys, models):
    prev, new = models
    new.write_text("stop-C")
    assert R.main(["--out", str(tmp_path / "out"), "--prev-model", str(prev), "--new-model", str(new)]) == 1
    assert "stage_retrain refused a pair" in capsys.readouterr().out


def test_no_stop_branch_keys_is_a_problem(tmp_path, capsys, models, monkeypatch):
    monkeypatch.setattr(R, "aux_keys", lambda c: [])
    assert R.main(["--out", str(tmp_path / "out"), "--prev-model", str(models[0]), "--new-model", str(models[1])]) == 1
    assert "has no stop-branch tensors" in capsys.readouterr().out


def test_stop_branch_digest_refuses_a_state_dict_without_stop_branch(monkeypatch):
    import types
    monkeypatch.setitem(sys.modules, "go2_t16_horizon_pilot", types.SimpleNamespace(
        AUX_PREFIXES=("auxiliary_base.", "auxiliary_heads."), aux_digest=lambda sd: "digest"))
    assert L.stop_branch_digest(dict(system_dynamics_state_dict={"auxiliary_heads.0.w": 1})) == "digest"
    with pytest.raises(L.StageError, match="no stop-branch tensors"):
        L.stop_branch_digest(dict(system_dynamics_state_dict={"state_heads.0.w": 1}))


def logs(tmp_path, monkeypatch, text, ckpt=(4597, {12000}, 2.4e-4), lrs=None):
    monkeypatch.chdir(tmp_path)
    run = Path("logs/offline/go2_flat/2026-12-09_6001")
    run.mkdir(parents=True)
    (run / "policy_4597.pt").write_bytes(b"pt")
    log = tmp_path / "train" / "U6001.log"
    log.parent.mkdir()
    log.write_text(text + f"Training completed. Policy saved to {run}.\n")
    monkeypatch.setattr(L, "wandb_lrs", lambda r: lrs if lrs is not None else [2.5e-4] * 299 + [2.4e-4])
    monkeypatch.setattr(L.t23, "adam_steps", lambda p: ckpt if Path(p) == run / "policy_4597.pt" else pytest.fail(str(p)))
    return log


def test_recorded_optimizer_equals_the_final_checkpoint(tmp_path, capsys, monkeypatch):
    log = logs(tmp_path, monkeypatch, train_log())
    assert R.main(["--out", "out", "--train-log-glob", "train/*.log"]) == 0
    text = capsys.readouterr().out
    assert "iteration equal, adam_steps equal, lr equal" in text
    rep = json.loads(Path("out/realcheck.json").read_text())["logs"][0]
    assert rep["recorded"] == [4597, 12000, "2.400000e-04"] and rep["checkpoint"] == [4597, [12000], "2.400000e-04"]
    assert R.main(["--out", "out2", "--train-log", str(log)]) == 0


def test_a_recorded_lr_that_is_not_the_checkpoints_is_a_problem(tmp_path, capsys, monkeypatch):
    logs(tmp_path, monkeypatch, train_log(), ckpt=(4597, {12000}, 2.3e-4))
    assert R.main(["--out", "out", "--train-log-glob", "train/*.log"]) == 1
    assert "recorded lr differs from the checkpoint" in capsys.readouterr().out


def test_a_log_without_the_restore_line_falls_back_and_names_what_did_not_run(tmp_path, capsys, monkeypatch):
    text = "\n".join(train_log().splitlines()[1:]) + "\n"                           # a pre-T22 log
    logs(tmp_path, monkeypatch, text)
    assert R.main(["--out", "out", "--train-log-glob", "train/*.log"]) == 0
    out = capsys.readouterr().out
    assert "recorded_optimizer REFUSED" in out and "NOT RUN: recorded_optimizer (no [t22]" in out
    assert "NOT RUN: Adam steps (0 restore lines" in out and "last 2.400000e-04 vs checkpoint 2.400000e-04" in out
    rep = json.loads(Path("out/realcheck.json").read_text())["logs"][0]
    assert rep["compare"] == dict(iteration=True, lr=True, lr_per_update=True) and len(rep["not_run"]) == 2


def test_another_refusal_is_a_problem(tmp_path, capsys, monkeypatch):
    logs(tmp_path, monkeypatch, train_log(), lrs=[2.4e-4] * 3)                      # 3 learning rates for 300 updates
    assert R.main(["--out", "out", "--train-log-glob", "train/*.log"]) == 1
    out = capsys.readouterr().out
    assert "recorded_optimizer refused a log with its restore line" in out and "lr_per_update check failed" in out
    assert RUN in out
