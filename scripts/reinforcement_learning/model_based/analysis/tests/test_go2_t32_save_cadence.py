"""CPU-only regression for Go2 T32. The real checkpoint verifier reads synthetic Torch files.
Run from the t32 worktree root with its Python environment (reviewer's file, copied; only the import path changed):
    python -m pytest -q -p no:cacheprovider scripts/reinforcement_learning/model_based/analysis/tests/test_go2_t32_save_cadence.py
The verifier should accept scheduled checkpoints and reject incorrect Adam counters.
"""
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import pytest
import torch

# import path: this file's own checkout (the reviewer's copy used $T32_CHECKOUT or ~/wt/t32; the override is kept)
root = Path(os.environ["T32_CHECKOUT"]) if os.environ.get("T32_CHECKOUT") else Path(__file__).resolve().parents[5]
mb = root / "scripts" / "reinforcement_learning" / "model_based"
sys.path.insert(0, str(mb))
import go2_t32_launch as launch


def save_checkpoint(path, iteration, steps, lr):
    torch.save({"iter": iteration, "optimizer_state_dict": {
        "state": {0: {"step": steps}}, "param_groups": [{"lr": lr}]}}, path)


@pytest.mark.parametrize("r,cls", [(1, launch.T32Round), (2, launch.T32Chain), (2, launch.T32Shadow)])
@pytest.mark.parametrize("corrupt", ["none", "early", "last"])
def test_t32_checks_saved_optimizer(tmp_path, monkeypatch, r, cls, corrupt):
    # Same save schedule as configs/go2_flat_cfg.py and policy_training.py.
    n, interval = 300, 50
    initial, steps = launch.start_optimizer(r, n)
    lr = 2.562891e-4 if r == 1 else 2.4e-4
    start = tmp_path / "start.pt"
    save_checkpoint(start, initial, steps, lr)
    obj = object.__new__(cls)
    obj.out = tmp_path
    settings = {"t32": {"round": r}, "start_optimizer": [initial, steps, f"{lr:.6e}"],
                "ppo_iterations": n}
    obj.S = settings.__getitem__
    obj.inp = lambda key: start
    obj.arms = lambda: ("U",)
    out = tmp_path / "train"
    out.mkdir()
    (out / "U.json").write_text(json.dumps({"run_dir": str(tmp_path)}))
    (out / "U.log").write_text(
        f"[t22] optimizer continued from {start}: learning rate {lr:.6e}, Adam steps [{steps}]\n"
        "; saved optimizer\n")
    final = initial + n - 1
    first = initial + (-initial) % interval
    assert (first, final) == ((4300, 4597) if r == 1 else (4600, 4896))
    for i in range(initial, final + 1):
        if i % interval == 0 or i == final:
            bad = (corrupt == "early" and i == first) or (corrupt == "last" and i == final)
            count = steps + 20 * (i - initial + 1) + int(bad)
            save_checkpoint(tmp_path / f"policy_{i}.pt", i, count, lr)
    # Replace only the trainer. Keep T32 and the inherited T28 checks real.
    monkeypatch.setattr(launch.t18.T18Launch, "stage_train", lambda self: ([], "synthetic"))
    if corrupt == "none":
        obj.stage_train()
    else:
        with pytest.raises(launch.StageError):
            obj.stage_train()
