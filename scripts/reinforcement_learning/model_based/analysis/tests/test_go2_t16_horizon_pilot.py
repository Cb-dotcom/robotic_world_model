"""T16 dynamics pilot (5 Dec 2026): both arms see the same starts and draws; the stop branch stays frozen (CPU)."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

MB = Path(__file__).resolve().parents[2]
for p in (str(MB), str(MB / "analysis"), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

pytest.importorskip("rsl_rl.modules")
torch = pytest.importorskip("torch")

import go2_t16_horizon_pilot as hp  # noqa: E402
from test_go2_g0 import fake_go2_wm  # noqa: E402


def segments(root, lengths, seed=0):
    rng = np.random.default_rng(seed)
    root.mkdir()
    rows = []
    for k, n in enumerate(lengths):
        x = rng.normal(size=(n, 45 + 12 + 8 + 1)).astype(np.float32)
        x[:, 6:9] = [0.0, 0.0, -1.0]
        x[:, 57:65] = rng.random((n, 8)) < 0.5
        x[:, -1] = 0.0
        if k == 1:
            x[-1, -1] = 1.0                                       # a fall at the last row
        np.savetxt(root / f"s{k}.csv", x, delimiter=",")
        rows.append(f"s{k},{n},{n},1")
    (root / "manifest.csv").write_text("name,steps,rows,num_envs\n" + "\n".join(rows) + "\n")
    return [f"s{k}" for k in range(len(lengths))]


def run_arm(tmp_path, forecast, data, startup, norm, init):
    out = tmp_path / f"h{forecast}" / "wm.pt"
    sys.argv = ["x", "--data", str(data), "--startup-segments", str(startup), "--norm", str(norm), "--init", str(init),
                "--output", str(out), "--forecast", str(forecast), "--iterations", "2", "--num-mini-batches", "2",
                "--mini-batch-size", "8", "--lr", "1e-3", "--seed", "5", "--device", "cpu", "--log-interval", "1"]
    hp.main()
    return out, json.loads(Path(str(out) + ".pilot.json").read_text())


def test_paired_arms(tmp_path):
    data = tmp_path / "segments"
    names = segments(data, [120, 70, 200])
    (tmp_path / "startup.json").write_text(json.dumps({"segments": names}))
    stats = dict(state_mean=np.zeros(45, np.float32), state_std=np.ones(45, np.float32),
                 action_mean=np.zeros(12, np.float32), action_std=np.ones(12, np.float32))
    np.savez(tmp_path / "norm.npz", **stats)
    init = fake_go2_wm(tmp_path / "init.pt", stats)
    ref = torch.load(init, map_location="cpu", weights_only=False)["system_dynamics_state_dict"]
    o8, j8 = run_arm(tmp_path, 8, data, tmp_path / "startup.json", tmp_path / "norm.npz", init)
    o24, j24 = run_arm(tmp_path, 24, data, tmp_path / "startup.json", tmp_path / "norm.npz", init)
    for k in ("starts_sha256", "startup_sha256", "draws_sha256", "standard_windows", "startup_windows", "startup_p"):
        assert j8[k] == j24[k], k
    assert j8["aux_sha256"] == j24["aux_sha256"] == hp.aux_digest(ref)
    # eligibility 32 + 24 = 56 rows with no termination before the last target: 65 + 0 + 145 starts
    assert j8["standard_windows"] == (120 - 56 + 1) + (70 - 56 + 1) + (200 - 56 + 1)
    w8 = torch.load(o8, map_location="cpu", weights_only=False)["system_dynamics_state_dict"]
    w24 = torch.load(o24, map_location="cpu", weights_only=False)["system_dynamics_state_dict"]
    heads = [k for k in ref if k.startswith("state_heads.")]
    assert any(not torch.equal(w8[k], ref[k]) for k in heads) and any(not torch.equal(w8[k], w24[k]) for k in heads)
    with pytest.raises(SystemExit, match="exists"):
        run_arm(tmp_path, 8, data, tmp_path / "startup.json", tmp_path / "norm.npz", init)


def test_draws_are_reproducible():
    sizes = torch.tensor([3.0, 5.0])
    a = [hp.draw(torch.Generator().manual_seed(1), sizes, 0.5, 100, 4, 5) for _ in range(1)]
    b = [hp.draw(torch.Generator().manual_seed(1), sizes, 0.5, 100, 4, 5) for _ in range(1)]
    assert a[0][0] == b[0][0] and torch.equal(a[0][1], b[0][1]) and all(torch.equal(x, y) for x, y in zip(a[0][2], b[0][2]))
