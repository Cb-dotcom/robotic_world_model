"""T25 fit pair (#23, 10 Dec 2026): the weighted sampler draws event windows K times as often (odds), the ordinary arm's
draw is the T16 / T23 one unchanged, event windows are the declared ones, and the stop layers stay bit-identical (CPU)."""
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
import fit_world_model_go2_pilot_segments as F  # noqa: E402
from test_go2_g0 import fake_go2_wm  # noqa: E402

H, FC, SPAN = 32, 24, 25
TILT30 = [np.sin(np.radians(30)), 0.0, -np.cos(np.radians(30))]


def write_segments(root, specs, seed=0):
    """specs: [(rows, kind)] with kind walk / fall / recovery@R (30 deg for 10 rows from R) / fallrec@R."""
    rng = np.random.default_rng(seed)
    root.mkdir()
    lines = []
    for k, (n, kind) in enumerate(specs):
        x = rng.normal(size=(n, 45 + 12 + 8 + 1)).astype(np.float32)
        x[:, 6:9] = [0.0, 0.0, -1.0]
        x[:, 57:65] = rng.random((n, 8)) < 0.5
        x[:, -1] = 0.0
        if "@" in kind:
            R = int(kind.split("@")[1])
            x[R:R + 10, 6:9] = TILT30
        if kind.startswith("fall"):
            x[-1, -1] = 1.0
        np.savetxt(root / f"s{k}.csv", x, delimiter=",")
        lines.append(f"s{k},{n},{n},1")
    (root / "manifest.csv").write_text("name,steps,rows,num_envs\n" + "\n".join(lines) + "\n")
    return [f"s{k}" for k in range(len(specs))]


def windows_and_events(root):
    segs, _, _ = F.read_segments(root, 45, 12, 0, 8, 1)
    z = lambda d: torch.zeros(1, 1, d)
    o = lambda d: torch.ones(1, 1, d)
    elig = F.build_segment_windows(segs, 45, 12, 8, 1, H, FC, "cpu", z(45), o(45), z(12), o(12), lazy=True, skip_short=[])
    ev, rows = hp.event_rows(segs, H + FC)
    return segs, elig, ev, hp.event_mask(elig.starts.numpy(), ev, rows, H, FC, SPAN)


def test_event_windows_are_the_declared_ones(tmp_path):
    # walk 200 (none) | fall 120 | recovery at R = 100 in 200 rows | short 30 (no window) | a falling episode that also
    # tilts (a fall, never a recovery) | a crossing at R = 40 (< 50 rows below: none) | crossing with < 25 rows after
    specs = [(200, "walk"), (120, "fall"), (200, "rec@100"), (30, "fall"), (150, "fallrec@60"), (200, "rec@40"), (130, "rec@110")]
    write_segments(tmp_path / "seg", specs)
    _, elig, ev, mask = windows_and_events(tmp_path / "seg")
    assert [len(ev["fall"]), len(ev["recovery"])] == [2, 1]
    assert ev["recovery"][0][1] == 100
    starts = elig.starts.numpy()
    per_seg, off = [], 0
    for n, _ in specs:
        if n < H + FC:
            continue
        sel = (starts >= off) & (starts < off + n)
        per_seg.append(int(mask[sel].sum()))
        off += n
    # fall of 120: last target rows e in [95, 119] = 25; recovery R = 100: e in [76, 123] = 48; fall of 150: 25
    assert per_seg == [0, 25, 48, 25, 0, 0]


def old_draw(gen, sizes, startup_p, n_standard, batch, heads):
    """go2_t16_horizon_pilot.draw at 280c0ae (the T16 / T23 refit sampler), copied verbatim."""
    g = None
    if sizes is not None and torch.rand(1, generator=gen).item() < startup_p:
        g = int(torch.multinomial(sizes, 1, generator=gen).item())
    n = n_standard if g is None else int(sizes[g].item())
    ids = torch.randint(0, n, (batch,), generator=gen)
    boot = [torch.randint(0, batch, (batch,), generator=gen) for _ in range(heads)]
    return g, ids, boot


def test_ordinary_arm_draw_is_unchanged():
    sizes = torch.tensor([30.0, 70.0])
    a, b = torch.Generator().manual_seed(5), torch.Generator().manual_seed(5)
    for _ in range(50):
        x, y = hp.draw(a, sizes, 0.3, 1000, 64, 5), old_draw(b, sizes, 0.3, 1000, 64, 5)
        assert x[0] == y[0] and torch.equal(x[1], y[1]) and all(torch.equal(u, v) for u, v in zip(x[2], y[2]))


@pytest.mark.parametrize("K", [5.0, 10.0])
def test_weighted_draw_has_the_declared_odds(K):
    N, f = 20_000, 0.03
    is_event = np.zeros(N, bool)
    is_event[np.random.default_rng(1).choice(N, int(f * N), replace=False)] = True
    ev_t = torch.from_numpy(is_event)
    cdf = torch.cumsum(torch.where(ev_t, K, 1.0).double(), 0)
    gen = torch.Generator().manual_seed(11)
    hits = tot = 0
    for _ in range(200):
        _, ids, _ = hp.draw(gen, None, 0.0, N, 2048, 5, cdf)
        assert int(ids.min()) >= 0 and int(ids.max()) < N
        hits += int(ev_t[ids].sum())
        tot += len(ids)
    s = hits / tot
    odds = (s / (1 - s)) / (f / (1 - f))
    assert abs(odds / K - 1) < 0.05, (s, odds)               # 409,600 draws: sd of the odds ratio ~1.3 %
    assert abs(s - K * f / (K * f + 1 - f)) < 0.01
    gen = torch.Generator().manual_seed(11)                   # the uniform draw keeps the natural share
    u = sum(int(ev_t[hp.draw(gen, None, 0.0, N, 2048, 5)[1]].sum()) for _ in range(100)) / (100 * 2048)
    assert abs(u - f) < 0.005


def run_fit(tmp_path, tag, data, startup, norm, init, weight=None):
    out = tmp_path / tag / "wm.pt"
    sys.argv = ["x", "--data", str(data), "--startup-segments", str(startup), "--norm", str(norm), "--init", str(init),
                "--output", str(out), "--forecast", str(FC), "--iterations", "3", "--num-mini-batches", "3",
                "--mini-batch-size", "16", "--lr", "1e-3", "--seed", "11", "--device", "cpu", "--log-interval", "1"]
    if weight is not None:
        sys.argv += ["--event-weight", str(weight)]
    hp.main()
    return out, json.loads(Path(str(out) + ".pilot.json").read_text())


def test_pair_keeps_stop_layers_bit_identical(tmp_path):
    data = tmp_path / "segments"
    names = write_segments(data, [(200, "walk"), (120, "fall"), (200, "rec@100"), (60, "fall")])
    (tmp_path / "startup.json").write_text(json.dumps({"segments": names}))
    stats = dict(state_mean=np.zeros(45, np.float32), state_std=np.ones(45, np.float32),
                 action_mean=np.zeros(12, np.float32), action_std=np.ones(12, np.float32))
    np.savez(tmp_path / "norm.npz", **stats)
    init = fake_go2_wm(tmp_path / "init.pt", stats)
    ref = torch.load(init, map_location="cpu", weights_only=False)["system_dynamics_state_dict"]
    oa, ja = run_fit(tmp_path, "A", data, tmp_path / "startup.json", tmp_path / "norm.npz", init)
    ob, jb = run_fit(tmp_path, "B", data, tmp_path / "startup.json", tmp_path / "norm.npz", init, weight=10)
    for k in ("starts_sha256", "startup_sha256", "standard_windows", "startup_p", "event_windows", "event_mask_sha256",
              "iterations", "num_mini_batches", "mini_batch_size", "lr", "forecast", "seed", "norm_sha256", "init_sha256"):
        assert ja[k] == jb[k], k
    assert ja["event_weight"] is None and jb["event_weight"] == 10
    assert ja["draws_sha256"] != jb["draws_sha256"]
    assert jb["event_share_realized"] > ja["event_share_natural"]
    for o, j in ((oa, ja), (ob, jb)):
        sd = torch.load(o, map_location="cpu", weights_only=False)["system_dynamics_state_dict"]
        aux = [k for k in ref if k.startswith(hp.AUX_PREFIXES)]
        assert aux and all(torch.equal(sd[k], ref[k]) for k in aux)           # stop layers bit-identical to the init
        assert j["aux_sha256"] == hp.aux_digest(ref)
        assert any(not torch.equal(sd[k], ref[k]) for k in ref if k.startswith("state_heads."))   # the dynamics moved
