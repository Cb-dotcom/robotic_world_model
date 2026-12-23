"""Step C trainer (23 Dec 2026): the defaults give the old model bit for bit, both window holes close, the arms read the
same rows per update, one backward per head gives the same gradient, lazy start data gives the same batches, and the
predicted spread can be sampled in imagination (CPU, synthetic data)."""
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

MB = Path(__file__).resolve().parents[2]
for p in (str(MB), str(MB / "analysis"), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

pytest.importorskip("rsl_rl.modules")
torch = pytest.importorskip("torch")

import fit_world_model_go2_pilot_segments as F  # noqa: E402
import go2_t16_horizon_pilot as hp  # noqa: E402
from test_go2_g0 import fake_go2_wm  # noqa: E402
from test_go2_t25_fit_pair import write_segments  # noqa: E402
from test_offline_contract import _experiment  # noqa: E402

H, OLD = 32, "e69441f"                                    # the commit before the step C options
LENGTHS = [(200, "walk"), (120, "fall"), (90, "fall"), (47, "fall"), (20, "fall"), (150, "rec@100"), (300, "walk")]
IDENT = (torch.zeros(1, 1, 45), torch.ones(1, 1, 45), torch.zeros(1, 1, 12), torch.ones(1, 1, 12))
FITS = MB / "step_c_fits.sh"


def options(arm, **env):
    """The options the launcher really gives to an arm."""
    return subprocess.run(["bash", str(FITS), "options", arm], capture_output=True, text=True, check=True, env=dict(os.environ, **env)).stdout.split()


TODAY, MIXED, CLOSED = (options(a) for a in ("today", "mixed", "closed"))


@pytest.fixture(scope="module")
def pool(tmp_path_factory):
    d = tmp_path_factory.mktemp("pool")
    names = write_segments(d / "segments", LENGTHS)
    (d / "startup.json").write_text(json.dumps({"segments": names}))
    stats = dict(state_mean=np.zeros(45, np.float32), state_std=np.ones(45, np.float32),
                 action_mean=np.zeros(12, np.float32), action_std=np.ones(12, np.float32))
    np.savez(d / "norm.npz", **stats)
    fake_go2_wm(d / "init.pt", stats)
    return d


def fit(pool, out, extra=(), module=hp, its=2, mbs=3, batch=16, load=True):
    sys.argv = ["x", "--data", str(pool / "segments"), "--startup-segments", str(pool / "startup.json"), "--norm",
                str(pool / "norm.npz"), "--init", str(pool / "init.pt"), "--output", str(out / "wm.pt"), "--forecast", "24",
                "--iterations", str(its), "--num-mini-batches", str(mbs), "--mini-batch-size", str(batch), "--lr", "1e-3",
                "--seed", "7", "--device", "cpu", "--log-interval", "1", *extra]
    module.main()
    return (torch.load(out / "wm.pt", map_location="cpu", weights_only=False)["system_dynamics_state_dict"] if load else None,
            json.loads((out / "wm.pt.pilot.json").read_text()))


@pytest.mark.parametrize("extra", [[], ["--event-weight", "5"]], ids=["uniform", "weighted"])
def test_defaults_equal_the_old_script(pool, tmp_path, extra):
    show = subprocess.run(["git", "-C", str(MB), "show", f"{OLD}:./go2_t16_horizon_pilot.py"], capture_output=True, text=True)
    if show.returncode:
        pytest.skip(f"commit {OLD} is not in this repository")
    (tmp_path / "old_pilot.py").write_text(show.stdout)
    spec = importlib.util.spec_from_file_location("old_pilot", tmp_path / "old_pilot.py")
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    w0, j0 = fit(pool, tmp_path / "old", extra, module=old)
    w1, j1 = fit(pool, tmp_path / "new", extra)
    assert all(torch.equal(w0[k], w1[k]) for k in w0)
    same = set(j0) - {"wall_s", "s_per_it", "log", "script_sha256"}
    assert {k: j0[k] for k in same} == {k: j1[k] for k in same}


def test_group_starts_are_the_builders_windows(tmp_path):
    write_segments(tmp_path / "s", LENGTHS)
    segs = F.read_segments(tmp_path / "s", 45, 12, 0, 8, 1)[0]
    build = lambda f: F.build_segment_windows(segs, 45, 12, 8, 1, H, f, "cpu", *IDENT, lazy=True, skip_short=[])
    store = build(1)
    for f in (1, 4, 8, 24):
        want, got = build(f), F.LazyWindows(store.flat, hp.group_starts(store, segs, H, 1, f), H + f)
        assert want.shape == got.shape
        assert torch.equal(want[torch.arange(want.shape[0])], got[torch.arange(got.shape[0])])
    # several environments per file and a termination inside a block: the builder's rule, too
    x = np.random.default_rng(0).normal(size=(3 * 80, 66)).astype(np.float32)
    x[:, -1] = 0
    x[80 + 60, -1] = 1
    segs = [("a", 80, x, 3), ("b", 34, x[:34], 1)]
    store = build(1)
    for f in (1, 8, 24):
        want, got = build(f), F.LazyWindows(store.flat, hp.group_starts(store, segs, H, 1, f), H + f)
        assert torch.equal(want[torch.arange(want.shape[0])], got[torch.arange(got.shape[0])])


def reach(n, groups, startup_forecast):
    """(the last row is a target, rows from the last recorded input to the last row) for one fall episode of n rows."""
    x = np.zeros((n, 66), np.float32)
    x[:, 0], x[-1, -1] = np.arange(n), 1
    segs, seen = [("s", n, x, 1)], []
    if n >= H + groups[0]:
        store = F.build_segment_windows(segs, 45, 12, 8, 1, H, groups[0], "cpu", *IDENT, lazy=True)
        seen += [(H, F.LazyWindows(store.flat, hp.group_starts(store, segs, H, groups[0], f), H + f)) for f in groups]
    seen += [(h, w) for (h, _), w in F.build_startup_groups(segs, ["s"], 45, 12, H, startup_forecast, "cpu", *IDENT).items()]
    rows = [(h, w[torch.arange(w.shape[0])][:, :, 0]) for h, w in seen if w.shape[0]]
    return any((r[:, h:] == n - 1).any() for h, r in rows), n - 1 - int(max(r[:, :h].max() for h, r in rows))


def test_both_holes_close_for_every_length():
    lengths = range(3, 90)
    cfg = lambda arm: ([int(x) for x in arm[1].split(",")], int(arm[3]))
    today = {n: reach(n, *cfg(TODAY)) for n in lengths}
    assert [n for n in lengths if not today[n][0]] == list(range(40, 56)) and today[89][1] == 24
    assert "--reach-fall" in CLOSED and cfg(CLOSED) == ([1, 4, 8, 24], 8)
    assert all(reach(n, *cfg(CLOSED)) == (True, 1) for n in lengths)


def test_launcher_models_2_and_3_differ_only_in_reach_fall(tmp_path):
    assert CLOSED == MIXED + ["--reach-fall"] and options("3w") == CLOSED + ["--event-weight", "24"]
    assert options("4", SHARE="0.05") == options("5", SHARE="0.05") == CLOSED + ["--fall-share", "0.05"]
    text = FITS.read_text()
    assert "ARMS=${ARMS:-today mixed closed 3w}" in text                                # the extra arms never run by default
    bad = tmp_path / "bad.sh"
    bad.write_text(text.replace('echo "$mixed --reach-fall";;', 'echo "--forecast-groups 1,4,8,24 --startup-forecast 24 --reach-fall";;'))
    r = subprocess.run(["bash", str(bad), "fit"], capture_output=True, text=True)
    assert r.returncode == 1 and "differ only in --reach-fall" in r.stdout


def test_counts_equal_a_recount_and_draws_only_draws_the_same(pool, tmp_path, monkeypatch):
    """Falls per group: the recorded numbers against the rows that the loss gets; --draws-only gives the same record."""
    seen, real = [], F.LazyWindows.__getitem__
    monkeypatch.setattr(F.LazyWindows, "__getitem__", lambda self, ids: (lambda b: (seen.append(b), b)[1])(real(self, ids)))
    extra = CLOSED + ["--event-weight", "5"]
    _, a = fit(pool, tmp_path / "a", extra, its=3, mbs=10, batch=16)
    rows = torch.cat([b[:, -1] for b in seen])
    falls = rows[rows[:, -1] > 0.5]
    assert sum(t["fall_rows"] for t in a["groups"].values()) == len(falls) > 0
    assert a["different_falls"] == len(torch.unique(falls[:, 10])) and a["pool_falls"] == 4
    csv = pd.read_csv(tmp_path / "a/wm.pt.falls.csv").set_index("name")
    assert csv["rows"].to_dict() == {f"s{k}": n for k, (n, kind) in enumerate(LENGTHS) if kind == "fall"}
    for k, t in a["groups"].items():
        assert csv[f"drawn_{k}"].sum() == t["fall_rows"] and (csv[f"drawn_{k}"] > 0).sum() == t["different_falls"]
        assert t["target_rows"] == t["rows"] - 32 * t["windows"] or k == "startup"
    assert (csv[[f"windows_{f}" for f in (1, 4, 8, 24)]].values == [[n >= 32 + f for f in (1, 4, 8, 24)] for n in csv["rows"]]).all()
    n = csv["rows"].values
    assert (csv["windows_startup"].values == np.clip(np.minimum(n - 1, 31) - np.maximum(n - 8, 1) + 1, 0, None)).all()
    (tmp_path / "b").mkdir()
    sys.argv = [*sys.argv[:sys.argv.index("--output")], "--output", str(tmp_path / "b/wm.pt"), *sys.argv[sys.argv.index("--output") + 2:], "--draws-only"]
    hp.main()
    b = json.loads((tmp_path / "b/wm.pt.pilot.json").read_text())
    assert not (tmp_path / "b/wm.pt").exists() and b["draws_sha256"] == a["draws_sha256"]
    assert (tmp_path / "b/wm.pt.falls.csv").read_text() == (tmp_path / "a/wm.pt.falls.csv").read_text()
    drop = lambda g: {k: v for k, v in g.items() if k not in ("mean_loss", "mean_grad_norm")}
    assert {k: drop(g) for k, g in a["groups"].items()} == {k: drop(g) for k, g in b["groups"].items()}


def test_equal_target_rows_and_equal_fall_share(pool, tmp_path):
    big = dict(its=20, mbs=20, batch=64)
    run = lambda name, extra, p=pool: fit(p, tmp_path / name, extra + ["--draws-only"], **big, load=False)[1]
    mixed, eq, w3 = run("mixed", MIXED), run("eq", options("today_eq")), run("w3", options("3w"))
    std = lambda j: sum(t["target_rows"] for k, t in j["groups"].items() if k != "startup")
    assert abs(std(eq) / std(mixed) - 1) < 0.02 and all(
        eq["groups"]["startup"][k] == mixed["groups"]["startup"][k] for k in ("updates", "rows", "target_rows"))
    other = tmp_path / "other"                                       # another pool: more walking, other falls
    other.mkdir()
    names = write_segments(other / "segments", [(400, "walk"), (150, "fall"), (80, "fall"), (170, "rec@90")], seed=3)
    (other / "startup.json").write_text(json.dumps({"segments": names}))
    for f in ("norm.npz", "init.pt"):
        (other / f).write_bytes((pool / f).read_bytes())
    w4 = run("w4", options("4", SHARE=repr(w3["fall_share_expected"])), other)
    assert w4["event_weight"] != 24 and w4["fall_share_expected"] == pytest.approx(w3["fall_share_expected"], rel=1e-9)
    got = lambda j: sum(t["fall_windows"] for t in j["groups"].values()) / j["standard_draws"]
    for j in (w3, w4):
        assert got(j) == pytest.approx(j["fall_share_expected"], rel=0.05)
    with pytest.raises(SystemExit, match="not reachable"):
        run("w5", options("4", SHARE="0.999"), other)


def test_arms_are_fair_and_the_shares_are_logged(pool, tmp_path):
    B, its, mbs = 64, 4, 5
    runs = {k: fit(pool, tmp_path / k, e, its=its, mbs=mbs, batch=B)[1] for k, e in dict(today=TODAY, mixed=MIXED, closed=CLOSED).items()}
    budget = B * (H + 24)
    for r in runs.values():
        assert sum(t["updates"] for t in r["groups"].values()) == its * mbs
        for t in r["groups"].values():
            assert t["updates"] * (budget - 56) < t["rows"] <= t["updates"] * budget or t["updates"] == 0
        for k in ("updates_share", "rows_share", "target_rows_share"):
            assert abs(sum(t[k] for t in r["groups"].values()) - 1) < 1e-9
        assert r["startup_p"] == runs["today"]["startup_p"]
        assert r["startup_minibatches"] == r["groups"]["startup"]["updates"] == runs["today"]["startup_minibatches"] > 0
    assert runs["today"]["starts_sha256"] == runs["mixed"]["starts_sha256"] != runs["closed"]["starts_sha256"]
    assert runs["mixed"]["groups"]["1"]["updates"] == runs["closed"]["groups"]["1"]["updates"] > 0
    assert runs["mixed"]["groups"]["1"]["fall_rows"] == 0 < runs["closed"]["groups"]["1"]["fall_rows"]
    # falls of 120, 90 and 47 rows: every group holds one window per fall that ends on it, if the episode is long enough
    assert runs["closed"]["group_windows"]["1"] == sum(max(n - 32, 0) for n, _ in LENGTHS)
    assert runs["closed"]["group_windows"]["24"] == runs["today"]["group_windows"]["24"]
    with pytest.raises(SystemExit, match="longest equal"):
        fit(pool, tmp_path / "bad", ["--forecast-groups", "1,8"])


@pytest.mark.parametrize("name", ["t15_rec_1203", "T15-rec", "anymal_holdout"])
def test_sealed_paths_are_refused(pool, tmp_path, name):
    real = tmp_path / "logs" / name
    real.mkdir(parents=True)
    (tmp_path / "link").symlink_to(real)                            # the resolved path counts, not the link's name
    with pytest.raises(SystemExit, match="sealed holdout"):
        fit(pool, tmp_path / "out", ["--data", str(tmp_path / "link")])


def test_backward_per_head_gives_the_same_gradient(pool, tmp_path, monkeypatch):
    grads, clip = [], torch.nn.utils.clip_grad_norm_
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_",
                        lambda ps, m: (grads.append([p.grad.clone() for p in ps]), clip(ps, m))[1])
    for name, extra in (("all", []), ("one", ["--backward-per-head"])):
        fit(pool, tmp_path / name, CLOSED + extra, its=1, mbs=1, batch=32)
    a, b = grads
    flat = lambda g: torch.cat([x.flatten() for x in g])
    rel = float((flat(a) - flat(b)).norm() / flat(a).norm())
    worst = max(float((x - y).norm() / x.norm().clamp(min=1e-12)) for x, y in zip(a, b))
    print(f"relative gradient difference {rel:.2e}, worst tensor {worst:.2e}")
    assert rel < 1e-6 and flat(a).norm() > 0


def test_lazy_start_data_gives_identical_batches(tmp_path):
    exp, _, _, cfg = _experiment(tmp_path, legacy=False)
    rows = np.random.default_rng(1).normal(size=(700, 66)).astype(np.float32)
    rows[:, -1] = 0
    rows[[0, 41, 90, 91, 300, 339, 500, 699], -1] = 1                # row 0 too: the old rule does not see that one
    (tmp_path / "bank").mkdir()
    for i in range(2):
        pd.DataFrame(rows[350 * i:350 * (i + 1)]).to_csv(tmp_path / "bank" / f"state_action_data_{i}.csv", header=False, index=False)
    dc = dict(cfg.data_config.to_dict(), dataset_root=str(tmp_path), dataset_folder="bank", file_data_size=350,
              batch_data_size=700, num_eval_trajectories=2, num_visualizations=0, len_eval_trajectory=32)
    out = []
    for lazy in (False, True):
        exp.data_file_idx, exp.env.init_dataset = 0, None
        torch.manual_seed(3)
        exp.prepare_data(**dc, lazy_start_data=lazy)
        ds = exp.dataset
        out.append((len(ds), [ds.sample_batch(50, normalized=n) for n in (True, False, True)], ds[torch.arange(len(ds))],
                    torch.rand(1)))
    (n0, b0, w0, r0), (n1, b1, w1, r1) = out
    assert n0 == n1 > 0 and torch.equal(r0, r1)
    assert all(torch.equal(x, y) for p, q in zip(b0, b1) for x, y in zip(p, q))
    assert all(torch.equal(x, y) for x, y in zip(w0, w1))
    assert isinstance(ds.state_data, F.LazyWindows) and ds.state_data.flat.shape == (700, 45)


def test_sampled_states_use_the_driving_heads_spread(tmp_path, monkeypatch):
    from envs.base import BaseEnv
    monkeypatch.setattr(BaseEnv, "sample_states", True)
    exp, _, _, _ = _experiment(tmp_path, legacy=False)
    hp.open_spread(exp.system_dynamics, 0.5)
    ns, na, ids = torch.randn(2, H, 45), torch.randn(2, H, 12), torch.tensor([3, 1]).view(1, 2, 1)
    stats = exp.normalization_contract.statistics
    seen = {}
    with torch.inference_mode():
        exp.env.prepare_imagination()
        exp.env.get_imagination_observation(ns, na)
        sd = exp.system_dynamics
        a = torch.full((2, 12), 0.3)
        xa = torch.cat([na[:, 1:], ((a - stats["action_mean"]) / stats["action_std"])[:, None]], 1)
        sd.reset()
        x = sd.state_base(ns, xa)
        mean, spread = (torch.stack([sd.state_heads[h](x[[e]], ns[[e]])[k][0] for e, h in enumerate((3, 1))]) for k in (0, 1))
        sd.reset()
        exp.env.system_dynamics_model_ids = ids.clone()
        parse = exp.env._parse_imagination_states
        monkeypatch.setattr(exp.env, "_parse_imagination_states", lambda raw: (seen.update(raw=raw.clone()), parse(raw))[1])
        torch.manual_seed(11)
        exp.env.imagination_step(a, ns, na)
        other = seen["raw"]
        exp.env.prepare_imagination()
        exp.env.get_imagination_observation(ns, na)
        sd.reset()
        exp.env.system_dynamics_model_ids = ids.clone()
        torch.manual_seed(12)
        exp.env.imagination_step(a, ns, na)
        assert (seen["raw"] != other).any(1).all()                                    # two futures from one start
        seen["raw"] = other
        torch.manual_seed(11)
        want = (mean + spread * torch.randn(2, 45)) * stats["state_std"] + stats["state_mean"]
    assert float(spread.min()) > 1e-3 and torch.allclose(seen["raw"], want, atol=1e-5)


def test_spread_training_switch(pool, tmp_path):
    ref = torch.load(pool / "init.pt", weights_only=False)["system_dynamics_state_dict"]
    w, j = fit(pool, tmp_path / "nll", CLOSED + ["--state-loss", "gaussian_nll", "--open-spread", "1.0"])
    assert set(w) == set(ref) and j["state_loss"] == "gaussian_nll" and math.isfinite(j["groups"]["1"]["mean_loss"])
    upper = w["state_heads.0.state_min_logstd"] + w["state_heads.0.state_log_delta_logstd"].exp()
    before = ref["state_heads.0.state_min_logstd"] + ref["state_heads.0.state_log_delta_logstd"].exp()
    assert (before == -4).all() and upper.abs().max() < 0.1          # the limit std exp(-4) = 0.018 is now about 1
    with pytest.raises(SystemExit, match="lower limit"):
        fit(pool, tmp_path / "low", ["--open-spread", "0.001"])


@pytest.fixture(scope="module")
def marked(tmp_path_factory):
    """Pool whose raw rows name themselves: state 0 = action 1 = segment number, state 1 = action 0 = row number. Its
    normalizer is not the identity, so a row that is shifted, mixed or normalized twice does not read back."""
    d = tmp_path_factory.mktemp("marked")
    names = write_segments(d / "segments", LENGTHS)
    for k, name in enumerate(names):
        x = np.loadtxt(d / "segments" / f"{name}.csv", delimiter=",")
        x[:, 0] = x[:, 46] = k
        x[:, 1] = x[:, 45] = np.arange(len(x))
        np.savetxt(d / "segments" / f"{name}.csv", x, delimiter=",")
    (d / "startup.json").write_text(json.dumps({"segments": names}))
    stats = dict(state_mean=np.full(45, 3, np.float32), state_std=np.full(45, 0.125, np.float32),
                 action_mean=np.full(12, -5, np.float32), action_std=np.full(12, 0.25, np.float32))
    np.savez(d / "norm.npz", **stats)
    fake_go2_wm(d / "init.pt", stats)
    return d


def test_every_batch_of_every_arm_holds_the_right_rows(marked, tmp_path, monkeypatch):
    """Reads what the loss really gets, through main(): consecutive rows of one episode, state and action of the same row,
    normalized once, startup windows from the reset row; and how near the recorded input comes to a fall in each arm."""
    seen, L = [], np.array([n for n, _ in LENGTHS])
    fall = np.array([kind == "fall" for _, kind in LENGTHS])

    def loss(self, head, s, a):                       # no forward pass: only the batch matters here
        seen.append((self.history_horizon, s.clone(), a.clone()))
        zero = torch.zeros(())
        return sum(p.sum() for p in head.parameters()) * 0, zero, zero, zero
    monkeypatch.setattr(F.SystemDynamicsEnsemble, "compute_state_loss", loss)
    plan, gap = {}, {}
    for arm, extra in dict(today=TODAY, mixed=MIXED, closed=CLOSED).items():
        seen.clear()
        fit(marked, tmp_path / arm, extra, its=4, mbs=50, batch=64)
        plan[arm], gap[arm], ends = [], {}, set()
        for h, s, a in seen[::5]:                                    # five heads per update
            seg, row = s[..., 0] * 0.125 + 3, s[..., 1] * 0.125 + 3
            assert torch.equal(a[..., 1] * 0.25 - 5, seg) and torch.equal(a[..., 0] * 0.25 - 5, row)
            assert (seg == seg[:, :1]).all() and torch.equal(row, row[:, :1] + torch.arange(row.shape[1]))
            seg, row = seg[:, 0].long().numpy(), row.long().numpy()
            left = L[seg] - 1 - row[:, h - 1]                        # rows from the last recorded input to the last row
            assert (row[:, -1] <= L[seg] - 1).all() and (left >= 1).all()
            if h < H:
                assert (row[:, 0] == 0).all()
            elif fall[seg].any():
                f = row.shape[1] - H
                gap[arm][f] = min(gap[arm].get(f, 99), int(left[fall[seg]].min()))
            ends |= {int(L[k]) for k in seg[row[:, -1] == L[seg] - 1] if fall[k]}
            plan[arm].append((h, row.shape[1] - h) if h < H else None)
        assert ends == ({120, 90, 47, 20} if arm == "closed" else {120, 90, 20})      # hole 2: the fall of 47 rows
    assert gap["today"] == {24: 24} and gap["mixed"] == {1: 24, 4: 24, 8: 24, 24: 24}
    assert gap["closed"] == {1: 1, 4: 4, 8: 8, 24: 24}                                 # hole 1
    assert plan["today"] == plan["mixed"] == plan["closed"]                            # the same startup updates everywhere


def test_targets_and_later_actions_never_reach_a_prediction(tmp_path):
    exp, _, _, _ = _experiment(tmp_path, legacy=False)
    sd, out = exp.system_dynamics, []
    head, forward = sd.state_heads[0], sd.state_heads[0].forward           # the loss calls head.forward: no hook sees it
    head.forward = lambda x, s: (lambda y: (out.append(y[0].detach().clone()), y)[1])(forward(x, s))

    def means(f, change=lambda s, a: None):
        torch.manual_seed(1)
        s, a = torch.randn(3, H + f, 45), torch.randn(3, H + f, 12)
        change(s, a)
        out.clear()
        torch.manual_seed(2)
        sd.history_horizon = H
        sd.state_base.reset()
        sd.compute_state_loss(head, s, a)
        return torch.stack(out)
    for f in (1, 4, 24):
        base = means(f)
        assert len(base) == f and torch.equal(base, means(f, lambda s, a: s[:, H:].fill_(9.0)))       # recorded targets
        assert not torch.equal(base[0], means(f, lambda s, a: s[:, H - 1].fill_(9.0))[0])             # the last input counts
        last = means(f, lambda s, a: a[:, -1].fill_(9.0))
        assert torch.equal(base[:-1], last[:-1]) and not torch.equal(base[-1], last[-1])              # row t's own action only
