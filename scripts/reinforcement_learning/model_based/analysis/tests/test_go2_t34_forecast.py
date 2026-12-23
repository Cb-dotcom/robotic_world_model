"""Rule 1 forecast readout on made-up launches (numpy only on the laptop: a small stand-in for torch drives the real
go2_g0_replay.rollouts and go2_d2_qualify loader; with torch installed the real one is used)."""
import hashlib, importlib.util, json, math, sys, types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import go2_t34_forecast as f  # noqa: E402

BIAS_B, BIAS_C, BIAS_O = 0.08, 0.04, 0.10                       # deg per step
opened = []
sys.addaudithook(lambda e, a: opened.append(str(a[0])) if e in ("open", "os.listdir", "os.scandir") else None)


class T(np.ndarray):
    """The few tensor methods rollouts() calls."""
    def view(self, *s): return self.reshape(*s) if s and isinstance(s[0], int) else np.ndarray.view(self, *s)
    def to(self, *_): return self
    def cpu(self): return self
    def numpy(self): return np.asarray(self)
    def unsqueeze(self, d): return np.expand_dims(self, d).view(T)
    def repeat(self, n): return np.tile(np.asarray(self), n).view(T)


def fake_torch():
    m, w = types.ModuleType("torch"), lambda x: np.asarray(x).view(T)
    m.no_grad = lambda: (lambda fn: fn)
    m.from_numpy, m.arange = w, lambda n, device=None: w(np.arange(n))
    m.stack, m.sigmoid = lambda xs: w(np.stack(xs)), lambda x: w(1 / (1 + np.exp(-x)))
    m.set_num_threads = lambda n: None
    return m


@pytest.fixture(scope="module", autouse=True)
def torch_or_stand_in():
    if importlib.util.find_spec("torch"):
        yield
        return
    sys.modules["torch"] = fake_torch()
    yield
    for k in ("torch", "go2_d2_qualify", "go2_g0_replay"):
        sys.modules.pop(k, None)


def grav(t):
    t = np.radians(t)
    return np.stack([np.sin(t), 0 * t, -np.cos(t)], -1)


class Model:
    """tilt(next) = tilt(last state given) + last action given + the head's own bias, so after 50 fed-back steps head h is
    wrong by exactly 50 x bias_h; teacher forcing, swapped heads or shifted actions give another number."""
    def __init__(self, bias):
        head = lambda b: lambda base, xs: (self.out(base + b), None, None)
        stop = lambda base, xs: (None, None, self.out(base)[:, :1] * 0)
        self.state_heads, self.auxiliary_heads = [head(b) for b in bias], [stop] * len(bias)

    def state_base(self, xs, xa):
        s = xs.numpy()[:, -1, 6:9].astype(np.float64)
        return np.degrees(np.arctan2(s[:, 0], -s[:, 2])) + xa.numpy()[:, -1, 0]

    auxiliary_base = state_base

    @staticmethod
    def out(t):
        import torch
        x = np.zeros((len(t), 45), np.float32)
        x[:, 6:9] = grav(t)
        return torch.from_numpy(x)

    def reset(self):
        pass


def probe(path, seed, episodes=((200, "t"), (150, "f"), (82, "t"), (81, "t"), (60, None))):
    """2 envs; tilt(r) = tilt(r - 1) + action(r) in time-outs. In a fall the action is unrelated (a used fall would show)."""
    rng, n = np.random.default_rng(seed), sum(x for x, _ in episodes)
    ns, st = np.zeros((n, 2, 45), np.float32), np.zeros((n, 2, 45), np.float32)
    act = np.zeros((n, 2, 12), np.float32)
    term, tout = np.zeros((n, 2), bool), np.zeros((n, 2), bool)
    for e in range(2):
        r = 0
        for length, kind in episodes:
            tl = 20 + 5 * np.sin(np.arange(length) / 7 + rng.uniform(0, 6))
            ns[r:r + length, e, 6:9] = grav(tl)
            st[r + 1:r + length, e] = ns[r:r + length - 1, e]
            act[r:r + length, e, 0] = np.r_[0, np.diff(tl)] if kind != "f" else 3.0
            if kind:
                (tout if kind == "t" else term)[r + length - 1, e] = True
            r += length
    done = term | tout
    meta = dict(schema="pre_reset_transitions_v1", verified_terminal_rows=int(done.sum()), num_envs=2, num_steps=n,
                friction_shift=dict(factor=0.3, verified=True), checkpoint_sha256="start", seed=seed)
    np.savez(path, state=st, next_state=ns, action=act, done=done, terminated=term, time_out=tout,
             termination_observation=term[..., None].astype(np.float32), metadata=json.dumps(meta))


def put(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(obj if isinstance(obj, str) else json.dumps(obj))
    return f.sha256(p)


def stage(launch, name, *rels, state="done"):
    put(launch / "status" / f"{name}.json", dict(state=state, outputs={r: f.sha256(launch / r) for r in rels}))


@pytest.fixture
def launch(tmp_path, monkeypatch):
    """A made-up T34 launch with six archived C launches in the layout of the launchers."""
    L = tmp_path / "wt" / "logs" / "p2" / "t34"
    blocks = [dict(c, launch=str(tmp_path / f"arch{c['block']}")) for c in f.t34.C_BLOCKS]
    monkeypatch.setattr(f.t34, "C_BLOCKS", blocks)
    monkeypatch.setattr(f.t34, "INPUTS", {k: (v[0], None) for k, v in f.t34.INPUTS.items()})
    monkeypatch.setattr(f, "ENVS", 2)
    monkeypatch.setattr(f, "STEPS", 573)
    root = tmp_path / "wt"
    np.savez(root.parent / "norm.npz", state_mean=np.zeros(45), state_std=np.ones(45), action_mean=np.zeros(12), action_std=np.ones(12))
    inp = dict(start_policy=dict(path="x", sha256="start"), t16_norm=dict(path=str(tmp_path / "norm.npz"), sha256=f.sha256(tmp_path / "norm.npz")),
               h24_model=dict(path="logs/h24.pt", sha256=put(root / "logs" / "h24.pt", dict(bias=[BIAS_O] * 5))))
    recs, groups = [], {}
    for c in blocks:
        k, r, A = c["block"], c["round"], Path(c["launch"])
        jit = 1 + 0.01 * k
        pj, m = A / f"record/r{r}/probe.npz", f"retrain/r{r}M/run/t19u_wm.pt"
        pj.parent.mkdir(parents=True)
        probe(pj, k)
        row = dict(sha256=f.sha256(pj), rows_checked=9, found_in_outputs=0)
        groups[f"fresh_{k}"] = row
        put(A / m, dict(bias=[BIAS_C * jit * x for x in (0, 1, 1, 1, 2)]))
        put(A / f"retrain/r{r}M/run/option1.json", dict(calibration_sha256="own", chosen_w=1))
        put(A / f"prepare/r{r}M/data/split_check.json", dict(groups=dict(probe=row)))
        stage(A, "prepare", f"prepare/r{r}M/data/split_check.json")
        stage(A, "retrain", f"retrain/r{r}M/run/option1.json")
        put(L / f"retrain/r{k}B/run/t19u_wm.pt", dict(bias=[BIAS_B * jit * jit] * 5))
        put(L / f"retrain/r{k}B/run/option1.json", dict(calibration_sha256="914", chosen_w=1))
        inp[f"c{k}_probe"], inp[f"c{k}_model"] = dict(path=str(pj), sha256=row["sha256"]), dict(path=str(A / m), sha256=f.sha256(A / m))
        recs.append(dict(block=k, source=c["source"], launch=str(A), fresh=dict(probe=row["sha256"]), model_sha256=f.sha256(A / m)))
    put(L / "launch_manifest.json", dict(head=f.HEAD, settings=dict(inventory_sha256=f.INVENTORY), inputs=inp, pythonpath=""))
    put(L / "prepare/bind.json", dict(ok=True, inventory_sha256=f.INVENTORY, records=recs))
    put(L / "prepare/pool/pool_audit.json", dict(ok=True, fresh_rows_found=0, groups=groups))
    stage(L, "prepare", "prepare/bind.json", "prepare/pool/pool_audit.json")
    stage(L, "retrain", *[f"retrain/r{k}B/run/{x}" for k in f.BLOCKS for x in ("t19u_wm.pt", "option1.json")])
    for x in ("eval/f030/cell.json", "report/report.json", "verdict/verdict.json", "status/eval.json", "status/verdict.json", "completion.json"):
        put(L / x, "TRAP: not JSON")
    real = f.lib

    def lib(pp):
        M = real(pp)
        monkeypatch.setattr(M.rp, "load_model", lambda p, n, d: (Model(json.loads(Path(p).read_text())["bias"]), 32, dict(np.load(n)), 0.0))
        return M
    monkeypatch.setattr(f, "lib", lib)
    f._launches.clear()
    yield L
    f._launches.clear()


def go(launch, out="out"):
    out = launch.parents[3] / out
    return f.main(["--launch", str(launch), "--out", str(out)]), out


def edit(p, fn, launch=None, name=None):
    """Change a JSON record; with launch and name, re-record its hash in that stage."""
    d = json.loads(p.read_text())
    fn(d)
    put(p, d)
    if launch:
        s = launch / "status" / f"{name}.json"
        edit(s, lambda x: x["outputs"].update({str(p.relative_to(launch)): f.sha256(p)}))


# ----------------------------------------------------------------------------- the whole readout

def test_values_windows_decision_and_closed_folders(launch, capsys, monkeypatch):
    order, real = [], f.value
    monkeypatch.setattr(f, "value", lambda L, m, n, eps, st: (order.append((launch.parents[3] / "out/windows.json").is_file()), real(L, m, n, eps, st))[1])
    opened.clear()
    code, out = go(launch)
    said = capsys.readouterr().out
    assert code == 0, said
    assert order == [True] * 18                                                # windows on disk before the first model
    bad = [p for p in opened if p.startswith(str(launch)) and any(x in p for x in ("eval", "report", "verdict", "completion"))]
    assert bad == [] and any("retrain/r1B" in p for p in opened)
    r = json.loads((out / "forecast.json").read_text())
    for b in r["blocks"]:
        j = 1 + 0.01 * b["block"]
        # RMS over window x head pairs: heads 0,1,1,1,2 x bias -> sqrt(7/5), not the mean head error (1)
        assert b["values"]["C"] == pytest.approx(50 * BIAS_C * j * math.sqrt(7 / 5), rel=2e-3)
        assert b["values"]["B"] == pytest.approx(50 * BIAS_B * j * j, rel=2e-3)
        assert b["values"]["original"] == pytest.approx(50 * BIAS_O, rel=2e-3)
        assert b["heads"] == 5 and b["counts"] == dict(episodes=8, falls=2, time_outs=6, windows=8, ended_by_both_flags=0)
    w = json.loads((out / "windows.json").read_text())
    # rows 32, 82, 132 of the 200-row time-out; row 32 of the 82-row one; none in the 81-row one, the fall or the tail
    assert w["1"] == [[e, a, j] for e in (0, 1) for a, j in ((0, 32), (0, 82), (0, 132), (350, 32))]
    d = [math.log(b["values"]["B"] / b["values"]["C"]) for b in r["blocks"]]
    assert r["test"]["t"] == pytest.approx(np.mean(d) / (np.std(d, ddof=1) / math.sqrt(6)))
    assert "DECISION: C predicts better" in said and "the fresh-data refit predicts the starting policy's body tilt" in said
    assert f"LIMIT: {f.LIMIT}" in said and "exploratory" in said


def test_same_windows_for_every_model(launch, monkeypatch):
    seen, real = {}, f.value
    monkeypatch.setattr(f, "value", lambda L, m, n, eps, st: (seen.setdefault(id(eps), []).append(list(st)), real(L, m, n, eps, st))[1])
    assert go(launch)[0] == 0
    assert len(seen) == 6 and all(len(v) == 3 and v[0] == v[1] == v[2] for v in seen.values())


def test_eval_paths_are_refused(launch, tmp_path):
    f._launches.add(str(launch))
    (tmp_path / "link").symlink_to(launch / "eval")
    for p in (launch / "eval/f030/cell.json", launch / "report/report.json", launch / "status/verdict.json", launch / "completion.json",
              tmp_path / "link/f030/cell.json"):
        with pytest.raises(f.Refuse):
            open(p)
    with pytest.raises(f.Refuse):
        list((launch / "verdict").iterdir())
    assert (launch / "status/retrain.json").read_text()


# ----------------------------------------------------------------------------- the decision

def table(d):
    return {k: dict(B=math.exp(x), C=1.0, original=1.0) for k, x in zip(f.BLOCKS, d)}


def test_decision_both_directions_and_limit():
    x = [0.1, 0.2, 0.3, 0.2, 0.1, 0.3]
    c, b = f.decide(table(x)), f.decide(table([-v for v in x]))
    assert c["decision"] == "C predicts better" and c["sentence"].index("fresh-data") < c["sentence"].index("old-data")
    assert b["decision"] == "B predicts better" and b["sentence"].index("old-data") < b["sentence"].index("fresh-data")
    n = f.decide(table([0.1, -0.2, 0.3, -0.1, 0.0, 0.05]))
    assert n["decision"] == "no decision" and n["sentence"] is None
    z = np.array([-1, 1, -1, 1, -1, 1]) / math.sqrt(6 / 5)                     # mean 0, sd 1: t = m x sqrt(6)
    for t, want in ((2.570, "no decision"), (2.572, "C predicts better"), (-2.570, "no decision"), (-2.572, "B predicts better")):
        assert f.decide(table(z + t / math.sqrt(6)))["decision"] == want


@pytest.mark.parametrize("m", f.MODELS)
def test_missing_value_is_partial(m):
    v = table([0.2, 0.3, 0.2, 0.3, 0.2, 0.3])
    v[4][m] = None
    r = f.decide(v)
    assert r == dict(status="PARTIAL, DESCRIPTIVE ONLY", values_present=17, values_planned=18)


def test_partial_run_prints_counts_only(launch, capsys):
    p = launch / "retrain/r3B/run/t19u_wm.pt"
    edit(p, lambda d: d.update(bias=[float("nan")] * 5), launch, "retrain")
    code, out = go(launch)
    said = capsys.readouterr().out
    assert code == 1 and "PARTIAL, DESCRIPTIVE ONLY: 17 of 18 values" in said and "PROBLEM: block 3 B" in said
    assert "DECISION" not in said and "SENTENCE" not in said and (out / "forecast.json").is_file()


def test_block_without_a_window_is_partial(launch, monkeypatch, capsys):
    real = f.windows
    monkeypatch.setattr(f, "windows", lambda b, *a: real(b, *a) if b["block"] != 2 else (real(b, *a)[0], [], dict(real(b, *a)[2], windows=0)))
    assert go(launch)[0] == 1 and "15 of 18 values" in capsys.readouterr().out


# ----------------------------------------------------------------------------- refusals (nothing written)

def wrong_model(L): put(L / "retrain/r2B/run/t19u_wm.pt", dict(bias=[9] * 5))
def wrong_c(L): put(Path(f.t34.C_BLOCKS[4]["launch"]) / "retrain/r2M/run/t19u_wm.pt", dict(bias=[9] * 5))
def wrong_probe(L): probe(Path(f.t34.C_BLOCKS[0]["launch"]) / "record/r1/probe.npz", 99)
def missing_model(L): (L / "retrain/r6B/run/t19u_wm.pt").unlink()
def not_done(L): stage(L, "retrain", state="running")
def missing_block(L): edit(L / "prepare/bind.json", lambda d: d["records"].pop(), L, "prepare")
def duplicate_block(L): edit(L / "prepare/bind.json", lambda d: d["records"].__setitem__(5, d["records"][4]), L, "prepare")
def wrong_commit(L): edit(L / "launch_manifest.json", lambda d: d.update(head="0" * 40))
def wrong_inventory(L): edit(L / "prepare/bind.json", lambda d: d.update(inventory_sha256="0" * 64), L, "prepare")
def unrecorded_bind(L): edit(L / "prepare/bind.json", lambda d: d.update(note="changed later"))


def shared_model(L):
    p = L / "retrain/r2B/run/t19u_wm.pt"
    p.write_bytes((L / "retrain/r1B/run/t19u_wm.pt").read_bytes())
    edit(L / "status/retrain.json", lambda d: d["outputs"].update({"retrain/r2B/run/t19u_wm.pt": f.sha256(p)}))


def probe_was_fitted(L):
    A = Path(f.t34.C_BLOCKS[0]["launch"])
    edit(A / "prepare/r1M/data/split_check.json", lambda d: d["groups"]["probe"].update(found_in_outputs=3), A, "prepare")


def probe_was_calibration(L):
    A = Path(f.t34.C_BLOCKS[0]["launch"])
    edit(A / "retrain/r1M/run/option1.json", lambda d: d.update(calibration_sha256=f.sha256(A / "record/r1/probe.npz")), A, "retrain")


@pytest.mark.parametrize("break_it, why", [
    (wrong_model, "sha256"), (wrong_c, "sha256"), (wrong_probe, "sha256"), (missing_model, "no file"), (not_done, "not all six B"),
    (missing_block, "each once"), (duplicate_block, "each once"), (wrong_commit, "launch commit"), (wrong_inventory, "inventory"),
    (unrecorded_bind, "bind.json"), (shared_model, "share a model"), (probe_was_fitted, "premise fails"),
    (probe_was_calibration, "stop calibration on the probe")], ids=lambda x: getattr(x, "__name__", ""))
def test_refusals(launch, capsys, break_it, why):
    break_it(launch)
    code, out = go(launch)
    said = capsys.readouterr().out
    assert code == 2 and "REFUSED" in said and why in said and not out.exists()


def test_wrong_friction_and_output_places_refused(launch, monkeypatch, capsys):
    monkeypatch.setattr(f, "FRICTION", 1.0)
    assert go(launch)[0] == 2 and "not a verified" in capsys.readouterr().out
    assert f.main(["--launch", str(launch), "--out", str(launch / "rule1")]) == 2 and not (launch / "rule1").exists()
    assert f.main(["--launch", str(launch), "--out", str(launch.parents[3])]) == 2


def test_registered_text_and_pins():
    assert (f.H, f.STRIDE, f.K, f.T_CRIT, f.BLOCKS) == (32, 50, 50, 2.571, (1, 2, 3, 4, 5, 6))
    assert len(f.HEAD) == 40 and len(f.INVENTORY) == len(f.REGISTRATION_SHA) == 64
