"""T20 (#20): penalty traces, donor sampler and the donor-match rule, on synthetic traces. NumPy only."""
import hashlib
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))                  # analysis/
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))  # model_based/

import t20_penalty as tp  # noqa: E402
import go2_t20_donor_check as dc  # noqa: E402

RULE = dc.load_rule()
S = 100


def synth(n=256, iters=60, q=0.4, seed=0, maxlen=256):
    """Lambda 1-like traces: per-episode level (log-normal), higher after startup resets, a decaying spike after every
    reset, a rise before imagined stops, a hazard that grows with the level, and a slow fall over training."""
    rng = np.random.default_rng(seed)
    T = iters * S
    u = np.zeros((T, n), np.float32)
    age = np.zeros((T, n), np.int16)
    rt = np.zeros((T, n), np.int8)
    for e in range(n):
        g, r = 0, 0
        while g < T:
            lvl = rng.lognormal(0.0, 0.35) * {0: 1.5, 1: 1.0, 2: 2.0}[r]
            L = min(int(rng.geometric(min(0.004 * lvl ** 2, 0.5))), maxlen)
            stop = L < maxlen
            a = np.arange(L)
            v = lvl * (1 + 3 * np.exp(-a / 8.0)) * (1 - 0.4 * (g + a) / T) + 0.05 * rng.random(L)
            if stop:
                v = v + 2.0 * np.exp(-(L - 1 - a) / 3.0)
            k = min(L, T - g)
            u[g:g + k, e], age[g:g + k, e], rt[g:g + k, e] = v[:k], a[:k], r
            g += k
            r = 2 if rng.random() < q else 1
    return dict(u=u, age=age, rtype=rt, pen=u.copy(), donor_env=np.full(u.shape, -1, np.int32),
                meta=dict(steps_per_iteration=S), counters={})


@pytest.fixture(scope="module")
def tr():
    return synth()


# ---------------------------------------------------------------- traces and episodes

def test_episodes_segments_columns():
    age = np.array([[0, 0], [1, 1], [0, 2], [1, 0], [2, 1]])
    rt = np.array([[0, 0], [0, 0], [2, 0], [2, 1], [2, 1]])
    ep = tp.episodes(age, rt, env_ids=np.array([7, 9]))
    assert ep["env"].tolist() == [7, 7, 9, 9]
    assert ep["start"].tolist() == [0, 2, 0, 3]
    assert ep["length"].tolist() == [2, 3, 3, 2]
    assert ep["censored"].tolist() == [False, True, False, True]
    assert ep["rtype"].tolist() == [0, 2, 0, 1]


@pytest.mark.parametrize("age,rt", [
    ([[1], [2]], [[0], [0]]),          # does not start at age 0
    ([[0], [2]], [[0], [0]]),          # skips an age
    ([[0], [1]], [[0], [1]]),          # type changes inside an episode
])
def test_episodes_refuse_inconsistent_traces(age, rt):
    with pytest.raises(ValueError):
        tp.episodes(np.array(age), np.array(rt))


def test_writer_roundtrip(tmp_path):
    w = tp.TraceWriter(tmp_path / "tr", 2, 3, meta=dict(run=1))
    for g in range(6):
        w.add(g, u=np.full(4, g, float), age=np.array([g % 3] * 4), rtype=np.ones(4), pen=np.zeros(4),
              donor_env=-np.ones(4), extra=dict(draws=g))
    with pytest.raises(ValueError):
        w.add(7, u=np.zeros(4), age=np.zeros(4), rtype=np.zeros(4), pen=np.zeros(4), donor_env=np.zeros(4))
    out = tp.read_traces(tmp_path / "tr")
    assert out["u"].shape == (6, 2) and out["u"][:, 0].tolist() == list(range(6))
    assert out["meta"]["run"] == 1 and out["meta"]["n_envs"] == 2 and out["iterations"] == 2
    assert out["counters"] == dict(draws=5)
    assert len(tp.trace_digest(tmp_path / "tr")) == 64
    with pytest.raises(FileExistsError):
        tp.TraceWriter(tmp_path / "tr", 2, 3)


# ---------------------------------------------------------------- bank and sampler

def _bank(block_steps=10):
    # env 0: [0..9] type 1 len 10; env 1: [0..3] type 1 len 4, [4..9] type 2 len 6; env 2: [0..9] type 1 len 10
    age = np.array([list(range(10)), [0, 1, 2, 3, 0, 1, 2, 3, 4, 5], list(range(10))]).T
    rt = np.array([[1] * 10, [1] * 4 + [2] * 6, [1] * 10]).T
    u = np.arange(30, dtype=np.float32).reshape(3, 10).T
    ep = tp.episodes(age, rt)
    return tp.DonorBank(ep, u.T.ravel(), block_steps), ep


def test_bank_draw_type_age_other_env_and_fallback():
    bank, ep = _bank()
    rng = np.random.default_rng(0)
    for _ in range(50):
        j, fb = bank.draw(np.array([0]), np.array([1]), np.array([5]), np.array([0]), rng)
        assert ep["env"][j[0]] == 2 and not fb[0]          # alive at age 5, type 1, not env 0
    j, fb = bank.draw(np.array([3]), np.array([2]), np.array([0]), np.array([9]), rng)
    assert ep["rtype"][j[0]] == 2 and fb[0]                  # block 3 is empty: nearest block, flagged
    j, fb = bank.draw(np.array([0]), np.array([2]), np.array([6]), np.array([9]), rng)   # nobody of type 2 alive
    assert ep["rtype"][j[0]] == 1 and ep["length"][j[0]] > 6 and fb[0]                   # at 6: another type, flagged
    j, fb = bank.draw(np.array([0]), np.array([1]), np.array([50]), np.array([0]), rng)  # nobody alive at 50:
    assert ep["env"][j[0]] == 2 and fb[0]                                                # longest other-env episode
    smp = tp.DonorSampler(bank, 1, 0, env_ids=np.array([0]))
    for g in range(12):
        v, denv, _, da = smp.step(g, np.array([g]), np.array([1]))
    assert da[0] == 9 and smp.counters["held_env_steps"] == 2                            # ages 10, 11 held at 9


def test_sampler_age_aligned_and_splices():
    bank, ep = _bank()
    smp = tp.DonorSampler(bank, 1, 0, env_ids=np.array([5]))
    vals = []
    for g, a in enumerate(range(8)):
        v, denv, dt, da = smp.step(g, np.array([a]), np.array([1]))
        assert dt[0] == 1 and da[0] == a and denv[0] != 5
        vals.append(v[0] - 10 * denv[0])                   # value - env offset = the donor's age
    assert vals == list(range(8))
    assert smp.counters["draws"] >= 1 and smp.counters["env_steps"] == 8


def test_hook_record_only_returns_none_and_donor_mode_returns_values(tmp_path):
    src = synth(n=16, iters=3, seed=4)
    w = tp.TraceWriter(tmp_path / "src", 16, S, meta=dict(penalty_weight=-1.0))
    for g in range(src["u"].shape[0]):
        w.add(g, u=src["u"][g], age=src["age"][g], rtype=src["rtype"][g], pen=src["u"][g], donor_env=src["donor_env"][g])
    h = tp.PenaltyHook(tmp_path / "rec", 4, S)
    assert h(0, np.zeros(8), np.zeros(8), np.ones(8)) is None
    hd = tp.PenaltyHook(tmp_path / "don", 4, S, bank_dir=tmp_path / "src", block_iterations=1, seed=1)
    v = hd(0, np.zeros(8, int), np.zeros(8, int), np.ones(8))
    assert v.shape == (8,) and np.all(v > 0)
    with pytest.raises(ValueError):
        tp.PenaltyHook(tmp_path / "bad", 4, S + 1, bank_dir=tmp_path / "src")


# ---------------------------------------------------------------- the rule on synthetic traces

def test_age_matched_donor_passes(tr):
    res = dc.simulate(tr, RULE, seed=0)
    assert res["verdict"] == "PASS", json.dumps(res, default=float)[:2000]
    assert res["overall"]["type_mismatch"] == res["overall"]["age_mismatch"] == res["overall"]["self_donor"] == 0
    assert abs(res["overall"]["residual_corr"]) < 0.05


class _Pooled:
    """i.i.d. draws from the pooled per-type histogram: right pooled histogram, wrong timing within episodes."""
    def __init__(self, bank, n, seed):
        self.bank, self.rng, self.n = bank, np.random.default_rng(seed), n
        self.vt = np.repeat(bank.rtype, bank.length)

    def step(self, g, age, rtype):
        v = np.empty(self.n, np.float32)
        for r in np.unique(rtype):
            pool = self.bank.v[self.vt == r]
            m = rtype == r
            v[m] = pool[self.rng.integers(len(pool), size=m.sum())]
        return v, np.full(self.n, -7), np.asarray(rtype), np.asarray(age)


def test_pooled_histogram_donor_fails_on_timing(tr):
    res = dc.simulate(tr, RULE, sampler=_Pooled)
    assert res["verdict"] == "FAIL"
    for t in ("history", "startup"):
        c = res["per_type"][t]["checks"]
        assert c["step_quantiles"]                            # the pooled histogram matches ...
        assert not c["timing_bins"] and not c["timing_early"]  # ... the timing within episodes does not


def test_global_clock_donor_fails_structure(tr):
    def clock(bank, n, seed):
        class C:
            def step(self, g, age, rtype):
                # the neighbouring donor column at the same global step, whatever its own age and reset type
                cols = np.arange(0, 2 * n, 2)
                return tr["u"][g, cols], cols, tr["rtype"][g, cols].astype(np.int64), tr["age"][g, cols].astype(np.int64)
        return C()
    res = dc.simulate(tr, RULE, sampler=clock)
    assert res["verdict"] == "FAIL" and not res["overall"]["structure"]
    assert res["overall"]["age_mismatch"] > 0 and res["overall"]["type_mismatch"] > 0


def test_self_donor_fails_other_state(tr):
    def own(bank, n, seed):
        class O:
            def step(self, g, age, rtype):
                cols = np.arange(1, 2 * n + 1, 2)
                return tr["u"][g, cols], cols, np.asarray(rtype), np.asarray(age)
        return O()
    res = dc.simulate(tr, RULE, sampler=own)
    assert res["verdict"] == "FAIL" and not res["overall"]["other_state"] and res["overall"]["residual_corr"] > 0.99
    assert res["overall"]["self_donor"] > 0


def test_type_blind_donor_fails(tr):
    def blind(bank, n, seed):
        s = tp.DonorSampler(bank, n, seed, env_ids=np.arange(1, 2 * n + 1, 2))

        class B:
            counters = s.counters

            def step(self, g, age, rtype):
                return s.step(g, age, np.ones_like(np.asarray(rtype)))   # every recipient treated as 'history'
        return B()
    res = dc.simulate(tr, RULE, sampler=blind)
    assert res["verdict"] == "FAIL" and res["overall"]["type_mismatch"] > 0
    assert not res["per_type"]["startup"]["checks"]["dose_mean"]


def test_too_few_episodes_is_insufficient():
    res = dc.simulate(synth(n=16, iters=4, seed=2), RULE)
    assert res["verdict"] == "INSUFFICIENT" and set(res["missing_types"]) == {"history", "startup"}


# the per-type checks gate only types_required (decision 2026-12-07), in both modes

LOW = dict(RULE, min_complete_episodes_per_type=100)   # 'initial' (128 / 256 episodes here) then has enough episodes to be judged


@pytest.fixture(scope="module")
def don(tr):
    """A matched donor arm: another synthetic run whose penalty comes from tr's bank."""
    rec = synth(seed=9)
    sm = tp.DonorSampler(tp.DonorBank(tp.episodes(tr["age"], tr["rtype"]), tr["u"].T.ravel(), 10 * S), rec["u"].shape[1], 3)
    for g in range(rec["u"].shape[0]):
        rec["pen"][g], rec["donor_env"][g], _, _ = sm.step(g, rec["age"][g], rec["rtype"][g])
    return dict(rec, counters=sm.counters)


def _check(mode, tr, don, rule, scaled=None, factor=1.5):
    """The check in one mode, with the donor values of one reset type multiplied by factor."""
    r = None if scaled is None else next(k for k, v in tp.RESET_TYPES.items() if v == scaled)
    if mode == "post-run":
        return dc.post_run(tr, don if r is None else dict(don, pen=np.where(don["rtype"] == r, factor * don["pen"], don["pen"])), rule)

    def sampler(bank, n, seed):
        s = tp.DonorSampler(bank, n, seed, env_ids=np.arange(1, 2 * n + 1, 2))

        class Scaled:
            counters = s.counters

            def step(self, g, age, rtype):
                v, *rest = s.step(g, age, rtype)
                return (v if r is None else np.where(np.asarray(rtype) == r, factor * v, v), *rest)
        return Scaled()
    return dc.simulate(tr, rule, sampler=sampler)


MODES = pytest.mark.parametrize("mode", ["simulation", "post-run"])


@MODES
def test_initial_only_mismatch_passes_and_is_reported(mode, tr, don):
    res = _check(mode, tr, don, LOW, "initial")
    ini = res["per_type"]["initial"]
    assert res["verdict"] == "PASS", json.dumps(res, default=float)[:2000]
    assert ini["qualifies"] and not ini["gated"] and res["qualifying_types"] == ["history", "startup"]
    assert not ini["checks"]["dose_mean"] and not ini["checks"]["timing_bins"] and ini["dose_mean_ratio"] > 1.3


@MODES
@pytest.mark.parametrize("bad", ["history", "startup"])
def test_required_type_mismatch_fails(mode, bad, tr, don):
    res = _check(mode, tr, don, RULE, bad)
    other = {"history": "startup", "startup": "history"}[bad]
    assert res["verdict"] == "FAIL" and res["per_type"][bad]["gated"] and not res["per_type"][bad]["checks"]["dose_mean"]
    assert all(res["per_type"][other]["checks"].values()) and res["overall"]["structure"] and res["overall"]["other_state"]


@MODES
def test_too_few_episodes_in_one_required_type_is_insufficient(mode, tr, don):
    n = _check(mode, tr, don, RULE)["per_type"]["startup"]
    few = dict(RULE, min_complete_episodes_per_type=min(n["episodes_own"], n["episodes_donor"]) + 1)
    res = _check(mode, tr, don, few)
    assert res["verdict"] == "INSUFFICIENT" and res["missing_types"] == ["startup"] and res["qualifying_types"] == ["history"]


def _write(tr, folder, n):
    w = tp.TraceWriter(folder, n, S, meta=dict(penalty_weight=-1.0))
    for g in range(tr["u"].shape[0]):
        w.add(g, u=tr["u"][g], age=tr["age"][g], rtype=tr["rtype"][g], pen=tr["pen"][g], donor_env=tr["donor_env"][g])


def test_post_run_and_cli(tmp_path, tr, capsys):
    """Bank = one lambda 1 run (written to disk); the 'donor arm' = another synthetic run whose penalty is the hook's
    donor values. Realized doses match; the donor arm's own disagreement is not correlated with its penalty."""
    _write(tr, tmp_path / "on", tr["u"].shape[1])
    rec = synth(seed=9)
    h = tp.PenaltyHook(tmp_path / "don", rec["u"].shape[1], S, bank_dir=tmp_path / "on", block_iterations=10, seed=3)
    for g in range(rec["u"].shape[0]):
        assert h(g, rec["age"][g], rec["rtype"][g], rec["u"][g]) is not None
    res = dc.post_run(tp.read_traces(tmp_path / "on"), tp.read_traces(tmp_path / "don"), RULE)
    assert res["verdict"] == "PASS", json.dumps(res, default=float)[:2000]
    assert dc.main(["--traces", str(tmp_path / "on"), "--out", str(tmp_path / "sim.json")]) == 0
    assert json.loads((tmp_path / "sim.json").read_text())["inputs"]["mode"] == "simulation"
    assert dc.main(["--own", str(tmp_path / "on"), "--donor", str(tmp_path / "don"), "--out", str(tmp_path / "p.json")]) == 0
    text = capsys.readouterr().out
    assert text.count("initial (reported, not gated): episodes") == 2 and "history: episodes" in text and "startup: episodes" in text
    assert dc.main(["--traces", str(tmp_path / "missing"), "--out", str(tmp_path / "x.json")]) == 3
    # the scorer reads the donor arm only from this post-run output (PASS, same rule), never from the simulation one
    import go2_t20_score as ts
    rs = hashlib.sha256(dc.RULE_FILE.read_bytes()).hexdigest()
    assert ts.load_check(tmp_path / "p.json", rs)["problem"] is None
    assert "not the post-run" in ts.load_check(tmp_path / "sim.json", rs)["problem"]
