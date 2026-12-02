import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import analyse_transition_fidelity as fidelity
import c0_battery as c0
import es_trunk_replay as es
import uncertainty_replay as replay
from test_c0_battery import identity_contract, real_model
from test_uncertainty_replay import policy_trace


def test_search_matches_budgets_and_is_reproducible():
    def evaluate(scales, arm, generation):
        assert np.all((0 <= scales) & (scales <= es.MAX_SCALE))
        return dict(scales=scales.tolist(), fitness=float(scales.sum()))

    result = es.search(evaluate, 2026)
    assert result == es.search(evaluate, 2026)
    for trials in result.values():
        assert len(trials) == len({tuple(x["scales"]) for x in trials}) == 12


def test_fixed_scale_parity_and_separate_hidden_scale():
    base = real_model()
    common = replay.perturbed_set(base, 0.02, range(5))
    separate = replay.perturbed_set(base, (0.02, 0.02), range(5))
    hidden = replay.perturbed_set(base, (0.0, 0.02), range(5))
    for old, new, only_hidden in zip(common.models, separate.models, hidden.models):
        for name, value in new.state_base.named_parameters():
            assert torch.equal(value, dict(old.state_base.named_parameters())[name])
            if "weight_ih" in name:
                assert torch.equal(dict(only_hidden.state_base.named_parameters())[name],
                                   dict(base.state_base.named_parameters())[name])


def test_pilot_executes_development_only(tmp_path, monkeypatch):
    torch.manual_seed(2026)
    for name in ("a", "c"):
        (tmp_path / name).mkdir()
    traces = [(name, tmp_path / name / "trace.npz") for name in ("a", "c")]
    for i, (_, path) in enumerate(traces):
        np.savez(path, **policy_trace(path.parent, seed=i))
    wm = tmp_path / "weights.pt"
    wm.write_bytes(b"synthetic test checkpoint")
    model = SimpleNamespace(ensemble_size=5)
    monkeypatch.setattr(fidelity, "load_model", lambda path: (model, identity_contract()))
    monkeypatch.setattr(replay, "perturbed_set", lambda model, scales, seeds: model)

    def known_rollout(model, stats, trace, origins, *args):
        state = replay.gather(trace["next_state"], origins, 0, replay.H).transpose(1, 0, 2)
        fed = np.repeat(state[:, None], 6, axis=1)
        fed[..., 3:6] += 0.1
        return dict(fed=fed, u_sum=np.ones(fed.shape[:-1]))

    monkeypatch.setattr(replay, "rollout", known_rollout)
    out = tmp_path / "report.json"
    es.run(wm, traces, {}, out, 2026)
    report = json.loads(out.read_text())
    assert report["scope"] == "development only"
    assert report["controls"][0]["eligible"]
    assert len(report["search"]["es"]) == len(report["search"]["random"]) == 12
    for name, path in traces:
        with np.load(path) as trace:
            ep = c0.episode_index(trace["done"])
        source = report["sources"][name]
        assert source["fall_units"] >= 5 and source["survivor_episodes"] >= 5
        assert all(replay.split_of(source["trace_sha256"], n, ep[t, n], 0) == "dev"
                   for t, n in source["origins"])
