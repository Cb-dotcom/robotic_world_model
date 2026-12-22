"""T37 scorer (stdlib, synthetic): the pinned rule (tamper refused), six distinct blocks, matched starts, invalid spawn
records, guards G1 / G2 / G3 (delayed movement refused), the outcome order, the launch reader."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import go2_t37_score as S  # noqa: E402

FS, FN = "0.3", "1"


def sp(sf, starts=6400, f51=1, speed=0.90, track=0.80, eps=(2.0,), mx=100, short=0):
    return dict(start_falls=sf, starts=starts, falls_51_100=f51, speed_ratio=speed, track_per_step=track,
                episode_length_s=list(eps), max_length=mx, nonfall_not_100=short)


def std(falls=4, expo=6400.0, speed=0.90, track=0.80):
    return dict(falls=falls, exposure_s=expo, speed_ratio=speed, track_per_step=track)


def tr(progress=0.50):
    return dict(progress_ratio_50=progress, speed_ratio_50=progress + 0.1, rows_50=16000, starts=330)


def inputs(on=(0, 1, 0, 2, 1, 0), off=(8, 12, 9, 15, 10, 11), on30=(1, 0, 2, 1, 0, 1), off30=(1, 2, 1, 0, 2, 1)):
    pairs = [dict(block=k, seed=3700 + k, ON=f"ON{3700 + k}", OFF=f"OFF{3700 + k}") for k in range(1, 7)]
    spawn = {f"START@{FS}": sp(2), f"START@{FN}": sp(1)}
    standard = {f"START@{f}": std() for f in (FS, FN)}
    traces = {f"START@{f}": tr() for f in (FS, FN)}
    for p, a, b, a3, b3 in zip(pairs, on, off, on30, off30):
        for t, n, n3 in ((p["ON"], a, a3), (p["OFF"], b, b3)):
            spawn[f"{t}@{FN}"], spawn[f"{t}@{FS}"] = sp(n), sp(n3)
            for f in (FS, FN):
                standard[f"{t}@{f}"], traces[f"{t}@{f}"] = std(), tr()
    return spawn, standard, traces, pairs


def test_the_rule_is_pinned_and_printed(capsys):
    assert S.rule_sha256() == S.PINNED_RULE_SHA256 and len(S.PINNED_RULE_SHA256) == 64
    assert S.main(["--rule-sha"]) == 0 and capsys.readouterr().out.strip() == f"T37 RULE sha256 {S.PINNED_RULE_SHA256}"
    assert S.T975 == S.s29.T975 and S.FROZEN["t29_rule_sha256"] == S.s29.rule_sha256()   # T29's R2 and table unchanged


@pytest.mark.parametrize("what", ["rule", "frozen", "t975"])
def test_a_tampered_rule_never_scores(monkeypatch, capsys, what):
    if what == "rule":
        monkeypatch.setattr(S, "RULE", S.RULE.replace("<= 50 steps", "<= 60 steps"))
    elif what == "frozen":
        monkeypatch.setitem(S.FROZEN, "window_steps", 60)
    else:
        monkeypatch.setitem(S.T975, 5, 2.0)
    with pytest.raises(S.ScoreInvalid, match="not the pinned"):
        S.verdict(*inputs())
    assert S.main(["--rule-sha"]) == 3 and "PIN MISMATCH" in capsys.readouterr().out


def test_replicated_with_every_guard_kept():
    v = S.verdict(*inputs())
    assert v["outcome"] == "REPLICATED" and v["n_blocks"] == 6 and v["primary"]["on_better"] and v["scientific"]
    assert v["pooled"][FN]["ON"]["start_falls"] == 4 and v["pooled"][FN]["OFF"]["start_falls"] == 65
    assert v["pooled"][FN]["ON"]["starts"] == 6 * 6400 and v["guards"] == {FN: True, FS: True}
    assert v["t29_verdict"].startswith("NOT CONFIRMED") and "REPLICATED" in S.text(v)


def test_six_distinct_blocks_required():
    spawn, standard, traces, pairs = inputs()
    with pytest.raises(S.ScoreInvalid, match="distinct blocks"):
        S.verdict(spawn, standard, traces, pairs[:5] + [dict(pairs[5], block=1)])
    with pytest.raises(S.ScoreInvalid, match="distinct blocks"):
        S.verdict(spawn, standard, traces, pairs[:5] + [dict(pairs[5], seed=3701)])
    v = S.verdict(spawn, standard, traces, pairs[:5])                     # five planned pairs: never a verdict
    assert v["outcome"] == "PARTIAL, DESCRIPTIVE ONLY"


@pytest.mark.parametrize("damage", ["missing_spawn", "missing_standard", "missing_nominal_trace", "spawn_20s",
                                    "spawn_long_episode", "spawn_short_timeout"])
def test_missing_or_invalid_records_give_partial(damage):
    spawn, standard, traces, pairs = inputs()
    t = pairs[2]["OFF"]
    if damage == "missing_spawn":
        del spawn[f"{t}@{FS}"]
    elif damage == "missing_standard":
        del standard[f"{t}@{FN}"]
    elif damage == "missing_nominal_trace":
        del traces[f"{t}@{FN}"]
    elif damage == "spawn_20s":
        spawn[f"{t}@{FN}"] = sp(9, eps=(20.0,))
    elif damage == "spawn_long_episode":
        spawn[f"{t}@{FN}"] = sp(9, mx=101)
    else:
        spawn[f"{t}@{FN}"] = sp(9, short=1)
    v = S.verdict(spawn, standard, traces, pairs)
    assert v["outcome"] == "PARTIAL, DESCRIPTIVE ONLY" and v["incomplete"][0]["block"] == 3 and not v["scientific"]


def test_missing_x030_trace_is_only_descriptive():
    spawn, standard, traces, pairs = inputs()
    del traces[f"{pairs[0]['ON']}@{FS}"]
    assert S.verdict(spawn, standard, traces, pairs)["outcome"] == "REPLICATED"


@pytest.mark.parametrize("who", ["START", "OFF3704"])
def test_unmatched_starts_are_not_comparable(who):
    spawn, standard, traces, pairs = inputs()
    spawn[f"{who}@{FN}"]["starts"] = 6399
    assert S.verdict(spawn, standard, traces, pairs)["outcome"] == "NOT COMPARABLE"
    spawn, standard, traces, pairs = inputs()
    standard[f"{who}@{FS}"]["exposure_s"] = 6000.0
    assert S.verdict(spawn, standard, traces, pairs)["outcome"] == "NOT COMPARABLE"


@pytest.mark.parametrize("on_progress, off_progress", [(0.30, 0.50), (0.0, 0.0), (-0.1, -0.1)])
def test_fewer_start_falls_from_delayed_movement_are_refused(on_progress, off_progress):
    spawn, standard, traces, pairs = inputs()
    traces[f"{pairs[1]['ON']}@{FN}"] = tr(on_progress)
    traces[f"{pairs[1]['OFF']}@{FN}"] = tr(off_progress)
    v = S.verdict(spawn, standard, traces, pairs)
    assert v["primary"]["on_better"] and v["outcome"] == "NOT INTERPRETABLE"
    assert v["blocks"][1][FN]["guard"]["ON"]["g3_not_delayed"] is False


def test_g3_is_symmetric_and_nominal_only():
    spawn, standard, traces, pairs = inputs()
    traces[f"{pairs[0]['OFF']}@{FN}"] = tr(0.30)                          # OFF delayed: still refused
    assert S.verdict(spawn, standard, traces, pairs)["outcome"] == "NOT INTERPRETABLE"
    spawn, standard, traces, pairs = inputs()
    traces[f"{pairs[0]['ON']}@{FS}"] = tr(0.10)                           # x0.30 progress is descriptive
    assert S.verdict(spawn, standard, traces, pairs)["outcome"] == "REPLICATED"


@pytest.mark.parametrize("edit", ["g2_speed", "g2_tracking", "g1_speed", "g1_tracking"])
def test_nominal_movement_guards(edit):
    spawn, standard, traces, pairs = inputs()
    t = pairs[4]["ON"]
    if edit == "g2_speed":
        spawn[f"{t}@{FN}"]["speed_ratio"] = 0.70                          # < 0.80 x OFF's 0.90
    elif edit == "g2_tracking":
        spawn[f"{t}@{FN}"]["track_per_step"] = 0.76                       # < OFF's 0.80 - 0.030
    elif edit == "g1_speed":
        standard[f"{t}@{FN}"]["speed_ratio"] = 0.79
    else:
        standard[f"{t}@{FN}"]["track_per_step"] = 0.76                    # < START's 0.80 - 0.030
    v = S.verdict(spawn, standard, traces, pairs)
    assert v["outcome"] == "NOT INTERPRETABLE" and v["blocks"][4][FN]["guard"]["ON"][edit] is False


def test_g2_at_the_boundary_is_kept():
    spawn, standard, traces, pairs = inputs()
    spawn[f"{pairs[0]['ON']}@{FN}"].update(speed_ratio=0.7201, track_per_step=0.7701)   # just inside 0.80 x 0.90 and 0.80 - 0.030 (float edges)
    assert S.verdict(spawn, standard, traces, pairs)["outcome"] == "REPLICATED"


def test_x030_guard_miss_trade_off_reversed_and_not_replicated():
    spawn, standard, traces, pairs = inputs()
    spawn[f"{pairs[0]['OFF']}@{FS}"]["speed_ratio"] = 0.5
    assert S.verdict(spawn, standard, traces, pairs)["outcome"] == "ON FEWER START FALLS AT NOMINAL, X0.30 NOT INTERPRETABLE"
    v = S.verdict(*inputs(on30=(9, 12, 10, 14, 11, 9), off30=(0, 1, 0, 2, 1, 0)))
    assert v["outcome"] == "TRADE-OFF" and v["secondary"]["off_better"]
    assert S.verdict(*inputs(on=(8, 12, 9, 15, 10, 11), off=(0, 1, 0, 2, 1, 0)))["outcome"] == "REVERSED"
    assert S.verdict(*inputs(on=(3, 3, 3, 3, 3, 3), off=(3, 3, 3, 3, 3, 3)))["outcome"] == "NOT REPLICATED"
    assert S.verdict(*inputs(on=(0,) * 6, off=(0,) * 6))["outcome"] == "NOT REPLICATED"           # 0 v 0 never wins
    # t passes but pooled ON > 0.80 x pooled OFF: no decision
    assert S.verdict(*inputs(on=(9, 9, 9, 9, 9, 9), off=(10, 10, 10, 10, 10, 10)))["outcome"] == "NOT REPLICATED"


def test_practical_vs_start_is_reported_and_never_the_outcome():
    spawn, standard, traces, pairs = inputs()
    v = S.verdict(spawn, standard, traces, pairs)
    assert v["practical"]["ON"]["start_falls_vs_START_blocks"] == 6         # ON <= 1.25 x 1 + 3
    assert v["practical"]["OFF"]["start_falls_vs_START_blocks"] == 0 and v["outcome"] == "REPLICATED"


def test_missing_start_is_refused():
    spawn, standard, traces, pairs = inputs()
    del spawn[f"START@{FS}"]
    with pytest.raises(S.ScoreInvalid, match="START"):
        S.verdict(spawn, standard, traces, pairs)


def test_launch_reader_and_main(tmp_path, capsys):
    spawn, standard, traces, pairs = inputs()
    (tmp_path / "report").mkdir()
    (tmp_path / "report" / "report.json").write_text(json.dumps(dict(spawn=spawn, policies=standard, traces=traces)))
    (tmp_path / "launch_manifest.json").write_text(json.dumps(dict(settings=dict(t29=dict(pairs=[dict(p, model="m") for p in pairs])))))
    out = tmp_path / "v" / "verdict.json"
    assert S.main(["--launch", str(tmp_path), "--out", str(out)]) == 0
    v = json.loads(out.read_text())
    assert v["outcome"] == "REPLICATED" and len(v["report_sha256"]) == 64 and out.with_suffix(".txt").is_file()
    assert S.main(["--launch", str(tmp_path), "--out", str(out)]) == 3 and "never overwritten" in capsys.readouterr().out
