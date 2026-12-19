"""go2_cmd_exposure.py on cells written by the real EpisodeStats from a synthetic 20 s / 10 s rollout: the CSV-only
reading agrees with the complete interval log (cmd_transitions) wherever the CSV can tell, and keeps the rest apart."""
import csv
import json
import sys
from pathlib import Path

import pytest

AN = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(AN), str(AN / "tests")]
import cmd_transitions as ct  # noqa: E402
import go2_cmd_exposure as ce  # noqa: E402
from test_cmd_transitions import CASE, roll  # noqa: E402


@pytest.mark.parametrize("phase,lower,upper", [("start", 35, 255), ("change", 20, 165)])
def test_review_windows_use_open_left_closed_right_at_50_hz(phase, lower, upper):
    for step in range(1, 501):
        acc = ce.new()
        ce.add(acc, phase, step * 0.02, True, 0.02)
        assert acc["window"]["falls"] == int(lower < step <= upper)
        assert acc["within_100_steps"][phase] == int(step <= 100)
        assert sum(acc["exposure"][phase]) == pytest.approx(step * .02)
        bins = [0, 25, 50, 100, 165, 255, 500, 1000]
        assert acc["falls"][phase] == [int(a < step <= b) for a, b in zip(bins, bins[1:])]


def write_cell(folder, s, resampling=(10.0, 10.0)):
    folder.mkdir(parents=True)
    with open(folder / "episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(s.episodes[0].keys()))
        w.writeheader()
        w.writerows(s.episodes)
    (folder / "episodes_summary.json").write_text(json.dumps(dict(step_dt=0.02, episode_length_s=20.0, command_resampling_time_range_s=list(resampling),
                                                                  summary=s.summary()), default=float))


def test_csv_reading_matches_the_full_log_and_flags_the_invisible_resample(tmp_path):
    s = roll(ct.LoggingEpisodeStats, **CASE)
    write_cell(tmp_path / "L" / "eval" / "f100" / "U1_cmd10_s90", s)
    assert ce.main(["--launch", str(tmp_path / "L"), "--out", str(tmp_path / "o")]) == 0
    r = json.loads((tmp_path / "o" / "exposure.json").read_text())
    g = r["groups"]["L:U1@f100"]
    rows = s.cmdlog.rows
    truth = {k: sum(x["end"] == "fall" and x["kind"] == k for x in rows) for k in ("episode_start", "resample")}
    assert sum(g["falls"]["start"]) == truth["episode_start"] and sum(g["falls"]["change"]) == truth["resample"]
    assert g["falls_total"] == 6 and r["problems"] == []
    amb = [e for e in s.episodes if e["env"] == 3 and e["length"] > 501]          # the standing env: resample invisible
    assert g["ambiguous"]["episodes"] == len(amb) > 0
    expo = sum(x["length_steps"] for x in rows if x["kind"] == "resample" and x["env"] != 3) * 0.02
    assert sum(g["exposure"]["change"]) == pytest.approx(expo)
    w = g["within_100_steps"]
    assert w["summary_key"] == w["start"] + w["change"] and w["start"] >= 1      # the key counts start falls too


def test_another_schedule_is_reported_not_used(tmp_path):
    s = roll(ct.LoggingEpisodeStats, **CASE)
    write_cell(tmp_path / "L" / "eval" / "f030" / "F1_cmd10_s90", s, resampling=(4.0, 4.0))
    assert ce.main(["--launch", str(tmp_path / "L"), "--out", str(tmp_path / "o")]) == 0
    r = json.loads((tmp_path / "o" / "exposure.json").read_text())
    assert r["groups"] == {} and "not the 20 s / 10 s protocol" in r["problems"][0]
    assert ce.main(["--launch", str(tmp_path / "L"), "--out", str(tmp_path / "o")]) == 2


def test_the_real_schedule_499_and_999_is_rebuilt_not_refused(tmp_path):
    """The census pattern of the real T28 / T32 cells: timeouts recording the step-999 change, falls after 499."""
    d = tmp_path / "L" / "eval" / "f100" / "U1_cmd10_s90"
    d.mkdir(parents=True)
    rows = [dict(length=1000, fall="False", censored="False", steps_since_cmd_change=1, last_cmd_jump=0.4),   # 499 + 999
            dict(length=1000, fall="False", censored="False", steps_since_cmd_change=500, last_cmd_jump=0.3), # 500 + 1000 (done)
            dict(length=700, fall="True", censored="False", steps_since_cmd_change=201, last_cmd_jump=0.5),
            dict(length=300, fall="True", censored="False", steps_since_cmd_change=300, last_cmd_jump="nan")]
    with open(d / "episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (d / "episodes_summary.json").write_text(json.dumps(dict(step_dt=0.02, episode_length_s=20.0, command_resampling_time_range_s=[10.0, 10.0],
                                                             summary=dict(falls=2, falls_within_100_steps_of_cmd_change=0))))
    assert ce.main(["--launch", str(tmp_path / "L"), "--out", str(tmp_path / "o")]) == 0
    r = json.loads((tmp_path / "o" / "exposure.json").read_text())
    g = r["groups"]["L:U1@f100"]
    assert r["problems"] == [] and g["reconstructed_timeouts"] == 1
    assert sum(g["exposure"]["change"]) == pytest.approx((501 + 500 + 201) * 0.02)
    assert sum(g["exposure"]["start"]) == pytest.approx((499 + 500 + 499 + 300) * 0.02)
    assert sum(g["falls"]["change"]) == 1 and sum(g["falls"]["start"]) == 1
