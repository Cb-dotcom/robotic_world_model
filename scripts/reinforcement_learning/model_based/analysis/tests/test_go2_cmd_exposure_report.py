"""go2_cmd_exposure_report.py on hand-written cells with the real 499/999 schedule."""
import csv
import json
import sys
from pathlib import Path

AN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AN))
import go2_cmd_exposure_report as rp  # noqa: E402


def cell(d, rows):
    d.mkdir(parents=True)
    with open(d / "episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (d / "episodes_summary.json").write_text(json.dumps(dict(step_dt=0.02, episode_length_s=20.0, command_resampling_time_range_s=[10.0, 10.0],
                                                         summary=dict(falls=sum(r["fall"] == "True" for r in rows)))))


def ep(L, fall, ss, jump):
    return dict(length=L, fall=str(fall), censored="False", steps_since_cmd_change=ss, last_cmd_jump=jump)


def test_groups_rates_and_first_phase_histogram(tmp_path):
    cell(tmp_path / "t32" / "r1_off" / "eval" / "f100" / "OFF9101_cmd10_s90",
         [ep(30, True, 30, "nan"), ep(260, True, 260, "nan"), ep(1000, False, 1, 0.3), ep(700, True, 201, 0.5)])
    cell(tmp_path / "t32" / "r1" / "eval" / "f100" / "U9101_cmd10_s90", [ep(1000, False, 500, 0.3), ep(1000, False, 1, 0.2)])
    assert rp.main(["--study", f"T32={tmp_path / 't32'}", "--out", str(tmp_path / "o")]) == 0
    g = json.loads((tmp_path / "o" / "report.json").read_text())["groups"]
    off = g["T32:OFF@f100"]
    assert off["falls"] == 3 and off["episodes"] == 4
    assert off["first_phase"]["falls"] == 2 and off["first_phase"]["per_start"] == 0.5
    assert off["first_phase"]["fall_step_hist_25"][1] == 1 and off["first_phase"]["fall_step_hist_25"][10] == 1   # steps 30, 260
    assert off["change_phase"]["transitions_observed"] == 1 and off["change_phase"]["transitions_rebuilt"] == 1
    assert off["change_phase"]["per_observed_transition"] == 1.0 and off["change_phase"]["per_transition_incl_rebuilt"] == 0.5
    assert g["T32:r1:U9101@f100"]["falls"] == 0 and g["pooled@f100"]["episodes"] == 6
    assert abs(g["T32@f100"]["first_phase"]["exposure_s"] - (30 + 260 + 499 + 499 + 500 + 499) * 0.02) < 1e-9
