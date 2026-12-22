"""go2_t29_phase_audit on 52 synthetic T29 cells (EpisodeStats CSV columns) and a synthetic T36 report.json."""
import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import go2_t29_phase_audit as pa  # noqa: E402

COLS = ("env", "start", "length", "counted_steps", "fall", "censored", "steps_since_cmd_change", "last_cmd_jump")


def ep(env, start, L, fall=False, cens=False, ss=None, jump="nan"):
    return dict(env=env, start=start, length=L, counted_steps=L, fall=fall, censored=cens,
                steps_since_cmd_change=L if ss is None else ss, last_cmd_jump=jump)


def rows(tag, seed):
    r = [ep(0, 0, 1000, ss=1, jump=0.4), ep(1, 0, 1000, ss=500, jump=0.3),   # timeouts: 499 + 999 and 500 + 1000
         ep(2, 1000, 20, cens=True)]                                          # censored after 20 steps
    if seed == 92 and tag != "ON2901":
        r.append(ep(3, 0, 30 if tag != "START" else 10, fall=True))          # first-command fall, same robot, start 0
    if seed == 93:
        r.append(ep(4, 0, 700, fall=True, ss=201, jump=0.5))                 # change-phase fall (change at 499)
    return r


def cells(root):
    for f in pa.FRICTIONS:
        for t in pa.TAGS:
            for s in pa.SEEDS:
                d = root / "logs" / "p2" / "t29" / "eval" / f / f"{t}_cmd10_s{s}"
                d.mkdir(parents=True)
                rr = rows(t, s)
                with open(d / "episodes.csv", "w", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=COLS)
                    w.writeheader()
                    w.writerows(rr)
                (d / "episodes_summary.json").write_text(json.dumps(dict(
                    step_dt=0.02, episode_length_s=20.0, command_resampling_time_range_s=[10.0, 10.0],
                    summary=dict(falls=sum(e["fall"] and not e["censored"] for e in rr)))))
    return root / "logs" / "p2" / "t29"


def report(path, audit, tweak=None):
    groups = {}
    for f in pa.FRICTIONS:
        for t in pa.TAGS:
            c = audit[f][t]
            hist = [0] * 20
            for L in c["first_fall_steps"]:
                hist[(L - 1) // 25] += 1
            groups[f"T29:t29_adopt:{t}@{f}"] = dict(episodes=c["starts"], falls=c["falls"], exposure_s=12800.0,
                                                   first_phase=dict(fall_step_hist_25=hist), change_phase=dict(falls=c["change"]),
                                                   ambiguous=dict(episodes=0))
            groups[f"T29:{t[:2]}@{f}"] = {}                                    # arm groups: one colon, ignored
    if tweak:
        tweak(groups)
    path.write_text(json.dumps(dict(cells=dict(T29=52), problems=[], first_bins_steps=list(range(0, 525, 25)), groups=groups)))
    return path


@pytest.fixture
def surf(monkeypatch):
    monkeypatch.setattr(pa, "SURF", {f: ([1, 2, 2, 2, 2, 2], [2] * 6, 2) for f in pa.FRICTIONS})


def test_audit_counts_phases_robots_and_repeats(tmp_path, surf, capsys):
    t29 = cells(tmp_path)
    assert pa.main(["--t29", str(t29), "--out", str(tmp_path / "o")]) == 0, capsys.readouterr().out
    j = json.loads((tmp_path / "o" / "audit.json").read_text())
    assert j["cells"] == 52 and j["problems"] == []
    off = j["per_policy"]["f100"]["OFF2903"]
    assert off["starts"] == 8 and off["censored"] == 2 and off["observed_25"] == 6 and off["observed_50"] == 6
    assert (off["first_1_25"], off["first_26_50"], off["first_51_change"], off["change"]) == (0, 1, 0, 1)
    assert off["rebuilt_timeouts"] == 2 and off["ambiguous_episodes"] == 0 and off["first_fall_steps"] == [30]
    assert off["early50_robots"] == {"s92/env3": 1} and off["early50_max_per_robot"] == 1
    st = j["per_policy"]["f030"]["START"]
    assert st["first_1_25"] == 1 and st["first_26_50"] == 0
    assert j["per_arm"]["f030"]["OFF"]["first_26_50"] == 6 and j["per_arm"]["f030"]["ON"]["first_26_50"] == 5
    rp = j["repeats"]
    assert rp["first50_falls"] == 24 and rp["at_first_episode_of_env_start0"] == 24
    assert len(rp["robots_in_several_policies"]["f100/s92/env3"]) == 12 and rp["same_policy_and_env_in_both_seeds"] == []
    assert "f030/s92/env3/start0" in rp["same_start_in_several_policies"]
    assert pa.main(["--t29", str(t29), "--out", str(tmp_path / "o")]) == 2


def test_t36_report_check_matches_and_detects(tmp_path, surf, capsys):
    t29 = cells(tmp_path)
    assert pa.main(["--t29", str(t29), "--out", str(tmp_path / "o0")]) == 0
    audit = json.loads((tmp_path / "o0" / "audit.json").read_text())["per_policy"]
    (tmp_path / "r").mkdir()
    rp = report(tmp_path / "r" / "report.json", audit)
    assert pa.main(["--t29", str(t29), "--out", str(tmp_path / "o1"), "--t36-report", str(tmp_path / "r" / "rep*.json")]) == 0
    out = capsys.readouterr().out
    assert "OFF 1-25 / 26-50 / 1-50: 0 / 6 / 6" in out and "START 1-25 / 26-50 / 1-50: 1 / 0 / 1" in out

    def move(g):                                                              # a first-command fall moved to the 1-25 bin
        h = g["T29:t29_adopt:OFF2902@f100"]["first_phase"]["fall_step_hist_25"]
        h[0], h[1] = 1, 0
    report(rp, audit, move)
    assert pa.main(["--t29", str(t29), "--out", str(tmp_path / "o2"), "--t36-report", str(rp)]) == 1
    j = json.loads((tmp_path / "o2" / "audit.json").read_text())
    assert j["problems"] == ["T36 report OFF2902@f100: bins [1, 0, 0, 1] / 8 starts vs CSV [0, 1, 0, 1] / 8"]
    assert pa.main(["--t29", str(t29), "--out", str(tmp_path / "o3"), "--t36-report", str(tmp_path / "none*.json")]) == 2


def test_problems_missing_cell_wrong_total_and_off_schedule(tmp_path, surf, monkeypatch):
    t29 = cells(tmp_path)
    for p in (t29 / "eval" / "f030" / "ON2904_cmd10_s93").iterdir():
        p.unlink()
    (t29 / "eval" / "f030" / "ON2904_cmd10_s93").rmdir()
    d = t29 / "eval" / "f100" / "OFF2901_cmd10_s93"
    with open(d / "episodes.csv", "a", newline="") as fh:
        csv.DictWriter(fh, fieldnames=COLS).writerow(ep(5, 0, 800, ss=100, jump=0.2))     # change at step 700
    assert pa.main(["--t29", str(t29), "--out", str(tmp_path / "o")]) == 1
    pr = json.loads((tmp_path / "o" / "audit.json").read_text())["problems"]
    assert any("changes command at step 700" in p for p in pr)
    assert "missing cell ('f030', 'ON2904', 93)" in pr and "ON2904@f030: CSV falls 1 != the run log's 2" in pr
