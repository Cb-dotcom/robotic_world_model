"""T32 readout on synthetic counts: nominal retention (primary) of U_r vs START with the fall slack scaled by exposure, the
x0.30 movement and safety stops, gate stops, the ceil(2B/3) quorum for the next round, INCOMPLETE on a missing cell, and
unequal exposure refused."""
import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import go2_t28_score as s28  # noqa: E402
import go2_t32_score as sc  # noqa: E402

BAR = copy.deepcopy(s28.BAR["t19"])
P = lambda falls, speed=0.92, track=0.95, expo=12800.0: dict(falls=falls, exposure_s=expo, speed_ratio=speed, track_per_step=track)
R1 = dict(round=1, blocks=[dict(block=k, seed=9100 + k, U=f"U{9100 + k}", C=f"F{9100 + k}", F=f"F{9100 + k}") for k in (1, 2, 3)])
R2 = dict(round=2, blocks=[dict(block=k, seed=9200 + k, U=f"U{9200 + k}", C=f"C{9200 + k}", F=f"F{9200 + k}") for k in (1, 2, 3)])


def policies(expo=12800.0, edit=None):
    p = {"START@0.3": P(22, 0.89, 0.92, expo), "START@1": P(3, 0.93, 0.958, expo)}
    for rd in (R1, R2):
        for b in rd["blocks"]:
            for a in ("U", "C", "F"):
                p[f"{b[a]}@0.3"] = P(2 if a == "U" else 20, 0.88, 0.93, expo)
                p[f"{b[a]}@1"] = P(4, 0.93, 0.955, expo)
    for k, v in (edit or {}).items():
        p[k].update(v)
    return p


def test_everything_kept_continues():
    v = sc.readout(policies(), [R1], BAR)
    assert v["outcome"] == "SCORED" and v["next_round"] and v["continuing"] == [1, 2, 3] and v["quorum"] == 2
    row = v["rounds"][0]["blocks"][0]
    assert row["stops"] == [] and row["retention"]["U"]["kept"] and row["paired"]["0.3"]["falls_U_minus_C"] == -18
    assert v["bars"] == dict(nominal_falls=1.25 * 3 + 3, shifted_falls=1.25 * 22 + 3)
    assert "NEXT ROUND: yes" in sc.text(v)


@pytest.mark.parametrize("edit, stop", [
    ({"U9102@1": dict(falls=7)}, "STOP-RETENTION"),             # 7 > 1.25 x 3 + 3 = 6.75
    ({"U9102@1": dict(speed_ratio=0.79)}, "STOP-RETENTION"),
    ({"U9102@1": dict(track_per_step=0.92)}, "STOP-RETENTION"),  # < 0.958 - 0.030
    ({"U9102@0.3": dict(speed_ratio=0.70)}, "STOP-MOVEMENT"),
    ({"U9102@0.3": dict(track_per_step=0.88)}, "STOP-MOVEMENT"),  # < 0.92 - 0.030
    ({"U9102@0.3": dict(falls=31)}, "STOP-SAFETY")])            # > 1.25 x 22 + 3 = 30.5
def test_one_stopped_block_leaves_two_of_three(edit, stop):
    v = sc.readout(policies(edit=edit), [R1], BAR)
    assert v["rounds"][0]["blocks"][1]["stops"] == [stop] and v["continuing"] == [1, 3] and v["next_round"]


def test_retention_bar_edges_and_the_frozen_side_does_not_stop():
    v = sc.readout(policies(edit={"U9101@1": dict(falls=6), "F9102@1": dict(falls=30)}), [R1], BAR)   # 6 <= 6.75
    assert v["continuing"] == [1, 2, 3] and not v["rounds"][0]["blocks"][1]["retention"]["F"]["kept"]


def test_two_stopped_blocks_end_the_protocol():
    v = sc.readout(policies(edit={"U9101@1": dict(falls=9), "U9103@0.3": dict(falls=40)}), [R1], BAR)
    assert v["continuing"] == [2] and not v["next_round"] and "NEXT ROUND: no" in sc.text(v)


def test_round_2_uses_the_one_round_control_and_only_running_blocks():
    r2 = dict(R2, blocks=[b for b in R2["blocks"] if b["block"] != 2])          # block 2 stopped after round 1
    p = policies(edit={"U9102@1": dict(falls=9), "C9201@0.3": dict(falls=1)})
    v = sc.readout(p, [R1, r2], BAR)
    assert [x["continuing"] for x in v["rounds"]] == [[1, 3], [1, 3]] and v["next_round"]
    row = v["rounds"][1]["blocks"][0]
    assert row["tags"]["C"] == "C9201" and row["paired"]["0.3"]["falls_U_minus_C"] == 1 and row["paired"]["0.3"]["ratio_U_C"] == 2.5 / 1.5


def test_gate_stop_needs_no_cells():
    p = policies()
    for f in ("0.3", "1"):
        del p[f"U9203@{f}"], p[f"C9203@{f}"], p[f"F9203@{f}"]
    v = sc.readout(p, [R1, R2], BAR, gates={"r2b3": "NO_STOP_WEIGHT"})
    assert v["rounds"][1]["blocks"][2]["stops"] == ["STOP-GATE"] and v["continuing"] == [1, 2] and v["next_round"]
    assert "STOP-GATE (NO_STOP_WEIGHT)" in sc.text(v)


def test_missing_cell_is_incomplete_and_unequal_exposure_refused():
    p = policies()
    del p["C9202@1"]
    v = sc.readout(p, [R1, R2], BAR)
    assert v["outcome"] == "INCOMPLETE" and v["missing"] == ["C9202@1"] and "INCOMPLETE" in sc.text(v)
    with pytest.raises(sc.BarInvalid, match="exposure differs"):
        sc.readout(policies(edit={"U9101@1": dict(exposure_s=6400.0)}), [R1], BAR)


def test_exposure_scales_the_fall_slack():
    v = sc.readout(policies(expo=25600.0, edit={"U9101@1": dict(falls=9)}), [R1], BAR)     # 2x: 9 <= 1.25 x 3 + 6
    assert v["exposure_multiple"] == 2 and v["bars"]["nominal_falls"] == 9.75 and v["continuing"] == [1, 2, 3]
    assert sc.readout(policies(edit={"U9101@1": dict(falls=9)}), [R1], BAR)["continuing"] == [2, 3]


@pytest.mark.parametrize("b, q", [(1, 1), (2, 2), (3, 2), (4, 3), (6, 4)])
def test_quorum(b, q):
    assert sc.quorum(b) == q


def test_cli_writes_once(tmp_path, capsys):
    inp = tmp_path / "in.json"
    inp.write_text(json.dumps(dict(policies=policies(), rounds=[R1], bar=BAR)))
    assert sc.main(["--input", str(inp), "--out", str(tmp_path / "v.json")]) == 0
    assert json.loads((tmp_path / "v.json").read_text())["next_round"] and (tmp_path / "v.txt").is_file()
    with pytest.raises(FileExistsError):
        sc.main(["--input", str(inp), "--out", str(tmp_path / "v.json")])
    inp.write_text(json.dumps(dict(policies=policies(), rounds=[R1], bar=dict(BAR, min_pairs=2))))
    assert sc.main(["--input", str(inp), "--out", str(tmp_path / "w.json")]) == 3


COST = dict(state="gate_failed", recordings=4, env_steps=1_280_000, exposure_s=25600.0, falls=7, resets=900, refits=1, lanes=0,
            cells=0, wall_s=4000.0, gpu_wall_s=3900.0, record=[])


def test_a_gate_stopped_block_keeps_its_cost_and_totals_count_every_attempt():
    p = policies()
    for f in ("0.3", "1"):
        del p[f"U9203@{f}"], p[f"C9203@{f}"], p[f"F9203@{f}"]
    costs = {"r1": dict(COST, state="done", recordings=12), "r2_b1_U": dict(COST, state="done"), "r2_b3_U": COST,
             "r2_b2_F": dict(COST, state="done", env_steps=None)}
    v = sc.readout(p, [R1, R2], BAR, gates={"r2b3": "NO_STOP_WEIGHT"}, costs=costs)
    gated = v["rounds"][1]["blocks"][2]
    assert gated["stops"] == ["STOP-GATE"] and gated["cost"] == {"r2_b3_U": COST}
    assert v["rounds"][0]["blocks"][1]["cost"] == {"r1": costs["r1"]} and v["rounds"][1]["blocks"][1]["cost"] == {"r2_b2_F": costs["r2_b2_F"]}
    t = v["cost_totals"]
    assert (t["recordings"], t["refits"], t["wall_s"], t["launches"]) == (24, 4, 16000.0, 4) and t["stopped"] == ["r2_b3_U"]
    assert t["env_steps"] is None and t["falls"] == 28                        # one attempt's size unknown: no total claimed
    txt = sc.text(v)
    assert "spent by r2_b3_U (gate_failed): 4 recordings (1280000 env steps, 7 falls, 900 resets)" in txt
    assert "COST of every attempted sub-launch (4; stopped: r2_b3_U): 24 recordings (unknown env steps" in txt
    assert txt.splitlines()[-1].startswith("NEXT ROUND")                      # the launcher's status note
    del p["C9202@1"]
    v = sc.readout(p, [R1, R2], BAR, gates={"r2b3": "NO_STOP_WEIGHT"}, costs=costs)
    assert v["outcome"] == "INCOMPLETE" and v["costs"] == costs and sc.text(v).splitlines()[-1].startswith("T32 READOUT: INCOMPLETE")
