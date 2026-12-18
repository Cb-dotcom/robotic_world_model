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
    assert "spent by r2_b3_U (gate_failed): 4 recordings (1280000 env steps, 7 recording falls, 900 resets)" in txt
    assert "COST of every attempted sub-launch (4; stopped: r2_b3_U): 24 recordings (unknown env steps" in txt
    assert txt.splitlines()[-1].startswith("NEXT ROUND")                      # the launcher's status note
    del p["C9202@1"]
    v = sc.readout(p, [R1, R2], BAR, gates={"r2b3": "NO_STOP_WEIGHT"}, costs=costs)
    assert v["outcome"] == "INCOMPLETE" and v["costs"] == costs and sc.text(v).splitlines()[-1].startswith("T32 READOUT: INCOMPLETE")


# ---------------------------------------------------------------- R1, R2, R3 and the T29 OFF pilot (reporting only)
def rows(rd, status=None, cost=None):
    """Block status rows as the launcher builds them (every planned block, status complete unless given)."""
    status = status or {}
    return [dict(block=b["block"], seed=b["seed"], tags={a: b[a] for a in "UCF"}, status=status.get(b["block"], ("complete", ""))[0],
                 detail=status.get(b["block"], ("complete", ""))[1], cost=(cost or {}).get(b["block"], {})) for b in rd["blocks"]]


def test_r1_and_r2_use_t28s_rule_on_every_complete_block():
    v = sc.readouts(policies(), {1: rows(R1), 2: rows(R2)}, BAR)
    assert v["R1"]["label"] == "R1 on 3 of 3 blocks: PASS" and v["R2"]["label"] == "R2 on 3 of 3 blocks: PASS"
    r = v["R1"]["verdict"]
    assert r["vs_frozen"]["result"] == r["vs_start"]["result"] == "IMPROVED" and r["retention"]["result"] == "KEPT"
    assert [p["F"] for p in v["R2"]["verdict"]["t19"]["pairs"]] == ["F9201", "F9202", "F9203"]     # R2: the frozen chain
    assert [p["F"] for p in r["t19"]["pairs"]] == ["F9101", "F9102", "F9103"]
    # T28's rule exactly: one block with U not fewer than F at x0.30 fails vs Frozen; nominal 7 > 1.25 x 3 + 3 loses retention
    v = sc.readouts(policies(edit={"U9102@0.3": dict(falls=20), "U9203@1": dict(falls=7)}), {1: rows(R1), 2: rows(R2)}, BAR)
    assert v["R1"]["label"].startswith("R1 on 3 of 3 blocks: FAIL (Mixed vs Frozen at x0.30 ")
    assert v["R2"]["label"] == "R2 on 3 of 3 blocks: FAIL (Mixed nominal retention LOST in 1 pairs)"


def test_fewer_blocks_are_named_and_every_block_is_listed():
    cost = {3: {"r2_b3_U": dict(COST, stages={"record.attempt1": dict(state="error", wall_s=500.0),
                                                "record": dict(state="gate_failed", wall_s=1400.0)})}}
    st = {3: ("stopped", "r2_b3_U STOP-GATE (gate_failed:record: CALIBRATION_DEGENERATE)")}
    v = sc.readouts(policies(), {1: rows(R1), 2: rows(R2, st, cost)}, BAR)
    assert v["R2"]["label"] == ("R2 on 2 of 3 blocks: PARTIAL, DESCRIPTIVE ONLY (a scientific PASS needs all 3 planned "
                                "blocks); on these blocks the rule's criteria were met")
    assert v["R2"]["scientific_pass"] is False and v["R3"]["label"].startswith("R3 on 2 of 3 blocks:")
    assert [b["status"] for b in v["R2"]["blocks"]] == ["complete", "complete", "stopped"]
    t = sc.readout_text(v["R2"])
    assert "block 3 seed 9203: stopped (r2_b3_U STOP-GATE (gate_failed:record: CALIBRATION_DEGENERATE))" in t
    assert "spent by r2_b3_U (gate_failed): 4 recordings" in t and "failed / retried attempts: record.attempt1 error (500 s), record gate_failed (1400 s)" in t
    none = sc.readouts(policies(), {1: rows(R1), 2: rows(R2, {k: ("not run", "stop rule after round 1") for k in (1, 2, 3)})}, BAR)
    assert none["R2"]["label"] == "R2 on 0 of 3 blocks: NOT COMPUTED (no complete block)"
    assert "block 1 seed 9201: not run (stop rule after round 1)" in sc.readout_text(none["R3"])
    p = policies()
    del p["U9201@1"]
    assert sc.readouts(p, {1: rows(R1), 2: rows(R2)}, BAR)["R2"]["label"] == "R2 on 3 of 3 blocks: INCOMPLETE (missing U9201@1)"


@pytest.mark.parametrize("edit, want", [
    ({}, ("SECOND REFIT HELPS", "NO CLEAR INCREMENT")),                                   # x0.30 2 vs 20 in every block
    ({f"U920{k}@0.3": dict(falls=20) for k in (1, 2)}, ("NO CLEAR INCREMENT", "NO CLEAR INCREMENT")),   # fewer in 1 block only
    ({f"U920{k}@1": dict(falls=9) for k in (1, 2, 3)}, ("SECOND REFIT HELPS", "SECOND REFIT HURTS")),   # gm 9.5/4.5 >= 1.25
    ({"U9201@1": dict(falls=9), "U9202@1": dict(falls=9)}, ("SECOND REFIT HELPS", "SECOND REFIT HURTS")),  # gm 1.65, more in 2
    ({"C9203@0.3": dict(speed_ratio=0.79)}, ("NOT INTERPRETABLE", "NO CLEAR INCREMENT"))])         # C stops walking at x0.30
def test_r3_labels_and_thresholds(edit, want):
    v = sc.readouts(policies(edit=edit), {1: rows(R1), 2: rows(R2)}, BAR)["R3"]
    assert (v["frictions"]["0.3"]["label"], v["frictions"]["1"]["label"]) == want
    assert v["label"] == f"R3 on 3 of 3 blocks: x0.3 {want[0]}; nominal {want[1]}"
    assert v["thresholds"] == dict(continuity=0.5, helps_gm_max=0.80, hurts_gm_min=1.25, min_blocks=2, planned_blocks=3)
    assert '"helps_gm_max": 0.8' in sc.readout_text(v)


def test_r3_hurts_needs_two_blocks_with_more_falls():
    p = policies(edit={"U9201@1": dict(falls=30)})                                   # gm (30.5/4.5)^(1/3) = 1.89, more in 1
    assert sc.increment(p, rows(R2), BAR)["frictions"]["1"]["label"] == "NO CLEAR INCREMENT"
    p = policies(edit={"U9201@1": dict(falls=30), "U9202@1": dict(falls=5)})
    assert sc.increment(p, rows(R2), BAR)["frictions"]["1"]["label"] == "SECOND REFIT HURTS"


def test_rule_texts_match_the_frozen_bars():
    b, I = sc.s19.BAR, sc.INCREMENT
    assert (b["shifted"]["gm_falls_ratio_max"], b["retention"]["fall_factor"], b["retention"]["fall_slack"], b["continuity"]) == (0.80, 1.25, 3.0, 0.5)
    assert (b["shifted"]["speed_min"], b["shifted"]["track_margin_vs_START"], b["retention"]["track_margin"]) == (0.80, 0.030, 0.030)
    for k in ("R1", "R2"):
        assert all(x in sc.RULES[k] for x in ("<= 0.80", "1.25 x START + 3", "(U + 0.5) / (ref + 0.5)", "every block", "START - 0.030"))
    assert I["hurts_gm_min"] == 1 / I["helps_gm_max"] and "gm <= 0.80 AND U fewer falls in >= 2 blocks" in sc.RULES["R3"]
    assert "gm >= 1.25 (= 1 / 0.80) AND U more falls in >= 2 blocks" in sc.RULES["R3"] and "No pass / fail" in sc.RULES["OFF"]


def test_off_pilot_is_descriptive_on_off_minus_on():
    p = policies()
    for b in R1["blocks"]:
        p[f"OFF{b['seed']}@0.3"], p[f"OFF{b['seed']}@1"] = P(5, 0.90, 0.94), P(3, 0.93, 0.95)
    r = [dict(block=b["block"], seed=b["seed"], ON=b["U"], OFF=f"OFF{b['seed']}", status="complete", detail="", cost={}) for b in R1["blocks"]]
    v = sc.off_readout(p, r, BAR)
    assert v["label"] == sc.OFF_LABEL == "T29 descriptive pilot (3 blocks; sensitivity: 2-fold effect detected ≤ 0.12)"
    d = v["frictions"]["0.3"]
    assert [x["falls_ON_minus_OFF"] for x in d["blocks"]] == [-3, -3, -3] and d["falls_ON"] == 6 and d["falls_OFF"] == 15
    assert abs(d["blocks"][0]["speed_ON_minus_OFF"] + 0.02) < 1e-12 and v["frictions"]["1"]["blocks"][0]["falls_ON_minus_OFF"] == 1
    assert "pass" not in json.dumps({k: v[k] for k in ("label", "frictions")}).lower()
    r[2] = dict(r[2], status="failed", detail="r1_off error")
    assert sc.off_readout(p, r, BAR)["label"].startswith("T29 descriptive pilot (2 of 3 blocks; the 3-block sensitivity")
    p["OFF9101@1"] = P(3, 0.93, 0.95, 6400.0)
    assert sc.off_readout(p, r, BAR)["label"].endswith("NOT COMPARABLE (unequal exposure)")


# ---------------------------------------------------------------- independent review 2026-12-18: regressions
@pytest.mark.parametrize("n_done", [1, 2])
def test_r1_r2_partial_blocks_never_pass(n_done):
    """The reviewer's case: PASS on 1 of 3 blocks. Fewer than the planned blocks is PARTIAL, DESCRIPTIVE ONLY."""
    st = {k: ("stopped", "STOP-GATE") for k in (1, 2, 3)[n_done:]}
    v = sc.readouts(policies(), {1: rows(R1, st), 2: rows(R2, st)}, BAR)
    for k in ("R1", "R2"):
        assert "PASS" not in v[k]["label"].replace("a scientific PASS needs", "") and "PARTIAL, DESCRIPTIVE ONLY" in v[k]["label"]
        assert v[k]["scientific_pass"] is False and v[k]["full"] is False and v[k]["verdict"]["passes"]   # criteria met, no PASS
        assert v[k]["label"].startswith(f"{k} on {n_done} of 3 blocks: PARTIAL")


def test_r1_full_three_blocks_is_the_only_pass_and_stop_rule_is_unchanged():
    v = sc.readouts(policies(), {1: rows(R1), 2: rows(R2)}, BAR)
    assert v["R1"]["scientific_pass"] is True and v["R1"]["label"] == "R1 on 3 of 3 blocks: PASS"
    # the same block set gives the same continuation decision as before the fix (2 of 3 continue, quorum 2)
    r = sc.readout(policies(edit={"U9102@1": dict(falls=9)}), [R1], BAR)
    assert r["continuing"] == [1, 3] and r["next_round"] and r["quorum"] == 2
    # a partial FAIL is still descriptive, never FAIL as a scientific label
    st = {3: ("failed", "r1 error")}
    f = sc.readouts(policies(edit={"U9101@0.3": dict(falls=20)}), {1: rows(R1, st)}, BAR)["R1"]
    assert "PARTIAL, DESCRIPTIVE ONLY" in f["label"] and "criteria were not met" in f["label"] and not f["scientific_pass"]


@pytest.mark.parametrize("edit, want", [
    # the reviewer's case: nominal U speed 0.10, tracking 0.40 with fewer falls than C -> no HELPS
    ({f"U920{k}@1": dict(falls=0, speed_ratio=0.10, track_per_step=0.40) for k in (1, 2, 3)}, "NOT INTERPRETABLE"),
    ({"U9201@1": dict(falls=0, speed_ratio=0.79)}, "NOT INTERPRETABLE"),            # < nominal speed_min 0.80
    ({"C9202@1": dict(track_per_step=0.927)}, "NOT INTERPRETABLE"),                 # < START(nominal) 0.958 - 0.030
    ({"C9202@1": dict(track_per_step=0.929)}, "NO CLEAR INCREMENT"),                # >= 0.928: moves
    # x0.30 track 0.91 passes vs START(x0.30) 0.92 - 0.03 but would fail vs START(nominal) 0.958 - 0.03: surface's own START
    ({**{f"U920{k}@0.3": dict(track_per_step=0.91) for k in (1, 2, 3)}, **{f"C920{k}@0.3": dict(track_per_step=0.91) for k in (1, 2, 3)}},
     "SECOND REFIT HELPS@0.3")])
def test_r3_movement_guard_on_both_surfaces(edit, want):
    v = sc.readouts(policies(edit=edit), {1: rows(R1), 2: rows(R2)}, BAR)["R3"]
    fr, lab = ("0.3", want.split("@")[0]) if "@" in want else ("1", want)
    assert v["frictions"][fr]["label"] == lab
    if lab == "NOT INTERPRETABLE":
        assert "SECOND REFIT HELPS" not in v["frictions"]["1"]["label"]
    assert "nominal: speed_ratio >= 0.80 and tracking >= START(nominal) - 0.030" in sc.RULES["R3"]


def test_cost_parts_keep_collection_off_and_trace_falls_apart():
    costs = {"r1": dict(COST, state="done", recordings=12, falls=5), "r2_b1_F": dict(COST, state="done", falls=2),
             "r1_off": dict(COST, state="done", recordings=0, env_steps=0, exposure_s=0.0, falls=0, resets=0, lanes=3, cells=12),
             "r1_traces": dict(COST, state="done", recordings=18, falls=40)}
    t = sc.cost_totals(costs)
    assert t["falls"] == 47 and t["parts"]["core collection"]["falls"] == 7 and t["parts"]["diagnostic traces"]["falls"] == 40
    assert t["parts"]["diagnostic traces"]["recordings"] == 18 and t["parts"]["T29 OFF pilot"]["cells"] == 12
    v = sc.readout(policies(), [R1], BAR, costs=costs)
    txt = sc.text(v)
    core = next(x for x in txt.splitlines() if x.startswith("  core collection: "))
    assert core.startswith("  core collection: 16 recordings (2560000 env steps, 7 recording falls")
    assert "  diagnostic traces: 18 recordings" in txt and "40 recording falls" in txt and "evaluation falls are the cells'" in txt
