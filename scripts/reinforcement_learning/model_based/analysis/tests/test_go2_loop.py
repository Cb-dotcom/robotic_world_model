"""go2_loop.py on made-up falls (CPU): the reading's words, the guard, the normal floor, the gate."""
import json
from pathlib import Path
import sys

import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[2])]
import go2_loop as g  # noqa: E402


def made(tmp, falls, floor=None, slow=(), without=(), question="e1", start=(60, 20), name="loop"):
    """falls {arm: [pair 1, 2, 3] falls in one recording on x0.30}; floor the same on the normal floor; slow = walkers that miss the guard; without = blocks that are not recorded"""
    floor = floor or {}
    W = {"START": ("START", 0, *start), **{f"{x}_{k}": (x, k, falls[x][k - 1], floor.get(x, [20, 20, 20])[k - 1]) for x in falls for k in (1, 2, 3)}}
    for n, (x, k, slip, normal) in W.items():
        base = next((b for b, w in g.WHO.items() if x in w), "start")
        for b in (base if x == "START" else f"{base}{k}", f"floor_{base}{k}" if base in ("day", "old", "nofalls") else f"floor_{base}"):
            if b in without:
                continue
            d = tmp / "tests" / b
            d.mkdir(parents=True, exist_ok=True)
            rec = json.loads((d / "list.json").read_text())["recordings"] if (d / "list.json").exists() else []
            for kind, fl, s in g.BLOCKS[b]:
                r = f"{n}_{kind}_{fl}_s{s}"
                rec.append(dict(name=r, walker=n))
                (d / r).mkdir()
                (d / r / "summary.json").write_text(json.dumps(dict(walker=n, group=x, pair=k, kind=kind, floor=fl, seed=s, falls=slip if fl == "x0.30" else normal, seconds=10240., tracking=.7, speed_ratio=.7 if n in slow else .9,
                                                                    speed_error=.3, changes=800, fall_within_1500ms=.1)))
            (d / "list.json").write_text(json.dumps(dict(recordings=rec)))
    (tmp / "models.json").write_text(json.dumps(dict(cost={str(s): dict(random=dict(falls=41, robot_minutes=10.7), spread=dict(falls=60, robot_minutes=10.7)) for s in g.FITS})))
    (tmp / "ramp.json").write_text(json.dumps(dict(walkers={"START": {"hard x0.30": dict(falls=314)}, "START with ramp": {"hard x0.30": dict(falls=50)}})))
    both = lambda x, a, b: {"group": x, "hard x0.30": dict(falls=a), "hard x1.0": dict(falls=b)}
    (tmp / "exam.json").write_text(json.dumps(dict(walkers=dict(START=both("START", 314, 67), A9401=both("A", 185, 120), C9401=both("C", 25, 69), ON3701=both("ON", 40, 58)))))
    (tmp / "kept.json").write_text(json.dumps(dict(pairs={"7601": dict(kept=.7)})))
    if question in ("old", "nofalls"):
        return None
    code = g.main(["read", "--out", str(tmp), "--question", question, "--files", str(tmp), "--ramp", str(tmp / "ramp.json"), "--exam", str(tmp / "exam.json"), "--kept", str(tmp / "kept.json"), "--name", name])
    return (code, None) if code else (json.loads((tmp / f"{name}.json").read_text())["readings"], (tmp / f"{name}.txt").read_text())


ALL = dict(before=[20] * 3, random=[5] * 3, spread=[5] * 3)
day = lambda tmp, h24, first, **k: made(tmp, dict(h24=h24, first=first), question="day", **k)


@pytest.mark.parametrize("first, half", [([10, 10, 10], True), ([30, 30, 30], True), ([30, 30, 31], False), ([5, 5, 60], False)])
def test_day_reading_2(tmp_path, first, half):                                 # START falls 60 times in a recording, h24 100 times
    R, t = day(tmp_path, [100] * 3, first)
    assert R["first"]["result"] == "safer" and R["half_of_START"] == half and ("at most half of START's own falls" in R["sentences"]["first"]) == half and t.count("READING |") == 1 and t.count("READING 2 |") == 1


@pytest.mark.parametrize("h24, first, word", [([60] * 3, [30] * 3, "safer"), ([60] * 3, [30, 30, 31], "not shown"), ([60, 60, 60], [10, 10, 60], "not shown"), ([30] * 3, [60] * 3, "less safe"), ([3] * 3, [0] * 3, "not decided")])
def test_day_words(tmp_path, h24, first, word):
    R, t = day(tmp_path, h24, first)
    assert R["first"]["result"] == word and ("first" in R["sentences"]) == (word == "safer") == ("READING 2" in t)


@pytest.mark.parametrize("h24, first, than_h24, than_start", [(20, 25, False, False), (20, 26, True, False), (20, 27, True, True), (30, 27, False, True), (30, 25, False, False)])
def test_day_normal_floor(tmp_path, h24, first, than_h24, than_start):         # two recordings, three walkers: 6 x 20 = 120 for START, limit 153; 6 x 25 = 150, 6 x 26 = 156
    first, start = first, 20
    R, _ = day(tmp_path, [60] * 3, [10] * 3, floor=dict(h24=[h24] * 3, first=[first] * 3), start=(60, start))
    lim = lambda b: 6 * first > 1.25 * 6 * b + 3
    s = R["sentences"]["first"]
    assert ("more often on the normal floor" in s) == lim(h24) and ("more often than START on the normal floor" in s) == lim(start)


def test_day_beside(tmp_path):
    _, t = day(tmp_path, [100] * 3, [10] * 3)
    for x in ("START 314; A 185; C 25; ON 40", "START 67; A 120; C 69; ON 58", "START with the ramp 50, START itself 314", "pair 7603: 26 own usable falls in 10.7", "7601 0.70", "96 robot minutes", "never repaired", "Why is open"):
        assert x in t, x
    assert "NOT COMPLETE" not in t and "PRELIMINARY" not in t


@pytest.mark.parametrize("slow", ["h24_2", "first_3"])
def test_day_guard(tmp_path, slow):
    R, _ = day(tmp_path, [100] * 3, [10] * 3, slow=(slow,))
    assert R["first"]["result"] == "not decided" and R["sentences"] == {}


def test_day_without_the_floor(tmp_path):
    R, t = day(tmp_path, [100] * 3, [10] * 3, without=("floor_day2",))
    assert R["sentences"] == {} and "PRELIMINARY" in t and "NO SENTENCE YET | first" in t and "NOT COMPLETE: floor_day2" in t


def test_e1(tmp_path):
    R, t = made(tmp_path, dict(before=[20, 20, 20], random=[5, 6, 7], spread=[5, 5, 25]), dict(random=[20, 25, 32]))
    assert R["random"]["result"] == "safer" and R["spread"]["result"] == "not shown" and R["more_on_the_normal_floor"] == dict(random=True, spread=False)      # 154 falls, the limit is 1.25 x 120 + 3 = 153
    assert R["sentences"] == {"random": g.WORDS["random"] + ", and more often on the normal floor."} and t.count("SENTENCE |") == 1 and t.count("READING |") == 2 and "NOT COMPLETE" not in t
    assert "do not say which one is better" in t and "no difference expected" not in t and "READING 2" not in t


@pytest.mark.parametrize("before, slow", [([3, 3, 3], ()), ([20] * 3, ("random_2",)), ([20] * 3, ("before_1",))])
def test_not_decided(tmp_path, before, slow):
    R, _ = made(tmp_path, dict(before=before, random=[1] * 3, spread=[1] * 3), slow=slow)
    assert R["random"]["result"] == "not decided" and "random" not in R["sentences"]


@pytest.mark.parametrize("without, spread", [(("spread2",), False), (("floor_spread",), True)])
def test_a_missing_arm_changes_nothing_else(tmp_path, without, spread):
    (tmp_path / "x").mkdir(), (tmp_path / "y").mkdir()
    R, t = made(tmp_path / "x", ALL, without=without)
    S, _ = made(tmp_path / "y", ALL)
    assert ("spread" in R) == spread and "spread" not in R["sentences"] and R["random"] == S["random"] and R["sentences"]["random"] == S["sentences"]["random"] and f"NOT COMPLETE: {without[0]}" in t


def test_without_the_main_question_nothing_is_read(tmp_path):
    assert made(tmp_path, ALL, without=("main3",))[0] == 1 and not (tmp_path / "loop.json").exists()


def control(tmp, old, h24=(100,) * 3, first=(10,) * 3, slow=(), change=False, without=()):
    main, out = tmp / "main", tmp / "old"
    main.mkdir(), out.mkdir()
    R, _ = made(main, dict(h24=list(h24), first=list(first)), question="day", name="day")
    made(out, dict(old=list(old)), question="old", slow=slow, without=without)
    if change:
        f = next((main / "tests/day1").glob("first_1*s8472/summary.json"))
        f.write_text(json.dumps(dict(json.loads(f.read_text()), falls=11)))
    code = g.main(["read_old", "--out", str(out), "--main", str(main), "--name", "old"])
    return (code, None, R) if code else (json.loads((out / "old.json").read_text())["readings"], (out / "old.txt").read_text(), R)


@pytest.mark.parametrize("old, first, word, also", [([100] * 3, [10] * 3, "safer", False), ([20] * 3, [10] * 3, "safer", True), ([19, 20, 20], [10] * 3, "not shown", True), ([90, 90, 10], [10] * 3, "not shown", False),
                                                    ([3] * 3, [3] * 3, "not decided", True), ([5] * 3, [10] * 3, "less safe", True)])
def test_control_words(tmp_path, old, first, word, also):
    R, t, _ = control(tmp_path, old, first=first)
    assert R["first_old"]["result"] == word and R["sentence"].startswith("The new minutes made" if word == "safer" else "It is not shown") and ("ALSO SAFER" in t) == also and t.count("READING |") == t.count("SENTENCE |") == 1


def test_control_guard_and_inputs(tmp_path):
    for x in "abcd":
        (tmp_path / x).mkdir()
    R, t, _ = control(tmp_path / "a", [100] * 3, slow=("old_2",))
    assert R["first_old"]["result"] == "not decided" and "GUARD MISSED: old_2" in t and "It is not shown" in R["sentence"]
    assert control(tmp_path / "b", [100] * 3, change=True)[0] == 1                       # another reading 1 than the one that was read
    assert control(tmp_path / "c", [100] * 3, without=("floor_old3",))[0] == 1


@pytest.mark.parametrize("first, code", [([10] * 3, 0), ([90] * 3, 3)])
def test_control_only_after_safer(tmp_path, first, code):
    control(tmp_path, [100] * 3, first=first)
    assert g.main(["wanted", "--main", str(tmp_path / "main")]) == code and g.main(["wanted", "--main", str(tmp_path)]) == 1


def nofalls(tmp, arm, old=None, first=(10,) * 3, floor=None, slow=()):
    main, out, con = (tmp / x for x in ("main", "nf", "old"))
    main.mkdir(), out.mkdir(), con.mkdir()
    made(main, dict(h24=[100] * 3, first=list(first)), question="day", name="day")
    made(out, dict(nofalls=list(arm)), dict(nofalls=floor or [20] * 3), question="nofalls", slow=slow)
    if old:
        made(con, dict(old=list(old)), question="old")
    code = g.main(["read_nofalls", "--out", str(out), "--main", str(main), "--control", str(con), "--exam", str(main / "exam.json"), "--ramp", str(main / "ramp.json"), "--name", "nofalls"])
    return (code, None) if code else (json.loads((out / "nofalls.json").read_text())["readings"], (out / "nofalls.txt").read_text())


@pytest.mark.parametrize("arm, old, word, also", [([50] * 3, None, "safer", None), ([50] * 3, [100] * 3, "safer", False), ([50] * 3, [20] * 3, "safer", True), ([50, 50, 51], None, "not shown", None), ([10, 10, 100], None, "not shown", None), ([200] * 3, None, "less safe", None)])
def test_nofalls_words(tmp_path, arm, old, word, also):
    R, t = nofalls(tmp_path, arm, old)
    assert R["nofalls_h24"]["result"] == word and ("sentence" in R) == (word == "safer") and t.count("READING |") == 1 and ("NOT THERE: old" in t) == (old is None) and "41, 28 and 26" in t and "START with the ramp 50" in t and "C 25" in t
    if "sentence" in R:
        assert R["sentence"] == "START had at most half the falls after practice in the model refitted with the 10.7 robot minutes, also when the episodes with a fall were left out of the data, compared with practice in H24 alone" + ("; the refit alone also lowered the falls." if also else ".")


def test_nofalls_floor_and_guard(tmp_path):
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    R, _ = nofalls(tmp_path / "a", [10] * 3, floor=[26] * 3)                            # 156 falls, both limits are 153
    assert R["sentence"].endswith("H24 alone, and more often on the normal floor, and more often than START on the normal floor.")
    R, t = nofalls(tmp_path / "b", [10] * 3, slow=("nofalls_2",))
    assert R["nofalls_h24"]["result"] == "not decided" and "sentence" not in R and "GUARD MISSED: nofalls_2" in t


@pytest.mark.parametrize("new, one", [("old", "first"), ("nofalls", "h24"), ("first", "h24")])
@pytest.mark.parametrize("change, good", [({}, True), ({"git": dict(commit="b", dirty=False, status=[])}, None), ({"git": dict(commit="a", dirty=True, status=[])}, False), ({"git": dict(commit="a", dirty=None, error="x")}, False),
                                          ({"task": "other"}, False), ({"runtime": dict(rsl_rl=dict(git=dict(commit="d", dirty=False)))}, False)])
def test_same(tmp_path, new, one, change, good):
    """only the control and nofalls may come from another commit of this repository, and never with changed code"""
    main, out = tmp_path / "main", tmp_path / "out"
    for root, arm, more in ((main / "day", one, {}), (main / "day" if new == "first" else out, new, change)):
        d = root / f"run_{arm}"
        d.mkdir(parents=True), (root / "trained").mkdir(exist_ok=True)
        (d / "p.pt").write_text(arm)
        (d / "run_args.json").write_text(json.dumps({"task": "go2_flat", "git": dict(commit="a", dirty=False, status=[]), "runtime": dict(rsl_rl=dict(git=dict(commit="c", dirty=False))), "run_num": arm, "world_model_checkpoint": dict(sha256=arm), **more}))
        (root / f"trained/{arm}_s7601.json").write_text(json.dumps(dict(arm=arm, pair=1, policy=str(d / "p.pt"), policy_sha256=g.sha(d / "p.pt"), run_dir=str(d))))
    code = g.main(["same", "--out", str(main if new == "first" else out), "--pair", "1", "--arm", new, "--main", str(main)])
    assert code == (0 if (new != "first" if good is None else good) else 1)


@pytest.mark.parametrize("falls, code", [([7, 6, 6], 3), ([7, 7, 6], 0)])
def test_gate(tmp_path, falls, code, capsys):
    d = tmp_path / "tests/gate"
    W = [("START", 0, 60), *((f"e1_s{s}", k, n) for k, (s, n) in enumerate(zip(g.FITS, falls), 1))]
    for n, k, f in W:
        (d / n).mkdir(parents=True)
        (d / n / "summary.json").write_text(json.dumps(dict(walker=n, group="x", pair=k, kind="hard", floor="x0.30", seed=8471, falls=f, seconds=10240., tracking=.7, speed_ratio=.9, speed_error=.3, changes=800, fall_within_1500ms=.1)))
    (d / "list.json").write_text(json.dumps(dict(recordings=[dict(name=n, walker=n) for n, *_ in W])))
    assert g.main(["gate", "--out", str(tmp_path)]) == code and ("NO ROOM" in capsys.readouterr().out) == bool(code)
