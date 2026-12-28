"""Jobs 4 and 7: weight search, reading table, guards and left-out blocks on invented numbers (CPU)."""
import json
from pathlib import Path
import sys

import pytest

MB = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(MB), str(MB / "analysis")]
import go2_control as c  # noqa: E402


@pytest.mark.parametrize("cost, first, what", [
    (lambda w: w, 0.3, "take"),                                                # cost grows with the weight
    (lambda w: 3 * w / (1 + w) ** 2, 0.1, "none"),                             # its top is 0.75 of ON's: no weight fits
    (lambda w: 5 * w / (1 + w) ** 2, 0.05, "take"),                            # top 1.25: found on the small side
    (lambda w: 8 * w / (1 + w) ** 2, 40.0, "take"),
    (lambda w: 0.5, 1.0, "none")])
def test_weight_search(cost, first, what):
    tried = []
    while (n := c.next_weight(1.0, first, tried))[0] == "try":
        tried.append((n[1], cost(n[1])))
        assert len(tried) <= c.TRIES
    assert n[0] == what, (n, tried)
    if what == "take":
        assert abs(cost(n[1]) - 1) <= 0.20
        assert cost(2 * n[1]) > cost(n[1]) or cost(1.0) != 1.25                # the weight on the small side of the top


def test_table():
    ok, near = {("on", x): True for x in ("off", "mix", "const", "near")} | {(x, "off"): False for x in ("mix", "const", "near")}, dict(mix=False, const=False, near=False)
    say = lambda **t: c.label({**ok, **{tuple(k.split("_")): v for k, v in t.items()}}, near)
    assert say(on_off=False).startswith("nothing more is read") and say(on_off=None) == "not decided"
    assert say() == "the brake needs the uncertainty of the walker's own state"
    assert say(on_near=False, near_off=True) == say(on_near=None) and say(on_near=None).endswith("stays open")
    assert say(on_mix=False, mix_off=True) == say(on_const=False, const_off=True) == "not decided"
    near.update(mix=True, const=True, near=True)
    assert say(on_near=False, near_off=True) == "it matters where the cost falls, but staying near START does the same" and say(on_near=False).endswith("stays open")
    assert say(on_const=False, const_off=True).startswith("a constant cost") and say(on_const=False, const_off=True, on_mix=False, mix_off=True).startswith("a constant cost")
    assert say(on_mix=False, mix_off=True).startswith("a cost with the same size and timing")
    assert say(on_mix=None, mix_off=True) == say(on_const=None, const_off=True) == say(on_const=False) == "not decided"


def test_better_is_the_test_of_t37():
    on, off = dict(zip(range(1, 7), (1, 0, 5, 2, 4, 2))), dict(zip(range(1, 7), (20, 9, 44, 30, 31, 21)))
    assert c.better(on, off)[0] is True and c.better(off, on)[0] is False and c.better(on, on)[0] is False
    assert c.better({k: on[k] for k in (1, 2, 3, 4)}, off)[0] is None


def fake4(out, monkeypatch, falls, cost=None, slow=(), own=None):
    cost, falls, own = cost or {}, {"const": 20, **falls}, own or {}
    (out / "tests").mkdir(parents=True)
    (out / "reps").write_text("2\n")
    (out / "weight.json").write_text('{"weight": 2.0}')
    names = [f"{x}_m{k}_{r}" for r in (1, 2) for k in c.BLOCKS for x in c.ARMS4]
    monkeypatch.setattr(c.gp, "walkers", lambda _: {n: dict(name=n, near_distance=.1) for n in names})
    monkeypatch.setattr(c, "watched", lambda t, key: own.get(t["name"], .01) if key == "group_correlation" else 0.)
    monkeypatch.setattr(c, "course", lambda t: [(.1, .4, 100)] * 3)
    monkeypatch.setattr(c, "paid", lambda t: cost.get(t["name"], 1.0))
    row = lambda n, f: dict(start_falls=f, speed2=.6, track2=.7, falls=3, speed=.5 if n in slow else .9, track=.9, hard_falls=9, hard_speed_error=.3)
    def numbers(d):
        if d.name == "0":
            return dict(START=row("START", 0))
        k, r = d.name.split("_")
        return {f"{x}_m{k}_{r}": row(f"{x}_m{k}_{r}", falls.get(f"{x}_m{k}_{r}", falls[x])) for x in c.ARMS4}
    monkeypatch.setattr(c, "numbers", numbers)


def test_reading_leaves_out_only_what_missed(tmp_path, monkeypatch):
    read = lambda d: (c.main(["read4", "--out", str(d)]), json.loads((d / "penalty_control.json").read_text()))[1]
    falls = dict(on=2, off=25, mix=20, near=2)
    fake4(tmp_path / "a", monkeypatch, falls)
    r = read(tmp_path / "a")
    assert r["left_out"] == [] and r["reading"].endswith("staying near START does the same")
    fake4(tmp_path / "b", monkeypatch, dict(falls, near=20))
    assert read(tmp_path / "b")["reading"].startswith("the brake needs")
    # near misses its cost in two models with both seeds: no reading against near, ON against OFF keeps six models
    fake4(tmp_path / "c", monkeypatch, dict(falls, near=20), {f"near_m{k}_{r}": 1.3 for k in (1, 2) for r in (1, 2)})
    r = read(tmp_path / "c")
    assert r["reading"].endswith("stays open") and len(r["left_out"]) == 4 and "6 models" in r["comparisons"][0] and "only 4 models" in r["comparisons"][3]
    # one seed of one model missed: the other seed stands for it
    fake4(tmp_path / "d", monkeypatch, dict(falls, near=20), {"mix_m1_1": 1.06}, slow=("off_m2_2",))
    r = read(tmp_path / "d")
    assert r["reading"].startswith("the brake needs") and sorted(r["left_out"]) == ["mix_m1_1: cost 1.060 of ON, correlation with the own value 0.010", "off_m2_2: walking guard"]
    # a shuffled value that still knows the own one does not count
    fake4(tmp_path / "e", monkeypatch, dict(falls, near=20), own={f"mix_m{k}_{r}": .2 for k in (1, 2) for r in (1, 2)})
    r = read(tmp_path / "e")
    assert r["reading"] == "not decided" and len(r["left_out"]) == 4 and "correlation" in r["left_out"][0]


def test_a_reading_that_hangs_on_removed_walkers_is_not_decided(tmp_path, monkeypatch):
    # OFF falls a lot only in the walkers that miss the guard: without them ON is not better, with them it is
    slow = tuple(f"on_m{k}_1" for k in (1,)) + tuple(f"on_m{k}_2" for k in (1,))
    fake4(tmp_path / "a", monkeypatch, dict(on=2, off=25, mix=20, near=20, on_m1_1=400, on_m1_2=400), slow=slow)
    c.main(["read4", "--out", str(tmp_path / "a")])
    r = json.loads((tmp_path / "a/penalty_control.json").read_text())
    assert r["reading"] == "not decided" and r["with_guard_misses"].startswith("nothing more is read") and "kept in" in (tmp_path / "a/penalty_control.txt").read_text()


def test_sisters_reading(tmp_path, monkeypatch):
    T = [dict(name=f"{a}_{s}_{j}", arm=a, sister=s, block=i, rep=j) for i, s in enumerate(c.SISTERS7, 1) for j in (1, 2, 3) for a in "hf"]
    (tmp_path / "list.json").write_text(json.dumps(dict(sisters={}, trainings=T)))
    odd = []
    def collect(dirs, plan):
        k = int(dirs[0].name)
        names = [("START", 30), *((s, 50) for s in c.SISTERS7)] if not k else [(t["name"], 40 if t["arm"] == "h" else 10 if t["rep"] < 3 or not odd else 41) for t in T if t["block"] == k]
        return {n: dict(group="x", pair=k, **{}) | {q: dict(falls=f, seconds=1., tracking=.4 if n == "f_ON2001_2" else .9, speed_ratio=.9, speed_error=.1) for q in (("hard", "x0.30"), ("usual", "x1.0"))} for n, f in names}
    monkeypatch.setattr(c.ex, "collect", collect)
    assert c.main(["read7", "--out", str(tmp_path)]) == 0
    r = json.loads((tmp_path / "sisters_practise.json").read_text())
    assert r["readings"]["F_H"]["result"] == "safer" and r["readings"]["H_before"]["result"] == "not shown" and list(r["guard_missed"]) == ["f_ON2001_2"]
    assert "kept in: SAFER" in (tmp_path / "sisters_practise.txt").read_text()
    assert "by fit seed 60 / 240, 50 / 200, 60 / 240" in r["readings"]["F_H"]["numbers"]
    monkeypatch.setattr(c.ex, "pair_rule", lambda *a: ("safer", "x"))          # one fit seed goes the other way: not shown
    odd.append(1)
    assert c.main(["read7", "--out", str(tmp_path)]) == 0
    assert json.loads((tmp_path / "sisters_practise.json").read_text())["readings"]["F_H"]["result"] == "not shown"
    # the word hangs on the trainings that missed the guard: not decided
    odd.clear()
    monkeypatch.setattr(c.ex, "pair_rule", lambda new, old, gone=(): ("safer" if sum(new.values()) != 60 else "not shown", "x"))
    monkeypatch.setattr(c.ex, "missed", lambda W, *a: {"f_ON2001_2": ["slow"], "f_ON2001_1": ["slow"], "f_ON2001_3": ["slow"]})
    assert c.main(["read7", "--out", str(tmp_path)]) == 0
    assert json.loads((tmp_path / "sisters_practise.json").read_text())["readings"]["F_H"]["result"] == "not decided"
