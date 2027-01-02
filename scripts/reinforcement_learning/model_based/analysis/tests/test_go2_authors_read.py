"""go2_authors_read.py: the four rows, the guards and the early stop, on made-up numbers."""
import json
from pathlib import Path
import sys

import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1])]
import go2_authors_read as r  # noqa: E402


def m(shown=.05, kept=.2, lean45=.1, walking=1.5, s2=.85, calm=.01, control=False):
    return dict(shown=shown, kept=[kept, 0, 1], lean45=lean45, walking=[walking, 0, 9], s2_kept=[s2, 0, 1], calm=dict(START=calm, s2=.01), control=control)


C = {n: m(control=True) for n in ("H24", "twin A", "twin B", "old 7501", "old 7502", "old 7503")}
run = lambda *x: r.verdict(dict(enumerate(x)), C["H24"])[0]
good, short, data, between, miss = m(.25, .5, .3), m(.12, .5, .15), m(), m(.05, .32), m(.25, .5, .3, s2=.74)


@pytest.mark.parametrize("models, row", [
    ((good,) * 3, 1), ((m(.20, .40, .20),) * 3, 1), ((good, good, short), 2), ((m(.25, .5, .19),) * 3, 2),                # 20 % only with the stop: row 2
    ((m(.19, .6, .3),) * 3, 2), ((m(.3, .36, .3),) * 3, 2), ((data,) * 3, 3), ((m(.10, .30),) * 3, 3), ((data, data, short), 4),
    ((good, good, m(.25, .5, .3, walking=2.9)), 4), ((data, data, m(calm=.07)), 4)])
def test_rows(models, row):
    assert run(*models) == row


@pytest.mark.parametrize("models, row", [
    ((miss,), None), ((miss, miss), "no"), ((miss, good), 4), ((good, miss), 4), ((between,), 4),                          # the five cases of 17.96 A
    ((good,), None), ((data,), None), ((good, good), None), ((data, data), None), ((short,), None), ((good, data), 4), ((m(.11, .2),), 4)])
def test_early_stop(models, row):
    assert run(*models) == row


def test_say(tmp_path, capsys):
    (tmp_path / "c").mkdir(), (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    (tmp_path / "c/numbers.json").write_text(json.dumps(C))
    for d, x in (("a", good), ("b", data)):
        (tmp_path / d / "numbers.json").write_text(json.dumps({"H24": C["H24"], f"authors {d}": x}))
    go = lambda *x: r.main(["verdict", "--controls", str(tmp_path / "c"), "--models", *(str(tmp_path / y) for y in x)])
    assert go("a") == 0 and go("a", "b") == 4 and "STOP HERE" in capsys.readouterr().out and go("a", "a") == 1


def test_the_known_numbers_must_be_given(capsys):
    line = ["measure", "--norm", "n", "--tools", "t", "--root", "r", "--out", "o"]
    with pytest.raises(SystemExit):
        r.main(line)
    assert "--known" in capsys.readouterr().err
    x = dict(kept=[.304, 0, 1], walking=[2.504, 0, 9], shown=.071)                # made up
    assert r.known(x) == (.30, 2.50, 7) and r.known(x) != (.31, 2.50, 7)
