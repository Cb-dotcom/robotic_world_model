"""go2_own_data_dose.py on the small invented pools of test_go2_own_data_pool.py: sizes, balance, nesting, and every rule that must stop it (CPU)."""
import json
import shutil

import numpy as np
import pytest

from test_go2_own_data_pool import P, night, pools  # noqa: F401
import go2_own_data_dose as D  # noqa: E402


@pytest.fixture(scope="module")
def dose(night, pools):  # noqa: F811
    assert D.main(["make", "--pools", str(pools), "--out", str(night / "dose")]) == 0
    return night / "dose"


def tilted(d, arm):
    return set(json.loads((d / arm / "new.json").read_text())["tilted"])


def test_sizes_nesting_and_files(pools, dose, capsys):  # noqa: F811
    assert D.main(["check", "--out", str(dose)]) == 0 and "DOSE POOLS OK" in capsys.readouterr().out
    fall = {f.stem: np.loadtxt(f, delimiter=",")[-1, -1] > .5 for f in (pools / "parts").glob("tilted_*/*.csv")}
    n = {a: {w: sum(fall[x] for x in tilted(dose, a) if x.startswith(w)) for w in ("START", "7101", "s2s")} for a in ("arm1", "arm25", "arm50", "arm2")}
    full = n["arm2"]["START"]
    assert n["arm1"]["s2s"] == 2 * full and all(sum(v.values()) == 2 * full for v in n.values())
    assert [n[a]["START"] for a in ("arm25", "arm50")] == [n[a]["7101"] for a in ("arm25", "arm50")] == [int(full / 4), int(full / 2)]
    own = lambda a: {x for x in tilted(dose, a) if not x.startswith("s2s")}
    assert own("arm25") < own("arm50") < own("arm2") and tilted(dose, "arm50") - own("arm50") < tilted(dose, "arm25") - own("arm25") < tilted(dose, "arm1")
    for a in ("arm25", "arm50"):
        assert len(list((dose / a / "segments").glob("*.csv"))) == 1 + P.OLD_FILES + len(tilted(dose, a)) + len(json.loads((pools / "arm2/new.json").read_text())["calm"])


def test_the_choice_repeats(pools, dose, tmp_path):  # noqa: F811
    assert D.main(["make", "--pools", str(pools), "--out", str(tmp_path / "b")]) == 0
    assert all(tilted(dose, a) == tilted(tmp_path / "b", a) for a in D.SHARE)
    assert D.main(["make", "--pools", str(pools), "--out", str(tmp_path / "b")]) == 1                # never into an old folder


def test_check_finds_changes(pools, dose, tmp_path, capsys):  # noqa: F811
    def broken(change, rehash=True):
        d = tmp_path / f"{change.__name__}{rehash}"
        shutil.copytree(dose, d, symlinks=True)
        change(d)
        if rehash:
            p = json.loads((d / "dose.json").read_text())
            p["files"] = D.digests(d)
            (d / "dose.json").write_text(json.dumps(p))
        assert D.main(["check", "--out", str(d)]) == 1
        return capsys.readouterr().out

    def swap(d):                                                            # 25 % gets the list of 50 %
        (d / "arm25/new.json").write_bytes((d / "arm50/new.json").read_bytes())

    def whole(d):                                                           # 50 % is all of arm 2
        shutil.rmtree(d / "arm50")
        shutil.copytree(d / "arm2", d / "arm50", symlinks=True)

    def test_source(d):
        m = json.loads((d / "arm25/manifest.json").read_text())
        m["sources"]["START7307"] = json.loads((pools / "pools.json").read_text())["test"][0]
        (d / "arm25/manifest.json").write_text(json.dumps(m))
    assert "a file of the new arms changed" in broken(swap, False)
    assert "arm25: other files than planned" in broken(swap)
    assert "arm50: falls" in broken(whole)
    assert "arm25: a test recording" in broken(test_source)
