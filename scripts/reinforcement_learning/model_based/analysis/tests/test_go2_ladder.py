"""START's ladder on small invented data (CPU): the two pools, what must stop them, the shares that are really drawn, the plan's order, the fit script."""
import json
import os
import subprocess

import numpy as np
import pytest

from test_go2_new_share import NEW, make  # noqa: F401
from test_go2_own_data_pool import night  # noqa: F401
from test_go2_step_c_trainer import CLOSED, MB, fit, pool  # noqa: F401
from test_go2_w6 import made  # noqa: F401
import go2_ladder as ld


@pytest.fixture()
def pools(made, tmp_path):  # noqa: F811
    assert ld.main(["pools", "--w6", str(made / "pools"), "--out", str(tmp_path / "p")]) == 0
    return tmp_path / "p"


def test_pools(made, pools, capsys):  # noqa: F811
    new = {x: json.loads((pools / x / "new.json").read_text()) for x in ("lc", "ln")}
    old, fam = json.loads((made / "pools/w6a/new.json").read_text()), json.loads((made / "pools/family.json").read_text())
    assert new["lc"] == dict(calm=old["calm"], tilted=[]) and new["ln"]["calm"] == old["calm"]
    assert set(new["ln"]["tilted"]) == set(old["tilted"]) - set(fam["falls"]["w6a"]) and new["ln"]["tilted"]
    names = lambda d: {f.name for f in (d / "segments").glob("*.csv")}
    assert names(made / "pools/w6a") - names(pools / "lc") == {f"{n}.csv" for n in old["tilted"]}
    assert all(np.loadtxt(pools / "ln/segments" / f"{n}.csv", delimiter=",")[-1, -1] < .5 for n in new["ln"]["tilted"])


@pytest.mark.parametrize("what", ["file", "episode", "w6"])
def test_what_must_stop_them(made, pools, what, capsys):  # noqa: F811
    if what == "file":
        (pools / "lc/new.json").write_bytes((pools / "ln/new.json").read_bytes())
    elif what == "episode":
        f = next(f for f in (pools / "lc/segments").glob("*.csv") if f.name != "manifest.csv")
        f.unlink()
    else:
        p = json.loads((pools / "ladder.json").read_text())
        (pools / "ladder.json").write_text(json.dumps(dict(p, w6_family_sha256="0" * 64)))
    assert ld.main(["check", "--out", str(pools)]) == 1
    assert dict(file="a file of the pools changed", episode="other files than W6's", w6="W6's family changed")[what] in capsys.readouterr().out


@pytest.mark.parametrize("arm", ["lc", "ln"])
def test_the_drawn_shares(pool, tmp_path, arm, monkeypatch, capsys):  # noqa: F811
    d, parts = make(tmp_path / "x", pool, NEW["a"])
    keep = [n for n in parts["tilted"] if np.loadtxt(d / "segments" / f"{n}.csv", delimiter=",")[-1, -1] < .5]
    assert keep and len(keep) < len(parts["tilted"])
    gone = set(parts["tilted"]) - set(keep if arm == "ln" else [])
    rows = [r for r in (d / "segments/manifest.csv").read_text().split() if r.split(",")[0] not in gone]
    (d / "segments/manifest.csv").write_text("\n".join(rows) + "\n")
    for n in gone:
        (d / "segments" / f"{n}.csv").unlink()
    (d / "new.json").write_text(json.dumps(dict(calm=parts["calm"], tilted=keep if arm == "ln" else [])))
    p = fit(d, tmp_path / "out", [*CLOSED, "--new-segments", str(d / "new.json"), "--new-shares", ",".join(map(str, ld.SHARES[arm])), "--iterations", "150", "--draws-only"], load=False)[1]
    n = np.array([sum(v[k] for v in p["new_draws"].values()) for k in range(4)], float)
    assert np.abs(n[:3] / n.sum() - ld.SHARES[arm]).max() < .01 and n[3] == 0 and p["new_shares"] == list(ld.SHARES[arm])


def test_order_of_the_pairs():
    assert [ld.fit_of(k) for k in ld.PAIRS] == [7621, 7622, 7623] * 2 and [ld.ppo_of(k) for k in ld.PAIRS] == list(range(7631, 7637))


def test_fit_script():
    opts = lambda x: subprocess.run(["bash", str(MB / "step_c_fits.sh"), "options", x], env=dict(os.environ, NEW="x"), capture_output=True, text=True, check=True).stdout.split()
    a = opts("w6a")
    a = a[:a.index("--new-falls")]
    assert opts("lc") == a + ["--new-shares", "0.90,0.10,0"] and opts("ln") == a + ["--new-shares", "0.85,0.10,0.05"]
