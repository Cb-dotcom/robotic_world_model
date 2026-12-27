"""The reading of the H24 control (orders 17.45 C). Runs in its own process: the module sets the arms of go2_practice.py."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

CODE = """
import json, sys
import go2_practice_h24 as p
h, e, key, val, drop = json.loads(sys.argv[1])
row = lambda n: dict(falls=n, seconds=1000., error=.1, tracking=.92, speed_ratio=.9)
W = {"START": {f: row(62) for f in ("x0.30", "x1.0")}}
for s, a, b in zip(p.gp.FIT_SEEDS, h, e):
    W[f"h24_s{s}"], W[f"e0_s{s}"] = ({f: row(n) for f in ("x0.30", "x1.0")} for n in (a, b))
if key: W[key[0]][key[1]][key[2]] = val
if drop: del W[drop]
print(p.reading(W)[0])
"""
E0 = [7, 5, 4]


@pytest.mark.parametrize("h,key,val,drop,want", [
    ([12, 10, 10], None, 0, None, "The data in e0"), ([11, 10, 10], None, 0, None, "Not decided"), ([30, 30, 4], None, 0, None, "Not decided"),
    ([7, 7, 6], None, 0, None, "Practice alone"), ([7, 7, 7], None, 0, None, "Not decided"), ([20, 20, 20], None, 0, "START", "Not interpretable"),
    ([20, 20, 20], None, 0, "h24_s7602", "Not interpretable"), ([1, 1, 1], ["h24_s7601", "x1.0", "speed_ratio"], .799, None, "Not interpretable"),
    ([20, 20, 20], ["h24_s7603", "x0.30", "tracking"], .8899, None, "Not interpretable"), ([20, 20, 20], ["h24_s7603", "x0.30", "tracking"], .89, None, "The data in e0"),
    ([20, 20, 20], ["e0_s7603", "x0.30", "tracking"], .5, None, "The data in e0"), ([20, 20, 20], ["h24_s7603", "x1.0", "falls"], 99, None, "The data in e0")])
def test_reading(h, key, val, drop, want):
    r = subprocess.run([sys.executable, "-c", CODE, json.dumps([h, E0, key, val, drop])], cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
    assert r.stdout.startswith(want), r.stdout + r.stderr[-500:]
