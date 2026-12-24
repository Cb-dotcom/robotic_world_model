#!/usr/bin/env python3
"""Left-right mirror copies of the Go2 recordings, and the two pools of the mirror test (orders 17.13 B). CPU.

One row of a segment: state 45 (lin vel, ang vel, gravity, joint pos, joint vel, torque), action 12, contact 8, termination 1.
Joints are joint-major (4 hips, 4 thighs, 4 calves), contacts are 4 thighs then 4 feet; legs always FL FR RL RR
(flat_env_cfg.SystemContactCfg and the sensor's body order; tests/test_go2_mirror.py shows it on a recording).
Mirror: y -> -y. Vectors change y, rotation speeds change x and z, legs swap left and right, hip joints change sign
(default pose: hips +0.1 left, -0.1 right, thighs and calves equal on both sides). Termination stays.
The command is not in a row, so nothing else has to change. A segment's first row is its reset row: it is mirrored with the rest.

  go2_mirror.py build PARENT OUT      OUT/a = PARENT without START (o1); OUT/b = the same files plus <source>m_env... copies
  go2_mirror.py check OUT             reads both pools again and compares them
  go2_mirror.py pair A.json B.json    two fit records (wm.pt.pilot.json): same recipe, same draws per group, b's pool twice a's
The copies are made on the text of the numbers (swap columns, switch the sign), so mirroring twice gives the same bytes.
Exit: 0 done, 1 a rule is broken (the message says which).
"""
import json
from pathlib import Path
import shutil
import sys

import numpy as np

LEGS = [1, 0, 3, 2]
JOINTS = [4 * j + k for j in range(3) for k in LEGS]
PERM = np.array(list(range(9)) + [b + j for b in (9, 21, 33, 45) for j in JOINTS] + [57 + k for k in LEGS] + [61 + k for k in LEGS] + [65])
SIGN = np.array([1, -1, 1, -1, 1, -1, 1, -1, 1] + ([-1] * 4 + [1] * 8) * 4 + [1] * 9, np.float32)
OUT_OF_POOL = "o1"                                                             # START


def mirror(x, first=0):
    """x [..., n]: the columns first .. first + n - 1 of a row (0: state or whole row, 45: action, 57: contact)."""
    c = slice(first, first + x.shape[-1])
    return x[..., PERM[c] - first] * SIGN[c].astype(x.dtype)


def mirror_text(text):
    cols, out = list(zip(PERM.tolist(), (SIGN < 0).tolist())), []
    for line in text.splitlines():
        v = line.split(",")
        if len(v) != len(PERM):
            raise SystemExit(f"MIRROR: a row has {len(v)} columns, not {len(PERM)}")
        out.append(",".join((v[p][1:] if v[p][0] == "-" else "-" + v[p]) if neg else v[p] for p, neg in cols))
    return "\n".join(out) + "\n"


def mirrored(name):
    tag, rest = name.split("_env")
    return f"{tag}m_env{rest}"


def build(parent, out):
    from pre_reset_transitions import sha256
    parent, out = Path(parent), Path(out)
    man, start = (json.loads((parent / f).read_text()) for f in ("manifest.json", "startup.json"))
    lines = (parent / "segments/manifest.csv").read_text().splitlines()
    need(man["split_check_ok"], "the parent pool's split check is not ok")
    keep = lambda name: name.split("_env")[0] != OUT_OF_POOL
    rows = [x.split(",", 1) for x in lines[1:] if keep(x)]
    startup = [n for n in start["segments"] if keep(n)]
    sources = {t: s for t, s in man["sources"].items() if t != OUT_OF_POOL}
    for arm in "ab":
        d = out / arm
        (d / "segments").mkdir(parents=True)                                   # fails if the pool exists
        for n, _ in rows:
            shutil.copyfile(parent / f"segments/{n}.csv", d / f"segments/{n}.csv")
        r, s, src = list(rows), list(startup), dict(sources)
        if arm == "b":
            for n, _ in rows:
                (d / f"segments/{mirrored(n)}.csv").write_text(mirror_text((parent / f"segments/{n}.csv").read_text()))
            r += [(mirrored(n), x) for n, x in rows]
            s += [mirrored(n) for n in startup]
            src.update({f"{t}m": dict(x, mirror_of=t) for t, x in sources.items()})
        (d / "segments/manifest.csv").write_text("\n".join([lines[0], *(",".join(x) for x in r)]) + "\n")
        (d / "startup.json").write_text(json.dumps(dict(segments=s, rule=start["rule"]), indent=1))
        (d / "manifest.json").write_text(json.dumps(dict(
            rule=f"parent pool without {OUT_OF_POOL}" + ("; every segment also mirrored left-right (go2_mirror.py)" if arm == "b" else ""),
            parent=str(parent), parent_manifest_sha256=sha256(parent / "manifest.json"), sources=src, reset_torque=man["reset_torque"],
            segments=len(r), startup_segments=len(s), split_check_ok=True, split_check_from="parent",
            outputs=dict(segments_manifest_sha256=sha256(d / "segments/manifest.csv"), startup_json_sha256=sha256(d / "startup.json")),
            code_sha256=sha256(__file__)), indent=1))
        print(f"pool {arm}: {len(r)} segments, {len(s)} start segments")


def need(ok, text):
    if not ok:
        raise SystemExit(f"MIRROR FAIL: {text}")


def check(out):
    """Every file again, one at a time: the copies as numbers, twice mirrored as bytes, and the counts the trainer sees."""
    import pandas as pd
    import go2_t16_horizon_pilot as hp
    out, pools = Path(out), {}
    for arm in "ab":
        d = out / arm
        m, names = json.loads((d / "manifest.json").read_text()), json.loads((d / "startup.json").read_text())["segments"]
        t = pd.read_csv(d / "segments/manifest.csv")
        need(sorted(p.stem for p in (d / "segments").glob("*_env*.csv")) == sorted(t["name"]) and set(names) <= set(t["name"]), f"{arm}: files and lists differ")
        need(m["split_check_ok"] and {n.split("_env")[0] for n in t["name"]} == set(m["sources"]) and OUT_OF_POOL not in m["sources"], f"{arm}: sources")
        c = dict(files=len(t), rows=0, falls=0, recoveries=0, start_segments=len(names))
        for n, steps in zip(t["name"], t["steps"]):
            x = pd.read_csv(d / f"segments/{n}.csv", header=None).values.astype(np.float32)
            need(x.shape == (steps, len(PERM)), f"{n}: {x.shape}")
            ev = hp.event_rows([(n, steps, x, 1)], 1)[0]
            c["rows"] += steps; c["falls"] += len(ev["fall"]); c["recoveries"] += len(ev["recovery"])
            if arm == "b" and n in pools["a"][1]:
                text = (d / f"segments/{n}.csv").read_text()
                need(text == (out / f"a/segments/{n}.csv").read_text(), f"{n}: differs between the pools")
                copy = (d / f"segments/{mirrored(n)}.csv").read_text()
                need(copy != text and mirror_text(copy) == text, f"{n}: mirrored twice is not the file")
                need(np.array_equal(pd.read_csv(d / f"segments/{mirrored(n)}.csv", header=None).values.astype(np.float32), mirror(x)), f"{n}: wrong copy")
        pools[arm] = c, set(t["name"]), names
        print(f"pool {arm}: {c}", flush=True)
    a, b = pools["a"], pools["b"]
    need({k: 2 * v for k, v in a[0].items()} == b[0], "pool b is not twice pool a")
    need(b[1] == a[1] | {mirrored(n) for n in a[1]} and b[2] == a[2] + [mirrored(n) for n in a[2]], "pool b holds other segments")
    print("MIRROR CHECK PASS")


SAME = ("script_sha256", "init_sha256", "norm_sha256", "aux_sha256", "seed", "lr", "max_grad_norm", "iterations", "num_mini_batches", "mini_batch_size", "forecast",
        "eligible_forecast", "startup_forecast", "forecast_groups", "reach_fall", "event_weight", "event_span", "fall_share", "match_target_rows", "state_loss",
        "open_spread", "backward_per_head", "startup_p", "startup_shapes", "startup_minibatches", "rows_per_update", "draws_only")
TWICE = ("pool_rows", "pool_falls", "event_recoveries", "standard_windows", "startup_windows", "event_windows", "skipped_short_segments")


def pair(a, b):
    a, b = (json.loads(Path(p).read_text()) for p in (a, b))
    bad = [k for k in SAME if a[k] != b[k]] + [k for k in TWICE if b[k] != 2 * a[k]]
    bad += [f"group {g}: {k}" for g in a["groups"] for k in ("updates", "windows", "rows", "target_rows") if a["groups"][g][k] != b["groups"][g][k]]
    need(not bad, f"the two fits also differ in {bad}")
    for g, t in a["groups"].items():
        print(f"group {g}: updates {t['updates']}, windows {t['windows']}, rows {t['rows']}, target rows {t['target_rows']} in both; "
              f"fall rows {t['fall_rows']} / {b['groups'][g]['fall_rows']}")
    print(f"fall share expected {a['fall_share_expected']:.5f} / {b['fall_share_expected']:.5f}; different falls {a['different_falls']} of {a['pool_falls']} / "
          f"{b['different_falls']} of {b['pool_falls']}\nMIRROR PAIR PASS: same recipe, same draws per group; pool b is twice pool a")


if __name__ == "__main__":
    sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent / "analysis")]
    mode = sys.argv[1:2] and {"build": build, "check": check, "pair": pair}.get(sys.argv[1])
    if not mode or len(sys.argv) != (3 if mode is check else 4):
        raise SystemExit(__doc__)
    mode(*sys.argv[2:])
