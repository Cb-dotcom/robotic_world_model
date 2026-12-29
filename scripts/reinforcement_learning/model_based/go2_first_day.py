#!/usr/bin/env python3
"""First day (orders 17.67 C, 17.69 B, RULE-first-day.md): H24's recipe with one new source, 10.7 robot minutes of START with hard random commands. CPU only.

arm  new data                                      old / calm / recoveries / falls, shares of the standard draws
fd   the run's recoveries and falls                90 / 0 / 5 / 5
fr   the run's recoveries, no falling episode      95 / 0 / 5 / 0
The run holds one calm episode; it would be drawn thousands of times, so it is left out and its share stays with the old data (as orders 17.56).
Old = the 2,660 files of T16, six walkers, none of them START. Nothing the own-falls family added is used.

  bundle --live DIR DIR DIR --out NEW.npz        laptop: the episodes of the three random arms, one file (P.read, as every pool); --arm es or ep: of the spread arm or of the plain rule
  pools  --bundle NPZ --old POOL --out NEW       NEW/s<seed>/{fd,fr}; POOL = a pool folder whose new.json names what is NOT old (e1 on the laptop, w6a on the workstation)
  check  --out NEW/s<seed>                       also run by step_c_fits.sh before every fit
  shares --fit DIR                               the draws of one fit are the planned ones
Exit: 0 done, 1 a rule failed or an error.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "analysis")]
import go2_own_data_pool as P  # noqa: E402
need, sha, load = P.need, P.sha256, lambda f: json.loads(Path(f).read_text())

RUNS = {7601: 7431, 7602: 7432, 7603: 7433}                                       # pair and fit seed: collection seed
START, OLD = "c9602925006d", ("f030k", "f100k")
SHARES = {"fd": (0.90, 0.0, 0.05, 0.05), "fr": (0.95, 0.0, 0.05, 0.0)}
STARTUP = "2c2365ee98be"                                                         # the trainer's startup rows in every fit of the own-falls family and of the live run; they follow the order of the old files
OLD_DIGEST = "93be91c1fcf2"                                                               # names and bytes of the old files and of startup.json
FILES = ("segments/manifest.csv", "startup.json", "new.json", "manifest.json")
listing = lambda d: [ln.split(",") for ln in (Path(d) / "segments/manifest.csv").read_text().split()[1:]]


def kind(rows):
    c = P.counts(rows)
    return "fall" if c[0] else "recovery" if c[-1] else "calm"


def bundle(a):
    need(not Path(a.out).exists(), f"{a.out} exists")
    out, meta = {}, {}
    file = dict(er="random", es="spread", ep="rule")[a.arm]
    for d in map(Path, a.live):
        x = load(d / "pools/family.json")["train"][a.arm]                        # the recording the live run's own checks accepted
        pair = {v: k for k, v in RUNS.items()}[x["seed"]]
        need(Path(x["path"]).stem == file and sha(x["path"]) == x["sha256"] and x["checkpoint_sha256"].startswith(START) and abs(x["floor"] - P.FLOOR) < 1e-6 and pair not in meta, f"{x['path']}: not the arm {a.arm} of START")
        eps = {f"D{x['seed']}_{n}": r.astype(np.float32) for n, r in P.read(x["path"])}
        meta[pair] = dict(x, episodes={n: kind(r) for n, r in eps.items()})
        out.update(eps)
        print(f"pair {pair}: " + ", ".join(f"{list(meta[pair]['episodes'].values()).count(k)} {k}" for k in ("fall", "recovery", "calm")))
    need(sorted(meta) == sorted(RUNS), "the three pairs, each once")
    np.savez_compressed(a.out, meta=json.dumps(meta), **out)
    print(f"BUNDLE OK {a.out} sha256 {sha(a.out)[:12]}, {Path(a.out).stat().st_size / 1e6:.1f} MB")


def old_part(pool):
    """[manifest rows in the pool's own order], digest of the old files of a pool (sorted)"""
    pool = Path(pool)
    new = load(pool / "new.json")
    rows = [r for r in listing(pool) if r[0] not in {*new["calm"], *new["tilted"]}]      # the order decides the startup rows: never sort
    need(len(rows) == P.OLD_FILES and all(r[0].startswith(OLD) for r in rows), f"{pool}: {len(rows)} old files, {P.OLD_FILES} of T16 expected")
    h = hashlib.sha256(sha(pool / "startup.json").encode())
    for r in sorted(rows):
        h.update(f"{r[0]} {sha(pool / 'segments' / f'{r[0]}.csv')}\n".encode())
    return rows, h.hexdigest()[:12]


def pools(a):
    out, old = Path(a.out), Path(a.old).resolve()
    need(not out.exists(), f"{out} exists")
    rows, digest = old_part(old)
    need(digest == OLD_DIGEST, f"the old files are not the pinned ones: {digest}, {OLD_DIGEST} expected")
    sources = {k: v for k, v in load(old / "manifest.json")["sources"].items() if k.startswith(OLD)}
    need(len(sources) == 12 and not any(str(v.get("checkpoint_sha256")).startswith(START) for v in sources.values()), "not the twelve old recordings, or START is in them")
    with np.load(a.bundle, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        for pair, x in meta.items():
            top = out / f"s{pair}"
            (top / "parts").mkdir(parents=True)
            for n, k in x["episodes"].items():
                need(kind(z[n]) == k, f"{n}: not the kind it was")
                if k != "calm":
                    np.savetxt(top / "parts" / f"{n}.csv", z[n], delimiter=",", fmt="%.9g")
            for arm in SHARES:
                mine = [n for n, k in sorted(x["episodes"].items()) if k == "recovery" or (k == "fall" and arm == "fd")]
                d = top / arm
                (d / "segments").mkdir(parents=True)
                for n, *_ in rows:
                    (d / "segments" / f"{n}.csv").symlink_to((old / "segments" / f"{n}.csv").resolve())
                for n in mine:
                    (d / "segments" / f"{n}.csv").symlink_to(Path("../../parts") / f"{n}.csv")
                (d / "segments/manifest.csv").write_text("\n".join(["name,steps,rows,num_envs", *(",".join(r) for r in rows), *(f"{n},{len(z[n])},{len(z[n])},1" for n in mine)]) + "\n")
                (d / "startup.json").write_bytes((old / "startup.json").read_bytes())
                (d / "new.json").write_text(json.dumps(dict(calm=[], tilted=mine)))
                own = {k: v for k, v in x.items() if k != "episodes"}
                (d / "manifest.json").write_text(json.dumps(dict(sources={**sources, f"D{x['seed']}": own}, split_check_ok=True, split_check="go2_first_day.py check"), indent=1))
            (top / "first_day.json").write_text(json.dumps(dict(pair=int(pair), bundle_sha256=sha(a.bundle), old=str(old), old_digest=digest, episodes=x["episodes"],
                                                                files={str(f.relative_to(top)): sha(f) for f in [*(top / arm / f for arm in SHARES for f in FILES), *sorted((top / "parts").glob("*.csv"))]}), indent=1))
    for pair in meta:
        check(argparse.Namespace(out=out / f"s{pair}"))


def check(a):
    out = Path(a.out)
    p = load(out / "first_day.json")
    need({f: sha(out / f) for f in p["files"]} == p["files"], "a file of the pools changed")
    rows, digest = old_part(p["old"])
    need(digest == p["old_digest"] == OLD_DIGEST, "the old files changed")
    for arm in SHARES:
        d, new = out / arm, load(out / arm / "new.json")
        mine = [n for n, k in p["episodes"].items() if k == "recovery" or (k == "fall" and arm == "fd")]
        files = {f.stem: f.resolve() for f in (d / "segments").glob("*.csv") if f.name != "manifest.csv"}
        want = {**{r[0]: (Path(p["old"]) / "segments" / f"{r[0]}.csv").resolve() for r in rows}, **{n: (out / "parts" / f"{n}.csv").resolve() for n in mine}}
        need(new["calm"] == [] and sorted(new["tilted"]) == sorted(mine) and files == want and [r[0] for r in listing(d)] == [*(r[0] for r in rows), *sorted(mine)], f"{arm}: other files than planned")
        k = [p["episodes"][n] for n in mine]
        print(f"{arm}: {len(rows)} old files, {k.count('recovery')} own recoveries, {k.count('fall')} own falls, no calm episode, {sum(int(r[2]) for r in listing(d)) / 1e6:.2f} million rows")
    print(f"FIRST DAY POOLS OK: pair {p['pair']}, {sha(out / 'first_day.json')[:12]}")


def shares(a):
    p, arm = load(Path(a.fit) / "wm.pt.pilot.json"), Path(a.fit).name.split("_s")[0]
    n = np.sum(list(p["new_draws"].values()), 0) / np.sum(list(p["new_draws"].values()))
    want = SHARES[arm]
    need(p["startup_sha256"].startswith(STARTUP), f"{arm}: other startup rows than in e1 and the live run: {p['startup_sha256'][:12]}, {STARTUP} expected (the order of the old files)")
    got = (n[0], n[1], n[2], n[4] if arm == "fd" else 0.0)
    need(p["new_falls"] == (0.05 if arm == "fd" else None) and n[3] == 0 and all(abs(x - y) <= 0.005 for x, y in zip(got, want)), f"{arm}: drew {n.round(4).tolist()}, planned {want}")
    print(f"DRAWS OK {Path(a.fit).name}: old {got[0]:.4f}, calm {got[1]:.4f}, own recoveries {got[2]:.4f}, own falls {got[3]:.4f}; all fall windows {p['fall_share_expected']:.4f}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    modes = dict(bundle=(bundle, ("out",)), pools=(pools, ("bundle", "old", "out")), check=(check, ("out",)), shares=(shares, ("fit",)))
    for mode, (_, names) in modes.items():
        s = sub.add_parser(mode)
        for n in names:
            s.add_argument(f"--{n}", required=True)
        if mode == "bundle":
            s.add_argument("--live", nargs=3, required=True)
            s.add_argument("--arm", choices=("er", "es", "ep"), default="er")
    a = p.parse_args(argv)
    try:
        modes[a.mode][0](a)
        return 0
    except (ValueError, OSError, KeyError) as e:
        print(f"FIRST DAY STOP: {type(e).__name__}: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
