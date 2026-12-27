#!/usr/bin/env python3
"""W6 (orders 17.20 E, 17.25 B, RULE-w6-carry-over.md): do falls of several practised walkers carry over to a new one? Recording list, pools, draws, reading. CPU only.

arm   new falls                                                              every arm: the same old files, START's calm episodes, START's tilted episodes without a fall
w6a   N of START
w6b   N of START and its three cousins: each gives min(what it has, q)       so the arms differ only in whose falls they hold
q     the largest number for which w6b needs no more falls than START has (w6a); N follows. No model and no result is read.
SISTERS  the six sisters are the test: none of them may be in a pool, whatever the recording.
Old files and episodes as in go2_own_data_pool.py (whole episodes of 56 rows or more, the reset row in front, START's old batch o1 left out).

  list --policy PT --out DIR                                                     START's six training recordings, seeds 8231 to 8236: jobs.txt
  make --start DIR --cousins DIR --sisters LIST.json [LIST.json] --old POOL --out NEW
  check --out DIR                                                                also run by step_c_fits.sh before every fit
  draws --family DIR --seed N --h24 PT --norm NPZ --arms "w6a w6b" --out NEW     go2_family_draws.py on these pools
  read --fits DIR --out NEW --h24 PT --norm NPZ --family DIR --sisters DIR [DIR]  the folders sisters_rec_* with all 36 recordings

READING (17.20 E; 17.22 row 120), fixed before any fit. kept = go2_own_data_read.py, on the sisters' falls; the mean over the sisters with 10 usable falls or more, each once:
  w6b minus w6a +0.10 or more in 3 of 3 seeds   falls of several practised walkers carry over to a new one
  under +0.05 in the mean                       they do not
  otherwise                                     not decided
Exit: 0 done, 1 a rule failed or an error.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "analysis")]
import go2_own_data_pool as P  # noqa: E402
need, sha = P.need, P.sha256

ARMS, SEEDS = ("w6a", "w6b"), (7621, 7622, 7623)
START, START_SEEDS = "START", tuple(range(8231, 8237))
COUSINS = {"ON8201": (8211, 8212), "ON8202": (8213, 8214), "OFF8203": (8215, 8216)}
CALM_ROWS, MIN_N, ORDER = 288000, 20, 6                                          # calm rows as in the own-falls family; ORDER: this choice's own random stream
SISTERS, RECORDINGS, USABLE, CARRY, LITTLE = 6, 36, 10, 0.10, 0.05
FILES = ("segments/manifest.csv", "startup.json", "new.json", "manifest.json")


def make_list(a):
    need(sha(a.policy).startswith(P.WALKERS[START]), f"{a.policy} is not START")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "jobs.txt").write_text("".join(f"START_r{k + 1} {s} {a.policy}\n" for k, s in enumerate(START_SEEDS)))


def recordings(a):
    """{walker: [identity]}, every recording as ordered"""
    out = {START: [P.identity(Path(a.start) / f"START_r{k + 1}/trace.npz") for k in range(len(START_SEEDS))]}
    listed = json.loads((Path(a.cousins) / "list.json").read_text())
    need(listed["use"].startswith("training"), "the cousins' list does not say training")
    for w, seeds in COUSINS.items():
        out[w] = []
        for k in range(len(seeds)):
            x, tag = P.identity(Path(a.cousins) / f"{w}_r{k + 1}/trace.npz"), f"{w}_r{k + 1}"
            need(x["sha256"] == json.loads((Path(a.cousins) / tag / "summary.json").read_text())["trace_sha256"], f"{tag} is not the recording that was checked")
            need(x["checkpoint_sha256"] == listed["walkers"][tag]["checkpoint_sha256"], f"{tag} is another walker than in the list")
            out[w].append(x)
    for w, seeds in {START: START_SEEDS, **COUSINS}.items():
        need([x["seed"] for x in out[w]] == list(seeds) and len({x["checkpoint_sha256"] for x in out[w]}) == 1, f"{w}: other seeds or walkers than ordered")
        need(all(abs(x["floor"] - P.FLOOR) < 1e-6 and abs(x["step_dt"] - 0.02) < 1e-9 for x in out[w]), f"{w}: another floor or step")
    need(all(x["checkpoint_sha256"].startswith(P.WALKERS[START]) for x in out[START]), "START's recordings are of another walker")
    return out


def sister_shas(lists):
    s = {w["checkpoint_sha256"] for f in lists for w in json.loads(Path(f).read_text())["walkers"].values()}
    need(len(s) == SISTERS, f"{len(s)} sisters in the lists, {SISTERS} expected")
    return sorted(s)


def share_out(have):
    """{walker: falls of w6b} and N, from {walker: usable falls}."""
    fits = [q for q in range(1, max(have.values()) + 1) if sum(min(n, q) for n in have.values()) <= have[START]]
    need(fits, f"no equal number of falls: {have}")
    give = {w: min(n, fits[-1]) for w, n in have.items()}
    need(sum(give.values()) >= MIN_N, f"only {sum(give.values())} falls for each arm, {MIN_N} needed")
    return give, sum(give.values())


def plan(name, walker, c):
    """(calm, recoveries, {arm: falls}) as sorted lists of names; c = P.counts of every episode."""
    pick = lambda m: name[m][np.argsort(name[m])]
    calm = []
    rows, left = dict(zip(name, c[:, 1])), CALM_ROWS
    for n in np.random.default_rng([P.SEED, ORDER]).permutation(pick((walker == START) & (c[:, 5] == 0))):
        if rows[n] <= left:
            calm.append(str(n))
            left -= rows[n]
    order = {w: np.random.default_rng([P.SEED, ORDER, i + 1]).permutation(pick((walker == w) & (c[:, 0] > 0))) for i, w in enumerate((START, *COUSINS))}
    give, n = share_out({w: len(v) for w, v in order.items()})
    need(calm, "START has no calm episode")
    return sorted(calm), pick((walker == START) & (c[:, 5] > 0) & (c[:, 0] == 0)).tolist(), {
        "w6a": sorted(order[START][:n].tolist()), "w6b": sorted(sum((order[w][:k].tolist() for w, k in give.items()), []))}


def digests(out):
    return {str(f.relative_to(out)): sha(f) for f in [*sorted((out / "parts").glob("*.csv")), *(out / arm / f for arm in ARMS for f in FILES)]}


def read(folder):
    return [ln.split(",") for ln in (folder / "segments/manifest.csv").read_text().split()[1:]]


def make(a):
    out, old = Path(a.out), Path(a.old).resolve()
    need(not out.exists(), f"{out} exists")
    train, sisters = recordings(a), sister_shas(a.sisters)
    m = json.loads((old / "manifest.json").read_text())
    kept = [r for r in read(old) if not r[0].startswith(f"{P.LEFT_OUT}_")]
    need(m["split_check_ok"] and len(kept) == P.OLD_FILES, f"{old}: {len(kept)} old files, {P.OLD_FILES} expected")
    table, keep = [], {}
    for w, rs in train.items():                                                  # first pass: count; second pass: write the chosen ones
        for x in rs:
            table += [(f"{w}s{x['seed']}_{n}", w, P.counts(r)) for n, r in P.read(x["path"])]
    name, walker, c = np.array([t[0] for t in table]), np.array([t[1] for t in table]), np.array([t[2] for t in table])
    calm, recoveries, falls = plan(name, walker, c)
    chosen = {*calm, *recoveries, *falls["w6a"], *falls["w6b"]}
    (out / "parts").mkdir(parents=True)
    for w, rs in train.items():
        for x in rs:
            for n, r in P.read(x["path"]):
                if (n := f"{w}s{x['seed']}_{n}") in chosen:
                    np.savetxt(out / "parts" / f"{n}.csv", r, delimiter=",", fmt="%.9g")
                    keep[n] = f"{n},{len(r)},{len(r)},1"
    startup = json.loads((old / "startup.json").read_text())
    startup["segments"] = [n for n in startup["segments"] if not n.startswith(f"{P.LEFT_OUT}_")]
    source = {f"{w}s{x['seed']}": x for w, rs in train.items() for x in rs}
    for arm in ARMS:
        d, new = out / arm, dict(calm=calm, tilted=recoveries + falls[arm])
        (d / "segments").mkdir(parents=True)
        for n, *_ in kept:
            (d / "segments" / f"{n}.csv").symlink_to(old / "segments" / f"{n}.csv")
        for n in calm + new["tilted"]:
            (d / "segments" / f"{n}.csv").symlink_to(Path("../../parts") / f"{n}.csv")
        (d / "segments/manifest.csv").write_text("\n".join(["name,steps,rows,num_envs", *(",".join(r) for r in kept), *(keep[n] for n in calm + new["tilted"])]) + "\n")
        (d / "startup.json").write_text(json.dumps(startup))
        (d / "new.json").write_text(json.dumps(new))
        used = {n.split("_env")[0] for n in calm + new["tilted"]}
        (d / "manifest.json").write_text(json.dumps(dict(sources={k: v for k, v in {**m["sources"], **source}.items() if k != P.LEFT_OUT and (k in used or k not in source)},
                                                         split_check_ok=True, split_check="go2_w6.py check", old=str(old)), indent=1))
    (out / "family.json").write_text(json.dumps(dict(train=train, sisters=sisters, old=str(old), falls=falls, files=digests(out), code_sha256=sha(__file__),
                                                     had={w: int(c[walker == w, 0].sum()) for w in train}), indent=1))
    return check(a)


def check(a):
    import pandas as pd
    out = Path(a.out)
    p = json.loads((out / "family.json").read_text())
    train = sum(p["train"].values(), [])
    need(not {x["checkpoint_sha256"] for x in train} & set(p["sisters"]), "a sister is in the training list")
    for x in train:
        need(sha(x["path"]) == x["sha256"], f"{x['path']} changed")
    need(digests(out) == p["files"], "a file of the pools changed")
    c = {f.stem: P.counts(pd.read_csv(f, header=None).values.astype(np.float32)) for f in (out / "parts").glob("*.csv")}
    new = {arm: json.loads((out / arm / "new.json").read_text()) for arm in ARMS}
    fell = {arm: [n for n in v["tilted"] if c[n][0]] for arm, v in new.items()}
    rest = {arm: (v["calm"], [n for n in v["tilted"] if not c[n][0]]) for arm, v in new.items()}
    bad, who = [], lambda n: n.rsplit("_env", 1)[0].rsplit("s", 1)[0]
    if rest["w6a"] != rest["w6b"] or {who(n) for v in rest["w6a"] for n in v} != {START} or any(c[n][5] for n in rest["w6a"][0]) or not all(c[n][5] for n in rest["w6a"][1]):
        bad.append("the arms differ in more than the falls, or a calm or recovery episode is not START's")
    count = {arm: {w: sum(who(n) == w for n in v) for w in p["train"]} for arm, v in fell.items()}
    if len(set(fell["w6a"])) != len(set(fell["w6b"])) or count["w6a"][START] != len(fell["w6a"]) or count["w6b"] != share_out(p["had"])[0] or {k: sorted(v) for k, v in fell.items()} != p["falls"]:
        bad.append(f"falls: {count}")
    olds = {}
    for arm in ARMS:
        files = {f.name: f.resolve() for f in (out / arm / "segments").glob("*.csv") if f.name != "manifest.csv"}
        names = new[arm]["calm"] + new[arm]["tilted"]
        olds[arm] = {k: v for k, v in files.items() if k[:-4] not in names}
        if any(files.get(f"{n}.csv") != (out / "parts" / f"{n}.csv").resolve() for n in names) or sorted(files) != sorted(f"{r[0]}.csv" for r in read(out / arm)) \
                or any(v != Path(p["old"]) / "segments" / k or not v.is_file() or k.startswith(f"{P.LEFT_OUT}_") for k, v in olds[arm].items()):
            bad.append(f"{arm}: other files than planned")
        if {s.get("checkpoint_sha256") for s in json.loads((out / arm / "manifest.json").read_text())["sources"].values()} & set(p["sisters"]):
            bad.append(f"{arm}: a sister is in the pool")
    if olds["w6a"] != olds["w6b"] or len(olds["w6a"]) != P.OLD_FILES:
        bad.append("other old files")
    need(not bad, "; ".join(bad))
    tilted = lambda ns: " / ".join(str(sum(c[n][k] for n in ns)) for k in (2, 3, 4))
    print(f"the same in both arms, START only: {len(rest['w6a'][0])} calm episodes with {sum(c[n][1] for n in rest['w6a'][0])} rows; {len(rest['w6a'][1])} tilted without a fall, rows of 10-20 / 20-30 / 30-45 deg {tilted(rest['w6a'][1])}")
    for arm in ARMS:
        print(f"{arm}: {len(fell[arm])} falls (" + ", ".join(f"{w} {n} of {p['had'][w]}" for w, n in count[arm].items()) + f"), rows of 10-20 / 20-30 / 30-45 deg {tilted(fell[arm])}")
    print(f"W6 POOLS OK: {len(fell['w6a'])} falls for each arm on the same {P.OLD_FILES} old files; no sister in a pool; family {sha(out / 'family.json')[:12]}")
    return 0


def draws(a):
    import go2_family_draws as fd
    fd.fam = sys.modules[__name__]                                               # the same draws and limits, on the pools of this file
    return fd.main(["--family", a.family, "--seed", str(a.seed), "--h24", a.h24, "--norm", a.norm, "--arms", a.arms, "--out", a.out])


# ----------------------------------------------------------------------------- reading

def reading(kept, usable):
    """kept {arm: {seed: {sister: [value, resamples]}}}, usable {sister: falls} -> (lines, {seed: w6b minus w6a})"""
    count = [s for s, n in usable.items() if n >= USABLE]
    if not count:
        return [f"NOT DECIDED: no sister has {USABLE} usable falls"], {}
    mean = lambda arm, seed: np.mean([kept[arm][seed][s] for s in count], 0)
    seeds = [s for s in SEEDS if all(s in kept[arm] for arm in ARMS)]
    diff = {s: mean("w6b", s) - mean("w6a", s) for s in seeds}
    show = lambda v: "{:+.2f} [{:+.2f}, {:+.2f}]".format(v[0], *np.nanpercentile(v[1:], [2.5, 97.5]))
    T = [f"seed {s}: kept, mean of {len(count)} sisters: w6a {mean('w6a', s)[0]:.2f}, w6b {mean('w6b', s)[0]:.2f}, w6b minus w6a {show(v)}" for s, v in diff.items()]
    d = [v[0] for v in diff.values()]
    if len(d) < len(SEEDS):
        return T + [f"NO READING YET: {len(d)} of {len(SEEDS)} seeds"], diff
    said = ("falls of several practised walkers carry over to a new one" if min(d) >= CARRY - 1e-9 else
            "they do not carry over" if np.mean(d) < LITTLE - 1e-9 else "not decided")
    return T + [f"READING: w6b minus w6a {np.mean(d):+.2f} in the mean, lowest {min(d):+.2f}: {said}"], diff


def read_out(a):
    import go2_g0_replay as rp
    import go2_own_data_read as R
    import torch
    torch.set_num_threads(int(R.os.environ.get("OMP_NUM_THREADS", 8)))
    out, p = Path(a.out), json.loads((Path(a.family) / "family.json").read_text())
    need(not out.exists(), f"{out} exists")
    found = {}
    for base in a.sisters:
        for f in sorted(Path(base).glob("*/summary.json")):
            w = json.loads((f.parents[1] / "list.json").read_text())["walkers"][f.parent.name]
            need(f.parent.name not in found and w["checkpoint_sha256"] in p["sisters"], f"{f.parent} is recorded twice or is not a sister")
            need(sha(f.parent / "trace.npz") == json.loads(f.read_text())["trace_sha256"], f"{f.parent}: another file than at its check")
            found[f.parent.name] = w["walker"], f.parent / "trace.npz"
    need(len(found) == RECORDINGS, f"{len(found)} of {RECORDINGS} recordings of the sisters")
    paths = {"H24": a.h24}
    for arm in ARMS:
        for s in SEEDS:
            d = Path(a.fits) / f"{arm}_s{s}"
            need((d / "stop/reload_ok").is_file(), f"{d.name} is not finished")
            need(json.loads((d / "wm.pt.pilot.json").read_text())["new_segments_sha256"] == sha(Path(a.family) / arm / "new.json"), f"{d.name} was not fitted on these pools")
            paths[d.name] = str(d / "stop/wm_stop.pt")
    models = {}
    for n, path in paths.items():
        sd, hist, norm, _ = rp.load_model(path, a.norm, "cpu")
        need(hist == R.H, f"{path}: history {hist}")
        models[n] = sd, norm
    data, both = {}, R.Set()
    for tag, (w, path) in found.items():
        eps = R.up.episodes(str(path))
        data.setdefault(w, R.Set()).add(eps, tag, ("fall",))
        both.add(eps, tag, ("fall",))
    data = {w: x for w, d in data.items() if "fall" in (x := d.pack())}
    usable, both = {w: len(d["fall"]["S"]) for w, d in data.items()}, both.pack()
    S = {n: {**{w: R.score(sd, norm, d)["kept"] for w, d in data.items()}, "pooled": R.score(sd, norm, both)["kept"]} for n, (sd, norm) in models.items()}
    iv = lambda v: "{:.2f} [{:.2f}, {:.2f}]".format(v[0], *np.nanpercentile(v[1:], [2.5, 97.5]))
    T = ["W6: kept on the falls of START's sisters, which are in no training data. x0.30, 8 own steps up to 10 rows before the fall. [95 %, whole episodes]",
         "usable falls: " + ", ".join(f"{w} {n}" + ("" if n >= USABLE else " (does not count)") for w, n in usable.items()),
         "model | " + " | ".join([*data, "all falls pooled"])]
    T += [f"{n} {sha(paths[n])[:12]} | " + " | ".join(iv(v) for v in x.values()) for n, x in S.items()]
    lines, diff = reading({arm: {s: S[f"{arm}_s{s}"] for s in SEEDS} for arm in ARMS}, usable)
    T += lines
    print("\n".join(T))
    out.mkdir(parents=True)
    num = lambda v: [float(v[0]), *(float(x) for x in np.nanpercentile(v[1:], [2.5, 97.5]))]
    (out / "w6.json").write_text(json.dumps(dict(usable=usable, kept={n: {w: num(v) for w, v in x.items()} for n, x in S.items()}, difference={s: num(v) for s, v in diff.items()},
        models={n: sha(x) for n, x in paths.items()}, reading=lines, family_sha256=sha(Path(a.family) / "family.json"), tool_sha256=sha(__file__)), indent=1))
    (out / "w6.txt").write_text("\n".join(T) + "\n")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    modes = dict(list=(make_list, ("policy", "out")), make=(make, ("start", "cousins", "sisters", "old", "out")), check=(check, ("out",)),
                 draws=(draws, ("family", "seed", "h24", "norm", "arms", "out")), read=(read_out, ("fits", "family", "sisters", "h24", "norm", "out")))
    for mode, (_, names) in modes.items():
        s = sub.add_parser(mode)
        for n in names:
            s.add_argument(f"--{n}", required=True, **(dict(nargs="+") if n == "sisters" else {}))
    a = p.parse_args(argv)
    try:
        return modes[a.mode][0](a) or 0
    except (ValueError, OSError, KeyError) as e:
        print(f"W6 STOP: {type(e).__name__}: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
