#!/usr/bin/env python3
"""Audit an EXISTING T38 output (t38.json of go2_t38_spawn_mechanism.py, commit e5b1434 or later) without rerunning
anything. Stdlib only, read only, prints to stdout.

Prints, per T32 lane and START (section R1-R3, T32 pilot physics) and apart from it the T29 open-loop replay (section R4):
  - exact falls by step bin with the episodes at risk, and the kept / dropped episode counts per recording;
  - closed loop per model: UNROUNDED counts with their denominators (copies = episodes x heads, episodes) of imagined
    stops by step 50, imagined max tilt >= 20 deg, physical falls by step 50 and recorded max tilt >= 20 deg, also split
    by physics outcome. A JSON of e5b1434 stores shares and row counts only: count = share x rows, checked to be an
    integer. e5b1434 counted a stop at p >= 0.5; the imagination stops at p > 0.5 (envs/go2_flat.py:130), the same except
    at p == 0.5 exactly. The masked (after first stop) values exist only in JSONs of the 22 Dec v2 commit;
  - finiteness: the Tab skips non-finite values, so a valid row with a non-finite predicted state (nRMSE, u), stop logit
    (p_stop) or tilt (|tilt err|) is a missing row. Checked: every model metric has exactly the physics rows of its lane
    per step segment, std32 rows equal the startup-on-std32 rows, and the closed-loop copy means have 50 x episodes rows
    (tilt gap: the physics rows of steps 1-50). Assumes the recorded tilt itself is finite;
  - per-step profiles of steps 1-50 with denominators where the JSON stores them (v2), else what can be derived;
  - pre-fall alignment and the bank check (v2), the bank pins (any version).
Usage: t38_read.py <t38.json | its folder | a glob matching exactly one of them>
Exit: 0 read, every check passed; 1 a check failed or the run listed problems (each printed); 2 no / several / unreadable.
"""
import glob
import json
import sys
from pathlib import Path

PINS = dict(bank="75971b5acca4", q=0.390)
Q_TOL = 5e-4
CL_STEPS = 50
MOD = ("e", "ae", "ang", "nrmse", "u", "p_stop")
CL_COPY = ("stop50", "imag_max_tilt_ge20", "imag_max_tilt_ge20_through_stop", "cum_stop50")
CL_EP = ("episode_any_copy_stop50", "phys_fall_le50", "phys_max_tilt_ge20")
FAIL = []


def bad(msg):
    FAIL.append(msg)
    return msg


def fmt(v):
    return "nan" if v is None else f"{v:.4g}"


def count(d, what):
    """{k, n} from a v2 'counts' entry, or from an e5b1434 describe() entry (share x rows, checked to be an integer)."""
    if "k" in d:
        return d["k"], d["n"]
    n = d["rows"]["all"]
    k = (d["mean"]["all"] or 0.0) * n
    if what not in ("cum_stop50",) and abs(k - round(k)) > 1e-6:
        bad(f"{what}: share x rows = {k} is not an integer")
    return (round(k) if what != "cum_stop50" else k), n


def kn(k, n, unit):
    return f"{k:.0f}/{n} {unit}" if float(k).is_integer() else f"{k:.4f} (sum) over {n} {unit}"


def finite_checks(name, x):
    """Row-count equalities that a skipped non-finite value would break."""
    out, ref = [], x["phys"]["all"]["tilt"]["rows"]
    for m, v in x["model"].items():
        for q in MOD:
            got = v["startup"][q]["rows"]
            for seg, r in ref.items():
                if got.get(seg) != r:
                    out.append(bad(f"NON-FINITE {name} {m} startup {q} {seg}: {got.get(seg)} rows vs {r} physics rows"))
            a, b = v["std32"][q]["rows"], v["startup_on_std_rows"][q]["rows"]
            if a != b:
                out.append(bad(f"NON-FINITE {name} {m} std32 {q}: rows {a} vs startup-context rows {b}"))
        for kk, nb in (v.get("nonfinite_valid_rows") or {}).items():
            if nb:
                out.append(bad(f"NON-FINITE {name} {m}: {nb} valid rows ({kk} pass), as recorded by the run"))
    for m, cl in x.get("closed_loop", {}).items():
        ps, n = cl["per_step"], x["n_episodes"]
        for q in ("imag_tilt", "u_cl", "p_stop_cl"):
            if ps[q]["rows"]["early"] != CL_STEPS * n:
                out.append(bad(f"NON-FINITE {name} {m} closed loop {q}: {ps[q]['rows']['early']} rows vs {CL_STEPS} x {n}"))
        if ps["tilt_gap"]["rows"]["early"] != ref["early"]:
            out.append(bad(f"NON-FINITE {name} {m} closed loop tilt_gap: {ps['tilt_gap']['rows']['early']} rows vs "
                           f"{ref['early']} physics rows of steps 1-50"))
        for kk, nb in (cl.get("nonfinite_copy_steps") or {}).items():
            if nb:
                out.append(bad(f"NON-FINITE {name} {m} closed loop: {nb} copy-steps {kk.replace('_', ' ')}, as recorded"))
    return out


def profiles(tag, prof, cnt, derived_n=None):
    L = []
    for q, v in prof.items():
        if v is None:
            continue
        L.append(f"    profile {tag}{q} mean " + " ".join(fmt(y) for y in v))
        if cnt and q in cnt:
            L.append(f"    profile {tag}{q} n " + " ".join(str(y) for y in cnt[q]["n"]))
        elif derived_n is not None and q in derived_n:
            L.append(f"    profile {tag}{q} n = {derived_n[q]} at every step (derived: rows = {CL_STEPS} x episodes, finite)")
        else:
            L.append(f"    profile {tag}{q} n not stored in this JSON (pre-v2); step 1 = all episodes, later steps = "
                     "episodes alive at that step minus non-finite rows")
    return L


def prefall_lines(tag, pf):
    L = []
    for m, ks in pf.items():
        for k, qs in ks.items():
            for q, d in qs.items():
                s = d.get("summary", d)
                ex = d.get("excluded")
                L.append(f"    pre-fall {tag}{m} k={k} {q}: n {s['n']}" + (
                    f", fall {fmt(s['fall_mean'])} vs age-matched {fmt(s['control_mean'])}, diff {fmt(s['diff_mean'])}, "
                    f"falls above control {s['n_fall_above_control']}, median controls {fmt(s['controls_median'])}" if s["n"] else "")
                    + (f"; falls {d['falls']}, not used {ex}" if ex else ""))
    return L


def lane(name, x):
    L = [f"== {name}: {x['n_episodes']} episodes from a physical reset (arm {x['spec']['arm']}, block {x['spec']['block']}, "
         f"x{x['spec']['friction']})"]
    for f in x["files"]:
        L.append(f"    file {f['path']}: finished {f['finished']}, not a physical reset {f['not_physical_reset']}, "
                 f"step-count mismatch {f['step_count_mismatch']}, kept {f['kept']}")
    fb = x.get("falls_by_step")
    if fb:
        L.append("    falls by step: " + ", ".join(f"{k} {v['falls']}/{v['at_risk']} at risk" for k, v in fb.items() if k != "total")
                 + f"; total {fb['total']['falls']}/{fb['total']['episodes']}")
    if "phys" not in x:
        return L
    fc = finite_checks(name, x)
    L.append("    finite: OK (every valid model row and closed-loop step has a finite value)" if not fc else "    " + "\n    ".join(fc))
    for m, cl in x.get("closed_loop", {}).items():
        rule = cl.get("stop_rule", "p >= 0.5 on the driving head (e5b1434; the imagination's p > 0.5 differs only at p == 0.5)")
        L.append(f"    stop rule of this run: {rule}")
        for split, src in (("all", "per_copy"), ("phys_fell_le50", "phys_fell_le50"), ("phys_lived_gt100", "phys_lived_gt100")):
            c = cl["counts"][split] if "counts" in cl else cl[src]
            g = {q: count(c[q], q) for q in CL_COPY + CL_EP if q in c}
            pre = f"{name} {m} closed loop (untruncated)" + ("" if split == "all" else f" [{split}]")
            L.append(f"    {pre}: stop by 50 {kn(*g['stop50'], 'copies')}; imagined max tilt >= 20 "
                     f"{kn(*g['imag_max_tilt_ge20'], 'copies')}"
                     + (f" (through first stop {kn(*g['imag_max_tilt_ge20_through_stop'], 'copies')})" if "imag_max_tilt_ge20_through_stop" in g else "")
                     + f"; cumulative stop {kn(*g['cum_stop50'], 'copies')}"
                     + (f"; episodes with a copy stopping {kn(*g['episode_any_copy_stop50'], 'episodes')}" if "episode_any_copy_stop50" in g else "")
                     + f"; physics fall <= 50 {kn(*g['phys_fall_le50'], 'episodes')}; recorded max tilt >= 20 "
                     f"{kn(*g['phys_max_tilt_ge20'], 'episodes')}")
        ms = cl.get("masked")
        if ms:
            fs = ms["first_stop_step_counts"]
            L.append(f"    {name} {m} masked: {ms['copies']} copies, {ms['copies_no_stop50']} without a stop by 50; first stop step:count "
                     + (" ".join(f"{i + 1}:{v}" for i, v in enumerate(fs) if v) or "none"))
            L.append(f"    {name} {m} masked means (copy-steps through the first stop): " + ", ".join(
                f"{q} {fmt(v['mean'].get('early'))} ({v['rows'].get('early')} rows)" for q, v in ms["per_step"].items()))
        else:
            L.append(f"    {name} {m} masked: not in this JSON (pre-v2: every copy rolled 50 steps, untruncated)")
    L += profiles("phys ", x["phys"]["profile_1_50"], x["phys"].get("profile_1_50_counts"))
    for m, v in x["model"].items():
        L += profiles(f"{m} ", v["profile_1_50"], v.get("profile_1_50_counts"))
    for m, cl in x.get("closed_loop", {}).items():
        ok = not [f for f in FAIL if f.startswith(f"NON-FINITE {name} {m} closed loop")]
        L += profiles(f"{m} closed ", cl["profile_1_50"], cl.get("profile_1_50_counts"),
                      {q: x["n_episodes"] for q in ("imag_tilt", "u_cl", "p_stop_cl")} if ok else None)
        if cl.get("masked"):
            L += profiles(f"{m} masked ", cl["masked"]["profile_1_50"], cl["masked"]["profile_1_50_counts"])
    if x.get("prefall"):
        L += prefall_lines("", x["prefall"])
    return L


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    FAIL.clear()
    if len(argv) != 1:
        print(__doc__)
        return 2
    pat = argv[0]
    hits = sorted(glob.glob(pat)) or ([pat] if Path(pat).exists() else [])
    hits = [str(Path(h) / "t38.json") if Path(h).is_dir() else h for h in hits]
    if len(hits) != 1:
        print(f"T38 READ: REFUSED: {pat} matches {len(hits)} files {hits}")
        return 2
    try:
        r = json.loads(Path(hits[0]).read_text())
    except (OSError, ValueError) as e:
        print(f"T38 READ: REFUSED: {hits[0]}: {e}")
        return 2
    b = r["bank"]
    pins = (b.get("check") or {}).get("pins", PINS)
    L = [f"T38 READ {hits[0]} (tool {r.get('tool_sha256', '')[:12]}, {r.get('label')}, {r.get('wall_s', 0):.0f} s)",
         f"gates: teacher-forced {r['gates']['tf']}, closed loop {r['gates']['closed']} (tol {r['gates']['tol']})"]
    if not b["sha256"].startswith(pins["bank"]):
        L.append(bad(f"BANK: sha256 {b['sha256'][:12]} is not the pinned {pins['bank']}"))
    if b.get("q") is None or abs(float(b["q"]) - float(pins["q"])) > Q_TOL:
        L.append(bad(f"BANK: q {b.get('q')} is not the pinned {pins['q']}"))
    L.append(f"bank {b['sha256']} ({b['n']} reset states, torque block zero {b.get('torque_block_zero')}), q {b.get('q')!r} "
             f"(pins {pins['bank']} / {pins['q']}), bank sha256 named in T29 records: {b.get('in_t29_records')}")
    ck = b.get("check")
    if ck is None:
        L.append("bank check against T29's startup_reset_share records: not in this JSON (pre-v2); rerun at v2 for it")
    elif "t29" in ck:
        L.append(f"bank check against T29's records: {ck['t29']}")
    else:
        L.append(f"bank check: {ck['sha_records']} sha256 and {ck['q_records']} q records in {ck['json_files']} T29 JSON files; "
                 f"mismatches {len(ck['sha_mismatch'])} / {len(ck['q_mismatch'])}; q values {ck['q_values']}")
    for p in r["problems"]:
        L.append(bad(f"RUN PROBLEM: {p}"))
    L.append("######## R1-R3: T32 PILOT PHYSICS (pilot policies U / OFF / F and START; recorded physics traces)")
    order = sorted(r["lanes"], key=lambda n: (r["lanes"][n]["spec"]["arm"] == "START", r["lanes"][n]["spec"]["friction"], n))
    for n in order:
        L += lane(n, r["lanes"][n])
    if r.get("prefall"):
        L.append("== pre-fall pooled per friction / arm / model (fall at step L_f - k vs survivors alive after L_f)")
        for f, fa in r["prefall"].items():
            for a, am in fa.items():
                L += prefall_lines(f"{f} {a} ", am)
    L.append("######## R3: start-state distribution (distribution difference from the bank's startup examples; the fitter "
             "does train on first transitions, so this is not missing coverage)")
    for k, cv in r["coverage"].items():
        if "insufficient" in cv:
            L.append(f"  R3 {k}: {cv['insufficient']}")
            continue
        n = cv["n_physics"]
        L.append(f"  R3 {k}: {n} physics vs {cv['n_bank']} bank; NN above bank LOO p99 {round(cv['share_nn_above_bank_p99'] * n)}/{n}; "
                 f"any dim outside bank range {round(cv['share_any_dim_outside'] * n)}/{n}; dims outside (share) "
                 + ", ".join(f"{d} {v:.3f}" for d, v in cv["dims_outside"].items()))
    R4 = r["replay"]
    L.append("######## R4: T29 OPEN-LOOP REPLAY (T29 actors on START's recorded observations; NOT what they experienced; "
             "kept apart from R1-R3)")
    if "infeasible" in R4:
        L.append(f"  R4: {R4['infeasible']}")
    else:
        L.append(f"  R4: {R4['n_episodes']} START episodes, {R4['n_rows']} rows, START action error {R4['start_action_err']:.1e}")
        for k, x in R4["pairs"].items():
            s = x["stats"]
            for q in ("on_minus_off", "off_minus_on_drift"):
                L.append(f"  {k} {q}: " + ", ".join(f"{seg} {fmt(s[q]['mean'][seg])} ({s[q]['rows'][seg]} rows)"
                                                   for seg in s[q]["mean"]))
                if x["profile_1_50"].get(q):
                    L.append(f"    profile {q} mean " + " ".join(fmt(y) for y in x["profile_1_50"][q])
                             + " (n per step: START episodes alive at the step; not stored)")
            L.append(f"  {k} Spearman |ON - OFF| vs H24 u: {x['spearman_on_minus_off_vs_u_H24']}")
    print("\n".join(L))
    print(f"T38 READ: {'OK' if not FAIL else 'CHECKS FAILED (' + str(len(FAIL)) + ')'}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
