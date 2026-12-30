#!/usr/bin/env bash
# Step C fits of job 4 (month plan of 23 Dec 2026): is it the training windows, or the falls? Same start model, same number of
# updates and rows per update; every arm uses this one trainer (docstring of go2_t16_horizon_pilot.py):
#   today   24-step windows, startup forecast 8         mixed   1, 4, 8 and 24 steps, holes as today
#   closed  mixed plus --reach-fall, nothing else: both holes closed
#   3w      closed plus --event-weight 24
#   4, 5    3w on another pool (POOL4: new falls, POOL5: repeated endings). The weight is set so that the expected share of fall
#           windows is the one of 3w with the same seed; they need that 3w fit in the folder. 4 and 5 must hold equal falls and
#           recoveries, the same falls per walker and floor, and rows within 1 %.
# Extra arms, only when named in ARMS:
#   today_eq    today with as many target rows as mixed (run it if mixed or closed loses against today)
#   startup24   closed with startup forecast 24
#   own0, own1, own2   own-data test (orders 17.14 C): closed on the three pools of go2_own_data_pool.py (OWN=<folder>), 20 % of the draws from
#               the new episodes, half of these tilted. The pools are checked first (balance; no recording in training and test).
#   own2n       own2 with natural drawing: every window counts the same
#   own25, own50   own2 with 25 % and 50 % of the walkers' own falls, filled up with s2 (orders 17.18 E; go2_own_data_dose.py, OWN=<its folder>)
#   e0, e1, e2, e2b, e3, e4, e5   own-falls family (orders 17.20 D, 17.21 D; go2_own_falls_family.py, OWN=<its folder>): own0's options plus --new-falls,
#               so in every group the same 5 % of the draws are fall windows of new episodes and 5 % are recovery windows, for any number of falls
#   w6a, w6b    the options of the own-falls family on the pools of go2_w6.py (OWN=<its folder>): falls of START alone, or of START and its cousins
#   lc, ln      START's ladder (orders 17.51 F; go2_ladder.py, OWN=<its folder>): w6a without its falls (ln) and without falls and near-falls (lc); the free
#               share goes to the old data. STOP_POOL=<segments>: the stop layers of every arm are made from this one pool
#   fd, fr      first day (orders 17.69 B; go2_first_day.py, OWN=<the folder of one pair>): new data only from one robot run, with (fd) and without its falls (fr);
#               fo: the same recipe and no new data at all (orders 17.88 C)
# Run it in the container, from the worktree that holds this file (committed, clean):
#   bash scripts/reinforcement_learning/model_based/step_c_fits.sh check                          CPU, no approval
#   SEEDS=<seed> bash scripts/reinforcement_learning/model_based/step_c_fits.sh draws           CPU: the real 300 updates drawn and counted, no fit
#   SEEDS="a b c" APPROVED=<commit> setsid nohup bash scripts/reinforcement_learning/model_based/step_c_fits.sh fit \
#     > /workspace/approvals/step_c.out 2>&1 < /dev/null &                                                  GPU, needs approval
#   step_c_fits.sh options <arm>                                                                  prints the arm's options
# The fits hold the project GPU lock (as T28 to T37 do) and wait for it, for other project jobs and for free memory.
# SEEDS: new fit seeds from the approval row. ARMS (default "today mixed closed 3w"). OUT=<folder> resumes that folder.
# POOL: prepared recordings (segments/, startup.json, manifest.json); default T23 block 1, the pool of T25.
# STOP_LAYERS=1: after each fit also the stop calibration (go2_stop_retrain.py, calibration 914) and a reload of the result.
# Another machine: BASE (default /workspace, the folder that holds the project), RSL, PY, LOCK, FREE_MIB.
# NIGHT=1: laptop rules. Only 23:00 to 08:00, charger, 6 GB of free memory; it ends the job at 08:00, without the charger, or
#   when the GPU is above 87 C three times in a row. A finished fit is kept; an unfinished one starts again.
# Without STOP_LAYERS the stop layers still have to be retrained (go2_stop_retrain.py) before PPO or any stop score.
# Exit: 0 done, 1 refused or failed (the line says why).
set -euo pipefail
die() { echo "STEP C STOP: $*"; exit 1; }
arm() {   # $1 arm -> its options
  local mixed="--forecast-groups 1,4,8,24 --startup-forecast 8"
  case "$1" in
    today)     echo "--forecast-groups 24 --startup-forecast 8";;
    mixed)     echo "$mixed";;
    closed)    echo "$mixed --reach-fall";;
    3w)        echo "$mixed --reach-fall --event-weight 24";;
    4|5)       echo "$mixed --reach-fall --fall-share ${SHARE:-0}";;      # SHARE: read from 3w's record before the fit
    today_eq)  echo "--forecast-groups 24 --startup-forecast 8 --match-target-rows 1,4,8,24";;
    own[012]|own25|own50) echo "$mixed --reach-fall --new-segments ${NEW:-NEW}";;      # NEW: the pool's own list of new episodes
    e[0-5]|e2b|w6a|w6b) echo "$mixed --reach-fall --new-segments ${NEW:-NEW} --new-falls 0.05";;
    lc)        echo "$mixed --reach-fall --new-segments ${NEW:-NEW} --new-shares 0.90,0.10,0";;
    ln)        echo "$mixed --reach-fall --new-segments ${NEW:-NEW} --new-shares 0.85,0.10,0.05";;
    fd)        echo "$mixed --reach-fall --new-segments ${NEW:-NEW} --new-shares 0.90,0,0.10 --new-falls 0.05";;
    fr)        echo "$mixed --reach-fall --new-segments ${NEW:-NEW} --new-shares 0.95,0,0.05";;
    fo)        echo "$mixed --reach-fall --new-segments ${NEW:-NEW} --new-shares 1,0,0";;
    own2n)     echo "$mixed --reach-fall";;
    startup24) echo "--forecast-groups 1,4,8,24 --startup-forecast 24 --reach-fall";;
    *) return 1;;
  esac
}
[ "$(arm closed)" = "$(arm mixed) --reach-fall" ] || die "models 2 and 3 must differ only in --reach-fall"
MODE=${1:-}
[ "$MODE" != options ] || { arm "${2:-}" || die "unknown arm ${2:-}"; exit 0; }
[ "$MODE" = check ] || [ "$MODE" = draws ] || [ "$MODE" = fit ] || die "usage: $0 check|draws|fit|options <arm>"
BASE=${BASE:-/workspace}
PROJECT=$BASE/Uncertainty-Aware-Robotic-World-Model-Go2
RWM=$PROJECT/upstream/robotic_world_model RSL=${RSL:-$PROJECT/upstream/rsl_rl_rwm} RSL_EXPECT=6b4eaf6ed352
PY=${PY:-/isaac-sim/python.sh}
H24=$RWM/logs/p2/t16_horizon_1205_1533/h24/wm.pt H24_SHA=7393a4f2b1d6                 # go2_t18_launch.py INPUTS
NORM=$RWM/logs/p2/t16_1203/prepare/data/go2_norm.npz NORM_SHA=379d11fc
R1=$RWM/logs/p2/t23_restored_1209_1136                                                # t25_fit_pair_1210.sh
CAL=$RWM/logs/p2/a4_d1_cal3/probe.npz CAL_SHA=62e20429                                 # go2_t18_launch.py INPUTS
POOL=${POOL:-$R1/prepare/r1/data} ARMS=${ARMS:-today mixed closed 3w} STOP_LAYERS=${STOP_LAYERS:-0}
FREE_MIB=${FREE_MIB:-8192}                                       # laptop GPU, random data, --backward-per-head: 2.4 GiB peak (24-step arm)
LOCK=${LOCK:-$BASE/approvals/project_gpu.lock}          # the lock of every project GPU wrapper since T28
OTHER=${OTHER:-'[e]val_episode_stats.py|[g]o2_t16_horizon_pilot.py|[e]1_train.py|[r]ecord_pre_reset_transitions.py|[g]o2_stop_retrain.py|[g]o2_branch_record.py|[g]o2_t[0-9]*_launch.py'}          # W6 on the workstation: the queue holds this guard, T37's tests may run beside it
HERE=$(cd "$(dirname "$0")" && pwd); WT=$(git -C "$HERE" rev-parse --show-toplevel)
export PYTHONPATH="/isaac-sim/kit/extscore/omni.client.lib:$RSL" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if [ "$MODE" = fit ] && [ "${NIGHT:-0}" = 1 ] && [ -z "${GUARDED:-}" ]; then      # the limits of the laptop nights, as night1_walker.sh
  H=$((10#${HOUR:-$(date +%H)})) AC=${AC:-$(ls -d /sys/class/power_supply/A* | head -1)/online} TICK=${TICK:-10} hot=0 why=""
  [ $H -ge 23 ] || [ $H -lt 8 ] || die "it is $H h; the laptop GPU is allowed from 23:00 to 08:00"
  [ "$(cat "$AC")" = 1 ] || die "the charger is not connected"
  mem=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo); [ "$mem" -ge "${MEM_MIB:-6144}" ] || die "only $mem MiB of memory available"
  END=${END:-$(date -d "08:00" +%s)}; [ "$END" -gt "$(date +%s)" ] || END=$(date -d "tomorrow 08:00" +%s)
  GUARDED=1 setsid bash "$0" fit & p=$!
  trap 'kill -TERM -$p 2>/dev/null || true' INT TERM HUP
  while kill -0 $p 2>/dev/null; do
    sleep "$TICK"; t=$(nvidia-smi --id=0 --query-gpu=temperature.gpu --format=csv,noheader,nounits | tr -dc 0-9 || true)
    if [ "${t:-0}" -gt 87 ]; then hot=$((hot + 1)); else hot=0; fi
    [ $hot -lt 3 ] || why="GPU above 87 C"
    [ "$(cat "$AC")" = 1 ] || why="charger unplugged"
    [ "$(date +%s)" -lt "$END" ] || why="end time"
    [ -z "$why" ] || { kill -TERM -$p 2>/dev/null || true; sleep "$TICK"; kill -KILL -$p 2>/dev/null || true; break; }
  done
  rc=0; wait $p || rc=$?
  [ -z "$why" ] || die "$why. Finished fits are kept"
  exit $rc
fi

# ---- inputs
[ -z "$(git -C "$WT" status --porcelain -- scripts)" ] || die "$WT has uncommitted changes in scripts/"
HEAD=$(git -C "$WT" rev-parse HEAD)
[ "$(git -C "$RSL" rev-parse --short=12 HEAD)" = "$RSL_EXPECT" ] || die "$RSL is not at $RSL_EXPECT"
for x in $ARMS; do arm "$x" > /dev/null || die "unknown arm $x"; done
pool_of() { local x; case "$1" in 4) echo "${POOL4:-}";; 5) echo "${POOL5:-}";; own?|own2n|own25|own50) x=${1%n}; echo "${OWN:-}/arm${x#own}";; e?|e2b|w6a|w6b|lc|ln|fd|fr|fo) echo "${OWN:-}/$1";; *) echo "$POOL";; esac; }
for f in "$H24" "$NORM"; do [ -f "$f" ] || die "missing $f"; done
sha256sum "$H24" | grep -q "^$H24_SHA" || die "$H24 is not H24 ($H24_SHA)"
sha256sum "$NORM" | grep -q "^$NORM_SHA" || die "$NORM is not the T16 normalizer ($NORM_SHA)"
[ "$STOP_LAYERS" = 0 ] || sha256sum "$CAL" | grep -q "^$CAL_SHA" || die "$CAL is not calibration 914 ($CAL_SHA)"
POOL=$(readlink -f "$POOL") || die "pool folder not found"
for q in $(for x in $ARMS; do echo "$(pool_of "$x" | grep . || echo "missing:POOL$x")"; done | sort -u); do
q=$(readlink -f "$q") || die "pool folder not found: $q"
case "$(echo "$q" | tr '[:upper:]' '[:lower:]')" in *t15*|*holdout*|*sealed*|*anymal*) die "sealed or foreign pool: $q";; esac
for f in "$q/startup.json" "$q/manifest.json" "$q/segments/manifest.csv"; do [ -f "$f" ] || die "missing $f"; done
CUDA_VISIBLE_DEVICES="" "$PY" - "$q" "$R1" <<'PYIN' || die "pool check failed"
import hashlib, json, os, re, sys
pool, r1 = sys.argv[1:3]
m = json.load(open(f"{pool}/manifest.json"))
assert m["split_check_ok"], "the pool's split check is not ok"
bad = [s["path"] for s in m["sources"].values() if re.search(r"(?<![a-z0-9])t15(?![0-9])|holdout|sealed|anymal", s["path"].lower())]
assert not bad, f"sealed or foreign recordings in the pool: {bad}"
if os.path.realpath(f"{r1}/prepare/r1/data") == pool:
    want = json.load(open(f"{r1}/refit/r1/wm.pt.pilot.json"))["startup_segments_sha256"]
    assert hashlib.sha256(open(f"{pool}/startup.json", "rb").read()).hexdigest() == want, "startup.json is not the one T23 fitted on"
print(f"ok pool {pool}: {len(m['sources'])} recordings, split check ok, no sealed recording")
PYIN
done
if [[ " $ARMS" == *" own"* || " $ARMS" == *" e"* || " $ARMS" == *" w6"* || " $ARMS" == *" l"[cn]* || " $ARMS" == *" f"[dro]* ]]; then
  [ -n "${OWN:-}" ] || die "give OWN, the folder of go2_own_data_pool.py"
  CHECK=go2_own_data_pool.py; [ ! -f "$OWN/dose.json" ] || CHECK=go2_own_data_dose.py; [ ! -f "$OWN/family.json" ] || CHECK=go2_own_falls_family.py; [[ " $ARMS" != *" w6"* ]] || CHECK=go2_w6.py; [[ " $ARMS" != *" l"[cn]* ]] || CHECK=go2_ladder.py; [[ " $ARMS" != *" f"[dro]* ]] || CHECK=go2_first_day.py
  CUDA_VISIBLE_DEVICES="" "$PY" "$HERE/$CHECK" check --out "$OWN" || die "the own-data pools are not as planned"
fi
if [[ " $ARMS " == *" 4 "* && " $ARMS " == *" 5 "* ]]; then
CUDA_VISIBLE_DEVICES="" "$PY" - "$POOL4" "$POOL5" "$HERE" <<'PYEQ' || die "the pools of models 4 and 5 are not equal"
import collections, contextlib, io, json, sys
import numpy as np
sys.path[:0] = [sys.argv[3], sys.argv[3] + "/analysis"]
import fit_world_model_go2_pilot_segments as F, go2_t16_horizon_pilot as hp
got = []
for pool in sys.argv[1:3]:
    m, c = json.load(open(f"{pool}/manifest.json")), collections.Counter()
    where = {}
    for tag, s in m["sources"].items():
        with np.load(s["path"], allow_pickle=False) as z:
            meta = json.loads(str(z["metadata"]))
        where[tag] = f"walker {str(s['checkpoint_sha256'])[:8]} floor x{float((meta.get('friction_shift') or {}).get('factor') or 1):.2f}"
    with contextlib.redirect_stdout(io.StringIO()):
        segs = F.read_segments(f"{pool}/segments", 45, 12, 0, 8, 1)[0]
    for name, n, data, _ in segs:
        ev = hp.event_rows([(name, n, data, 1)], 1)[0]
        for k in ("fall", "recovery"):
            c[f"{where[name.split('_env')[0]]}: {k}"] += len(ev[k])
        c["rows"] += n
    got.append(c)
a, b = got
for k in sorted(set(a) | set(b)):
    print(f"  {k}: model 4 {a[k]}, model 5 {b[k]}")
bad = [k for k in set(a) | set(b) if (abs(a[k] - b[k]) > 0.01 * max(a[k], b[k]) if k == "rows" else a[k] != b[k])]
assert not bad, f"not equal: {bad}"
PYEQ
fi
echo "ok code ${HEAD:0:12}, H24 $H24_SHA, normalizer $NORM_SHA"

run() {   # $1 arm, $2 seed, $3 output folder, rest: extra options
  local a=$1 s=$2 d=$3 q NEW SHARE=""; shift 3; q=$(readlink -f "$(pool_of "$a")"); NEW=$q/new.json
  case "$a" in 4|5) SHARE=$(record "$(dirname "$d")/3w_s$s" fall_share_expected) || { echo "model $a needs the 3w fit with seed $s in the same folder"; return 1; };; esac
  # shellcheck disable=SC2046
  "$PY" "$HERE/go2_t16_horizon_pilot.py" --data "$q/segments" --startup-segments "$q/startup.json" --norm "$NORM" \
    --init "$H24" --output "$d/wm.pt" --forecast 24 --eligible-forecast 24 --lr 1e-4 --seed "$s" --backward-per-head \
    $(arm "$a") "$@" > "$d/fit.log" 2>&1 || { tail -4 "$d/fit.log"; return 1; }
}
record() {   # $1 fit folder, $2 key -> the value in the fit's record
  sed -n "s/^ \"$2\": \([^,]*\),\{0,1\}$/\1/p" "$1/wm.pt.pilot.json" 2>/dev/null | grep .
}
table() {   # $1 folder with <arm>_s<seed>/wm.pt.pilot.json: counts per fit and step length, the pool identity and the fairness check per seed
  CUDA_VISIBLE_DEVICES="" "$PY" - "$1" "$POOL" "$R1" <<'PYT'
import collections, glob, json, os, sys
by, r1 = collections.defaultdict(dict), sys.argv[3]
t23 = json.load(open(f"{r1}/refit/r1/wm.pt.pilot.json")) if os.path.realpath(f"{r1}/prepare/r1/data") == sys.argv[2] else None
KEYS = ("1", "4", "8", "24", "startup")
SAME = ("script_sha256", "init_sha256", "norm_sha256", "aux_sha256", "lr", "max_grad_norm", "iterations", "num_mini_batches", "mini_batch_size",
        "forecast", "eligible_forecast", "startup_forecast", "forecast_groups", "reach_fall", "event_weight", "event_span", "fall_share",
        "match_target_rows", "new_falls", "new_shares", "state_loss", "open_spread", "startup_minibatches", "startup_sha256", "startup_segments_sha256")
OTHER_POOL = {"startup_minibatches", "startup_sha256", "startup_segments_sha256", "event_weight", "fall_share", "reach_fall"}
MAY = {"today": {"forecast_groups"}, "mixed": set(), "closed": {"reach_fall"}, "3w": {"reach_fall", "event_weight"}, "4": OTHER_POOL, "5": OTHER_POOL,
       "own0": set(), "own1": set(), "own2": set(), "own25": set(), "own50": set(), **{f"e{k}": set() for k in (0, 1, 2, "2b", 3, 4, 5)}, "w6a": set(), "w6b": set(), "lc": {"new_shares"}, "ln": {"new_shares"}, "fd": {"new_shares", "new_falls"}, "fr": {"new_shares", "new_falls"}, "fo": {"new_shares"}, "own2n": {"startup_minibatches"}, "today_eq": {"forecast_groups", "match_target_rows"}, "startup24": {"reach_fall", "startup_forecast", "startup_sha256"}}      # against mixed
print("per step length 1 / 4 / 8 / 24 / startup")
for f in sorted(glob.glob(f"{sys.argv[1]}/*_s*/wm.pt.pilot.json")):
    p, tag = json.load(open(f)), os.path.basename(os.path.dirname(f))
    arm, seed = tag.rsplit("_s", 1)
    g = p["groups"]; row = lambda k: " / ".join(str(g.get(n, {}).get(k, 0)) for n in KEYS)
    std = [t for n, t in g.items() if n != "startup"]
    p["updates"], p["realized"] = sum(t["updates"] for t in g.values()), p["event_draws"] and sum(t["fall_windows"] for t in std) / p["standard_draws"]
    print(f"{tag}: {p['updates']} updates, {p['rows_per_update']:.0f} rows each, {p['s_per_it']:.2f} s/it; pool {p['pool_rows']} rows, {p['pool_falls']} falls, "
          f"{p['event_recoveries']} recoveries\n   updates {row('updates')}\n   target rows {row('target_rows')}, sum {sum(t['target_rows'] for t in g.values())}\n"
          f"   fall rows {row('fall_rows')}\n   different falls {row('different_falls')}, together {p['different_falls']} of {p['pool_falls']}\n"
          f"   fall windows, share of the standard draws: expected {p['fall_share_expected']:.5f}, drawn {p['realized']:.5f}; event weight {p['event_weight'] or 1:g}")
    if p.get("new_draws"):
        n = [sum(v[k] for v in p["new_draws"].values()) for k in range(3)]
        if p.get("new_falls"):
            p["new_fall_share"] = {f: v[4] / sum(v) for f, v in p["new_draws"].items()}
            n = [sum(v[k] for v in p["new_draws"].values()) for k in range(5)]
            print(f"   fall windows of new episodes, share of the group's draws: " + " / ".join(f"{p['new_fall_share'][k]:.4f}" for k in KEYS[:4])
                  + f" (planned {p['new_falls']:.4f}); recovery windows of new episodes {n[2] / sum(n):.4f}")
        print(f"   standard draws: old {n[0] / sum(n):.4f}, calm new {n[1] / sum(n):.4f}, tilted new {(n[2] + sum(n[4:])) / sum(n):.4f}")
    print(f"   peak GPU memory: {p.get('peak_gpu_mib') or 0:.0f} MiB")
    if t23 is not None and arm not in ("4", "5") and not arm.startswith(("own", "e", "w6", "l")):
        same = all(p[k] == t23[k] for k in ("standard_windows", "startup_windows"))
        same &= p["reach_fall"] or p["device"] == "cpu" or p["starts_sha256"] == t23["starts_sha256"]     # GPU against GPU
        assert same, f"{tag}: the rows are not those of T23's block 1 refit"
    by[seed][arm] = p
assert len({p["script_sha256"] for a in by.values() for p in a.values()}) <= 1, "the fits come from different trainer versions"
for seed, arms in by.items():
    for a, p in arms.items():
        for b, q in arms.items():
            bad = [k for k in SAME if p.get(k) != q.get(k) and k not in MAY[a] | MAY[b]] + ["updates"] * (p["updates"] != q["updates"])
            assert not bad, f"seed {seed}: {a} and {b} also differ in {bad}"
            if not {a, b} & {"4", "5", "today_eq"}:
                assert abs(p["rows_per_update"] - q["rows_per_update"]) < 56, f"seed {seed}: {a} and {b} read different numbers of rows"
            if p.get("new_falls") and p["updates"] >= 1000:
                for k in KEYS[:4]:
                    assert abs(p["new_fall_share"][k] / p["new_falls"] - 1) < 0.02, f"seed {seed}: {a} drew {p['new_fall_share'][k]:.4f} fall windows in group {k}"
                    assert abs(p["fall_share_group"][k] / q["fall_share_group"][k] - 1) < 1e-6, f"seed {seed}: {a} and {b} plan different shares of fall windows in group {k}"
            if {a, b} == {"4", "5"}:
                assert (p["pool_falls"], p["event_recoveries"]) == (q["pool_falls"], q["event_recoveries"]), f"seed {seed}: the pools of 4 and 5 are not equal"
            if {a, b} <= {"3w", "4", "5"}:
                assert abs(p["fall_share_expected"] / q["fall_share_expected"] - 1) < 1e-4, f"seed {seed}: {a} and {b} have different shares of fall windows"
                assert p["updates"] < 1000 or abs(p["realized"] / q["realized"] - 1) < 0.02, f"seed {seed}: {a} and {b} drew different shares of fall windows"
    if {"mixed", "today_eq"} <= set(arms):
        std = [sum(t["target_rows"] for n, t in arms[a]["groups"].items() if n != "startup") for a in ("mixed", "today_eq")]
        print(f"seed {seed}: target rows of the standard updates: mixed {std[0]}, today_eq {std[1]}")
        assert abs(std[1] / std[0] - 1) < 0.05, f"seed {seed}: today_eq does not carry the target rows of mixed"
    print(f"seed {seed}: {len(arms)} arm(s) matched ({', '.join(arms)}): one trainer version, updates, rows, start model, frozen stop layers; "
          "only the planned options differ")
PYT
}
stop_layers() {   # $1 arm, $2 fit folder: stop calibration of the fitted model, then a reload of the written file
  local q; q=$(readlink -f "$(pool_of "$1")")
  "$PY" "$HERE/analysis/go2_stop_retrain.py" --wm "$2/wm.pt" --norm "$NORM" --segments "${STOP_POOL:-$q/segments}" --calibration "$CAL" --out "$2/stop" \
    --device "$DEVICE" --model-name wm_stop.pt > "$2/stop.log" 2>&1 || { tail -4 "$2/stop.log"; return 1; }
  CUDA_VISIBLE_DEVICES="" "$PY" - "$2" "$NORM" "$CAL" "$HERE" <<'PYR'
import json, sys
import numpy as np
d, norm_path, cal, here = sys.argv[1:5]
sys.path[:0] = [here, here + "/analysis"]
import torch, go2_g0_replay as rp, go2_stop_retrain as sr
from go2_d2_qualify import probe_episodes
rec = json.load(open(f"{d}/stop/option1.json"))
assert sr.sha256(f"{d}/stop/wm_stop.pt") == rec["model_sha256"], "the written model is not the recorded one"
a, b = (torch.load(f"{d}/{f}", map_location="cpu", weights_only=False)["system_dynamics_state_dict"] for f in ("wm.pt", "stop/wm_stop.pt"))
changed = [k for k in a if not torch.equal(a[k], b[k])]
assert set(a) == set(b) and changed and all("termination_layers" in k for k in changed), f"other layers changed: {changed[:3]}"
sd, _, norm, _ = rp.load_model(f"{d}/stop/wm_stop.pt", norm_path, "cpu")
with np.load(cal, allow_pickle=False) as z:
    tr = {k: z[k] for k in z.files if k != "metadata"}
got = sr.score([h.termination_layers for h in sd.auxiliary_heads], probe_episodes(tr, norm), sd, "cpu")
want = next(r for r in rec["candidates"] if r["w"] == rec["chosen_w"])
gap = max(abs(got[k] - want[k]) for k in ("detection", "false_stop"))
assert gap <= 0.01, f"the reloaded model scores {got['detection']:.3f} / {got['false_stop']:.3f}, the calibration had {want['detection']:.3f} / {want['false_stop']:.3f}"
print(f"RELOAD OK {d}/stop/wm_stop.pt: w {rec['chosen_w']:g}, detection {got['detection']:.3f}, false stops {got['false_stop']:.3f}, sha256 {rec['model_sha256'][:12]}")
PYR
}

if [ "$MODE" = check ]; then
  export CUDA_VISIBLE_DEVICES=""
  OUT=$WT/logs/step_c/check_$(date -u +%m%d_%H%M%S); mkdir -p "$OUT"
  "$PY" -m pytest -q -p no:cacheprovider "$HERE/analysis/tests/test_go2_step_c_trainer.py" \
    "$HERE/analysis/tests/test_go2_new_share.py" "$HERE/analysis/tests/test_go2_own_data_pool.py" "$HERE/analysis/tests/test_go2_own_data_dose.py" "$HERE/analysis/tests/test_go2_own_falls_family.py" "$HERE/analysis/tests/test_go2_t16_horizon_pilot.py" "$HERE/analysis/tests/test_go2_t25_fit_pair.py" > "$OUT/tests.log" 2>&1 \
    || { tail -5 "$OUT/tests.log"; die "tests failed ($OUT/tests.log)"; }
  tail -1 "$OUT/tests.log"
  ! tail -1 "$OUT/tests.log" | grep -q skipped || die "a test was skipped (is commit e69441f in this repository?)"
  for x in $ARMS; do                 # two tiny CPU updates on the real pool: counts the windows, writes a throw-away model
    d=$OUT/${x}_s0; mkdir -p "$d"
    run "$x" 0 "$d" --iterations 1 --num-mini-batches 2 --mini-batch-size 16 --device cpu || die "$x ($d/fit.log)"
    rm "$d/wm.pt"
    echo "$x: $(grep -h 'windows per forecast group' "$d/fit.log" | sed 's/^\[pilot\] //'); $(grep -h -o '[0-9]* falls, [0-9]* recoveries' "$d/fit.log")"
  done
  table "$OUT" || die "the arms or the recordings are not as planned"
  echo "STEP C CHECK PASS -> $OUT (commit $HEAD)"; exit 0
fi

[ -n "${SEEDS:-}" ] || die "give SEEDS (new fit seeds, from the approval row)"
if [ "$MODE" = draws ]; then
  export CUDA_VISIBLE_DEVICES=""
  OUT=$WT/logs/step_c/draws_$(date -u +%m%d_%H%M%S)
  for s in $SEEDS; do for x in $ARMS; do
    d=$OUT/${x}_s$s; mkdir -p "$d"
    run "$x" "$s" "$d" --iterations 300 --device cpu --draws-only || die "$x ($d/fit.log)"
  done; done
  table "$OUT" || die "the arms or the recordings are not as planned"
  echo "STEP C DRAWS PASS -> $OUT (commit $HEAD)"; exit 0
fi

# ---- fit (GPU)
[ "${APPROVED:-}" = "$HEAD" ] || die "APPROVED must be the approved commit; this worktree is at $HEAD"
export CUDA_VISIBLE_DEVICES=0; DEVICE=cuda:0
mkdir -p "$(dirname "$LOCK")"; exec 8> "$LOCK"
flock -n 8 || { echo "$(date -u +%H:%M) UTC another project GPU job holds $LOCK; waiting"; flock 8; }
OUT=${OUT:-$WT/logs/step_c/fits_$(date -u +%m%d_%H%M%S)}; mkdir -p "$OUT"
exec 9>> "$OUT/lock"; flock -n 9 || die "$OUT is in use"
for s in $SEEDS; do for x in $ARMS; do
  d=$OUT/${x}_s$s
  if [ -f "$d/wm.pt.pilot.json" ]; then
    echo "kept $x seed $s"
    if [ "$STOP_LAYERS" = 0 ] || [ -f "$d/stop/reload_ok" ]; then continue; fi
    [ ! -e "$d/stop" ] || die "$d/stop is an unfinished or failed stop calibration; look at $d/stop.log and move the folder away"
  elif [ -e "$d" ]; then die "$d is an unfinished fit; look at $d/fit.log and move the folder away"; fi
  n=0
  while :; do
    free=$(nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits) || die "nvidia-smi failed; resume with OUT=$OUT"
    jobs=$(pgrep -f "$OTHER" | wc -l || true)
    [ "$jobs" != 0 ] || [ "$free" -lt $FREE_MIB ] || break
    [ $((n % 30)) != 0 ] || echo "$(date -u +%H:%M) UTC waiting: $jobs other project job(s), $free MiB free, $FREE_MIB needed"
    n=$((n + 1)); sleep 60
  done
  if [ ! -d "$d" ]; then
    mkdir "$d"; echo "$(date -u +%H:%M) UTC fit $x seed $s"
    run "$x" "$s" "$d" --iterations 300 --device "$DEVICE" || die "$x seed $s ($d/fit.log); move that folder away and resume with OUT=$OUT"
    table "$OUT" > "$OUT/table.txt" || die "stopped after $x seed $s: the arms or the recordings are not as planned"
  fi
  [ "$STOP_LAYERS" = 0 ] || { echo "$(date -u +%H:%M) UTC stop calibration $x seed $s"
    stop_layers "$x" "$d" || die "stop calibration or reload of $x seed $s ($d/stop.log)"; touch "$d/stop/reload_ok"; }
done; done
table "$OUT"
(cd "$OUT" && sha256sum ./*_s*/wm.pt | cut -c1-12,65-)
echo "STEP C FITS DONE -> $OUT (commit $HEAD)"
