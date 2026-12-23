#!/usr/bin/env bash
# Step C fits, models 1 to 3 (month plan of 23 Dec 2026): is it the training windows? Same start model, same recordings,
# same number of updates and rows per update; only the windows differ (docstring of go2_t16_horizon_pilot.py):
#   today   24-step windows, startup forecast 8         mixed   1, 4, 8 and 24 steps, holes as today
#   closed  1, 4, 8 and 24 steps, both holes closed
# Run it in the container, from the worktree that holds this file (committed, clean):
#   bash scripts/reinforcement_learning/model_based/step_c_fits.sh check                          CPU, no approval
#   SEEDS="a b c" APPROVED=<commit> setsid nohup bash scripts/reinforcement_learning/model_based/step_c_fits.sh fit \
#     > /workspace/approvals/step_c.out 2>&1 < /dev/null &                                                  GPU, needs approval
# The fits hold the project GPU lock (as T28 to T37 do) and wait for it, for other project jobs and for free memory.
# SEEDS: new fit seeds from the approval row. ARMS="today mixed closed" may be shortened. OUT=<folder> resumes that folder.
# POOL: prepared recordings (segments/, startup.json, manifest.json); default T23 block 1, the pool of T25.
# After the fits: the stop layers still have to be retrained (go2_stop_retrain.py) before PPO or any stop score.
# Exit: 0 done, 1 refused or failed (the line says why).
set -euo pipefail
die() { echo "STEP C STOP: $*"; exit 1; }
MODE=${1:-}; [ "$MODE" = check ] || [ "$MODE" = fit ] || die "usage: $0 check|fit"
PROJECT=/workspace/Uncertainty-Aware-Robotic-World-Model-Go2
RWM=$PROJECT/upstream/robotic_world_model RSL=$PROJECT/upstream/rsl_rl_rwm RSL_EXPECT=6b4eaf6ed352
PY=/isaac-sim/python.sh
H24=$RWM/logs/p2/t16_horizon_1205_1533/h24/wm.pt H24_SHA=7393a4f2b1d6                 # go2_t18_launch.py INPUTS
NORM=$RWM/logs/p2/t16_1203/prepare/data/go2_norm.npz NORM_SHA=379d11fc
R1=$RWM/logs/p2/t23_restored_1209_1136                                                # t25_fit_pair_1210.sh
POOL=${POOL:-$R1/prepare/r1/data} ARMS=${ARMS:-today mixed closed}
FREE_MIB=8192                                       # laptop GPU, random data, --backward-per-head: 2.4 GiB peak (24-step arm)
LOCK=/workspace/approvals/project_gpu.lock          # the lock of every project GPU wrapper since T28
OTHER='[e]val_episode_stats.py|[g]o2_t16_horizon_pilot.py|[e]1_train.py|[r]ecord_pre_reset_transitions.py|[g]o2_stop_retrain.py|[g]o2_branch_record.py|[g]o2_t[0-9]*_launch.py'
HERE=$(cd "$(dirname "$0")" && pwd); WT=$(git -C "$HERE" rev-parse --show-toplevel)
export PYTHONPATH="/isaac-sim/kit/extscore/omni.client.lib:$RSL" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ---- inputs
[ -z "$(git -C "$WT" status --porcelain -- scripts)" ] || die "$WT has uncommitted changes in scripts/"
HEAD=$(git -C "$WT" rev-parse HEAD)
[ "$(git -C "$RSL" rev-parse --short=12 HEAD)" = "$RSL_EXPECT" ] || die "$RSL is not at $RSL_EXPECT"
POOL=$(readlink -f "$POOL") || die "pool folder not found"
case "$(echo "$POOL" | tr '[:upper:]' '[:lower:]')" in *t15*|*holdout*|*sealed*|*anymal*) die "sealed or foreign pool: $POOL";; esac
for f in "$H24" "$NORM" "$POOL/startup.json" "$POOL/manifest.json" "$POOL/segments/manifest.csv"; do [ -f "$f" ] || die "missing $f"; done
sha256sum "$H24" | grep -q "^$H24_SHA" || die "$H24 is not H24 ($H24_SHA)"
sha256sum "$NORM" | grep -q "^$NORM_SHA" || die "$NORM is not the T16 normalizer ($NORM_SHA)"
CUDA_VISIBLE_DEVICES="" "$PY" - "$POOL" "$R1" <<'PYIN' || die "pool check failed"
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
echo "ok code ${HEAD:0:12}, H24 $H24_SHA, normalizer $NORM_SHA"

arm() {   # $1 arm -> its options
  case "$1" in
    today)  echo "--forecast-groups 24 --startup-forecast 8";;
    mixed)  echo "--forecast-groups 1,4,8,24 --startup-forecast 8";;
    closed) echo "--forecast-groups 1,4,8,24 --startup-forecast 24 --reach-fall";;
    *) return 1;;
  esac
}
for x in $ARMS; do arm "$x" > /dev/null || die "unknown arm $x"; done
run() {   # $1 arm, $2 seed, $3 output folder, rest: extra options
  local a=$1 s=$2 d=$3; shift 3
  # shellcheck disable=SC2046
  "$PY" "$HERE/go2_t16_horizon_pilot.py" --data "$POOL/segments" --startup-segments "$POOL/startup.json" --norm "$NORM" \
    --init "$H24" --output "$d/wm.pt" --forecast 24 --eligible-forecast 24 --lr 1e-4 --seed "$s" --backward-per-head \
    $(arm "$a") "$@" > "$d/fit.log" 2>&1 || { tail -4 "$d/fit.log"; return 1; }
}
table() {   # $1 folder with <arm>_s<seed>/wm.pt.pilot.json: one line per fit, the pool identity and the fairness check per seed
  CUDA_VISIBLE_DEVICES="" "$PY" - "$1" "$POOL" "$R1" <<'PYT'
import collections, glob, json, os, sys
by, r1 = collections.defaultdict(dict), sys.argv[3]
t23 = json.load(open(f"{r1}/refit/r1/wm.pt.pilot.json")) if os.path.realpath(f"{r1}/prepare/r1/data") == sys.argv[2] else None
print("fit          | updates rows/upd startup | share of updates 1/4/8/24 | fall rows drawn: 1/4/8/24/startup | falls in windows | s/it")
for f in sorted(glob.glob(f"{sys.argv[1]}/*_s*/wm.pt.pilot.json")):
    p, tag = json.load(open(f)), os.path.basename(os.path.dirname(f))
    g = p["groups"]; get = lambda n, k: g.get(n, {}).get(k, 0)
    n = sum(t["updates"] for t in g.values())
    print(f"{tag:12s} | {n:7d} {p['rows_per_update']:8.0f} {p['startup_minibatches']:7d} | "
          + "/".join(f"{get(k, 'updates_share'):.2f}" for k in ("1", "4", "8", "24")) + " | "
          + "/".join(str(get(k, "fall_rows")) for k in ("1", "4", "8", "24", "startup")) + f" | {p['event_falls']} | {p['s_per_it']:.2f}")
    if t23 is not None:
        same = all(p[k] == t23[k] for k in ("standard_windows", "startup_windows"))
        same &= p["reach_fall"] or p["device"] == "cpu" or p["starts_sha256"] == t23["starts_sha256"]     # GPU against GPU
        assert same, f"{tag}: the rows are not those of T23's block 1 refit"
    arm, seed = tag.rsplit("_s", 1)
    by[seed][arm] = (n, p["startup_minibatches"], p["rows_per_update"], p["aux_sha256"], p["init_sha256"], p["lr"])
for seed, arms in by.items():
    v = list(arms.values())
    same = all(x[:2] == v[0][:2] and x[3:] == v[0][3:] and abs(x[2] - v[0][2]) < 56 for x in v)
    assert same, f"seed {seed}: the arms are NOT matched: {arms}"
    print(f"seed {seed}: {len(v)} arm(s) matched: updates, startup updates, rows per update (less than 1 window apart), frozen stop layers, start model")
PYT
}

if [ "$MODE" = check ]; then
  export CUDA_VISIBLE_DEVICES=""
  OUT=$WT/logs/step_c/check_$(date -u +%m%d_%H%M%S); mkdir -p "$OUT"
  "$PY" -m pytest -q -p no:cacheprovider "$HERE/analysis/tests/test_go2_step_c_trainer.py" \
    "$HERE/analysis/tests/test_go2_t16_horizon_pilot.py" "$HERE/analysis/tests/test_go2_t25_fit_pair.py" > "$OUT/tests.log" 2>&1 \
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

# ---- fit (GPU)
[ -n "${SEEDS:-}" ] || die "give SEEDS (new fit seeds, from the approval row)"
[ "${APPROVED:-}" = "$HEAD" ] || die "APPROVED must be the approved commit; this worktree is at $HEAD"
export CUDA_VISIBLE_DEVICES=0
mkdir -p "$(dirname "$LOCK")"; exec 8> "$LOCK"
flock -n 8 || { echo "$(date -u +%H:%M) UTC another project GPU job holds $LOCK; waiting"; flock 8; }
OUT=${OUT:-$WT/logs/step_c/fits_$(date -u +%m%d_%H%M%S)}; mkdir -p "$OUT"
exec 9>> "$OUT/lock"; flock -n 9 || die "$OUT is in use"
for s in $SEEDS; do for x in $ARMS; do
  d=$OUT/${x}_s$s
  [ -f "$d/wm.pt.pilot.json" ] && { echo "kept $x seed $s"; continue; }
  [ ! -e "$d" ] || die "$d is an unfinished fit; look at $d/fit.log and move the folder away"
  n=0
  while :; do
    free=$(nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits) || die "nvidia-smi failed; resume with OUT=$OUT"
    jobs=$(pgrep -f "$OTHER" | wc -l || true)
    [ "$jobs" != 0 ] || [ "$free" -lt $FREE_MIB ] || break
    [ $((n % 30)) != 0 ] || echo "$(date -u +%H:%M) UTC waiting: $jobs other project job(s), $free MiB free, $FREE_MIB needed"
    n=$((n + 1)); sleep 60
  done
  mkdir "$d"; echo "$(date -u +%H:%M) UTC fit $x seed $s"
  run "$x" "$s" "$d" --iterations 300 --device cuda:0 || die "$x seed $s ($d/fit.log); move that folder away and resume with OUT=$OUT"
  table "$OUT" > "$OUT/table.txt" || die "stopped after $x seed $s: the arms or the recordings are not as planned"
done; done
table "$OUT"
(cd "$OUT" && sha256sum ./*_s*/wm.pt | cut -c1-12,65-)
echo "STEP C FITS DONE -> $OUT (commit $HEAD)"
