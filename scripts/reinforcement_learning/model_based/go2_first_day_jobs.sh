#!/usr/bin/env bash
# First day (orders 17.69 B, RULE-first-day.md). Started by go2_queue.sh only, one job at a time; every job can start again and goes on where it was.
#   check       processor: files, hashes, tests
#   pools [ARM] processor: the pools of the three pairs, and the real draws of the fits: with (fd) and without falls (fr), or of ARM alone
#   fit SEED    one fit fd and its stop calibration (7601, 7602, 7603)
#   fit_fr SEED the same without the falling episodes;   fit_fo SEED the same recipe with no new data (orders 17.88 C)
#   gap         processor, after e_read: does the gap open again? (RULE-gap-opens-again.md, go2_gap_again.py); a second start prints it again
# Exit: 0 done; 1 error; 2 refused.
set -uo pipefail
refuse() { echo "REFUSED: $*"; exit 2; }
fail() { echo "ERROR: $*"; exit 1; }
[ -n "${QUEUE_JOB:-}" ] || refuse "this file is started by go2_queue.sh only"
WS=${WS:-/workspace} PY=${PY:-/isaac-sim/python.sh} JOB=${1:-} ARG=${2:-} TICK=${POLL:-5}
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd); MB=$CODE/scripts/reinforcement_learning/model_based RL=$CODE/scripts/reinforcement_learning/rsl_rl AN=$CODE/scripts/reinforcement_learning/model_based/analysis
UP=$WS/Uncertainty-Aware-Robotic-World-Model-Go2/upstream; RSL=$UP/rsl_rl_rwm P2=$UP/robotic_world_model/logs/p2 T16=$UP/robotic_world_model/logs/p2/t16_1203/prepare/data
H24=$P2/t16_horizon_1205_1533/h24/wm.pt NORM=$T16/go2_norm.npz CAL=$P2/a4_d1_cal3/probe.npz ASSET=$P2/v6w2_rest_1118/e16_s2_check.npz DATA=$T16/start_data W6=$WS/wt/w6/logs/p2
F=$CODE/logs/p2/first_day OLD=$WS/wt/w6/logs/p2/w6_pools/w6a BUNDLE=${BUNDLE:-$WS/wt/first-day-files/bundle.npz} BUNDLE_SHA=595424044265
[ "$(git -C "$RSL" rev-parse --short=12 HEAD)" = 6b4eaf6ed352 ] && [ -z "$(git -C "$RSL" status --porcelain --untracked-files=no)" ] || refuse "rsl_rl_rwm is not a clean 6b4eaf6ed352"
[ "$(git -C "$UP/IsaacLab" rev-parse --short=12 HEAD)" = 3c6e67bb5c7a ] || refuse "IsaacLab is not 3c6e67bb5c7a"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=offline ACCEPT_EULA=Y OMNI_KIT_ACCEPT_EULA=YES PRIVACY_CONSENT=Y PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="/isaac-sim/kit/extscore/omni.client.lib:$RSL:$CODE/source/mbrl"
W=$(CUDA_VISIBLE_DEVICES="" "$PY" -c 'import importlib.util as u; print("mbrl=" + u.find_spec("mbrl").origin)' 2>/dev/null | sed -n 's/^mbrl=//p'); [[ $W == "$CODE"/* ]] || refuse "mbrl is '$W', not the one of $CODE"
cpu() { CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} nice -n 10 "$PY" "$@"; }
aside() { local f; for f in "$@"; do [ ! -e "$f" ] || mv -T "$f" "$f.unfinished_$(date -u +%m%d_%H%M%S)" || exit 1; done; }
below() { local c; for c in $(pgrep -P "$1"); do echo "$c"; below "$c"; done; }
gpu() {   # gpu LOG SECONDS arguments...: ends the program after SECONDS or after a Python error (Isaac can hang after one); its files decide, not its exit code
  local log=$1 most=$2 p k t0; t0=$(date +%s); shift 2
  CUDA_VISIBLE_DEVICES=0 "$PY" "$@" > "$log" 2>&1 & p=$!
  while kill -0 $p 2>/dev/null; do
    sleep "$TICK"
    if grep -q "^Traceback" "$log" || [ $(( $(date +%s) - t0 )) -ge "$most" ]; then
      sleep "$TICK"; k="$p $(below $p | tr '\n' ' ')"; kill -TERM $k 2>/dev/null; sleep "$TICK"; kill -KILL $k 2>/dev/null; break
    fi
  done
  wait $p 2>/dev/null; echo "   $(( $(date +%s) - t0 )) s"
}
disk() { local g; g=$(df -BG --output=avail "$CODE" | tr -dc 0-9); [ "${g:-0}" -ge "${DISK:-60}" ] || fail "only ${g:-0} GB of disk free, ${DISK:-60} needed"; }
mkdir -p "$F"; cd "$F" || exit 1
out() { [ "$1" = fd ] && echo "$F/fits" || echo "$F/fits_$1"; }      # a folder for each arm: step_c_fits.sh compares the arms of one folder, and these two differ in the falls on purpose
fits() {   # fits MODE ARM SEED
  env FREE_MIB=1 BASE="$WS" RSL="$RSL" PY="$PY" POOL="$OLD" ARMS="$2" SEEDS="$3" OWN="$F/pools/s$3" STOP_LAYERS=1 APPROVED="$(git -C "$CODE" rev-parse HEAD)" OUT="$(out "$2")" LOCK="$F/gpu.lock" OTHER='[n]o such job' bash "$MB/step_c_fits.sh" "$1"
}
one() {   # one ARM SEED
  local d t; d=$(out "$1")/$1_s$2; t=$(date -u +%m%d_%H%M%S)
  [[ " 7601 7602 7603 " == *" $2 "* && -n $2 ]] || refuse "fit '$2'"; [ -f "$F/draws_s$2.ok" ] || fail "the draws of seed $2 were not checked"
  mkdir -p "$F/cut"
  if [ ! -f "$d/stop/reload_ok" ]; then
    if [ -f "$d/wm.pt.pilot.json" ]; then [ ! -e "$d/stop" ] || mv "$d/stop" "$F/cut/stop_$1_$2_$t"; elif [ -e "$d" ]; then mv "$d" "$F/cut/$1_$2_$t"; fi
    echo "== fit $1 seed $2"; fits fit "$1" "$2"
  fi
  [ -f "$d/stop/reload_ok" ] && cpu "$MB/go2_first_day.py" shares --fit "$d" || fail "the fit $1 $2 does not count"
}
case $JOB in
check)
  disk; for f in "$H24" "$NORM" "$CAL" "$OLD/new.json" "$BUNDLE"; do [ -f "$f" ] || fail "$f is not there"; done
  [[ "$(sha256sum < "$BUNDLE")" == "$BUNDLE_SHA"* ]] || fail "the bundle is not $BUNDLE_SHA"
  cpu -c "import sys; sys.path.insert(0, '$MB'); import go2_first_day as g; d = g.old_part('$OLD')[1]; print('old files', d); sys.exit(d != g.OLD_DIGEST)" || fail "the old files are not those of the laptop"
  cpu -m pytest -q -p no:cacheprovider "$AN/tests/test_go2_first_day.py" "$AN/tests/test_go2_gap_again.py" "$AN/tests/test_go2_new_share.py" || fail "a test failed"
  for x in "$WS/wt/t34/logs/p2/t34_control_1222_1226/train" "$WS/wt/twins/logs/p2/twin_8101_*/h24/wm.pt" "$WS/wt/twins-ws/logs/p2/twin_8102_*/h24/wm.pt"; do compgen -G "$x" > /dev/null || echo "NOTE: the gap reading will stop, not there: $x"; done;;
pools)
  [ -f "$F/pools/s7603/first_day.json" ] || { aside "$F/pools"; cpu "$MB/go2_first_day.py" pools --bundle "$BUNDLE" --old "$OLD" --out "$F/pools" || fail "no pools"; }
  for s in 7601 7602 7603; do
    [ ! -f "$F/draws_s$s.ok" ] || continue
    for x in ${ARG:-fd fr}; do
      echo "== draws of $x, seed $s"; O=$(fits draws $x "$s") || { echo "$O"; fail "the draws of $x, seed $s"; }
      echo "$O"; D=$(sed -n 's/^STEP C DRAWS PASS -> \([^ ]*\).*/\1/p' <<< "$O"); cpu "$MB/go2_first_day.py" shares --fit "$D/${x}_s$s" || fail "$x $s drew other shares"
    done; touch "$F/draws_s$s.ok"
  done;;
fit) one fd "$ARG";;
fit_fr) one fr "$ARG";;
fit_fo) one fo "$ARG";;
gap)
  G=$WS/wt/ladder/logs/p2/exam31
  if [ ! -f "$F/gap_again.json" ]; then
    A=$(compgen -G "$WS/wt/twins/logs/p2/twin_8101_*/h24/wm.pt" | sort | tail -n 1) B=$(compgen -G "$WS/wt/twins-ws/logs/p2/twin_8102_*/h24/wm.pt" | sort | tail -n 1); [ -n "$A" ] && [ -n "$B" ] || fail "a twin is not there"
    cpu "$AN/go2_gap_again.py" read --exam "$G" --t34 "$WS/wt/t34" --h24 "$H24" --twin-a "$A" --twin-b "$B" --norm "$NORM" --out "$F/gap_again.json" || fail "no reading of the gap"
  else cpu -c "import json; print('\n'.join(json.load(open('$F/gap_again.json'))['text']))"; fi;;
*) refuse "job '$JOB' (check | pools | fit SEED | fit_fr SEED | fit_fo SEED | gap)";;
esac
echo "FIRST DAY JOB DONE: $JOB $ARG"
