#!/usr/bin/env bash
# Six start walkers, each with its own first minutes (RULE-six-start-walkers.md, go2_six.py). Only go2_queue.sh starts these jobs: it holds the approval and all guards.
# Every part that is finished stays, so a second start goes on where the first one ended.
#   check      processor: T20's six sisters with their optimizers, the old files, the collector (wt/live-collector, a pinned public version with the random arm that recorded START), the tests
#   minutes    six short recordings, 16 robots x 40 s, hard random commands, x0.30
#   pools      processor: the pools of the six fits and their real draws
#   fit K      H24 refitted with the minutes of sister K, and its stop calibration
#   pair K     she practises 300 updates in H24 and in her own model, each from her own optimizer, then the 12 recordings
#   read       processor: the reading, when all six pairs are there
# Exit: 0 done; 1 error; 2 refused.
set -uo pipefail
refuse() { echo "REFUSED: $*"; exit 2; }
fail() { echo "ERROR: $*"; exit 1; }
[ -n "${QUEUE_JOB:-}" ] || refuse "this file is started by go2_queue.sh only"
WS=${WS:-/workspace} PY=${PY:-/isaac-sim/python.sh} JOB=${1:-} ARG=${2:-} TICK=${POLL:-5}
if [ -z "${SECOND:-}" ] && [ "$JOB" != check ]; then                           # an error (1) is tried once more, finished parts stay; 2 is not
  SECOND=no bash "${BASH_SOURCE[0]}" "$@"; R=$?; [ $R = 1 ] || exit $R
  echo "== FIRST TRY FAILED, once more"; SECOND=yes exec bash "${BASH_SOURCE[0]}" "$@"
fi
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd); MB=$CODE/scripts/reinforcement_learning/model_based RL=$CODE/scripts/reinforcement_learning/rsl_rl AN=$CODE/scripts/reinforcement_learning/model_based/analysis
UP=$WS/Uncertainty-Aware-Robotic-World-Model-Go2/upstream; RSL=$UP/rsl_rl_rwm P2=$UP/robotic_world_model/logs/p2 T16=$UP/robotic_world_model/logs/p2/t16_1203/prepare/data
H24=$P2/t16_horizon_1205_1533/h24/wm.pt NORM=$T16/go2_norm.npz CAL=$P2/a4_d1_cal3/probe.npz ASSET=$P2/v6w2_rest_1118/e16_s2_check.npz DATA=$T16/start_data W6=$WS/wt/w6/logs/p2
L=$CODE/logs/p2/six OLD=$WS/wt/w6/logs/p2/w6_pools/w6a COL=$WS/wt/live-collector SHARE=0.39049834759605767
[ "$(git -C "$RSL" rev-parse --short=12 HEAD)" = 6b4eaf6ed352 ] && [ -z "$(git -C "$RSL" status --porcelain --untracked-files=no)" ] || refuse "rsl_rl_rwm is not a clean 6b4eaf6ed352"
[ "$(git -C "$UP/IsaacLab" rev-parse --short=12 HEAD)" = 3c6e67bb5c7a ] || refuse "IsaacLab is not 3c6e67bb5c7a"
[[ $(git -C "$COL" rev-parse HEAD) == 8ef21b15b653* ]] && [ -z "$(git -C "$COL" status --porcelain --untracked-files=no)" ] || refuse "the collector is not a clean 8ef21b15b653"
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
record() {   # record FOLDER: the recordings of FOLDER/jobs.txt
  local dir=$1 name kind floor seed policy
  while read -r name kind floor seed policy <&7; do
    [ ! -f "$dir/$name/summary.json" ] || continue
    disk; aside "$dir/$name" "$dir/$name.log"; echo "== recording $name"
    mkdir "$dir/$name"
    gpu "$dir/$name.log" "${ONE:-1800}" "$RL/go2_live_collector.py" --arm random --commands hard --model "$H24" --normalizer "$NORM" --task Template-Isaac-Velocity-Flat-Unitree-Go2-Start-v0 \
      --checkpoint "$policy" --num_envs 256 --num_steps 2000 --seed "$seed" --friction-scale "$floor" --headless --out "$dir/$name/trace.npz"
    grep -q '^\[live\] done$' "$dir/$name.log" || { tail -n 8 "$dir/$name.log" | cut -c1-300; fail "the recording $name did not finish"; }
    cpu "$AN/go2_exam.py" summary --out "$dir" --name "$name" && [ -f "$dir/$name/summary.json" ] || fail "the recording $name does not count"
  done 7< "$dir/jobs.txt"
}
six() { local m=$1; shift; cpu "$MB/go2_six.py" "$m" --out "$L" "$@"; }
fits() {   # fits MODE ARM SEED
  env FREE_MIB=1 BASE="$WS" RSL="$RSL" PY="$PY" POOL="$OLD" ARMS="$2" SEEDS="$3" OWN="$L/pools/s$3" STOP_LAYERS=1 APPROVED="$(git -C "$CODE" rev-parse HEAD)" OUT="$L/fits" LOCK="$L/gpu.lock" OTHER='[n]o such job' bash "$MB/step_c_fits.sh" "$1"
}
mkdir -p "$L"; cd "$L" || exit 1
case $JOB in fit|pair) [[ $ARG =~ ^[1-6]$ ]] || refuse "sister '$ARG' (1 to 6)"; S=$((8550 + ARG));; esac
case $JOB in
check)
  disk; for f in "$H24" "$NORM" "$CAL" "$ASSET" "$OLD/new.json" "$T16/reset_states.npz" "$DATA/start_data.json"; do [ -f "$f" ] || fail "$f is not there"; done
  six walkers --ws "$WS" || fail "the sisters are not as planned"
  cpu -c "import sys; sys.path.insert(0, '$MB'); import go2_first_day as g; d = g.old_part('$OLD')[1]; print('old files', d); assert d == g.OLD_DIGEST" || fail "the old files are not those of the first day"
  cpu -m pytest -q -p no:cacheprovider "$AN/tests/test_go2_six.py" "$AN/tests/test_go2_first_day.py" "$AN/tests/test_go2_exam.py" "$AN/tests/test_go2_new_share.py" || fail "a test failed";;
minutes)
  six walkers --ws "$WS" || fail "the sisters are not as planned"
  while read -r N SEED WALKER <&6; do
    d=$L/minutes/$N; [ ! -f "$d/summary.json" ] || { echo "$N: kept"; continue; }
    disk; aside "$d" "$d.log"; mkdir -p "$d"; echo "== her own minutes: $N"
    # the random arm asks no model; the collector only writes what H24 would have said into its log
    # from the collector's folder: the recorder writes the commit of the folder it is started in
    (cd "$COL" && PYTHONPATH="/isaac-sim/kit/extscore/omni.client.lib:$RSL:$COL/source/mbrl" gpu "$d.log" "${ONE:-1800}" "$COL/scripts/reinforcement_learning/rsl_rl/go2_live_collector.py" --choose random --model "$H24" --normalizer "$NORM" --task Template-Isaac-Velocity-Flat-Unitree-Go2-Start-v0 \
      --checkpoint "$WALKER" --num_envs 16 --num_steps 2000 --seed "$SEED" --friction-scale 0.3 --headless --out "$d/trace.npz")
    grep -q '^\[live\] done$' "$d.log" || { tail -n 8 "$d.log" | cut -c1-300; fail "the recording of $N did not finish"; }
    six minute --name "$N" && [ -f "$d/summary.json" ] || fail "the recording of $N does not count"
  done 6< "$L/minutes.txt";;
pools)
  [ -f "$L/pools/s8556/first_day.json" ] || { aside "$L/pools" "$L/bundle.npz"; six pools --old "$OLD" || fail "no pools"; }
  for k in 1 2 3 4 5 6; do
    s=$((8550 + k)); [ ! -f "$L/draws_s$s.ok" ] || continue
    A=$(six arm --pair $k); x=$(tail -n 1 <<< "$A"); [[ $x =~ ^f[dro]$ ]] || { echo "$A"; fail "sister $k: no recipe"; }
    echo "== draws of $x, seed $s"; O=$(fits draws "$x" "$s") || { echo "$O"; fail "the draws of seed $s"; }
    echo "$O"; d=$(sed -n 's/^STEP C DRAWS PASS -> \([^ ]*\).*/\1/p' <<< "$O"); cpu "$MB/go2_first_day.py" shares --fit "$d/${x}_s$s" || fail "$x $s drew other shares"; touch "$L/draws_s$s.ok"
  done;;
fit)
  [ -f "$L/draws_s$S.ok" ] || fail "the draws of seed $S were not checked"
  A=$(six arm --pair "$ARG"); x=$(tail -n 1 <<< "$A"); [[ $x =~ ^f[dro]$ ]] || { echo "$A"; fail "sister $ARG: no recipe"; }; d=$L/fits/${x}_s$S t=$(date -u +%m%d_%H%M%S); mkdir -p "$L/cut"
  if [ ! -f "$d/stop/reload_ok" ]; then
    if [ -f "$d/wm.pt.pilot.json" ]; then [ ! -e "$d/stop" ] || mv "$d/stop" "$L/cut/stop_${x}_${S}_$t"; elif [ -e "$d" ]; then mv "$d" "$L/cut/${x}_${S}_$t"; fi
    echo "== fit $x seed $S"; fits fit "$x" "$S"
  fi
  [ -f "$d/stop/reload_ok" ] && cpu "$MB/go2_first_day.py" shares --fit "$d" || fail "the fit $x $S does not count";;
pair)
  six plan --pair "$ARG" --t16-data "$T16" --start-data "$DATA" --asset "$ASSET" --pose-ref "$CAL" || fail "the inputs are not the planned ones"; o=$L/p$ARG
  while read -r N RUN SEED WM WALKER <&6; do
    [ ! -f "$o/trained/$N.json" ] || { echo "$N: kept"; continue; }
    cd "$o" || exit 1; aside "$o"/logs/offline/go2_flat/*_"$RUN" "$o/train_$N.log"; echo "== training $N"
    # the recipe of the main question; only the start walker is another one
    gpu "$o/train_$N.log" "${TRAIN:-10800}" "$MB/e1_train.py" --wm-checkpoint "$WM" --penalty-weight -1.0 --reward-contract s2 --asset-trace "$ASSET" --start-data "$DATA" --init-policy-checkpoint "$WALKER" --init-policy-optimizer \
      --max-iterations 300 --startup-resets "$T16/reset_states.npz" --startup-share $SHARE --lazy-start-data paper_warm "$RUN" go2_flat --seed "$SEED" --record-imagination
    cpu "$AN/go2_practice.py" trained --out "$o" --name "$N" || { tail -n 8 "$o/train_$N.log" | cut -c1-300; fail "the training of $N does not count"; }
  done 6< <(six jobs --pair "$ARG")
  six same --pair "$ARG" && six tests --pair "$ARG" || fail "pair $ARG is not as planned"; record "$o/tests";;
read) six read || fail "no reading";;
*) refuse "job '$JOB' (check | minutes | pools | fit K | pair K | read)";;
esac
echo "== $JOB $ARG done"
