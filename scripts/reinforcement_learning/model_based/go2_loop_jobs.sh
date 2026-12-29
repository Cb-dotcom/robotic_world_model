#!/usr/bin/env bash
# DRAFT, not started, not approved. Close the loop (RULE-close-the-loop.md, go2_loop.py). Only go2_queue.sh starts these jobs: it holds the approval and all guards.
# Every part that is finished stays, so a second start goes on where the first one ended.
#   check         processor: every input that must be there NOW is the planned one, the tests pass. The first-day models are not looked at: they may come later
#   gate          START and the three walkers that practised in e1, one hard recording each; under 20 falls of the three: this job fails on purpose and nothing after it starts
#   start         START's two hard recordings
#   main K        pair K: START practises 300 updates in "before" and "random", then their hard recordings
#   spread K      the same for "spread"
#   floor, floor_spread      the usual commands on the normal floor: START, before, random; then spread
#   first         the three trainings of the arm "first" (needs the first-day fits) and its recordings
#   a             T34's six A walkers, four recordings each
#   read NAME     processor: the reading of everything that is complete
# Exit: 0 done; 1 error or no room; 2 refused.
set -uo pipefail
refuse() { echo "REFUSED: $*"; exit 2; }
fail() { echo "ERROR: $*"; exit 1; }
[ -n "${QUEUE_JOB:-}" ] || refuse "this file is started by go2_queue.sh only"
WS=${WS:-/workspace} PY=${PY:-/isaac-sim/python.sh} JOB=${1:-} ARG=${2:-} TICK=${POLL:-5}
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd); MB=$CODE/scripts/reinforcement_learning/model_based RL=$CODE/scripts/reinforcement_learning/rsl_rl AN=$CODE/scripts/reinforcement_learning/model_based/analysis
UP=$WS/Uncertainty-Aware-Robotic-World-Model-Go2/upstream; RSL=$UP/rsl_rl_rwm RAMP=$WS/wt/exam-ramp/logs/p2/exam_ramp/ramp.json P2=$UP/robotic_world_model/logs/p2 T16=$UP/robotic_world_model/logs/p2/t16_1203/prepare/data
H24=$P2/t16_horizon_1205_1533/h24/wm.pt NORM=$T16/go2_norm.npz CAL=$P2/a4_d1_cal3/probe.npz ASSET=$P2/v6w2_rest_1118/e16_s2_check.npz DATA=$T16/start_data
EXAM=$WS/wt/ladder/logs/p2/exam31 L=$CODE/logs/p2/loop FILES=$WS/wt/close-loop-files FIRST=$WS/wt/first-day/logs/p2/first_day/fits SHARE=0.39049834759605767
[ "$(git -C "$RSL" rev-parse --short=12 HEAD)" = 6b4eaf6ed352 ] && [ -z "$(git -C "$RSL" status --porcelain --untracked-files=no)" ] || refuse "rsl_rl_rwm is not a clean 6b4eaf6ed352"
[ "$(git -C "$UP/IsaacLab" rev-parse --short=12 HEAD)" = 3c6e67bb5c7a ] || refuse "IsaacLab is not 3c6e67bb5c7a"
START=""; for f in {"$WS/wt/t16h","$UP/robotic_world_model"}/logs/offline/go2_flat/2026-12-05_21-09-17_5011/policy_4298.pt; do [ -n "$START" ] || [ ! -f "$f" ] || START=$f; done
[ -n "$START" ] || refuse "START's file is not there"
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
record() {   # record FOLDER FILTER [--whole]: the recordings of FOLDER/jobs.txt whose name fits FILTER
  local dir=$1 name kind floor seed policy
  while read -r name kind floor seed policy <&7; do
    [[ $name =~ $2 ]] && [ ! -f "$dir/$name/summary.json" ] || continue
    disk; aside "$dir/$name" "$dir/$name.log"; echo "== recording $name"
    if [ "$kind" = hard ]; then
      mkdir "$dir/$name"
      gpu "$dir/$name.log" "${ONE:-1800}" "$RL/go2_live_collector.py" --arm random --commands hard --model "$H24" --normalizer "$NORM" --task Template-Isaac-Velocity-Flat-Unitree-Go2-Start-v0 \
        --checkpoint "$policy" --num_envs 256 --num_steps 2000 --seed "$seed" --friction-scale "$floor" --headless --out "$dir/$name/trace.npz"
      grep -q '^\[live\] done$' "$dir/$name.log" || { tail -n 8 "$dir/$name.log" | cut -c1-300; fail "the recording $name did not finish"; }
    else
      gpu "$dir/$name.log" "${ONE:-1800}" "$RL/go2_branch_record.py" --num_envs 256 --num_steps 2000 --cmd_resample_s 10 --headless --out "$dir/$name" --mode level --friction-scale "$floor" --seed "$seed" --checkpoint "$policy"
      grep -qs '"complete": true' "$dir/$name/result.json" || { tail -n 8 "$dir/$name.log" | cut -c1-300; fail "the recording $name did not finish"; }
    fi
    cpu "$AN/go2_exam.py" summary --out "$dir" --name "$name" $([[ $name != START_* ]] || echo --whole) && [ -f "$dir/$name/summary.json" ] || fail "the recording $name does not count"
  done 7< "$dir/jobs.txt"
}
tool() { local m=$1; shift; cpu "$MB/go2_loop.py" "$m" "$@"; }
tests() { local x; for x in "$@"; do tool tests --out "$L" --what "$x" --files "$FILES" --exam "$EXAM" --start "$START" --first "$L/first" || fail "no list of the recordings $x"; record "$L/tests/$x" .; done; }
plan() { local o=$1; shift; mkdir -p "$o"; tool plan --out "$o" --files "$FILES" --start "$START" --t16-data "$T16" --start-data "$DATA" --asset "$ASSET" --pose-ref "$CAL" "$@" || fail "the inputs are not the planned ones"; }
train() {   # train FOLDER PAIR ARMS: the folder holds list.json; START practises 300 updates in each of these models
  local o=$1 N RUN SEED WM x
  while read -r N RUN SEED WM <&6; do
    [ ! -f "$o/trained/$N.json" ] || { echo "$N: kept"; continue; }
    cd "$o" || exit 1; aside "$o"/logs/offline/go2_flat/*_"$RUN" "$o/train_$N.log"; echo "== training $N"
    # the recipe of T34 and of the ladder: --lazy-start-data (same batches, less memory) and --record-imagination (changes nothing in the training)
    gpu "$o/train_$N.log" "${TRAIN:-10800}" "$MB/e1_train.py" --wm-checkpoint "$WM" --penalty-weight -1.0 --reward-contract s2 --asset-trace "$ASSET" --start-data "$DATA" --init-policy-checkpoint "$START" --init-policy-optimizer \
      --max-iterations 300 --startup-resets "$T16/reset_states.npz" --startup-share $SHARE --lazy-start-data paper_warm "$RUN" go2_flat --seed "$SEED" --record-imagination
    cpu "$AN/go2_practice.py" trained --out "$o" --name "$N" || { tail -n 8 "$o/train_$N.log" | cut -c1-300; fail "the training of $N does not count"; }
  done 6< <(tool jobs --out "$o" --pair "$2" --arms "$3")
  for x in ${3//,/ }; do [ "$x" = before ] || tool same --out "$L" --first "$L/first" --pair "$2" --arm "$x" || fail "pair $2 is not as planned"; done
}
MODELS=${MODELS:-565e7e730099}                                                 # first 12 digits of models.json
[[ "$(sha256sum < "$FILES/models.json" 2>/dev/null)" == "$MODELS"* ]] || refuse "the packed models are not $MODELS"
mkdir -p "$L"; cd "$L" || exit 1
case $JOB in main|spread) [[ $ARG =~ ^[1-3]$ ]] || refuse "pair '$ARG' (1 to 3)";; esac

case $JOB in
check)
  disk; plan "$L"; for f in "$EXAM/list.json" "$H24" "$NORM"; do [ -f "$f" ] || fail "$f is not there"; done
  cpu -m pytest -q -p no:cacheprovider "$AN/tests/test_go2_loop.py" "$AN/tests/test_go2_exam.py" || fail "a test failed";;
gate)
  tests gate; tool gate --out "$L"; R=$?
  [ $R != 3 ] || { echo "NO ROOM IS NOT AN ERROR: the rule stops here on purpose, no training of the loop runs. Do not repair it, do not start it again"; exit 1; }
  [ $R = 0 ] || fail "the gate was not read";;
start) tests start;;
main) plan "$L"; train "$L" "$ARG" before,random; tests "main$ARG";;
spread) plan "$L"; train "$L" "$ARG" spread; tests "spread$ARG";;
floor) tests floor_start floor_main;;
floor_spread) tests floor_spread;;
first) plan "$L/first" --first "$FIRST"; for k in 1 2 3; do train "$L/first" $k first; done; tests first floor_first;;
a) tests a floor_a;;
read) [[ $ARG =~ ^[a-z0-9_]+$ ]] || refuse "read '$ARG'"; tool read --out "$L" --files "$FILES" --ramp "$RAMP" --name "$ARG" || fail "no reading";;
*) refuse "job '$JOB' (check | gate | start | main K | spread K | floor | floor_spread | first | a | read NAME)";;
esac
echo "== $JOB $ARG done"
