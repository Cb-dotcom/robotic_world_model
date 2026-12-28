#!/usr/bin/env bash
# The jobs 4, 7 and 8 of orders 17.51, 17.57 and 17.58 (RULE-penalty-control.md, RULE-sisters-practise.md, RULE-cousins-2.md). Only go2_queue.sh starts them: it holds the approval and all guards.
# Every part that is finished stays, so a second start goes on where the first one ended.
#   check          processor: every outside package is really imported, every input is there, the tests pass
#   weight         job 4: the extra seed: ON, then at most five trainings of NEAR START until its weight is fixed
#   start          job 4: START's tests
#   block K R      job 4: the five trainings of model K with training seed R, then their tests. Block 1 1 also writes the number of training seeds for each
#                  model: two if its five trainings and their tests took under 150 minutes on the card (17.60), else one
#   control_read   processor: the reading of job 4
#   before         job 7: START and the six sisters before practice
#   sister K       job 7: six trainings of sister K, then their recordings
#   sisters_read   processor: the reading of job 7
#   cousin NAME, cousins_rec     job 8, as W4
# Exit: 0 done; 1 error; 2 refused.
set -uo pipefail
refuse() { echo "REFUSED: $*"; exit 2; }
fail() { echo "ERROR: $*"; exit 1; }
[ -n "${QUEUE_JOB:-}" ] || refuse "this file is started by go2_queue.sh only"
WS=${WS:-/workspace} PY=${PY:-/isaac-sim/python.sh} JOB=${1:-} ARG=${2:-} REP=${3:-} TICK=${POLL:-5}
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd); MB=$CODE/scripts/reinforcement_learning/model_based RL=$CODE/scripts/reinforcement_learning/rsl_rl AN=$CODE/scripts/reinforcement_learning/model_based/analysis
UP=$WS/Uncertainty-Aware-Robotic-World-Model-Go2/upstream; RSL=$UP/rsl_rl_rwm P2=$UP/robotic_world_model/logs/p2 T16=$UP/robotic_world_model/logs/p2/t16_1203/prepare/data
H24=$P2/t16_horizon_1205_1533/h24/wm.pt NORM=$T16/go2_norm.npz CAL=$P2/a4_d1_cal3/probe.npz ASSET=$P2/v6w2_rest_1118/e16_s2_check.npz DATA=$T16/start_data W6=$WS/wt/w6/logs/p2
LADDER=${LADDER:-$WS/wt/ladder/logs/p2/ladder} SHARE=0.39049834759605767 C4=$CODE/logs/p2/penalty_control C7=$CODE/logs/p2/sisters_practise C8=$CODE/logs/p2/cousins_2 TASK=Template-Isaac-Velocity-Flat-Unitree-Go2-Start-v0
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
  wait $p 2>/dev/null; echo $(( $(date +%s) - t0 )) > "$log.seconds"; echo "   $(cat "$log.seconds") s"
}
disk() { local g; g=$(df -BG --output=avail "$CODE" | tr -dc 0-9); [ "${g:-0}" -ge "${DISK:-60}" ] || fail "only ${g:-0} GB of disk free, ${DISK:-60} needed"; }
bad() { tail -n 8 "$1" | cut -c1-300; fail "$2"; }
record() {   # record FOLDER: the recordings of FOLDER/jobs.txt, as go2_exam_jobs.sh
  local dir=$1 name kind floor seed policy
  while read -r name kind floor seed policy <&7; do
    [ ! -f "$dir/$name/summary.json" ] || continue
    disk; aside "$dir/$name" "$dir/$name.log"; echo "== recording $name"
    if [ "$kind" = hard ]; then
      mkdir "$dir/$name"
      gpu "$dir/$name.log" "${ONE:-1800}" "$RL/go2_live_collector.py" --arm random --commands hard --model "$H24" --normalizer "$NORM" --task $TASK \
        --checkpoint "$policy" --num_envs 256 --num_steps 2000 --seed "$seed" --friction-scale "$floor" --headless --out "$dir/$name/trace.npz"
      grep -q '^\[live\] done$' "$dir/$name.log" || bad "$dir/$name.log" "the recording $name did not finish"
    else
      gpu "$dir/$name.log" "${ONE:-1800}" "$RL/go2_branch_record.py" --num_envs 256 --num_steps 2000 --cmd_resample_s 10 --headless --out "$dir/$name" --mode level --friction-scale "$floor" --seed "$seed" --checkpoint "$policy"
      grep -qs '"complete": true' "$dir/$name/result.json" || bad "$dir/$name.log" "the recording $name did not finish"
    fi
    cpu "$AN/go2_exam.py" summary --out "$dir" --name "$name" && [ -f "$dir/$name/summary.json" ] || fail "the recording $name does not count"
  done 7< "$dir/jobs.txt"
}
cells() {   # cells FOLDER: T37's start test (2 s episodes) and standard test, normal floor
  local dir=$1 name walker kind seed policy d x
  while read -r name walker kind seed policy <&7; do
    d=$dir/$name; [ ! -f "$d/cell.json" ] || continue
    aside "$d"; mkdir "$d"; echo "== $name"; x=(); [ "$kind" != start ] || x=(env.episode_length_s=2.0)
    gpu "$d/eval.log" "${ONE:-1800}" "$RL/eval_episode_stats.py" --task $TASK --checkpoint "$policy" --num_envs 32 --num_steps 10000 --seed "$seed" --std .5 --cmd_resample_s 10 --friction-scale 1.0 --headless --out_csv "$d/episodes.csv" ${x[@]+"${x[@]}"}
    cpu "$MB/go2_control.py" cell --dir "$d" && [ -f "$d/cell.json" ] || bad "$d/eval.log" "the test $name does not count"
  done 7< "$dir/cells.txt"
}
tool() { local m=$1; shift; cpu "$MB/go2_control.py" "$m" --out "$OUT" "$@"; }
common=(--ws "$WS" --start "$START" --t16-data "$T16" --start-data "$DATA" --asset "$ASSET" --pose-ref "$CAL")
train() {   # train NAME: the recipe of T37 (= T34, START's or the sister's saved optimizer), plus --lazy-start-data, --record-imagination, --penalty-source
  local x run seed w src walker wm
  [ ! -f "$OUT/trained/$1.json" ] || { echo "$1: kept"; return; }
  x=$(tool line --name "$1") || fail "$x"; read -r x run seed w src walker wm <<< "$(grep '^LINE ' <<< "$x")"; [ -n "$wm" ] || fail "$1: no line"
  aside "$OUT"/logs/offline/go2_flat/*_"$run" "$OUT/train_$1.log"; echo "== training $1 ($src)"
  gpu "$OUT/train_$1.log" "${TRAIN:-10800}" "$MB/e1_train.py" --wm-checkpoint "$wm" --penalty-weight "$w" --penalty-source "$src" --reward-contract s2 --asset-trace "$ASSET" --start-data "$DATA" --init-policy-checkpoint "$walker" \
    --init-policy-optimizer --max-iterations 300 --startup-resets "$T16/reset_states.npz" --startup-share $SHARE --lazy-start-data paper_warm "$run" go2_flat --seed "$seed" --record-imagination
  tool trained --name "$1" && [ -f "$OUT/trained/$1.json" ] || bad "$OUT/train_$1.log" "the training of $1 does not count"
}
trainings() { local x n; x=$(tool jobs --only "$1") || fail "$x"; for n in $(sed -n 's/^JOB //p' <<< "$x"); do train "$n"; done; }
case $JOB in weight|start|block|control_read) OUT=$C4;; before|sister|sisters_read) OUT=$C7;; *) OUT=$C8;; esac
mkdir -p "$OUT"; cd "$OUT" || exit 1

case $JOB in
check)
  disk
  cpu -c "import sys; sys.path[:0] = ['$MB', '$AN']; import go2_control, go2_t37_launch, go2_d8_qualify_score, go2_t29_score, go2_ladder, go2_sisters, go2_cousins, penalty_control; print('TOOLS OK')" | grep "TOOLS OK" || fail "a tool of these jobs cannot be loaded here"
  cpu -c 'import numpy, torch, tensordict, wandb, pytest, rsl_rl; from rsl_rl.algorithms import PPO; print("PACKAGES OK numpy", numpy.__version__, "torch", torch.__version__, "wandb", wandb.__version__)' | grep "PACKAGES OK" || fail "a python package is missing"
  for f in "$H24" "$NORM" "$CAL" "$ASSET" "$T16/reset_states.npz" "$DATA/start_data.json" "$W6"/w6_fits/w6a_s762{1,2,3}/stop/{wm_stop.pt,option1.json}; do [ -f "$f" ] || fail "$f is not there"; done
  OUT=$C4; mkdir -p "$C4"; tool plan4 "${common[@]}" || fail "job 4: the inputs are not the planned ones"
  cpu "$AN/go2_cousins.py" plan --ws "$WS" --out "$C8" || fail "job 8: no plan"
  cpu -c "import sys; sys.path.insert(0, '$AN'); import go2_sisters as g; from pathlib import Path; sys.path.insert(0, '$MB'); from go2_t23_launch import adam_steps; [adam_steps(w['checkpoint']) for w in g.find('$WS').values()]; print('SISTERS OK')" | grep "SISTERS OK" || fail "job 7: a sister or its saved optimizer is missing"
  T=("$AN/tests/test_go2_control.py" "$AN/tests/test_go2_exam.py" "$AN/tests/test_go2_penalty_control.py")
  cpu -m pytest -q -p no:cacheprovider "${T[@]}" || fail "a test failed";;
weight)
  tool plan4 "${common[@]}" || fail "the inputs are not the planned ones"
  train on_x
  while :; do
    X=$(tool weight) || fail "$X"; echo "$X"; N=$(sed -n 's/^TRY //p' <<< "$X"); [ -n "$N" ] || break; train "$N"
  done
  [ -f "$OUT/weight.json" ] || fail "no weight";;
start|block)
  if [ "$JOB" = start ]; then K=0; else
    [[ $ARG =~ ^[1-6]$ && $REP =~ ^[12]$ ]] || refuse "block '$ARG' '$REP'"; [ -f "$OUT/weight.json" ] || fail "the weight comes first"
    if [ "$REP" = 2 ]; then
      [ -f "$OUT/reps" ] || fail "block 1 1 comes first"; [ "$(cat "$OUT/reps")" = 2 ] || { echo "== one training seed only: the first block took 150 minutes or more"; exit 0; }
    fi
    K=${ARG}_$REP; trainings "$K"; tool same --only "$K" || fail "block $K is not as planned"
  fi
  tool cells --only "$K" || fail "no list"; cells "$OUT/tests/$K"; record "$OUT/tests/$K"
  if [ "$K" = 1_1 ] && [ ! -f "$OUT/reps" ]; then                             # the last try of every part, so a job that stopped and went on counts as one
    T0=$(( $(cat "$OUT"/train_*_m1_1.log.seconds "$OUT"/tests/1_1/*.log.seconds "$OUT"/tests/1_1/*/eval.log.seconds | paste -sd+) ))
    [ "$T0" -lt "${QUICK:-9000}" ] && echo 2 > "$OUT/reps" || echo 1 > "$OUT/reps"; echo "== first block $T0 s on the card: $(cat "$OUT/reps") training seed(s) for each model" | tee "$OUT/reps_why.txt"
  fi;;
control_read) tool read4 || fail "no reading";;
before|sister)
  tool plan7 "${common[@]}" --stops "$LADDER/stops" --w6-fits "$W6/w6_fits" || fail "the inputs are not the planned ones"
  K=0; if [ "$JOB" = sister ]; then [[ $ARG =~ ^[1-6]$ ]] || refuse "sister '$ARG' (1 to 6)"; K=$ARG; trainings "$K"; tool same --only "$K" || fail "sister $K is not as planned"; fi
  tool cells --only "$K" || fail "no list"; record "$OUT/tests/$K";;
sisters_read) tool read7 || fail "no reading";;
cousin)
  mkdir -p "$OUT/train"; cpu "$AN/go2_cousins.py" plan --ws "$WS" --out "$OUT" || fail "no plan"
  if ! cpu "$AN/go2_cousins.py" trained --out "$OUT" --name "$ARG"; then
    mapfile -t A < <(cpu "$AN/go2_cousins.py" command --out "$OUT" --name "$ARG" | sed -n 's/^arg //p'); [ ${#A[@]} -gt 10 ] || fail "no command for '$ARG'"
    aside "$OUT"/logs/offline/go2_flat/*_"${ARG//[^0-9]/}" "$OUT/train/$ARG.log"; echo "== training $ARG"
    gpu "$OUT/train/$ARG.log" "${TRAIN:-10800}" "$MB/e1_train.py" "${A[@]}"
    cpu "$AN/go2_cousins.py" trained --out "$OUT" --name "$ARG" || bad "$OUT/train/$ARG.log" "the training of $ARG does not count"
  fi;;
cousins_rec)
  mkdir -p "$OUT/recordings"; cpu "$AN/go2_cousins.py" list --out "$OUT" || fail "no list of the recordings"
  while read -r TAG SEED POLICY <&7; do
    D=$OUT/recordings/$TAG; [ ! -f "$D/summary.json" ] || continue
    disk; aside "$D" "$D.log"; echo "== recording $TAG"
    gpu "$D.log" "${ONE:-1800}" "$RL/go2_branch_record.py" --num_envs 256 --num_steps 2000 --cmd_resample_s 10 --headless --out "$D" --mode level --friction-scale 0.30 --seed "$SEED" --checkpoint "$POLICY"
    grep -qs '"complete": true' "$D/result.json" || bad "$D.log" "the recording $TAG did not finish"
    cpu "$AN/go2_cousins.py" summary --out "$OUT" --tag "$TAG" || fail "the recording $TAG does not count"
  done 7< "$OUT/recordings/jobs.txt";;
*) refuse "job '$JOB' (check | weight | start | block K R | control_read | before | sister K | sisters_read | cousin NAME | cousins_rec)";;
esac
echo "== $JOB $ARG $REP done"
