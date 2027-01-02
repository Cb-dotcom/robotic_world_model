#!/usr/bin/env bash
# The jobs 2 and 5 of orders 17.51 (RULE-exam-31.md, RULE-ladder.md). Only go2_queue.sh starts them: it holds the approval and all guards (memory, time, other jobs).
# Every part that is finished stays, so a second start goes on where the first one ended.
#   check            processor: every input is there, both lists can be written
#   exam ROUND       job 2: START, T34's 18 and T37's 12 walkers, one of four rounds of 31 recordings with the hard command list
#   exam_read        processor: the reading
#   pools            processor: the pools of the arms c and n, and the real draws of their six fits, counted
#   stops            H24 and w6a's three models get stop layers from the pool of arm c, as every arm: no fall of START in it (a minute each)
#   fit SEED         the fits of c and n with one seed, with their stop layers (step_c_fits.sh)
#   start            START's 8 recordings; they stay whole
#   pair K           START practises 300 updates in each of the four arms, then the 32 recordings of these walkers. The time of the very first training
#                    fixes the number of pairs: under 20 minutes nine, else six; then the pairs 7 to 9 end at once
#   ramp_check       processor: the finished exam in wt/ladder is there, the tests pass (orders 17.79 D, RULE-start-with-ramp.md)
#   ramp             START with the command ramp, the exam's four hard recordings; they stay whole
#   ramp_read        processor: against T34's six C walkers of the exam
#   ladder_read      processor: the readings, and kept and calm tips of the ten models
# Exit: 0 done; 1 error; 2 refused.
set -uo pipefail
refuse() { echo "REFUSED: $*"; exit 2; }
fail() { echo "ERROR: $*"; exit 1; }
[ -n "${QUEUE_JOB:-}" ] || refuse "this file is started by go2_queue.sh only"
WS=${WS:-/workspace} PY=${PY:-/isaac-sim/python.sh} JOB=${1:-} ARG=${2:-} TICK=${POLL:-5}
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd); MB=$CODE/scripts/reinforcement_learning/model_based RL=$CODE/scripts/reinforcement_learning/rsl_rl AN=$CODE/scripts/reinforcement_learning/model_based/analysis
UP=$WS/Uncertainty-Aware-Robotic-World-Model-Go2/upstream; RSL=$UP/rsl_rl_rwm P2=$UP/robotic_world_model/logs/p2 T16=$UP/robotic_world_model/logs/p2/t16_1203/prepare/data
H24=$P2/t16_horizon_1205_1533/h24/wm.pt NORM=$T16/go2_norm.npz CAL=$P2/a4_d1_cal3/probe.npz ASSET=$P2/v6w2_rest_1118/e16_s2_check.npz DATA=$T16/start_data W6=$WS/wt/w6/logs/p2
EXAM=$CODE/logs/p2/exam31 L=$CODE/logs/p2/ladder OLD=$WS/wt/ladder/logs/p2/exam31 RAMP=$CODE/logs/p2/exam_ramp SHARE=0.39049834759605767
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
  local dir=$1 name kind floor seed policy ramp
  while read -r name kind floor seed policy <&7; do
    [[ $name =~ $2 ]] && [ ! -f "$dir/$name/summary.json" ] || continue
    disk; aside "$dir/$name" "$dir/$name.log"; echo "== recording $name"
    if [ "$kind" != usual ]; then
      ramp=(); [ "$kind" != ramp ] || ramp=(--command-ramp 2.0)
      mkdir "$dir/$name"
      gpu "$dir/$name.log" "${ONE:-1800}" "$RL/go2_live_collector.py" --arm random --commands hard "${ramp[@]}" --model "$H24" --normalizer "$NORM" --task Template-Isaac-Velocity-Flat-Unitree-Go2-Start-v0 \
        --checkpoint "$policy" --num_envs 256 --num_steps 2000 --seed "$seed" --friction-scale "$floor" --headless --out "$dir/$name/trace.npz"
      grep -q '^\[live\] done$' "$dir/$name.log" || { tail -n 8 "$dir/$name.log" | cut -c1-300; fail "the recording $name did not finish"; }
    else
      gpu "$dir/$name.log" "${ONE:-1800}" "$RL/go2_branch_record.py" --num_envs 256 --num_steps 2000 --cmd_resample_s 10 --headless --out "$dir/$name" --mode level --friction-scale "$floor" --seed "$seed" --checkpoint "$policy"
      grep -qs '"complete": true' "$dir/$name/result.json" || { tail -n 8 "$dir/$name.log" | cut -c1-300; fail "the recording $name did not finish"; }
    fi
    cpu "$AN/go2_exam.py" summary --out "$dir" --name "$name" $([[ $name != START_* ]] || echo --whole) && [ -f "$dir/$name/summary.json" ] || fail "the recording $name does not count"
  done 7< "$dir/jobs.txt"
}
plan() { cpu "$MB/go2_ladder.py" plan --start "$START" --fits "$L/fits" --w6-fits "$W6/w6_fits" --stops "$L/stops" --t16-data "$T16" --start-data "$DATA" --asset "$ASSET" --pose-ref "$CAL" --out "$L"; }
stop_ok() { cpu "$AN/go2_practice_h24.py" stop --stop "$1/stop" --wm "$2" --norm "$NORM" --calibration "$CAL" --sha "$(sha256sum < "$2" | cut -c1-12)" --like "$L/stops/h24/stop/option1.json"; }      # one pool and one setting for all ten
mkdir -p "$EXAM" "$L"; cd "$L" || exit 1

case $JOB in
check)
  disk; cpu "$AN/go2_exam.py" walkers --ws "$WS" --start "$START" --out "$EXAM" || fail "no list of the 31 walkers"
  for f in "$H24" "$NORM" "$CAL" "$ASSET" "$T16/reset_states.npz" "$DATA/start_data.json" "$W6"/w6_pools/family.json "$W6"/w6_fits/w6a_s762{1,2,3}/stop/{wm_stop.pt,option1.json,reload_ok}; do [ -f "$f" ] || fail "$f is not there"; done
  git -C "$UP/IsaacLab" status --porcelain --untracked-files=no | sed 's/^/IsaacLab, local change: /'
  cpu -m pytest -q -p no:cacheprovider "$AN/tests/test_go2_ladder.py" "$AN/tests/test_go2_exam.py" || fail "a test failed";;
exam)
  case $ARG in 1) S=hard_x0.30_s8301;; 2) S=hard_x1.0_s8303;; 3) S=hard_x0.30_s8302;; 4) S=hard_x1.0_s8304;; *) refuse "round '$ARG' (1 to 4)";; esac
  [ -f "$EXAM/jobs.txt" ] || fail "no list"; record "$EXAM" "_$S\$";;
ramp_check)
  disk; [ -f "$OLD/exam31.json" ] || fail "the exam is not read"; for f in "$H24" "$NORM"; do [ -f "$f" ] || fail "$f is not there"; done
  cpu -m pytest -q -p no:cacheprovider "$AN/tests/test_go2_exam.py" "$AN/tests/test_go2_live_arms.py" || fail "a test failed";;
ramp) cpu "$AN/go2_exam.py" ramp_list --start "$START" --out "$RAMP" || fail "no list"; record "$RAMP" . ;;
ramp_read) cpu "$AN/go2_exam.py" ramp_read --exam "$OLD" --out "$RAMP" || fail "no reading";;
exam_read) cpu "$AN/go2_exam.py" read31 --out "$EXAM" || fail "no reading";;
pools)
  [ -f "$L/pools/ladder.json" ] || { aside "$L/pools"; cpu "$MB/go2_ladder.py" pools --w6 "$W6/w6_pools" --out "$L/pools" || fail "no pools"; }
  for s in 7621 7622 7623; do
    [ ! -f "$L/draws_s$s.ok" ] || continue
    echo "== draws of seed $s"; O=$(env BASE="$WS" RSL="$RSL" PY="$PY" ARMS="lc ln" SEEDS="$s" OWN="$L/pools" bash "$MB/step_c_fits.sh" draws) || { echo "$O"; fail "the draws of seed $s"; }
    echo "$O"; D=$(sed -n 's/^STEP C DRAWS PASS -> \([^ ]*\).*/\1/p' <<< "$O"); for x in lc ln; do cpu "$MB/go2_ladder.py" shares --fit "$D/${x}_s$s" || fail "$x $s drew other shares"; done; touch "$L/draws_s$s.ok"
  done;;
stops)
  while read -r N WM <&6; do
    D=$L/stops/$N; [ ! -f "$D/stop/reload_ok" ] || { echo "$N: kept"; continue; }
    mkdir -p "$D"; aside "$D/stop"; echo "== stop layer $N"
    gpu "$D/stop.log" 3600 "$AN/go2_stop_retrain.py" --wm "$WM" --norm "$NORM" --segments "$L/pools/lc/segments" --calibration "$CAL" --out "$D/stop" --device cuda:0 --model-name wm_stop.pt
    stop_ok "$D" "$WM" || { tail -n 8 "$D/stop.log" | cut -c1-300; fail "$N has no usable stop layer"; }
  done 6< <(echo "h24 $H24"; for s in 7621 7622 7623; do echo "w6a_s$s $W6/w6_fits/w6a_s$s/wm.pt"; done);;
fit)
  [ -f "$L/stops/h24/stop/reload_ok" ] || fail "the stop layers of H24 and w6a come first"
  [[ " 7621 7622 7623 " == *" $ARG "* && -n $ARG ]] || refuse "fit '$ARG'"; [ -f "$L/draws_s$ARG.ok" ] || fail "the draws of seed $ARG were not checked"
  for x in lc ln; do
    D=$L/fits/${x}_s$ARG; mkdir -p "$L/fits" "$L/cut"; T=$(date -u +%m%d_%H%M%S)
    if [ ! -f "$D/stop/reload_ok" ]; then
      if [ -f "$D/wm.pt.pilot.json" ]; then [ ! -e "$D/stop" ] || mv "$D/stop" "$L/cut/stop_${x}_${ARG}_$T"; elif [ -e "$D" ]; then mv "$D" "$L/cut/${x}_${ARG}_$T"; fi
      echo "== fit $x seed $ARG"
      env BASE="$WS" RSL="$RSL" PY="$PY" STOP_LAYERS=1 STOP_POOL="$L/pools/lc/segments" ARMS="$x" SEEDS="$ARG" OWN="$L/pools" APPROVED="$(git -C "$CODE" rev-parse HEAD)" OUT="$L/fits" LOCK="$L/gpu.lock" OTHER='[n]o such job' \
        bash "$MB/step_c_fits.sh" fit
    fi
    [ -f "$D/stop/reload_ok" ] && cpu "$MB/go2_ladder.py" shares --fit "$D" && stop_ok "$D" "$D/wm.pt" || fail "the fit $x $ARG does not count"
  done;;
start) cpu "$AN/go2_exam.py" trained --run "$L" --start "$START" --pair 0 --out "$L/start" || fail "no list"; record "$L/start" . ;;
pair)
  [[ $ARG =~ ^[1-9]$ ]] || refuse "pair '$ARG' (1 to 9)"
  if [ "$ARG" != 1 ]; then [ -f "$L/pairs" ] || fail "pair 1 has not fixed the number of pairs"; [ "$ARG" -le "$(cat "$L/pairs")" ] || { echo "== six pairs only: the first training took 20 minutes or more"; exit 0; }; fi
  plan || fail "the inputs are not the planned ones"
  while read -r N RUN SEED WM <&6; do
    [ ! -f "$L/trained/$N.json" ] || { echo "$N: kept"; continue; }
    aside "$L"/logs/offline/go2_flat/*_"$RUN" "$L/train_$N.log"; echo "== training $N"; T0=$(date +%s)
    # the recipe of T34; new here: --lazy-start-data (same batches, less memory) and --record-imagination (changes nothing in the training)
    gpu "$L/train_$N.log" "${TRAIN:-10800}" "$MB/e1_train.py" --wm-checkpoint "$WM" --penalty-weight -1.0 --reward-contract s2 --asset-trace "$ASSET" --start-data "$DATA" --init-policy-checkpoint "$START" --init-policy-optimizer \
      --max-iterations 300 --startup-resets "$T16/reset_states.npz" --startup-share $SHARE --lazy-start-data paper_warm "$RUN" go2_flat --seed "$SEED" --record-imagination
    cpu "$AN/go2_practice.py" trained --out "$L" --name "$N" || { tail -n 8 "$L/train_$N.log" | cut -c1-300; fail "the training of $N does not count"; }
    [ -f "$L/pairs" ] || { T0=$(( $(date +%s) - T0 )); [ $T0 -lt "${QUICK:-1200}" ] && echo 9 > "$L/pairs" || echo 6 > "$L/pairs"; echo "== first training $T0 s: $(cat "$L/pairs") pairs"; }
  done 6< <(cpu "$MB/go2_ladder.py" jobs --out "$L" --pair "$ARG")
  cpu "$MB/go2_ladder.py" same --out "$L" --pair "$ARG" && cpu "$AN/go2_exam.py" trained --run "$L" --start "$START" --pair "$ARG" --out "$L/pair_$ARG" || fail "pair $ARG is not as planned"
  record "$L/pair_$ARG" . ;;
ladder_read)
  [ -f "$L/models.json" ] || cpu "$MB/go2_ladder.py" models --out "$L" --norm "$NORM" --new "$L/models.json" | tee "$L/models.txt"
  cpu "$AN/go2_exam.py" ladder --run "$L" && [ -f "$L/models.json" ] || fail "no reading"; cat "$L/models.txt";;
*) refuse "job '$JOB' (check | exam ROUND | exam_read | pools | stops | fit SEED | start | pair K | ladder_read | ramp_check | ramp | ramp_read)";;
esac
echo "== $JOB $ARG done"
