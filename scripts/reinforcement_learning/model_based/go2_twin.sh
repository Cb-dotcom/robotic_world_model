#!/usr/bin/env bash
# A twin of H24 (orders 17.19 C, RULE-twins.md): H24's recipe of 2 to 5 December again from zero, with a new seed. Nothing is tuned.
#   1 fit      2,000 updates from zero, 8 steps         options: provenance "args" inside H24's own file (= go2_t16_launch.py, commit 7ef4bf0)
#   2 retrain  the stop layers                          go2_stop_retrain.py, unchanged; the only place without a seed of its own
#   3 h24      300 updates, 24 steps, stop part frozen  options: provenance "t16_horizon_pilot" inside H24's file (= t16_horizon_pilot_1205.sh)
# Then, on the processor: the recipe check against H24's record, and H24's own check of 5 December where its recordings exist.
#   workstation, twin A, seed 8101:  EXPECT=<commit> setsid nohup bash go2_twin.sh workstation "<approval text>" [folder to go on with] > twin.out 2>&1 < /dev/null &
#   laptop, twin B, seed 8102:       only through night6_twin.sh (hours, memory, lock, commit); it sets END and OUT
#   workstation, twin B, seed 8102 (17.25 B):  a line of go2_queue.sh with the argument 'queue'. The queue holds the approval and the guards while a step runs,
#   so a step is a plain child here (the queue ends its whole process group). A second start goes on in the same folder.
# First 20 updates of step 1 and of step 3 are measured (thrown away); it prints the expected end and refuses if that is after END.
# Weights, optimizer and random states are saved every 250 updates. The same folder goes on from the last save.
# Guards of the workstation (17.19 B): T37's folder shows 12 of 12 trainings; 8 GB free before each start; our job ends itself if less than 3 GB is free,
# if a T37 training appears, or if another project job of ours appears. T37 is never touched: not its lock, its script or its files. T37's tests may run.
# Exit: 0 done; 1 error; 2 refused, nothing trained in this start; 3 stopped by a limit, the saved updates are kept.
set -uo pipefail
MACHINE=${1:-} APPROVAL=${2:-} OUT=${3:-${OUT:-}} EXPECT=${EXPECT:-}
bye() { echo "TWIN EXIT $1 $(date '+%F %H:%M %Z')${OUT:+ -> $OUT}"; exit "$1"; }
refuse() { echo "TWIN REFUSED: $*"; bye 2; }
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd); cd "$CODE" || exit 1
QUEUED="" SEED=8101
if [ "$MACHINE" = queue ]; then
  [ -n "${QUEUE_JOB:-}" ] || refuse "'queue' is for go2_queue.sh only"
  QUEUED=1 MACHINE=workstation SEED=8102 APPROVAL="in approved.txt of the queue, line $QUEUE_JOB"; OUT=$(compgen -G "$CODE/logs/p2/twin_8102_*" | head -n 1)
fi
MB=scripts/reinforcement_learning/model_based AN=$MB/analysis
case $MACHINE in
  workstation) WS=${WS:-/workspace} PY=${PY:-/isaac-sim/python.sh} MIN_FREE=8192 TICK=${TICK:-5}
    UP=$WS/Uncertainty-Aware-Robotic-World-Model-Go2/upstream; RSL=$UP/rsl_rl_rwm P2=$UP/robotic_world_model/logs/p2; DATA=$P2/t16_1203/prepare/data BASE=$CODE/logs/p2 COOL=0
    END=$(( $(date +%s) + ${MAX:-57600} ));;                                                # 16 hours, only against a job that never ends
  laptop) SEED=8102 ROOT=${ROOT:-/mnt/UbuntuData/go2_sprint} PY=${PY:-$HOME/miniforge3/envs/env_isaaclab_src/bin/python} MIN_FREE=6144 TICK=${TICK:-10}
    RSL=${RSL:-$HOME/Desktop/Robotics_Masters_UniGe/Sem2/CoGaR/Uncertainty-Aware-Robotic-World-Model-Go2/upstream/rsl_rl_rwm}
    P2=$ROOT/from_workstation/Uncertainty-Aware-Robotic-World-Model-Go2/upstream/robotic_world_model/logs/p2 DATA=$ROOT/mirror_pools/a BASE=$ROOT COOL=${COOL:-300}
    AC=${AC:-$(ls -d /sys/class/power_supply/A* | head -1)/online}
    [ -n "${END:-}" ] && [ -n "$OUT" ] || refuse "on the laptop start night6_twin.sh, it holds the hours and the lock";;
  *) refuse "machine '$MACHINE' (workstation | laptop)";;
esac
H24=$P2/t16_horizon_1205_1533/h24/wm.pt NORM=$P2/t16_1203/prepare/data/go2_norm.npz CAL=$P2/a4_d1_cal3/probe.npz PROBE=$P2/a4_d1_probe3/probe.npz
ROUND0=$P2/go2_round0_1118/round0_s2_seed101.npz HELD=$P2/a4_d6b_1123/data/r0/withheld.json
JOBS='go2_t[0-9]*[a-z]*_launch.py|go2_d8_launch.py|go2_d8_qualify_cells.py|eval_episode_stats.py|go2_t16_horizon_pilot.py|e1_train.py|record_pre_reset_transitions.py|go2_stop_retrain.py|go2_branch_record.py|fit_reset_per_head.py|go2_sisters.sh'
[[ $APPROVAL =~ [^[:space:]] && $APPROVAL != *"<"* ]] || refuse "no approval text, or a placeholder with '<'"
! grep -qE "$JOBS" <<< "$APPROVAL" || refuse "the approval text names a project script; write it without file names"
[[ $EXPECT =~ ^[0-9a-f]{12,40}$ ]] || refuse "set EXPECT to the commit (12 or more digits)"
[[ $(git rev-parse HEAD) == "$EXPECT"* ]] && [ -z "$(git status --porcelain --untracked-files=no)" ] || refuse "$CODE is not a clean $EXPECT"
[ "$(git -C "$RSL" rev-parse --short=12 HEAD)" = 6b4eaf6ed352 ] && [ -z "$(git -C "$RSL" status --porcelain --untracked-files=no)" ] || refuse "rsl_rl_rwm is not a clean 6b4eaf6ed352"
[ -x "$PY" ] || refuse "no $PY"
[ -z "$OUT" ] || [ "$MACHINE" = laptop ] || [ -f "$OUT/seed_$SEED" ] || refuse "$OUT is not a folder of this twin"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=offline PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH="/isaac-sim/kit/extscore/omni.client.lib:$RSL"
if [ "$MACHINE" = workstation ]; then mkdir -p "$BASE"; exec 8> "$BASE/twin.lock"; flock -n 8 || refuse "another copy of this script runs"; fi

gpu() { nvidia-smi --id=0 --query-gpu="$1" --format=csv,noheader,nounits 2>/dev/null | tr -dc 0-9; }
P=""
jobs_() {   # T37TRAIN: a training of T37. OTHER: any other project job that is not ours; T37's tests are neither
  local p c own=" $([ -z "$P" ] || pgrep -g "$P" | tr '\n' ' ') "; T37TRAIN="" OTHER=""
  for p in $(pgrep -f "$JOBS"); do
    c=$(tr '\0' ' ' 2>/dev/null < "/proc/$p/cmdline") || continue
    [[ $own != *" $p "* && ( $c == *python* || $c == *go2_sisters.sh* ) && $c != *pytest* ]] || continue
    if [[ "$(readlink "/proc/$p/cwd")/" == "${WS:-/none}"/wt/t37/* || $c == *t37_replication* ]]; then [[ $c != *e1_train.py* ]] || T37TRAIN=${c:0:120}; else OTHER=${c:0:120}; fi
  done
}
t37_done() { local d; for d in "$WS"/wt/t37/logs/p2/t37_replication_*/; do [ "$(ls "$d"train/*.json 2>/dev/null | wc -l)" != 12 ] || return 0; done; return 1; }
t37_waits() { local f; for f in $(find "$WS"/wt/t37/logs/p2/t37_replication_*/queue.log -mmin -6 2>/dev/null); do ! tail -n 1 "$f" | grep -q 'waiting for .*GPU' || return 0; done; return 1; }   # it writes every 5 minutes while it waits
hot=0
trouble() {   # why the running step must end, or nothing
  WHY=""; [ "$(date +%s)" -lt "$END" ] || WHY="end time"
  if [ "$MACHINE" = laptop ]; then
    local t; t=$(gpu temperature.gpu); if [ "${t:-0}" -gt 87 ]; then hot=$((hot + 1)); else hot=0; fi
    [ $hot -lt 3 ] || WHY="GPU above 87 C"
    [ "$(cat "$AC")" = 1 ] || WHY="charger unplugged"
  else
    local f; f=$(gpu memory.free); [ "${f:-0}" -ge 3072 ] || WHY="only ${f:-0} MiB of GPU memory free, 3072 needed"
    jobs_; [ -z "$OTHER" ] || WHY="another project job runs: $OTHER"; [ -z "$T37TRAIN" ] || WHY="T37 trains: $T37TRAIN"
  fi
}
TRAINED=""
stopped() { echo "TWIN STOPPED: $*. The saved updates are kept; start again with the same folder"; bye 3; }
halt() { [ -n "$TRAINED" ] || refuse "$*"; stopped "$*"; }
ready() {   # before every start: refuse at once for T37 or the end time, wait for memory and for another job of ours
  local i f r
  while [ -n "$QUEUED" ] && t37_waits; do echo "$(date +%H:%M) T37 waits for memory and goes first"; sleep "${WAIT:-60}"; done
  for ((i = 0; ; i++)); do
    trouble; [[ $WHY != "end time" && $WHY != charger* && $WHY != "T37 trains"* ]] || halt "$WHY"
    [ "$MACHINE" = laptop ] || t37_done || halt "T37's folder does not show 12 of 12 trainings"
    f=$(gpu memory.free) r=${MEM:-$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)}; jobs_; WHY=""
    [ "${f:-0}" -ge $MIN_FREE ] || WHY="only ${f:-0} MiB of GPU memory free, $MIN_FREE needed"
    [ "$MACHINE" != laptop ] || [ "$r" -ge 6144 ] || WHY="only $r MiB of normal memory available, 6144 needed"
    [ -z "$OTHER" ] || WHY="another project job runs: $OTHER"
    [ -n "$WHY" ] || return 0
    [ $i -lt "${TRIES:-180}" ] || halt "after $i waits: $WHY"
    [ $((i % 15)) != 0 ] || echo "$(date +%H:%M) waiting: $WHY"
    sleep "${WAIT:-60}"
  done
}
step() {   # step LOG command...: one GPU process under the guards
  local log=$1; shift; ready; hot=0
  if [ -n "$QUEUED" ]; then CUDA_VISIBLE_DEVICES=0 "$@" >> "$log" 2>&1 8>&- 9>&- && return; tail -n 8 "$log" | cut -c1-300; return 1; fi
  CUDA_VISIBLE_DEVICES=0 setsid "$@" >> "$log" 2>&1 8>&- 9>&- & P=$!
  while kill -0 $P 2>/dev/null; do
    sleep "$TICK"; kill -0 $P 2>/dev/null || break
    trouble; [ -z "$WHY" ] || break
  done
  if [ -n "$WHY" ]; then local why=$WHY; kill -TERM -$P 2>/dev/null; sleep 2; kill -KILL -$P 2>/dev/null; wait $P 2>/dev/null; P=""; grep -h 'state saved' "$log" | tail -1; stopped "$why"; fi
  wait $P; local rc=$?; P=""; [ $rc = 0 ] || { tail -n 8 "$log" | cut -c1-300; return 1; }
}
fail() { echo "TWIN ERROR: $*"; bye 1; }
aside() { [ ! -e "$1" ] || mv "$1" "$1.unfinished_$(date +%m%d_%H%M%S)"; }      # our own half-written output of an earlier start
tool() { CUDA_VISIBLE_DEVICES="" nice -n 10 "$PY" "$AN/go2_twins.py" "$@"; }
fit() {   # fit OUTPUT ITERATIONS SAVE LOG [resume]
  "${RUN[@]}" "$PY" $MB/refit/fit_reset_per_head.py --config go2_flat --data "$DATA/segments" --output "$1" --norm_stats "$NORM" --seed $SEED --iterations "$2" \
    --num_mini_batches 20 --mini_batch_size 2048 --lr 1e-3 --weight_decay 0 --max_grad_norm 1 --termination_loss_weight 1 --termination_pos_weight 1 \
    --lazy_windows --save_interval "$3" --log_interval "$4" --skip_short_segments --startup_segments "$DATA/startup.json" --device cuda:0 --backward_per_head "${@:5}"
}
pilot() {   # pilot INIT OUTPUT ITERATIONS [resume]
  "${RUN[@]}" "$PY" $MB/go2_t16_horizon_pilot.py --data "$DATA/segments" --startup-segments "$DATA/startup.json" --norm "$NORM" --init "$1" --output "$2" --iterations "$3" \
    --forecast 24 --eligible-forecast 24 --startup-forecast 8 --num-mini-batches 20 --mini-batch-size 2048 --lr 1e-4 --max-grad-norm 1 --seed $SEED --device cuda:0 --backward-per-head "${@:4}"
}
peak() { grep -hoE 'peak GPU memory [0-9]+ MiB|peak_reserved_mb=[0-9]+' "$1" | tail -1; }

if [ "$MACHINE" = workstation ]; then jobs_; [ -z "$T37TRAIN" ] || refuse "T37 trains: $T37TRAIN"; t37_done || refuse "T37's folder does not show 12 of 12 trainings"; fi
R0=(); if [ "$MACHINE" = workstation ] || [ -f "$ROUND0" ]; then R0=(--round0 "$ROUND0" --withheld "$HELD" --manifest "$P2/t16_1203/launch_manifest.json"); fi
for f in "$H24" "$NORM" "$CAL" "$PROBE" "$DATA/startup.json" "$DATA/segments/manifest.csv" ${R0[@]:+"$ROUND0" "$HELD" "$P2/t16_1203/launch_manifest.json"}; do [ -f "$f" ] || refuse "missing $f"; done
IN=$(tool inputs --h24 "$H24" --data "$DATA" --norm "$NORM" --cal "$CAL" --probe "$PROBE" ${R0[@]:+"${R0[@]}"} 2>&1) && [[ $IN == *"inputs OK"* ]] || refuse "inputs: $(tail -n 1 <<< "$IN")"
[ -n "$OUT" ] || { OUT=$BASE/twin_${SEED}_$(date +%m%d_%H%M%S); [ ! -e "$OUT" ] || refuse "$OUT exists"; }
mkdir -p "$OUT/fit" "$OUT/retrain" "$OUT/h24"; touch "$OUT/seed_$SEED"
[ "$MACHINE" = laptop ] || exec > >(tee -a "$OUT/report.txt") 2>&1
trap '[ -z "$P" ] || kill -KILL -$P 2>/dev/null' EXIT; trap 'exit 1' TERM INT HUP
echo "TWIN $SEED on the $MACHINE, start $(date '+%F %H:%M %Z'), code ${EXPECT:0:12}, GPU free $(gpu memory.free) MiB, latest end $(date -d @$END '+%F %H:%M'), out $OUT"
echo "approval: $APPROVAL"; grep 'inputs OK' <<< "$IN"

if [ ! -f "$OUT/h24/done" ]; then
  T=$OUT/timing_$(date +%m%d_%H%M%S); mkdir "$T" || fail "$T exists"
  echo "$(date +%H:%M) measuring 20 updates of step 1 and of step 3"
  RUN=(step "$T/fit.log"); [ -f "$OUT/fit/done" ] && n=1 || n=20
  fit "$T/fit/wm.pt" $n $n $n || fail "timing of step 1 ($T/fit.log)"
  RUN=(step "$T/h24.log"); pilot "$H24" "$T/h24/wm.pt" 20 || fail "timing of step 3 ($T/h24.log)"
  rm -f "$T/fit/wm.pt" "$T/h24/wm.pt"
  echo "memory: step 1 $(peak "$T/fit.log"), step 3 $(peak "$T/h24.log")"
  L=$(tool left --out "$OUT" --timing "$T" 2>&1); S=$(sed -n 's/^LEFT //p' <<< "$L"); [ -n "$S" ] || fail "no time estimate: $(tail -n 1 <<< "$L")"
  grep 'per update' <<< "$L"; echo "EXPECTED END $(date -d "+$S sec" '+%F %H:%M') ($((S / 60)) minutes)"
  [ $(( $(date +%s) + S )) -le "$END" ] || refuse "it cannot end before $(date -d @$END '+%F %H:%M')"
fi
TRAINED=1
if [ ! -f "$OUT/fit/done" ]; then
  echo "$(date +%H:%M) step 1: 2,000 updates from zero"
  RUN=(step "$OUT/fit/fit.log"); fit "$OUT/fit/wm.pt" 2000 250 50 --resume_state "$OUT/fit/state.pt" && grep -q '^\[b3\] marked' "$OUT/fit/fit.log" || fail "step 1 ($OUT/fit/fit.log)"
  touch "$OUT/fit/done"; echo "$(date +%H:%M) step 1 done; $(peak "$OUT/fit/fit.log")"
fi
if [ ! -f "$OUT/retrain/done" ]; then
  aside "$OUT/retrain/run"
  step "$OUT/retrain/retrain.log" "$PY" $AN/go2_stop_retrain.py --wm "$OUT/fit/wm.pt" --norm "$NORM" --segments "$DATA/segments" --calibration "$CAL" --out "$OUT/retrain/run" --device cuda:0 --model-name stop.pt \
    && [ -f "$OUT/retrain/run/stop.pt" ] && [ -f "$OUT/retrain/run/option1.json" ] || fail "step 2 ($OUT/retrain/retrain.log)"
  touch "$OUT/retrain/done"; echo "$(date +%H:%M) step 2 done; $(grep 'chosen w' "$OUT/retrain/retrain.log" | tail -1)"
fi
if [ ! -f "$OUT/h24/done" ]; then
  aside "$OUT/h24/wm.pt"; sleep "$COOL"
  echo "$(date +%H:%M) step 3: 300 updates with 24 steps"
  RUN=(step "$OUT/h24/fit.log"); pilot "$OUT/retrain/run/stop.pt" "$OUT/h24/wm.pt" 300 --resume-state "$OUT/h24/state.pt" && [ -f "$OUT/h24/wm.pt.pilot.json" ] || fail "step 3 ($OUT/h24/fit.log)"
  touch "$OUT/h24/done"; echo "$(date +%H:%M) step 3 done; $(peak "$OUT/h24/fit.log")"
fi
C=$(tool recipe --h24 "$H24" --twin "$OUT/h24/wm.pt" --seed $SEED 2>&1); tail -n 1 <<< "$C"; [[ $C == *"recipe OK"* ]] || fail "the recipe check"
if [ ${#R0[@]} = 0 ]; then echo "H24's check of 5 December: NOT RUN, its round 0 recordings are not on this machine. The twin does not count yet"; bye 0; fi
if [ ! -f "$OUT/qualify/d2_qualify.json" ]; then
  aside "$OUT/qualify"
  CUDA_VISIBLE_DEVICES="" nice -n 10 "$PY" $AN/go2_d2_qualify.py --wm "$OUT/h24/wm.pt" --norm "$NORM" --round0 "$ROUND0" --r0-withheld "$HELD" --probe "$PROBE" --out "$OUT/qualify" > "$OUT/qualify.log" 2>&1
  [ -f "$OUT/qualify/d2_qualify.txt" ] || { tail -n 5 "$OUT/qualify.log"; fail "H24's check of 5 December ($OUT/qualify.log)"; }
fi
cat "$OUT/qualify/d2_qualify.txt"; bye 0
