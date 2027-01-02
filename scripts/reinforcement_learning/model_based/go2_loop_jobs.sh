#!/usr/bin/env bash
# DRAFT, not started, not approved. Close the loop (RULE-close-the-loop.md, go2_loop.py). Only go2_queue.sh starts these jobs: it holds the approval and all guards.
# Every part that is finished stays, so a second start goes on where the first one ended.
#   check         processor: every input that must be there NOW is the planned one, the tests pass. The first-day models are not looked at: they may come later
#   start         START's four recordings, hard commands, both floors
#   day K         MAIN QUESTION, pair K: START practises 300 updates in "h24" and in "first" (needs the first-day fits), then the hard recordings on both floors
#   gate          the older question: START and the three walkers that practised in e1, one hard recording each; under 20 falls of the three: exit 3 on purpose, nothing after it starts
#   main K        pair K: the same for "before" and "random";   spread K: for "spread"
#   floor X       hard commands on the normal floor: X = main | spread
#   old K | old_check | read_old NAME     the control (orders 17.88 C, RULE-refit-alone.md), from its own worktree: START practises in H24 refitted with old data only; first, h24 and START are read from the main question's folder
#   nofalls K | read_nofalls NAME        the same without the falling episodes (orders 17.98 C, RULE-no-falls-in-the-data.md), in a folder of its own: a failure in the control does not stop it
#   read Q NAME   processor: the reading of question Q (day | e1), everything that is complete
# Exit: 0 done; 1 error; 2 refused; 3 no room.
set -uo pipefail
refuse() { echo "REFUSED: $*"; exit 2; }
fail() { echo "ERROR: $*"; exit 1; }
[ -n "${QUEUE_JOB:-}" ] || refuse "this file is started by go2_queue.sh only"
WS=${WS:-/workspace} PY=${PY:-/isaac-sim/python.sh} JOB=${1:-} ARG=${2:-} X=${3:-} TICK=${POLL:-5}
if [ -z "${SECOND:-}" ] && [[ $JOB != *check ]]; then                          # one crash must not end the question for the night: an error (1) is tried once more, finished parts stay; 2 and 3 are not
  SECOND=no bash "${BASH_SOURCE[0]}" "$@"; R=$?; [ $R = 1 ] || exit $R
  echo "== FIRST TRY FAILED, once more"; SECOND=yes exec bash "${BASH_SOURCE[0]}" "$@"
fi
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd); MB=$CODE/scripts/reinforcement_learning/model_based RL=$CODE/scripts/reinforcement_learning/rsl_rl AN=$CODE/scripts/reinforcement_learning/model_based/analysis
UP=$WS/Uncertainty-Aware-Robotic-World-Model-Go2/upstream; RSL=$UP/rsl_rl_rwm KEPT=$WS/wt/first-day-arms/logs/p2/first_day_kept.json RAMP=$WS/wt/exam-ramp/logs/p2/exam_ramp/ramp.json P2=$UP/robotic_world_model/logs/p2 T16=$UP/robotic_world_model/logs/p2/t16_1203/prepare/data
H24=$P2/t16_horizon_1205_1533/h24/wm.pt NORM=$T16/go2_norm.npz CAL=$P2/a4_d1_cal3/probe.npz ASSET=$P2/v6w2_rest_1118/e16_s2_check.npz DATA=$T16/start_data
EXAM=$WS/wt/ladder/logs/p2/exam31 L=$CODE/logs/p2/loop FILES=$WS/wt/close-loop-files FIRST=$WS/wt/first-day/logs/p2/first_day/fits SHARE=0.39049834759605767 MAIN=$WS/wt/close-loop/logs/p2/loop CONTROL=$CODE/logs/p2/loop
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
tests() { local x; for x in "$@"; do tool tests --out "$L" --what "$x" --files "$FILES" --start "$START" || fail "no list of the recordings $x"; record "$L/tests/$x" .; done; }
plan() { mkdir -p "$1"; tool plan --out "$1" --question "$2" --files "$FILES" --fits "$FIRST" --start "$START" --t16-data "$T16" --start-data "$DATA" --asset "$ASSET" --pose-ref "$CAL" || fail "the inputs are not the planned ones"; }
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
  for x in ${3//,/ }; do case $x in before|h24) ;; *) tool same --out "$L" --pair "$2" --arm "$x" --main "$MAIN" || fail "pair $2 is not as planned";; esac; done
}
MODELS=${MODELS:-565e7e730099}                                                 # first 12 digits of models.json
[[ "$(sha256sum < "$FILES/models.json" 2>/dev/null)" == "$MODELS"* ]] || refuse "the packed models are not $MODELS"
[[ $JOB != *nofalls ]] || L=$CODE/logs/p2/loop_nofalls
mkdir -p "$L"; cd "$L" || exit 1
case $JOB in day|main|spread|old|nofalls) [[ $ARG =~ ^[1-3]$ ]] || refuse "pair '$ARG' (1 to 3)";; esac

case $JOB in
check)
  disk; for o in "$L" "$L/day"; do [ -d "$o/trained" ] || rm -f "$o/list.json"; done                            # nothing trained yet: another version of the code may plan again
  plan "$L" e1; for f in "$EXAM/exam31.json" "$H24" "$NORM"; do [ -f "$f" ] || fail "$f is not there"; done
  cpu -m pytest -q -p no:cacheprovider "$AN/tests/test_go2_loop.py" "$AN/tests/test_go2_exam.py" || fail "a test failed";;
start) tests start floor_start;;
day) plan "$L/day" day; train "$L/day" "$ARG" h24,first; tests "day$ARG" "floor_day$ARG";;
old_check)
  disk; [ -d "$L/trained" ] || rm -f "$L/list.json"
  O=$(tool wanted --main "$MAIN"); R=$?; echo "$O"; ! grep -q "^THE CONTROL IS NOT NEEDED" <<< "$O" || exit 3; [ $R = 0 ] || fail "reading 1 of the main question cannot be read"
  cpu -m pytest -q -p no:cacheprovider "$AN/tests/test_go2_loop.py" "$AN/tests/test_go2_exam.py" || fail "a test failed";;
old) FIRST=$CODE/logs/p2/first_day/fits_fo; plan "$L" old; train "$L" "$ARG" old; tests "old$ARG" "floor_old$ARG";;
read_old) [[ $ARG =~ ^[a-z0-9_]+$ ]] || refuse "read_old '$ARG'"; tool read_old --out "$L" --main "$MAIN" --name "$ARG" || fail "no reading";;
nofalls) FIRST=$WS/wt/first-day/logs/p2/first_day/fits_fr; plan "$L" nofalls; train "$L" "$ARG" nofalls; tests "nofalls$ARG" "floor_nofalls$ARG";;
read_nofalls) [[ $ARG =~ ^[a-z0-9_]+$ ]] || refuse "read_nofalls '$ARG'"; tool read_nofalls --out "$L" --main "$MAIN" --control "$CONTROL" --exam "$EXAM/exam31.json" --ramp "$RAMP" --name "$ARG" || fail "no reading";;
gate)
  tests gate; tool gate --out "$L"; R=$?
  [ $R != 3 ] || { echo "NO ROOM IS NOT AN ERROR: the rule stops here on purpose, no training of this question runs. Do not repair it, do not start it again"; exit 3; }
  [ $R = 0 ] || fail "the gate was not read";;
main) plan "$L" e1; train "$L" "$ARG" before,random; tests "main$ARG";;
spread) plan "$L" e1; train "$L" "$ARG" spread; tests "spread$ARG";;
floor) [[ $ARG =~ ^(main|spread)$ ]] || refuse "floor '$ARG'"; tests "floor_$ARG";;
read) [[ $X =~ ^[a-z0-9_]+$ ]] || refuse "read '$ARG' '$X'"; tool read --out "$L" --question "$ARG" --files "$FILES" --ramp "$RAMP" --exam "$EXAM/exam31.json" --kept "$KEPT" --name "$X" || fail "no reading";;
*) refuse "job '$JOB' (check | start | day K | old_check | old K | read_old NAME | nofalls K | read_nofalls NAME | gate | main K | spread K | floor X | read Q NAME)";;
esac
echo "== $JOB $ARG $X done"
