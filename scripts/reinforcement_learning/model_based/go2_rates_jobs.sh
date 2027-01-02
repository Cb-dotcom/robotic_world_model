#!/usr/bin/env bash
# START with slow commands at three rates on the main question's seeds (RULE-ramp-rates.md, analysis/go2_ramp_rates.py). Only go2_queue.sh starts these jobs: it holds the approval and all guards.
# Every part that is finished stays, so a second start goes on where the first one ended.
#   check      processor: the main question's recordings are there, the lists can be written, the tests pass
#   record V   the four recordings with the ramp at V m/s in each second (2 | 4 | 8), also from zero at a start
#   read       processor: the reading, when all 12 are there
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
UP=$WS/Uncertainty-Aware-Robotic-World-Model-Go2/upstream; RSL=$UP/rsl_rl_rwm KEPT=$WS/wt/first-day-arms/logs/p2/first_day_kept.json RAMP=$WS/wt/exam-ramp/logs/p2/exam_ramp/ramp.json P2=$UP/robotic_world_model/logs/p2 T16=$UP/robotic_world_model/logs/p2/t16_1203/prepare/data
H24=$P2/t16_horizon_1205_1533/h24/wm.pt NORM=$T16/go2_norm.npz CAL=$P2/a4_d1_cal3/probe.npz ASSET=$P2/v6w2_rest_1118/e16_s2_check.npz DATA=$T16/start_data
MAIN=$WS/wt/close-loop/logs/p2/loop L=$CODE/logs/p2/ramp_rates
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
record() {   # record FOLDER RATE: the recordings of FOLDER/jobs.txt
  local dir=$1 name kind floor seed policy
  while read -r name kind floor seed policy <&7; do
    [ ! -f "$dir/$name/summary.json" ] || continue
    disk; aside "$dir/$name" "$dir/$name.log"; echo "== recording $name, $2 m/s in each second"; mkdir "$dir/$name"
    gpu "$dir/$name.log" "${ONE:-1800}" "$RL/go2_live_collector.py" --arm random --commands hard --command-ramp "$2" --model "$H24" --normalizer "$NORM" --task Template-Isaac-Velocity-Flat-Unitree-Go2-Start-v0 \
      --checkpoint "$policy" --num_envs 256 --num_steps 2000 --seed "$seed" --friction-scale "$floor" --headless --out "$dir/$name/trace.npz"
    grep -q '^\[live\] done$' "$dir/$name.log" || { tail -n 8 "$dir/$name.log" | cut -c1-300; fail "the recording $name did not finish"; }
    cpu "$AN/go2_exam.py" summary --out "$dir" --name "$name" --whole && [ -f "$dir/$name/summary.json" ] || fail "the recording $name does not count"      # whole: the cut drops the asked command
  done 7< "$dir/jobs.txt"
}
lists() { cpu "$AN/go2_ramp_rates.py" list --main "$MAIN" --start "$START" --out "$L" || fail "the lists are not as planned"; }
mkdir -p "$L"; cd "$L" || exit 1
case $JOB in
check)
  disk; for f in "$H24" "$NORM"; do [ -f "$f" ] || fail "$f is not there"; done
  compgen -G "$L/rate_*/*/summary.json" > /dev/null || rm -f "$L"/rate_*/list.json; lists      # nothing recorded yet: another version of the code may plan again
  cpu -m pytest -q -p no:cacheprovider "$AN/tests/test_go2_ramp_rates.py" "$AN/tests/test_go2_exam.py" || fail "a test failed";;
record) [[ $ARG =~ ^[248]$ ]] || refuse "rate '$ARG'"; lists; record "$L/rate_$ARG" "$ARG";;
read) cpu "$AN/go2_ramp_rates.py" read --main "$MAIN" --out "$L" || fail "no reading";;
*) refuse "job '$JOB' (check | record 2 | record 4 | record 8 | read)";;
esac
echo "== $JOB $ARG done"
