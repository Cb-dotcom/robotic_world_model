#!/usr/bin/env bash
# The walkers of the main question under two loads (RULE-main-walkers-under-load.md, analysis/go2_load_test.py). Only go2_queue.sh starts these jobs: it holds the approval and all guards.
# Every part that is finished stays, so a second start goes on where the first one ended.
#   check      processor: the six walkers, the recorder (wt/night/ramp-load, unchanged) and its packages are there, the list can be written, the tests pass
#   react      processor: way to the new command and kinds of falls in the main question's own recordings; printed, no vote
#   record X   the short read-back of load X (R1 | L2) and its 16 recordings
#   read       processor: the reading, when all 32 are there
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
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd); AN=$CODE/scripts/reinforcement_learning/model_based/analysis
UP=$WS/Uncertainty-Aware-Robotic-World-Model-Go2/upstream; RSL=$UP/rsl_rl_rwm REC=$WS/wt/night/ramp-load MAIN=$WS/wt/close-loop/logs/p2/loop L=$CODE/logs/p2/load_test
[ "$(git -C "$RSL" rev-parse --short=12 HEAD)" = 6b4eaf6ed352 ] && [ -z "$(git -C "$RSL" status --porcelain --untracked-files=no)" ] || refuse "rsl_rl_rwm is not a clean 6b4eaf6ed352"
[ "$(git -C "$UP/IsaacLab" rev-parse --short=12 HEAD)" = 3c6e67bb5c7a ] || refuse "IsaacLab is not 3c6e67bb5c7a"
START=""; for f in {"$WS/wt/t16h","$UP/robotic_world_model"}/logs/offline/go2_flat/2026-12-05_21-09-17_5011/policy_4298.pt; do [ -n "$START" ] || [ ! -f "$f" ] || START=$f; done
[ -n "$START" ] || refuse "START's file is not there"
[[ $(git -C "$REC" rev-parse HEAD) == 92ed2211526b* ]] && [ -z "$(git -C "$REC" status --porcelain --untracked-files=no)" ] || refuse "the recorder is not a clean 92ed2211526b"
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
record() {   # record FILTER: the recordings of jobs.txt whose name fits
  local name kg left seed robots steps slow policy ramp
  while read -r name kg left seed robots steps slow policy <&7; do
    [[ $name =~ $1 ]] && [ ! -f "$L/$name/summary.json" ] || continue
    disk; aside "$L/$name" "$L/$name.log"; echo "== recording $name"; ramp=(); [ "$slow" = 0 ] || ramp=(--command-ramp 2 --ramp-from-start)
    PYTHONPATH="/isaac-sim/kit/extscore/omni.client.lib:$RSL:$REC/source/mbrl" gpu "$L/$name.log" "${ONE:-1800}" "$REC/scripts/reinforcement_learning/rsl_rl/go2_branch_record.py" --mode level --side-load-kg "$kg" --side-load-offset-m "$left" \
      --num_envs "$robots" --num_steps "$steps" --cmd_resample_s 4 ${ramp[@]+"${ramp[@]}"} --seed "$seed" --checkpoint "$policy" --headless --out "$L/$name"
    grep -qs '"complete": true' "$L/$name/result.json" || { tail -n 8 "$L/$name.log" | cut -c1-300; fail "the recording $name did not finish"; }
    cpu "$AN/go2_load_test.py" summary --out "$L" --name "$name" && [ -f "$L/$name/summary.json" ] || fail "the recording $name does not count"
  done 7< "$L/jobs.txt"
}
lists() { cpu "$AN/go2_load_test.py" list --main "$MAIN" --start "$START" --out "$L" || fail "the walkers are not the planned ones"; }
mkdir -p "$L"; cd "$L" || exit 1
case $JOB in
check)
  disk; compgen -G "$L/*/summary.json" > /dev/null || rm -f "$L/list.json"; lists      # nothing recorded yet: another version of the code may plan again
  cpu -m pytest -q -p no:cacheprovider "$AN/tests/test_go2_load_test.py" "$AN/tests/test_go2_exam.py" || fail "a test failed";;
react) cpu "$AN/go2_load_test.py" react --main "$MAIN" --out "$L" || fail "no reading of the main question's recordings";;
record) [[ $ARG =~ ^(R1|L2)$ ]] || refuse "load '$ARG'"; lists; record "^readback_$ARG\$"; record "_${ARG}_s";;
read) cpu "$AN/go2_load_test.py" read --out "$L" || fail "no reading";;
*) refuse "job '$JOB' (check | react | record R1 | record L2 | read)";;
esac
echo "== $JOB $ARG done"
