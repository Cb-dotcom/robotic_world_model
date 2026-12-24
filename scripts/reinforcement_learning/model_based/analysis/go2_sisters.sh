#!/usr/bin/env bash
# START's sisters (orders 17.15 B, 17.16 D) in the workstation container: record the six walkers of test T20 once on x0.30 (GPU, about 80 s each,
# needs approval), then read their pull and kept in H24 (processor). The recordings are TEST ONLY, for ever (list.json, written before the first one).
#   EXPECT=<commit> setsid nohup bash <this script> record "<approval text>" > sisters.out 2>&1 < /dev/null &
#   EXPECT=<commit> bash <this script> read
# Writes $CODE/logs/p2/sisters_rec_<UTC>/ and sisters_read_<UTC>/. A second `record` takes only the walkers that are still missing.
#
# TWO PROJECT JOBS AT THE SAME TIME. T37 holds the project lock while it waits, so this script does not take that lock and does not touch T37.
# T37 does not see this job. Instead this script looks for project jobs before each recording and every TICK seconds during it. If one appears,
# our recording is killed at once. T37 first runs its checks and tests on the processor, so its training cannot have begun by then. The gap: TICK
# plus 3 seconds. Only a RESUMED T37 could use the GPU inside it. While our recording holds memory, T37 may also wait up to a minute longer.
# Exit: 0 done (record: all six are there); 1 a failure; 2 refused, nothing was recorded; 3 stopped or no time left, some walkers are missing.
set -uo pipefail
refuse() { echo "SISTERS REFUSED: $*"; echo "SISTERS EXIT 2"; exit 2; }
WS=${WS:-/workspace} PY=${PY:-/isaac-sim/python.sh} EXPECT=${EXPECT:-} MODE=${1:-} APPROVAL=${2:-}                    # WS, PY, TICK, ONE, MAX: only for tests
TICK=${TICK:-2} ONE=${ONE:-600} MAX=${MAX:-2700} NEED=100 MIN_FREE=8192
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd); cd "$CODE" || exit 1
UP=$WS/Uncertainty-Aware-Robotic-World-Model-Go2/upstream; RSL=$UP/rsl_rl_rwm P2=$UP/robotic_world_model/logs/p2 BASE=$CODE/logs/p2
TOOL=scripts/reinforcement_learning/model_based/analysis/go2_sisters.py REC=scripts/reinforcement_learning/rsl_rl/go2_branch_record.py
# every project GPU job (the list of go2_branch_record.sh); the brackets keep a search from finding itself
JOBS='[g]o2_t[0-9]*[a-z]*_launch.py|[g]o2_d8_launch.py run|[g]o2_d8_qualify_cells.py|[e]val_episode_stats.py|[g]o2_t16_horizon_pilot.py|[e]1_train.py|[r]ecord_pre_reset_transitions.py|[g]o2_stop_retrain.py'
[[ $EXPECT =~ ^[0-9a-f]{12,40}$ ]] || refuse "set EXPECT to the commit (12 or more digits)"
[[ $(git rev-parse HEAD) == "$EXPECT"* ]] && [ -z "$(git status --porcelain --untracked-files=no)" ] || refuse "$CODE is not a clean $EXPECT"
[ "$(git -C "$RSL" rev-parse --short=12 HEAD)" = 6b4eaf6ed352 ] || refuse "rsl_rl_rwm is not 6b4eaf6ed352"
[ -x "$PY" ] || refuse "no $PY"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=offline ACCEPT_EULA=Y OMNI_KIT_ACCEPT_EULA=YES PRIVACY_CONSENT=Y PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="/isaac-sim/kit/extscore/omni.client.lib:$RSL:$CODE/source/mbrl"
tool() { CUDA_VISIBLE_DEVICES="" nice -n 10 "$PY" "$TOOL" "$@" 2> "$O/tool.err" | tee "$O/tool.out" | grep -E "^(sisters:|  )"; grep -q "^sisters: OK" "$O/tool.out"; }   # python.sh makes every exit code 1
mkdir -p "$BASE"

if [ "$MODE" = read ]; then
  O=$BASE/sisters_read_$(date -u +%m%d_%H%M%S); mkdir "$O" || refuse "$O exists"
  OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} tool read --base "$BASE" --h24 "$P2/t16_horizon_1205_1533/h24/wm.pt" --norm "$P2/t16_1203/prepare/data/go2_norm.npz" --out "$O/result"
  if [ -s "$O/result/sisters.txt" ]; then cat "$O/result/sisters.txt"; echo "SISTERS EXIT 0 -> $O"; exit 0; fi
  RC=1; ! grep -q "^sisters: REFUSED" "$O/tool.out" || RC=2
  tail -5 "$O/tool.err"; echo "SISTERS EXIT $RC -> $O"; exit $RC
fi

[ "$MODE" = record ] || refuse "mode '$MODE' (record \"<approval text>\" | read)"
[[ $APPROVAL =~ [^[:space:]] && $APPROVAL != *"<"* ]] || refuse "no approval text, or a placeholder with '<'"
! grep -qE "$JOBS|go2_branch_record.py" <<< "$APPROVAL" || refuse "the approval text names a project script; write it without file names"
exec 8> "$BASE/sisters.lock"; flock -n 8 || refuse "another copy of this script runs"
free() { nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | tr -dc 0-9; }
busy() { pgrep -fa "$1" | head -1 | cut -c1-150; }
clear_gpu() { why=$(busy "$JOBS|[g]o2_branch_record.py"); [ -z "$why" ] || { why="a project job runs: $why"; return 1; }
  local f; f=$(free); [ "${f:-0}" -ge $MIN_FREE ] || { why="only ${f:-0} MiB of GPU memory free, $MIN_FREE needed"; return 1; }; }
why=""; clear_gpu || refuse "$why"
O=$BASE/sisters_rec_$(date -u +%m%d_%H%M%S); mkdir "$O" || refuse "$O exists"
echo "SISTERS start $(date -u '+%F %H:%M') UTC, code $EXPECT, GPU free $(free) MiB, out $O"; echo "approval: $APPROVAL" | tee "$O/approval.txt"
echo "T37's waiting script (left alone): $(busy '[t]37_[0-9A-Za-z_]*\.sh' || true)"
M=$(CUDA_VISIBLE_DEVICES="" "$PY" -c 'import importlib.util as u; print("mbrl=" + u.find_spec("mbrl").origin)' 2>/dev/null | sed -n 's/^mbrl=//p')
[[ $M == "$CODE"/* ]] || refuse "mbrl is '$M', not the one of $CODE"
tool list --ws "$WS" --out "$O" || { tail -3 "$O/tool.err"; refuse "no list; look at the line above"; }
echo "list.json $(sha256sum < "$O/list.json" | cut -c1-12), written before the first recording: TEST ONLY for ever"

END=$(( $(date +%s) + MAX )) FAILED="" SKIPPED="" STOP=""
trap '[ -z "${P:-}" ] || kill -KILL -$P 2>/dev/null' EXIT; trap 'exit 1' TERM INT HUP
while read -r TAG SEED POLICY <&7; do
  [ -n "$STOP" ] || clear_gpu || STOP=$why
  [ -n "$STOP" ] || [ $(( $(date +%s) + NEED )) -le $END ] || STOP="no time left for one more"
  if [ -n "$STOP" ]; then SKIPPED+=" $TAG"; continue; fi
  T0=$(date +%s) LATE=""
  CUDA_VISIBLE_DEVICES=0 setsid "$PY" "$REC" --mode level --friction-scale 0.30 --num_envs 256 --num_steps 2000 --cmd_resample_s 10 --seed "$SEED" \
    --checkpoint "$POLICY" --headless --out "$O/$TAG" > "$O/$TAG.log" 2>&1 7<&- 8>&- & P=$!
  while kill -0 $P 2>/dev/null; do
    sleep "$TICK"; J=$(busy "$JOBS")
    [ -z "$J" ] || STOP="a project job started: $J"
    [ "$(date +%s)" -lt $END ] || STOP="time limit of all"
    [ $(( $(date +%s) - T0 )) -lt "$ONE" ] || LATE=", ended after $ONE s"
    [ -z "$STOP$LATE" ] || break
  done
  if [ -n "$STOP$LATE" ]; then [[ $STOP == "a project job"* ]] || { kill -TERM -$P 2>/dev/null; sleep 3; }; kill -KILL -$P 2>/dev/null; fi
  wait $P 2>/dev/null; RC=$? P="" TOOK=$(( $(date +%s) - T0 )); [ $TOOK -lt $NEED ] || NEED=$((TOOK + 10))
  echo "$TAG: exit $RC, $TOOK s$LATE"
  # the simulator's exit code is not reliable: the finished files, checked against the list, decide
  if [ -f "$O/$TAG/result.json" ] && tool summary --out "$O" --tag "$TAG"; then continue; fi
  if [ -n "$STOP" ]; then SKIPPED+=" $TAG"; else FAILED+=" $TAG"; tail -n 12 "$O/$TAG.log" | cut -c1-300; fi
done 7< "$O/jobs.txt"
RC=0
[ -z "$SKIPPED" ] || { RC=3; echo "NOT RECORDED ($STOP):$SKIPPED"; }
[ -z "$FAILED" ] || { RC=1; echo "FAILED:$FAILED"; }
echo "SISTERS EXIT $RC $(date -u +%H:%M) UTC -> $O"; exit $RC
