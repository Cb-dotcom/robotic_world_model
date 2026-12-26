#!/usr/bin/env bash
# The jobs W2 and W4 of the workstation queue (orders 17.20 E, 17.21 B and G). Only go2_queue.sh starts them: it holds the approval and all guards
# (memory, time, T37, other jobs). Every part that is finished stays, so a second start goes on where the first one ended.
#   restore          s2 on x0.30: a saved start runs again as it was recorded (go2_branch_lib.py holds the PASS rule). Anything but PASS = exit 1, and W2 does not run
#   sisters_sim      START's six sisters from their own falls, 0.5 s before, 16 runs in the simulator, then H24 and the reading (go2_sisters_own.py)
#   sisters_more     three more rounds of the sisters, 18 recordings, seeds 7381 to 7398, TEST ONLY for ever (17.22 D, row 119)
#   sisters_more_sim sisters_sim for these 18, with the restore check of the queue's own w2_restore; pooled with the first 18 later, on the laptop
#   cousin NAME      s2 + 300 updates in H24 with T20's recipe and a new seed (go2_cousins.py)
#   cousins_rec      two recordings of each cousin on x0.30, FOR TRAINING
# Exit: 0 done; 1 error; 2 refused.
set -uo pipefail
refuse() { echo "REFUSED: $*"; exit 2; }
fail() { echo "ERROR: $*"; exit 1; }
[ -n "${QUEUE_JOB:-}" ] || refuse "this file is started by go2_queue.sh only"
WS=${WS:-/workspace} PY=${PY:-/isaac-sim/python.sh} JOB=${1:-} NAME=${2:-}
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
UP=$WS/Uncertainty-Aware-Robotic-World-Model-Go2/upstream; RSL=$UP/rsl_rl_rwm RWM=$UP/robotic_world_model P2=$UP/robotic_world_model/logs/p2 BASE=$CODE/logs/p2
MB=$CODE/scripts/reinforcement_learning/model_based RL=$CODE/scripts/reinforcement_learning/rsl_rl
S2=$RWM/logs/rsl_rl/unitree_go2_flat/2026-11-15_23-53-53_start_unitree_s2/model_3999.pt
[ "$(git -C "$RSL" rev-parse --short=12 HEAD)" = 6b4eaf6ed352 ] && [ -z "$(git -C "$RSL" status --porcelain --untracked-files=no)" ] || refuse "rsl_rl_rwm is not a clean 6b4eaf6ed352"
[ -x "$PY" ] || refuse "no $PY"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=offline ACCEPT_EULA=Y OMNI_KIT_ACCEPT_EULA=YES PRIVACY_CONSENT=Y PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="/isaac-sim/kit/extscore/omni.client.lib:$RSL:$CODE/source/mbrl"
M=$(CUDA_VISIBLE_DEVICES="" "$PY" -c 'import importlib.util as u; print("mbrl=" + u.find_spec("mbrl").origin)' 2>/dev/null | sed -n 's/^mbrl=//p'); [[ $M == "$CODE"/* ]] || refuse "mbrl is '$M', not the one of $CODE"
cpu() { CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} nice -n 10 "$PY" "$@"; }
gpu() { CUDA_VISIBLE_DEVICES=0 "$PY" "$@"; }
aside() { [ ! -e "$1" ] || mv -T "$1" "$1.unfinished_$(date -u +%m%d_%H%M%S)"; }
complete() { grep -qs '"complete": true' "$1/result.json"; }               # the simulator's exit code is not reliable: this file decides
record() {   # record FOLDER arguments...
  complete "$1" && return; aside "$1"; echo "== recording $(basename "$1")"
  gpu "$RL/go2_branch_record.py" --num_envs 256 --num_steps 2000 --cmd_resample_s 10 --headless --out "$@"; complete "$1" || fail "the recording $(basename "$1") did not finish"
}
SISTERS=$BASE/w2_sisters FROM=$WS/wt/sisters2/logs/p2 COUSINS=$BASE/w4_cousins RESTORE=$BASE/w2_restore
mkdir -p "$BASE"

case $JOB in
restore)
  [[ $(sha256sum < "$S2") == bb9d12414f46* ]] || refuse "$S2 is not s2"
  mkdir -p "$RESTORE"; RECS=()
  for i in 1 2 3 4 5 6; do                                                  # as go2_restore_laptop.sh: more recordings only while there are too few falls
    record "$RESTORE/x0.30_$i" --mode repeat --max-starts 200 --friction-scale 0.30 --seed $((8220 + i)) --checkpoint "$S2"
    RECS+=("$RESTORE/x0.30_$i"); V=$(cpu "$RL/go2_branch_lib.py" verdict "${RECS[@]}") || fail "no verdict"
    echo "$i recording(s) together:"; echo "$V"; [[ $V == *": TOO FEW"* ]] || break
  done
  R=FAIL; case "$(tail -n 1 <<< "$V")" in *": FAIL"*) ;; *": TOO FEW"*) R="NOT DECIDED";; *": PASS"*) R=PASS;; esac
  echo "RESTORE RESULT: $R" | tee "$RESTORE/report.txt"; [ "$R" = PASS ] || fail "the restore check did not pass: no simulator half for the sisters";;
sisters_more)
  TOOL=$MB/analysis/go2_sisters.py O=$BASE/sisters_rec_more; export SISTERS_FIRST_ROUND=4
  [ -f "$O/jobs.txt" ] || { aside "$O"; mkdir "$O"; cpu "$TOOL" list --ws "$WS" --out "$O" && [ -f "$O/jobs.txt" ] || fail "no list of the recordings"; }
  while read -r TAG SEED POLICY <&7; do
    [ ! -f "$O/$TAG/summary.json" ] || continue
    record "$O/$TAG" --mode level --friction-scale 0.30 --seed "$SEED" --checkpoint "$POLICY"
    cpu "$TOOL" summary --out "$O" --tag "$TAG" && [ -f "$O/$TAG/summary.json" ] || fail "the recording $TAG does not count"
  done 7< "$O/jobs.txt";;
sisters_sim|sisters_more_sim)
  [ "$JOB" = sisters_sim ] || { export SISTERS_FIRST_ROUND=4; SISTERS=$BASE/w2_sisters_more FROM=$BASE RESTORE=$WS/wt/ws-queue/logs/p2/w2_restore; }
  TOOL=$MB/analysis/go2_sisters_own.py; mkdir -p "$SISTERS/sim"
  if [ ! -f "$SISTERS/pick/moments.json" ]; then
    aside "$SISTERS/pick"; echo "== choosing the starts"
    cpu "$TOOL" pick --base "$FROM" --restore "$RESTORE" --out "$SISTERS/pick" || fail "no starts"
  fi
  for f in "$SISTERS"/pick/*.npz; do
    N=$(basename "$f" .npz) O=$SISTERS/sim/$(basename "$f" .npz); complete "$O" && [ -f "$O/runs_$N.npz" ] && continue
    aside "$O"; echo "== simulator $N"; gpu "$RL/go2_same_moments_sim.py" --moments "$f" --out "$O" --headless
    complete "$O" && [ -f "$O/runs_$N.npz" ] || fail "the simulator did not finish $N"
  done
  aside "$SISTERS/score"; echo "== H24 and the reading"
  cpu "$TOOL" score --pick "$SISTERS/pick" --sim "$SISTERS/sim" --tools "$WS/approvals/signal_tests" --h24 "$P2/t16_horizon_1205_1533/h24/wm.pt" \
    --norm "$P2/t16_1203/prepare/data/go2_norm.npz" --out "$SISTERS/score"
  [ -s "$SISTERS/score/same_moments.txt" ] || fail "no reading";;
cousin)
  TOOL=$MB/analysis/go2_cousins.py; mkdir -p "$COUSINS/train"; cd "$COUSINS" || exit 1
  cpu "$TOOL" plan --ws "$WS" --out "$COUSINS" || fail "no plan"
  if ! cpu "$TOOL" trained --out "$COUSINS" --name "$NAME"; then
    mapfile -t A < <(cpu "$TOOL" command --out "$COUSINS" --name "$NAME" | sed -n 's/^arg //p'); [ ${#A[@]} -gt 10 ] || fail "no command for '$NAME'"
    for d in "$COUSINS"/logs/offline/go2_flat/*_"${NAME//[^0-9]/}"; do aside "$d"; done; aside "$COUSINS/train/$NAME.log"
    echo "== training $NAME"; gpu "$MB/e1_train.py" "${A[@]}" 2>&1 | tee "$COUSINS/train/$NAME.log"
    cpu "$TOOL" trained --out "$COUSINS" --name "$NAME" || fail "the training of $NAME does not count"
  fi;;
cousins_rec)
  TOOL=$MB/analysis/go2_cousins.py; mkdir -p "$COUSINS/recordings"
  cpu "$TOOL" list --out "$COUSINS" || fail "no list of the recordings"
  while read -r TAG SEED POLICY <&7; do
    [ ! -f "$COUSINS/recordings/$TAG/summary.json" ] || continue
    record "$COUSINS/recordings/$TAG" --mode level --friction-scale 0.30 --seed "$SEED" --checkpoint "$POLICY"
    cpu "$TOOL" summary --out "$COUSINS" --tag "$TAG" || fail "the recording $TAG does not count"
  done 7< "$COUSINS/recordings/jobs.txt";;
*) refuse "job '$JOB' (restore | sisters_sim | sisters_more | sisters_more_sim | cousin NAME | cousins_rec)";;
esac
echo "== $JOB $NAME done"
