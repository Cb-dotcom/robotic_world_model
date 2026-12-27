#!/usr/bin/env bash
# Two locked walkers (orders 17.31 B6): s2 + 300 updates in H24 with the recipe of W4 and new seeds. Only go2_queue.sh starts this; it holds the approval and all guards.
#   cousin NAME      ON8241 (penalty -1.0) or OFF8242 (without). No recording exists here. The training log goes to its file only; nobody reads walking or falls from it.
# Exit: 0 done; 1 error; 2 refused.
set -uo pipefail
refuse() { echo "REFUSED: $*"; exit 2; }
fail() { echo "ERROR: $*"; exit 1; }
[ -n "${QUEUE_JOB:-}" ] || refuse "this file is started by go2_queue.sh only"
WS=${WS:-/workspace} PY=${PY:-/isaac-sim/python.sh} JOB=${1:-} NAME=${2:-}
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
UP=$WS/Uncertainty-Aware-Robotic-World-Model-Go2/upstream; RSL=$UP/rsl_rl_rwm P2=$UP/robotic_world_model/logs/p2 BASE=$CODE/logs/p2
MB=$CODE/scripts/reinforcement_learning/model_based
[ "$(git -C "$RSL" rev-parse --short=12 HEAD)" = 6b4eaf6ed352 ] && [ -z "$(git -C "$RSL" status --porcelain --untracked-files=no)" ] || refuse "rsl_rl_rwm is not a clean 6b4eaf6ed352"
[ -x "$PY" ] || refuse "no $PY"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=offline ACCEPT_EULA=Y OMNI_KIT_ACCEPT_EULA=YES PRIVACY_CONSENT=Y PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="/isaac-sim/kit/extscore/omni.client.lib:$RSL:$CODE/source/mbrl"
M=$(CUDA_VISIBLE_DEVICES="" "$PY" -c 'import importlib.util as u; print("mbrl=" + u.find_spec("mbrl").origin)' 2>/dev/null | sed -n 's/^mbrl=//p'); [[ $M == "$CODE"/* ]] || refuse "mbrl is '$M', not the one of $CODE"
cpu() { CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} nice -n 10 "$PY" "$@"; }
gpu() { CUDA_VISIBLE_DEVICES=0 "$PY" "$@"; }
aside() { [ ! -e "$1" ] || mv -T "$1" "$1.unfinished_$(date -u +%m%d_%H%M%S)"; }
COUSINS=$BASE/locked_h24
mkdir -p "$BASE"

case $JOB in
cousin)
  TOOL=$MB/analysis/go2_cousins.py; mkdir -p "$COUSINS/train"; cd "$COUSINS" || exit 1
  cpu "$TOOL" plan --ws "$WS" --out "$COUSINS" || fail "no plan"
  if ! cpu "$TOOL" trained --out "$COUSINS" --name "$NAME"; then
    mapfile -t A < <(cpu "$TOOL" command --out "$COUSINS" --name "$NAME" | sed -n 's/^arg //p'); [ ${#A[@]} -gt 10 ] || fail "no command for '$NAME'"
    for d in "$COUSINS"/logs/offline/go2_flat/*_"${NAME//[^0-9]/}"; do aside "$d"; done; aside "$COUSINS/train/$NAME.log"
    echo "== training $NAME"; gpu "$MB/e1_train.py" "${A[@]}" > "$COUSINS/train/$NAME.log" 2>&1
    cpu "$TOOL" trained --out "$COUSINS" --name "$NAME" || fail "the training of $NAME does not count"
  fi;;
*) refuse "job '$JOB' (cousin NAME)";;
esac
echo "== $JOB $NAME done"
