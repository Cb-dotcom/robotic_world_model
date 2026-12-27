#!/usr/bin/env bash
# The jobs of W6 (RULE-w6-carry-over.md, orders 17.25 B). Only go2_queue.sh starts them: it holds the approval and all guards (memory, time, T37, other jobs).
# Every part that is finished stays, so a second start goes on where the first one ended.
#   start_rec      START six times on x0.30, seeds 8231 to 8236, FOR TRAINING
#   pools          the pools of w6a and w6b, then the real draws of all six fits, counted (processor)
#   fit ARM SEED   one fit with its stop calibration (step_c_fits.sh)
#   read           kept on START's sisters, all 36 recordings (processor)
# Exit: 0 done; 1 error; 2 refused.
set -uo pipefail
refuse() { echo "REFUSED: $*"; exit 2; }
fail() { echo "ERROR: $*"; exit 1; }
[ -n "${QUEUE_JOB:-}" ] || refuse "this file is started by go2_queue.sh only"
WS=${WS:-/workspace} PY=${PY:-/isaac-sim/python.sh}
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd); MB=$CODE/scripts/reinforcement_learning/model_based OUT=$CODE/logs/p2 TOOL=$CODE/scripts/reinforcement_learning/model_based/go2_w6.py
UP=$WS/Uncertainty-Aware-Robotic-World-Model-Go2/upstream; RSL=$UP/rsl_rl_rwm P2=$UP/robotic_world_model/logs/p2
START=logs/offline/go2_flat/2026-12-05_21-09-17_5011/policy_4298.pt COUSINS=$WS/wt/ws-queue/logs/p2/w4_cousins/recordings MORE=$WS/wt/ws-queue-more/logs/p2/sisters_rec_more
REC=$OUT/w6_start POOLS=$OUT/w6_pools FITS=$OUT/w6_fits M=(--h24 "$P2/t16_horizon_1205_1533/h24/wm.pt" --norm "$P2/t16_1203/prepare/data/go2_norm.npz") SEEDS="7621 7622 7623"
[ "$(git -C "$RSL" rev-parse --short=12 HEAD)" = 6b4eaf6ed352 ] && [ -z "$(git -C "$RSL" status --porcelain --untracked-files=no)" ] || refuse "rsl_rl_rwm is not a clean 6b4eaf6ed352"
[ -x "$PY" ] || refuse "no $PY"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=offline ACCEPT_EULA=Y OMNI_KIT_ACCEPT_EULA=YES PRIVACY_CONSENT=Y PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="/isaac-sim/kit/extscore/omni.client.lib:$RSL:$CODE/source/mbrl"
W=$(CUDA_VISIBLE_DEVICES="" "$PY" -c 'import importlib.util as u; print("mbrl=" + u.find_spec("mbrl").origin)' 2>/dev/null | sed -n 's/^mbrl=//p'); [[ $W == "$CODE"/* ]] || refuse "mbrl is '$W', not the one of $CODE"
cpu() { CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} nice -n 10 "$PY" "$@"; }
aside() { [ ! -e "$1" ] || mv -T "$1" "$1.unfinished_$(date -u +%m%d_%H%M%S)"; }
complete() { grep -qs '"complete": true' "$1/result.json"; }               # the simulator's exit code is not reliable: this file decides
lists() { local f; for f in "$WS"/wt/sisters2/logs/p2/sisters_rec_*/list.json; do [ ! -f "$f" ] || echo "$f"; done; }
t37_waits() { local f; for f in $(find "$WS"/wt/t37/logs/p2/t37_replication_*/queue.log -mmin -6 2>/dev/null); do ! tail -n 1 "$f" | grep -q 'waiting for .*GPU' || return 0; done; return 1; }   # it writes every 5 minutes while it waits
t37_first() { while t37_waits; do echo "== T37 waits for memory and goes first"; sleep "${WAIT37:-60}"; done; }
mkdir -p "$OUT"

case ${1:-} in
start_rec)
  POLICY=""; for f in "$WS/wt/t16h/$START" "$UP/robotic_world_model/$START"; do [ -n "$POLICY" ] || [ ! -f "$f" ] || POLICY=$f; done
  [ -n "$POLICY" ] || refuse "START's file is not there ($START)"
  cpu "$TOOL" list --policy "$POLICY" --out "$REC" || fail "no list of the recordings"
  while read -r TAG SEED POLICY <&7; do
    ! complete "$REC/$TAG" || continue
    t37_first; aside "$REC/$TAG"; echo "== recording $TAG"
    CUDA_VISIBLE_DEVICES=0 "$PY" "$CODE/scripts/reinforcement_learning/rsl_rl/go2_branch_record.py" --num_envs 256 --num_steps 2000 --cmd_resample_s 10 --headless \
      --out "$REC/$TAG" --mode level --friction-scale 0.30 --seed "$SEED" --checkpoint "$POLICY"
    complete "$REC/$TAG" || fail "the recording $TAG did not finish"
  done 7< "$REC/jobs.txt";;
pools)
  if [ ! -f "$POOLS/family.json" ]; then
    aside "$POOLS"; mapfile -t L < <(lists); [ ${#L[@]} -gt 0 ] || fail "no list of the sisters"
    echo "== making the pools"; cpu "$TOOL" make --start "$REC" --cousins "$COUSINS" --sisters "${L[@]}" --old "$P2/t23_restored_1209_1136/prepare/r1/data" --out "$POOLS" || fail "no pools"
  fi
  for s in $SEEDS; do
    ! grep -qs '"ok": true' "$POOLS/draws_s$s/shares.json" || continue
    aside "$POOLS/draws_s$s"; echo "== draws of seed $s"; cpu "$TOOL" draws --family "$POOLS" --seed "$s" "${M[@]}" --arms "w6a w6b" --out "$POOLS/draws_s$s" || fail "the draws of seed $s are not as planned"
  done;;
fit)
  ARM=${2:-} SEED=${3:-}; [[ " w6a w6b " == *" $ARM "* && " $SEEDS " == *" $SEED "* && -n "$ARM$SEED" ]] || refuse "fit '$ARM' '$SEED'"
  grep -qs '"ok": true' "$POOLS/draws_s$SEED/shares.json" || fail "the draws of seed $SEED were not checked"
  D=$FITS/${ARM}_s$SEED; mkdir -p "$FITS"; [ ! -f "$D/stop/reload_ok" ] || { echo "== $ARM $SEED was done"; exit 0; }
  if [ -f "$D/wm.pt.pilot.json" ]; then [ ! -e "$D/stop" ] || mv "$D/stop" "$OUT/w6_cut_stop_${ARM}_${SEED}_$(date -u +%m%d_%H%M%S)"; elif [ -e "$D" ]; then mv "$D" "$OUT/w6_cut_${ARM}_${SEED}_$(date -u +%m%d_%H%M%S)"; fi
  t37_first; echo "== fit $ARM seed $SEED"          # the queue is the guard against other jobs; the old lock belongs to T37's queue
  env BASE="$WS" RSL="$RSL" PY="$PY" STOP_LAYERS=1 ARMS="$ARM" SEEDS="$SEED" OWN="$POOLS" APPROVED="$(git -C "$CODE" rev-parse HEAD)" OUT="$FITS" LOCK="$OUT/w6_gpu.lock" OTHER='[n]o such job' \
    bash "$MB/step_c_fits.sh" fit
  [ -f "$D/stop/reload_ok" ] || fail "the fit $ARM $SEED did not finish"
  sha256sum "$D/stop/wm_stop.pt";;
read)
  [ ! -f "$OUT/w6_read/w6.txt" ] || { cat "$OUT/w6_read/w6.txt"; exit 0; }
  aside "$OUT/w6_read"; mapfile -t L < <(lists); echo "== reading on the sisters"
  cpu "$TOOL" read --fits "$FITS" --family "$POOLS" --sisters "${L[@]%/list.json}" "$MORE" "${M[@]}" --out "$OUT/w6_read" || fail "no reading";;
*) refuse "job '${1:-}' (start_rec | pools | fit ARM SEED | read)";;
esac
echo "== $* done"
