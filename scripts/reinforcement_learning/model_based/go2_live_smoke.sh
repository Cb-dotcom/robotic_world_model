#!/usr/bin/env bash
# E4 smoke: one development recording, the plan, four arms, the match table, the existing preparation. GPU, approval first.
#   POLICY=... MODEL=... NORM=... PY=... bash scripts/reinforcement_learning/model_based/go2_live_smoke.sh NEW_OUT
# Run from the robotic_world_model root. PY = /isaac-sim/python.sh in the container. PYTHONPATH as for the recorder.
# Seeds 9900 / 9901 are for this smoke only; its recordings never enter a scored test. It stops itself after 600 s of recording.
# MUST BE SEEN
#   five times "[live] done"; "PLAN ... quota Q"; random, motion and unsure each with Q changes and shortfall 0; none with 0;
#   smallest time since the last change >= 1.00 s (the first change after a start); "live value against the recording" <= 1e-3 for
#   motion and unsure; "MATCH TABLE: EQUAL"; "PREPARATION ACCEPTS"; "E4 SMOKE EXIT 0".
#   "NOT EQUAL" only because of an age, since or commands gap = the tool works, but the design does not match the arms on this
#   policy: stop and report. Any other problem line is a fault of the tool.
set -uo pipefail
OUT=${1:?new output folder}; : "${POLICY:?}" "${MODEL:?}" "${NORM:?}"
PY=${PY:-/isaac-sim/python.sh} FRICTION=${FRICTION:-1.0} N=256 T=2000 LEFT=600
RL=scripts/reinforcement_learning; TOOL=$RL/model_based/analysis/go2_live_arms.py
end() { echo "E4 SMOKE EXIT $1"; exit "$1"; }
[ -e "$OUT" ] && { echo "$OUT exists"; end 2; }
for f in "$POLICY" "$MODEL" "$NORM" "$TOOL"; do [ -s "$f" ] || { echo "missing $f"; end 2; }; done
FREE=$(nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits) || end 2
[ "$FREE" -ge 6000 ] || { echo "only $FREE MiB of GPU memory free"; end 2; }
mkdir -p "$OUT" || end 2
export PYTHONUNBUFFERED=1 ACCEPT_EULA=Y OMNI_KIT_ACCEPT_EULA=YES PRIVACY_CONSENT=Y WANDB_MODE=offline
record() { # name arm seed [--plan file]
  local name=$1 arm=$2 seed=$3 t0=$SECONDS; shift 3
  CUDA_VISIBLE_DEVICES=0 timeout -k 20 "$LEFT" "$PY" $RL/rsl_rl/go2_live_collector.py --arm "$arm" --model "$MODEL" --normalizer "$NORM" "$@" \
    --task Template-Isaac-Velocity-Flat-Unitree-Go2-Start-v0 --checkpoint "$POLICY" --num_envs $N --num_steps $T \
    --seed "$seed" --friction-scale "$FRICTION" --headless --out "$OUT/$name.npz" > "$OUT/$name.log" 2>&1
  local rc=$?; LEFT=$((LEFT - SECONDS + t0))
  echo "$name: exit $rc, $((SECONDS - t0)) s"; grep "^\[live\]" "$OUT/$name.log"
  grep -q "^\[live\] done" "$OUT/$name.log" || { tail -30 "$OUT/$name.log"; end 1; }
  [ "$LEFT" -gt 0 ] || { echo "600 s used"; end 1; }
}
cpu() { CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 "$PY" "$@"; }
record dev random 9900
cpu $TOOL calibrate --dev "$OUT/dev.npz" --num-envs $N --num-steps $T --out "$OUT/plan.json" || end 1
for a in none random motion unsure; do record $a $a 9901 --plan "$OUT/plan.json"; done
cpu $TOOL match "$OUT"/{none,random,motion,unsure}.npz --model "$MODEL" --normalizer "$NORM" --out "$OUT/match.json"; RC=$?
cpu -c "import sys; sys.path[:0] = ['$RL/model_based', '$RL/model_based/analysis']
import go2_round0_prepare as p, go2_t28_split as t
t.write_slice('$OUT/unsure.npz', list(range(16)), '$OUT/unsure_16.npz', 'smoke', 0)
p.prepare('$OUT/unsure_16.npz', '$OUT/prepared')
print('PREPARATION ACCEPTS')" || end 1
end $RC
