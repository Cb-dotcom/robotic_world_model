#!/bin/bash
# T10 (#10) ES-vs-PPO pilot on ANYmal (es_pilot.py; settings and the selection rule frozen in
# configs/t10_es_pilot.json). Start walker: run 1701 (B1: lambda 1, PPO seed 1, frozen ETH model), policy_2499.pt.
# Phases, from the robotic_world_model root in the container (one at a time; the GPU is shared and serial):
#   smoke OUT   preflight + tests + 5 iterations per arm at 4096 envs + selection (timing; no physics)
#   train OUT   preflight + tests + both arms at the config budget (PPO, then ES) + selection in imagination
#   eval OUT    physics: start walker + the two selected checkpoints, eval_episode_stats.py as E1
#               (32 x 10000, std .5, pushes on, seeds 42/43, commands 30 s and 10 s), then the score
#   diag OUT    development diagnostic: perturbed actors -> recorder traces (seed 44) -> diagnose (CPU)
#   score OUT   the score again from OUT/eval (CPU)
# GPU phases need APPROVAL="<decisions-log row date and time>" (handbook §1: Charbel approves GPU runs).
# Outcomes are read from output files, not from python.sh exit codes (bug 15q).
set -uo pipefail
PHASE=${1:?phase: smoke | train | eval | diag | score}
OUT=${2:?output dir}
MB=scripts/reinforcement_learning/model_based
AN=$MB/analysis
PILOT=$MB/es_pilot.py
CONF=$MB/configs/t10_es_pilot.json
EVAL=scripts/reinforcement_learning/rsl_rl/eval_episode_stats.py
RECORDER=scripts/reinforcement_learning/rsl_rl/record_pre_reset_transitions.py
TASK=Template-Isaac-Velocity-Flat-Anymal-D-Pretrain-v0
ETH=assets/models/pretrain_rnn_ens.pt
ETH_SHA=2ac8686c8c7736287853c0fe1438c379320068adf97be71609b5f1afb52c6e5a
START=logs/offline/anymal_d_flat/2026-10-21_13-59-55_1701/policy_2499.pt
PY=${PY:-/isaac-sim/python.sh}
export PYTHONUNBUFFERED=1 ACCEPT_EULA=Y OMNI_KIT_ACCEPT_EULA=YES PRIVACY_CONSENT=Y WANDB_MODE=disabled
export PYTHONPATH="/isaac-sim/kit/extscore/omni.client.lib:${RSL:-$PWD/../rsl_rl_rwm}"   # RSL from the session setup (worktree)
status() { echo "$(date -u +%FT%TZ) [t10 $PHASE] $*" | tee -a "$OUT/queue.log"; }
fail()   { status "FAILED: $*"; exit 1; }
wait_gpu() { until [ "$(nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 12288 ]; do
  status "waiting for 12 GiB GPU before $1"; sleep 300; done; }
mkdir -p "$OUT" || exit 1
if [ "$PHASE" != score ]; then
  [ -n "${APPROVAL:-}" ] || fail "GPU phase without APPROVAL (decisions-log row)"
  status "approval: $APPROVAL"
fi

preflight() {
  git diff --quiet HEAD -- scripts source || fail "uncommitted changes in scripts/ or source/"
  { git rev-parse HEAD; git status --porcelain --untracked-files=no; } > "$OUT/git_$PHASE.txt"
  [ "$(sha256sum "$ETH" | cut -d' ' -f1)" = "$ETH_SHA" ] || fail "ETH checkpoint hash differs"
  sha256sum "$START" | grep -q "^ab186ece1d73f20a" || fail "start walker hash is not 1701's (ab186ece1d73f20a)"
  sha256sum "$ETH" "$START" "$PILOT" "$CONF" $MB/policy_training.py $MB/train.py $AN/c10_optimism_gap.py \
    $AN/c0_battery.py $AN/policy_loop.py $EVAL $RECORDER > "$OUT/inputs_$PHASE.sha256"
  CUDA_VISIBLE_DEVICES="" $PY -m pytest -q -p no:cacheprovider $AN/tests/test_es_pilot.py $AN/tests/test_c10.py \
    > "$OUT/tests_$PHASE.log" 2>&1 || fail "tests (tests_$PHASE.log)"
  grep -qE "[0-9]+ skipped" "$OUT/tests_$PHASE.log" && fail "tests were skipped (tests_$PHASE.log)"
  status "tests: $(tail -1 "$OUT/tests_$PHASE.log")"
}

train_and_select() {   # extra es_pilot.py arguments (smoke)
  local ARM
  for ARM in ppo es; do
    wait_gpu "train $ARM"; status "train $ARM"
    CUDA_VISIBLE_DEVICES=0 $PY $PILOT train --arm $ARM --out "$OUT" "$@" > "$OUT/train_$ARM.log" 2>&1
    [ -s "$OUT/$ARM/train.json" ] || fail "train $ARM wrote no train.json (train_$ARM.log)"
    status "$(grep '^\[t10\]' "$OUT/train_$ARM.log")"
  done
  wait_gpu "select"; status "selection in held-out imagination"
  CUDA_VISIBLE_DEVICES=0 $PY $PILOT select --out "$OUT" > "$OUT/select.log" 2>&1
  [ -s "$OUT/selection.json" ] || fail "selection wrote no selection.json (select.log)"
  grep "CHOSEN" "$OUT/select.log" | while read -r L; do status "$L"; done
  status "selection.json sha256 $(sha256sum "$OUT/selection.json" | cut -c1-16)"
}

evaluate() {    # TAG CHECKPOINT
  local TAG=$1 CK=$2 CMD S DIR
  for CMD in 30 10; do for S in 42 43; do
    DIR="$OUT/eval/${TAG}_cmd${CMD}_s${S}"; mkdir -p "$DIR"
    wait_gpu "eval $TAG cmd$CMD s$S"; status "eval $TAG cmd$CMD seed $S"
    CUDA_VISIBLE_DEVICES=0 $PY $EVAL --task $TASK --checkpoint "$CK" --num_envs 32 --num_steps 10000 \
      --seed $S --std .5 --cmd_resample_s $CMD --headless --out_csv "$DIR/episodes.csv" > "$DIR/eval.log" 2>&1
    [ -s "$DIR/episodes_summary.json" ] || fail "eval $TAG cmd$CMD s$S wrote no summary ($DIR/eval.log)"
  done; done
}

score() {
  CUDA_VISIBLE_DEVICES="" $PY $PILOT score --out "$OUT" --eval "$OUT/eval" > "$OUT/score.log" 2>&1
  [ -s "$OUT/score.txt" ] || fail "score wrote no score.txt (score.log)"
  tee -a "$OUT/queue.log" < "$OUT/score.txt"
}

case $PHASE in
  smoke)
    preflight
    train_and_select --budget 2048000 --save-interval 1    # 5 iterations of 4096 x 100 per arm
    status "done (timing smoke; not evidence)";;
  train)
    [ -e "$OUT/ppo" ] || [ -e "$OUT/es" ] && fail "arms already exist in $OUT"
    preflight
    train_and_select
    status "done";;
  eval)
    for T in start ppo es; do [ -s "$OUT/selected_$T.txt" ] || fail "no selected_$T.txt (run train first)"; done
    [ -e "$OUT/eval" ] && fail "$OUT/eval exists"
    preflight
    for T in start ppo es; do evaluate $T "$(cat "$OUT/selected_$T.txt")"; done
    score
    status "done";;
  diag)
    [ -e "$OUT/perturbed" ] && fail "$OUT/perturbed exists"
    preflight
    CUDA_VISIBLE_DEVICES="" $PY $PILOT perturb --out "$OUT" > "$OUT/perturb.log" 2>&1 || fail "perturb (perturb.log)"
    mkdir -p "$OUT/traces"
    while read -r NAME CK; do
      wait_gpu "record $NAME"; status "recording $NAME (32 x 5000, seed 44, commands 10 s)"
      CUDA_VISIBLE_DEVICES=0 $PY $RECORDER --task $TASK --checkpoint "$CK" --num_envs 32 --num_steps 5000 \
        --seed 44 --cmd_resample_s 10 --headless --out "$OUT/traces/$NAME.npz" > "$OUT/traces/$NAME.log" 2>&1
      if [ ! -s "$OUT/traces/$NAME.npz" ]; then
        # non-finite physics data from a strongly perturbed actor is a result (not viable); anything else fails
        grep -q "Invalid transition field" "$OUT/traces/$NAME.log" || fail "recording $NAME wrote no trace (traces/$NAME.log)"
        grep "Invalid transition field" "$OUT/traces/$NAME.log" | tail -1 > "$OUT/traces/$NAME.skipped"
        status "recording $NAME NOT VIABLE: $(cat "$OUT/traces/$NAME.skipped")"
      fi
    done < <(grep "\.pt$" "$OUT/perturb.log")
    CUDA_VISIBLE_DEVICES="" $PY $PILOT diagnose --out "$OUT" --traces "$OUT/traces" --device cpu \
      > "$OUT/diagnose.log" 2>&1
    [ -s "$OUT/diagnostic.txt" ] || fail "diagnose wrote no diagnostic.txt (diagnose.log)"
    tee -a "$OUT/queue.log" < "$OUT/diagnostic.txt"
    status "done";;
  score) score;;
  *) fail "unknown phase $PHASE";;
esac
