#!/usr/bin/env bash
# go2_branch_record.py in the workstation container. NOT RUN YET. The script uses the worktree that it lies in.
#   CPU check, no approval, no GPU (tests, hashes):  EXPECT=<commit> bash <this script> check
#   smoke, about 15 min of GPU, needs approval:      EXPECT=<commit> [ERROR=<file or key=value,...>] \
#       setsid nohup bash <this script> smoke "<approval text>" > branch_smoke.out 2>&1 < /dev/null &
#   any other run (one process, same checks):        EXPECT=<commit> POLICY=<policy.pt> POLICY_SHA=<12 or more digits> \
#       bash <this script> run "<approval text>" --mode ... --num_envs 64 --num_steps ... --seed ...
#   restore test (order D1), both floors:            EXPECT=<commit> POLICY=<policy.pt> POLICY_SHA=<12 or more digits> \
#       setsid nohup bash <this script> restore "<approval text>" > restore.out 2>&1 < /dev/null &
# restore = as go2_restore_laptop.sh: 256 robots x 2000 steps, at most PARTS (6) recordings per floor until there are 30 falls.
# smoke = walker s2 at friction x 0.30 (falls often): 64 robots x 1500 steps, repeat test at 8 / 16 / 24 / 40 steps, 8 branches
# per start, the best-possible-score test with 8 tries if ERROR is given (the model's one-step error; see --help), then a
# level check with a side load and the fixed command list, and the existing preparation on the branch files (CPU).
# Exit: 0 finished; 1 error; 2 refused.
set -euo pipefail
die() { echo "BRANCH STOP: $*"; exit 1; }
refuse() { echo "BRANCH REFUSED: $*"; exit 2; }
unset PYTHONPATH D8_PYTHONPATH
MODE=${1:-} APPROVAL=${2:-}
case "$MODE" in
  check) ;;
  smoke|run|restore) case "$APPROVAL" in ""|*"<"*|--*) refuse "$MODE uses the GPU: give the approval text as argument 2";; esac; shift 2;;
  *) refuse "mode '$MODE' (check | smoke \"<approval text>\" | restore \"<approval text>\" | run \"<approval text>\" <arguments>)";;
esac
[ "$MODE" != run ] || [ $# -gt 0 ] || refuse "run needs the arguments of go2_branch_record.py"
[[ ${EXPECT:-} =~ ^[0-9a-f]{7,40}$ ]] || refuse "set EXPECT to the commit that holds go2_branch_record.py"
case "${ERROR:-=}" in *=*|/*) ;; *) refuse "ERROR must be key=value,... or an absolute path";; esac
PROJECT_ROOT=/workspace/Uncertainty-Aware-Robotic-World-Model-Go2
RWM=$PROJECT_ROOT/upstream/robotic_world_model
RSL=$PROJECT_ROOT/upstream/rsl_rl_rwm RSL_EXPECT=6b4eaf6ed352
A=/workspace/approvals PY=/isaac-sim/python.sh
SL=scripts/reinforcement_learning/rsl_rl MB=scripts/reinforcement_learning/model_based
REC_SHA=7e2a5d704c6c                                   # the recorder whose hooks are used (as in T24)
S2=$RWM/logs/rsl_rl/unitree_go2_flat/2026-11-15_23-53-53_start_unitree_s2/model_3999.pt S2_SHA=bb9d12414f46
PP="/isaac-sim/kit/extscore/omni.client.lib:$RSL"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 WANDB_MODE=offline PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export ACCEPT_EULA=Y OMNI_KIT_ACCEPT_EULA=YES PRIVACY_CONSENT=Y
OTHER='[g]o2_t[0-9]*[a-z]*_launch.py|[g]o2_d8_launch.py run|[g]o2_d8_qualify_cells.py|[e]val_episode_stats.py|[g]o2_t16_horizon_pilot.py|[e]1_train.py|[r]ecord_pre_reset_transitions.py|[g]o2_branch_record.py|[g]o2_stop_retrain.py'
! grep -qE "$OTHER" <<< "$APPROVAL" || refuse "the approval text names a project script; this job would wait for itself. Write it without file names"
cpu() { CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PP" "$@"; }

echo "== 1. inputs, mode $MODE, $(date -u +%H:%M) UTC"
[ -x "$PY" ] || die "no Isaac Python at $PY (run this in the container)"
WT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd); cd "$WT"
[[ $(git rev-parse HEAD) == "$EXPECT"* ]] || die "$WT is at $(git rev-parse --short=7 HEAD), not at $EXPECT"
[ -z "$(git status --porcelain --untracked-files=no)" ] || die "$WT has tracked changes"
[ "$(sha256sum "$SL/record_pre_reset_transitions.py" | cut -c1-12)" = "$REC_SHA" ] || die "the recorder is not $REC_SHA"
[ "$(git -C "$RSL" rev-parse --short=12 HEAD)" = "$RSL_EXPECT" ] || die "rsl_rl_rwm is not $RSL_EXPECT"
if [ "$MODE" = run ] || [ "$MODE" = restore ]; then
  [ -n "${POLICY:-}" ] && [[ ${POLICY_SHA:-} =~ ^[0-9a-f]{12,64}$ ]] || refuse "$MODE needs POLICY and POLICY_SHA (12 or more digits)"
else POLICY=$S2 POLICY_SHA=$S2_SHA; fi
[ -f "$POLICY" ] || die "no policy at $POLICY"
[[ $(sha256sum "$POLICY" | cut -c1-64) == "$POLICY_SHA"* ]] || die "the policy is not $POLICY_SHA"
echo "ok $EXPECT; recorder $REC_SHA; rsl_rl_rwm $RSL_EXPECT; policy ${POLICY_SHA:0:12}"
if [ "$MODE" = check ]; then
  T=$MB/analysis/tests
  cpu $PY -m pytest -q -p no:cacheprovider $T/test_go2_branch_record.py $T/test_go2_multistage_prepare.py 2>&1 | tail -15 | tee /tmp/branch_check.out
  grep -qE "^[0-9]+ passed" /tmp/branch_check.out && ! grep -qE "failed|error|skipped" /tmp/branch_check.out || die "the tests need: all passed, none skipped"
  echo "BRANCH CHECK PASS $(date -u +%H:%M) UTC: ready for the smoke approval"; exit 0
fi

echo "== 2. GPU: project lock, no other project job, 8 GiB free"
mkdir -p "$A"; exec 9> "$A/project_gpu.lock"
flock -n 9 || { echo "$(date -u +%H:%M) UTC another project launch holds the lock; waiting"; flock 9; }
while pgrep -f "$OTHER" > /dev/null || ! [ "$(nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits | tr -dc 0-9)" -ge 8192 ]; do
  echo "$(date -u +%H:%M) UTC waiting: another project job runs or less than 8 GiB is free"; sleep 120; done
O=$RWM/logs/p2/branch_${MODE}_$(date -u +%m%d_%H%M%S)
[ ! -e "$O" ] || die "$O exists"
mkdir -p "$O"; echo "$APPROVAL" > "$O/approval.txt"

gpu() {   # gpu NAME arguments: one simulator process; only its own result file says that it finished
  local name=$1 t0; shift; t0=$(date +%s)
  echo "== $name: $* $(date -u +%H:%M) UTC"
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PP" timeout -k 60 "${LIMIT_S:-3600}" $PY "$SL/go2_branch_record.py" "$@" \
    --checkpoint "$POLICY" --headless --out "$O/$name" > "$O/$name.log" 2>&1 9>&- || true
  sed -n '/^==== go2_branch_record/,/^==== end/p' "$O/$name.log"
  grep -qs '"complete": true' "$O/$name/result.json" || { grep -vE "^\s*$" "$O/$name.log" | tail -12 | cut -c1-300; die "$name did not finish ($O/$name.log)"; }
  echo "$name took $(( $(date +%s) - t0 )) s"
}
if [ "$MODE" = run ]; then LIMIT_S=${LIMIT_S:-14400} gpu run "$@"; echo "BRANCH DONE -> $O"; exit 0; fi

if [ "$MODE" = restore ]; then
  ALL=
  for f in 0.30 1.0; do
    D=() V= SEED=7200; [ $f = 0.30 ] || SEED=7210
    for i in $(seq 1 "${PARTS:-6}"); do
      gpu "x${f}_$i" --mode repeat --max-starts 200 --friction-scale $f --num_envs 256 --num_steps 2000 --cmd_resample_s 10 --seed $((SEED + i))
      D+=("$O/x${f}_$i"); V=$(cpu $PY $SL/go2_branch_lib.py verdict "${D[@]}") || die "no verdict"
      echo "$i recording(s) of floor x$f together:"; echo "$V"
      [[ $V == *": TOO FEW"* ]] || break
    done
    ALL+=$(tail -n 1 <<< "$V")
  done
  case "$ALL" in *": FAIL"*) R=FAIL;; *": TOO FEW"*) R="NOT DECIDED";; *) R=PASS;; esac
  echo "RESTORE RESULT: $R -> $O"; exit 0
fi

TESTS=(repeat branches) EXTRA=()
if [ -n "${ERROR:-}" ]; then TESTS+=(ceiling); EXTRA=(--error "$ERROR" --tries 8); else echo "ERROR is not set: the best-possible-score test is left out"; fi
gpu tests --mode "${TESTS[@]}" ${EXTRA[@]+"${EXTRA[@]}"} --friction-scale 0.30 --num_envs 64 --num_steps 1500 --seed 990
gpu level --mode level --friction-scale 0.30 --side-load-kg 2 --command-list --cmd_resample_s 4 --num_envs 64 --num_steps 1000 --seed 991
echo "== existing preparation on the branch files (CPU)"
if [ -f "$O/tests/branches_probe.npz" ]; then
  cpu $PY $MB/go2_multistage_prepare.py --source "br:br:$O/tests/branches_train.npz" --no-withhold br --probe "$O/tests/branches_probe.npz" \
    --out "$O/prepared" 2> "$O/prepare.err" | grep "t16-prepare" || { tail -3 "$O/prepare.err"; die "the preparation refused the branch files"; }
else echo "no probe file: too few falls with 48 rows of history"; fi
echo "BRANCH SMOKE DONE $(date -u +%H:%M) UTC -> $O"
