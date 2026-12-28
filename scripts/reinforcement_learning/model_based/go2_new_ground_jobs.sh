#!/usr/bin/env bash
# The jobs of RULE-new-ground.md (orders 17.63, 17.64). Only go2_queue.sh starts them: it holds the approval and all guards. A second start goes on where the first one ended.
#   check     processor: every outside package is really imported, every input is there, the tests pass
#   record    START, 256 robots x 40 s, a new command every 4 s: 1 kg on the right (seeds 7481, 7482) and 2 kg on the left (7483, 7484); before each ground a short read-back of its load
#   read      processor: the reading, once
# Exit: 0 done; 1 error; 2 refused.
set -uo pipefail
refuse() { echo "REFUSED: $*"; exit 2; }
fail() { echo "ERROR: $*"; exit 1; }
[ -n "${QUEUE_JOB:-}" ] || refuse "this file is started by go2_queue.sh only"
WS=${WS:-/workspace} PY=${PY:-/isaac-sim/python.sh} JOB=${1:-} TICK=${POLL:-5}
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd); AN=$CODE/scripts/reinforcement_learning/model_based/analysis OUT=$CODE/logs/p2/new_ground
UP=$WS/Uncertainty-Aware-Robotic-World-Model-Go2/upstream; RSL=$UP/rsl_rl_rwm P2=$UP/robotic_world_model/logs/p2 REC=$WS/wt/night/side-load-fix TOOLS=$WS/wt/night-jobs/ws_night/t32_optimism
clean() { [ "$(git -C "$1" rev-parse --short=12 HEAD)" = "$2" ] && [ -z "$(git -C "$1" status --porcelain --untracked-files=no)" ] || refuse "$1 is not a clean $2"; }
clean "$RSL" 6b4eaf6ed352; clean "$REC" b92aedb91e52
[ "$(git -C "$UP/IsaacLab" rev-parse --short=12 HEAD)" = 3c6e67bb5c7a ] || refuse "IsaacLab is not 3c6e67bb5c7a"
file() { [ -f "$1" ] && [[ "$(sha256sum < "$1")" == "$2"* ]] || refuse "$3 is not the file $2: '$1'"; }
START=""; for f in {"$WS/wt/t16h","$UP/robotic_world_model"}/logs/offline/go2_flat/2026-12-05_21-09-17_5011/policy_4298.pt; do [ -n "$START" ] || [ ! -f "$f" ] || START=$f; done
H24=$P2/t16_horizon_1205_1533/h24/wm.pt NORM=$P2/t16_1203/prepare/data/go2_norm.npz
A=$(compgen -G "$WS/wt/twins/logs/p2/twin_8101_*/h24/wm.pt" | sort | tail -n 1) B=$(compgen -G "$WS/wt/twins-ws/logs/p2/twin_8102_*/h24/wm.pt" | sort | tail -n 1)
file "$START" c9602925006d START; file "$H24" 7393a4f2b1d6 H24; file "$A" b06c0d70b95d "twin A"; file "$B" 49e96169b7fd "twin B"; file "$NORM" 379d11fc16f5 "the normalizer"; file "$TOOLS/t32_optimism.py" 6be723b24e1e "the reading tool"
SLIP=("$WS"/wt/w6/logs/p2/w6_start/START_r{1..6}/trace.npz); for f in "${SLIP[@]}"; do [ -f "$f" ] || refuse "$f is not there"; done
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=offline ACCEPT_EULA=Y OMNI_KIT_ACCEPT_EULA=YES PRIVACY_CONSENT=Y
cpu() { CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} PYTHONPATH="/isaac-sim/kit/extscore/omni.client.lib:$RSL:$CODE/source/mbrl" nice -n 10 "$PY" "$@"; }
aside() { local f; for f in "$@"; do [ ! -e "$f" ] || mv -T "$f" "$f.unfinished_$(date -u +%m%d_%H%M%S)" || exit 1; done; }
below() { local c; for c in $(pgrep -P "$1"); do echo "$c"; below "$c"; done; }
gpu() {   # gpu LOG SECONDS arguments...: as in go2_control_jobs.sh: ends the program after SECONDS or after a Python error; its files decide, not its exit code
  local log=$1 most=$2 p k t0; t0=$(date +%s); shift 2
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH="/isaac-sim/kit/extscore/omni.client.lib:$RSL:$REC/source/mbrl" "$PY" "$@" > "$log" 2>&1 & p=$!
  while kill -0 $p 2>/dev/null; do
    sleep "$TICK"
    if grep -q "^Traceback" "$log" || [ $(( $(date +%s) - t0 )) -ge "$most" ]; then
      sleep "$TICK"; k="$p $(below $p | tr '\n' ' ')"; kill -TERM $k 2>/dev/null; sleep "$TICK"; kill -KILL $k 2>/dev/null; break
    fi
  done
  wait $p 2>/dev/null; echo "   $(( $(date +%s) - t0 )) s"
}
one() {   # one NAME KG LEFT SEED ROBOTS STEPS: the recorder's last line is written only after the file and the read-back of the load were checked
  local n=$1; ! { [ -s "$n.npz" ] && grep -qs "^\[condition\] EXIT 0$" "$n.log"; } || { echo "$n: kept"; return; }
  aside "$n.npz" "$n.json" "$n.log"; echo "== recording $n"
  gpu "$n.log" "${ONE:-1800}" "$REC/scripts/reinforcement_learning/rsl_rl/go2_condition_run.py" record --side-load-kg "$2" --side-load-offset-m "$3" --task Template-Isaac-Velocity-Flat-Unitree-Go2-Start-v0 \
    --checkpoint "$START" --num_envs "$5" --num_steps "$6" --cmd_resample_s 4 --seed "$4" --headless --out "$OUT/$n.npz"
  { [ -s "$n.npz" ] && grep -qs "^\[condition\] EXIT 0$" "$n.log"; } || { tail -n 8 "$n.log" | cut -c1-300; fail "the recording $n did not finish or its load is wrong"; }
}
mkdir -p "$OUT"; cd "$OUT" || exit 1
case $JOB in
check)
  G=$(df -BG --output=avail "$CODE" | tr -dc 0-9); [ "${G:-0}" -ge "${DISK:-60}" ] || fail "only ${G:-0} GB of disk free, ${DISK:-60} needed"
  cpu -c "import sys, numpy, torch, sklearn; from sklearn.ensemble import HistGradientBoostingClassifier; sys.path.insert(0, '$AN'); import go2_new_ground as g; g.sm.t33.load_opt('$TOOLS').lib('$AN/..'); print('PACKAGES AND TOOLS OK numpy', numpy.__version__, 'torch', torch.__version__, 'sklearn', sklearn.__version__)" | grep "PACKAGES AND TOOLS OK" || fail "a package or a tool cannot be loaded here"
  cpu -m pytest -q -p no:cacheprovider "$AN/tests/test_go2_new_ground.py" "$AN/tests/test_go2_three_models.py" || fail "a test failed";;
record)
  one readback_R1 1 -0.10 7480 16 100; for s in 7481 7482; do one "R1_$s" 1 -0.10 $s 256 2000; cpu "$AN/go2_new_ground.py" load --npz "R1_$s.npz" --ground R1 || fail "R1_$s is not as planned"; done
  one readback_L2 2 0.10 7480 16 100; for s in 7483 7484; do one "L2_$s" 2 0.10 $s 256 2000; cpu "$AN/go2_new_ground.py" load --npz "L2_$s.npz" --ground L2 || fail "L2_$s is not as planned"; done;;
read)
  [ ! -f new_ground.json ] || { cat new_ground.txt; exit 0; }
  cpu "$AN/go2_new_ground.py" read --r1 R1_7481.npz R1_7482.npz --l2 L2_7483.npz L2_7484.npz --slip "${SLIP[@]}" --model "H24=$H24" --model "A=$A" --model "B=$B" --norm "$NORM" --tools "$TOOLS" --out "$OUT/new_ground.json" 2>&1 | tee new_ground.txt
  [ "${PIPESTATUS[0]}" = 0 ] && [ -f new_ground.json ] || fail "no reading";;
*) refuse "job '$JOB' (check | record | read)";;
esac
