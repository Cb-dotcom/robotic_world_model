#!/usr/bin/env bash
# Two Go2 walkers from random weights in the learned model H24 on a laptop GPU, one night: penalty 1, then penalty 0; same
# seed (1001), same start data. Then three saved walkers of each arm around 2500 updates and the last three, in the simulator and
# in the model, and the report (analysis/go2_zero_eval.py holds the readings and their limits).
#   APPROVAL='<the approval, word for word>' COMMIT=<commit of this worktree> nohup bash go2_zero_laptop.sh > go2_zero.out 2>&1 &
# Order: input check, memory check (3 updates with the real size), arm 1, arm 2, simulator tests, model test, report.
# After the first 50 updates of arm 1 the length of BOTH arms is chosen: the longest of 5000, 4000, 3000 and 2500 updates that
# fits before 07:45 with all tests. Arm 1 runs on to that length without a restart (--stop-file); arm 2 reads the same
# file. If 2500 does not fit it stops: a timing test, not the approved night; a new try then needs a new approval.
# Only the night of 24 December (orders 17.4): start from 23:00 to 05:00, end at 07:45 at the latest. Guards as in the other laptop nights: charger, 87 C, one GPU job at a time, 6144 MiB free (it waits up to 45 minutes), new output folder, report.txt. Nothing to resume: a new try starts from zero.
# One night only: refused if an earlier run of seed 1001 already started its training and was not such a timing test.
# A Python exception in a job ends that job at once (exit 1): Isaac can hang after one.
# Exit: 0 done (read the report), 1 error, 2 refused, 3 stopped by a limit.
set -uo pipefail
ROOT=${ROOT:-/mnt/UbuntuData/go2_sprint} CONDA=${CONDA:-$HOME/miniforge3}
WT=${WT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)} NIGHT=2026-12-24
UP=${UP:-$HOME/Desktop/Robotics_Masters_UniGe/Sem2/CoGaR/Uncertainty-Aware-Robotic-World-Model-Go2/upstream}
AC=${AC:-$(ls -d /sys/class/power_supply/A* | head -1)/online} TICK=${TICK:-10} MAX=${MAX:-31500}
MB=$WT/scripts/reinforcement_learning/model_based RL=$WT/scripts/reinforcement_learning/rsl_rl
P2=${P2:-$ROOT/from_workstation/Uncertainty-Aware-Robotic-World-Model-Go2/upstream/robotic_world_model/logs/p2}
H24=$P2/t16_horizon_1205_1533/h24/wm.pt T16=$P2/t16_1203/prepare/data START=${START:-$ROOT/go2_zero_inputs/start_data}
# Updates of 4,096 x 100: the "paper" preset, as with seed 1000 (runs 7501 and 7502), but up to twice as many. Share of reset starts: startup_reset_share of the T16 manifest.
LENGTHS="5000 4000 3000 2500" N="" SEED=1001 SHARE=0.39049834759605767
REST=${REST:-2700}      # seconds kept for the second start-up and all tests; on 24 Dec six walkers took 300 s, now twelve
refuse() { echo "GO2ZERO REFUSED: $*"; exit 2; }
[ -n "${APPROVAL:-}" ] || refuse "no approval text (APPROVAL)"
[[ ${COMMIT:-} =~ ^[0-9a-f]{7,40}$ ]] || refuse "set COMMIT to the commit of this worktree"
ASSET=${ASSET:-$ROOT/asset/e16_s2_check.npz}      # its sha256 is pinned in go2_zero_eval.py
[ -f "$ASSET" ] || refuse "the asset trace e16_s2_check.npz is missing (ASSET)"
ASSET=$(readlink -f "$ASSET")
for f in "$H24" "$T16/manifest.json" "$T16/reset_states.npz" "$START/start_data.json" "$P2/a4_d1_cal3/probe.npz"; do [ -f "$f" ] || refuse "missing $f"; done
night() { local H=$((10#${HOUR:-$(date +%H)})); [ $H -ge 23 ] || [ $H -lt 5 ] || refuse "it is $H h; this job may start from 23:00 to 05:00"; }
night
[ "${NIGHT_OF:-$(date -d '8 hours ago' +%F)}" = $NIGHT ] || refuse "only the night of $NIGHT is allowed"
exec 9> "$ROOT/laptop_gpu.lock"; flock -n 9 || refuse "another night job holds the lock"
for r in "$ROOT"/go2_zero_1001_run_*/report.txt; do
  grep -qs "^GO2ZERO TRAINING STARTED" "$r" || continue
  grep -q "^GO2ZERO TIMING TEST ONLY" "$r" || refuse "an earlier run used the approved night ($r)"
  ! grep -Fxq "approval as given by the caller: $APPROVAL" "$r" || refuse "after the timing test in $r a new approval is needed"
done
[ "$(cat "$AC")" = 1 ] || refuse "the charger is not connected"
[[ $(git -C "$WT" rev-parse HEAD) == "$COMMIT"* ]] && [ -z "$(git -C "$WT" status --porcelain --untracked-files=no)" ] || refuse "$WT is not a clean $COMMIT"
[ "$(git -C "$UP/rsl_rl_rwm" rev-parse --short=12 HEAD)" = 6b4eaf6ed352 ] || refuse "rsl_rl_rwm is not 6b4eaf6ed352"
[ "$(git -C "$UP/IsaacLab" rev-parse --short=12 HEAD)" = 3c6e67bb5c7a ] || refuse "IsaacLab is not 3c6e67bb5c7a"
gpu() { nvidia-smi --query-gpu="$1" --format=csv,noheader,nounits | tr -dc 0-9; }
for ((i = 0; ; i++)); do
  F=$(gpu memory.free) R=${MEM:-$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)}
  { [ "${F:-0}" -lt 6144 ] || [ "$R" -lt 6144 ]; } || break
  [ $i -lt ${MEM_TRIES:-45} ] || refuse "after 45 minutes only ${F:-0} MiB of GPU memory and $R MiB of memory available (6144 needed)"
  echo "$(date +%H:%M) waiting for memory: GPU ${F:-0} MiB, normal $R MiB free (6144 needed)"; sleep "${WAIT:-60}"
done
night
O=$ROOT/go2_zero_1001_run_$(date +%m%d_%H%M%S); mkdir "$O" || refuse "$O exists"
cd "$O" || exit 1; exec > >(tee -a "$O/report.txt") 2>&1
END=$(( $(date +%s) + MAX )); LATEST=$(date -d "07:45" +%s); [ "$LATEST" -gt "$(date +%s)" ] || LATEST=$(date -d "tomorrow 07:45" +%s); [ "$END" -lt "$LATEST" ] || END=$LATEST
set +u; source "$CONDA/etc/profile.d/conda.sh"; conda activate env_isaaclab_src; set -u
export PYTHONPATH="$WT/source/mbrl:$UP/rsl_rl_rwm" PYTHONUNBUFFERED=1 WANDB_MODE=offline ACCEPT_EULA=Y OMNI_KIT_ACCEPT_EULA=YES PRIVACY_CONSENT=Y CUDA_VISIBLE_DEVICES=0
[[ "$(python -c 'import importlib.util as u; print(u.find_spec("mbrl").origin)')" == "$WT"/* ]] || { echo "GO2ZERO ERROR: mbrl is not the one of $WT"; exit 1; }
echo "GO2ZERO start $(date '+%F %H:%M') code $COMMIT, seed $SEED, stops at $(date -d @$END +%H:%M), GPU free $F MiB, memory $R MiB, out $O"
echo "approval as given by the caller: $APPROVAL"

PID=; trap '[ -z "$PID" ] || kill -TERM -$PID 2>/dev/null; echo "GO2ZERO STOPPED by a signal"; exit 3' INT TERM HUP
pace() {   # choose the length for both arms after the first 50 updates of arm 1, from the times in its log (updates 10 to 49)
  local f s left n need; f=$(ls "$O"/logs/offline/go2_flat/*_7511/imagination_log.jsonl 2>/dev/null) || return 0
  [ "$(wc -l < "$f")" -ge 50 ] || return 0
  s=$(sed -n '10p;50p' "$f" | sed 's/.*"time": \([0-9.]*\).*/\1/' | awk 'NR == 1 {a = $1} END {printf "%.3f", ($1 - a) / 40}')
  left=$((END - $(date +%s)))
  for n in $LENGTHS; do
    need=$(awk -v s="$s" -v n="$n" -v d="$(wc -l < "$f")" -v r="$REST" 'BEGIN{printf "%d", s * (2 * n - d) + r}')
    echo "first 50 updates: $s s per update; $n updates for both arms and the tests need $((need / 60)) more minutes, $((left / 60)) are left"
    [ "$need" -gt "$left" ] || { N=$n; break; }
  done
  if [ -n "$N" ]; then echo "$N" > "$O/updates.tmp" && mv "$O/updates.tmp" "$O/updates"; echo "GO2ZERO LENGTH $N updates for both arms"
  else echo "GO2ZERO TIMING TEST ONLY: ${LENGTHS##* } updates do not fit; the approved night is not used"; why="no length fits in the time"; fi
}
guard() {   # guard NAME command...: runs it in its own process group and ends that group when a limit is reached
  local name=$1 hot=0 t max=0 t0 crash=""; t0=$(date +%s); why=""; shift
  setsid "$@" > "$O/$name.log" 2>&1 9>&- & PID=$!
  while kill -0 $PID 2>/dev/null; do
    sleep "$TICK"; t=$(gpu temperature.gpu); t=${t:-0}; [ "$t" -le $max ] || max=$t
    if [ "$t" -gt 87 ]; then hot=$((hot + 1)); else hot=0; fi
    [ $hot -lt 3 ] || why="GPU above 87 C ($t C)"
    [ "$(cat "$AC")" = 1 ] || why="charger unplugged"
    [ "$(date +%s)" -lt $END ] || why="time limit"
    [ "$name" != train_pen1 ] || [ -n "$N" ] || pace
    crash=$(grep -m1 "^Traceback" "$O/$name.log")
    [ -z "$why$crash" ] || { kill -TERM -$PID 2>/dev/null; sleep "$TICK"; kill -KILL -$PID 2>/dev/null; break; }
  done
  wait $PID; RC=$?; PID=
  echo "$name: exit $RC, $(( $(date +%s) - t0 )) s, hottest $max C"
  [ -z "$why" ] || { echo "GO2ZERO STOPPED in $name: $why. Nothing to resume; finished files stay in $O"; exit 3; }
  ! grep -q "^Traceback" "$O/$name.log" || fail "exception in $name" "$name"
}
fail() { echo "GO2ZERO ERROR: $1"; tail -n 15 "$O/$2.log" | cut -c1-300; exit 1; }
train() {   # train NAME RUN PENALTY extra...: no initial policy = random weights
  local name=$1 run=$2 w=$3; shift 3
  guard "$name" python "$MB/e1_train.py" --wm-checkpoint "$H24" --penalty-weight "$w" --reward-contract s2 --asset-trace "$ASSET" \
    --start-data "$START" --startup-resets "$T16/reset_states.npz" --startup-share $SHARE --lazy-start-data "$@" \
    paper_warm "$run" go2_flat --seed $SEED --record-imagination
  D=$(ls -d "$O"/logs/offline/go2_flat/*_"$run" 2>/dev/null)
  [ $RC = 0 ] && grep -q "^Training completed" "$O/$name.log" && [ -f "$D/imagination_log.jsonl" ] || fail "$name did not finish" "$name"
}
guard inputs python "$MB/analysis/go2_zero_eval.py" inputs --wm "$H24" --t16-data "$T16" --start-data "$START" --asset-trace "$ASSET" --pose-ref "$P2/a4_d1_cal3/probe.npz"
[ $RC = 0 ] && grep "^INPUTS OK" "$O/inputs.log" || fail "the inputs are not the planned ones" inputs
train memory_check 7510 -1.0 --max-iterations 3
PEAK=$(sed -n '$s/.*"gpu_peak_mib": \([0-9]*\).*/\1/p' "$D/imagination_log.jsonl")
echo "memory check: peak ${PEAK:-unknown} MiB of $F MiB free GPU memory"
[ -n "$PEAK" ] && [ $((PEAK + 1024)) -le "$F" ] || { echo "GO2ZERO STOPPED: less than 1024 MiB of GPU memory would be left"; exit 3; }
echo "GO2ZERO TRAINING STARTED $(date +%H:%M)"
WALKERS=()
for arm in "pen1 7511 -1.0" "pen0 7512 0.0"; do
  read -r tag run w <<< "$arm"
  train "train_$tag" "$run" "$w" --max-iterations ${LENGTHS%% *} --stop-file "$O/updates"
  [ -n "$N" ] && [ "$(wc -l < "$D/imagination_log.jsonl")" = "$N" ] || fail "train_$tag: not ${N:-the chosen number of} recorded updates" "train_$tag"
  cp "$D/imagination_log.jsonl" "$O/${tag}_imagination.jsonl"
  EARLY=; [ "$N" = 2500 ] || EARLY="2400 2450 2500"     # the reading at 2500 updates; saved every 50 updates and at the end
  for it in $EARLY $((N - 100)) $((N - 50)) $((N - 1)); do
    [ -f "$D/policy_$it.pt" ] || fail "no walker policy_$it.pt" "train_$tag"
    echo "walker ${tag}_$it $(sha256sum "$D/policy_$it.pt")"; WALKERS+=("${tag}_$it=$D/policy_$it.pt")
  done
done
for w in "${WALKERS[@]}"; do   # 1,024 robots x 1,024 steps of 0.02 s; same episodes and commands as the model test
  n=sim_${w%%=*}
  guard "$n" python "$RL/eval_episode_stats.py" --task Template-Isaac-Velocity-Flat-Unitree-Go2-Start-v0 --checkpoint "${w#*=}" \
    --num_envs 1024 --num_steps 1024 --seed 180 --std .5 --no_push --cmd_resample_s 10 --headless --out_csv "$O/$n.csv" \
    env.episode_length_s=5.12 env.commands.base_velocity.heading_command=false
  # the simulator's exit code is not reliable, so the result file decides
  [ -s "$O/${n}_summary.json" ] && [ -s "$O/$n.csv" ] || fail "no result for $n" "$n"
done
guard model python "$MB/analysis/go2_zero_eval.py" model --folder "$O" --wm "$H24" --t16-data "$T16" --start-data "$START" --asset-trace "$ASSET" "${WALKERS[@]/#/--walker=}"
[ -s "$O/model.json" ] || fail "no model test" model
python "$MB/analysis/go2_zero_eval.py" report --folder "$O" || { echo "GO2ZERO ERROR: no report"; exit 1; }
echo "GO2ZERO END $(date +%H:%M) exit 0 -> $O"
