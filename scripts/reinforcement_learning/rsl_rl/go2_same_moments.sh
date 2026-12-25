#!/usr/bin/env bash
# Same moments, different walkers, simulator against model (orders 15.6, 17.2, 17.11, 17.12) on a laptop at night. go2_same_moments.py holds every rule.
#   EXPECT=<commit> nohup bash go2_same_moments.sh <folder of the finished restore test> "<approval text>" > same_moments.out 2>&1 &
# 1 pick the moments (CPU), 2 one simulator start for each recording used (five walkers, 16 runs), 3 H24 and the reading (CPU).
# It refuses without a PASS of the restore test, without the approval text, or if this worktree is not a clean EXPECT.
# Guards as in go2_restore_laptop.sh: 23:00 to 08:00, charger, 87 C, one job at a time (lock), 6144 MiB free, time limit (MAX seconds, 2 hours).
# OWN_FALLS=<folder of the recordings>: START's own falls instead (go2_start_own_falls.py, orders 17.17 B); the restore test must still say PASS.
# Exit: 0 done (read the READING line); 1 error; 2 refused; 3 stopped by a limit.
set -uo pipefail
ROOT=${ROOT:-/mnt/UbuntuData/go2_sprint} CONDA=${CONDA:-$HOME/miniforge3}
PROJECT=${PROJECT:-$HOME/Desktop/Robotics_Masters_UniGe/Sem2/CoGaR}
UP=${UP:-$PROJECT/Uncertainty-Aware-Robotic-World-Model-Go2/upstream} TOOLS=${TOOLS:-$PROJECT/t32_optimism}
AC=${AC:-$(ls -d /sys/class/power_supply/A* | head -1)/online} TICK=${TICK:-10} MAX=${MAX:-7200}
W=$ROOT/from_workstation; B=$W/Uncertainty-Aware-Robotic-World-Model-Go2/upstream/robotic_world_model
S2=${S2:-$B/logs/rsl_rl/unitree_go2_flat/2026-11-15_23-53-53_start_unitree_s2/model_3999.pt}
START=${START:-$W/wt/t16h/logs/offline/go2_flat/2026-12-05_21-09-17_5011/policy_4298.pt}
Z=$ROOT/go2_zero_run_1224_025432/logs/offline/go2_flat
ZERO_FREE=${ZERO_FREE:-$Z/2026-12-24_03-44-24_7502/policy_2499.pt} ZERO_PENALTY=${ZERO_PENALTY:-$Z/2026-12-24_02-55-06_7501/policy_2499.pt}
W7102=${W7102:-$ROOT/night1b_7102_1223_233030/logs/rsl_rl/unitree_go2_flat/2026-12-23_23-30-37_laptop_w7102/model_1999.pt}
W7104=${W7104:-$ROOT/night1b_7104_1224_002942/logs/rsl_rl/unitree_go2_flat/2026-12-24_00-29-49_laptop_w7104/model_1999.pt}
H24=${H24:-$B/logs/p2/t16_horizon_1205_1533/h24/wm.pt} NORM=${NORM:-$B/logs/p2/t16_1203/prepare/data/go2_norm.npz}
WT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd) RL=scripts/reinforcement_learning/rsl_rl AN=scripts/reinforcement_learning/model_based/analysis
refuse() { echo "SAME MOMENTS REFUSED: $*"; exit 2; }
[ $# = 2 ] || refuse "give the folder of the restore test and the approval text"
RESTORE=$1 APPROVAL=$2
case "$APPROVAL" in ""|*"<"*|--*) refuse "this job uses the GPU: give the approval text as argument 2";; esac
[[ ${EXPECT:-} =~ ^[0-9a-f]{7,40}$ ]] || refuse "set EXPECT to the commit of this worktree"
[ "$(grep -c '^RESTORE RESULT: ' "$RESTORE/report.txt" 2>/dev/null)" = 1 ] && grep -qx "RESTORE RESULT: PASS" "$RESTORE/report.txt" \
  || refuse "$RESTORE/report.txt does not say RESTORE RESULT: PASS"
night() { local H=$((10#${HOUR:-$(date +%H)})); [ $H -ge 23 ] || [ $H -lt 8 ] || refuse "it is $H h; the laptop GPU is allowed from 23:00 to 08:00"; }
night
exec 9> "$ROOT/laptop_gpu.lock"; flock -n 9 || refuse "another night job holds the lock"
[ "$(cat "$AC")" = 1 ] || refuse "the charger is not connected"
[[ $(git -C "$WT" rev-parse HEAD) == "$EXPECT"* ]] && [ -z "$(git -C "$WT" status --porcelain --untracked-files=no)" ] || refuse "$WT is not a clean $EXPECT"
[ "$(git -C "$UP/rsl_rl_rwm" rev-parse --short=12 HEAD)" = 6b4eaf6ed352 ] || refuse "rsl_rl_rwm is not 6b4eaf6ed352"
[ "$(git -C "$UP/IsaacLab" rev-parse --short=12 HEAD)" = 3c6e67bb5c7a ] || refuse "IsaacLab is not 3c6e67bb5c7a"
TOOL=go2_same_moments.py NAME=same_moments PICK=(--restore "$RESTORE" --s2 "$S2" --start "$START" --free "$ZERO_FREE" --penalty "$ZERO_PENALTY") LAST=$ZERO_PENALTY
[ -z "${OWN_FALLS:-}" ] || { TOOL=go2_start_own_falls.py NAME=start_own_falls LAST=$W7104
  PICK=(--recordings "$OWN_FALLS" --s2 "$S2" --w7102 "$W7102" --w7104 "$W7104" --free "$ZERO_FREE"); [ -f "$W7102" ] || refuse "no file $W7102"; }
for f in "$S2" "$START" "$ZERO_FREE" "$LAST" "$H24" "$NORM" "$TOOLS/t31_rekap.py" "$TOOLS/t32_optimism.py"; do [ -f "$f" ] || refuse "no file $f"; done
gpu() { nvidia-smi --query-gpu="$1" --format=csv,noheader,nounits | tr -dc 0-9; }
F=$(gpu memory.free) R=${MEM:-$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)}
[ "${F:-0}" -ge 6144 ] && [ "$R" -ge 6144 ] || refuse "only ${F:-0} MiB of GPU memory and $R MiB of memory available (6144 needed)"
O=$ROOT/${NAME}_$(date +%m%d_%H%M%S); mkdir "$O" || refuse "$O exists"
cd "$O" || exit 1; exec > >(tee -a "$O/report.txt") 2>&1
END=$(( $(date +%s) + MAX )); E8=$(date -d "08:00" +%s); [ "$E8" -gt "$(date +%s)" ] || E8=$(date -d "tomorrow 08:00" +%s); [ "$END" -lt "$E8" ] || END=$E8
set +u; source "$CONDA/etc/profile.d/conda.sh"; conda activate env_isaaclab_src; set -u
export PYTHONPATH="$WT/source/mbrl:$UP/rsl_rl_rwm" PYTHONUNBUFFERED=1 WANDB_MODE=offline ACCEPT_EULA=Y OMNI_KIT_ACCEPT_EULA=YES PRIVACY_CONSENT=Y OMP_NUM_THREADS=4
[[ "$(python -c 'import importlib.util as u; print(u.find_spec("mbrl").origin)')" == "$WT"/* ]] || { echo "SAME MOMENTS ERROR: mbrl is not the one of $WT"; exit 1; }
echo "SAME MOMENTS start $(date '+%F %H:%M') code $EXPECT, restore test $RESTORE, stops at $(date -d @$END +%H:%M), GPU free $F MiB, memory $R MiB, out $O"
echo "approval: $APPROVAL"

guard() {   # guard NAME command...: runs it in its own process group and ends that group when a limit is reached (as in go2_restore_laptop.sh)
  local name=$1 hot=0 t max=0 why="" t0; t0=$(date +%s); shift
  setsid "$@" > "$O/$name.log" 2>&1 9>&- & local p=$!
  while kill -0 $p 2>/dev/null; do
    sleep "$TICK"; t=$(gpu temperature.gpu); t=${t:-0}; [ "$t" -le $max ] || max=$t
    if [ "$t" -gt 87 ]; then hot=$((hot + 1)); else hot=0; fi
    [ $hot -lt 3 ] || why="GPU above 87 C ($t C)"
    [ "$(cat "$AC")" = 1 ] || why="charger unplugged"
    [ "$(date +%s)" -lt $END ] || why="time limit"
    [ -z "$why" ] || { kill -TERM -$p 2>/dev/null; sleep "$TICK"; kill -KILL -$p 2>/dev/null; break; }
  done
  wait $p; RC=$?
  echo "$name: exit $RC, $(( $(date +%s) - t0 )) s, hottest $max C"
  [ -z "$why" ] || { echo "SAME MOMENTS STOPPED in $name: $why. No reading; the finished parts stay in $O"; exit 3; }
}
failed() { echo "SAME MOMENTS ERROR: $1"; tail -n 15 "$O/$2.log" | cut -c1-300; exit 1; }
guard pick env CUDA_VISIBLE_DEVICES= python "$WT/$AN/$TOOL" pick "${PICK[@]}" --out "$O/pick"
[ "$RC" = 0 ] || failed "no moments" pick
cat "$O/pick.log"
mkdir "$O/sim"
for f in "$O"/pick/*.npz; do
  N=$(basename "$f" .npz)
  guard "sim_$N" env CUDA_VISIBLE_DEVICES=0 python "$WT/$RL/go2_same_moments_sim.py" --moments "$f" --out "$O/sim/$N" --headless
  # the simulator's exit code is not reliable, so the result files decide
  grep -qs '"complete": true' "$O/sim/$N/result.json" && [ -f "$O/sim/$N/runs_$N.npz" ] || failed "the simulator did not finish $N" "sim_$N"
done
guard score env CUDA_VISIBLE_DEVICES= python "$WT/$AN/$TOOL" score --pick "$O/pick" --sim "$O/sim" --tools "$TOOLS" --h24 "$H24" --norm "$NORM" --out "$O/score"
[ "$RC" = 0 ] && [ -f "$O/score/same_moments.txt" ] || failed "no score" score
cat "$O/score/same_moments.txt"
echo "SAME MOMENTS END $(date +%H:%M) exit 0 -> $O"
