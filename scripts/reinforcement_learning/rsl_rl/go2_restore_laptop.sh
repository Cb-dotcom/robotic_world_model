#!/usr/bin/env bash
# The restore test (go2_branch_record.py --mode repeat) on a laptop at night: both floors, one simulator process at a time.
#   EXPECT=<commit> nohup bash go2_restore_laptop.sh '<walker .pt, or a quoted pattern that fits one file>' > restore.out 2>&1 &
# Each recording: 256 robots x 2,000 steps (10,240 robot-seconds). A floor gets more recordings (other seeds, at most PARTS)
# until it has 30 falls and 300 walking starts; go2_branch_lib.py pools them and holds the PASS rule. A floor that still has
# too few after PARTS recordings says TOO FEW, which is never a PASS.
# It waits for the night jobs that train walkers, then takes their lock. Guards as in those jobs: 23:00 to 08:00, charger,
# 87 C, time limit (MAX seconds, 2 hours).
# Exit: 0 PASS on both floors, 4 FAIL on a floor, 5 not decided (too few falls), 1 error, 2 refused, 3 stopped by a limit.
set -uo pipefail
ROOT=${ROOT:-/mnt/UbuntuData/go2_sprint} CONDA=${CONDA:-$HOME/miniforge3} PARTS=${PARTS:-6}
UP=${UP:-$HOME/Desktop/Robotics_Masters_UniGe/Sem2/CoGaR/Uncertainty-Aware-Robotic-World-Model-Go2/upstream}
AC=${AC:-$(ls -d /sys/class/power_supply/A* | head -1)/online} TICK=${TICK:-10} MAX=${MAX:-7200}
WT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd) RL=scripts/reinforcement_learning/rsl_rl
refuse() { echo "RESTORE REFUSED: $*"; exit 2; }
[ $# = 1 ] || refuse "give the walker as the only argument"
[[ ${EXPECT:-} =~ ^[0-9a-f]{7,40}$ ]] || refuse "set EXPECT to the commit of this worktree"
while pgrep -f '[n]ight1b?_walkers?\.sh' > /dev/null; do echo "$(date +%H:%M) waiting for the walker training"; sleep "${WAIT:-60}"; done
H=$((10#${HOUR:-$(date +%H)})); [ $H -ge 23 ] || [ $H -lt 8 ] || refuse "it is $H h; the laptop GPU is allowed from 23:00 to 08:00"
exec 9> "$ROOT/laptop_gpu.lock"; flock -n 9 || refuse "another night job holds the lock"
[ "$(cat "$AC")" = 1 ] || refuse "the charger is not connected"
[[ $(git -C "$WT" rev-parse HEAD) == "$EXPECT"* ]] && [ -z "$(git -C "$WT" status --porcelain --untracked-files=no)" ] || refuse "$WT is not a clean $EXPECT"
[ "$(git -C "$UP/rsl_rl_rwm" rev-parse --short=12 HEAD)" = 6b4eaf6ed352 ] || refuse "rsl_rl_rwm is not 6b4eaf6ed352"
[ "$(git -C "$UP/IsaacLab" rev-parse --short=12 HEAD)" = 3c6e67bb5c7a ] || refuse "IsaacLab is not 3c6e67bb5c7a"
mapfile -t CK < <(compgen -G "$1"); [ ${#CK[@]} = 1 ] && [ -f "${CK[0]}" ] || refuse "${#CK[@]} files fit $1; it must be one"
gpu() { nvidia-smi --query-gpu="$1" --format=csv,noheader,nounits | tr -dc 0-9; }
F=$(gpu memory.free); [ "${F:-0}" -ge 6144 ] || refuse "only ${F:-0} MiB of GPU memory free (6144 needed)"
R=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo); [ "${MEM:-$R}" -ge 6144 ] || refuse "only $R MiB of memory available (6144 needed)"
O=$ROOT/restore_$(date +%m%d_%H%M%S); mkdir "$O" || refuse "$O exists"
cd "$O" || exit 1; exec > >(tee -a "$O/report.txt") 2>&1
END=$(( $(date +%s) + MAX )); E8=$(date -d "08:00" +%s); [ "$E8" -gt "$(date +%s)" ] || E8=$(date -d "tomorrow 08:00" +%s); [ "$END" -lt "$E8" ] || END=$E8
set +u; source "$CONDA/etc/profile.d/conda.sh"; conda activate env_isaaclab_src; set -u
export PYTHONPATH="$WT/source/mbrl:$UP/rsl_rl_rwm" PYTHONUNBUFFERED=1 WANDB_MODE=offline ACCEPT_EULA=Y OMNI_KIT_ACCEPT_EULA=YES PRIVACY_CONSENT=Y CUDA_VISIBLE_DEVICES=0
[[ "$(python -c 'import importlib.util as u; print(u.find_spec("mbrl").origin)')" == "$WT"/* ]] || { echo "RESTORE ERROR: mbrl is not the one of $WT"; exit 1; }
echo "RESTORE start $(date '+%F %H:%M') code $EXPECT, walker $(sha256sum "${CK[0]}"), stops at $(date -d @$END +%H:%M), GPU free $F MiB, memory $R MiB, out $O"

guard() {   # guard NAME command...: runs it in its own process group and ends that group when a limit is reached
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
  wait $p; local rc=$?
  echo "$name: exit $rc, $(( $(date +%s) - t0 )) s, hottest $max C"
  [ -z "$why" ] || { echo "RESTORE STOPPED in $name: $why. The finished recordings stay in $O"; exit 3; }
}
ALL=
for f in 0.30 1.0; do
  D=() V= SEED=7200; [ $f = 0.30 ] || SEED=7210
  for i in $(seq 1 "$PARTS"); do
    N=x${f}_$i
    guard "$N" python "$WT/$RL/go2_branch_record.py" --mode repeat --max-starts 200 --friction-scale $f --num_envs 256 --num_steps 2000 \
      --cmd_resample_s 10 --seed $((SEED + i)) --checkpoint "${CK[0]}" --headless --out "$O/$N"
    # the simulator's exit code is not reliable, so the result file decides
    grep -qs '"complete": true' "$O/$N/result.json" || { echo "RESTORE ERROR: $N did not finish"; tail -n 15 "$O/$N.log" | cut -c1-300; exit 1; }
    sed -n '/^==== go2_branch_record/,/^==== end/p' "$O/$N.log"
    D+=("$O/$N"); V=$(python "$WT/$RL/go2_branch_lib.py" verdict "${D[@]}") || { echo "RESTORE ERROR: no verdict"; exit 1; }
    echo "$i recording(s) of floor x$f together:"; echo "$V"
    [[ $V == *": TOO FEW"* ]] || break
  done
  ALL+=$(tail -n 1 <<< "$V")
done
case "$ALL" in *": FAIL"*) R=FAIL RC=4;; *": TOO FEW"*) R="NOT DECIDED" RC=5;; *) R=PASS RC=0;; esac
echo "RESTORE RESULT: $R"; echo "RESTORE END $(date +%H:%M) exit $RC -> $O"; exit $RC
