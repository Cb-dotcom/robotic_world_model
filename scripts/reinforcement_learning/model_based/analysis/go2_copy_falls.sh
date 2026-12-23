#!/usr/bin/env bash
# A1 / A2a / A3 (#23): can the models copy the falls they were trained on? Workstation container, CPU only, read only except
# for a new folder logs/p2/copy_falls_<UTC>/ under $WT. Design, limits and readings: docstring of go2_copy_falls.py.
#   bash <this worktree>/scripts/reinforcement_learning/model_based/analysis/go2_copy_falls.sh MODE
#   MODE: check   files, hashes and tests, nothing scored
#         a3      + falls by episode length (about a minute)
#         a1      + a3 (table in the folder only), the T26 self-check and the replay of the training and withheld falls
#         memory  + 2,000 updates on 128 falls, CPU, then the same replay. FORECAST=24 (default) or 8; LR, FALLS, SEED
# Exit: 0 OK; 1 bad input; 3 a check against old numbers failed, no result; 8 tests failed; 9 wrong files or worktree.
set -u
MODE=${1:-}
case "$MODE" in check|a3|a1|memory) ;; *) sed -n 4,9p "$0"; exit 9;; esac
FORECAST=${FORECAST:-24} LR=${LR:-1e-3} FALLS=${FALLS:-128} SEED=${SEED:-0}
case "$FORECAST" in 24|8) ;; *) echo "STOP: FORECAST is 24 or 8"; exit 9;; esac
HERE=$(cd "$(dirname "$0")" && pwd) MB=$(dirname "$(cd "$(dirname "$0")" && pwd)")
CODE=$(git -C "$HERE" rev-parse --show-toplevel) || exit 9
WT=${WT:-/workspace/wt/t23} SUPER=${SUPER:-/workspace/Uncertainty-Aware-Robotic-World-Model-Go2} PY=${PY:-/isaac-sim/python.sh}
D=${TOOLS:-/workspace/approvals/copy_falls}
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$SUPER/upstream/rsl_rl_rwm GO2_COPY_TOOLS=$D
same() { printf '%s  %s\n' "$1" "$2" | sha256sum -c --status 2>/dev/null || { echo "STOP: missing or not the recorded file (${1:0:12}): $2"; exit 9; }; }
starts() { [ -f "$2" ] && [[ "$(sha256sum < "$2")" == "$1"* ]] || { echo "STOP: missing or not the recorded file ($1): $2"; exit 9; }; }

echo "== 1. files ($(date -u +%FT%TZ))"
git -C "$SUPER" fetch -q origin approvals || { echo "STOP: cannot fetch the approvals branch"; exit 9; }
mkdir -p "$D" || exit 9
while read -r h f; do
  git -C "$SUPER" show "origin/approvals:approvals/$f" > "$D/$f" || exit 9
  same "$h" "$D/$f"
done <<'PINS'
3c0d4d243afe096742281b83e066353495a3e3a357fd15d24bd83fc96e99c200 t26_horizon_replay.py
c5be5505ce792332d0ed2f913bafd6fbe6b8da7f20979344b39201e7a001f654 t25_score.py
0059c3b1496c279b1811417c5826c31db3721a81fbb17183a26ca1b5d6e8da12 t25_coverage.py
f2bafc6fa4620a47bcfefd226a9d10cc047344508b74c73e5f99ea9fde3dc283 t24_fall_replay.py
6eb151889a2da3e00eb3d4381476e86ec5f7ac190349acc90c576a148fcd088b test_t24_fall_replay.py
59110dbf915fed074fd0f06b64647ebb49d8d8a8814a23b20f57889655535d5e t23_replay.py
PINS
same 2d73aab1ff55962babdf0ee268eef97488d610017b93add72819780a684c5e38 "$HERE/go2_copy_falls.py"
same 5680be81df59bfcaef9fb90477d0363c29694badd621805b7a5b617647c8b1ce "$HERE/tests/test_go2_copy_falls.py"
same fb811f131e8748c5e97c15908a9dacba80345e145365f482016d61349da95ef3 "$MB/go2_t16_horizon_pilot.py"
cd "$WT" || exit 9
H=$(git rev-parse HEAD)
case "$H" in 1726687*|280c0ae*) ;; *) echo "STOP: $WT is at ${H:0:7}, expected 1726687 or 280c0ae"; exit 9;; esac
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "STOP: $WT has tracked changes"; exit 9; }
T26=logs/p2/t26_horizon_1210_230653/horizon.json
same 8c7601c7593daa682eb6ed34d5d2ea2baceaced5220b0c74b285be9446b58da1 "$T26"
starts 440558653bac logs/p2/t16_1203/retrain/run/t16s_wm_seed2.pt
starts 379d11fc16f5 logs/p2/t16_1203/prepare/data/go2_norm.npz
starts 179a3310228c logs/p2/t16_horizon_1205_1533/h8/wm.pt
starts 7393a4f2b1d6 logs/p2/t16_horizon_1205_1533/h24/wm.pt
for f in logs/p2/t23_restored_1209_1136/{launch_manifest.json,status/prepare.json,prepare/r1/data/manifest.json} logs/p2/t25_fitpair_1210_1423/{fits.json,score_1210_1638/score.json} \
         logs/p2/t24_nominal_rec_1210_1103/{UR6001_f1.0_s951,UR6003_f1.0_s952}/rec.npz /workspace/wt/t28/logs/p2/t28_retention_1215_1733/status/{prepare,retrain}.json \
         /workspace/wt/t32/logs/p2/t32_repeated_1218_1531/r1/status/{prepare,retrain}.json; do
  [ "$MODE" = a3 ] || [ -f "$f" ] || { echo "STOP: no file $f"; exit 9; }
done
echo "ok: code $(git -C "$CODE" rev-parse --short HEAD), data worktree ${H:0:7}; the tool checks the other hashes against the runs' own records"

echo "== 2. tests (synthetic data, a few minutes)"
L=$(mktemp)
(cd "$CODE" && nice -n 10 "$PY" -m pytest -q -p no:cacheprovider -p no:typeguard "$HERE/tests/test_go2_copy_falls.py") > "$L" 2>&1
grep "^9 passed" "$L" || { tail -30 "$L"; echo "STOP: tests ($L)"; exit 8; }
[ "$MODE" = check ] && { echo "CHECK OK, nothing scored"; exit 0; }

O=logs/p2/copy_falls_$(date -u +%m%d_%H%M%S)
mkdir "$O" || exit 9
run() {  # run NAME tool-arguments: the full log goes to the folder, the short result to the screen
  local n=$1 rc; shift
  nice -n 10 "$PY" "$HERE/go2_copy_falls.py" "$@" --tools "$D" --out "$O/$n" > "$O/$n.log" 2>&1; rc=$?
  [ $rc = 0 ] || ! grep -q " STOP, no result: " "$O/$n.log" || rc=3        # python.sh turns every non-zero exit into 1
  [ $rc = 0 ] || { { tail -15 "$O/$n.log"; echo "EXIT $rc ($WT/$O/$n.log)"; } >&2; exit $rc; }
  sed '/^---- per walker/,$d' "$O/$n/$1.txt"
}
echo "== 3. $MODE -> $WT/$O"
case "$MODE" in
  a3) run a3 a3;;
  a1) run a3 a3 > /dev/null; run a1 a1 --t26 "$T26";;
  memory)
    run memory pool --falls "$FALLS" --seed "$SEED"
    M=$O/memory
    ln -s "$MB/go2_t16_horizon_pilot.py" "$O/memory_fit.py"      # queued GPU launches (T34, T37) wait for any process with the pilot's name
    nice -n 10 "$PY" "$O/memory_fit.py" --data "$M/segments" --startup-segments "$M/startup.json" --norm logs/p2/t16_1203/prepare/data/go2_norm.npz \
      --init logs/p2/t16_horizon_1205_1533/h24/wm.pt --output "$M/wm.pt" --forecast "$FORECAST" --eligible-forecast "$FORECAST" --startup-forecast 8 \
      --iterations 100 --num-mini-batches 20 --mini-batch-size 256 --lr "$LR" --seed "$SEED" --log-interval 5 --device cpu > "$O/fit.log" 2>&1 \
      || { tail -15 "$O/fit.log"; echo "EXIT 1 ($WT/$O/fit.log)"; exit 1; }
    run score memory --memory "$M" --wm "$M/wm.pt";;
esac
echo "COPY FALLS $MODE EXIT 0 ($(date -u +%H:%M) UTC); full tables in $WT/$O"
