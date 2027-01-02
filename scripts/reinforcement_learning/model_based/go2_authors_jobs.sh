#!/usr/bin/env bash
# The authors' recipe on H24's old data (RULE-authors-recipe.md, orders 17.96 C). Started by go2_queue.sh only. One paste is one fit; the next one needs a new paste after the reading on the laptop.
#   check      processor: tensordict, the authors' public code, every input, the tests
#   prep       processor: the folder with exactly the 2,660 old files, and these rows for the fit
#   fit SEED   8521 | 8522 | 8523: the fit (goes on from its last save), then the model in our format and our stop calibration, both on the processor
# Exit: 0 done; 1 error; 2 refused; 3 too slow, the advisor decides.
set -uo pipefail
refuse() { echo "REFUSED: $*"; exit 2; }
fail() { echo "ERROR: $*"; exit 1; }
[ -n "${QUEUE_JOB:-}" ] || refuse "this file is started by go2_queue.sh only"
WS=${WS:-/workspace} PY=${PY:-/isaac-sim/python.sh} JOB=${1:-} SEED=${2:-}
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd); MB=$CODE/scripts/reinforcement_learning/model_based AN=$CODE/scripts/reinforcement_learning/model_based/analysis
UP=$WS/Uncertainty-Aware-Robotic-World-Model-Go2/upstream; RSL=$UP/rsl_rl_rwm P2=$UP/robotic_world_model/logs/p2 THEIRS=$WS/wt/authors-rsl F=$CODE/logs/p2/authors
NORM=$P2/t16_1203/prepare/data/go2_norm.npz CAL=$P2/a4_d1_cal3/probe.npz OLD=$WS/wt/w6/logs/p2/w6_pools/w6a
[ "$(git -C "$RSL" rev-parse --short=12 HEAD)" = 6b4eaf6ed352 ] && [ -z "$(git -C "$RSL" status --porcelain --untracked-files=no)" ] || refuse "rsl_rl_rwm is not a clean 6b4eaf6ed352"
[ "$(git -C "$THEIRS" rev-parse HEAD)" = 611be01fd3796b6ab4b42775f016343e5df68c84 ] && [ -z "$(git -C "$THEIRS" status --porcelain --untracked-files=no)" ] || refuse "the authors' code is not a clean 611be01"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True KIT=/isaac-sim/kit/extscore/omni.client.lib
ours() { PYTHONPATH="$KIT:$RSL:$CODE/source/mbrl" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} nice -n 10 "$PY" "$@"; }
aside() { local f; for f in "$@"; do [ ! -e "$f" ] || mv -T "$f" "$f.unfinished_$(date -u +%m%d_%H%M%S)" || exit 1; done; }
mkdir -p "$F"; cd "$F" || exit 1
case $JOB in
check)
  g=$(df -BG --output=avail "$CODE" | tr -dc 0-9); [ "${g:-0}" -ge "${DISK:-20}" ] || fail "only ${g:-0} GB of disk free"
  for f in "$NORM" "$CAL" "$OLD/new.json"; do [ -f "$f" ] || fail "$f is not there"; done
  ours -c "import tensordict, torch; print('tensordict', tensordict.__version__, 'torch', torch.__version__)" || fail "tensordict is not in this container. Nothing was installed; tell the advisor"
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 AUTHORS_RSL=$THEIRS ours -m pytest -q -p no:cacheprovider "$AN/tests/test_go2_authors_fit.py" "$AN/tests/test_go2_authors_read.py" > "$F/tests.log" 2>&1; R=$?; tail -n 3 "$F/tests.log"
  [ $R = 0 ] && ! tail -n 1 "$F/tests.log" | grep -q skipped || fail "a test failed or was skipped";;
prep)
  [ -f "$F/prep.ok" ] || { aside "$F/old_pool" "$F/old.npz"; ours "$MB/go2_authors_fit.py" oldpool --pool "$OLD" --out "$F/old_pool" && ours "$MB/go2_authors_fit.py" data --pool "$F/old_pool" --out "$F/old.npz" || fail "the old rows are not as planned"; touch "$F/prep.ok"; };;
fit)
  [[ $SEED =~ ^852[123]$ ]] || refuse "seed '$SEED'"; [ -f "$F/prep.ok" ] || fail "prep is not done"; O=$F/s$SEED
  if [ ! -f "$O/record.json" ]; then
    [ -f "$O/state.pt" ] || aside "$O"; L=$F/fit_s${SEED}_$(date -u +%m%d_%H%M%S).log; echo "== fit $SEED, log $L"
    PYTHONPATH="$THEIRS:$KIT" CUDA_VISIBLE_DEVICES=0 "$PY" "$MB/go2_authors_fit.py" fit --data "$F/old.npz" --rsl "$THEIRS" --seed "$SEED" --out "$O" --device cuda:0 > "$L" 2>&1; R=$?
    grep -h "^TIME\|^GOES ON\|^TOO SLOW" "$L"
    [ $R != 3 ] || { echo "TOO SLOW IS NOT AN ERROR: over 6 h for one fit. Do not start it again; the advisor decides"; exit 3; }
    [ $R = 0 ] && [ -f "$O/record.json" ] || { tail -n 8 "$L" | cut -c1-300; fail "the fit $SEED did not finish; the next start goes on from its last save"; }
  fi
  if [ ! -f "$O/stop/ok" ]; then
    aside "$O/wm.pt" "$O/stop"; echo "== our format and the stop calibration, $SEED"
    ours "$MB/go2_authors_fit.py" export --fit "$O" --norm "$NORM" --out "$O/wm.pt" && ours "$MB/go2_authors_fit.py" stop --wm "$O/wm.pt" --pool "$F/old_pool" --norm "$NORM" --calibration "$CAL" --out "$O/stop" --device cpu > "$O/stop.log" 2>&1 || { tail -n 4 "$O/stop.log"; fail "export or stop calibration of $SEED"; }
    tail -n 1 "$O/stop.log"; touch "$O/stop/ok"
  fi;;
*) refuse "job '$JOB' (check | prep | fit SEED)";;
esac
echo "AUTHORS JOB DONE: $JOB $SEED"
