#!/usr/bin/env bash
# A1 and A2 (c10_abuse_a1a2.py: question, readings, open points). Workstation container, CPU only, 8 threads, low priority.
# Run one mode at a time; read a1 before a2 is started:
#   CODE=<checkout> bash <checkout>/scripts/reinforcement_learning/model_based/analysis/c10_abuse_a1a2.sh check
#   CODE=<checkout> bash .../c10_abuse_a1a2.sh a1
#   CODE=<checkout> A1=<folder printed by a1> bash .../c10_abuse_a1a2.sh a2
# Writes one new folder: $CODE/logs/p2/abuse_<mode>_<UTC>/ (tests.log, run.log, result/).
# Exit: 0 done; 1 the run failed; 3 no result (1701 and 2004 do not repeat the old values); 8 tests failed;
# 9 a file, hash, mode or folder is wrong (nothing was run).
set -u
stop() { echo "ABUSE STOP: $*"; exit 9; }
WS=${WS:-/workspace} PY=${PY:-/isaac-sim/python.sh}          # defaults = the container; other values only for a dry run
MODE=${1:-}
case "$MODE" in check|a1|a2) ;; *) stop "mode must be check, a1 or a2" ;; esac
CODE=${CODE:-}
[ -n "$CODE" ] && CODE=$(cd "$CODE" 2>/dev/null && pwd) || stop "say where the code is: CODE=<checkout>"
UP=$WS/Uncertainty-Aware-Robotic-World-Model-Go2/upstream AN=scripts/reinforcement_learning/model_based/analysis
ROOT=$UP/robotic_world_model
export CUDA_VISIBLE_DEVICES="" WANDB_MODE=offline PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$UP/rsl_rl_rwm OMP_NUM_THREADS=8

echo "== 1. files ($(date -u +%FT%TZ)), mode $MODE"
[ -x "$PY" ] || stop "no $PY"
for d in "$PYTHONPATH" "$ROOT"; do [ -d "$d" ] || stop "no folder $d"; done
(cd "$CODE/$AN" && sha256sum --quiet -c) <<'F' || stop "$CODE/$AN: wrong files"
041bc20c987439d6af09bb0801d6b4b709973b69ff30facdc0bee083ebb916a6  c10_abuse_a1a2.py
6950c03e6989460295b3ceaa95da26bdb4a7d94ed08705fa659aba693d459ca3  tests/test_c10_abuse_a1a2.py
a99ca180c9cba58256eb78912f7c37d8cde2c4aaa1999f761bb1913964e9562f  c10_optimism_gap.py
988944840258dccdb45500fc1a17f8bf01d3622504ef2e29b9fc46541aba3316  tests/test_c10.py
F
(cd "$CODE/$AN/.." && git diff --quiet e69441f -- envs configs train.py policy_training.py termination_rule.py \
  normalization_contract.py run_provenance.py analysis/pre_reset_transitions.py) \
  || stop "$CODE: the library files are not those of e69441f (or that commit is not in this checkout)"
ARGS=()
if [ "$MODE" = a2 ]; then
  A1=${A1:-}
  [ -n "$A1" ] && [ -s "$A1/result/a1.json" ] || stop "a2 needs A1=<folder of the finished a1>"
  ARGS=(--a1 "$(cd "$A1" && pwd)/result/a1.json")
fi
O=$CODE/logs/p2/abuse_${MODE}_$(date -u +%m%d_%H%M%S)
[ ! -e "$O" ] && mkdir -p "$O" || stop "$O exists or cannot be written"
[ "$MODE" = check ] || ARGS+=(--out "$O/result")
echo "ok; out $O"

echo "== 2. tests on made-up data"
(cd "$CODE" && nice -n 10 "$PY" -m pytest -q -p no:cacheprovider $AN/tests/test_c10.py $AN/tests/test_c10_abuse_a1a2.py) > "$O/tests.log" 2>&1
grep "^7 passed" "$O/tests.log" || { tail -25 "$O/tests.log"; echo "ABUSE STOP: tests"; exit 8; }

echo "== 3. $MODE, CPU; console log $O/run.log"
(cd "$ROOT" && nice -n 10 "$PY" "$CODE/$AN/c10_abuse_a1a2.py" "$MODE" "${ARGS[@]}") > "$O/run.log" 2>&1
RC=$?
grep -E '^\[a1a2\]|^A1A2 NO RESULT' "$O/run.log"
if [ $RC -eq 0 ]; then
  if [ "$MODE" = check ]; then grep '^OLD VALUES REPEATED' "$O/run.log" || RC=1; else cat "$O/result/$MODE.txt" || RC=1; fi
elif grep -q '^A1A2 NO RESULT' "$O/run.log"; then RC=3
else RC=1; tail -5 "$O/run.log"; fi
echo "ABUSE $MODE EXIT $RC ($(date -u +%H:%M) UTC); $O"
exit $RC
