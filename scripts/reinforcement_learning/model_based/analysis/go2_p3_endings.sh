#!/usr/bin/env bash
# P3 (go2_p3_endings.py) on the real recordings: from the same 20 degree tilt, does the model fall or recover as the recording did?
# CPU, read only, no GPU. S=<checkout>/scripts/reinforcement_learning/model_based/analysis/go2_p3_endings.sh
#   CODE=<checkout> bash $S                          workstation container: known walkers, and walkers trained in the model. Runs after
#                                                    go2_signal_tests.sh, which put the approvals scripts in place
#   CODE=<checkout> bash $S laptop [RESTORE_FOLDER]  laptop: walkers 7101 / 7102 of the night (default: the newest restore folder), H24 only
#   CODE=<checkout> bash $S check [RESTORE_FOLDER]   laptop: only load and count these recordings
#   CODE=<checkout> bash $S merge ROWS.npz ROWS.npz  either machine, a few seconds: one table from the rows.npz of the two runs
# Writes one new folder: $CODE/logs/p2/p3_[MODE_]<UTC>/ (tests.log, endings.log, result/endings.json, endings.txt and rows.npz).
# Exit: 0 done; 1 the run ended with problems or failed; 8 tests failed; 9 a file, hash or folder is wrong (nothing was run).
set -u
stop() { echo "P3 STOP: $*"; exit 9; }
MODE=${1:-workstation}; [ $# = 0 ] || shift
WS=${WS:-/workspace} DISK=${DISK:-/mnt/UbuntuData/go2_sprint}   # other values only for a dry run
CODE=${CODE:-}
[ -n "$CODE" ] && CODE=$(cd "$CODE" 2>/dev/null && pwd) || stop "say where the code is: CODE=<checkout>"
AN=scripts/reinforcement_learning/model_based/analysis
if [ -x /isaac-sim/python.sh ]; then PY=${PY:-/isaac-sim/python.sh}; else PY=${PY:-$HOME/miniforge3/envs/env_isaaclab_src/bin/python}; fi
case $MODE in
  workstation) SUPER=$WS/Uncertainty-Aware-Robotic-World-Model-Go2 D=$WS/approvals/signal_tests T23=$WS/wt/t23
    RUN=logs/p2/t23_restored_1209_1136 FITS=logs/p2/t25_fitpair_1210_1423 NOM=logs/p2/t24_nominal_rec_1210_1103
    T28=${T28:-$WS/wt/t28/logs/p2/t28_retention_1215_1733} TESTS="15 passed, 1 skipped"
    LIB=$SUPER/upstream/rsl_rl_rwm NEEDS=("$T23/$RUN" "$T23/$FITS" "$T23/$NOM" "$T28" "$D") ;;
  laptop|check) UP=$(dirname "$(git -C "$CODE" rev-parse --path-format=absolute --git-common-dir)")/..   # <project>/<superrepo>/upstream
    D=$(realpath "$UP/../../t32_optimism") W=$DISK/from_workstation/Uncertainty-Aware-Robotic-World-Model-Go2/upstream/robotic_world_model/logs/p2
    R=${1:-$(ls -d "$DISK"/restore_[0-9]* 2>/dev/null | tail -1)} TESTS="13 passed, 3 skipped"
    [ -f "$R/report.txt" ] || stop "no restore folder with a report in $DISK (did the restore test run?)"
    grep -q "^RESTORE \(END\|STOPPED\|ERROR\)" "$R/report.txt" || stop "$R: the restore test has not ended"
    LIB=$CODE/source/mbrl:$(realpath "$UP")/rsl_rl_rwm NEEDS=("$D" "$W" "$R") ;;
  merge) [ $# -ge 2 ] || stop "merge needs the rows.npz files of two runs"
    for f in "$@"; do [ -f "$f" ] || stop "no file $f"; done
    LIB= NEEDS=() TESTS= ;;
  *) stop "unknown mode $MODE" ;;
esac
export CUDA_VISIBLE_DEVICES="" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
unset COPY_FALLS COPY_TOOLS                                  # that test compares with a file that is only on the laptop
export PYTHONPATH=$LIB OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}

echo "== 1. files ($(date -u +%FT%TZ))"
[ -x "$PY" ] || stop "no $PY"
for d in ${LIB//:/ } "${NEEDS[@]}"; do [ -d "$d" ] || stop "no folder $d"; done
(cd "$CODE/$AN" && printf '%s  %s\n' \
  72b0c03b5a0cce43fb7ed7ff987cf435646b6b10d2b89c62a74d851414dca179 go2_p3_endings.py \
  da5d17596dd37f57e591585184191fd71601c2ff7f87dff1000112e7844092d9 tests/test_go2_p3_endings.py \
  46fc1d09e46437006eb97ba8588a4cdf655f4b90a44302eba4cf31ac465b86d7 go2_signal_tests.py \
  0fc90211bdf8e89b6cd8eab457f842af95f3a8e3f536d8fb979b5e3f901e6c0d tests/test_go2_signal_tests.py \
  249f2db8b8b2bbf12ff407275189cc4069ec051efbb1d57fc8a60b0d29efe035 go2_t33_causal_ranking.py \
  9b1689aa5965e8c3096e137042fdfcac07e2c561fa18b927fb2c48c1e5383487 go2_t33_mechanism.py \
  bc04ed8f52da76f6d5e6d19b4c79585cf760b03e35248f79ed9970f7fda9aa15 go2_t10_perturb_check.py \
  c4bef2326ca0b22e5d1a98153e595f39051610031389e7755ff06fc7d4f013fb go2_t17_select.py | sha256sum --quiet -c) || stop "$CODE/$AN: wrong files"
# the same library files as the present tool (its own list)
(cd "$CODE/$AN/.." && git diff --quiet e69441f -- envs configs go2_d8_prepare.py go2_d8_launch.py go2_round0_prepare.py \
  go2_startup_prepare.py go2_study.py go2_t16_launch.py normalization_contract.py analysis/{analyse_transition_fidelity,c0_battery}.py \
  analysis/{e16_reward_check,fall_rate,go2_c0_check,go2_d2_qualify,go2_g0_gate,go2_g0_replay,policy_loop}.py \
  analysis/{pre_reset_transitions,replay_fall_paths,replay_wm_events}.py) \
  || stop "$CODE: the library files are not those of e69441f (or that commit is not in this checkout)"
[ "$MODE" != workstation ] || (cd "$D" && sha256sum --quiet -c) <<'F' || stop "$D: not the scripts that go2_signal_tests.sh put there"
59110dbf915fed074fd0f06b64647ebb49d8d8a8814a23b20f57889655535d5e  t23_replay.py
f2bafc6fa4620a47bcfefd226a9d10cc047344508b74c73e5f99ea9fde3dc283  t24_fall_replay.py
c5be5505ce792332d0ed2f913bafd6fbe6b8da7f20979344b39201e7a001f654  t25_score.py
26b1f3b73bd33e947360ab5724af89104b8cc72fb0002e02f52e47d61ac06358  t30_uncertainty_diag.py
7e41f5fac38c657d99f6ea3669a6b66f32651e397e4c127ba6df48b75bab2299  t31_rekap.py
6be723b24e1e95a6a18ac1633627a82f5117cbe907513afbcac8bfc0cd985647  t32_optimism.py
6eb151889a2da3e00eb3d4381476e86ec5f7ac190349acc90c576a148fcd088b  test_t24_fall_replay.py
e7e2bee61b47a5207d049dfd9af3f8d718bc10ffad65a9cbb6ae35ca77a7f8c5  test_t30_uncertainty_diag.py
F
O=$CODE/logs/p2/p3_$([ "$MODE" = workstation ] || echo "${MODE}_")$(date -u +%m%d_%H%M%S)
[ ! -e "$O" ] && mkdir -p "$O" || stop "$O exists or cannot be written"
echo "ok; out $O"

if [ "$MODE" != merge ]; then
  echo "== 2. tests on made-up data (about a minute)"
  T=; [ "$MODE" != workstation ] || T=$D                      # the end-to-end tests need the approvals scripts of the workstation
  (cd "$CODE" && SIGNAL_TOOLS=$T nice -n 10 "$PY" -m pytest -q -p no:cacheprovider -p no:typeguard $AN/tests/test_go2_p3_endings.py) > "$O/tests.log" 2>&1
  grep "^$TESTS" "$O/tests.log" || { tail -25 "$O/tests.log"; echo "P3 STOP: tests"; exit 8; }
fi

echo "== 3. $MODE, CPU; console log $O/endings.log"
case $MODE in
  workstation) cd "$T23"; ARGS=(--tools "$D" --run $RUN --fits $FITS --nominal $NOM --t28 "$T28") ;;
  merge) ARGS=(--merge "$@") ;;
  *) ARGS=(--tools "$D" --restore "$R" --h24 "$W/t16_horizon_1205_1533/h24/wm.pt" --norm "$W/t16_1203/prepare/data/go2_norm.npz")
    [ "$MODE" = laptop ] || ARGS+=(--check) ;;
esac
nice -n 10 "$PY" "$CODE/$AN/go2_p3_endings.py" --out "$O/result" "${ARGS[@]}" > "$O/endings.log" 2>&1
RC=$?
if [ -f "$O/result/endings.txt" ]; then cat "$O/result/endings.txt"; elif [ "$MODE" = check ]; then cat "$O/endings.log"; fi
tail -1 "$O/endings.log" | cut -c1-300
echo "P3 EXIT $RC ($(date -u +%H:%M) UTC); $O/result"
exit $RC
