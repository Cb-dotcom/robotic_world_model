#!/usr/bin/env bash
# Sprint tests A4 and A6 (go2_signal_tests.py) on the real recordings. Workstation container, CPU, read only, no GPU.
# Paste one line:   CODE=<folder> bash <folder>/scripts/reinforcement_learning/model_based/analysis/go2_signal_tests.sh
#   CODE = the checkout that holds this file (it was not pushed when this was written, so no path is known here).
# Writes one new folder: $CODE/logs/p2/signal_<UTC>/ (a4_t23, a6, a4_t32: .json and .txt; the console logs).
# Exit: 0 done; 1 a run ended with problems or failed; 8 tests failed; 9 a file, hash or folder is wrong (nothing was run).
set -u
stop() { echo "SIGNAL TESTS STOP: $*"; exit 9; }
WS=${WS:-/workspace} PY=${PY:-/isaac-sim/python.sh}          # defaults = the container; other values only for a dry run
CODE=${CODE:-}
[ -n "$CODE" ] || stop "say where the code is: CODE=<checkout with go2_signal_tests.py> bash $0"
CODE=$(cd "$CODE" 2>/dev/null && pwd) || stop "no folder CODE"
SUPER=$WS/Uncertainty-Aware-Robotic-World-Model-Go2 AN=scripts/reinforcement_learning/model_based/analysis D=$WS/approvals/signal_tests
T23=$WS/wt/t23 RUN=logs/p2/t23_restored_1209_1136 FITS=logs/p2/t25_fitpair_1210_1423 NOM=logs/p2/t24_nominal_rec_1210_1103
T32=$WS/wt/t32 LANES=logs/p2/t32_repeated_1218_1531/side_verify2/lanes_r1.json LANES_SHA=2266dccd653d
export CUDA_VISIBLE_DEVICES="" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$SUPER/upstream/rsl_rl_rwm OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}

echo "== 1. files ($(date -u +%FT%TZ))"
[ -x "$PY" ] || stop "no $PY"
for d in "$PYTHONPATH" "$T23/$RUN" "$T23/$FITS" "$T23/$NOM" "$T32"; do [ -d "$d" ] || stop "no folder $d"; done
[ -f "$T32/$LANES" ] || stop "no file $T32/$LANES"
[ "$(sha256sum "$T32/$LANES" | cut -c1-12)" = "$LANES_SHA" ] || stop "$LANES is not the logged manifest ($LANES_SHA)"
(cd "$CODE/$AN" && printf '%s  %s\n' \
  46fc1d09e46437006eb97ba8588a4cdf655f4b90a44302eba4cf31ac465b86d7 go2_signal_tests.py \
  0fc90211bdf8e89b6cd8eab457f842af95f3a8e3f536d8fb979b5e3f901e6c0d tests/test_go2_signal_tests.py \
  249f2db8b8b2bbf12ff407275189cc4069ec051efbb1d57fc8a60b0d29efe035 go2_t33_causal_ranking.py \
  9b1689aa5965e8c3096e137042fdfcac07e2c561fa18b927fb2c48c1e5383487 go2_t33_mechanism.py \
  bc04ed8f52da76f6d5e6d19b4c79585cf760b03e35248f79ed9970f7fda9aa15 go2_t10_perturb_check.py \
  c4bef2326ca0b22e5d1a98153e595f39051610031389e7755ff06fc7d4f013fb go2_t17_select.py | sha256sum --quiet -c) || stop "$CODE/$AN: wrong files"
# every library file that the tool imports, not only the ones it names
(cd "$CODE/$AN/.." && git diff --quiet e69441f -- envs configs go2_d8_prepare.py go2_d8_launch.py go2_round0_prepare.py \
  go2_startup_prepare.py go2_study.py go2_t16_launch.py normalization_contract.py analysis/{analyse_transition_fidelity,c0_battery}.py \
  analysis/{e16_reward_check,fall_rate,go2_c0_check,go2_d2_qualify,go2_g0_gate,go2_g0_replay,policy_loop}.py \
  analysis/{pre_reset_transitions,replay_fall_paths,replay_wm_events}.py) \
  || stop "$CODE: the library files are not those of e69441f (or that commit is not in this checkout)"
git -C "$SUPER" fetch -q origin approvals || stop "git fetch of approvals failed"
mkdir -p "$D" || stop "cannot write $D"
while read -r h f; do
  git -C "$SUPER" show "origin/approvals:approvals/$f" > "$D/$f" || stop "approvals/$f is missing"
  echo "$h  $D/$f" | sha256sum --quiet -c || stop "approvals/$f changed"
done <<'F'
59110dbf915fed074fd0f06b64647ebb49d8d8a8814a23b20f57889655535d5e t23_replay.py
f2bafc6fa4620a47bcfefd226a9d10cc047344508b74c73e5f99ea9fde3dc283 t24_fall_replay.py
c5be5505ce792332d0ed2f913bafd6fbe6b8da7f20979344b39201e7a001f654 t25_score.py
26b1f3b73bd33e947360ab5724af89104b8cc72fb0002e02f52e47d61ac06358 t30_uncertainty_diag.py
7e41f5fac38c657d99f6ea3669a6b66f32651e397e4c127ba6df48b75bab2299 t31_rekap.py
6be723b24e1e95a6a18ac1633627a82f5117cbe907513afbcac8bfc0cd985647 t32_optimism.py
6eb151889a2da3e00eb3d4381476e86ec5f7ac190349acc90c576a148fcd088b test_t24_fall_replay.py
e7e2bee61b47a5207d049dfd9af3f8d718bc10ffad65a9cbb6ae35ca77a7f8c5 test_t30_uncertainty_diag.py
F
O=$CODE/logs/p2/signal_$(date -u +%m%d_%H%M%S)
[ ! -e "$O" ] && mkdir -p "$O" || stop "$O exists or cannot be written"
echo "ok; out $O"

echo "== 2. tests on made-up data (a few minutes)"
(cd "$CODE" && SIGNAL_TOOLS=$D "$PY" -m pytest -q -p no:cacheprovider -p no:typeguard $AN/tests/test_go2_signal_tests.py) > "$O/tests.log" 2>&1
grep -q "^13 passed" "$O/tests.log" || { tail -25 "$O/tests.log"; echo "SIGNAL TESTS STOP: tests"; exit 8; }
grep "^13 passed" "$O/tests.log"

echo "== 3. real recordings, CPU; console logs in $O"
RC=0
go() {  # name, folder, arguments; recorded paths are relative to the folder
  local n=$1 cwd=$2 t=${1%%_*}; shift 2
  (cd "$cwd" && "$PY" "$CODE/$AN/go2_signal_tests.py" "$t" --tools "$D" --out "$O/$n" "$@") > "$O/$n.log" 2>&1
  local c=$?
  echo "-- $n: $(tail -1 "$O/$n.log" | cut -c1-300) (exit $c)"
  [ "$c" -eq 0 ] || RC=1
}
go a4_t23 "$T23" --run $RUN --fits $FITS --nominal $NOM
grep -E -A1 "^(nominal|x0.30) H24 k=16" "$O/a4_t23.log" | grep -v "^--$"
go a4_t32 "$T32" --manifest $LANES
grep -E -A1 "^nominal own model k=16" "$O/a4_t32.log"
go a6 "$T23" --run $RUN --fits $FITS --nominal $NOM
sed -n '/^noise size/,/^A6 heads/p' "$O/a6.log" | grep -v "^A6 heads"
echo "== RESULT"
grep -hE "^A4 (MAIN|SECOND)|^A6 (heads|noise|distance|sigma)|^Known|^PROBLEM" "$O"/a4_t23.log "$O"/a4_t32.log "$O"/a6.log
echo "SIGNAL TESTS EXIT $RC ($(date -u +%H:%M) UTC); full tables: $O/*/*.txt"
exit $RC
