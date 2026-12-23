#!/usr/bin/env bash
# P2 (go2_p2_new_ground.py) on the real recordings: is the gain of the signals over motion larger in the model that does not know the walkers?
# Workstation container, CPU, read only, no GPU. Runs after go2_signal_tests.sh, which put the approvals scripts in place. Paste one line:
#   CODE=<checkout> bash <checkout>/scripts/reinforcement_learning/model_based/analysis/go2_p2_new_ground.sh
# Writes one new folder: $CODE/logs/p2/p2_<UTC>/ (tests.log, new_ground.log, result/new_ground.json and .txt).
# Exit: 0 done; 1 the run ended with problems or failed; 8 tests failed; 9 a file, hash or folder is wrong (nothing was run).
set -u
stop() { echo "P2 STOP: $*"; exit 9; }
WS=${WS:-/workspace} PY=${PY:-/isaac-sim/python.sh}          # defaults = the container; other values only for a dry run
CODE=${CODE:-}
[ -n "$CODE" ] && CODE=$(cd "$CODE" 2>/dev/null && pwd) || stop "say where the code is: CODE=<checkout>"
SUPER=$WS/Uncertainty-Aware-Robotic-World-Model-Go2 AN=scripts/reinforcement_learning/model_based/analysis D=$WS/approvals/signal_tests
T23=$WS/wt/t23 RUN=logs/p2/t23_restored_1209_1136 FITS=logs/p2/t25_fitpair_1210_1423 NOM=logs/p2/t24_nominal_rec_1210_1103
D6B=logs/p2/a4_d6b_1123
D6B_NORM=logs/p2/a4_d2_1121/data/go2_norm.npz
export CUDA_VISIBLE_DEVICES="" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$SUPER/upstream/rsl_rl_rwm OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}

echo "== 1. files ($(date -u +%FT%TZ))"
[ -x "$PY" ] || stop "no $PY"
for d in "$PYTHONPATH" "$T23/$RUN" "$T23/$FITS" "$T23/$NOM" "$T23/$D6B" "$D"; do [ -d "$d" ] || stop "no folder $d"; done
(cd "$CODE/$AN" && printf '%s  %s\n' \
  a013724474795cf9a4c32feaafd0e0350ee5785f6be247e65465a812237907fb go2_p2_new_ground.py \
  43221b944622f79d3c60133159bd1470e82bbfc2914db89eadf0cdbb7c934d38 tests/test_go2_p2_new_ground.py \
  f3176d365d2f40e75ccd2f7dd23f84643b7e4551b2dae923b47a347adab05aea go2_signal_window.py \
  008113cd91d96d1dfe2425579e77c37cd81187a07408a8301f48790a9e534ae6 tests/test_go2_signal_window.py \
  a7ad364b5886c9bd3f2ef25718911ead2d56fa3e77f20406b46f3c84c708e78e go2_signal_command.py \
  b6cf082d01e924813702b96ae3baf80dd2115975db08e56c77b1cca20959d255 tests/test_go2_signal_command.py \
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
(cd "$D" && sha256sum --quiet -c) <<'F' || stop "$D: not the scripts that go2_signal_tests.sh put there"
59110dbf915fed074fd0f06b64647ebb49d8d8a8814a23b20f57889655535d5e  t23_replay.py
f2bafc6fa4620a47bcfefd226a9d10cc047344508b74c73e5f99ea9fde3dc283  t24_fall_replay.py
c5be5505ce792332d0ed2f913bafd6fbe6b8da7f20979344b39201e7a001f654  t25_score.py
26b1f3b73bd33e947360ab5724af89104b8cc72fb0002e02f52e47d61ac06358  t30_uncertainty_diag.py
7e41f5fac38c657d99f6ea3669a6b66f32651e397e4c127ba6df48b75bab2299  t31_rekap.py
6be723b24e1e95a6a18ac1633627a82f5117cbe907513afbcac8bfc0cd985647  t32_optimism.py
6eb151889a2da3e00eb3d4381476e86ec5f7ac190349acc90c576a148fcd088b  test_t24_fall_replay.py
e7e2bee61b47a5207d049dfd9af3f8d718bc10ffad65a9cbb6ae35ca77a7f8c5  test_t30_uncertainty_diag.py
F
O=$CODE/logs/p2/p2_$(date -u +%m%d_%H%M%S)
[ ! -e "$O" ] && mkdir -p "$O" || stop "$O exists or cannot be written"
echo "ok; out $O"

echo "== 2. tests on made-up data (about a minute)"
(cd "$CODE" && SIGNAL_TOOLS=$D nice -n 10 "$PY" -m pytest -q -p no:cacheprovider -p no:typeguard $AN/tests/test_go2_p2_new_ground.py) > "$O/tests.log" 2>&1
grep "^4 passed" "$O/tests.log" || { tail -25 "$O/tests.log"; echo "P2 STOP: tests"; exit 8; }

echo "== 3. real recordings, CPU; console log $O/new_ground.log"
(cd "$T23" && nice -n 10 "$PY" "$CODE/$AN/go2_p2_new_ground.py" --tools "$D" --out "$O/result" --run $RUN --fits $FITS --nominal $NOM --d6b $D6B --d6b-norm $D6B_NORM) > "$O/new_ground.log" 2>&1
RC=$?
[ -f "$O/result/new_ground.txt" ] && cat "$O/result/new_ground.txt"
tail -1 "$O/new_ground.log" | cut -c1-300
echo "P2 EXIT $RC ($(date -u +%H:%M) UTC); $O/result"
exit $RC
