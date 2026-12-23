#!/usr/bin/env bash
# Order 14.4 (go2_fresh_data.py): does fresh data of the present walker repair its falls? Workstation container, CPU only, read only.
#   CODE=<checkout> bash <checkout>/scripts/reinforcement_learning/model_based/analysis/go2_fresh_data.sh
# Writes $WS/approvals/fresh_data (the pinned approvals scripts) and one new folder $CODE/logs/p2/fresh_data_<UTC>/:
# tests.log, run.log, result/fresh_data.txt and result/fresh_data.json. The last lines printed here are the whole result.
# Exit: 0 done; 2 refused (a file, record or hash is not what it must be); 3 a check inside the tool failed; 1 any other failure;
# 8 tests failed; 9 a file, hash or folder is wrong (nothing was run). No number is printed unless it is 0.
set -u
stop() { echo "FRESH DATA STOP: $*"; exit 9; }
WS=${WS:-/workspace} PY=${PY:-/isaac-sim/python.sh} CODE=${CODE:-}                # WS and PY: other values only for a dry run
[ -n "$CODE" ] && CODE=$(cd "$CODE" 2>/dev/null && pwd) || stop "say where the code is: CODE=<checkout>"
SUPER=$WS/Uncertainty-Aware-Robotic-World-Model-Go2 D=$WS/approvals/fresh_data MB=$CODE/scripts/reinforcement_learning/model_based
AN=scripts/reinforcement_learning/model_based/analysis
export CUDA_VISIBLE_DEVICES="" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$SUPER/upstream/rsl_rl_rwm OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}

echo "== 1. files ($(date -u +%FT%TZ))"
[ -x "$PY" ] || stop "no $PY"
[ -d "$PYTHONPATH" ] || stop "no folder $PYTHONPATH"
# the hashes go through stdin: waiting scripts search the command lines of all processes for names of other scripts
(cd "$MB" && sha256sum --quiet -c) <<'F' || stop "$MB: wrong files"
aab2ad3f2c6a9038e8c07cf337f5121d26b6cf5986bc7ea78ab47d592a72956f  analysis/analyse_transition_fidelity.py
c80679e8f201f4511a1f48a3270488d9f55533ade78b9448dfaf2e2090504ef0  analysis/c0_battery.py
e238657c3ead5a7da25ff374d7bcfe753e0326c6b3719bc8b2d6038fc06efa97  analysis/e16_reward_check.py
893e9f97cdcd3da7e71cf5398cebc37a50cbab713a0fbce5e334ec832a928094  analysis/fall_rate.py
d2b72dac88b98fb34b36133fb7c962657ae76eea3fe099ad1ce49f6ac56f2fe1  analysis/go2_c0_check.py
c0a8f1ac109271c2c1eec66fe86d0a960b59034ede6c3bdaa7bbfdfa4726ff1d  analysis/go2_c0m.py
e22c64e5773edd1efe25fe06383a639790f973932d0c864fae565205a843a996  analysis/go2_copy_falls.py
134d1a0fa063116ed96ea2d3b9363702f69faac7bd3f3e646b363a091926f0df  analysis/go2_d2_qualify.py
961031c3ebeea731867e07ad2b9b27d0839f7865ba1dfd7cfb1c72e1697c3e69  analysis/go2_fresh_data.py
223a348b0f9c39e81ef12daca443ed4fbf170f84fad1a3ad73e9cdd5e7d719e7  analysis/go2_g0_gate.py
14b3f1b4a3b538c04a086b0a01053eb9d556b8682d09c1417011c3134ca25637  analysis/go2_g0_replay.py
f79b643f966f88ded9b1882e6ff5a52e4b434c3c9400f3a3f2d4cda752b303ac  analysis/go2_p3_endings.py
46fc1d09e46437006eb97ba8588a4cdf655f4b90a44302eba4cf31ac465b86d7  analysis/go2_signal_tests.py
bc04ed8f52da76f6d5e6d19b4c79585cf760b03e35248f79ed9970f7fda9aa15  analysis/go2_t10_perturb_check.py
c4bef2326ca0b22e5d1a98153e595f39051610031389e7755ff06fc7d4f013fb  analysis/go2_t17_select.py
249f2db8b8b2bbf12ff407275189cc4069ec051efbb1d57fc8a60b0d29efe035  analysis/go2_t33_causal_ranking.py
9b1689aa5965e8c3096e137042fdfcac07e2c561fa18b927fb2c48c1e5383487  analysis/go2_t33_mechanism.py
a53524397819552d620c3edbfb9b9fd70d5d7503aa030d6f4321dbe17ce36b12  analysis/policy_loop.py
6305c57eb23f1cd84ccfaac40b102d74317ddd92e499bea2bf92ab8cf8e877aa  analysis/pre_reset_transitions.py
737cc17163313c1c91f7469892f165a83c2b7452f8957a7565dadf65de10c449  analysis/replay_fall_paths.py
38c9eadd0c767f237eb0b9099fadf35d54f0c9a5f5548114f870a884b5841543  analysis/replay_wm_events.py
07836ddff380b977ed247b3fa6bffe60212bb4244ac8173ef1b4013f6a3a6dbd  analysis/tests/test_go2_fresh_data.py
106254ac950367a131d3ae9ef92235cb050837d9a7aa300a25dc42989a1f9f32  analysis/tests/test_go2_p3_endings.py
0fc90211bdf8e89b6cd8eab457f842af95f3a8e3f536d8fb979b5e3f901e6c0d  analysis/tests/test_go2_signal_tests.py
904df9d09b46c5d948944d2bfd91ce93b96931b974502fca2c8a80ce8e767897  configs/anymal_d_flat_cfg.py
d33440cd3232ef5ecdc598ef81ab8fbdd501c264db3268fffbf36261437d0499  configs/base_cfg.py
f7c8a1d220762dfd42e549009d37a99aa182538fb25ec4e1dfec85f34bc142a1  configs/go2_flat_cfg.py
03d7fc9efcc18e6e4d5d5e71d66a80aa34de68b60890fe05af11829366d212eb  configs/__init__.py
04b062238ee328c3d7a80406adc8bc7e29be6b7de6d7eb13ece9f760a8cc2092  envs/anymal_d_flat.py
3544637101cf95f610f8faf715ddaf0549701826396d6cd4e86ec914c535aaaa  envs/base.py
021403df92052d03f78d408d6c360e3bf44d31c792da1fea2552af603d87fbbf  envs/go2_flat.py
3fc51d749806a9a3cf1edccb4b78eb0b51a962ee78ed9f8147858d8ac6bb1448  envs/go2_kinematics.py
0121687dfacfed829d4e953b3084f7c13f45a3de4ac0bd8cf0ac8e854999dc2f  envs/__init__.py
633c56af44254a78934dc0c8f00db02190480cb066644c9043d08cfecd3af4a4  go2_d8_launch.py
7f4c3cf9193edf43159d36a2990ee9aedc8bf6038a7b6bfd94a83f27eac19d68  go2_d8_prepare.py
87c5241674e985cab50bc4d77e4cae16833c0e6a871169064888c88581ef9505  go2_multistage_prepare.py
0135e0fcbe5c07cb974401a75255ac998a5bceefb62897630346172f749b17b3  go2_round0_prepare.py
02cad768763780db7209bb15a2c16c01bd1c4eaf6866ed2d88ef904ad8b195a1  go2_startup_prepare.py
e5f7ef52bb2264392e43061360739b1e36591c3c40333466787409ae26fe2f61  go2_study.py
b915e2e2a1b6d33ebad196c4b20c86caf12e3b069949d6c0388fc710771d3960  go2_t16_launch.py
a43e2d1ea30f112e80d6857d26ed74de5f9770b4d1d4bbd796155df2cdaead7b  go2_t28_split.py
5f8e759cab3e0921a291d6f255d1446b5667be7009fc25870dd3162e8f912dfd  normalization_contract.py
F
git -C "$SUPER" fetch -q origin approvals || stop "git fetch of approvals failed"
mkdir -p "$D" || stop "cannot write $D"
while read -r h f; do
  git -C "$SUPER" show "origin/approvals:approvals/$f" > "$D/$f" || stop "approvals/$f is missing"
  printf '%s  %s\n' "$h" "$D/$f" | sha256sum --quiet -c || stop "approvals/$f changed"
done <<'F'
59110dbf915fed074fd0f06b64647ebb49d8d8a8814a23b20f57889655535d5e t23_replay.py
f2bafc6fa4620a47bcfefd226a9d10cc047344508b74c73e5f99ea9fde3dc283 t24_fall_replay.py
0059c3b1496c279b1811417c5826c31db3721a81fbb17183a26ca1b5d6e8da12 t25_coverage.py
c5be5505ce792332d0ed2f913bafd6fbe6b8da7f20979344b39201e7a001f654 t25_score.py
3c0d4d243afe096742281b83e066353495a3e3a357fd15d24bd83fc96e99c200 t26_horizon_replay.py
26b1f3b73bd33e947360ab5724af89104b8cc72fb0002e02f52e47d61ac06358 t30_uncertainty_diag.py
7e41f5fac38c657d99f6ea3669a6b66f32651e397e4c127ba6df48b75bab2299 t31_rekap.py
6be723b24e1e95a6a18ac1633627a82f5117cbe907513afbcac8bfc0cd985647 t32_optimism.py
6eb151889a2da3e00eb3d4381476e86ec5f7ac190349acc90c576a148fcd088b test_t24_fall_replay.py
e7e2bee61b47a5207d049dfd9af3f8d718bc10ffad65a9cbb6ae35ca77a7f8c5 test_t30_uncertainty_diag.py
F
O=$CODE/logs/p2/fresh_data_$(date -u +%m%d_%H%M%S)
[ ! -e "$O" ] && mkdir -p "$O" || stop "$O exists or cannot be written"
echo "ok; code $(git -C "$CODE" rev-parse --short HEAD); out $O"

echo "== 2. tests on made-up data (about a minute)"
(cd "$CODE" && SIGNAL_TOOLS=$D nice -n 10 "$PY" -m pytest -q -p no:cacheprovider -p no:typeguard $AN/tests/test_go2_fresh_data.py) > "$O/tests.log" 2>&1
grep "^6 passed" "$O/tests.log" || { tail -25 "$O/tests.log"; echo "FRESH DATA STOP: tests"; exit 8; }

echo "== 3. real recordings, CPU, about an hour; progress in $O/run.log"
(cd "$CODE" && nice -n 10 "$PY" "$AN/go2_fresh_data.py" --tools "$D" --out "$O/result") > "$O/run.log" 2>&1
RC=$?
if [ $RC != 0 ]; then                                                           # python.sh turns every non-zero exit into 1
  tail -5 "$O/run.log" | cut -c1-600
  grep -q "^fresh data: REFUSED" "$O/run.log" && RC=2
  grep -q "^fresh data: GATE" "$O/run.log" && RC=3
else
  cat "$O/result/fresh_data.txt" && sha256sum "$O/result/fresh_data.json" || RC=1
fi
echo "FRESH DATA EXIT $RC ($(date -u +%H:%M) UTC); $O"
exit $RC
