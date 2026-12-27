#!/usr/bin/env bash
# Cut the 36 recordings of START's sisters to what a readout needs and send the small file to the PRIVATE approvals branch (orders 17.27). Processor only, no model.
# With the argument "cousins": the same for the 6 recordings of the three cousins (orders 17.31 B7), only to be read.
# Only go2_queue.sh starts it. A second start sends again without cutting again. No checkout is touched. Exit: 0 done; 1 error; 2 refused.
set -uo pipefail
refuse() { echo "REFUSED: $*"; exit 2; }
fail() { echo "ERROR: $*"; exit 1; }
[ -n "${QUEUE_JOB:-}" ] || refuse "this file is started by go2_queue.sh only"
WS=${WS:-/workspace} PY=${PY:-/isaac-sim/python.sh}
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd); R=$WS/Uncertainty-Aware-Robotic-World-Model-Go2 KIND=sisters; [ "${1:-}" != cousins ] || KIND=cousins
F=$CODE/logs/p2/${KIND}_cut/${KIND}_cut.npz D=approvals/${KIND}_cut_1227
[ -x "$PY" ] || refuse "no $PY"
case "$(git -C "$R" remote get-url origin)" in *Uncertainty-Aware-Robotic-World-Model-Go2*) ;; *) refuse "origin is not the private superrepo";; esac
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$R/upstream/rsl_rl_rwm:$CODE/source/mbrl"
if [ ! -f "$F" ]; then
  L=() E=("$WS/wt/ws-queue-more/logs/p2/sisters_rec_more"); [ $KIND = sisters ] || E=("$WS/wt/ws-queue/logs/p2/w4_cousins/recordings")
  [ $KIND = cousins ] || for f in "$WS"/wt/sisters2/logs/p2/sisters_rec_*/list.json; do [ ! -f "$f" ] || L+=("${f%/list.json}"); done
  echo "== cutting"
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} nice -n 10 "$PY" "$CODE/scripts/reinforcement_learning/model_based/analysis/go2_sisters_cut.py" cut \
    --kind $KIND --sisters ${L[@]+"${L[@]}"} "${E[@]}" --out "$F"
  [ -f "$F" ] || fail "no cut"
fi
echo "== sending"
X=$(mktemp -d) || fail "no temporary folder"; trap 'rm -rf "$X"' EXIT
(cd "$(dirname "$F")" && sha256sum "${F##*/}") > "$X/SHA256SUMS"
cd "$R" || exit 1
export GIT_TERMINAL_PROMPT=0 GIT_INDEX_FILE=$X/index GIT_AUTHOR_NAME=rwmu GIT_AUTHOR_EMAIL=rwmu@localhost GIT_COMMITTER_NAME=rwmu GIT_COMMITTER_EMAIL=rwmu@localhost
git fetch -q origin approvals && P=$(git rev-parse FETCH_HEAD) && git read-tree "$P" || fail "no approvals branch"
for f in "$F" "$X/SHA256SUMS"; do b=$(git hash-object -w "$f") && git update-index --add --cacheinfo "100644,$b,$D/$(basename "$f")" || fail "git did not take $f"; done
W=$(git write-tree) || fail "no tree"
if [ "$W" != "$(git rev-parse "$P^{tree}")" ]; then
  C=$(git commit-tree -p "$P" -m "START's $KIND, cut for the readout" "$W") && git -c http.postBuffer=157286400 push -q origin "$C:refs/heads/approvals" || fail "the push failed; the cut stays in $F"
fi
echo "== ${KIND^^} SENT: $(cat "$X/SHA256SUMS")"
