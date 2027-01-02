#!/usr/bin/env bash
# Container: six start walkers, each with its own first minutes (RULE-six-start-walkers.md). All lines or none, checked on the processor first.
# It runs behind the control, the practice without falls the loads and the ramp rates (o_, nf_, v_, rate_) and before the older jobs: every other waiting line goes aside, also o_back, v_back and rate_back, and six_back brings back exactly these, also when a fit or a pair has failed.
#   go2_add_six.sh '<approval, word for word>'
set -uo pipefail
stop() { echo "NOTHING ADDED: $*"; exit 1; }
[[ ${1:-} =~ [^[:space:]] && $1 != *"<"* ]] || stop "no approval text"
export WS=${WS:-/workspace}; Q=$WS/wt/ws-queue/scripts/reinforcement_learning/model_based/go2_queue.sh NEW=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd) F=$WS/wt/ws-queue/logs/p2/queue
! grep -qE '^six_[a-zA-Z0-9]+ *\|' "$F/list.txt" || stop "these jobs are in the list already; a second paste would disturb them"
QUEUE_JOB=paste bash "$NEW/go2_six_jobs.sh" check < /dev/null || stop "the check"
N=$(sed -n 's/^\([a-zA-Z0-9_]*\) *|.*/\1/p' "$F/list.txt" | while read -r n; do [ -e "$F/done/$n" ] || [ -e "$F/failed/$n" ] || [[ $n != *_back && $n =~ ^(o|nf|v|rate)_ ]] || echo "$n"; done)
EXPECT=dbe076590324 bash "$Q" add "$1" "$NEW/go2_six_lines.txt" || stop "the queue refused the lines"
# shellcheck disable=SC2086
[ -z "$N" ] || bash "$NEW/go2_aside.sh" away "six_walkers: $1" $N || echo "NOTE: the jobs are added, but the older lines were not set aside; they run before them"
EXPECT=dbe076590324 bash "$Q" status
