#!/usr/bin/env bash
# Container: START with slow commands at three rates (RULE-ramp-rates.md). All lines or none, checked on the processor first.
# It runs behind the control, the practice without falls and the loads (o_, nf_, v_) and before all other jobs: every other waiting line goes aside, also o_back and v_back, and rate_back brings back exactly these.
#   go2_add_rates.sh '<approval, word for word>'
set -uo pipefail
stop() { echo "NOTHING ADDED: $*"; exit 1; }
[[ ${1:-} =~ [^[:space:]] && $1 != *"<"* ]] || stop "no approval text"
export WS=${WS:-/workspace}; Q=$WS/wt/ws-queue/scripts/reinforcement_learning/model_based/go2_queue.sh NEW=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd) F=$WS/wt/ws-queue/logs/p2/queue
[ -e "$F/done/d_read" ] || stop "d_read is not done: the numbers to compare with come from the main question"
! grep -qE '^rate_[a-zA-Z0-9]+ *\|' "$F/list.txt" || stop "these jobs are in the list already; a second paste would disturb them"
QUEUE_JOB=paste bash "$NEW/go2_rates_jobs.sh" check < /dev/null || stop "the check"
N=$(sed -n 's/^\([a-zA-Z0-9_]*\) *|.*/\1/p' "$F/list.txt" | while read -r n; do [ -e "$F/done/$n" ] || [ -e "$F/failed/$n" ] || [[ $n != *_back && $n =~ ^(o|nf|v)_ ]] || echo "$n"; done)
EXPECT=dbe076590324 bash "$Q" add "$1" "$NEW/go2_rates_lines.txt" || stop "the queue refused the lines"
# shellcheck disable=SC2086
[ -z "$N" ] || bash "$NEW/go2_aside.sh" away "ramp_rates: $1" $N || echo "NOTE: the jobs are added, but the older lines were not set aside; they run before them"
EXPECT=dbe076590324 bash "$Q" status
