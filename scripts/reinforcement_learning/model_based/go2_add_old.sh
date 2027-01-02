#!/usr/bin/env bash
# Container: the control of the main question (orders 17.88 C, RULE-refit-alone.md), only after reading 1 says "safer", and behind it the practice without the falling episodes (orders 17.98 C, RULE-no-falls-in-the-data.md). All lines or none, checked on the processor first.
# It has to run before the older jobs, and a new line stands at the end of the list: so every waiting line goes aside, and o_back brings back exactly these (word old_control), also when a fit or a pair has failed.
#   go2_add_old.sh '<approval, word for word>'
set -uo pipefail
stop() { echo "NOTHING ADDED: $*"; exit 1; }
[[ ${1:-} =~ [^[:space:]] && $1 != *"<"* ]] || stop "no approval text"
export WS=${WS:-/workspace}; Q=$WS/wt/ws-queue/scripts/reinforcement_learning/model_based/go2_queue.sh NEW=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd) F=$WS/wt/ws-queue/logs/p2/queue
[ -e "$F/done/d_read" ] || stop "d_read is not done: the main question comes first"
! grep -qE '^(o|nf)_[a-z0-9]+ *\|' "$F/list.txt" || stop "these jobs are in the list already; a second paste would disturb them"
for x in f_fit_fr1 f_fit_fr2 f_fit_fr3; do [ -e "$F/done/$x" ] || stop "$x is not done"; done
QUEUE_JOB=paste bash "$NEW/go2_loop_jobs.sh" old_check < /dev/null; R=$?; [ $R != 3 ] || stop "reading 1 is not safer, so the control is not needed"; [ $R = 0 ] || stop "the check of the reading and the tests"
QUEUE_JOB=paste bash "$NEW/go2_first_day_jobs.sh" check < /dev/null || stop "the check of the fits"
N=$(sed -n 's/^\([a-zA-Z0-9_]*\) *|.*/\1/p' "$F/list.txt" | while read -r n; do [ -e "$F/done/$n" ] || [ -e "$F/failed/$n" ] || echo "$n"; done)
EXPECT=dbe076590324 bash "$Q" add "$1" "$NEW/go2_loop_old_lines.txt" || stop "the queue refused the lines"
# shellcheck disable=SC2086
[ -z "$N" ] || bash "$NEW/go2_aside.sh" away "old_control: $1" $N || echo "NOTE: the control is added, but the older lines were not set aside; they run before it"
EXPECT=dbe076590324 bash "$Q" status
