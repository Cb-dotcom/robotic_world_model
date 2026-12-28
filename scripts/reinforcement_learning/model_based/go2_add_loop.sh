#!/usr/bin/env bash
# DRAFT. Container: checks "close the loop" on the processor, puts its lines behind the queue, all or none, and only then sets the named lines aside.
#   go2_add_loop.sh '<approval, word for word>' [NAME...]
set -uo pipefail
stop() { echo "NOTHING ADDED: $*"; exit 1; }
[[ ${1:-} =~ [^[:space:]] && $1 != *"<"* ]] || stop "no approval text"
export WS=${WS:-/workspace}; Q=$WS/wt/ws-queue/scripts/reinforcement_learning/model_based/go2_queue.sh NEW=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd) YES=$1; shift
for n in "$@"; do grep -q "^$n *|" "$WS/wt/ws-queue/logs/p2/queue/list.txt" || stop "$n is not in the list"; done
QUEUE_JOB=paste bash "$NEW/go2_loop_jobs.sh" check || stop "the check of the loop"
EXPECT=dbe076590324 bash "$Q" add "$YES" "$NEW/go2_loop_lines.txt" || stop "the queue refused the lines"
[ $# = 0 ] || bash "$NEW/go2_aside.sh" away "$YES" "$@"
EXPECT=dbe076590324 bash "$Q" status
