#!/usr/bin/env bash
# Container: checks "first day" and the gap reader on the processor and only then puts their lines behind the running queue, all or none (orders 17.70 D).
#   go2_add_first_day.sh '<approval, word for word>'
set -uo pipefail
stop() { echo "NOTHING ADDED: $*"; exit 1; }
[[ ${1:-} =~ [^[:space:]] && $1 != *"<"* ]] || stop "no approval text"
export WS=${WS:-/workspace}; Q=$WS/wt/ws-queue/scripts/reinforcement_learning/model_based/go2_queue.sh NEW=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
QUEUE_JOB=paste bash "$NEW/go2_first_day_jobs.sh" check || stop "the check of the first day"
EXPECT=dbe076590324 bash "$Q" add "$1" "$NEW/go2_first_day_lines.txt" || stop "the queue refused the lines"
EXPECT=dbe076590324 bash "$Q" status
