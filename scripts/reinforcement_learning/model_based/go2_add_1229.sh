#!/usr/bin/env bash
# Container, 29 December: checks the jobs "new ground", 4, 7 and 8 on the processor and only then puts their lines behind the running queue, all or none (orders 17.64).
#   go2_add_1229.sh '<approval, word for word>'
set -uo pipefail
stop() { echo "NOTHING ADDED: $*"; exit 1; }
[[ ${1:-} =~ [^[:space:]] && $1 != *"<"* ]] || stop "no approval text"
export WS=${WS:-/workspace}; M=scripts/reinforcement_learning/model_based Q=$WS/wt/ws-queue NEW=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd) OLD=$WS/wt/control/scripts/reinforcement_learning/model_based
[ "$(git -C "$WS/wt/control" rev-parse HEAD)" = 6de3748df392d28614754cc076fa264ab6bdafcc ] || stop "wt/control is not 6de3748"
QUEUE_JOB=paste bash "$NEW/go2_new_ground_jobs.sh" check || stop "the check of the new ground"
QUEUE_JOB=paste bash "$OLD/go2_control_jobs.sh" check || stop "the check of the jobs 4, 7, 8"
L=$(mktemp) && cat "$NEW/go2_new_ground_lines.txt" "$OLD/go2_control_lines.txt" > "$L" || stop "no list"
EXPECT=dbe076590324 bash "$Q/$M/go2_queue.sh" add "$1" "$L" || stop "the queue refused the lines"
rm "$L"; EXPECT=dbe076590324 bash "$Q/$M/go2_queue.sh" status
