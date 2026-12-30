#!/usr/bin/env bash
# Container: set waiting lines of the queue aside by name, and bring them back (orders 17.72, 4). It uses the queue's own way: a file in failed/ means "do not start this line".
#   go2_aside.sh away '<approval, word for word>' NAME...      a line that is done, runs now or has really failed stays as it is
#   go2_aside.sh back [WORD]                                   takes away only the files that "away" has written (with WORD: only those with this word in them); the lines keep their old approval and their old place
# A line that needs one that is set aside waits with it (c_read waits for every c_m*_2).
set -uo pipefail
stop() { echo "NOTHING SET ASIDE: $*"; exit 1; }
WS=${WS:-/workspace} Q=${WS:-/workspace}/wt/ws-queue/logs/p2/queue MARK="set aside, not failed:" MODE=${1:-}
[ -f "$Q/list.txt" ] || stop "no queue in $Q"
if [ "$MODE" = back ]; then
  for f in "$Q"/failed/*; do [ -f "$f" ] && [[ "$(head -n 1 "$f")" == *"$MARK"*"${2:-}"* ]] && rm "$f" && echo "back: $(basename "$f")"; done; exit 0
fi
[ "$MODE" = away ] && [[ ${2:-} =~ [^[:space:]] && $2 != *"<"* && $2 != *$'\n'* ]] || stop "use: away '<approval>' NAME... | back"
WORDS=$2; shift 2; [ $# -gt 0 ] || stop "no names"
for n in "$@"; do [[ $n =~ ^[a-zA-Z0-9_]+$ ]] && grep -q "^$n *|" "$Q/list.txt" || stop "$n is not in the list"; done
for n in "$@"; do
  if [ -e "$Q/done/$n" ]; then echo "$n: done already, stays"; elif [[ "$(cat "$Q/now" 2>/dev/null)" == "job $n:"* ]]; then echo "$n: runs now, stays"
  elif (set -C; echo "$n: $MARK $(date -u +%FT%H:%MZ) $WORDS" > "$Q/failed/$n") 2>/dev/null; then echo "$n: set aside"; else echo "$n: has a file in failed/ already, stays"; fi
done
W=$(grep -E '^[a-zA-Z0-9]' "$Q/list.txt" | while IFS='|' read -r n needs _; do for x in ${needs//,/ }; do [ -f "$Q/failed/$x" ] && grep -q "$MARK" "$Q/failed/$x" && [ ! -e "$Q/done/${n// /}" ] && [ ! -e "$Q/failed/${n// /}" ] && { echo "${n// /}"; break; }; done; done | tr '\n' ' ')
[ -z "$W" ] || echo "these wait with them: $W"
echo "bring them back with: bash $(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/go2_aside.sh back"
