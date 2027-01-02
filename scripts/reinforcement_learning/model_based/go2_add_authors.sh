#!/usr/bin/env bash
# Container: one fit of the authors' recipe behind the running queue, or nothing. Fetches the authors' public code, checks everything on the processor first.
# Fit 1 runs behind the block of 2 January (o_, nf_, v_, rate_, six_) and before the older jobs (orders 17.106 E): every other waiting line goes aside, also the block's own *_back lines; u_back brings back exactly these, also when the fit has failed.
#   go2_add_authors.sh 1|2|3 '<approval, word for word>'        2 and 3 only after the fit before them was read on the laptop
set -uo pipefail
stop() { echo "NOTHING ADDED: $*"; exit 1; }
K=${1:-}; [[ $K =~ ^[123]$ ]] || stop "which fit, 1 to 3?"; [[ ${2:-} =~ [^[:space:]] && $2 != *"<"* ]] || stop "no approval text"
export WS=${WS:-/workspace}; NEW=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd) Q=$WS/wt/ws-queue/scripts/reinforcement_learning/model_based/go2_queue.sh T=$WS/wt/authors-rsl URL=${URL:-https://github.com/leggedrobotics/rsl_rl_rwm.git}
[ "$K" = 1 ] || [ -e "$WS/wt/ws-queue/logs/p2/queue/done/u_fit$((K - 1))" ] || stop "fit $((K - 1)) is not done"
# only the one commit (1.5 MB): the whole history broke off twice on 1 January; a broken try leaves no folder
for i in 1 2 3; do [ -d "$T" ] && break; rm -rf "$T.part"; git init -q "$T.part" && git -C "$T.part" fetch -q --depth 1 "$URL" 611be01fd3796b6ab4b42775f016343e5df68c84 && git -C "$T.part" checkout -q --detach FETCH_HEAD && mv "$T.part" "$T"; done
[ -d "$T" ] || stop "the authors' code could not be fetched"
QUEUE_JOB=paste bash "$NEW/go2_authors_jobs.sh" check < /dev/null || stop "the check"
L=$(mktemp); trap 'rm -f "$L"' EXIT; if [ "$K" = 1 ]; then grep -E '^u_(prep|fit1|back) ' "$NEW/go2_authors_lines.txt"; else grep "^u_fit$K " "$NEW/go2_authors_lines.txt"; fi > "$L"
F=$WS/wt/ws-queue/logs/p2/queue N=""
[ "$K" != 1 ] || N=$(sed -n 's/^\([a-zA-Z0-9_]*\) *|.*/\1/p' "$F/list.txt" | while read -r n; do [ -e "$F/done/$n" ] || [ -e "$F/failed/$n" ] || [[ $n != *_back && $n =~ ^(o|nf|v|rate|six)_ ]] || echo "$n"; done)
EXPECT=dbe076590324 bash "$Q" add "$2" "$L" || stop "the queue refused the lines"
# shellcheck disable=SC2086
[ -z "$N" ] || bash "$NEW/go2_aside.sh" away "authors_recipe: $2" $N || echo "NOTE: the jobs are added, but the older lines were not set aside; they run before them"
EXPECT=dbe076590324 bash "$Q" status
