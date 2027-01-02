#!/usr/bin/env bash
# Container, processor only: send the finished results of 1 and 2 January and the six walkers of the main question to the private approvals branch (orders 17.103 H). Only reads; no checkout is touched, nothing is deleted, the queue goes on.
# A second start sends only what is missing. SENT.txt on the branch holds size and sha256 of every file. Nothing of the running c_ jobs, nothing of the locked walkers.
set -euo pipefail
WS=${WS:-/workspace}; R=$WS/Uncertainty-Aware-Robotic-World-Model-Go2 D=approvals/results_0102 LOOP=$WS/wt/close-loop/logs/p2/loop MOST=${MOST:-15000000}
stop() { echo "SEND STOP: $*" >&2; exit 1; }
case "$(git -C "$R" remote get-url origin)" in *Uncertainty-Aware-Robotic-World-Model-Go2*) ;; *) stop "origin is not the private superrepo";; esac
X=$(mktemp -d); trap 'rm -rf "$X"' EXIT; L=() late=0
take() { if [ -f "$2" ]; then L+=("$1|$2"); else echo "NOT THERE: $1"; late=1; fi; }
for t in txt json; do
  take "main_question/day.$t" "$LOOP/day.$t"; take "ramp/ramp.$t" "$WS/wt/exam-ramp/logs/p2/exam_ramp/ramp.$t"; take "new_ground/new_ground.$t" "$WS/wt/new-ground/logs/p2/new_ground/new_ground.$t"
  take "ladder/ladder.$t" "$WS/wt/ladder/logs/p2/ladder/ladder.$t"; take "ladder/models.$t" "$WS/wt/ladder/logs/p2/ladder/models.$t"
done
take gap_again/gap_again.json "$WS/wt/first-day/logs/p2/first_day/gap_again.json"
f=$(grep -l "^FLOOR END .* exit 0" "$WS"/go2_sprint/night12_floor_*/report.txt 2>/dev/null | tail -n 1 || true); for n in floor.txt list.json report.txt; do take "normal_floor/$n" "${f%/*}/$n"; done
take main_question/list.json "$LOOP/day/list.json"
for a in h24 first; do for s in 7601 7602 7603; do                             # the six walkers, each against the hash in its own training record
  n=${a}_s$s r=$LOOP/day/trained/${a}_s$s.json; [ -f "$r" ] || { echo "NOT FINISHED: $n"; late=1; continue; }
  p=$(sed -n 's/^ *"policy": "\(.*\)",*$/\1/p' "$r") h=$(sed -n 's/^ *"policy_sha256": "\([0-9a-f]*\)",*$/\1/p' "$r")
  [ -f "$p" ] && [ "$(sha256sum < "$p" | cut -c1-64)" = "$h" ] || stop "$n is not the walker of its training record"
  L+=("main_question/trained/$n.json|$r" "main_question/walkers/$n.pt|$p")
done; done
for x in start day1 day2 day3 floor_start floor_day1 floor_day2 floor_day3; do
  take "main_question/tests/$x/list.json" "$LOOP/tests/$x/list.json"
  for f in "$LOOP/tests/$x"/*/summary.json; do [ ! -f "$f" ] || L+=("main_question/tests/$x/$(basename "$(dirname "$f")").json|$f"); done
done
[ ${#L[@]} -gt 0 ] || stop "nothing is finished"
for x in "${L[@]}"; do
  f=${x#*|}; [ "$(stat -Lc %s "$f")" -le "$MOST" ] || stop "$f is larger than planned"
  ! [[ $x =~ (^|[^0-9a-f])(7105|7106)([^0-9a-f]|$)|ON8241|OFF8242|penalty_control ]] || stop "$f belongs to a locked walker or a running job"
  echo "$(stat -Lc %s "$f") $(sha256sum < "$f" | cut -c1-64) ${x%%|*}"
done > "$X/SENT.txt"
cd "$R"; export GIT_TERMINAL_PROMPT=0 GIT_INDEX_FILE=$X/index GIT_AUTHOR_NAME=rwmu GIT_AUTHOR_EMAIL=rwmu@localhost GIT_COMMITTER_NAME=rwmu GIT_COMMITTER_EMAIL=rwmu@localhost
git fetch -q origin approvals; P=$(git rev-parse FETCH_HEAD); git read-tree "$P"; new=0
for x in "${L[@]}" "SENT.txt|$X/SENT.txt"; do
  n=${x%%|*} f=${x#*|}; b=$(git hash-object -w --no-filters "$f"); [ "$(git ls-files -s -- "$D/$n" | cut -d' ' -f2)" != "$b" ] || continue
  git update-index --add --cacheinfo "100644,$b,$D/$n"; new=$((new + 1)); echo "sent $n $(stat -Lc %s "$f") bytes $(sha256sum < "$f" | cut -c1-12)"
done
if [ $new != 0 ]; then                                                         # tree and commit first: an empty name in the push would delete the branch
  T=$(git write-tree); C=$(git commit-tree -p "$P" -m "Results of 1 and 2 January" "$T"); [[ $C =~ ^[0-9a-f]{40}$ ]] || stop "no commit was made"
  git -c http.postBuffer=157286400 push -q origin "$C:refs/heads/approvals" || stop "push failed; run it again"
fi
echo "$new files new, $(awk '{s += $1} END {printf "%.1f", s / 1e6}' "$X/SENT.txt") MB together"
[ $late = 0 ] && echo "SEND OK" || echo "SENT, but not everything was there"
