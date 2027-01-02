#!/usr/bin/env bash
# Container, processor only: send the finished fits to the private approvals branch (approvals/authors_results, about 14 MB each). No checkout is touched, nothing is deleted; a second start sends only what is missing.
set -euo pipefail
WS=${WS:-/workspace}; R=$WS/Uncertainty-Aware-Robotic-World-Model-Go2 D=approvals/authors_results F=$WS/wt/authors-recipe/logs/p2/authors
stop() { echo "SEND STOP: $*"; exit 1; }
case "$(git -C "$R" remote get-url origin)" in *Uncertainty-Aware-Robotic-World-Model-Go2*) ;; *) stop "origin is not the private superrepo";; esac
X=$(mktemp -d); trap 'rm -rf "$X"' EXIT; L=()
for s in 8521 8522 8523; do
  [ -f "$F/s$s/stop/ok" ] || { echo "NOT FINISHED: $s"; continue; }
  for f in record.json model_10000.pt model_20000.pt model_40000.pt stop/option1.json stop/wm_stop.pt; do [ -f "$F/s$s/$f" ] || stop "missing s$s/$f"; L+=("s$s/$f"); done
done
[ ${#L[@]} -gt 0 ] || stop "nothing is finished"
cd "$R"; export GIT_TERMINAL_PROMPT=0 GIT_INDEX_FILE=$X/index GIT_AUTHOR_NAME=rwmu GIT_AUTHOR_EMAIL=rwmu@localhost GIT_COMMITTER_NAME=rwmu GIT_COMMITTER_EMAIL=rwmu@localhost
git fetch -q origin approvals; P=$(git rev-parse FETCH_HEAD); git read-tree "$P"; new=0
for n in "${L[@]}"; do
  b=$(git hash-object -w --no-filters "$F/$n"); [ "$(git ls-files -s -- "$D/$n" | cut -d' ' -f2)" != "$b" ] || continue
  git update-index --add --cacheinfo "100644,$b,$D/$n"; new=1; echo "sent $n $(sha256sum < "$F/$n" | cut -c1-12)"
done
if [ $new != 0 ]; then                                                         # tree and commit first: an empty name in the push would delete the branch
  T=$(git write-tree) && C=$(git commit-tree -p "$P" -m "Authors' recipe results" "$T") && [[ $C =~ ^[0-9a-f]{40}$ ]] || stop "no commit was made"
  git -c http.postBuffer=157286400 push -q origin "$C:refs/heads/approvals" || stop "push failed; run it again"
fi
echo "SEND OK"
