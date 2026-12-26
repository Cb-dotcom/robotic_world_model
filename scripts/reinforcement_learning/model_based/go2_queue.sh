#!/usr/bin/env bash
# One queue for our jobs on the workstation (orders 17.20 E, 17.21 B): ONE of our jobs at a time, also at night. It runs in the container.
#   EXPECT=<commit> setsid nohup bash go2_queue.sh run "<approval text>" > queue.out 2>&1 < /dev/null &     first start: approves the lines of go2_queue_list.txt that are ready
#   the same command again                                    goes on where it was; it approves nothing new
#   EXPECT=<commit> bash go2_queue.sh add "<approval text>" <file with lines>     more lines at the end, also while it runs
#   bash go2_queue.sh status                                  ten lines
# A line:  name | needs | MiB | minutes | first 12 digits of the script's sha256 | script below WS | arguments      ('-' as sha256 = not ready, never runs)
#   needs: names of other lines, 'sisters' (all 18 recordings of START's sisters), or '-'. MiB: free GPU memory for the start, at least 8192.
# A job runs only if its line has an approval of its own, its script has this sha256, and its worktree is clean at the commit of the approval.
# WAITS for the sisters' launcher and for the twin's launcher as long as they live (so also between their parts), for every other project job, and for memory.
# ENDS OUR JOB (and tries it again later, 5 times at most) under 3,072 MiB of free memory, when a T37 training appears, or when another project job appears.
# T37 and other people's jobs are never touched; T37's tests may run beside us. A failed or too slow job is written down, and the next independent one starts.
# FOLDER $CODE/logs/p2/queue: list.txt, approved.txt, done/, failed/ (delete a file there to try that job again), logs/, report.txt, now.
# Exit: 0 the end time is reached; 1 error; 2 refused; 3 stopped by a signal (our job ends, too).
set -uo pipefail
refuse() { echo "QUEUE REFUSED: $*"; exit 2; }
MODE=${1:-} WS=${WS:-/workspace} EXPECT=${EXPECT:-} TICK=${TICK:-5} WAIT=${WAIT:-60} HOUR=${HOUR:-3600}                          # WS, TICK, WAIT, HOUR, END: only for tests
END=${END:-$(date -u -d '2027-01-04 07:00' +%s)} KEEP=3072
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd); cd "$CODE" || exit 1
Q=$CODE/logs/p2/queue LIST=$Q/list.txt YES=$Q/approved.txt TEMPLATE=scripts/reinforcement_learning/model_based/go2_queue_list.txt
JOBS='go2_t[0-9]*[a-z]*_launch.py|go2_d8_launch.py|go2_d8_qualify_cells.py|eval_episode_stats.py|go2_t16_horizon_pilot.py|e1_train.py|record_pre_reset_transitions.py|go2_stop_retrain.py|go2_branch_record.py|go2_same_moments_sim.py|fit_reset_per_head.py|fit_world_model_go2_pilot|go2_sisters.sh|go2_twin.sh'
free() { nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | tr -dc 0-9; }
sisters() { find "$WS"/wt/sisters2/logs/p2/sisters_rec_*/ -mindepth 2 -maxdepth 2 -name summary.json 2>/dev/null | sed 's|.*/\([^/]*\)/summary.json|\1|' | sort -u | wc -l; }
twin() { if compgen -G "$WS/wt/twins/logs/p2/twin_8101_*/h24/done" > /dev/null; then echo trained; else echo "not trained"; fi; }
names() { local n; n=$(find "$1" -maxdepth 1 -type f -printf '%f ' 2>/dev/null); echo "${n:-none}"; }
idsha() { printf '%s' "$1" | sha256sum | cut -c1-64; }
split() { IFS='|' read -r NAME NEEDS MIB MIN SHA SCRIPT ARGS <<< "$1"; for v in NAME NEEDS MIB MIN SHA SCRIPT; do read -r "${v?}" <<< "${!v}"; done; }
lines() { grep -E '^[a-zA-Z0-9]' "$1"; }                                      # comments and empty lines do not count
checkout() {   # the worktree of SCRIPT -> its commit, or nothing if it is not clean or the script is not SHA
  local t; t=$(git -C "$(dirname "$WS/$SCRIPT")" rev-parse --show-toplevel 2>/dev/null) || return
  [ -z "$(git -C "$t" status --porcelain --untracked-files=no)" ] && [[ $SHA =~ ^[0-9a-f]{12}$ && $(sha256sum < "$WS/$SCRIPT") == "$SHA"* ]] && git -C "$t" rev-parse HEAD
}
check() {   # every line of the file $1 is well formed, with new names
  local l seen=" sisters $([ ! -f "$LIST" ] || lines "$LIST" | sed 's/ *|.*//' | tr '\n' ' ') "
  while IFS= read -r l; do
    split "$l"
    [[ $NAME =~ ^[a-zA-Z0-9_]+$ && $MIB =~ ^[0-9]+$ && $MIN =~ ^[0-9]+$ && ( $SHA = - || $SHA =~ ^[0-9a-f]{12}$ ) && $SCRIPT == wt/* && $SCRIPT != *..* ]] || refuse "not a line of the list: $l"
    [[ $seen != *" $NAME "* ]] || refuse "the name $NAME is there already"
    for n in ${NEEDS//,/ }; do [ "$n" = - ] || [[ $seen == *" $n "* ]] || refuse "$NAME needs $n, which is not above it"; done
    [ "$SHA" = - ] || [ -n "$(checkout)" ] || refuse "$NAME: $SCRIPT is not $SHA in a clean worktree"
    seen+="$NAME "
  done < <(lines "$1")
}
approve() { while IFS= read -r l; do split "$l"; [ "$SHA" = - ] || echo "$(idsha "$l") $(checkout) $(date -u +%FT%H:%MZ) $NAME: $APPROVAL" >> "$YES"; done < <(lines "$1"); }

if [ "$MODE" = status ]; then
  [ -f "$LIST" ] || { echo "QUEUE never started here ($Q)"; exit 0; }
  if flock -n "$Q/lock" true 2>/dev/null; then echo "QUEUE NOT RUNNING, $(date -u '+%F %H:%M') UTC"; else echo "QUEUE runs (process $(cat "$Q/pid")), $(date -u '+%F %H:%M') UTC, ends $(date -u -d "@$END" '+%F %H:%M') UTC"; fi
  echo "now:         $(cat "$Q/now" 2>/dev/null)"
  J=$(sed -n 's/^job \([^ :]*\).*/\1/p' "$Q/now" 2>/dev/null); echo "progress:    $([ -z "$J" ] || grep -ahoE 'Learning iteration [0-9]+/[0-9]+|^== .*' "$Q/logs/$J.log" 2>/dev/null | tail -n 1 | cut -c1-120)"
  echo "GPU:         $(free) MiB free"
  echo "done:        $(names "$Q/done")"
  echo "failed:      $(cd "$Q/failed" && head -qn 1 -- * 2>/dev/null | cut -c1-80 | paste -sd ';')"
  T="" N=""; while IFS= read -r l; do split "$l"; [ ! -e "$Q/done/$NAME" ] && [ ! -e "$Q/failed/$NAME" ] || continue
    if [ "$SHA" = - ]; then N+="$NAME (not ready) "; elif ! grep -q "^$(idsha "$l") " "$YES"; then N+="$NAME (no approval) "; elif [ -z "$(checkout)" ]; then N+="$NAME (script changed) "; else T+="$NAME "; fi; done < <(lines "$LIST")
  echo "to do:       ${T:-none}"; echo "will not run: ${N:-none}"
  echo "before us:   sisters $(sisters) of 18 recordings, twin A $(twin)"
  echo "last line:   $(tail -n 1 "$Q/report.txt" | cut -c1-160)"; exit 0
fi
[ "$MODE" = run ] || [ "$MODE" = add ] || refuse "mode '$MODE' (run | add | status)"
APPROVAL=${2:-}
[[ $EXPECT =~ ^[0-9a-f]{12,40}$ ]] || refuse "set EXPECT to the commit (12 or more digits)"
[[ $(git rev-parse HEAD) == "$EXPECT"* ]] && [ -z "$(git status --porcelain --untracked-files=no)" ] || refuse "$CODE is not a clean $EXPECT"
yes_text() { [[ $APPROVAL =~ [^[:space:]] && $APPROVAL != *"<"* && $APPROVAL != *$'\n'* ]] || refuse "no approval text, one with '<', or more than one line"
  ! grep -qE "$JOBS" <<< "$APPROVAL" || refuse "the approval text names a project script; write it without file names"; }
if [ "$MODE" = add ]; then
  yes_text; [ -f "$LIST" ] || refuse "the queue never started; use run"; [ -f "${3:-}" ] && [ -n "$(lines "$3")" ] || refuse "no file with lines '${3:-}'"
  check "$3"; approve "$3"; lines "$3" >> "$LIST"; echo "QUEUE: added $(lines "$3" | sed 's/ *|.*//' | tr '\n' ' ')"; exit 0
fi
mkdir -p "$Q/done" "$Q/failed" "$Q/logs" "$Q/stops"; exec 8>> "$Q/lock"; flock -n 8 || refuse "the queue runs already; look with: status"
if [ ! -f "$LIST" ]; then yes_text; check "$TEMPLATE"; : > "$YES"; approve "$TEMPLATE"; cp "$TEMPLATE" "$LIST.new" && mv "$LIST.new" "$LIST"; echo "approval: $APPROVAL"; fi
echo $$ > "$Q/pid"; exec > >(exec 8>&-; exec tee -a "$Q/report.txt") 2>&1

P="" LAST=0 LOW=""
say() { echo "$(date -u '+%m-%d %H:%M') UTC $*"; }
now() { echo "$*" > "$Q/now"; if [ $(( $(date +%s) - LAST )) -ge "$HOUR" ]; then LAST=$(date +%s); say "$* | $([ -z "$P" ] || grep -ahoE 'Learning iteration [0-9]+/[0-9]+|^== .*' "$Q/logs/$NAME.log" 2>/dev/null | tail -n 1 | cut -c1-80) | GPU free $(free) MiB"; fi; }
kill_job() { [ -z "$P" ] || { kill -TERM -"$P" 2>/dev/null; sleep 2; kill -KILL -"$P" 2>/dev/null; wait "$P" 2>/dev/null; P=""; }; }
trap 'kill_job; echo "stopped by a signal" > "$Q/now"; say "QUEUE EXIT 3: stopped by a signal; the same command goes on"; exit 3' TERM INT HUP
others() {   # WHY = a T37 training or another project job; T37's tests and our own processes are neither
  local p c own=" $([ -z "$P" ] || pgrep -g "$P" | tr '\n' ' ') "; WHY=""
  for p in $(pgrep -f "$JOBS"); do
    c=$(tr '\0' ' ' 2>/dev/null < "/proc/$p/cmdline") || continue
    [[ $own != *" $p "* && ( $c == *python* || $c == *go2_sisters.sh* || $c == *go2_twin.sh* ) && $c != *pytest* ]] || continue
    if [[ "$(readlink "/proc/$p/cwd")/" == "$WS"/wt/t37/* || $c == *t37_replication* ]]; then [[ $c != *e1_train.py* ]] || WHY="T37 trains"; else WHY="another project job runs: ${c:0:100}"; fi
    [ -z "$WHY" ] || return 0
  done
}
t37_done() { local d; for d in "$WS"/wt/t37/logs/p2/t37_replication_*/; do [ "$(ls "$d"train/*.json 2>/dev/null | wc -l)" != 12 ] || return 0; done; return 1; }
clear() { others; [ -n "$WHY" ] || t37_done || WHY="T37's folder does not show 12 of 12 trainings"
  [ -n "$WHY" ] || { local f m=$((MIB > 8192 ? MIB : 8192)); f=$(free); [ "${f:-0}" -ge "$m" ] || WHY="only ${f:-0} MiB of GPU memory free, $m needed"; }; [ -z "$WHY" ]; }
declare -A TOLD
next() {   # the first line that may run now -> LINE and its fields; else HOLD says what is missing
  local l n ok; HOLD=""
  while IFS= read -r l; do
    split "$l"; [ ! -e "$Q/done/$NAME" ] && [ ! -e "$Q/failed/$NAME" ] && [ "$SHA" != - ] || continue
    ok=$(checkout)
    if ! grep -q "^$(idsha "$l") " "$YES"; then ok="no approval for this line"; elif [ -z "$ok" ] || ! grep -q "^$(idsha "$l") $ok " "$YES"; then ok="its script or worktree changed since the approval"; else ok=""; fi
    [ -z "$ok" ] || { [ -n "${TOLD[$NAME$ok]:-}" ] || say "$NAME does not run: $ok"; TOLD[$NAME$ok]=1; continue; }
    for n in ${NEEDS//,/ }; do
      if [ "$n" = sisters ]; then [ "$(sisters)" = 18 ] || ok="the 18 recordings of the sisters"; elif [ "$n" != - ] && [ ! -e "$Q/done/$n" ]; then ok=$n; fi
    done
    [ -z "$ok" ] || { HOLD+="$NAME needs $ok; "; continue; }
    [ $(( $(date +%s) + MIN * 60 )) -le "$END" ] || { HOLD+="$NAME does not fit before the end; "; continue; }
    LINE=$l; return 0
  done < <(lines "$LIST"); return 1
}
failed() { echo "$NAME: $*" > "$Q/failed/$NAME"; say "FAILED $NAME: $*"; tail -n 8 "$Q/logs/$NAME.log" | cut -c1-300; }

say "QUEUE start, code ${EXPECT:0:12}, process $$, ends $(date -u -d "@$END" '+%F %H:%M') UTC, list $LIST"
while [ "$(date +%s)" -lt "$END" ]; do
  if ! next; then now "nothing to start. ${HOLD:-The list is finished; new lines can be added}"; sleep "$WAIT" > /dev/null 2>&1 8>&- & wait $!; continue; fi
  if ! clear; then now "waiting to start $NAME: $WHY"; sleep "$WAIT" > /dev/null 2>&1 8>&- & wait $!; continue; fi
  read -ra A <<< "$ARGS"; C=$(checkout); LOG=$Q/logs/$NAME.log; T0=$(date +%s) LOW=$(free) WHY="" SLOW=""
  say "START $NAME (at most $MIN min), GPU free $LOW MiB"; echo "== start $(date -u '+%F %H:%M') UTC" >> "$LOG"
  QUEUE_JOB=$NAME EXPECT=$C WS=$WS setsid bash "$WS/$SCRIPT" ${A[@]+"${A[@]}"} >> "$LOG" 2>&1 < /dev/null 8>&- & P=$!
  while kill -0 "$P" 2>/dev/null; do
    now "job $NAME: $(( ($(date +%s) - T0) / 60 )) of at most $MIN min"
    sleep "$TICK" > /dev/null 2>&1 8>&- & wait $!; kill -0 "$P" 2>/dev/null || break
    others; F=$(free); F=${F:-0}; [ "$F" -ge "$LOW" ] || LOW=$F
    [ -n "$WHY" ] || [ "$F" -ge $KEEP ] || WHY="only $F MiB of GPU memory free, $KEEP must stay free"
    [ $(( $(date +%s) - T0 )) -lt $((MIN * 60)) ] || SLOW=1
    [ -n "$WHY$SLOW" ] || [ "$(date +%s)" -lt "$END" ] || WHY="end time"
    [ -z "$WHY$SLOW" ] || break
  done
  TOOK="$(( ($(date +%s) - T0) / 60 )) min, least free memory $LOW MiB"
  if [ -n "$WHY$SLOW" ]; then kill_job; else wait "$P"; RC=$?; kill -KILL -"$P" 2>/dev/null; P=""; fi
  if [ -n "$WHY" ]; then
    echo "$(date -u +%FT%H:%MZ) $WHY" >> "$Q/stops/$NAME"; say "PAUSED $NAME after $TOOK: $WHY"
    [ "$(wc -l < "$Q/stops/$NAME")" -lt 5 ] || failed "stopped 5 times, last: $WHY"
  elif [ -n "$SLOW" ]; then failed "too slow, ended after $TOOK"
  elif [ "$RC" = 0 ]; then echo "$(date -u +%FT%H:%MZ) $TOOK, line $(idsha "$LINE" | cut -c1-12)" > "$Q/done/$NAME"; say "DONE $NAME, $TOOK"
  else failed "exit $RC after $TOOK"; fi
done
echo "ended" > "$Q/now"; say "QUEUE EXIT 0: end time"; exit 0
