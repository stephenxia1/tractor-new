#!/usr/bin/env bash
# The run's own milestone evaluations, started in the background by
# train.sbatch, so no poller job or outside session is needed (pollers on
# `week` counted against the 128-CPU cap the followers need):
#   milestone_evals.sh RUN_DIR          every 5 minutes until killed
#   milestone_evals.sh RUN_DIR --once   one pass, no age check (run's end)
# For each milestone in RUN_DIR/milestones:
#   * TRACTOR_EVAL_EVERY=N: a policy eval of every Nth-step milestone, on
#     eval.sbatch's defaults (1540 deals, each bot on its own deals) against
#     TRACTOR_EVAL_BOTS (default smart-v18, v28, v34, v35 and v36), to
#     $TRACTOR_EVALS_DIR/<run>-<step>-policy.jsonl (TRACTOR_EVAL_ARGS adds
#     flags, e.g. --deals 8 for a smoke test);
#   * TRACTOR_SEARCH_EVAL_EVERY=N: a searched eval too (TRACTOR_SEARCH_ARGS,
#     default 8 worlds x top 3 at c 0.99 on 770 shared deals, so it pairs
#     with a policy eval on the same deals), to <run>-<step>-search8-policy.jsonl;
#   * TRACTOR_BACKUP_DIR=D: a copy in D (project storage; scratch purges
#     after 30 days);
#   * --once at the run's end: the last milestone gets both evals whatever its step.
# TRACTOR_AUTO_STOP=1 runs scripts/convergence.py after each pass, which
# writes RUN_DIR/STOP once the milestones stop improving
# (TRACTOR_CONVERGENCE_ARGS sets its rule); the trainer then ends at its
# next checkpoint. Submissions are logged in RUN_DIR/milestone-evals.txt
# and RUN_DIR/jobs.txt; an eval is submitted again only if its job has left
# the queue without a whole record (at most TRACTOR_EVAL_ATTEMPTS, default
# 3, jobs a milestone and kind), across requeues and resubmits.
# Evals go to partition TRACTOR_EVAL_PARTITION (default gpu) under this
# job's account (or TRACTOR_ACCOUNT).
set -uo pipefail
RUN_DIR=$1
ONCE=${2:-}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO=${REPO:-$(cd "$HERE/../.." && pwd)}
# shellcheck source=lib.sh
source "$HERE/lib.sh"
NAME=$(basename "$RUN_DIR")
EVERY=${TRACTOR_EVAL_EVERY:-0}
SEVERY=${TRACTOR_SEARCH_EVAL_EVERY:-0}
EVALS=${TRACTOR_EVALS_DIR:-${TRACTOR_ROOT:-$(dirname "$RUN_DIR")}/evals}
LOG=$RUN_DIR/milestone-evals.txt
PART=${TRACTOR_EVAL_PARTITION:-gpu}
ACCT=${TRACTOR_ACCOUNT:-$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %a 2>/dev/null)}
SEARCH_ARGS=${TRACTOR_SEARCH_ARGS:---deals 770 --no-seed-per-bot --search-worlds 8 --search-top 3 --search-confident 0.99}
# The bots both kinds of eval play (TRACTOR_EVAL_BOTS, comma-separated):
# the fair three and the benchmarks smart-v35 / v36 (cluster.py EVAL_BOTS).
BOTS=${TRACTOR_EVAL_BOTS:-smart-v18,smart-v28,smart-v34,smart-v35,smart-v36}
NBOTS=$(echo "$BOTS" | tr ',' '\n' | grep -c .)
SBATCH=${TRACTOR_SBATCH:-sbatch}
mkdir -p "$EVALS" 2>/dev/null

attempts() { awk -v s="$1" -v k="$2" '$1 == s && $2 == k {n++} END {print n + 0}' "$LOG" 2>/dev/null || echo 0; }
lastjob() { awk -v s="$1" -v k="$2" '$1 == s && $2 == k {j = $3} END {print j}' "$LOG" 2>/dev/null; }
# A record is whole with one line per bot.
complete() { [ -s "$1" ] && [ "$(grep -c . "$1")" -ge "$NBOTS" ]; }

note() {  # STEP KIND JOBID
  echo "$1 $2 $3 $(date -u +%FT%TZ)" >> "$LOG" 2>/dev/null
  tractor_log_job "$RUN_DIR" "$2" "$3"
  echo "milestone_evals: $NAME step $1 $2 eval -> job $3"
}

submit() {  # STEP KIND CHECKPOINT OUT SBATCH_TIME EVAL_ARGS...
  local step=$1 kind=$2 ck=$3 out=$4 time=$5 id n
  shift 5
  n=$(attempts "$step" "$kind")
  if [ "$n" -gt 0 ]; then
    # Submitted before: done if its record is whole or the job is still
    # queued or running; otherwise it failed (a full quota, a node), and is
    # tried again, up to TRACTOR_EVAL_ATTEMPTS (default 3) jobs in all. The
    # evaluator skips bots the record already holds.
    complete "$out" && return 0
    [ "$n" -ge "${TRACTOR_EVAL_ATTEMPTS:-3}" ] && return 0
    [ -n "$(squeue -h -j "$(lastjob "$step" "$kind")" -o %i 2>/dev/null)" ] && return 0
    echo "milestone_evals: $NAME step $step $kind eval incomplete after job $(lastjob "$step" "$kind"); again"
  fi
  # shellcheck disable=SC2086
  id=$(cd "${SLURM_SUBMIT_DIR:-$REPO}" && $SBATCH --parsable -p "$PART" ${ACCT:+-A "$ACCT"} \
    --gpus=1 --time="$time" research/ycrc/eval.sbatch --checkpoint "$ck" --out "$out" \
    --bots "$BOTS" "$@" | cut -d';' -f1)
  [ -n "$id" ] && note "$step" "$kind" "$id"
}

backup() {
  local dest=$TRACTOR_BACKUP_DIR/$(basename "$1")
  [ -e "$dest" ] && return 0
  { mkdir -p "$TRACTOR_BACKUP_DIR" && cp "$1" "$dest.tmp" && mv "$dest.tmp" "$dest"; } 2>/dev/null \
    || { rm -f "$dest.tmp" 2>/dev/null; echo "milestone_evals: backup of $(basename "$1") failed"; }
}

pass() {  # AGE_CHECK(1/0)
  local f step last=""
  for f in "$RUN_DIR"/milestones/step_*.pt; do
    [ -e "$f" ] || continue
    [ "$1" = 0 ] || [ -n "$(find "$f" -mmin +2 2>/dev/null)" ] || continue
    last=$f
    step=$(basename "$f" .pt)
    step=$((10#${step#step_}))
    [ -n "${TRACTOR_BACKUP_DIR:-}" ] && backup "$f"
    if [ "$EVERY" -gt 0 ] && [ $((step % EVERY)) = 0 ]; then
      # shellcheck disable=SC2086
      submit "$step" policy "$f" "$EVALS/$NAME-$step-policy.jsonl" 4:00:00 ${TRACTOR_EVAL_ARGS:-}
    fi
    if [ "$SEVERY" -gt 0 ] && [ $((step % SEVERY)) = 0 ]; then
      # shellcheck disable=SC2086
      submit "$step" search "$f" "$EVALS/$NAME-$step-search8-policy.jsonl" 12:00:00 $SEARCH_ARGS
    fi
  done
  if [ "$1" = 0 ] && [ -n "$last" ]; then
    step=$(basename "$last" .pt)
    step=$((10#${step#step_}))
    if [ "$EVERY" -gt 0 ]; then
      # shellcheck disable=SC2086
      submit "$step" policy "$last" "$EVALS/$NAME-$step-policy.jsonl" 4:00:00 ${TRACTOR_EVAL_ARGS:-}
    fi
    if [ "$SEVERY" -gt 0 ]; then
      # shellcheck disable=SC2086
      submit "$step" search "$last" "$EVALS/$NAME-$step-search8-policy.jsonl" 12:00:00 $SEARCH_ARGS
    fi
  fi
  if [ "${TRACTOR_AUTO_STOP:-0}" = 1 ] && [ ! -e "$RUN_DIR/STOP" ]; then
    # shellcheck disable=SC2086
    python "$REPO/research/scripts/convergence.py" --evals "$EVALS" --run "$NAME" \
      --stop-file "$RUN_DIR/STOP" ${TRACTOR_CONVERGENCE_ARGS:-} >/dev/null 2>&1 || true
    [ -e "$RUN_DIR/STOP" ] && echo "milestone_evals: converged, wrote $RUN_DIR/STOP: $(head -c 300 "$RUN_DIR/STOP")"
  fi
}

if [ "$ONCE" = --once ]; then
  pass 0
  exit 0
fi
while :; do
  pass 1
  sleep "${TRACTOR_EVAL_POLL_S:-300}"
done
