# Helpers for the job scripts (train.sbatch, follow.sbatch, milestone_evals.sh).
#   source "$REPO/research/ycrc/lib.sh"
# Every write here is best effort: when the group's scratch quota is full
# (it filled on 2026-11-27 and killed a run), a failed log line must not
# stop a job from resubmitting itself.

# tractor_arg NAME ARGS...: the value of --NAME (or --NAME=V) in ARGS, last one wins.
tractor_arg() {
  local name=$1 v="" prev=""
  shift
  for a in "$@"; do
    [ "$prev" = "--$name" ] && v=$a
    case "$a" in --"$name"=*) v=${a#--"$name"=} ;; esac
    prev=$a
  done
  printf '%s' "$v"
}

# The job's own id, an array task's as ID_TASK.
tractor_job_id() {
  if [ -n "${SLURM_ARRAY_TASK_ID:-}" ] && [ -n "${SLURM_ARRAY_JOB_ID:-}" ]; then
    printf '%s_%s' "$SLURM_ARRAY_JOB_ID" "$SLURM_ARRAY_TASK_ID"
  else
    printf '%s' "${SLURM_JOB_ID:-local}"
  fi
}

# tractor_log_job RUN_DIR ROLE [JOBID]: one line in RUN_DIR/jobs.txt, which
# scripts/compute_ledger.py reads to count the run's compute.
tractor_log_job() {
  local id=${3:-$(tractor_job_id)}
  { mkdir -p "$1" && echo "$id $2 $(date -u +%FT%TZ)" >> "$1/jobs.txt"; } 2>/dev/null || true
}

# The newest step_*.pt in RUN_DIR/checkpoints, as a number (-1: none).
tractor_newest_step() {
  local f
  f=$(ls "$1"/checkpoints/step_*.pt 2>/dev/null | sort | tail -1)
  if [ -z "$f" ]; then echo -1; return; fi
  f=$(basename "$f" .pt)
  echo $((10#${f#step_}))
}

# Free space on the filesystem holding TRACTOR_ROOT, in GiB ("" if unknown).
# On Bouchet `df` on scratch reports the group's quota, so this is the
# group's headroom, not the disk's.
tractor_free_gb() {
  df --output=avail -BG "${TRACTOR_ROOT:-.}" 2>/dev/null | tail -1 | tr -dc 0-9
}

# tractor_successor KIND RUN_DIR STEP SCRIPT ARGS...
# After a failure (not the time limit, which requeues), submit SCRIPT ARGS
# again as a new job with this job's partition, account, GPU, memory and
# time limit, starting after a delay: 30 minutes while the group quota has
# less than TRACTOR_MIN_FREE_GB (default 300) free, else 5. Gives up after
# TRACTOR_MAX_RETRIES (default 48) resubmits of this run and kind, and, when
# space was not short, after a failure that made no progress since the
# last one (a crash, not the quota: retrying would only crash again).
# Counters live in $HOME/.tractor-retries, off the filesystem that fills.
tractor_successor() {
  local kind=$1 run_dir=$2 step=$3 script=$4
  shift 4
  local dir=$HOME/.tractor-retries
  mkdir -p "$dir" 2>/dev/null
  local key
  key=$dir/$(basename "$run_dir")-$kind${SLURM_ARRAY_TASK_ID:+-$SLURM_ARRAY_TASK_ID}
  local n=0 last=-2
  [ -f "$key" ] && read -r n last < "$key"
  local free short=0 delay=5
  free=$(tractor_free_gb)
  if [ -n "$free" ] && [ "$free" -lt "${TRACTOR_MIN_FREE_GB:-300}" ]; then short=1; delay=30; fi
  if [ "$n" -ge "${TRACTOR_MAX_RETRIES:-48}" ]; then
    echo "tractor_successor: $kind failed $n times; not resubmitting" | tee -a "$dir/log"
    return 1
  fi
  if [ "$short" = 0 ] && [ "$step" = "$last" ]; then
    echo "tractor_successor: $kind made no progress since its last failure (step $step," \
      "${free:-?} GiB free); not resubmitting" | tee -a "$dir/log"
    return 1
  fi
  local info
  info=$(scontrol show job -o "$SLURM_JOB_ID" 2>/dev/null)
  _f() { tr ' ' '\n' <<<"$info" | sed -n "s/^$1=//p" | head -1; }
  local opts=(--begin="now+${delay}minutes") v
  v=$(_f Partition); [ -n "$v" ] && opts+=(-p "$v")
  v=$(_f Account); [ -n "$v" ] && opts+=(-A "$v")
  v=$(_f MinMemoryNode); [ -n "$v" ] && opts+=(--mem="$v")
  v=$(_f TimeLimit); [ -n "$v" ] && opts+=(--time="$v")
  v=$(_f TresPerNode)
  if [ -n "$v" ] && [ "$v" != "(null)" ]; then v=${v#gres/}; opts+=(--gres="${v#gres:}"); fi
  v=$(_f TresPerJob)
  if [ -n "$v" ] && [ "$v" != "(null)" ]; then
    v=${v#gres/}; v=${v#gres:}; opts+=(--gpus="${v#gpu:}")
  fi
  [ -n "${SLURM_ARRAY_TASK_ID:-}" ] && opts+=(--array="$SLURM_ARRAY_TASK_ID")
  local id
  id=$(cd "${SLURM_SUBMIT_DIR:-.}" && ${TRACTOR_SBATCH:-sbatch} --parsable "${opts[@]}" \
    "$script" "$@" | cut -d';' -f1)
  if [ -z "$id" ]; then
    echo "tractor_successor: resubmitting $kind failed" | tee -a "$dir/log"
    return 1
  fi
  echo "$((n + 1)) $step" > "$key"
  # The new job logs itself to jobs.txt when it starts.
  echo "$(date -u +%FT%TZ) $(basename "$run_dir") $kind failed at step $step (${free:-?} GiB" \
    "free); resubmitted as $id, to start in $delay min" | tee -a "$dir/log"
}
