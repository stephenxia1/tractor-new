#!/usr/bin/env bash
# A training run on one GPU. Pass the partition and GPU on the command
# line, and tractor.cluster's flags after the script:
#   sbatch -p gpu --gpus=1 research/ycrc/train.sbatch --name zero2-dst3 --resume CKPT ...
# 20 CPUs for 16 rollout workers, as on Modal's H100.
#
# Keeping a long run going without anyone watching:
#   * At the time limit the job requeues itself; the requeued job keeps its
#     id, so tractor.cluster resumes from the run's newest checkpoint
#     (written every 50 steps).
#   * If the trainer fails instead (the group's scratch quota filled on
#     2026-11-27), the job submits itself again with --resume latest, after
#     30 minutes while the quota is short, 5 otherwise (lib.sh,
#     tractor_successor, which also stops a crash from looping).
#   * With TRACTOR_EVAL_EVERY / TRACTOR_SEARCH_EVAL_EVERY / TRACTOR_BACKUP_DIR /
#     TRACTOR_AUTO_STOP set in the submitting shell, milestone_evals.sh runs
#     beside the trainer: milestone evals, project-storage copies, and the
#     convergence stop (a STOP file in the run directory, which ends the run
#     at its next checkpoint).
#   * Every job of the run is logged in <run>/jobs.txt for
#     scripts/compute_ledger.py (compute per milestone).
#SBATCH --job-name=tractor-train
#SBATCH --cpus-per-task=20
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
#SBATCH --output=%x-%j.out
set -uo pipefail
# Slurm runs a copy of this script, so env.sh is found from where the job
# was submitted: always submit from the repository root.
source "$SLURM_SUBMIT_DIR/research/ycrc/env.sh"
# shellcheck source=lib.sh
source "$REPO/research/ycrc/lib.sh"
NAME=$(tractor_arg name "$@")
ROOT=$(tractor_arg root "$@")
RUN_DIR=${ROOT:-$TRACTOR_ROOT}/$NAME
tractor_log_job "$RUN_DIR" train
REQUEUED=0
trap 'echo "time limit near: requeueing"; REQUEUED=1; scontrol requeue "$SLURM_JOB_ID"' USR1
nvidia-smi -L
EVALS_PID=""
if [ "${TRACTOR_EVAL_EVERY:-0}" -gt 0 ] || [ "${TRACTOR_SEARCH_EVAL_EVERY:-0}" -gt 0 ] \
    || [ -n "${TRACTOR_BACKUP_DIR:-}" ] || [ "${TRACTOR_AUTO_STOP:-0}" = 1 ]; then
  bash "$REPO/research/ycrc/milestone_evals.sh" "$RUN_DIR" &
  EVALS_PID=$!
fi
cd "$REPO/research/py"
python -m tractor.cluster train --root "$TRACTOR_ROOT" "$@" &
wait $!
rc=$?
[ -n "$EVALS_PID" ] && kill "$EVALS_PID" 2>/dev/null
[ "$REQUEUED" = 1 ] && exit 0
if [ -s "$RUN_DIR/checkpoints/final.pt" ]; then
  [ -n "$EVALS_PID" ] && bash "$REPO/research/ycrc/milestone_evals.sh" "$RUN_DIR" --once
  # TRACTOR_ON_FINAL: a script to run once when the run ends (mainrun.sh's
  # next phase), here rather than as an afterok dependency, which a
  # resubmitted job (a new id) would leave unsatisfied for ever.
  if [ -n "${TRACTOR_ON_FINAL:-}" ] && [ ! -e "$RUN_DIR/on-final.done" ]; then
    touch "$RUN_DIR/on-final.done"
    (cd "$SLURM_SUBMIT_DIR" && bash "$TRACTOR_ON_FINAL" "$RUN_DIR") || echo "on-final script failed"
  fi
  exit 0
fi
[ "$rc" = 0 ] && exit 0
echo "trainer exited $rc without final.pt"
# The same flags, resuming from the run's newest checkpoint.
NEXT=()
skip=0
for x in "$@"; do
  if [ "$skip" = 1 ]; then skip=0; continue; fi
  case "$x" in
    --resume) skip=1; continue ;;
    --resume=*|--overwrite) continue ;;
  esac
  NEXT+=("$x")
done
tractor_successor train "$RUN_DIR" "$(tractor_newest_step "$RUN_DIR")" \
  research/ycrc/train.sbatch "${NEXT[@]}" --resume latest
exit "$rc"
