#!/usr/bin/env bash
# One checkpoint against the fair bots (smart-v18 / v28 / v34) and the
# benchmarks smart-v35 / v36 (since 2026-11-30), 1540 duplicate deals each,
# each bot on deals of its own (cluster eval's defaults; the fair three took
# about 35 min on an L40S), with its own declarations and burials (the forwards
# want a GPU; the bots want the CPUs). Records append to --out in
# modal_eval.py's layout. Add --deals 770 --no-seed-per-bot for the old
# setup, e.g. a searched eval that must pair with an old plain record.
#   sbatch -p gpu --gpus=1 research/ycrc/eval.sbatch \
#     --checkpoint "$TRACTOR_ROOT/zero2-dst3/milestones/step_0005250.pt" \
#     --out "$TRACTOR_ROOT/evals/zero2-dst3-5250-policy.jsonl"
# Add --search-worlds 8 --search-confident 0.99 for search.
# On a CPU partition (no --gpus) add --procs 16: the shards then run in
# 16 processes rather than as threads of one (tractor.cluster eval).
#SBATCH --job-name=tractor-eval
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH --time=8:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
# Slurm runs a copy of this script, so env.sh is found from where the job
# was submitted: always submit from the repository root.
source "$SLURM_SUBMIT_DIR/research/ycrc/env.sh"
cd "$REPO"
python -m tractor.cluster eval --workers "$SLURM_CPUS_PER_TASK" "$@"
