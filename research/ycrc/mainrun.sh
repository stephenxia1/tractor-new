#!/usr/bin/env bash
# The main run: soft-target expert iteration from random initialisation,
# every label made in the run (the in-run-labels rule), to a fixed step
# count. Two phases, as zero2 -> zero2-lr1e4 and clean1's trunk:
#   1. <name>: steps 0-3000 at lr 3e-4 (PPOConfig's default), distilling
#      from step 0;
#   2. <name>-lr1e4: from phase 1's step 3000 at lr 1e-4, to --steps
#      (default 10000; no convergence stop).
# Phase 1 submits phase 2 itself when it ends (train.sbatch,
# TRACTOR_ON_FINAL), so a resubmitted phase 1 still hands over.
# To go on past --steps later: $TRACTOR_ROOT/<name>.continue.sh, written
# here, resumes phase 2 from its newest checkpoint (weights, both
# optimisers, the schedule) with new followers:
#   bash $TRACTOR_ROOT/main1.continue.sh 15000 [--submit]
# Everything else is zero2-c1e4-soft-long's recipe: soft targets at tau 2,
# 2 x 32 follower cores on `week`, top 3 at c 0.99; distillation as
# zero2-c1e4-soft-dh96 (lr 3e-4, 96 minibatches a step; README,
# "Distilling harder still"). Each phase evaluates its milestones from
# inside its training job against smart-v18 / v28 / v34 / v35 / v36:
# policy every 500 steps, searched every 2500, and both at its last;
# copies them to project storage; and logs its jobs for
# scripts/compute_ledger.py.
# Run from the repository root of a code snapshot, on a login node:
#   research/ycrc/mainrun.sh [--name main1] [--seed 5] [--steps 10000] [--worlds 4] \
#     [--distill-lr 3e-4] [--distill-steps 96] [--followers 2] [--account cpsc4880] [--submit]
# Without --submit it prints what it would submit and submits nothing.
# --followers: 32-core follower tasks on `week` (its QOS caps a user at
# 128 CPUs, so at most 4, with nothing else of ours on `week`).
set -euo pipefail
NAME=main1 SEED=5 STEPS=10000 WORLDS=4 DLR=3e-4 DSTEPS=96 NFOLLOW=2 ACCOUNT=cpsc4880 DRY=1
P1_STEPS=3000
GPU_OPTS="-p gpu --gres=gpu:l40s:1 --mem=160G --time=2-00:00:00"
CPU_OPTS="-p week --time=2-00:00:00"
while [ $# -gt 0 ]; do
  case "$1" in
    --name) NAME="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --steps) STEPS="$2"; shift 2 ;;
    --worlds) WORLDS="$2"; shift 2 ;;
    --distill-lr) DLR="$2"; shift 2 ;;
    --distill-steps) DSTEPS="$2"; shift 2 ;;
    --followers) NFOLLOW="$2"; shift 2 ;;
    --account) ACCOUNT="$2"; shift 2 ;;
    --submit) DRY=0; shift ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
[ -f research/ycrc/train.sbatch ] || { echo "run from the repository root" >&2; exit 2; }
[ "$NFOLLOW" -ge 1 ] && [ "$NFOLLOW" -le 4 ] || { echo "--followers must be 1-4" >&2; exit 2; }
[ "$STEPS" -gt "$P1_STEPS" ] || { echo "--steps must be above phase 1's $P1_STEPS" >&2; exit 2; }
ARRAY=0-$((NFOLLOW - 1))
SNAPSHOT=$(pwd)
: "${TRACTOR_ROOT:?set TRACTOR_ROOT (scratch: runs, labels and records)}"
P1=$NAME
P2=$NAME-lr1e4
BACKUP=$HOME/project/tractor-runs
for r in "$P1" "$P2"; do
  if [ -e "$TRACTOR_ROOT/$r" ] && [ "$DRY" = 0 ]; then
    echo "$TRACTOR_ROOT/$r exists; not training over it" >&2; exit 1
  fi
done

COMMON="--arch v5 --hands 1024 --length-buckets 4 --checkpoint-every 50 --keep-last 12 \
  --rollout-workers 16 --eval-every 0 --fixed-shapes --cuda-graphs --rollout-forwards compiled \
  --bury-policy --random-burial-frac 0.2 --bury-samples 4 --no-bury-scale-minibatch \
  --bury-reward playout --bury-landlords 512 --warmup-steps 300 --play-phase-steps 200 \
  --declare-phase-steps 100 --declare-hands 1024 --seed $SEED \
  --distill-coef 1.0 --distill-lr $DLR --distill-steps $DSTEPS --distill-minibatch 512 \
  --distill-target soft --distill-tau 2 --distill-reload-every 25 \
  --distill-window-rows 200000 --distill-max-age 150"
FOLLOW="--hands 16 --worlds $WORLDS --top-k 3 --confident 0.99 --keep 20 --cleanup"
EVAL_ENV="TRACTOR_ROOT=$TRACTOR_ROOT,TRACTOR_EVAL_EVERY=500,TRACTOR_SEARCH_EVAL_EVERY=2500"

run() {  # print, or run, a command line; prints the job id when it submits
  if [ "$DRY" = 1 ]; then echo "+ $*" >&2; echo "DRYRUN"; else "$@" | cut -d';' -f1; fi
}

# Phase 2's submission, run by phase 1's training job when it ends.
NEXT=$TRACTOR_ROOT/$P1.next.sh
next_script() {
  cat <<EOF
#!/usr/bin/env bash
# Phase 2 of $NAME (written by mainrun.sh $(date -u +%FT%TZ)); run once by
# phase 1's train.sbatch from the repository root when phase 1 ends.
set -euo pipefail
unset TRACTOR_ON_FINAL
export TRACTOR_ROOT=$TRACTOR_ROOT
T=\$(sbatch --parsable -A $ACCOUNT $GPU_OPTS \\
  --export=ALL,$EVAL_ENV,TRACTOR_BACKUP_DIR=$BACKUP/$P2/milestones \\
  research/ycrc/train.sbatch --name $P2 --resume $TRACTOR_ROOT/$P1/milestones/step_$(printf %07d $P1_STEPS).pt \\
  --steps $STEPS --lr 1e-4 $COMMON --distill-paths "$TRACTOR_ROOT/distill/$P2/s*.npz" | cut -d';' -f1)
F=\$(sbatch --parsable -A $ACCOUNT $CPU_OPTS --array=$ARRAY --dependency=after:\$T \\
  research/ycrc/follow.sbatch --run-dir $TRACTOR_ROOT/$P2 --out-dir $TRACTOR_ROOT/distill/$P2 \\
  $FOLLOW --initial-checkpoint auto | cut -d';' -f1)
echo "\$(date -u +%FT%TZ) $P2: train \$T followers \$F" >> $TRACTOR_ROOT/$NAME-jobs.txt
EOF
}

# Going on past --steps, by hand, whenever it is wanted.
CONT=$TRACTOR_ROOT/$NAME.continue.sh
continue_script() {
  cat <<EOF
#!/usr/bin/env bash
# Continue $P2 (phase 2 of $NAME; written by mainrun.sh $(date -u +%FT%TZ))
# from its newest checkpoint to a new total step count, with new followers,
# the same recipe and the same milestone evals:
#   bash $CONT STEPS [--submit]
# Without --submit it prints what it would do. The finished run's final.pt
# is moved aside (to final.pt.<step>; the step_*.pt it equals stays), since
# the followers and train.sbatch read final.pt as the end of the run.
set -euo pipefail
STEPS=\${1:?usage: \$0 TOTAL_STEPS [--submit]}
DRY=1; [ "\${2:-}" = --submit ] && DRY=0
RUN=$TRACTOR_ROOT/$P2
export TRACTOR_ROOT=$TRACTOR_ROOT
cd $SNAPSHOT
last=\$(ls "\$RUN"/checkpoints/step_*.pt 2>/dev/null | sed 's/.*step_0*//; s/\\.pt\$//' | sort -n | tail -n 1)
[ -n "\$last" ] || { echo "no step checkpoint in \$RUN/checkpoints" >&2; exit 1; }
[ "\$STEPS" -gt "\$last" ] || { echo "already at step \$last; give more than that" >&2; exit 2; }
job=\$(awk '\$2 == "train" {j = \$1} END {print j}' "\$RUN/jobs.txt" 2>/dev/null)
if [ -n "\$job" ] && [ -n "\$(squeue -h -j "\$job" -o %i 2>/dev/null)" ]; then
  echo "$P2's trainer (job \$job) is still queued or running" >&2; exit 1
fi
echo "$P2: from step \$last to \$STEPS"
[ "\$DRY" = 1 ] && { echo "(dry run; --submit to submit)"; exit 0; }
[ -e "\$RUN/checkpoints/final.pt" ] && mv "\$RUN/checkpoints/final.pt" "\$RUN/checkpoints/final.pt.\$last"
T=\$(sbatch --parsable -A $ACCOUNT $GPU_OPTS \\
  --export=ALL,$EVAL_ENV,TRACTOR_BACKUP_DIR=$BACKUP/$P2/milestones \\
  research/ycrc/train.sbatch --name $P2 --resume latest \\
  --steps \$STEPS --lr 1e-4 $COMMON --distill-paths "$TRACTOR_ROOT/distill/$P2/s*.npz" | cut -d';' -f1)
F=\$(sbatch --parsable -A $ACCOUNT $CPU_OPTS --array=$ARRAY --dependency=after:\$T \\
  research/ycrc/follow.sbatch --run-dir \$RUN --out-dir $TRACTOR_ROOT/distill/$P2 \\
  $FOLLOW --initial-checkpoint '' | cut -d';' -f1)
echo "\$(date -u +%FT%TZ) $P2 continued from \$last to \$STEPS: train \$T followers \$F" | tee -a $TRACTOR_ROOT/$NAME-jobs.txt
EOF
}
if [ "$DRY" = 1 ]; then
  echo "--- $NEXT:" >&2; next_script >&2
  echo "--- $CONT:" >&2; continue_script >&2
else
  next_script > "$NEXT"
  continue_script > "$CONT"
fi

# shellcheck disable=SC2086
T1=$(run sbatch --parsable -A "$ACCOUNT" $GPU_OPTS \
  --export="ALL,$EVAL_ENV,TRACTOR_BACKUP_DIR=$BACKUP/$P1/milestones,TRACTOR_ON_FINAL=$NEXT" \
  research/ycrc/train.sbatch --name "$P1" --steps "$P1_STEPS" $COMMON \
  --distill-paths "$TRACTOR_ROOT/distill/$P1/s*.npz")
# The first followers wait for phase 1's first checkpoint (--initial-checkpoint '').
# shellcheck disable=SC2086
F1=$(run sbatch --parsable -A "$ACCOUNT" $CPU_OPTS --array="$ARRAY" --dependency="after:$T1" \
  research/ycrc/follow.sbatch --run-dir "$TRACTOR_ROOT/$P1" --out-dir "$TRACTOR_ROOT/distill/$P1" \
  $FOLLOW --initial-checkpoint '')
line="$(date -u +%FT%TZ) $NAME (seed $SEED, to step $STEPS, $WORLDS worlds, $NFOLLOW followers, distill lr $DLR x $DSTEPS): phase 1 train $T1 followers $F1; phase 2 from $NEXT; continue with $CONT"
if [ "$DRY" = 1 ]; then echo "$line (dry run)"; else echo "$line" | tee -a "$TRACTOR_ROOT/$NAME-jobs.txt"; fi
