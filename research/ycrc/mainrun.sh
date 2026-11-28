#!/usr/bin/env bash
# The main run: soft-target expert iteration from random initialisation,
# every label made in the run (the in-run-labels rule), until it stops
# improving. Two phases, as zero2 -> zero2-lr1e4 and clean1's trunk:
#   1. <name>: steps 0-3000 at lr 3e-4 (PPOConfig's default), distilling
#      from step 0;
#   2. <name>-lr1e4: from phase 1's step 3000 at lr 1e-4, until
#      scripts/convergence.py writes its STOP file (ycrc/README.md, 4d).
# Phase 1 submits phase 2 itself when it ends (train.sbatch,
# TRACTOR_ON_FINAL), so a resubmitted phase 1 still hands over.
# Everything else is zero2-c1e4-soft-long's recipe: soft targets at tau 2,
# 2 x 32 follower cores on `week`, top 3 at c 0.99. Each phase evaluates
# its milestones from inside its training job: policy every 500 steps,
# searched every 2500, and both at its last; copies them to project
# storage; and logs its jobs for scripts/compute_ledger.py.
# Run from the repository root of a code snapshot, on a login node:
#   research/ycrc/mainrun.sh [--name main1] [--seed 5] [--worlds 4] \
#     [--distill-lr 1e-4] [--distill-steps 8] [--followers 2] [--account cpsc4880] [--submit]
# Without --submit it prints what it would submit and submits nothing.
# --followers: 32-core follower tasks on `week` (its QOS caps a user at
# 128 CPUs, so at most 4, with nothing else of ours on `week`).
set -euo pipefail
NAME=main1 SEED=5 WORLDS=4 DLR=1e-4 DSTEPS=8 NFOLLOW=2 ACCOUNT=cpsc4880 DRY=1
GPU_OPTS="-p gpu --gres=gpu:l40s:1 --mem=160G --time=2-00:00:00"
CPU_OPTS="-p week --time=2-00:00:00"
while [ $# -gt 0 ]; do
  case "$1" in
    --name) NAME="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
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
ARRAY=0-$((NFOLLOW - 1))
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
  --export=ALL,$EVAL_ENV,TRACTOR_BACKUP_DIR=$BACKUP/$P2/milestones,TRACTOR_AUTO_STOP=1 \\
  research/ycrc/train.sbatch --name $P2 --resume $TRACTOR_ROOT/$P1/milestones/step_0003000.pt \\
  --steps 200000 --lr 1e-4 $COMMON --distill-paths "$TRACTOR_ROOT/distill/$P2/s*.npz" | cut -d';' -f1)
F=\$(sbatch --parsable -A $ACCOUNT $CPU_OPTS --array=$ARRAY --dependency=after:\$T \\
  research/ycrc/follow.sbatch --run-dir $TRACTOR_ROOT/$P2 --out-dir $TRACTOR_ROOT/distill/$P2 \\
  $FOLLOW --initial-checkpoint auto | cut -d';' -f1)
echo "\$(date -u +%FT%TZ) $P2: train \$T followers \$F" >> $TRACTOR_ROOT/$NAME-jobs.txt
EOF
}
if [ "$DRY" = 1 ]; then
  echo "--- $NEXT:" >&2; next_script >&2
else
  next_script > "$NEXT"
fi

# shellcheck disable=SC2086
T1=$(run sbatch --parsable -A "$ACCOUNT" $GPU_OPTS \
  --export="ALL,$EVAL_ENV,TRACTOR_BACKUP_DIR=$BACKUP/$P1/milestones,TRACTOR_ON_FINAL=$NEXT" \
  research/ycrc/train.sbatch --name "$P1" --steps 3000 $COMMON \
  --distill-paths "$TRACTOR_ROOT/distill/$P1/s*.npz")
# The first followers wait for phase 1's first checkpoint (--initial-checkpoint '').
# shellcheck disable=SC2086
F1=$(run sbatch --parsable -A "$ACCOUNT" $CPU_OPTS --array="$ARRAY" --dependency="after:$T1" \
  research/ycrc/follow.sbatch --run-dir "$TRACTOR_ROOT/$P1" --out-dir "$TRACTOR_ROOT/distill/$P1" \
  $FOLLOW --initial-checkpoint '')
line="$(date -u +%FT%TZ) $NAME (seed $SEED, $WORLDS worlds, $NFOLLOW followers, distill lr $DLR x $DSTEPS): phase 1 train $T1 followers $F1; phase 2 from $NEXT"
if [ "$DRY" = 1 ]; then echo "$line (dry run)"; else echo "$line" | tee -a "$TRACTOR_ROOT/$NAME-jobs.txt"; fi
