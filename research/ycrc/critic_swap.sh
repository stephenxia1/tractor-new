#!/usr/bin/env bash
# A trained policy under a new critic (train/critic_warmup.py, 2026-11-25):
#   1. the trainer resumes --resume's actor under --arch's critic (default
#      v5-cards: v5's networks with the card critic), fits the fresh critic
#      alone for --warmup-rounds rounds of play by the frozen policy, then
#      trains plain PPO to --to (no learner step is spent on the warm-up);
#   2. its milestones at TO-750 / TO-500 / TO-250 / TO against the three
#      fair bots, 770 deals, seed 20260923, as round3.sh measures them, to
#      pair with a control resumed from the same checkpoint (--control,
#      trained and measured elsewhere; default zero2-c1e4-ppo).
# Run on a login node from the repository root:
#   research/ycrc/critic_swap.sh --gpu <gpu partition> [--account A] [--submit]
# Without --submit it prints the sbatch commands and submits nothing.
# Options: --resume CK (default $TRACTOR_ROOT/ckpt/zero2-c1e4-5000.pt),
# --name RUN (default zero2-c1e4-cards), --arch (default v5-cards),
# --warmup-rounds N (default 100), --to STEP (default 6000), --seed N
# (default TrainConfig's, as the control).
set -euo pipefail
GPU="" ACCOUNT="" DRY=1 RESUME="" RUN=zero2-c1e4-cards ARCH=v5-cards WARM=100 TO=6000 SEED=""
CONTROL=zero2-c1e4-ppo
while [ $# -gt 0 ]; do
  case "$1" in
    --gpu) GPU="$2"; shift 2 ;;
    --account) ACCOUNT="$2"; shift 2 ;;
    --resume) RESUME="$2"; shift 2 ;;
    --name) RUN="$2"; shift 2 ;;
    --arch) ARCH="$2"; shift 2 ;;
    --warmup-rounds) WARM="$2"; shift 2 ;;
    --to) TO="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --control) CONTROL="$2"; shift 2 ;;
    --submit) DRY=0; shift ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
[ -n "$GPU" ] || { echo "need --gpu" >&2; exit 2; }
[ -f research/ycrc/train.sbatch ] || { echo "run from the repository root" >&2; exit 2; }
ACCT=(); [ -n "$ACCOUNT" ] && ACCT=(-A "$ACCOUNT")
SEEDA=(); [ -n "$SEED" ] && SEEDA=(--seed "$SEED")
: "${TRACTOR_ROOT:=$HOME/project/tractor-runs}"
CK=${RESUME:-$TRACTOR_ROOT/ckpt/zero2-c1e4-5000.pt}
EVALS=$TRACTOR_ROOT/evals
JOBS=$TRACTOR_ROOT/critic-swap-$RUN-jobs.txt
MILESTONES="$((TO - 750)) $((TO - 500)) $((TO - 250)) $TO"
if [ "$DRY" = 0 ]; then
  [ -f "$CK" ] || { echo "missing $CK" >&2; exit 1; }
  [ -e "$TRACTOR_ROOT/$RUN" ] && { echo "$TRACTOR_ROOT/$RUN exists; not training over it" >&2; exit 1; }
  mkdir -p "$EVALS"
fi

N=0
submit() {  # VAR sbatch-arguments...: VAR gets the job id (dry run: a stand-in)
  local _submit_var=$1 _submit_id
  shift
  if [ "$DRY" = 1 ]; then
    N=$((N + 1))
    _submit_id="DRY$N"
    echo "$_submit_id: sbatch $*" >&2
  else
    _submit_id=$(sbatch --parsable "$@" | cut -d';' -f1)
  fi
  printf -v "$_submit_var" '%s' "$_submit_id"
}

# round3.sh's COMMON with the critic's architecture: the control's settings.
COMMON="--arch $ARCH --hands 1024 --lr 1e-4 --length-buckets 4 --checkpoint-every 50 \
  --keep-last 12 --rollout-workers 16 --eval-every 0 --fixed-shapes --cuda-graphs \
  --rollout-forwards compiled --bury-policy --random-burial-frac 0.2 --bury-samples 4 \
  --no-bury-scale-minibatch --bury-reward playout --bury-landlords 512 \
  --warmup-steps 300 --play-phase-steps 200 --declare-phase-steps 100 --declare-hands 1024"

# shellcheck disable=SC2086
submit TRAIN -p "$GPU" ${ACCT[@]+"${ACCT[@]}"} --gpus=1 research/ycrc/train.sbatch \
  --name "$RUN" --resume "$CK" --steps "$TO" $COMMON --critic-warmup-rounds "$WARM" \
  ${SEEDA[@]+"${SEEDA[@]}"}
EVAL_IDS=()
for step in $MILESTONES; do
  ck=$TRACTOR_ROOT/$RUN/milestones/$(printf 'step_%07d.pt' "$step")
  submit id -p "$GPU" ${ACCT[@]+"${ACCT[@]}"} --gpus=1 --dependency="afterok:$TRAIN" \
    research/ycrc/eval.sbatch --checkpoint "$ck" --out "$EVALS/$RUN-$step-policy.jsonl"
  EVAL_IDS+=("$id")
done

{
  echo "# critic swap, $( [ "$DRY" = 1 ] && echo "dry run" || echo "submitted") $(date -u +%FT%TZ); $CK's actor under --arch $ARCH, $WARM warm-up rounds, to step $TO${SEED:+, seed $SEED}"
  echo "$RUN $TRAIN"
  echo "evals ${EVAL_IDS[*]}"
  echo "# report, once every record exists, against $CONTROL (B - A per milestone, then pooled):"
  printf 'python research/scripts/tab_evals.py --paired'
  for step in $MILESTONES; do
    printf ' \\\n  %s %s' "$EVALS/$CONTROL-$step-policy-r3.jsonl" "$EVALS/$RUN-$step-policy.jsonl"
  done
  echo
} | if [ "$DRY" = 1 ]; then cat; else tee "$JOBS"; fi
