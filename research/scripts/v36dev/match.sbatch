#!/usr/bin/env bash
# smart-v36 development matches (Bouchet), one arm per line of ARMS_FILE:
#   NAME|A-SPEC|B-BOT|DEALS|SEED|PRE-PLAY
# Each arm's deals are split over all cores; arms run one after another.
#   sbatch -p day -A cpsc4880 -c 32 research/scripts/v36dev/match.sbatch arms.txt
# Runs from a development copy of the repository (D below), not the
# project checkout: run snapshots link that checkout's packages/, so an
# engine edit there would reach running jobs. D holds packages/,
# research/src and research/scripts copied in, and a node_modules of
# links to the project checkout's, except @tractor/* pointing at D's own
# packages.
#SBATCH --job-name=v36dev
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=6:00:00
#SBATCH --output=%x-%j.out
set -uo pipefail
S=/nfs/roberts/scratch/cpsc4880/cpsc4880_sx279
D=$S/work/v36dev
source $HOME/project/tractor-new/research/ycrc/env.sh >/dev/null 2>&1
export PATH="$D/node_modules/.bin:$PATH"
cd $D
NP=${SLURM_CPUS_PER_TASK:-4}
while IFS='|' read -r name aspec bbot deals seed pre; do
  [ -z "$name" ] && continue
  case "$name" in \#*) continue ;; esac
  echo "$(date +%T) $name: $aspec vs $bbot, $deals deals, seed $seed, $pre"
  t0=$(date +%s)
  for i in $(seq 0 $((NP - 1))); do
    node --import tsx research/scripts/v36dev/match.ts --a "$aspec" --b "$bbot" --deals "$deals" \
      --seed "$seed" --pre-play "$pre" --shards $NP --shard $i --out results/$name.s$i.jsonl \
      2> results/$name.s$i.err &
  done
  wait
  cat results/$name.s*.jsonl >> results/$name.jsonl 2>/dev/null
  rm -f results/$name.s*.jsonl
  for f in results/$name.s*.err; do [ -s "$f" ] && { echo "== $f"; tail -5 "$f"; }; done
  rm -f results/$name.s*.err
  echo "$(date +%T) $name done in $(( $(date +%s) - t0 )) s: $(grep -c . results/$name.jsonl) deals"
  python3 research/scripts/v36dev/paired.py results/$name.jsonl
done < "$1"
