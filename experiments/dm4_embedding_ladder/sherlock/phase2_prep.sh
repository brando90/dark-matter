#!/bin/bash
# E5 phase 2 data (2026-11-30): fetch 32 train shards (sha256-checked), tokenize only the two tokenizers phase 2 uses (neox, own bpe8k),
# stats, then submit the phase 2 pool after the tokenization. Run from $SCRATCH/dm4 on a login node (only sbatch calls, no heavy work):
#   bash code/experiments/dm4_embedding_ladder/sherlock/phase2_prep.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/env.sh"
mkdir -p "$DM4/logs" "$DM4/phase2"
cd "$DM4"
M="--mail-type=FAIL --mail-user=brandojazz@gmail.com,brando.science@gmail.com"
f=$(sbatch --parsable --chdir="$DM4" -p normal -c 4 --mem=16G -t 04:00:00 -J dm4-p2fetch $M -o "$DM4/logs/p2fetch-%j.log" \
  --wrap "source $HERE/env.sh; cd $CODE; python prep.py --root $DM4 fetch --train-shards 32 && echo FETCH_OK")
t1=$(sbatch --parsable --chdir="$DM4" -p normal -c 8 --mem=64G -t 12:00:00 -J dm4-p2tok-neox --dependency=afterok:$f $M -o "$DM4/logs/p2tok-neox-%j.log" \
  --wrap "source $HERE/env.sh; cd $CODE; python prep.py --root $DM4 tokenize --tokenizers neox && echo TOK_OK")
t2=$(sbatch --parsable --chdir="$DM4" -p normal -c 8 --mem=64G -t 12:00:00 -J dm4-p2tok-bpe8k --dependency=afterok:$f $M -o "$DM4/logs/p2tok-bpe8k-%j.log" \
  --wrap "source $HERE/env.sh; cd $CODE; python prep.py --root $DM4 tokenize --tokenizers bpe8k && echo TOK_OK")
s=$(sbatch --parsable --chdir="$DM4" -p normal -c 2 --mem=16G -t 01:00:00 -J dm4-p2stats --dependency=afterok:$t1:$t2 $M -o "$DM4/logs/p2stats-%j.log" \
  --wrap "source $HERE/env.sh; cd $CODE; python prep.py --root $DM4 stats && echo STATS_OK")
p=$(CODE="$CODE" sbatch --parsable --export=ALL --chdir="$DM4" --dependency=afterok:$s "$HERE/phase2_pool.sbatch")
echo "fetch=$f tok_neox=$t1 tok_bpe8k=$t2 stats=$s pool=$p" | tee "$DM4/jobs_e5_phase2.txt"
