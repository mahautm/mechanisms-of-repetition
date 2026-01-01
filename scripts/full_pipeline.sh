#!/usr/bin/env bash
# Reproduces the raw results. Needs a GPU for the steps marked GPU; every step can be repeated, finished work is skipped.
#
#   bash scripts/full_pipeline.sh STEP [STEP ...]        STEP: prompts generate collect heads head_sets small_sets
#                                                              attribution attention entropy sampling single_token
#                                                              tables, or all
#   SHARD=i/K bash scripts/full_pipeline.sh generate     run part i of K (one job per GPU); then once: collect
#
# Results go to $REPETITION_DATA (default: results/).
set -euo pipefail
cd "$(dirname "$0")/.."
export REPETITION_DATA="${REPETITION_DATA:-$PWD/results}"
SHARD="${SHARD:-0/1}"
TASKS="$REPETITION_DATA/tasks"; mkdir -p "$TASKS"
RUNS="development main table1 decoding long1000 newline init_survey init_seeds"
PY14="step0 step1000 step2000 step5000 step10000 step36000 step100000 step143000"
PY70="step0 step1000 step5000 step10000 step100000 step143000"
OL1="step5000-tokens10B step36000-tokens75B step1454000-tokens3048B"
OL2="stage1-step0-tokens0B stage1-step1000-tokens3B stage1-step2000-tokens5B stage1-step5000-tokens11B stage1-step10000-tokens21B stage1-step36000-tokens76B stage1-step100000-tokens210B stage1-step1907359-tokens4001B"

run() {        # run MODULE EXPERIMENT [ANALYSIS]: plan, download the weights, run this shard
  local f="$TASKS/$2${3:+-$3}.${SHARD/\//of}.jsonl"
  python -m repetition.$1 plan "$2" ${3:+--only "$3"} > "$f"
  python -m repetition.$1 stage --tasks "$f"
  python -m repetition.$1 run --tasks "$f" --shard "$SHARD"
}

prompts()      { python -m repetition.core.prompts; }                                   # downloads MiniPile
generate()     { for e in $RUNS; do run run_sweep $e; done; }                           # GPU
collect()      { for e in $RUNS; do python -m repetition.collect $e; done; python -m repetition.table1; python -m repetition.newline; }
heads()        { run run_analysis heads ablate; }                                       # GPU, the longest step
head_sets()    { run run_analysis heads ablate_sets; }                                  # GPU, after heads
small_sets()   {                                                                        # GPU, after head_sets
  for f in copying natural suppress; do
    python -m repetition.small_sets pythia-1.4b step143000 $f
    python -m repetition.small_sets olmo2-0425-1b stage1-step1907359-tokens4001B $f
  done
}
attribution()  { run run_analysis attribution; }                                        # GPU
attention()    { run run_analysis attention; }                                          # GPU
entropy()      {                                                                        # GPU
  python -m repetition.entropy build main pythia-1.4b pythia-70m olmo2-0425-1b olmo1b-0724
  python -m repetition.entropy forced pythia-1.4b $PY14
  python -m repetition.entropy forced pythia-70m $PY70
  python -m repetition.entropy forced olmo2-0425-1b $OL2
  python -m repetition.entropy forced olmo1b-0724 $OL1
  python -m repetition.entropy stats
}
sampling()     {                                                                        # GPU
  python -m repetition.start_hold
  python -m repetition.token_scores run pythia-1.4b olmo2-0425-1b olmo1b-0724 pythia-70m
  python -m repetition.token_stats
}
single_token() {                                                                        # GPU
  python -m repetition.perturb run pythia-1.4b step5000 step143000
  python -m repetition.perturb run olmo2-0425-1b stage1-step5000-tokens11B stage1-step1907359-tokens4001B
  python -m repetition.perturb run olmo1b-0724 step1454000-tokens3048B
  python -m repetition.perturb run pythia-70m step143000
  python -m repetition.perturb stats
}
tables()       { python -m repetition.head_effects; python -m repetition.tables; python -m repetition.paper; }

[ $# -gt 0 ] || { sed -n '2,9p' "$0"; exit 1; }
[ "$1" = all ] && set -- prompts generate collect heads head_sets small_sets attribution attention entropy sampling single_token tables
for step in "$@"; do echo "== $step"; $step; done
