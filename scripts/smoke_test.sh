#!/usr/bin/env bash
# Runs the pipeline end to end on Pythia-70M with a few prompts (CPU or GPU, a few minutes, downloads about 1 GB).
# Results go to a separate folder: bash scripts/smoke_test.sh [FOLDER]
set -euo pipefail
cd "$(dirname "$0")/.."
export REPETITION_DATA="$(realpath -m "${1:-smoke_results}")"
mkdir -p "$REPETITION_DATA/tasks"
python -m repetition.core.prompts
python -m repetition.run_sweep plan smoke > "$REPETITION_DATA/tasks/smoke.jsonl"
python -m repetition.run_sweep run --tasks "$REPETITION_DATA/tasks/smoke.jsonl"
python -m repetition.collect smoke
for part in ablate ablate_sets; do
  python -m repetition.run_analysis plan smoke_heads --only $part > "$REPETITION_DATA/tasks/$part.jsonl"
  python -m repetition.run_analysis run --tasks "$REPETITION_DATA/tasks/$part.jsonl"
done
python -m repetition.small_sets pythia-70m step143000 copying --exp smoke_heads --block sets --prompts 10 --draws 1 --docs 4 --new-tokens 64
echo "smoke test finished: $REPETITION_DATA"
