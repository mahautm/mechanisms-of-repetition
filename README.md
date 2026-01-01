# Natural repetition and copying in language models

Code, configurations and result tables for the paper. Models repeat in two situations: on their own after ordinary text
(**Natural**), and when the prompt itself is repeated (**Copying**). We follow both over training, find the attention heads
they depend on, and test how sampling affects them.

## Reproduce the figures and numbers (CPU, under a minute)

```bash
pip install -r requirements.txt        # Python 3.11 or later
python -m repetition.paper
```

This reads the tables in `data/tables/` (3 MB) and writes:

| Paper | File | Code |
|---|---|---|
| Fig. 1, development | `figures/main/fig1_development.pdf` | `repetition/figures/development.py` |
| Fig. 2, heads | `figures/main/fig2_heads.pdf` | `repetition/figures/heads.py` |
| Entropy by number of copies | `figures/main/fig5_entropy_copies.pdf` | `repetition/figures/entropy.py` |
| Appendix figures | `figures/appendix/*.pdf` | the same three files |
| Every table and reported number | `results.md` | `repetition/report.py` |

`results.md` has one section per experiment: development, final models, decoding, generation length, newlines, random
initialisations, single heads (absolute and relative thresholds, ten strongest), head sets, small head sets (same loop, suppressing
heads, loss), dependence on copying heads over training, head types, direct logit attribution,
attention, entropy, sampling, single-token replacement, and number of tokens copied.

## Check the pipeline on a small model

```bash
bash scripts/smoke_test.sh             # Pythia-70M, about two minutes on 8 CPU cores plus downloads
python -m pytest -q tests              # tiny random models; downloads model configurations and one tokenizer
```

## Run the experiments again

```bash
bash scripts/full_pipeline.sh          # lists the steps
bash scripts/full_pipeline.sh all      # one GPU, in order
SHARD=0/8 bash scripts/full_pipeline.sh generate     # or one part per GPU: 0/8 ... 7/8
```

The full set of runs takes several hundred GPU-hours, most of them for `heads`, so use `SHARD` and run only the
steps you need. Finished work is skipped, and an interrupted step can be started again. Raw results go to
`$REPETITION_DATA` (default `results/`); the last step, `tables`, rebuilds `data/tables/` and the figures from them.
Llama-3.2 needs access rights on Hugging Face. We used PyTorch 2.6.0 and Transformers 4.57.6, in float32.

| Step | Experiment files (`configs/exp/`) | Code |
|---|---|---|
| `prompts` | | `core/prompts.py` |
| `generate`, `collect` | `development`, `main`, `table1`, `decoding`, `long1000`, `newline`, `init_survey`, `init_seeds` | `run_sweep.py`, `collect.py`, `table1.py`, `newline.py` |
| `heads`, `head_sets` | `heads` | `ablate.py`, `head_effects.py` |
| `small_sets` | | `small_sets.py` |
| `attribution` | `attribution` | `attribution/` |
| `attention` | `attention` | `attention.py` |
| `entropy` | | `entropy.py` |
| `sampling` | | `start_hold.py`, `token_scores.py`, `token_stats.py` |
| `single_token` | | `perturb.py` |
| `tables` | | `tables.py`, `figures/`, `report.py` |

`configs/models/` describes each model and its checkpoints. `configs/checkpoints.csv` lists the commit of every checkpoint used.
Sampled generations depend on the batch, so exact reproduction needs the batch sizes in the experiment files.

## Definitions

**Conditions.** In the code and tables: `raw32` and `raw64` are Natural with 32- and 64-token prompts; `icl` is Copying: the
32-token prompt twice.

**Repetition** (`core/detect.py`). A generation, cut at its first end-of-text token, repeats if it ends in at least two
identical consecutive copies of a cycle of up to 500 tokens.
- *Unfinished last copy:* the cycle is read backwards from the last token, so `ABC ABC AB` counts, as `CAB CAB` preceded by `AB`.
- *Short cycle inside a longer one:* cycle length, onset and number of copies come from the period whose repeating part starts
  earliest. On a tie the shortest period is used.
- *Single tokens:* one repeated token counts if it fills at least the last four tokens.

**Copying** (`collect.py`). The cycle must be the prompt, starting at any of its tokens. `repeats_any` is the looser version: any cycle.

**Head effects** (`head_effects.py`). C is the logit of the repeated token minus the logit of its strongest competitor. ΔC = C without
the head minus C with it, so a head that supports repetition has a negative ΔC. A head has an effect if the absolute
value of the mean ΔC is at least 0.1 and q < 0.05 (Wilcoxon test, Benjamini-Hochberg). Natural uses the prompts that loop,
Copying the prompts that the model copies; Copying is not tested below 50 such prompts.

**Same loop** (`small_sets.py`). After removing heads, a generation keeps its loop if it ends in the intact model's cycle, from any
starting point, with at most 10% of the tokens different. Suppressing heads have a mean ΔC of at least +0.1 and q < 0.05 on
Natural repetition, on the half of the prompts used for ranking.

**Loss.** Mean next-token cross-entropy on the first 512 tokens of 200 documents of the MiniPile test split; the prompts come
from the training split. These documents may be part of the models' training data, so compare losses only within a model.

**Attribution against ablation** (`report.py`). Direct logit attribution is positive for a head that writes towards the
repeated token. It is compared with −ΔC ("support"), so the two have the same sign when they agree.
