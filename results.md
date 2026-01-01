# Results

Written by `python -m repetition.report` from `data/tables`.

## Repetition over training

2000 prompts per checkpoint, 256 new tokens, greedy.

| Model | Step | Natural-32 | Natural-64 | Copying | Copying prompt, any loop |
|---|---|---|---|---|---|
| Pythia-1.4B | 0 | 73.3 | 70.7 | 0.0 | 73.2 |
| Pythia-1.4B | 2 | 73.2 | 71.7 | 0.0 | 76.5 |
| Pythia-1.4B | 4 | 81.1 | 81.5 | 0.0 | 80.2 |
| Pythia-1.4B | 8 | 100.0 | 100.0 | 0.0 | 100.0 |
| Pythia-1.4B | 16 | 100.0 | 100.0 | 0.0 | 100.0 |
| Pythia-1.4B | 32 | 100.0 | 100.0 | 0.0 | 100.0 |
| Pythia-1.4B | 64 | 100.0 | 100.0 | 0.0 | 100.0 |
| Pythia-1.4B | 128 | 100.0 | 99.7 | 0.0 | 100.0 |
| Pythia-1.4B | 256 | 99.7 | 99.7 | 0.0 | 99.4 |
| Pythia-1.4B | 512 | 96.5 | 95.2 | 0.0 | 95.8 |
| Pythia-1.4B | 1K | 98.7 | 97.9 | 10.4 | 98.0 |
| Pythia-1.4B | 2K | 92.5 | 92.5 | 58.8 | 96.3 |
| Pythia-1.4B | 3K | 90.6 | 89.9 | 61.6 | 95.5 |
| Pythia-1.4B | 4K | 87.5 | 86.9 | 59.3 | 94.3 |
| Pythia-1.4B | 5K | 90.0 | 88.9 | 63.8 | 96.2 |
| Pythia-1.4B | 7K | 86.0 | 84.5 | 52.2 | 92.5 |
| Pythia-1.4B | 8K | 82.2 | 83.0 | 44.2 | 91.0 |
| Pythia-1.4B | 10K | 80.4 | 80.8 | 49.1 | 91.2 |
| Pythia-1.4B | 20K | 79.8 | 76.8 | 41.8 | 89.6 |
| Pythia-1.4B | 36K | 77.2 | 75.3 | 44.0 | 88.4 |
| Pythia-1.4B | 50K | 77.0 | 71.3 | 40.5 | 87.1 |
| Pythia-1.4B | 71K | 72.0 | 70.0 | 37.9 | 85.4 |
| Pythia-1.4B | 100K | 69.9 | 67.2 | 37.2 | 85.2 |
| Pythia-1.4B | 120K | 68.0 | 65.9 | 30.2 | 82.3 |
| Pythia-1.4B | 143K | 67.8 | 67.0 | 26.2 | 82.2 |
| OLMo-2-1B | 0 | 23.8 | 23.7 | 0.0 | 25.1 |
| OLMo-2-1B | 300 | 96.7 | 96.2 | 0.0 | 96.9 |
| OLMo-2-1B | 1K | 94.5 | 94.2 | 0.0 | 94.0 |
| OLMo-2-1B | 2K | 96.9 | 97.2 | 0.8 | 96.4 |
| OLMo-2-1B | 3K | 95.8 | 95.5 | 26.8 | 97.2 |
| OLMo-2-1B | 4K | 92.2 | 91.8 | 41.5 | 95.5 |
| OLMo-2-1B | 5K | 92.0 | 90.8 | 57.0 | 97.8 |
| OLMo-2-1B | 7K | 91.6 | 92.2 | 54.8 | 96.8 |
| OLMo-2-1B | 8K | 89.0 | 87.9 | 54.5 | 96.4 |
| OLMo-2-1B | 10K | 89.5 | 87.9 | 51.4 | 95.9 |
| OLMo-2-1B | 20K | 89.2 | 87.9 | 37.1 | 96.0 |
| OLMo-2-1B | 36K | 86.0 | 83.8 | 25.8 | 94.8 |
| OLMo-2-1B | 50K | 84.7 | 82.6 | 26.8 | 94.2 |
| OLMo-2-1B | 70K | 83.9 | 83.5 | 24.5 | 93.2 |
| OLMo-2-1B | 100K | 85.2 | 85.1 | 29.5 | 94.0 |
| OLMo-2-1B | 120K | 86.4 | 83.9 | 27.9 | 93.5 |
| OLMo-2-1B | 140K | 83.5 | 80.5 | 24.9 | 91.2 |
| OLMo-2-1B | 300K | 84.5 | 81.2 | 25.6 | 91.8 |
| OLMo-2-1B | 480K | 80.8 | 78.9 | 25.1 | 90.5 |
| OLMo-2-1B | 950K | 78.5 | 76.2 | 33.1 | 91.5 |
| OLMo-2-1B | 1.91M | 74.2 | 73.9 | 28.8 | 87.8 |
| OLMo-1B-0724 | 0 | 27.0 | 27.0 | 0.0 | 33.8 |
| OLMo-1B-0724 | 1K | 97.7 | 98.0 | 0.0 | 97.8 |
| OLMo-1B-0724 | 2K | 98.7 | 97.7 | 3.0 | 98.6 |
| OLMo-1B-0724 | 3K | 97.0 | 95.7 | 15.4 | 98.7 |
| OLMo-1B-0724 | 4K | 96.0 | 95.1 | 29.2 | 98.3 |
| OLMo-1B-0724 | 5K | 93.0 | 92.4 | 45.1 | 98.3 |
| OLMo-1B-0724 | 7K | 92.6 | 91.9 | 53.3 | 97.5 |
| OLMo-1B-0724 | 8K | 91.5 | 90.2 | 54.5 | 98.2 |
| OLMo-1B-0724 | 10K | 89.7 | 87.6 | 61.2 | 96.4 |
| OLMo-1B-0724 | 20K | 89.5 | 88.7 | 42.6 | 95.7 |
| OLMo-1B-0724 | 36K | 86.1 | 84.5 | 35.9 | 95.1 |
| OLMo-1B-0724 | 50K | 82.4 | 80.7 | 32.6 | 93.5 |
| OLMo-1B-0724 | 72K | 84.2 | 82.7 | 25.8 | 94.0 |
| OLMo-1B-0724 | 100K | 81.9 | 81.0 | 33.1 | 93.0 |
| OLMo-1B-0724 | 120K | 82.2 | 79.8 | 33.8 | 92.2 |
| OLMo-1B-0724 | 143K | 78.8 | 76.9 | 24.6 | 91.2 |
| OLMo-1B-0724 | 300K | 81.2 | 80.5 | 35.4 | 92.8 |
| OLMo-1B-0724 | 477K | 80.2 | 79.7 | 26.7 | 91.5 |
| OLMo-1B-0724 | 954K | 76.9 | 73.5 | 28.4 | 89.6 |
| OLMo-1B-0724 | 1.45M | 71.0 | 69.4 | 39.1 | 86.2 |
| Pythia-70M | 0 | 29.8 | 31.0 | 0.0 | 34.6 |
| Pythia-70M | 2 | 31.1 | 31.6 | 0.0 | 35.1 |
| Pythia-70M | 4 | 31.2 | 32.8 | 0.0 | 33.5 |
| Pythia-70M | 8 | 33.4 | 35.0 | 0.0 | 36.6 |
| Pythia-70M | 16 | 100.0 | 100.0 | 0.0 | 100.0 |
| Pythia-70M | 32 | 100.0 | 100.0 | 0.0 | 100.0 |
| Pythia-70M | 64 | 100.0 | 100.0 | 0.0 | 100.0 |
| Pythia-70M | 128 | 100.0 | 100.0 | 0.0 | 100.0 |
| Pythia-70M | 256 | 99.6 | 98.6 | 0.0 | 98.7 |
| Pythia-70M | 512 | 98.0 | 97.4 | 0.0 | 97.1 |
| Pythia-70M | 1K | 99.7 | 99.2 | 2.5 | 99.4 |
| Pythia-70M | 2K | 96.2 | 95.5 | 23.9 | 98.2 |
| Pythia-70M | 3K | 97.0 | 96.7 | 41.3 | 98.3 |
| Pythia-70M | 4K | 95.0 | 95.8 | 50.9 | 97.1 |
| Pythia-70M | 5K | 97.5 | 96.4 | 68.1 | 98.8 |
| Pythia-70M | 7K | 96.4 | 95.9 | 57.0 | 97.9 |
| Pythia-70M | 8K | 96.3 | 95.1 | 62.7 | 98.5 |
| Pythia-70M | 10K | 95.3 | 94.6 | 53.6 | 96.7 |
| Pythia-70M | 20K | 93.9 | 93.8 | 66.6 | 97.5 |
| Pythia-70M | 36K | 93.2 | 93.2 | 57.4 | 95.8 |
| Pythia-70M | 50K | 94.7 | 94.3 | 67.0 | 96.9 |
| Pythia-70M | 71K | 93.0 | 91.0 | 56.4 | 95.7 |
| Pythia-70M | 100K | 94.0 | 92.9 | 62.5 | 96.8 |
| Pythia-70M | 120K | 92.6 | 92.7 | 63.1 | 96.8 |
| Pythia-70M | 143K | 93.3 | 92.8 | 64.7 | 97.2 |

**Copying minus Natural-64 at the final checkpoint, in points (same prompts)**

| Model | The loop is the prompt | Any loop |
|---|---|---|
| Pythia-1.4B | -40.9 [-43.6, -38.1] | 15.2 [12.8, 17.4] |
| OLMo-2-1B | -45.1 [-47.7, -42.2] | 14.0 [11.7, 16.2] |
| OLMo-1B-0724 | -30.3 [-33.2, -27.3] | 16.8 [14.4, 19.2] |

## Final models

1000 prompts, 1000 new tokens, greedy. Every model is run as its tokenizer does by default; the last column is copying with the other setting of the start-of-text token.

| Model | Start token | Natural-32 | Natural-64 | Copying | Copying prompt, any loop | Copying, other setting |
|---|---|---|---|---|---|---|
| Pythia-70M | no | 95.7 [94.3, 96.8] | 96.4 [95.1, 97.4] | 64.2 [61.2, 67.1] | 98.3 | – |
| Pythia-1.4B | no | 80.3 [77.7, 82.6] | 80.3 [77.7, 82.6] | 26.0 [23.4, 28.8] | 90.3 | 11.3 |
| Pythia-6.9B | no | 72.6 [69.8, 75.3] | 74.0 [71.2, 76.6] | 24.7 [22.1, 27.5] | 84.3 | – |
| OLMo-1B-0724 | no | 85.6 [83.3, 87.6] | 87.1 [84.9, 89.0] | 37.8 [34.8, 40.8] | 92.6 | 26.4 |
| OLMo-2-1B | no | 83.3 [80.9, 85.5] | 87.2 [85.0, 89.1] | 25.1 [22.5, 27.9] | 93.0 | 17.8 |
| OLMo-2-7B | no | 70.2 [67.3, 73.0] | 75.7 [72.9, 78.3] | 24.9 [22.3, 27.7] | 84.4 | – |
| Llama-3.2-1B | yes | 84.0 [81.6, 86.1] | 82.8 [80.3, 85.0] | 14.8 [12.7, 17.1] | 88.8 | 34.8 |
| Apertus-8B | yes | 78.2 [75.5, 80.6] | 78.4 [75.7, 80.8] | 14.6 [12.5, 16.9] | 85.7 | 26.6 |

**Natural-64 loops: median [quartiles], in tokens**

| Model | Loops | Cycle length | Onset | Copies |
|---|---|---|---|---|
| Pythia-70M | 964 | 16 [9–27] | 14 [3–45] | 58 [34–105] |
| Pythia-1.4B | 803 | 31 [19–50] | 51 [18–117] | 29 [17–48] |
| Pythia-6.9B | 740 | 34 [21–60] | 63 [21–137] | 24 [13–43] |
| OLMo-1B-0724 | 871 | 31 [20–55] | 49 [18–120] | 28 [16–47] |
| OLMo-2-1B | 872 | 26 [18–44] | 58 [23–114] | 34 [20–52] |
| OLMo-2-7B | 757 | 36 [19–67] | 89 [35–207] | 23 [12–45] |
| Llama-3.2-1B | 828 | 29 [18–52] | 52 [19–116] | 31 [17–52] |
| Apertus-8B | 784 | 35 [19–72] | 75 [29–175] | 24 [11–47] |

## Decoding

Final checkpoints, 1000 prompts, 256 new tokens; Natural-64 / copying. Sampling: mean of 3 seeds.

| Decoding | Pythia-1.4B | OLMo-2-1B | OLMo-1B-0724 |
|---|---|---|---|
| Greedy | 68.5 / 26.0 | 74.4 / 28.5 | 71.3 / 37.8 |
| Top-p 0.5 | 14.2 / 18.5 | 19.0 / 16.2 | 18.2 / 30.0 |
| Top-p 0.9 | 1.3 / 5.6 | 1.0 / 2.4 | 1.1 / 11.6 |
| Top-p 1.0 | 0.6 / 1.3 | 0.5 / 0.2 | 0.4 / 2.3 |
| Repetition penalty 1.2 | 1.1 / 1.8 | 9.1 / 10.6 | 1.0 / 3.0 |
| No repeated 3-gram | 0.5 / 0.0 | 0.0 / 0.0 | 0.1 / 0.0 |

## Generation length

Rates after 256 and 1000 new tokens on the same 1000 prompts.

| Model | Checkpoint | Natural-64, 256 | 1000 | Change | Copying, 256 | Copying, 1000 |
|---|---|---|---|---|---|---|
| OLMo-1B-0724 | step1454000-tokens3048B | 71.3 | 87.1 | 15.8 [13.6, 18.1] | 37.8 | 37.8 |
| OLMo-1B-0724 | step36000-tokens75B | 84.5 | 91.8 | 7.3 [5.7, 9.0] | 34.8 | 34.8 |
| OLMo-1B-0724 | step5000-tokens10B | 92.4 | 95.3 | 2.9 [1.9, 4.1] | 47.6 | 46.8 |
| OLMo-2-1B | main | 74.8 | 87.2 | 12.4 [10.3, 14.5] | 25.2 | 25.1 |
| OLMo-2-1B | stage1-step1907359-tokens4001B | 74.4 | 85.7 | 11.3 [9.3, 13.3] | 28.5 | 28.5 |
| OLMo-2-1B | stage1-step36000-tokens76B | 83.8 | 88.0 | 4.2 [2.9, 5.6] | 26.2 | 26.0 |
| OLMo-2-1B | stage1-step5000-tokens11B | 90.6 | 92.9 | 2.3 [1.4, 3.3] | 57.4 | 57.2 |
| Pythia-1.4B | step143000 | 68.5 | 80.3 | 11.8 [9.7, 13.9] | 26.0 | 26.0 |
| Pythia-1.4B | step36000 | 75.8 | 83.7 | 7.9 [6.2, 9.7] | 42.2 | 42.2 |
| Pythia-1.4B | step5000 | 88.8 | 93.2 | 4.4 [3.2, 5.8] | 63.1 | 63.1 |
| Pythia-70M | step143000 | 93.3 | 96.4 | 3.1 [2.0, 4.4] | 65.4 | 64.2 |

## Removing newlines

Change in points when newlines are removed from the prompt, same 1000 prompts. q: Benjamini-Hochberg.

| Model | Checkpoint | Natural-64 | Copying |
|---|---|---|---|
| OLMo-1B-0724 | step1454000-tokens3048B | -2.0 [-5.3, 1.3], q = 0.36 | -8.7 [-12.1, -5.3], q = 1.2e-05 |
| OLMo-1B-0724 | step5000-tokens10B | 1.7 [-0.4, 3.8], q = 0.23 | -4.2 [-7.1, -1.3], q = 0.018 |
| OLMo-2-1B | main | 1.3 [-2.0, 4.6], q = 0.6 | -0.5 [-3.3, 2.3], q = 0.78 |
| OLMo-2-1B | stage1-step1907359-tokens4001B | 0.6 [-2.4, 3.6], q = 0.78 | -1.8 [-4.8, 1.2], q = 0.36 |
| OLMo-2-1B | stage1-step5000-tokens11B | 0.4 [-1.4, 2.2], q = 0.78 | 2.5 [-0.4, 5.4], q = 0.21 |
| Pythia-1.4B | step143000 | 3.3 [0.3, 6.3], q = 0.085 | 4.7 [1.4, 7.9], q = 0.018 |
| Pythia-1.4B | step2000 | -3.4 [-5.3, -1.6], q = 0.0031 | -4.5 [-7.4, -1.6], q = 0.013 |

## Random initialisations

Natural-64 looping at step 0 over random seeds; no seed copies.

| Size | Scheme | Seeds | Mean | SD | Range | Largest copying rate |
|---|---|---|---|---|---|---|
| 1.4B | Hugging Face default | 20 | 71.6 | 10.1 | 55.9–91.9 | 0.0 |
| 1.4B | Pythia's own | 20 | 67.3 | 6.5 | 57.5–81.2 | 0.0 |
| 160M | Hugging Face default | 50 | 57.8 | 8.9 | 43.5–76.5 | 0.0 |
| 160M | Pythia's own | 50 | 59.1 | 11.5 | 42.3–95.0 | 0.0 |
| 410M | Hugging Face default | 50 | 71.0 | 7.9 | 58.1–87.0 | 0.0 |
| 410M | Pythia's own | 50 | 66.6 | 8.1 | 51.6–85.5 | 0.0 |
| 70M | Hugging Face default | 50 | 36.9 | 10.8 | 22.9–90.2 | 0.0 |
| 70M | Pythia's own | 50 | 44.0 | 9.8 | 28.8–66.9 | 0.0 |

## Heads with an effect

One head removed at a time. An effect: q < .05 and |mean change of C| >= 0.1 nats. Copying is not tested (n.t.) where the model copies fewer than 50 prompts.


**Mean ablation**

| Model | Step | Prompts, Natural / copying | Both | Mainly copying | Mainly Natural | Opposite | Copying, support / suppress | Rank correlation |
|---|---|---|---|---|---|---|---|---|
| Pythia-1.4B | 0 | 707 / n.t. | 0 | n.t. | 0 | 0 | n.t. | n.t. |
| Pythia-1.4B | 1K | 976 / 96 | 6 | 15 | 0 | 0 | 20 / 1 | 0.48 |
| Pythia-1.4B | 2K | 928 / 589 | 14 | 15 | 0 | 0 | 23 / 6 | 0.60 |
| Pythia-1.4B | 5K | 888 / 631 | 19 | 18 | 4 | 0 | 23 / 14 | 0.64 |
| Pythia-1.4B | 10K | 811 / 488 | 15 | 20 | 8 | 1 | 22 / 14 | 0.55 |
| Pythia-1.4B | 36K | 758 / 422 | 17 | 31 | 5 | 0 | 32 / 16 | 0.64 |
| Pythia-1.4B | 143K | 685 / 260 | 25 | 35 | 6 | 0 | 33 / 27 | 0.60 |
| OLMo-2-1B | 0 | 234 / n.t. | 0 | n.t. | 0 | 0 | n.t. | n.t. |
| OLMo-2-1B | 1K | 937 / n.t. | 0 | n.t. | 0 | 0 | n.t. | n.t. |
| OLMo-2-1B | 5K | 906 / 574 | 9 | 14 | 0 | 0 | 21 / 2 | 0.61 |
| OLMo-2-1B | 36K | 838 / 262 | 11 | 20 | 0 | 0 | 24 / 7 | 0.66 |
| OLMo-2-1B | 1.91M | 744 / 285 | 23 | 35 | 1 | 1 | 32 / 27 | 0.64 |
| OLMo-1B-0724 | 0 | 274 / n.t. | 0 | n.t. | 0 | 0 | n.t. | n.t. |
| OLMo-1B-0724 | 1K | 979 / n.t. | 0 | n.t. | 5 | 0 | n.t. | n.t. |
| OLMo-1B-0724 | 5K | 924 / 476 | 12 | 24 | 0 | 0 | 23 / 13 | 0.42 |
| OLMo-1B-0724 | 36K | 845 / 348 | 9 | 22 | 5 | 1 | 17 / 15 | 0.46 |
| OLMo-1B-0724 | 1.45M | 713 / 378 | 20 | 35 | 2 | 0 | 35 / 20 | 0.50 |
| Pythia-70M | 0 | 285 / n.t. | 0 | n.t. | 0 | 0 | n.t. | n.t. |
| Pythia-70M | 1K | 990 / n.t. | 0 | n.t. | 7 | 0 | n.t. | n.t. |
| Pythia-70M | 5K | 964 / 691 | 12 | 7 | 3 | 0 | 13 / 6 | 0.78 |
| Pythia-70M | 10K | 951 / 556 | 17 | 10 | 1 | 0 | 17 / 10 | 0.78 |
| Pythia-70M | 100K | 934 / 627 | 17 | 8 | 5 | 0 | 19 / 6 | 0.82 |
| Pythia-70M | 143K | 933 / 654 | 16 | 5 | 7 | 0 | 16 / 5 | 0.80 |

**Zero ablation**

| Model | Step | Prompts, Natural / copying | Both | Mainly copying | Mainly Natural | Opposite | Copying, support / suppress | Rank correlation |
|---|---|---|---|---|---|---|---|---|
| Pythia-1.4B | 0 | 707 / n.t. | 0 | n.t. | 0 | 0 | n.t. | n.t. |
| Pythia-1.4B | 1K | 976 / 96 | 6 | 14 | 0 | 0 | 19 / 1 | 0.55 |
| Pythia-1.4B | 2K | 928 / 589 | 13 | 17 | 0 | 0 | 23 / 7 | 0.61 |
| Pythia-1.4B | 10K | 811 / 488 | 18 | 19 | 6 | 1 | 22 / 16 | 0.50 |
| Pythia-1.4B | 36K | 758 / 422 | 21 | 29 | 3 | 0 | 32 / 18 | 0.66 |
| Pythia-1.4B | 143K | 685 / 260 | 26 | 36 | 4 | 0 | 31 / 31 | 0.64 |
| OLMo-2-1B | 0 | 234 / n.t. | 0 | n.t. | 0 | 0 | n.t. | n.t. |
| OLMo-2-1B | 1K | 937 / n.t. | 0 | n.t. | 0 | 0 | n.t. | n.t. |
| OLMo-2-1B | 5K | 906 / 574 | 8 | 11 | 0 | 0 | 16 / 3 | 0.60 |
| OLMo-2-1B | 36K | 838 / 262 | 13 | 23 | 3 | 0 | 21 / 15 | 0.63 |
| OLMo-2-1B | 1.91M | 744 / 285 | 16 | 32 | 2 | 2 | 21 / 29 | 0.62 |
| Pythia-70M | 0 | 285 / n.t. | 0 | n.t. | 0 | 0 | n.t. | n.t. |
| Pythia-70M | 1K | 990 / n.t. | 0 | n.t. | 8 | 0 | n.t. | n.t. |
| Pythia-70M | 5K | 964 / 691 | 14 | 7 | 2 | 0 | 14 / 7 | 0.77 |
| Pythia-70M | 10K | 951 / 556 | 15 | 16 | 2 | 0 | 20 / 11 | 0.81 |
| Pythia-70M | 100K | 934 / 627 | 18 | 8 | 2 | 1 | 17 / 10 | 0.83 |
| Pythia-70M | 143K | 933 / 654 | 19 | 8 | 3 | 0 | 15 / 12 | 0.82 |

**Mean against zero ablation: heads with an effect, and correlation of the effects over all heads**

| Model | Step | Mean | Zero | Both | Same category | r, Natural | r, copying |
|---|---|---|---|---|---|---|---|
| OLMo-2-1B | 1K | 0 | 0 | 0 | 0 | 0.92 | n.t. |
| OLMo-2-1B | 5K | 23 | 19 | 18 | 17 | 0.05 | 0.50 |
| OLMo-2-1B | 36K | 31 | 39 | 26 | 21 | 0.73 | 0.82 |
| OLMo-2-1B | 1.91M | 60 | 52 | 40 | 33 | 0.79 | 0.76 |
| Pythia-1.4B | 1K | 21 | 20 | 20 | 20 | 1.00 | 1.00 |
| Pythia-1.4B | 2K | 29 | 30 | 29 | 28 | 1.00 | 1.00 |
| Pythia-1.4B | 10K | 44 | 44 | 42 | 39 | 1.00 | 0.99 |
| Pythia-1.4B | 36K | 53 | 53 | 51 | 47 | 0.99 | 0.99 |
| Pythia-1.4B | 143K | 66 | 66 | 62 | 58 | 0.99 | 0.98 |
| Pythia-70M | 1K | 7 | 8 | 7 | 7 | 1.00 | n.t. |
| Pythia-70M | 5K | 22 | 23 | 20 | 19 | 0.99 | 1.00 |
| Pythia-70M | 10K | 28 | 33 | 28 | 22 | 0.95 | 0.97 |
| Pythia-70M | 100K | 30 | 29 | 27 | 24 | 0.97 | 0.99 |
| Pythia-70M | 143K | 28 | 30 | 26 | 21 | 0.97 | 0.99 |

**Contrast C of the intact model, final checkpoints (nats)**

| Model | Natural | Copying |
|---|---|---|
| OLMo-1B-0724 | 3.52 [3.37, 3.66] (n = 713) | 2.98 [2.85, 3.11] (n = 378) |
| OLMo-2-1B | 2.61 [2.48, 2.75] (n = 744) | 3.08 [2.93, 3.24] (n = 285) |
| Pythia-1.4B | 3.59 [3.43, 3.76] (n = 685) | 2.96 [2.81, 3.12] (n = 260) |
| Pythia-70M | 3.15 [3.03, 3.27] (n = 933) | 3.60 [3.48, 3.71] (n = 654) |

## Heads with an effect, threshold relative to C

Mean ablation, q < .05 and |mean change of C| of at least 3% or 5% of the intact model's C in that condition and checkpoint, instead of 0.1 nats. Both / mainly copying / mainly Natural.

| Model | Step | 5% of C | 3% of C |
|---|---|---|---|
| Pythia-1.4B | 0 | n.t. / n.t. / 4 | n.t. / n.t. / 13 |
| Pythia-1.4B | 1K | 5 / 7 / 0 | 6 / 12 / 0 |
| Pythia-1.4B | 2K | 11 / 11 / 0 | 13 / 13 / 1 |
| Pythia-1.4B | 5K | 10 / 8 / 4 | 18 / 19 / 4 |
| Pythia-1.4B | 10K | 8 / 15 / 3 | 14 / 23 / 7 |
| Pythia-1.4B | 36K | 12 / 16 / 1 | 18 / 32 / 4 |
| Pythia-1.4B | 143K | 13 / 24 / 1 | 23 / 44 / 4 |
| OLMo-2-1B | 0 | n.t. / n.t. / 0 | n.t. / n.t. / 0 |
| OLMo-2-1B | 1K | n.t. / n.t. / 2 | n.t. / n.t. / 8 |
| OLMo-2-1B | 5K | 6 / 6 / 1 | 12 / 11 / 1 |
| OLMo-2-1B | 36K | 10 / 12 / 0 | 14 / 24 / 5 |
| OLMo-2-1B | 1.91M | 15 / 18 / 3 | 27 / 38 / 3 |
| OLMo-1B-0724 | 0 | n.t. / n.t. / 0 | n.t. / n.t. / 0 |
| OLMo-1B-0724 | 1K | n.t. / n.t. / 5 | n.t. / n.t. / 10 |
| OLMo-1B-0724 | 5K | 9 / 7 / 0 | 12 / 21 / 0 |
| OLMo-1B-0724 | 36K | 5 / 11 / 6 | 10 / 34 / 4 |
| OLMo-1B-0724 | 1.45M | 9 / 27 / 2 | 20 / 43 / 2 |
| Pythia-70M | 0 | n.t. / n.t. / 3 | n.t. / n.t. / 7 |
| Pythia-70M | 1K | n.t. / n.t. / 7 | n.t. / n.t. / 9 |
| Pythia-70M | 5K | 9 / 3 / 1 | 12 / 6 / 2 |
| Pythia-70M | 10K | 11 / 11 / 2 | 17 / 10 / 2 |
| Pythia-70M | 100K | 10 / 6 / 3 | 17 / 8 / 5 |
| Pythia-70M | 143K | 10 / 6 / 4 | 16 / 5 / 7 |

## The ten strongest heads

Largest absolute effects on C, final checkpoints, mean ablation (nats); a negative effect means that the head supports repetition. Bootstrap intervals over prompts.


**Pythia-1.4B (Natural: 685 prompts, copying: 260)**

| Natural | Copying |
|---|---|
| L12H12: -0.79 [-0.86, -0.72], q = 6e-103 | L8H4: -1.41 [-1.52, -1.31], q = 5e-41 |
| L8H4: -0.63 [-0.68, -0.57], q = 4e-92 | L8H6: +0.97 [0.88, 1.06], q = 5e-41 |
| L5H11: -0.55 [-0.62, -0.48], q = 4e-53 | L12H12: -0.89 [-0.95, -0.82], q = 1e-41 |
| L4H15: -0.54 [-0.62, -0.47], q = 7e-43 | L5H11: -0.80 [-0.94, -0.66], q = 6e-22 |
| L10H9: -0.46 [-0.49, -0.42], q = 1e-97 | L11H2: +0.68 [0.62, 0.74], q = 2e-39 |
| L5H4: -0.45 [-0.51, -0.40], q = 2e-55 | L4H15: -0.61 [-0.77, -0.44], q = 3e-12 |
| L2H5: -0.41 [-0.47, -0.36], q = 1e-43 | L1H11: -0.58 [-0.74, -0.43], q = 8e-12 |
| L1H11: -0.40 [-0.47, -0.32], q = 4e-29 | L10H9: -0.54 [-0.62, -0.47], q = 5e-31 |
| L10H3: -0.36 [-0.39, -0.33], q = 4e-87 | L5H4: -0.54 [-0.66, -0.42], q = 8e-16 |
| L10H5: +0.25 [0.23, 0.28], q = 2e-66 | L10H0: -0.41 [-0.47, -0.36], q = 1e-31 |

**OLMo-2-1B (Natural: 744 prompts, copying: 285)**

| Natural | Copying |
|---|---|
| L9H3: -0.44 [-0.49, -0.38], q = 5e-56 | L9H3: -1.57 [-1.70, -1.43], q = 3e-44 |
| L6H8: -0.42 [-0.50, -0.36], q = 7e-41 | L6H8: -0.98 [-1.11, -0.85], q = 2e-33 |
| L10H7: -0.38 [-0.41, -0.34], q = 7e-81 | L10H7: -0.97 [-1.08, -0.86], q = 3e-37 |
| L2H2: -0.34 [-0.40, -0.27], q = 5e-25 | L6H6: -0.92 [-1.02, -0.82], q = 7e-37 |
| L0H10: +0.32 [0.26, 0.37], q = 3e-39 | L12H7: -0.76 [-0.82, -0.69], q = 3e-44 |
| L6H6: -0.31 [-0.36, -0.25], q = 2e-31 | L2H2: -0.63 [-0.75, -0.51], q = 9e-18 |
| L11H11: -0.29 [-0.33, -0.26], q = 3e-62 | L12H9: -0.60 [-0.65, -0.54], q = 8e-42 |
| L10H12: -0.29 [-0.32, -0.26], q = 2e-71 | L15H13: -0.53 [-0.63, -0.44], q = 5e-21 |
| L10H4: -0.28 [-0.31, -0.25], q = 2e-88 | L0H10: +0.51 [0.39, 0.64], q = 1e-13 |
| L12H9: -0.25 [-0.28, -0.23], q = 7e-70 | L8H1: -0.46 [-0.51, -0.42], q = 9e-41 |

## Removing sets of heads

Heads ranked by their effect on one half of the prompts and removed together; rates on 500 prompts of the other half. Each cell: rate, then the rate with random sets of the same size (any layer / same layers).


**OLMo-2-1B, mean ablation, ranked by copying effect (copying_olmo2)**

|  | Intact | Top 1 | Top 2 | Top 4 | Top 8 | Top 16 | Top 32 |
|---|---|---|---|---|---|---|---|
| Natural-32 | 76.0 | 68.6 (75.9 / 81.5), p = 0.0004 | 68.4 (76.7 / 76.1), p = 0.0007 | 71.8 (75.5 / 78.3), p = 0.08 | 66.6 (85.1 / 77.2), p = 0.0005 | 72.4 (85.9 / 88.5), p = 0.2 | 71.8 (92.6 / 91.9), p = 0.1 |
| Natural-64 | 74.2 | 72.8 (77.1 / 79.6), p = 0.6 | 69.6 (76.1 / 74.6), p = 0.05 | 75.0 (77.2 / 76.7), p = 0.8 | 73.6 (82.3 / 79.5), p = 0.9 | 72.4 (87.3 / 88.5), p = 0.5 | 69.2 (92.5 / 93.5), p = 0.07 |
| Copying | 27.8 | 8.2 (27.3 / 28.8), p = 2e-27 | 4.2 (28.0 / 24.2), p = 2e-34 | 0.2 (17.5 / 28.5), p = 2e-40 | 0.0 (31.9 / 25.6), p = 3e-42 | 0.0 (21.6 / 28.8), p = 3e-42 | 0.0 (41.2 / 26.5), p = 3e-42 |
| Loss on held-out text | 2.33 | 2.35 | 2.36 | 2.42 | 2.50 | 2.74 | 3.04 |

**OLMo-2-1B, mean ablation, ranked by copying effect (copying_olmo2_large)**

|  | Intact | Top 32 | Top 43 | Top 64 |
|---|---|---|---|---|
| Natural-32 | 76.0 | 71.8 (92.6 / 93.1), p = 0.1 | 61.4 (94.3 / 93.9), p = 1e-07 | 70.6 (92.1 / 96.0), p = 0.05 |
| Natural-64 | 74.2 | 69.2 (92.5 / 94.5), p = 0.07 | 64.0 (94.3 / 93.9), p = 0.0003 | 66.6 (93.9 / 97.7), p = 0.008 |
| Copying | 27.8 | 0.0 (41.2 / 29.5), p = 3e-42 | 0.0 (26.1 / 36.6), p = 3e-42 | 0.0 (1.3 / 34.1), p = 3e-42 |
| Loss on held-out text | 2.33 | 3.04 | 3.18 | 3.51 |

**OLMo-2-1B, mean ablation, ranked by Natural effect (natural_olmo2)**

|  | Intact | Top 1 | Top 2 | Top 4 | Top 8 | Top 16 | Top 32 |
|---|---|---|---|---|---|---|---|
| Natural-32 | 76.0 | 74.2 (75.9 / 75.3), p = 0.4 | 73.4 (76.7 / 84.8), p = 0.3 | 67.6 (75.5 / 79.6), p = 0.0006 | 74.4 (85.1 / 83.9), p = 0.6 | 70.8 (85.9 / 88.7), p = 0.05 | 66.0 (92.6 / 95.4), p = 0.0002 |
| Natural-64 | 74.2 | 75.2 (77.1 / 76.0), p = 0.7 | 71.6 (76.1 / 80.8), p = 0.3 | 66.6 (77.2 / 79.9), p = 0.003 | 73.0 (82.3 / 84.6), p = 0.7 | 73.4 (87.3 / 89.9), p = 0.8 | 63.8 (92.5 / 97.2), p = 0.0003 |
| Copying | 27.8 | 10.0 (27.3 / 27.6), p = 1e-20 | 1.6 (28.0 / 33.3), p = 2e-38 | 0.0 (17.5 / 31.6), p = 3e-42 | 0.0 (31.9 / 31.0), p = 3e-42 | 0.0 (21.6 / 31.1), p = 3e-42 | 0.0 (41.2 / 38.5), p = 3e-42 |
| Loss on held-out text | 2.33 | 2.34 | 2.37 | 2.42 | 2.55 | 2.74 | 3.00 |

**OLMo-2-1B, mean ablation, ranked by copying effect (over_training)**

|  | Intact | Top 4 | Top 16 | Top 32 | Top 64 |
|---|---|---|---|---|---|
| Natural-32 | 76.0 | 71.8 (74.6 / 77.9), p = 0.08 | 72.4 (84.5 / 89.2), p = 0.2 | 71.8 (93.5 / 93.1), p = 0.1 | 70.6 (90.6 / 96.0), p = 0.05 |
| Natural-64 | 74.2 | 75.0 (76.1 / 76.7), p = 0.8 | 72.4 (86.1 / 89.1), p = 0.5 | 69.2 (94.2 / 94.5), p = 0.07 | 66.6 (92.7 / 97.7), p = 0.008 |
| Copying | 27.8 | 0.2 (18.8 / 26.1), p = 2e-40 | 0.0 (10.0 / 27.3), p = 3e-42 | 0.0 (36.5 / 29.5), p = 3e-42 | 0.0 (0.0 / 34.1), p = 3e-42 |
| Loss on held-out text | 2.33 | 2.42 | 2.74 | 3.04 | 3.51 |

**OLMo-2-1B, zero ablation, ranked by copying effect (copying_olmo2_large)**

|  | Intact | Top 32 | Top 43 | Top 64 |
|---|---|---|---|---|
| Natural-32 | 76.0 | 47.8 (91.6 / 92.9), p = 4e-22 | 35.0 (93.2 / 91.8), p = 4e-39 | 21.0 (87.7 / 94.5), p = 4e-62 |
| Natural-64 | 74.2 | 46.2 (91.9 / 94.2), p = 3e-20 | 33.6 (93.8 / 92.0), p = 1e-37 | 20.2 (90.5 / 95.6), p = 6e-62 |
| Copying | 27.8 | 0.0 (33.0 / 37.7), p = 3e-42 | 0.0 (23.7 / 27.7), p = 3e-42 | 0.0 (6.3 / 24.2), p = 3e-42 |
| Loss on held-out text | 2.33 | 3.05 | 3.21 | 3.51 |

**Pythia-1.4B, mean ablation, ranked by Natural effect (natural_mean)**

|  | Intact | Top 1 | Top 2 | Top 4 | Top 8 | Top 16 | Top 32 |
|---|---|---|---|---|---|---|---|
| Natural-32 | 65.8 | 66.8 (67.9), p = 0.7 | 68.8 (71.7), p = 0.2 | 65.4 (67.3), p = 0.9 | 63.6 (72.9), p = 0.5 | 78.4 (79.4), p = 2e-06 | 68.8 (84.9), p = 0.3 |
| Natural-64 | 69.0 | 66.4 (67.3), p = 0.3 | 68.6 (73.3), p = 0.9 | 62.8 (66.7), p = 0.01 | 60.6 (73.3), p = 0.002 | 73.8 (78.0), p = 0.08 | 67.0 (83.2), p = 0.5 |
| Copying | 24.8 | 19.0 (24.7), p = 1e-06 | 6.4 (29.3), p = 4e-28 | 0.6 (23.3), p = 8e-37 | 0.0 (21.5), p = 9e-38 | 0.0 (24.5), p = 9e-38 | 0.0 (32.0), p = 9e-38 |
| Loss on held-out text | 2.08 | 2.09 | 2.11 | 2.15 | 2.17 | 2.37 | 2.49 |

**Pythia-1.4B, mean ablation, ranked by copying effect (over_training)**

|  | Intact | Top 4 | Top 16 | Top 32 | Top 64 |
|---|---|---|---|---|---|
| Natural-32 | 65.8 | 65.2 (66.9 / 68.7), p = 0.9 | 62.2 (77.9 / 86.9), p = 0.2 | 56.6 (84.1 / 92.4), p = 0.001 | 37.4 (96.0 / 98.2), p = 1e-20 |
| Natural-64 | 69.0 | 61.0 (66.6 / 70.5), p = 0.0009 | 64.4 (75.6 / 85.7), p = 0.09 | 61.2 (83.4 / 90.5), p = 0.005 | 40.8 (94.8 / 98.2), p = 1e-19 |
| Copying | 24.8 | 0.8 (23.8 / 25.8), p = 2e-36 | 0.0 (26.6 / 53.0), p = 9e-38 | 0.0 (36.9 / 60.1), p = 9e-38 | 0.0 (15.8 / 77.9), p = 9e-38 |
| Loss on held-out text | 2.08 | 2.11 | 2.19 | 2.31 | 2.53 |

**Pythia-1.4B, zero ablation, ranked by copying effect (copying_zero)**

|  | Intact | Top 1 | Top 2 | Top 4 | Top 8 | Top 16 | Top 32 |
|---|---|---|---|---|---|---|---|
| Natural-32 | 65.8 | 67.0 (69.4 / 66.7), p = 0.6 | 63.8 (71.1 / 71.3), p = 0.4 | 68.0 (68.6 / 69.7), p = 0.4 | 60.2 (72.7 / 78.4), p = 0.03 | 61.8 (76.0 / 85.9), p = 0.1 | 48.8 (83.2 / 90.9), p = 5e-09 |
| Natural-64 | 69.0 | 65.8 (67.3 / 67.3), p = 0.2 | 63.6 (70.5 / 71.3), p = 0.01 | 64.4 (68.1 / 69.9), p = 0.05 | 58.4 (72.4 / 76.6), p = 2e-05 | 60.6 (74.6 / 85.7), p = 0.002 | 52.4 (81.2 / 89.6), p = 6e-09 |
| Copying | 24.8 | 10.0 (24.1 / 25.7), p = 2e-21 | 4.2 (26.8 / 27.6), p = 2e-31 | 1.4 (24.0 / 26.4), p = 4e-34 | 0.0 (18.0 / 31.5), p = 9e-38 | 0.0 (20.4 / 49.3), p = 9e-38 | 0.0 (35.4 / 51.5), p = 9e-38 |
| Loss on held-out text | 2.08 | 2.09 | 2.10 | 2.11 | 2.13 | 2.19 | 2.29 |

**Pythia-1.4B, zero ablation, ranked by copying effect (copying_zero_large)**

|  | Intact | Top 64 | Top 128 |
|---|---|---|---|
| Natural-32 | 65.8 | 16.2 (93.2 / 97.5), p = 2e-55 | 10.6 (99.2 / 99.5), p = 4e-64 |
| Natural-64 | 69.0 | 21.8 (91.9 / 96.6), p = 9e-50 | 11.4 (97.8 / 99.3), p = 7e-71 |
| Copying | 24.8 | 0.0 (14.8 / 74.9), p = 9e-38 | 0.0 (0.6 / 43.0), p = 9e-38 |
| Loss on held-out text | 2.08 | 2.51 | 2.99 |

**Pythia-1.4B, zero ablation, ranked by Natural effect (natural_zero)**

|  | Intact | Top 1 | Top 2 | Top 4 | Top 8 | Top 16 | Top 32 |
|---|---|---|---|---|---|---|---|
| Natural-32 | 65.8 | 67.0 (69.4 / 71.0), p = 0.6 | 68.8 (71.1 / 72.1), p = 0.2 | 66.2 (68.6 / 73.0), p = 0.9 | 59.6 (72.7 / 78.1), p = 0.02 | 77.2 (76.0 / 89.3), p = 2e-05 | 63.0 (83.2 / 94.6), p = 0.4 |
| Natural-64 | 69.0 | 68.0 (67.3 / 68.7), p = 0.7 | 68.8 (70.5 / 71.0), p = 1 | 63.0 (68.1 / 70.7), p = 0.02 | 60.2 (72.4 / 73.8), p = 0.001 | 76.2 (74.6 / 88.5), p = 0.006 | 61.8 (81.2 / 93.6), p = 0.02 |
| Copying | 24.8 | 19.4 (24.1 / 25.0), p = 1e-05 | 6.6 (26.8 / 27.4), p = 8e-28 | 0.6 (24.0 / 29.9), p = 8e-37 | 0.0 (18.0 / 28.2), p = 9e-38 | 0.0 (20.4 / 47.2), p = 9e-38 | 0.0 (35.4 / 76.5), p = 9e-38 |
| Loss on held-out text | 2.08 | 2.09 | 2.11 | 2.15 | 2.17 | 2.37 | 2.49 |

**Pythia-1.4B, zero ablation, ranked by Natural effect (natural_zero_large)**

|  | Intact | Top 64 | Top 128 |
|---|---|---|---|
| Natural-32 | 65.8 | 79.0 (93.2 / 99.0), p = 8e-06 | 72.8 (99.2 / 97.5), p = 0.02 |
| Natural-64 | 69.0 | 77.6 (91.9 / 98.5), p = 0.004 | 73.0 (97.8 / 96.9), p = 0.2 |
| Copying | 24.8 | 0.0 (14.8 / 88.5), p = 9e-38 | 0.0 (0.6 / 34.9), p = 9e-38 |
| Loss on held-out text | 2.08 | 3.06 | 3.68 |

## Small sets of heads: is it the same loop?

Final checkpoints, mean ablation, 500 prompts not used for the ranking. Random: 10 sets with the same number of heads per layer (range over sets). Same loop: the intact model's loop (for copying: the prompt), from any starting point, with at most 10% of the tokens different.


**Natural prompts, two copies of the loop already in the context**

| Model | Heads removed | n | Same loop, intact | Removed | Random | Removed - random | Other loop, removed | No loop, removed |
|---|---|---|---|---|---|---|---|---|
| Pythia-1.4B | top 2 copying | 345 | 95.9 | 62.9 | 91.7 (88.7–93.9) | -28.8 [-33.7, -23.9] | 32.8 | 4.3 |
| Pythia-1.4B | top 4 copying | 345 | 95.9 | 43.8 | 86.2 (76.8–92.2) | -42.4 [-47.4, -37.5] | 46.4 | 9.9 |
| Pythia-1.4B | top 8 copying | 345 | 95.9 | 31.3 | 85.8 (76.2–90.4) | -54.5 [-59.5, -49.6] | 55.4 | 13.3 |
| Pythia-1.4B | top 2 Natural | 345 | 95.9 | 74.8 | 92.5 (91.0–93.9) | -17.7 [-21.8, -13.5] | 22.3 | 2.9 |
| Pythia-1.4B | top 4 Natural | 345 | 95.9 | 40.3 | 90.1 (80.6–93.9) | -49.8 [-54.9, -44.7] | 47.8 | 11.9 |
| Pythia-1.4B | top 8 Natural | 345 | 95.9 | 18.3 | 86.3 (80.9–89.9) | -68.0 [-72.4, -63.5] | 66.7 | 15.1 |
| Pythia-1.4B | top 4 suppressing | 345 | 95.9 | 89.9 | 84.3 (65.2–93.0) | 5.5 [2.6, 8.3] | 9.0 | 1.2 |
| Pythia-1.4B | top 8 suppressing | 345 | 95.9 | 44.9 | 79.1 (48.4–91.0) | -34.2 [-40.2, -28.1] | 54.2 | 0.9 |
| Pythia-1.4B | top 12 suppressing | 345 | 95.9 | 42.0 | 79.0 (71.6–86.4) | -37.0 [-43.3, -31.0] | 56.8 | 1.2 |
| OLMo-2-1B | top 2 copying | 371 | 97.3 | 62.5 | 91.3 (84.9–95.7) | -28.8 [-33.6, -24.1] | 34.8 | 2.7 |
| OLMo-2-1B | top 4 copying | 371 | 97.3 | 37.5 | 86.6 (78.2–96.2) | -49.1 [-54.0, -44.3] | 58.2 | 4.3 |
| OLMo-2-1B | top 8 copying | 371 | 97.3 | 12.4 | 86.1 (71.7–91.4) | -73.7 [-77.3, -70.1] | 77.6 | 10.0 |
| OLMo-2-1B | top 2 Natural | 371 | 97.3 | 45.8 | 94.4 (87.6–97.0) | -48.6 [-53.6, -43.6] | 50.9 | 3.2 |
| OLMo-2-1B | top 4 Natural | 371 | 97.3 | 19.7 | 89.7 (75.5–97.0) | -70.1 [-74.2, -65.7] | 71.2 | 9.2 |
| OLMo-2-1B | top 8 Natural | 371 | 97.3 | 5.9 | 88.3 (79.5–94.6) | -82.4 [-85.1, -79.4] | 80.6 | 13.5 |
| OLMo-2-1B | top 4 suppressing | 371 | 97.3 | 88.9 | 89.2 (74.9–95.4) | -0.2 [-3.5, 2.8] | 10.8 | 0.3 |
| OLMo-2-1B | top 8 suppressing | 371 | 97.3 | 85.2 | 81.2 (55.8–90.0) | 4.0 [0.5, 7.4] | 14.3 | 0.5 |

**Copied prompts (two copies are in the prompt)**

| Model | Heads removed | n | Same loop, intact | Removed | Random | Removed - random | Other loop, removed | No loop, removed |
|---|---|---|---|---|---|---|---|---|
| Pythia-1.4B | top 2 copying | 124 | 100.0 | 20.2 | 90.5 (71.8–97.6) | -70.3 [-76.9, -63.4] | 62.1 | 17.7 |
| Pythia-1.4B | top 4 copying | 124 | 100.0 | 3.2 | 80.4 (51.6–100.0) | -77.2 [-81.4, -72.8] | 77.4 | 19.4 |
| Pythia-1.4B | top 8 copying | 124 | 100.0 | 0.0 | 92.7 (83.9–100.0) | -92.7 [-94.9, -90.4] | 76.6 | 23.4 |
| Pythia-1.4B | top 2 Natural | 124 | 100.0 | 30.6 | 94.0 (91.1–99.2) | -63.4 [-71.2, -55.5] | 59.7 | 9.7 |
| Pythia-1.4B | top 4 Natural | 124 | 100.0 | 2.4 | 90.8 (82.3–97.6) | -88.4 [-91.7, -84.5] | 79.8 | 17.7 |
| Pythia-1.4B | top 8 Natural | 124 | 100.0 | 0.0 | 86.0 (66.1–96.8) | -86.0 [-88.8, -83.1] | 82.3 | 17.7 |
| Pythia-1.4B | top 4 suppressing | 124 | 100.0 | 100.0 | 70.7 (24.2–92.7) | 29.3 [25.3, 33.2] | 0.0 | 0.0 |
| Pythia-1.4B | top 8 suppressing | 124 | 100.0 | 41.9 | 65.0 (5.6–93.5) | -23.1 [-32.3, -13.9] | 58.1 | 0.0 |
| Pythia-1.4B | top 12 suppressing | 124 | 100.0 | 50.8 | 69.4 (41.1–88.7) | -18.6 [-27.5, -9.4] | 49.2 | 0.0 |
| OLMo-2-1B | top 2 copying | 139 | 100.0 | 18.0 | 85.7 (66.9–95.7) | -67.7 [-74.1, -60.9] | 65.5 | 16.5 |
| OLMo-2-1B | top 4 copying | 139 | 100.0 | 0.7 | 78.4 (50.4–97.8) | -77.7 [-81.3, -74.0] | 81.3 | 18.0 |
| OLMo-2-1B | top 8 copying | 139 | 100.0 | 0.0 | 77.6 (61.2–87.1) | -77.6 [-81.3, -73.8] | 79.9 | 20.1 |
| OLMo-2-1B | top 2 Natural | 139 | 100.0 | 6.5 | 92.6 (79.1–100.0) | -86.1 [-90.3, -81.6] | 82.0 | 11.5 |
| OLMo-2-1B | top 4 Natural | 139 | 100.0 | 0.0 | 87.1 (67.6–99.3) | -87.1 [-89.9, -84.0] | 80.6 | 19.4 |
| OLMo-2-1B | top 8 Natural | 139 | 100.0 | 0.0 | 79.2 (63.3–96.4) | -79.2 [-82.4, -75.9] | 84.9 | 15.1 |
| OLMo-2-1B | top 4 suppressing | 139 | 100.0 | 92.1 | 75.3 (60.4–85.6) | 16.8 [11.2, 22.4] | 7.9 | 0.0 |
| OLMo-2-1B | top 8 suppressing | 139 | 100.0 | 92.1 | 58.8 (25.9–80.6) | 33.2 [27.2, 38.9] | 7.9 | 0.0 |

**Natural prompts, free generation**

| Model | Heads removed | n | Same loop, intact | Removed | Random | Removed - random | Other loop, removed | No loop, removed |
|---|---|---|---|---|---|---|---|---|
| Pythia-1.4B | top 2 copying | 345 | 100.0 | 7.2 | 16.1 (9.6–22.6) | -8.9 [-11.9, -5.9] | 74.8 | 18.0 |
| Pythia-1.4B | top 4 copying | 345 | 100.0 | 4.9 | 9.6 (5.8–13.9) | -4.7 [-7.1, -2.1] | 69.0 | 26.1 |
| Pythia-1.4B | top 8 copying | 345 | 100.0 | 2.0 | 4.8 (3.2–6.1) | -2.8 [-4.6, -1.0] | 71.0 | 27.0 |
| Pythia-1.4B | top 2 Natural | 345 | 100.0 | 5.2 | 16.2 (10.7–24.9) | -11.0 [-13.9, -7.9] | 78.0 | 16.8 |
| Pythia-1.4B | top 4 Natural | 345 | 100.0 | 1.7 | 10.6 (4.1–19.1) | -8.9 [-11.1, -6.7] | 72.5 | 25.8 |
| Pythia-1.4B | top 8 Natural | 345 | 100.0 | 1.2 | 7.0 (4.9–9.0) | -5.8 [-7.7, -3.9] | 67.8 | 31.0 |
| Pythia-1.4B | top 4 suppressing | 345 | 100.0 | 8.7 | 9.4 (3.2–15.4) | -0.8 [-3.0, 1.6] | 84.9 | 6.4 |
| Pythia-1.4B | top 8 suppressing | 345 | 100.0 | 2.0 | 4.6 (2.9–7.5) | -2.6 [-3.8, -1.3] | 93.3 | 4.6 |
| Pythia-1.4B | top 12 suppressing | 345 | 100.0 | 1.2 | 3.0 (1.4–4.3) | -1.9 [-2.8, -1.1] | 95.7 | 3.2 |
| OLMo-2-1B | top 2 copying | 371 | 100.0 | 5.4 | 14.7 (8.1–21.3) | -9.3 [-11.9, -6.6] | 75.2 | 19.4 |
| OLMo-2-1B | top 4 copying | 371 | 100.0 | 2.4 | 8.6 (1.6–15.1) | -6.2 [-8.1, -4.4] | 79.2 | 18.3 |
| OLMo-2-1B | top 8 copying | 371 | 100.0 | 0.3 | 4.9 (1.6–6.5) | -4.6 [-6.1, -3.3] | 78.2 | 21.6 |
| OLMo-2-1B | top 2 Natural | 371 | 100.0 | 4.3 | 14.8 (2.2–20.2) | -10.5 [-13.0, -8.0] | 76.0 | 19.7 |
| OLMo-2-1B | top 4 Natural | 371 | 100.0 | 2.7 | 9.9 (2.2–15.4) | -7.2 [-9.3, -5.2] | 71.2 | 26.1 |
| OLMo-2-1B | top 8 Natural | 371 | 100.0 | 0.0 | 5.1 (1.9–7.5) | -5.1 [-6.6, -3.8] | 75.7 | 24.3 |
| OLMo-2-1B | top 4 suppressing | 371 | 100.0 | 2.4 | 7.5 (4.9–12.9) | -5.0 [-6.7, -3.4] | 94.1 | 3.5 |
| OLMo-2-1B | top 8 suppressing | 371 | 100.0 | 1.3 | 4.4 (2.7–5.9) | -3.0 [-4.3, -1.8] | 95.1 | 3.5 |

## Small sets of heads: rates and loss

Same sets, all 500 prompts. Each cell: heads removed / random sets. Loss: nats per token on 200 MiniPile test documents (first 512 tokens).

| Model | Heads removed | Natural-64 loops | Copied | Copying prompt, any loop | Loss |
|---|---|---|---|---|---|
| Pythia-1.4B | none | 69.0 | 24.8 | 81.4 | 2.080 |
| Pythia-1.4B | top 2 copying | 66.0 / 71.8 | 4.0 / 25.7 | 74.8 / 85.4 | 2.097 / 2.091 |
| Pythia-1.4B | top 4 copying | 61.0 / 70.6 | 0.8 / 26.2 | 72.4 / 85.0 | 2.112 / 2.096 |
| Pythia-1.4B | top 8 copying | 59.8 / 78.0 | 0.0 / 35.4 | 66.4 / 89.6 | 2.132 / 2.121 |
| Pythia-1.4B | top 2 Natural | 68.6 / 71.0 | 6.4 / 27.1 | 80.4 / 85.6 | 2.107 / 2.089 |
| Pythia-1.4B | top 4 Natural | 62.8 / 72.3 | 0.6 / 28.3 | 72.8 / 85.8 | 2.147 / 2.098 |
| Pythia-1.4B | top 8 Natural | 60.6 / 75.0 | 0.0 / 32.9 | 72.0 / 88.5 | 2.171 / 2.114 |
| Pythia-1.4B | top 4 suppressing | 79.6 / 69.7 | 73.6 / 19.7 | 96.0 / 82.9 | 2.096 / 2.099 |
| Pythia-1.4B | top 8 suppressing | 90.6 / 75.7 | 45.2 / 20.8 | 99.2 / 86.2 | 2.171 / 2.125 |
| Pythia-1.4B | top 12 suppressing | 92.4 / 78.5 | 53.0 / 24.6 | 99.6 / 89.5 | 2.196 / 2.182 |
| OLMo-2-1B | none | 74.2 | 27.8 | 88.0 | 2.325 |
| OLMo-2-1B | top 2 copying | 69.6 / 77.3 | 4.2 / 26.0 | 82.4 / 89.2 | 2.355 / 2.338 |
| OLMo-2-1B | top 4 copying | 75.0 / 78.6 | 0.2 / 25.6 | 81.0 / 90.2 | 2.417 / 2.358 |
| OLMo-2-1B | top 8 copying | 73.6 / 81.7 | 0.0 / 25.1 | 75.0 / 91.1 | 2.504 / 2.375 |
| OLMo-2-1B | top 2 Natural | 71.6 / 78.1 | 1.6 / 29.2 | 81.2 / 90.8 | 2.374 / 2.340 |
| OLMo-2-1B | top 4 Natural | 66.6 / 79.5 | 0.0 / 28.5 | 74.8 / 90.5 | 2.424 / 2.349 |
| OLMo-2-1B | top 8 Natural | 73.0 / 82.7 | 0.0 / 26.5 | 79.6 / 91.8 | 2.550 / 2.382 |
| OLMo-2-1B | top 4 suppressing | 93.4 / 78.6 | 51.2 / 23.0 | 99.4 / 89.9 | 2.505 / 2.363 |
| OLMo-2-1B | top 8 suppressing | 95.8 / 80.1 | 68.4 / 18.6 | 99.4 / 89.6 | 2.712 / 2.381 |

**Removing the suppressing heads: paired differences (points; loss in nats)**

| Model | Suppressing heads removed | Natural looping, over intact | over random | Copied, over intact | Loss, over random |
|---|---|---|---|---|---|
| Pythia-1.4B | top 4 | 10.6 [7.0, 14.4] | 9.9 [7.1, 12.7] | 48.8 [44.4, 53.2] | -0.003 [-0.005, -0.001] |
| Pythia-1.4B | top 8 | 21.6 [17.4, 25.8] | 14.9 [12.2, 17.7] | 20.4 [14.4, 26.2] | +0.046 [0.040, 0.052] |
| Pythia-1.4B | top 12 (all) | 23.4 [19.4, 27.6] | 13.9 [11.3, 16.5] | 28.2 [22.4, 34.0] | +0.015 [0.002, 0.029] |
| OLMo-2-1B | top 4 | 19.2 [15.2, 23.2] | 14.8 [12.1, 17.5] | 23.4 [19.2, 27.6] | +0.142 [0.112, 0.174] |
| OLMo-2-1B | top 8 (all) | 21.6 [17.4, 25.6] | 15.7 [13.3, 18.1] | 40.6 [35.8, 45.4] | +0.331 [0.297, 0.367] |

**Heads in each set**

| Model | Set | Heads |
|---|---|---|
| OLMo-2-1B | top 2 copying | L9H3, L10H7 |
| OLMo-2-1B | top 4 copying | L6H6, L6H8, L9H3, L10H7 |
| OLMo-2-1B | top 8 copying | L6H6, L6H8, L8H1, L9H3, L10H7, L12H7, L12H9, L15H13 |
| OLMo-2-1B | top 2 Natural | L6H8, L9H3 |
| OLMo-2-1B | top 4 Natural | L2H2, L6H8, L9H3, L10H7 |
| OLMo-2-1B | top 8 Natural | L2H2, L6H6, L6H8, L9H3, L10H4, L10H7, L11H11, L12H9 |
| OLMo-2-1B | top 4 suppressing | L0H10, L10H0, L11H0, L11H4 |
| OLMo-2-1B | top 8 suppressing | L0H10, L2H6, L3H5, L9H15, L10H0, L11H0, L11H4, L13H6 |
| Pythia-1.4B | top 2 copying | L8H4, L10H9 |
| Pythia-1.4B | top 4 copying | L5H11, L8H4, L10H0, L10H9 |
| Pythia-1.4B | top 8 copying | L5H11, L8H4, L9H5, L10H0, L10H3, L10H9, L12H12, L17H10 |
| Pythia-1.4B | top 2 Natural | L8H4, L12H12 |
| Pythia-1.4B | top 4 Natural | L4H15, L8H4, L10H9, L12H12 |
| Pythia-1.4B | top 8 Natural | L2H5, L4H15, L5H4, L5H11, L8H4, L10H3, L10H9, L12H12 |
| Pythia-1.4B | top 4 suppressing | L6H8, L8H0, L8H6, L10H5 |
| Pythia-1.4B | top 8 suppressing | L0H2, L2H6, L6H8, L8H0, L8H6, L10H5, L11H2, L12H7 |
| Pythia-1.4B | top 12 suppressing | L0H2, L0H9, L2H6, L5H5, L6H8, L8H0, L8H6, L9H1, L9H6, L10H5, L11H2, L12H7 |

## Does Natural repetition come to depend on copying heads?

Natural-64 looping without the top 32 copying heads of each checkpoint (mean ablation), against 32 random heads of the same layers (3 sets). Gap = random - top 32.

| Model | Step | Intact | Top 32 removed | Random removed | Gap |
|---|---|---|---|---|---|
| Pythia-1.4B | 1K | 97.6 | 93.4 | 98.5 | 5.1 [2.8, 7.5] |
| Pythia-1.4B | 5K | 89.2 | 90.0 | 95.6 | 5.6 [3.1, 8.3] |
| Pythia-1.4B | 36K | 75.6 | 80.2 | 90.1 | 9.9 [6.4, 13.6] |
| Pythia-1.4B | 143K | 69.0 | 61.2 | 90.5 | 29.3 [24.9, 33.6] |
| OLMo-2-1B | 1K | 93.8 | 90.6 | 93.5 | 2.9 [0.1, 5.8] |
| OLMo-2-1B | 5K | 91.0 | 92.0 | 95.2 | 3.2 [0.7, 5.9] |
| OLMo-2-1B | 36K | 83.0 | 80.4 | 93.4 | 13.0 [9.5, 16.6] |
| OLMo-2-1B | 1.91M | 74.2 | 69.2 | 94.5 | 25.3 [21.3, 29.5] |

**From step 1K to the final checkpoint**

| Model | Growth of the gap | Growth of the drop from the intact model | Change of the effect on C (nats) |
|---|---|---|---|
| Pythia-1.4B | 24.1 [19.3, 28.9] | 3.6 [-2.2, 9.4] | -0.19 [-0.30, -0.07] |
| OLMo-2-1B | 22.4 [17.5, 27.4] | 1.8 [-4.2, 8.0] | -1.30 [-1.43, -1.16] |

## Head types

Scores on repeated random tokens. Induction head: score of at least 0.3.

| Model | Step | Induction heads |
|---|---|---|
| OLMo-2-1B | 0 | 0 |
| OLMo-2-1B | 1K | 0 |
| OLMo-2-1B | 5K | 11 |
| OLMo-2-1B | 36K | 9 |
| OLMo-2-1B | 1.91M | 8 |
| Pythia-1.4B | 0 | 0 |
| Pythia-1.4B | 1K | 13 |
| Pythia-1.4B | 2K | 13 |
| Pythia-1.4B | 10K | 19 |
| Pythia-1.4B | 36K | 18 |
| Pythia-1.4B | 143K | 20 |

Pythia-1.4B, final: 3 of the 25 shared heads are induction heads (L5H4, L10H0, L10H9).

**Largest effects**

| Head | Induction | Previous token | Natural effect | Copying effect |
|---|---|---|---|---|
| L8H4 | 0.00 | 0.80 | -0.63 | -1.41 |
| L12H12 | 0.00 | 0.16 | -0.79 | -0.89 |
| L5H11 | 0.00 | 0.02 | -0.55 | -0.80 |
| L8H6 | 0.12 | 0.02 | +0.18 | +0.97 |
| L4H15 | 0.00 | 0.82 | -0.54 | -0.61 |
| L10H9 | 0.86 | 0.02 | -0.46 | -0.54 |
| L5H4 | 0.88 | 0.02 | -0.45 | -0.54 |
| L1H11 | 0.00 | 0.94 | -0.40 | -0.58 |

OLMo-2-1B, final: 3 of the 23 shared heads are induction heads (L10H7, L12H7, L13H6).

**Largest effects**

| Head | Induction | Previous token | Natural effect | Copying effect |
|---|---|---|---|---|
| L9H3 | 0.00 | 0.80 | -0.44 | -1.57 |
| L6H8 | 0.00 | 0.01 | -0.42 | -0.98 |
| L10H7 | 0.86 | 0.06 | -0.38 | -0.97 |
| L6H6 | 0.01 | 0.06 | -0.31 | -0.92 |
| L2H2 | 0.00 | 0.01 | -0.34 | -0.63 |
| L12H7 | 0.93 | 0.06 | -0.20 | -0.76 |
| L12H9 | 0.01 | 0.07 | -0.25 | -0.60 |
| L0H10 | 0.00 | 0.71 | +0.32 | +0.51 |

## Direct logit attribution

Final checkpoints. Support = effect of removing the head (mean ablation) with its sign flipped, so attribution and support are both positive for a head that supports repetition. Direct writer: both at least 0.1 nats, same sign, q < .05.


**Pythia-1.4B, Natural: 7 writers; rank correlation of attribution and support 0.60 in the last quarter of the layers, 0.38 in the others**

| Head | Attribution | Support | Attribution to a random token |
|---|---|---|---|
| L10H9 | +0.58 | +0.46 | -0.16 |
| L11H2 | -0.23 | -0.12 | +0.10 |
| L10H0 | +0.19 | +0.12 | -0.10 |
| L11H4 | +0.13 | +0.13 | -0.13 |
| L5H4 | +0.12 | +0.45 | -0.10 |
| L12H7 | -0.12 | -0.14 | +0.08 |
| L10H3 | +0.10 | +0.36 | -0.10 |

**Pythia-1.4B, Copying: 13 writers; rank correlation of attribution and support 0.79 in the last quarter of the layers, 0.28 in the others**

| Head | Attribution | Support |
|---|---|---|
| L10H0 | +0.91 | +0.41 |
| L17H10 | +0.68 | +0.25 |
| L10H9 | +0.51 | +0.54 |
| L11H2 | -0.45 | -0.68 |
| L12H7 | -0.41 | -0.35 |
| L11H10 | +0.35 | +0.12 |
| L12H14 | +0.34 | +0.17 |
| L12H15 | +0.32 | +0.13 |
| L10H8 | +0.30 | +0.12 |
| L5H4 | +0.27 | +0.54 |
| L9H12 | +0.16 | +0.18 |
| L7H4 | +0.14 | +0.13 |
| L10H7 | -0.13 | -0.11 |

**OLMo-2-1B, Natural: 3 writers; rank correlation of attribution and support 0.58 in the last quarter of the layers, 0.14 in the others**

| Head | Attribution | Support | Attribution to a random token |
|---|---|---|---|
| L12H15 | +0.26 | +0.11 | -0.11 |
| L12H7 | +0.24 | +0.20 | -0.09 |
| L10H7 | +0.19 | +0.38 | -0.24 |

**OLMo-2-1B, Copying: 8 writers; rank correlation of attribution and support 0.63 in the last quarter of the layers, -0.05 in the others**

| Head | Attribution | Support |
|---|---|---|
| L15H13 | +1.23 | +0.53 |
| L12H7 | +0.77 | +0.76 |
| L13H9 | +0.70 | +0.27 |
| L13H14 | +0.39 | +0.15 |
| L13H7 | +0.20 | +0.18 |
| L13H6 | -0.18 | -0.11 |
| L12H15 | +0.17 | +0.35 |
| L13H2 | +0.17 | +0.12 |

**Share of the contrast (nats)**

| Model | Condition | C | All heads | All MLPs | Rest (biases, embedding) | Largest head | Largest MLP |
|---|---|---|---|---|---|---|---|
| Pythia-1.4B | Natural | 3.59 | 3.83 | -0.66 | 0.42 | 0.58 | 1.02 |
| Pythia-1.4B | Copying | 2.96 | 6.71 | -1.86 | -1.88 | 0.91 | 1.47 |
| OLMo-2-1B | Natural | 2.61 | 2.76 | -0.13 | -0.03 | 0.4 | 0.93 |
| OLMo-2-1B | Copying | 3.08 | 3.37 | -0.19 | -0.1 | 1.23 | 0.91 |

## Attention to content words

Copying minus Natural-64 in points of attention, mean over all heads, same prompts.

| Model | Step | All prompts | Loops, both conditions repeat |
|---|---|---|---|
| OLMo-2-1B | 0 | 0.8 [0.5, 1.1] | – |
| OLMo-2-1B | 1K | 1.1 [0.1, 2.2] | – |
| OLMo-2-1B | 5K | 8.0 [7.4, 8.8] | 9.9 [9.0, 10.9] (n = 520) |
| OLMo-2-1B | 36K | 1.7 [1.2, 2.2] | 4.0 [2.7, 5.5] (n = 210) |
| OLMo-2-1B | 1.91M | 0.6 [0.2, 0.9] | 2.0 [0.9, 3.1] (n = 209) |
| Pythia-1.4B | 0 | 0.7 [0.5, 1.0] | – |
| Pythia-1.4B | 1K | 3.6 [3.0, 4.4] | 7.0 [4.7, 9.3] (n = 96) |
| Pythia-1.4B | 10K | 1.8 [1.5, 2.2] | 3.5 [2.9, 4.0] (n = 404) |
| Pythia-1.4B | 36K | 0.7 [0.3, 1.0] | 2.8 [2.3, 3.4] (n = 323) |
| Pythia-1.4B | 143K | 0.8 [0.5, 1.0] | 3.2 [2.5, 4.0] (n = 187) |

## Entropy

Nats. Entropy at the first token of the next copy, by copies in the context: mean (SD).

| Model | Condition | n | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|---|---|
| Pythia-1.4B | Natural-64 | 685 | 2.34 (1.53) | 1.88 (1.49) | 1.16 (1.24) | 0.61 (0.80) | 0.38 (0.59) |
| Pythia-1.4B | Copying | 260 | – | 2.94 (1.78) | 2.65 (1.49) | 0.57 (0.53) | 0.31 (0.35) |
| OLMo-2-1B | Natural-64 | 744 | 2.48 (1.47) | 2.16 (1.46) | 1.55 (1.38) | 1.07 (1.16) | 0.78 (0.90) |
| OLMo-2-1B | Copying | 285 | – | 3.37 (1.67) | 2.75 (1.69) | 0.83 (0.81) | 0.41 (0.48) |
| OLMo-1B-0724 | Natural-64 | 713 | 2.30 (1.52) | 1.81 (1.42) | 1.05 (1.17) | 0.53 (0.75) | 0.32 (0.54) |
| OLMo-1B-0724 | Copying | 378 | – | 3.03 (1.76) | 2.39 (1.42) | 0.67 (0.66) | 0.27 (0.35) |
| Pythia-70M | Natural-64 | 933 | 3.27 (2.07) | 2.48 (1.85) | 1.56 (1.44) | 1.05 (1.11) | 0.79 (0.90) |
| Pythia-70M | Copying | 654 | – | 4.25 (1.66) | 1.51 (1.36) | 0.79 (0.88) | 0.53 (0.61) |

**Mean over the generation, final checkpoints (loops: from the second copy onward)**

| Model | Natural, loop | Natural, no loop | Copied | Copying prompt, other loop |
|---|---|---|---|---|
| Pythia-1.4B | 0.40 [0.38, 0.41] | 1.14 [1.09, 1.19] | 0.12 [0.11, 0.12] | 0.30 [0.28, 0.31] |
| OLMo-2-1B | 0.42 [0.41, 0.43] | 1.45 [1.39, 1.52] | 0.18 [0.18, 0.19] | 0.35 [0.33, 0.36] |
| OLMo-1B-0724 | 0.37 [0.36, 0.38] | 1.18 [1.13, 1.23] | 0.10 [0.10, 0.11] | 0.27 [0.26, 0.28] |
| Pythia-70M | 0.46 [0.45, 0.47] | 1.10 [0.98, 1.24] | 0.20 [0.19, 0.20] | 0.36 [0.34, 0.39] |

## Starting and staying in a repetition under sampling

Final checkpoints, 1000 prompts, 3 seeds.

| Greedy / top-p 0.5 / 0.9 / 1.0 | Pythia-1.4B | OLMo-2-1B | OLMo-1B-0724 |
|---|---|---|---|
| Natural: reaches 2 copies (at least 16 tokens) | 75.2 / 22.1 / 3.5 / 1.8 | 77.1 / 23.6 / 3.1 / 1.6 | 76.5 / 26.5 / 3.2 / 1.7 |
| Natural: of those, still looping at the end | 89.9 / 62.2 / 22.1 / 11.1 | 96.4 / 79.0 / 26.1 / 8.2 | 92.5 / 67.6 / 23.7 / 9.8 |
| Copying: first token right | 37.6 / 34.2 / 27.4 / 24.5 | 38.1 / 33.1 / 26.1 / 24.1 | 43.4 / 39.6 / 31.6 / 28.3 |
| Copying: one full copy | 26.0 / 18.9 / 8.6 / 5.0 | 28.5 / 16.2 / 4.4 / 1.8 | 37.9 / 30.4 / 14.8 / 7.8 |
| Copying: exact to the end | 26.0 / 18.4 / 5.2 / 0.9 | 28.5 / 15.6 / 2.1 / 0.2 | 37.7 / 29.8 / 11.3 / 1.9 |

**Probability of staying on the loop for the next 64 tokens, after 4 copies, cycles of 16–50 tokens**

| Top-p |  | Pythia-1.4B | OLMo-2-1B | OLMo-1B-0724 | Pythia-70M |
|---|---|---|---|---|---|
| 0.5 | Natural | 89 [87, 92] | 93 [91, 95] | 96 [94, 97] | 86 [83, 88] |
| 0.5 | Copied prompts | 100 [99, 100] | 100 [99, 100] | 100 [100, 100] | 97 [96, 98] |
| 0.5 | Difference | -10 [-12, -8] | -6 [-8, -5] | -4 [-5, -3] | -12 [-14, -9] |
| 0.9 | Natural | 49 [46, 52] | 39 [37, 42] | 57 [55, 60] | 36 [33, 40] |
| 0.9 | Copied prompts | 81 [79, 84] | 61 [58, 63] | 91 [89, 92] | 67 [64, 69] |
| 0.9 | Difference | -32 [-35, -28] | -21 [-25, -18] | -33 [-36, -31] | -30 [-34, -26] |
| 1.0 | Natural | 25 [23, 27] | 16 [15, 17] | 29 [27, 31] | 10 [9, 11] |
| 1.0 | Copied prompts | 48 [46, 50] | 25 [23, 27] | 55 [54, 57] | 23 [22, 25] |
| 1.0 | Difference | -23 [-25, -20] | -9 [-11, -7] | -26 [-29, -24] | -14 [-15, -12] |

**Does entropy predict which prompts are copied at top-p 0.9?**

| Model | Predictor | Among | AUC |
|---|---|---|---|
| Pythia-1.4B | first-token entropy | all samples | 0.67 [0.61, 0.71] |
| Pythia-1.4B | first-token entropy | first token right | 0.45 [0.39, 0.52] |
| Pythia-1.4B | mean entropy, first copy | all samples | 0.77 [0.73, 0.81] |
| Pythia-1.4B | mean entropy, first copy | first token right | 0.77 [0.72, 0.81] |
| OLMo-2-1B | first-token entropy | all samples | 0.77 [0.70, 0.83] |
| OLMo-2-1B | first-token entropy | first token right | 0.56 [0.47, 0.64] |
| OLMo-2-1B | mean entropy, first copy | all samples | 0.67 [0.59, 0.73] |
| OLMo-2-1B | mean entropy, first copy | first token right | 0.78 [0.71, 0.85] |
| OLMo-1B-0724 | first-token entropy | all samples | 0.72 [0.69, 0.75] |
| OLMo-1B-0724 | first-token entropy | first token right | 0.52 [0.47, 0.56] |
| OLMo-1B-0724 | mean entropy, first copy | all samples | 0.70 [0.67, 0.74] |
| OLMo-1B-0724 | mean entropy, first copy | first token right | 0.75 [0.72, 0.78] |

**Where models leave the loop: share of the deviation probability (top-p 0.9) / share of the positions**

| Condition | Token type | Tokens | Pythia-1.4B | OLMo-2-1B | OLMo-1B-0724 | Pythia-70M |
|---|---|---|---|---|---|---|
| Copied prompts | content | all | 0.99 [0.92, 1.05] | 0.83 [0.77, 0.89] | 1.07 [1.02, 1.13] | 1.08 [1.03, 1.12] |
| Copied prompts | content | word starts | 1.15 [1.06, 1.22] | 0.95 [0.88, 1.02] | 1.24 [1.18, 1.31] | 1.21 [1.17, 1.26] |
| Copied prompts | function | all | 1.22 [1.07, 1.37] | 1.24 [1.13, 1.36] | 1.07 [0.95, 1.19] | 0.99 [0.92, 1.07] |
| Copied prompts | function | word starts | 1.04 [0.92, 1.17] | 1.08 [0.97, 1.18] | 0.93 [0.83, 1.04] | 0.88 [0.82, 0.95] |
| Copied prompts | newline | all | 1.01 [0.84, 1.18] | 2.57 [2.34, 2.83] | 0.76 [0.65, 0.88] | 0.43 [0.33, 0.54] |
| Copied prompts | newline | word starts | 0.86 [0.72, 1.01] | 2.24 [2.04, 2.46] | 0.66 [0.56, 0.77] | 0.37 [0.29, 0.47] |
| Copied prompts | number | all | 1.20 [0.68, 1.90] | 0.85 [0.54, 1.22] | 1.53 [1.07, 2.04] | 2.68 [2.19, 3.21] |
| Copied prompts | number | word starts | 1.07 [0.59, 1.67] | 0.90 [0.57, 1.26] | 1.42 [1.00, 1.87] | 2.45 [2.00, 2.93] |
| Copied prompts | other | all | – | 0.49 [0.24, 0.79] | – | – |
| Copied prompts | other | word starts | – | 0.43 [0.21, 0.69] | – | – |
| Copied prompts | punct | all | 0.66 [0.51, 0.82] | 0.59 [0.48, 0.70] | 0.68 [0.54, 0.83] | 0.71 [0.61, 0.82] |
| Copied prompts | punct | word starts | 0.57 [0.44, 0.70] | 0.51 [0.42, 0.61] | 0.59 [0.47, 0.72] | 0.63 [0.54, 0.72] |
| Natural | content | all | 0.80 [0.76, 0.84] | 0.73 [0.70, 0.77] | 0.76 [0.72, 0.79] | 0.76 [0.73, 0.80] |
| Natural | content | word starts | 0.87 [0.83, 0.92] | 0.79 [0.75, 0.83] | 0.82 [0.78, 0.86] | 0.83 [0.79, 0.87] |
| Natural | function | all | 1.30 [1.22, 1.37] | 1.10 [1.05, 1.16] | 1.33 [1.27, 1.40] | 1.28 [1.22, 1.33] |
| Natural | function | word starts | 1.23 [1.16, 1.30] | 1.03 [0.98, 1.08] | 1.24 [1.19, 1.30] | 1.20 [1.15, 1.25] |
| Natural | newline | all | 0.96 [0.81, 1.12] | 2.98 [2.50, 3.48] | 1.64 [1.44, 1.86] | 0.77 [0.66, 0.90] |
| Natural | newline | word starts | 0.90 [0.76, 1.05] | 2.78 [2.35, 3.24] | 1.53 [1.33, 1.73] | 0.73 [0.63, 0.84] |
| Natural | number | all | 1.71 [0.94, 2.59] | 0.48 [0.34, 0.61] | 0.79 [0.50, 1.15] | 1.26 [0.82, 1.81] |
| Natural | number | word starts | 1.45 [0.77, 2.22] | 0.44 [0.31, 0.58] | 0.76 [0.47, 1.11] | 1.23 [0.81, 1.70] |
| Natural | other | all | – | 0.66 [0.47, 0.91] | – | 0.99 [0.64, 1.43] |
| Natural | other | word starts | – | 0.62 [0.43, 0.84] | – | 0.94 [0.60, 1.36] |
| Natural | punct | all | 0.78 [0.68, 0.88] | 1.50 [1.37, 1.65] | 0.72 [0.64, 0.81] | 1.08 [0.99, 1.18] |
| Natural | punct | word starts | 0.73 [0.64, 0.82] | 1.40 [1.27, 1.53] | 0.67 [0.59, 0.76] | 1.02 [0.93, 1.11] |

## Changing a single token inside a repetition

One token replaced after 2, 4 or 8 copies, then 512 greedy tokens. % of changed loops.

| Model | Step | Condition | Copies | n | Same loop | Near copy | Returns | New loop | No loop | Text ends |
|---|---|---|---|---|---|---|---|---|---|---|
| OLMo-1B-0724 | 1.45M | Copying | 2 | 378 | 30 | 15 | 45 [41, 48] | 47 | 4 | 5 |
| OLMo-1B-0724 | 1.45M | Copying | 4 | 378 | 40 | 20 | 60 [56, 63] | 35 | 1 | 4 |
| OLMo-1B-0724 | 1.45M | Copying | 8 | 378 | 45 | 18 | 63 [60, 67] | 29 | 1 | 6 |
| OLMo-1B-0724 | 1.45M | Natural-64 | 2 | 713 | 36 | 10 | 46 [43, 49] | 50 | 1 | 3 |
| OLMo-1B-0724 | 1.45M | Natural-64 | 4 | 713 | 45 | 11 | 56 [53, 59] | 39 | 1 | 4 |
| OLMo-1B-0724 | 1.45M | Natural-64 | 8 | 713 | 54 | 9 | 63 [60, 65] | 32 | 1 | 4 |
| OLMo-2-1B | 5K | Copying | 2 | 574 | 39 | 20 | 59 [56, 62] | 38 | 1 | 2 |
| OLMo-2-1B | 5K | Copying | 4 | 574 | 60 | 17 | 77 [74, 79] | 21 | 0 | 2 |
| OLMo-2-1B | 5K | Copying | 8 | 574 | 73 | 12 | 85 [82, 87] | 13 | 0 | 2 |
| OLMo-2-1B | 5K | Natural-64 | 2 | 906 | 59 | 7 | 67 [64, 69] | 32 | 1 | 1 |
| OLMo-2-1B | 5K | Natural-64 | 4 | 906 | 69 | 6 | 76 [73, 78] | 23 | 0 | 1 |
| OLMo-2-1B | 5K | Natural-64 | 8 | 906 | 74 | 6 | 80 [78, 81] | 19 | 0 | 1 |
| OLMo-2-1B | 1.91M | Copying | 2 | 285 | 29 | 17 | 46 [42, 51] | 49 | 2 | 3 |
| OLMo-2-1B | 1.91M | Copying | 4 | 285 | 41 | 21 | 62 [58, 67] | 34 | 2 | 2 |
| OLMo-2-1B | 1.91M | Copying | 8 | 285 | 51 | 17 | 68 [64, 72] | 28 | 1 | 3 |
| OLMo-2-1B | 1.91M | Natural-64 | 2 | 744 | 34 | 13 | 47 [44, 49] | 51 | 2 | 1 |
| OLMo-2-1B | 1.91M | Natural-64 | 4 | 744 | 44 | 13 | 57 [54, 59] | 41 | 1 | 1 |
| OLMo-2-1B | 1.91M | Natural-64 | 8 | 744 | 51 | 13 | 64 [61, 66] | 34 | 0 | 1 |
| Pythia-1.4B | 5K | Copying | 2 | 631 | 26 | 27 | 53 [50, 56] | 45 | 1 | 1 |
| Pythia-1.4B | 5K | Copying | 4 | 631 | 42 | 24 | 66 [63, 69] | 31 | 0 | 2 |
| Pythia-1.4B | 5K | Copying | 8 | 631 | 52 | 20 | 72 [70, 75] | 25 | 1 | 3 |
| Pythia-1.4B | 5K | Natural-64 | 2 | 888 | 44 | 14 | 58 [55, 60] | 40 | 0 | 1 |
| Pythia-1.4B | 5K | Natural-64 | 4 | 888 | 57 | 12 | 69 [67, 71] | 29 | 0 | 2 |
| Pythia-1.4B | 5K | Natural-64 | 8 | 888 | 60 | 12 | 72 [70, 75] | 26 | 0 | 2 |
| Pythia-1.4B | 143K | Copying | 2 | 260 | 22 | 20 | 42 [37, 46] | 52 | 3 | 4 |
| Pythia-1.4B | 143K | Copying | 4 | 260 | 32 | 24 | 56 [51, 61] | 40 | 1 | 3 |
| Pythia-1.4B | 143K | Copying | 8 | 260 | 39 | 24 | 64 [59, 68] | 32 | 1 | 3 |
| Pythia-1.4B | 143K | Natural-64 | 2 | 685 | 35 | 11 | 46 [43, 49] | 48 | 1 | 5 |
| Pythia-1.4B | 143K | Natural-64 | 4 | 685 | 47 | 13 | 60 [57, 63] | 36 | 1 | 4 |
| Pythia-1.4B | 143K | Natural-64 | 8 | 685 | 50 | 16 | 66 [63, 69] | 30 | 0 | 4 |
| Pythia-70M | 143K | Copying | 2 | 654 | 52 | 16 | 68 [65, 71] | 31 | 0 | 1 |
| Pythia-70M | 143K | Copying | 4 | 654 | 67 | 12 | 79 [77, 82] | 18 | 0 | 2 |
| Pythia-70M | 143K | Copying | 8 | 654 | 77 | 10 | 87 [85, 89] | 12 | 0 | 1 |
| Pythia-70M | 143K | Natural-64 | 2 | 933 | 62 | 6 | 68 [66, 71] | 30 | 1 | 1 |
| Pythia-70M | 143K | Natural-64 | 4 | 933 | 71 | 5 | 76 [73, 78] | 22 | 1 | 1 |
| Pythia-70M | 143K | Natural-64 | 8 | 933 | 78 | 3 | 82 [80, 84] | 17 | 0 | 1 |

**By type of the replaced token, after 4 copies**

| Model | Condition | Replaced token | n | Does not return | Enters a new loop |
|---|---|---|---|---|---|
| Pythia-1.4B | Copying | content | 146 | 40 [34, 46] | 37 |
| Pythia-1.4B | Copying | function | 62 | 48 [39, 58] | 46 |
| Pythia-1.4B | Natural-64 | content | 306 | 32 [28, 36] | 30 |
| Pythia-1.4B | Natural-64 | function | 243 | 45 [40, 49] | 42 |
| OLMo-2-1B | Copying | content | 150 | 35 [29, 41] | 33 |
| OLMo-2-1B | Copying | function | 60 | 43 [34, 52] | 41 |
| OLMo-2-1B | Natural-64 | content | 310 | 40 [36, 44] | 38 |
| OLMo-2-1B | Natural-64 | function | 258 | 49 [44, 53] | 46 |

## Tokens copied before the first error

Copying prompts, greedy, 256 new tokens.

| Model | Step | Copying rate | Wrong at the first token | At least one full copy | Median tokens | Mean tokens |
|---|---|---|---|---|---|---|
| OLMo-2-1B | 1K | 0.0 | 98.2 | 0.0 | 0.0 | 0.0 |
| OLMo-2-1B | 2K | 0.8 | 76.1 | 0.8 | 0.0 | 3.1 |
| OLMo-2-1B | 5K | 57.0 | 18.9 | 58.0 | 256.0 | 149.7 |
| OLMo-2-1B | 10K | 51.4 | 31.6 | 52.0 | 256.0 | 133.9 |
| OLMo-2-1B | 36K | 25.8 | 61.5 | 25.9 | 0.0 | 67.4 |
| OLMo-2-1B | 1.91M | 28.8 | 61.6 | 28.9 | 0.0 | 74.8 |
| Pythia-1.4B | 1K | 10.4 | 33.6 | 10.6 | 4.0 | 32.1 |
| Pythia-1.4B | 2K | 58.8 | 23.1 | 58.5 | 256.0 | 151.9 |
| Pythia-1.4B | 5K | 63.8 | 22.8 | 63.9 | 256.0 | 164.9 |
| Pythia-1.4B | 10K | 49.1 | 36.8 | 49.1 | 26.0 | 127.3 |
| Pythia-1.4B | 36K | 44.0 | 44.6 | 44.0 | 7.5 | 113.8 |
| Pythia-1.4B | 143K | 26.2 | 62.1 | 26.1 | 0.0 | 67.7 |
| Pythia-70M | 1K | 2.5 | 55.1 | 2.5 | 0.0 | 9.4 |
| Pythia-70M | 2K | 23.9 | 38.5 | 24.6 | 5.0 | 65.6 |
| Pythia-70M | 5K | 68.1 | 13.0 | 68.5 | 256.0 | 176.9 |
| Pythia-70M | 10K | 53.6 | 20.7 | 53.9 | 256.0 | 140.1 |
| Pythia-70M | 36K | 57.4 | 21.8 | 57.6 | 256.0 | 148.9 |
| Pythia-70M | 143K | 64.7 | 16.0 | 65.8 | 256.0 | 168.7 |

**Without the strongest copying heads (mean ablation)**

| Model | Heads removed | Copying rate | Wrong at the first token |
|---|---|---|---|
| OLMo-2-1B | none | 27.8 | 61.2 |
| OLMo-2-1B | top 32 | 0.0 | 100.0 |
| OLMo-2-1B | top 4 | 0.2 | 92.8 |
| Pythia-1.4B | none | 24.8 | 63.2 |
| Pythia-1.4B | top 32 | 0.0 | 98.8 |
| Pythia-1.4B | top 4 | 0.8 | 91.6 |
