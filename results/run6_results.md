# run6 results (Task 2, dev)

Finished: 2026-12-15 22:13 UTC | SMOKE test: False | 9.9 h

## Scores (official scorer, BERTScore-F1)

| setup           | stage   |   trained_examples |    n | complete   |     F1 |     BLEU |   ROUGE_L |   words |
|:----------------|:--------|-------------------:|-----:|:-----------|-------:|---------:|----------:|--------:|
| q7b_lora16_2000 | C1      |               2000 | 1000 | True       | 0.7468 |  13.0975 |    0.2413 |  18.444 |
| q7b_lora16_8875 | C2      |               8875 | 1000 | True       | 0.7598 |  15.7063 |    0.2741 |  18.701 |
| lora16_2000     | Run 1   |               2000 | 1000 | True       | 0.7379 | nan      |  nan      | nan     |
| lora16_7025     | Run 1   |               7025 | 1000 | True       | 0.7491 | nan      |  nan      | nan     |

## Paired comparisons (bootstrap, 2,000 resamples, seed 0)

| comparison                                     | base            | new             |    n |   change |     low |   high | verdict   |
|:-----------------------------------------------|:----------------|:----------------|-----:|---------:|--------:|-------:|:----------|
| C1 vs Run 1's lora16_2000: 7B vs 3B, same data | lora16_2000     | q7b_lora16_2000 | 1000 |   0.0089 |  0.0062 | 0.0114 | real gain |
| C1 vs Run 1's best (3B, 7,025 examples)        | lora16_7025     | q7b_lora16_2000 | 1000 |  -0.0023 | -0.0051 | 0.0007 | not sure  |
| C2 vs C1: more data (7B)                       | q7b_lora16_2000 | q7b_lora16_8875 | 1000 |   0.013  |  0.0102 | 0.016  | real gain |
| C2 vs Run 1's best (3B, 7,025 examples)        | lora16_7025     | q7b_lora16_8875 | 1000 |   0.0107 |  0.008  | 0.0136 | real gain |

## Stages (training speed, memory)

| stage   | adapter         |   examples |   planned | complete   |   examples_total |      lr |   warmup |   minutes |   s_per_example |   loss_last50 | eval     | peak_gb                      |
|:--------|:----------------|-----------:|----------:|:-----------|-----------------:|--------:|---------:|----------:|----------------:|--------------:|:---------|:-----------------------------|
| C1      | q7b_lora16_2000 |       2000 |      2000 | True       |             2000 | 0.0002  |       10 |     112.3 |            3.37 |        1.4283 | complete | {"gpu0": 9.76, "gpu1": 8.89} |
| C2      | q7b_lora16_8875 |       6875 |      6875 | True       |             8875 | 0.00015 |        0 |     384.2 |            3.35 |        1.1001 | complete | {"gpu0": 9.77, "gpu1": 8.9}  |

## Verdict

Best adapter of this run: q7b_lora16_8875 (dev F1 0.7598 on 1000 questions). Versus lora16_7025: +0.0107 (95% range +0.0080 to +0.0136, n=1000) -> real gain. -> Candidate for the devtest submission.

## Timing test (step 0)

```
[
 {
  "mode": "fp16",
  "ok": true,
  "dtype": "torch.float16",
  "lm_layers_config": 28,
  "lm_layers_found": 28,
  "lora_modules": 196,
  "trainable_M": 40.4,
  "placement": {
   "0": 15,
   "1": 19
  },
  "peak_after_load_gb": {
   "gpu0": 8.75,
   "gpu1": 8.05
  },
  "load_min": 1.0,
  "train": {
   "examples": 16,
   "trained": 16,
   "nonfinite_loss": 0,
   "out_of_memory": 0,
   "s_per_example": 2.87,
   "s_first_example": 8.799,
   "loss_first4": 2.641,
   "loss_last4": 2.698,
   "lora_weights_finite": true,
   "peak_alloc_gb": {
    "gpu0": 9.68,
    "gpu1": 8.84
   },
   "peak_reserved_gb": {
    "gpu0": 10.1,
    "gpu1": 8.95
   }
  },
  "gen": {
   "questions": 40,
   "seconds": 114,
   "items_per_s": 0.351,
   "arabic_share": 1.0,
   "peak_alloc_gb": {
    "gpu0": 9.65,
    "gpu1": 8.97
   },
   "first_answers": [
    "في الصورة دي، الفوانيس دي مهمة جداً في السوق التقاليدي في المغرب. بسواها، مش من مصر.",
    "المعلم المشهورة اللي باينة من الشباك دي هي برج خليفة في دبي.",
    "في الصورة دي، مكان اسمه داونتي - لبنان. فيه جبال وسهل. الصورة قديمة."
   ]
  },
  "reasons": []
 }
]
```

![training loss](../figures/run6_loss.png)
