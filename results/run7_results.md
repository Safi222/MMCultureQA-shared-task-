# run7 results (Task 2, dev)

Finished: 2026-12-16 15:59 UTC | SMOKE test: False | 8.9 h

## Scores (official scorer, BERTScore-F1)

| setup               | stage   |   trained_examples |    n | complete   |     F1 |     BLEU |   ROUGE_L |   words |
|:--------------------|:--------|-------------------:|-----:|:-----------|-------:|---------:|----------:|--------:|
| q7b_lora16_full_ep2 | D1      |              17750 | 1000 | True       | 0.7652 |  17.2914 |     0.289 |  18.885 |
| lora16_2000         | Run 1   |               2000 | 1000 | True       | 0.7379 | nan      |   nan     | nan     |
| lora16_7025         | Run 1   |               7025 | 1000 | True       | 0.7491 | nan      |   nan     | nan     |
| q7b_lora16_8875     | Run 6   |               8875 | 1000 | True       | 0.7598 | nan      |   nan     | nan     |
| lora16_full_ep2     | Run 5   |              17750 | 1000 | True       | 0.7588 | nan      |   nan     | nan     |
| lora64_full_ep1     | Run 5   |               8875 | 1000 | True       | 0.7563 | nan      |   nan     | nan     |
| lora16_full_ep1     | Run 5   |               8875 | 1000 | True       | 0.7541 | nan      |   nan     | nan     |
| lora64_7025         | Run 5   |               7025 | 1000 | True       | 0.7547 | nan      |   nan     | nan     |

## Paired comparisons (bootstrap, 2,000 resamples, seed 0)

| comparison                                                | base            | new                 |    n |   change |    low |   high | verdict   |
|:----------------------------------------------------------|:----------------|:--------------------|-----:|---------:|-------:|-------:|:----------|
| D1 vs Run 6's 7B (1 pass): a 2nd pass                     | q7b_lora16_8875 | q7b_lora16_full_ep2 | 1000 |   0.0054 | 0.0028 | 0.008  | real gain |
| D1 vs Run 5's best 3B (2 passes): 7B vs 3B, same training | lora16_full_ep2 | q7b_lora16_full_ep2 | 1000 |   0.0064 | 0.0037 | 0.0093 | real gain |
| D1 vs Run 1's best (submitted)                            | lora16_7025     | q7b_lora16_full_ep2 | 1000 |   0.0161 | 0.0129 | 0.0193 | real gain |

## Stages (training speed, memory)

| stage   | adapter             |   examples |   planned | complete   |   examples_total |     lr |   warmup |   minutes |   s_per_example |   loss_last50 | eval     | peak_gb                      |
|:--------|:--------------------|-----------:|----------:|:-----------|-----------------:|-------:|---------:|----------:|----------------:|--------------:|:---------|:-----------------------------|
| D1      | q7b_lora16_full_ep2 |       8875 |      8875 | True       |            17750 | 0.0001 |       10 |       480 |            3.24 |        0.9352 | complete | {"gpu0": 9.76, "gpu1": 8.89} |

## Verdict

Best adapter of this run: q7b_lora16_full_ep2 (dev F1 0.7652 on 1000 questions). Versus lora16_7025: +0.0161 (95% range +0.0129 to +0.0193, n=1000) -> real gain. -> Candidate for the devtest submission.

q7b_lora16_full_ep2 vs the best earlier system (q7b_lora16_8875): +0.0054 (95% range +0.0028 to +0.0080, n=1000) -> real gain.

## Consensus between systems (no reference answers used to pick)

| setup                   | systems                                                                                                   |    n |     F1 | vs                  |   change |     low |   high | verdict   | picked                                                                                                                       |
|:------------------------|:----------------------------------------------------------------------------------------------------------|-----:|-------:|:--------------------|---------:|--------:|-------:|:----------|:-----------------------------------------------------------------------------------------------------------------------------|
| consensus of the 3 best | q7b_lora16_full_ep2 + q7b_lora16_8875 + lora16_full_ep2                                                   | 1000 | 0.7675 | q7b_lora16_full_ep2 |   0.0023 |  0.0005 | 0.0041 | real gain | q7b_lora16_full_ep2 46%, q7b_lora16_8875 38%, lora16_full_ep2 15%                                                            |
| consensus of all 6      | q7b_lora16_full_ep2 + q7b_lora16_8875 + lora16_full_ep2 + lora64_full_ep1 + lora64_7025 + lora16_full_ep1 | 1000 | 0.7665 | q7b_lora16_full_ep2 |   0.0013 | -0.0012 | 0.0036 | not sure  | lora64_full_ep1 21%, lora16_full_ep2 19%, lora16_full_ep1 19%, lora64_7025 18%, q7b_lora16_full_ep2 12%, q7b_lora16_8875 12% |

Upper bound (always the best answer, needs the references): 0.7951.

![training loss](../figures/run7_loss.png)
