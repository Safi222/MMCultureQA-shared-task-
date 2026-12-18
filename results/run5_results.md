# run5 results (Task 2, dev)

Finished: 2026-12-15 19:14 UTC | SMOKE test: False | 7.0 h

## Scores (official scorer, BERTScore-F1)

| setup           | stage   |   trained_examples |    n | complete   |     F1 |     BLEU |   ROUGE_L |   words |
|:----------------|:--------|-------------------:|-----:|:-----------|-------:|---------:|----------:|--------:|
| lora16_full_ep1 | A1      |               8875 | 1000 | True       | 0.7541 |  14.9384 |    0.2662 |  18.732 |
| lora16_full_ep2 | A2      |              17750 | 1000 | True       | 0.7588 |  16.4365 |    0.2771 |  18.939 |
| lora64_2000     | B1      |               2000 | 1000 | True       | 0.7393 |  12.216  |    0.2317 |  18.704 |
| lora64_7025     | B2      |               7025 | 1000 | True       | 0.7547 |  15.0973 |    0.2664 |  18.285 |
| lora64_full_ep1 | B3      |               8875 | 1000 | True       | 0.7563 |  15.4059 |    0.2677 |  19.113 |
| lora16_2000     | Run 1   |               2000 | 1000 | True       | 0.7379 | nan      |  nan      | nan     |
| lora16_7025     | Run 1   |               7025 | 1000 | True       | 0.7491 | nan      |  nan      | nan     |

## Paired comparisons (bootstrap, 2,000 resamples, seed 0)

| comparison                                          | base            | new             |    n |   change |     low |   high | verdict   |
|:----------------------------------------------------|:----------------|:----------------|-----:|---------:|--------:|-------:|:----------|
| A1 vs Run 1's best: more data (r=16)                | lora16_7025     | lora16_full_ep1 | 1000 |   0.005  |  0.0026 | 0.0076 | real gain |
| A2 vs A1: a 2nd epoch                               | lora16_full_ep1 | lora16_full_ep2 | 1000 |   0.0046 |  0.0022 | 0.0071 | real gain |
| A2 vs Run 1's best: more data + 2nd epoch           | lora16_7025     | lora16_full_ep2 | 1000 |   0.0097 |  0.007  | 0.0124 | real gain |
| B1 vs Run 1's lora16_2000: rank 64 vs 16, same data | lora16_2000     | lora64_2000     | 1000 |   0.0014 | -0.0008 | 0.0035 | not sure  |
| B2 vs Run 1's best: rank 64 vs 16, 7025 examples    | lora16_7025     | lora64_7025     | 1000 |   0.0056 |  0.0031 | 0.0081 | real gain |
| B3 vs A1: rank 64 vs 16, all examples               | lora16_full_ep1 | lora64_full_ep1 | 1000 |   0.0022 |  0.0001 | 0.0044 | real gain |

## Stages (training speed, memory)

| stage   | adapter         |   examples |   planned | complete   |   examples_total |      lr |   warmup |   minutes |   s_per_example |   loss_last50 | eval     | peak_gb         |
|:--------|:----------------|-----------:|----------:|:-----------|-----------------:|--------:|---------:|----------:|----------------:|--------------:|:---------|:----------------|
| A1      | lora16_full_ep1 |       1850 |      1850 | True       |             8875 | 0.00015 |        0 |      57.8 |            1.87 |        1.2242 | complete | {"gpu0": 10.09} |
| A2      | lora16_full_ep2 |       8875 |      8875 | True       |            17750 | 0.0001  |       10 |     275.3 |            1.86 |        0.9977 | complete | {"gpu0": 10.09} |
| B1      | lora64_2000     |       2000 |      2000 | True       |             2000 | 0.0002  |       10 |      62.2 |            1.86 |        1.4998 | complete | {"gpu0": 11.47} |
| B2      | lora64_7025     |       5025 |      5025 | True       |             7025 | 0.00015 |        0 |     156   |            1.86 |        1.2352 | complete | {"gpu0": 11.48} |
| B3      | lora64_full_ep1 |       1850 |      1850 | True       |             8875 | 0.00015 |        0 |      57.3 |            1.86 |        1.163  | complete | {"gpu0": 11.48} |

## Verdict

Best adapter of this run: lora16_full_ep2 (dev F1 0.7588 on 1000 questions). Versus lora16_7025: +0.0097 (95% range +0.0070 to +0.0124, n=1000) -> real gain. -> Candidate for the devtest submission.

![training loss](../figures/run5_loss.png)
