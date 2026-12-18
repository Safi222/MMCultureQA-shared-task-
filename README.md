# MMCultureQA (SemEval-2027) · Egyptian Arabic · Task 1 + Task 2

Course project for *Advanced Language and Multimodal Models*. A photo from the Arab world and a question about it (written in Task 2, spoken in Task 1). The answer must be one or two sentences in **Egyptian Arabic**.

**Main result.** Fine-tuning **Qwen2.5-Omni-3B** with **LoRA** on 7,025 task training examples beats the task baseline by **+0.084** (written) and **+0.119** (spoken) BERTScore-F1 on the same 300 dev questions. It scores **0.749 / 0.744** on all 1,000 dev questions. The model is trained only on *written* questions, yet the written-vs-spoken gap shrinks from 0.036 to 0.005.

## Results (official scorer: BERTScore-F1, mmBERT-base layer 17; higher is better)

| System | Task 2 dev | Task 1 dev | Questions |
|---|---|---|---|
| Task baseline (organisers' script) | 0.662 | 0.626 | 300 |
| Floor: copy the question | 0.659 | — | 1,000 |
| Best model without the photo | 0.711 | — | 300 |
| Whisper → text cascade | — | 0.658 | 300 |
| QLoRA (4-bit), 550 examples | 0.725 | 0.714 | 300 |
| QLoRA (4-bit), 2,000 examples | 0.736 | — | 1,000 |
| LoRA (16-bit), 2,000 examples | 0.738 | — | 1,000 |
| **LoRA (16-bit), 7,025 examples (submitted)** | **0.749** | **0.744** | **1,000** |
| **Leaderboard (devtest), rank 17** | **0.746** | — | 1,000 |
| *After the submission:* | | | |
| LoRA r=64, 8,875 examples (Run 5) | 0.756 | — | 1,000 |
| LoRA r=16, 8,875 examples × 2 passes (Run 5) | 0.759 | — | 1,000 |
| 7B model, LoRA r=16, 8,875 examples (Run 6) | 0.760 | — | 1,000 |
| **7B model, LoRA r=16, 8,875 examples × 2 passes (Run 7)** | **0.765** | — | 1,000 |
| Consensus of the 3 best systems (Run 7) | 0.768 | — | 1,000 |

Paired bootstrap (2,000 resamples, same questions):

| Comparison | Change | 95% CI |
|---|---|---|
| Best vs baseline, Task 2 | +0.084 | +0.078 to +0.092 |
| Best vs baseline, Task 1 | +0.119 | +0.112 to +0.126 |
| More data: 550 → 2,000 | +0.013 | +0.008 to +0.018 |
| More data: 2,000 → 7,025 | +0.011 | +0.009 to +0.014 |
| 16-bit LoRA vs 4-bit QLoRA | +0.002 | −0.001 to +0.004 (n.s.) |
| More data: 7,025 → 8,875 | +0.005 | +0.003 to +0.008 |
| 2nd pass over the data | +0.005 | +0.002 to +0.007 |
| Rank 64 vs 16, same 2,000 examples | +0.001 | −0.001 to +0.004 (n.s.) |
| 7B vs 3B, same 2,000 examples | +0.009 | +0.006 to +0.011 |
| 7B vs 3B, same 8,875 examples (1 pass) | +0.006 | +0.003 to +0.008 |
| 7B (1 pass) vs 3B (2 passes), 8,875 examples | +0.001 | −0.002 to +0.004 (n.s.) |
| 2nd pass, 7B | +0.005 | +0.003 to +0.008 |
| 7B vs 3B, both 2 passes | +0.006 | +0.004 to +0.009 |
| Best 7B vs submitted system | +0.016 | +0.013 to +0.019 |
| Consensus of 3 systems vs best 7B | +0.002 | +0.001 to +0.004 |

These did **not** help: a "be specific" prompt (−0.020), retrieved text examples, retrieval from training photos (−0.013), retrieval from Pearl (−0.008), beam search (−0.037), and MBR decoding (+0.002, n.s.). Full tables: [`results/final_results.md`](results/final_results.md), [`results/run1_results.md`](results/run1_results.md), [`results/run5_results.md`](results/run5_results.md), [`results/run6_results.md`](results/run6_results.md), [`results/run7_results.md`](results/run7_results.md).

## Method in short
- **Model:** Qwen2.5-Omni-3B *thinker* (open weights). The vision and audio encoders are frozen; LoRA r = 16, α = 32 on q, k, v, o, gate, up and down of all 36 language-model layers (29.9 M trainable parameters).
- **Training:** answer-only loss (the answer ends with the end-of-turn token), lr 2e-4, 1 pass, gradient accumulation 8, seed 2027.
- **Data:** answers of 8–50 words, no duplicate questions, country-balanced first 1,500 (LIMA-style), then scaled to 7,025.
- **Decoding:** greedy, up to 96 tokens, stop at end of turn, no repeated 4-grams, repetition penalty 1.05, light clean-up.
- **Speech (Task 1):** the audio goes straight into the same fine-tuned model. There is no transcription step and no audio training.

## Repository
```
notebooks/     the executed notebooks, in run order, with outputs (see notebooks/README.md)
src/           shared code, the decoding-test cells, the results plot
tools/         kaggle_run.py: run a notebook on a Kaggle GPU from the terminal
results/       final_results.md (incl. leaderboard), run1_results.md
predictions/   where the submitted devtest zips are kept
figures/       architecture diagram, plots
docs/          oral-exam slides, talk guide, how to work from VS Code
```

## Working from VS Code
See [`docs/WORKING_IN_VSCODE.md`](docs/WORKING_IN_VSCODE.md): push to GitHub, run cells on a Colab GPU inside VS Code, and send long runs to Kaggle with `python tools/kaggle_run.py`.

## Next steps (to improve the score)
1. **More data, more passes:** all ~8,875 filtered training examples, 2 epochs (the curve was still rising: +0.013, then +0.011).
2. **A bigger model:** a 7B vision-language model with QLoRA (slower on T4, so budget the GPU hours).
3. **Knowledge distillation:** fine-tune a stronger open Arabic model (e.g. AIN-7B) on the task data, let it answer extra photos, and train the 3B model on those answers.
4. **Retrieval-augmented fine-tuning:** train *with* retrieved context in the prompt, so the model learns when to use it.

## Reproduce
1. Kaggle (GPU T4 ×2, Internet on) or Colab (T4). Each notebook downloads the task data with the official `mmcultureqa` scripts.
2. Run the notebooks in order. Each one reads the previous one's output (the trained adapter) from a Kaggle input or from Google Drive, as its first cells explain.
3. The trained adapters (~114 MB each) are not in this repository because of GitHub's 100 MB limit. They are in the Kaggle notebook outputs.

Compute: about 17 GPU hours on free T4s in total. The final run gave identical scores on Kaggle and Colab.

## Data and licences
- Task data: MMCultureQA / `QCRI/MMCQA-SemEval27`, used under the task's terms. It is not redistributed here.
- Pearl (`UBC-NLP/PEARL`, CC BY-NC-ND 4.0) was used only as a retrieval source at answer time. It was never trained on and is not redistributed. There are 0 overlapping photos with dev or devtest.
- Only open-weight models were used: Qwen2.5-Omni-3B, Whisper large-v3-turbo, CLIP ViT-B/32, mmBERT-base (scorer).

## References
Dettmers et al. 2023 (QLoRA) · Hu et al. 2022 (LoRA) · Zhou et al. 2023 (LIMA) · Radford et al. 2023 (Whisper) · Radford et al. 2021 (CLIP) · Freitag et al. 2022 (MBR) · Xu et al. 2025 (Qwen2.5-Omni) · the Pearl benchmark (UBC-NLP).
