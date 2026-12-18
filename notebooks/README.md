# Notebooks (in the order they were run)

| File | Where it ran | What it does | GPU time |
|---|---|---|---|
| `00_starter_baseline.ipynb` | Kaggle | The organisers' starter model (Qwen2.5-Omni-3B, 4-bit, no tuning) on the first 100 dev questions, both tasks | short |
| `01_ladder_overnight.ipynb` | Kaggle, 2×T4 | Baseline + step-by-step ladder on 300 dev questions: clean-up, stop rules, "be specific" prompt, text few-shot examples, QLoRA (550 examples), Whisper cascade. Both tasks. | 8.5 h |
| `02_run1_qlora_vs_lora.ipynb` | Kaggle, 2×T4 | Data exploration; QLoRA continued to 2,000 examples (GPU 0) vs LoRA 16-bit on 2,000 → 7,025 examples (GPU 1); all 1,000 dev questions; CLIP photo index | 5.0 h |
| `03_final_run_colab.ipynb` | Colab, T4 | Best model (LoRA, 7,025): devtest answers for both tasks (leaderboard zips), Task 1 on all 1,000 dev, baseline comparison, floor, no-photo test, training-set RAG | 3.2 h |
| `03b_final_run_kaggle_repeat.ipynb` | Kaggle | The same final run repeated on Kaggle: identical scores | 2.6 h |
| `04_pearl_rag.ipynb` | Colab, T4 | Pearl as an outside retrieval source (overlap check, two variants) | 0.5 h |

The decoding tests (MBR, beam search) were run by pasting the cells in [`../src/decoding_cells.py`](../src/decoding_cells.py) at the end of `04_pearl_rag.ipynb`; their results are in [`../results/final_results.md`](../results/final_results.md).

All notebooks are saved **with their outputs**: they are the evidence for every number in `results/`.
Secrets (Hugging Face, GitHub tokens) were read from Kaggle/Colab secrets and are not in the files.

**Inputs between notebooks.** `02` reads the QLoRA-550 adapter from `01`; `03` and `04` read the LoRA-7,025 adapter from `02` (as a Kaggle notebook input, or from Google Drive on Colab). The adapters are not in this repository (GitHub's 100 MB limit).
