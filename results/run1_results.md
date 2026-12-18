# Run 1 results (Task 2, all 1,000 dev questions)

Kaggle, 2× T4, 5.0 GPU hours. Official scorer (BERTScore-F1, mmBERT-base layer 17). Paired bootstrap, 2,000 resamples.

| Model | Training examples | F1 | BLEU | ROUGE-L | Words |
|---|---|---|---|---|---|
| QLoRA (4-bit), continued | 2,000 | 0.7363 | 11.24 | 0.2215 | 18.4 |
| LoRA 16-bit | 2,000 | 0.7379 | 11.56 | 0.2277 | 18.3 |
| **LoRA 16-bit** | **7,025** | **0.7491** | **14.16** | **0.2529** | **18.9** |

Gold answers: median 20 words.

## Findings
- **More data helps, twice:**
  - QLoRA 550 → 2,000 examples: +0.0128 (95% CI +0.0080 to +0.0176, n=300 shared items), a real gain.
  - LoRA 2,000 → 7,025 examples: +0.0111 (95% CI +0.0085 to +0.0137, n=1,000), a real gain.
- **4-bit vs 16-bit makes no measurable difference:** LoRA − QLoRA at 2,000 examples = +0.0017 (95% CI −0.0006 to +0.0040), not significant. This matches Dettmers et al. (2023).
- **Speed on T4:** 16-bit LoRA trained about 5× faster (≈1.8 s vs ≈8–9 s per example) and answered about 2.4× faster (0.41 vs 0.17 items/s). The likely cause is that 4-bit dequantisation plus bf16, which the T4 only emulates, is slow; fp16 runs natively on the T4's tensor cores.
- **Data exploration:**
  - No dev photo also appears in train (0 of 1,000), so photo-based RAG can only find similar photos, not the same one.
  - 68% of dev items name no place. Among the rest, Gulf/Levant/Iraq make up 22% and Africa 10%.
  - Top countries named in dev: Saudi 35, Egypt 30, Qatar 25, UAE 24, Morocco 23.
- **Model for the final run:** LoRA 16-bit, 7,025 examples (`run1/adapters/lora16_7025`).
