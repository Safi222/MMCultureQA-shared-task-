# Final results: MMCultureQA, Egyptian Arabic (arz)

Best system: Qwen2.5-Omni-3B with LoRA 16-bit (r=16), trained on 7,025 written training examples. Greedy decoding, no retrieval. Colab T4, 3.2 GPU hours. Official scorer: BERTScore-F1 (mmBERT-base, layer 17). Paired bootstrap, 95% range.

## Leaderboard (devtest, hidden answers)
| Task | Rank | BERTScore-F1 | P | R | BLEU | ROUGE-L | Coverage |
|---|---|---|---|---|---|---|---|
| Task 2 (written) | 17 | **0.7460** | 0.7530 | 0.7409 | 14.08 | 0.2471 | 1.0000 |

Organisers' baseline on devtest: 0.663. Dev (0.7491) and devtest (0.7460) agree, so the system was not tuned to dev by accident.

## Dev, all 1,000 questions
| | F1 | BLEU | ROUGE-L | Words |
|---|---|---|---|---|
| Task 2 (written) | 0.7491 | 14.16 | 0.2529 | 18.9 |
| Task 1 (spoken) | 0.7439 | 13.75 | 0.2441 | 18.8 |
| Floor: copy the question | 0.6594 | 4.43 | 0.1629 | 11.7 |

## Paired tests
| Comparison | n | Change | 95% range | Verdict |
|---|---|---|---|---|
| Task 2: best vs task baseline (0.6618 → 0.7462) | 300 | +0.0844 | +0.0775 to +0.0915 | real gain |
| Task 1: best vs task baseline (0.6255 → 0.7445) | 300 | +0.1191 | +0.1121 to +0.1261 | real gain |
| Task 2: best vs QLoRA-550 (0.7247 → 0.7462) | 300 | +0.0215 | +0.0163 to +0.0271 | real gain |
| Task 1: best vs QLoRA-550 (0.7142 → 0.7445) | 300 | +0.0303 | +0.0249 to +0.0361 | real gain |
| Task 2: with photo vs no photo (0.711) | 300 | +0.0337 | +0.0279 to +0.0397 | real gain |
| Task 2: training-photo RAG (2 CLIP neighbours) vs no RAG | 300 | −0.0129 | −0.0179 to −0.0082 | real loss |
| Task 2: Pearl RAG, always 2 neighbours (0.7366) | 300 | −0.0084 | −0.0125 to −0.0041 | real loss |
| Task 2: Pearl RAG, only neighbours with CLIP ≥ 0.85 (0.7431; used for 23 of 300) | 300 | −0.0020 | −0.0035 to −0.0007 | real loss |
| Task 2: MBR decoding, 6 samples + greedy, official scorer as utility (0.7474) | 300 | +0.0024 | −0.0004 to +0.0054 | not sure |
| Task 2: beam search, 4 beams (0.7077) | 300 | −0.0373 | −0.0434 to −0.0313 | real loss |
| Written minus spoken | 1,000 | +0.0052 | +0.0023 to +0.0080 | small but real |

The RAG, decoding and no-photo tests all used the first 300 dev rows, where the best model (greedy, no RAG) scores 0.7450. Answer lengths: greedy 18.7 words, MBR 18.9, beam 18.4. Checkpoint averaging (soup) was not run, because the LoRA-2,000 adapter was not uploaded.

## Pearl (retrieval source only)
- `UBC-NLP/PEARL`: gated, CC BY-NC-ND 4.0. One split ("test"): 6,301 rows on 2,064 distinct photos.
- Fields: augmented_caption (formal Arabic), question, answer, answer_letter, choices, category, country, question_type, and others.
- Overlap with task photos: 0 exact copies and 0 near-duplicates (CLIP ≥ 0.95) for both dev and devtest.
- Similarity of the retrieved neighbours: median CLIP 0.725; only 5% were ≥ 0.85.
- Takeaway: retrieval added at answer time hurt the fine-tuned model in every form. The more similar the retrieved photo, the smaller the harm, but there was never a gain. Run time: 0.5 GPU hours on Colab.

## By region (best model, 1,000 dev)
| Region named | n | Task 2 | Task 1 |
|---|---|---|---|
| Africa | 96 | 0.7613 | 0.7595 |
| Gulf / Levant / Iraq | 219 | 0.7663 | 0.7602 |
| No place named | 683 | 0.7420 | 0.7365 |
| Mixed | 2 | 0.6836 | 0.7202 |

## Leaderboard files
`submit_task2_arz.zip` and `submit_task1_arz.zip` (devtest, format checker OK) are in Google Drive at `mmcqa_final/submission/`. They use greedy decoding and no retrieval. Task 2 is scored above; the Task 1 devtest score is not recorded here.
