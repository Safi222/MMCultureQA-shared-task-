# Predictions

- `submit_task2_arz.zip`, `submit_task1_arz.zip`: the devtest files submitted to the leaderboard (greedy decoding, no retrieval).
- `submit_task2_arz_7b.zip` (+ `prediction_task2_arz_7b.jsonl`): devtest Task 2 answers of the best system, Qwen2.5-Omni-7B + LoRA r=16, 2 passes (Run 7, dev F1 0.7652), made by notebook 08. Format check OK, 1,000/1,000 ids.
- `dev/`: dev answers of the best model (`T2_dev_new.jsonl`, `T1_dev_new.jsonl`) and of the side experiments (RAG, no photo, MBR, beam).

Each line: `{"id": ..., "answer": ...}`. Gold answers are not included (task data).
