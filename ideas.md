# ideas.md: next experiments for MMCultureQA, Egyptian Arabic (Task 2)

Instructions for the coding assistant working in this repo. Read this whole file first, then the code it points to.

## 1. Goal
Improve the **Task 2 (written question)** score: photo from the Arab world + written question in Egyptian Arabic → 1–2 sentence answer in Egyptian Arabic. Metric: official BERTScore-F1 (mmBERT-base, layer 17), higher is better.

Current best (submitted): **Qwen2.5-Omni-3B + LoRA 16-bit, r=16, 7,025 training examples, greedy decoding, no retrieval**
- dev (all 1,000): **0.7491** · devtest leaderboard: **0.7460** (rank 17; top teams ≈ 0.78–0.81)
- Floor (copy the question as the answer): 0.6594. Organisers' baseline: 0.662 dev (300 q) / 0.663 devtest.

All numbers: `results/final_results.md`, `results/run1_results.md`.

## 2. Where the working code is (reuse it, don't rewrite it)
- `notebooks/02_run1_qlora_vs_lora.ipynb`: **the template to copy.** Its cells contain:
  - data download (official `mmcultureqa` repo scripts) and the **training order** (`choose_training_set` + `extra` → `train_order.jsonl`, about 8,875 filtered examples);
  - `%%writefile common.py`: model loading (`load`), prompt (`PROMPT_NEW`, `build_msgs`), generation settings (`gen_settings(proc, "stop")`), resumable answering (`answer_all`), **answer-only training loop** (`train`), LoRA target modules (`lora_targets`), output clean-up (`clean`);
  - `%%writefile worker.py`: one job per GPU, run as two subprocesses (`CUDA_VISIBLE_DEVICES=0/1`) in parallel, with a time budget (`DEADLINE`) and status files;
  - scoring with the official scorer (`score_file`), **paired bootstrap** (`boot`, 2,000 resamples), loss plot, GitHub push of small files.
- `notebooks/03_final_run_colab.ipynb`: how the **devtest submission** is made (`make_submission`): answers → `C.clean` → `prediction_qa_arz.jsonl` with `{"id", "answer", "lang": "arz"}` → official `format_checker/check_format.py` → zip containing `prediction.jsonl`.
- `src/common_src.py`: the same shared code as a plain file.

Keep these exactly as they are: same prompt (`PROMPT_NEW`, also used in training), same `gen_settings(proc, "stop")`, same `clean`, same scorer, same `TARGET_WORDS` (20). Then only the tested change differs.

## 3. Keep (it worked) / drop (it didn't)
**Keep**
- 16-bit LoRA, fp16 on T4 (not bf16: the T4 has no native bf16), r=16, α=32, dropout 0.05, on q/k/v/o/gate/up/down of all LM layers; vision (and audio) encoders frozen.
- Answer-only loss; the answer ends with `<|im_end|>` so the model learns to stop.
- Data: answers of 8–50 words, deduplicated questions, country-balanced first 1,500, then the rest (fixed seed 2027 order).
- More data: 550 → 2,000 (+0.013), 2,000 → 7,025 (+0.011), both significant. **The curve was still rising.**
- Output clean-up + stop rules; greedy decoding, max 96 new tokens.

**Drop** (all measured on 300 dev, paired bootstrap)
- "Be specific" prompt used zero-shot (−0.020), few-shot text examples (n.s.; −0.008 after fine-tuning).
- Retrieval at answer time: training photos (−0.013), Pearl (−0.008; −0.002 with CLIP ≥ 0.85).
- Beam search (−0.037), MBR (+0.002, n.s., 6× slower).
- 4-bit QLoRA for training: same quality as 16-bit (+0.002, n.s.) but ~5× slower on T4.

## 4. Inputs the new notebooks need (Kaggle)
Attach the **Run 1 Kaggle notebook's output** as an input (Add Input → Your Work). It contains:
- `run1/adapters/lora16_7025/` (current best adapter) and `run1/adapters/lora16_2000/` (if present; name may be `lora16_<n>`);
- `run1/train_order.jsonl` (the exact training order);
- `run1/scores/T2_lora16_*.csv`: per-question F1 on all 1,000 dev for each LoRA adapter (needed for paired tests).
Find files with `glob("/kaggle/input/**/…", recursive=True)` as notebook 03 does; never hard-code the input folder name.

Secrets: `HF_TOKEN` (and optional `GITHUB_TOKEN`) from Kaggle secrets. Never write tokens into files.

## 5. Experiments (budget: 30 Kaggle GPU hours this week)

### Notebook `notebooks/05_more_data_and_bigger_lora.ipynb`: one Kaggle session, GPU T4 ×2, ≈ 7–8 h
Two workers in parallel, like notebook 02.

**GPU 0, experiment A: more data + 2nd epoch (r=16)**
1. A1: load the base model fp16 + `lora16_7025` (`PeftModel.from_pretrained(..., is_trainable=True)`), continue on `order[7025:]` (≈1,850 unseen examples), lr 1.5e-4, warmup 0. Save `lora16_full_ep1`. Score all 1,000 dev.
2. A2: second epoch over the whole order (≈8,875 examples), **reshuffled with seed 2028**, lr 1e-4, warmup 10, linear decay. Save `lora16_full_ep2`. Score all 1,000 dev.
- Time at 1.8 s/example: A1 ≈ 1 h, A2 ≈ 4.4 h, each dev scoring ≈ 40 min → ≈ 6.8 h.
- Compare (paired, 1,000 dev): A1 vs `lora16_7025` (more data), A2 vs A1 (2nd epoch), A2 vs `lora16_7025`.

**GPU 1, experiment B: bigger LoRA (r=64, α=128, dropout 0.05, same targets), from scratch**
1. B1: train on `order[:2000]` (same examples as `lora16_2000`), lr 2e-4, warmup 10. Save `lora64_2000`. Score all 1,000 dev. Compare with `lora16_2000` (0.7379): same data, only the rank differs.
2. B2: continue on `order[2000:7025]`, lr 1.5e-4, warmup 0. Save `lora64_7025`, score, compare with `lora16_7025` (0.7491).
3. B3 (only if time is left): continue on `order[7025:]`, save `lora64_full_ep1`, score, compare with A1.
- r=64 is ~4× more trainable parameters (~120 M); expect ~2 s/example. Adapter ≈ 450 MB (too big for GitHub; keep in the Kaggle output).

### Notebook `notebooks/06_qwen7b.ipynb`: one Kaggle session, GPU T4 ×2, ≈ 10–11 h
**Experiment C: bigger model, `Qwen/Qwen2.5-Omni-7B` thinker, LoRA r=16 on both GPUs**
- fp16 weights ≈ 17–18 GB → split across both T4s: `device_map="auto"`, `max_memory={0: "12GiB", 1: "14GiB"}` (GPU 0 also holds the inputs). Check the layer count from `model.config` (Qwen2.5-7B has 28 LM layers).
- **The `train` loop must move the labels to the logits' device** (`inputs["input_ids"][0, s:].to(out.logits.device)`); otherwise the split model crashes.
- **Step 0, timing test:** 16 training examples, report s/example, peak memory per GPU, and whether the loss is finite. If fp16 gives non-finite loss or OOM → fall back to 4-bit NF4 on one GPU (bf16 compute) and recompute what fits in the budget.
- C1: train on `order[:2000]`, score all 1,000 dev, compare with `lora16_2000` (3B, same data).
- C2: if time is left, continue on more of the order, save, score again.
- Generation is slower on 7B: measure items/s on the first 40 dev questions and keep enough time for scoring (`EVAL_RESERVE_H`).

### Afterwards (≈ 2 h): devtest submission for the winner
Pick the adapter with the best dev F1 **only if** its paired gain over `lora16_7025` is significant (95% range above 0). Generate devtest answers (Task 2), clean, format-check, zip (`submit_task2_arz.zip` containing `prediction.jsonl`), exactly as in notebook 03. Optional: if the winner is a 3B adapter, also Task 1 (audio) the same way.

Remaining hours (≈ 8): combine the winners (e.g. r=64 + 2nd epoch), or a bigger model with more data.

## 6. Rules for every notebook
- First cell: `SMOKE = True` mode (≈ 20–30 min: 16 training examples, 12 dev questions) to test end to end; the real run uses `SMOKE = False`.
- `TIME_BUDGET_HOURS` ≤ 11 (Kaggle stops a session at 12 h). Every worker checks `DEADLINE`; training stops early and **saves the adapter after every stage**; answering is resumable (`answer_all` skips finished ids).
- Install exactly as notebook 02: `transformers==4.57.6`, `peft`, `bitsandbytes`, `qwen-omni-utils`, `bert_score==0.3.12`, `sacrebleu==2.5.1`, `rouge-score`, then `pip uninstall -y torchao` (Kaggle's torchao 0.10 makes peft refuse plain LoRA).
- Official scorer with pinned weights: `score.pin_weights(backbone.HUB_REVISION)`.
- Save per-question F1 for every adapter (`scores/T2_<name>.csv`), a results table (`results_<run>.csv`), loss logs and a loss plot.
- Report every comparison with the paired bootstrap (2,000 resamples, seed 0): change, 95% range, verdict (real gain / real loss / not sure).
- Never train on dev or devtest. Do not use Pearl. Only open-weight models.
- Delete the downloaded data at the end so the Kaggle output keeps only results and adapters. Push files < 90 MB to GitHub under `runs/<run name>/` if a `GITHUB_TOKEN` secret exists.
- Write the outcome into `results/` (a new `results/run5_results.md`, `run6_…`) and update the table in `README.md`.

## 7. What to build first
1. `notebooks/05_more_data_and_bigger_lora.ipynb` (copy notebook 02's structure; change only the jobs in `worker.py` and the comparisons).
2. `notebooks/06_qwen7b.ipynb` after notebook 05 has run.
