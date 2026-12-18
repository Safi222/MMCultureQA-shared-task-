# Context for writing my system description paper: MMCultureQA (SemEval-2027 Task 6), Tasks 1 and 2, Egyptian Arabic

I am writing the system description paper for my SemEval-2027 shared-task entry. It also serves as my course report for *Advanced Language and Multimodal Models*. **I entered both Task 1 (Spoken Visual QA) and Task 2 (Textual Visual QA), in the Egyptian Arabic track (arz).** The paper covers both tasks, as the organisers recommend. Task 2 is where most experiments were run; Task 1 uses the same fine-tuned model with the spoken question as input. Below are the organisers' paper rules and every fact and number from my experiments.

**Instructions for Claude:**
- Use only the numbers in this file and do not invent results.
- If the paper needs something that is not here, say so and leave a clearly marked placeholder such as `[TODO: …]`.
- Write in the ACL style: concise, past tense for experiments, every claim backed by a number from this file.

---

## PART A: The organisers' rules for the paper
Source: https://mmcultureqa-semeval27.github.io/submission/

- **Length:** up to **4 pages of main content**, plus unlimited pages for references and appendices.
- **Format:** the ACL style template (https://github.com/acl-org/acl-style-files) and the SemEval-2027 instructions.
- **Review:** single-blind. Include all authors' names and affiliations; nothing is anonymised.
- **Where:** OpenReview (https://openreview.net/group?id=aclweb.org/ACL/2027/Workshop/SemEval_Task-6). Accepted papers appear in the SemEval-2027 proceedings in the ACL Anthology.
- **Dates:**
  - Test-set evaluation runs from 10 to 31 January 2027.
  - Paper deadline: February 2027, exact date to be announced.
  - Notification: March 2027.
  - Camera-ready: April 2027.
  - Workshop: summer 2027 at ACL 2027 in Kyoto.
- **Team name:** a short, fictional, one-word name, not an author's name. Use the same name in registration, on the leaderboard and in the paper. `[TODO: my team name]`
- **Title format:** `<Team Name> at SemEval-2027 Task 6: <Your Contribution>`. Example: "Atlas at SemEval-2027 Task 6: Culturally Grounded Visual Question Answering".
  - Ideas that fit this work: "*<Team> at SemEval-2027 Task 6: One Fine-Tuned Omni-Modal Model for Written and Spoken Egyptian Arabic Visual QA*", or "*…: Data, Passes and Scale Beat Prompting and Retrieval for Egyptian Arabic Visual QA*".
- **Recommended outline:**
  1. Abstract and introduction: the approach, the findings, and which tasks and languages were entered.
  2. Data and resources: training data, preprocessing, external resources.
  3. System: model choices, components, differences between the submitted runs.
  4. Experiments: model versions, prompts, training settings, evaluation details.
  5. Results and analysis: official scores, **clearly separating later experiments from the official ones**, ablations and errors.
  6. Conclusion: limitations and lessons learned.
- **Must also include:**
  - A disclosure of any closed-model use. **Mine: none** (see Part B §2).
  - Enough detail to reproduce the work. Public code is strongly encouraged.
- **Checklist before upload:** page count, author information, title, required citations, resource disclosures, PDF rendering.
- **Required citations:**
  1. The MMCultureQA task overview paper: to be announced, `[TODO: add when released]`.
  2. The SemEval shared-task dataset paper: to be announced, `[TODO]`.
  3. **OASIS (mandatory):**
     ```bibtex
     @article{alam2025everydaymmqa,
       title   = "{OASIS}: A Multilingual and Multimodal Dataset for Culturally Grounded Spoken Visual {QA}",
       author  = {Alam, Firoj and Shahroor, Ali Ezzat and Hasan, Md. Arid and Ali, Zien Sheikh and Bhatti, Hunzalah Hassan and Kmainasi, Mohamed Bayan and Chowdhury, Shammur Absar and Mousi, Basel and Dalvi, Fahim and Durrani, Nadir and Milic-Frayling, Natasa},
       journal = {arXiv preprint arXiv:2510.06371},
       year    = {2025} }
     ```
  4. Optional, cite "when relevant". This one fits the error analysis, where the model names wrong but plausible entities:
     ```bibtex
     @inproceedings{mousi-etal-2026-correct,
       title     = {Once Correct, Still Wrong: Counterfactual Hallucination in Multilingual Vision-Language Models},
       author    = {Mousi, Basel and Dalvi, Fahim and Chowdhury, Shammur Absar and Alam, Firoj and Durrani, Nadir},
       booktitle = {Findings of the Association for Computational Linguistics: ACL 2026},
       year      = {2026}, pages = {4763--4788},
       url       = {https://aclanthology.org/2026.findings-acl.234/} }
     ```
- **Participation rules that the paper should confirm I followed:**
  - Only open-weight models at inference.
  - Closed models allowed only for feature extraction or augmentation before inference.
  - Public external data allowed.
  - No leakage of evaluation data.
  - Inference strategies such as MBR are allowed.

---

## PART B: My system and experiments (Tasks 1 and 2, arz)

### 1. The task and the metric
- **Input:** a photo from the Arab world (Middle East and North Africa) and a question in Egyptian Arabic: *written* in Task 2 (Textual Visual QA), *spoken* (an audio recording) in Task 1 (Spoken Visual QA).
- **Output:** a free-text answer of one or two sentences in Egyptian Arabic.
- **Data:** `QCRI/MMCQA-SemEval27`, MENA region, arz track, downloaded with the official `mmcultureqa` scripts. Each row has `id, image, question, answer`.
  - Train: 10,000 rows. Dev: 1,000, with public answers. Devtest: 1,000, answers hidden, used for the leaderboard.
  - Dev and devtest share no ids. No dev photo also appears in train.
  - Task 1 uses the same dev and devtest items (same ids and photos), with the question as an audio file (`sqa` rows: `id, image, audio, answer`; 1,000 dev and 1,000 devtest recordings). The training split has no audio, so all training used written questions.
- **Metric:** the official BERTScore-F1 (mmBERT-base, layer 17, pinned weights; higher is better), computed with the official scorer. BLEU and ROUGE-L are also reported.
- **What the dev answers look like:**
  - Gold answers have a median of 20 words.
  - Most questions are "what" questions: 833 of 1,000 contain إيه.
  - Using country keywords in the question or gold answer: 68% of dev items name no place, 22% are about the Gulf, Levant or Iraq, and 10% about Africa. The most-named countries are Saudi Arabia (35), Egypt (30), Qatar (25), the UAE (24) and Morocco (23).
  - About half the questions are not about Egypt at all, yet the answers must be written in Egyptian Arabic.

### 2. Resources used (disclosure)
- **Models, all open-weight:**
  - Qwen2.5-Omni-3B and Qwen2.5-Omni-7B, the "thinker" (text-output) part only.
  - mmBERT-base, inside the official scorer.
  - CLIP ViT-B/32, used only in the retrieval ablations.
  - Whisper large-v3-turbo, used only in a Task 1 ablation (a speech-to-text cascade). It is not part of the submitted Task 1 system. Its word error rate on the Task 1 dev questions was 23.8%.
- **Closed models: none,** at any stage: no data augmentation, no feature extraction, no inference.
- **External data:** Pearl (`UBC-NLP/PEARL`, CC BY-NC-ND 4.0).
  - Used only as a retrieval source at answer time, in a *negative ablation*. It is **not part of any submitted system** and was never trained on.
  - It has 0 exact and 0 near-duplicate (CLIP ≥ 0.95) photos shared with dev or devtest.
- **Training data:** only the official arz train split. Nothing was trained on dev or devtest. Dev was used only for model selection and ablations.
- **Compute:** free cloud GPUs only (Kaggle 2× NVIDIA T4 16 GB; Google Colab 1× T4).

### 3. The system (final, best: "7B-LoRA-2pass")
- **Backbone:** the Qwen2.5-Omni-7B thinker, fp16. The vision encoder is frozen. The model is split over 2× T4 with `device_map="auto"` and at most 12 GiB on GPU 0 and 14 GiB on GPU 1. Peak memory was 9.8 / 8.9 GB.
- **Image input:** at most 512·28·28 pixels (`max_pixels` of the Qwen processor).
- **LoRA:**
  - r = 16, α = 32, dropout 0.05.
  - Targets the q, k, v, o, gate, up and down projections of all 28 language-model layers: 196 LoRA modules, 40.4 M trainable parameters.
  - On the 3B model, the same setup gives 36 layers and 29.9 M parameters.
- **Prompt** (system prompt: the default Qwen-Omni one). The image, then the question, then this instruction, used *identically in training and inference*:
  > "Answer the question about this photo. The photo is from the Arab world (the Middle East or North Africa), not necessarily from Egypt. Write the answer in Egyptian Arabic (العامية المصرية), the way a native Egyptian speaker would say it, in one or two sentences of about 20 words. Be specific: name the exact place, landmark, dish, brand, event or object when you can recognise it, and use any visible signs, logos or writing. Do not use English and do not write formal Arabic (الفصحى). Give only the answer."
- **Training objective:** cross-entropy on the **answer tokens only**. The prompt is masked out, and the answer ends with `<|im_end|>` so the model learns to stop.
- **Optimisation:**
  - AdamW with weight decay 0 and linear learning-rate decay.
  - 1 example per step, gradient accumulation 8 (effective batch 8), gradient clipping 1.0.
  - fp16 autocast with a gradient scaler, LoRA weights in fp32, gradient checkpointing.
  - Seed 2027.
- **Training data selection:**
  - Answers of 8–50 words, duplicate questions removed, photo present → about **8,875 examples**.
  - Fixed order: the first 1,500 are country-balanced (LIMA-style: 35% of them name a country, round-robin over countries), then the rest, shuffled with seed 2027.
  - The same order is reused in every run, so comparisons are fair.
- **Training schedule of the final 7B adapter** (curriculum in 3 stages, each continuing the previous adapter):

  | Stage | Examples | lr | Warm-up | Minutes | s / example | Loss (last 50) |
  |---|---|---|---|---|---|---|
  | C1 | order[0:2000] | 2e-4 | 10 | 112 | 3.37 | 1.43 |
  | C2 | order[2000:8875] | 1.5e-4 | 0 | 384 | 3.35 | 1.10 |
  | D1 (2nd pass) | all 8,875, reshuffled (seed 2028) | 1e-4 | 10 | 480 | 3.24 | 0.94 |

  In total the model saw 17,750 examples in about 16.3 h of training on 2× T4.
- **Decoding:**
  - Greedy, at most 96 new tokens.
  - Stop at `<|im_end|>` or `<|endoftext|>`.
  - `no_repeat_ngram_size=4`, `repetition_penalty=1.05`.
  - Batch size 4 with left padding.
  - The 7B model answers about 0.37 questions per second, so 1,000 questions take about 45 min.
- **Post-processing (`clean`):**
  - Cut any invented "Human:/Assistant:/User:" turn and keep only the first paragraph.
  - Remove an "Answer:"/"الإجابة:" prefix.
  - Remove repeated sentences.
- **Software:** transformers 4.57.6, peft, qwen-omni-utils, bert_score 0.3.12, sacrebleu 2.5.1. torchao was uninstalled because Kaggle's old version breaks plain LoRA in peft.
- **Task 1 (spoken questions):**
  - The same fine-tuned model answers both tasks. For Task 1 the audio recording goes straight into the Qwen2.5-Omni thinker in place of the written question; the audio encoder is frozen. There is no transcription step.
  - The model was never trained on audio, only on written questions.
  - The submitted Task 1 system is the 3B model of Submission 1 (LoRA, 7,025 examples). The 7B model was not run on spoken questions.
- **Reproducibility:**
  - A full repeat of the 3B final run on another platform (Kaggle instead of Colab) gave identical scores.
  - Reloading the final 7B adapter and answering 40 dev questions again gave 40 of 40 identical answers.
  - Code and executed notebooks are in my repository. `[TODO: public repo URL]`

### 4. Submitted runs (official, devtest leaderboard)
| Run | System | Dev F1 (1,000) | Devtest F1 (leaderboard) |
|---|---|---|---|
| **Task 2 (written)** | | | |
| Submission 1 | Qwen2.5-Omni-**3B** + LoRA r=16, 7,025 examples, 1 pass | 0.7491 | **0.7460** (rank 17). P 0.7530, R 0.7409, BLEU 14.08, ROUGE-L 0.2471 |
| Submission 2 (file ready, `predictions/submit_task2_arz_7b.zip`) | Qwen2.5-Omni-**7B** + LoRA r=16, 8,875 examples × 2 passes | **0.7652** | `[TODO: score once uploaded]` |
| **Task 1 (spoken)** | | | |
| Submission (`submit_task1_arz.zip`, format check OK) | Qwen2.5-Omni-**3B** + LoRA r=16, 7,025 written examples; audio in | **0.7439** (BLEU 13.75, ROUGE-L 0.2441, 18.8 words) | `[TODO: Task 1 devtest score from the leaderboard]` |

- Organisers' baseline on devtest: 0.663. Top teams on the devtest leaderboard: about 0.78–0.81.
- Dev (0.7491) and devtest (0.7460) agree for Submission 1, so model selection on dev did not overfit.
- The final *test* evaluation happens from 10 to 31 January 2027 with the selected system. `[TODO: official test score]`

### 5. Main results: how each change helped (dev, official scorer)

**Task 2 (written questions)**
These are the "development ladder" results, in the order the experiments were run. Use them for the main results table.

| System | Dev questions | F1 | BLEU | ROUGE-L | Words |
|---|---|---|---|---|---|
| Copy the question as the answer (floor) | 1,000 | 0.6594 | 4.43 | 0.163 | 11.7 |
| Organisers' baseline (3B, 4-bit, official prompt, no tuning) | 300 | 0.6618 | 5.42 | 0.116 | 28.2 |
| + clean-up of the output | 300 | 0.6931 | 5.63 | 0.151 | 15.7 |
| QLoRA 4-bit, 550 examples | 300 | 0.7247 | 8.67 | 0.197 | 16.1 |
| QLoRA 4-bit, 2,000 examples | 1,000 | 0.7363 | 11.24 | 0.222 | 18.4 |
| LoRA 16-bit, 2,000 examples | 1,000 | 0.7379 | 11.56 | 0.228 | 18.3 |
| LoRA 16-bit, 7,025 examples (**Submission 1**) | 1,000 | 0.7491 | 14.16 | 0.253 | 18.9 |
| 3B LoRA, 8,875 examples, 1 pass | 1,000 | 0.7541 | 14.94 | 0.266 | 18.7 |
| 3B LoRA r=64, 8,875 examples, 1 pass | 1,000 | 0.7563 | 15.41 | 0.268 | 19.1 |
| 3B LoRA, 8,875 × 2 passes | 1,000 | 0.7588 | 16.44 | 0.277 | 18.9 |
| 7B LoRA, 2,000 examples | 1,000 | 0.7468 | 13.10 | 0.241 | 18.4 |
| 7B LoRA, 8,875 examples, 1 pass | 1,000 | 0.7598 | 15.71 | 0.274 | 18.7 |
| **7B LoRA, 8,875 × 2 passes (Submission 2)** | 1,000 | **0.7652** | **17.29** | **0.289** | 18.9 |
| Consensus of the 3 best systems (post-hoc) | 1,000 | 0.7675 | — | — | — |

**Task 1 (spoken questions)**

| System | Dev questions | F1 | BLEU | ROUGE-L | Words |
|---|---|---|---|---|---|
| Organisers' baseline (3B, 4-bit, audio in, no tuning) | 300 | 0.6255 | 3.18 | 0.082 | 31.3 |
| + clean-up of the output | 300 | 0.6682 | 2.98 | 0.120 | 13.2 |
| + stop rules and repetition block | 300 | 0.6725 | 3.24 | 0.123 | 14.0 |
| + detailed "be specific" prompt | 300 | 0.6428 | 2.18 | 0.093 | 14.1 |
| Whisper → text cascade (no tuning) | 300 | 0.6584 | 3.07 | 0.104 | 16.4 |
| Whisper → fine-tuned QLoRA model | 300 | 0.7071 | 6.46 | 0.168 | 16.5 |
| QLoRA 4-bit, 550 examples, audio straight in | 300 | 0.7142 | 7.17 | 0.185 | 15.7 |
| **LoRA 16-bit, 7,025 examples, audio straight in (submitted)** | 1,000 | **0.7439** | 13.75 | 0.244 | 18.8 |

On the same 300 questions the submitted Task 1 system scores 0.7445, against 0.6255 for the baseline.

Overall, from the baseline to the best single system: about **+0.10 F1** on Task 2 (0.662 → 0.765) and **+0.12** on Task 1 (0.626 → 0.744). Fine-tuning gave the largest single jump. After that, every gain came from **more data, more passes and a bigger model**.

### 6. Ablations with significance tests
All tests are paired bootstraps over the same questions: 2,000 resamples, seed 0, 95% range. "n.s." means the range crosses 0.

**Task 2 (written), what helped:**

| Change | n | ΔF1 | 95% range |
|---|---|---|---|
| Output clean-up (baseline model) | 300 | +0.031 | +0.028 to +0.035 |
| Fine-tuning (QLoRA, 550 examples) vs the best prompted system (new prompt + 3 examples) | 300 | +0.053 | +0.047 to +0.060 |
| More data: 550 → 2,000 | 300 | +0.013 | +0.008 to +0.018 |
| More data: 2,000 → 7,025 | 1,000 | +0.011 | +0.009 to +0.014 |
| More data: 7,025 → 8,875 | 1,000 | +0.005 | +0.003 to +0.008 |
| 2nd pass over the data (3B) | 1,000 | +0.005 | +0.002 to +0.007 |
| 2nd pass over the data (7B) | 1,000 | +0.005 | +0.003 to +0.008 |
| 7B vs 3B, same 2,000 examples | 1,000 | +0.009 | +0.006 to +0.011 |
| 7B vs 3B, same 8,875 examples, 1 pass | 1,000 | +0.006 | +0.003 to +0.008 |
| 7B vs 3B, both 2 passes | 1,000 | +0.006 | +0.004 to +0.009 |
| LoRA rank 64 vs 16, 7,025 examples | 1,000 | +0.006 | +0.003 to +0.008 |
| LoRA rank 64 vs 16, 8,875 examples | 1,000 | +0.002 | +0.000 to +0.004 |
| The photo: with vs without the image (fine-tuned 3B) | 300 | +0.034 | +0.028 to +0.040 |
| **Submission 2 vs Submission 1** | 1,000 | **+0.016** | +0.013 to +0.019 |
| Submission 1 vs organisers' baseline | 300 | +0.084 | +0.078 to +0.092 |

**Task 2 (written), what did not help:**

| Change | n | ΔF1 | 95% range |
|---|---|---|---|
| 16-bit LoRA vs 4-bit QLoRA (same 2,000 examples) | 1,000 | +0.002 | −0.001 to +0.004 (n.s.). 16-bit was ~5× faster to train on a T4 |
| LoRA rank 64 vs 16, 2,000 examples | 1,000 | +0.001 | −0.001 to +0.004 (n.s.) |
| 7B with 1 pass vs 3B with 2 passes | 1,000 | +0.001 | −0.002 to +0.004 (n.s.) |
| Stop rules + repetition block, prompted baseline only | 300 | −0.005 | −0.008 to −0.001 |
| Detailed "be specific" prompt, zero-shot (before fine-tuning) | 300 | −0.020 | −0.026 to −0.014 |
| + 3 similar training Q&A pairs in the prompt (zero-shot) | 300 | +0.003 | −0.003 to +0.010 (n.s.) |
| + similar training examples after fine-tuning | 300 | −0.008 | −0.013 to −0.003 |
| Retrieval: 2 nearest training photos (CLIP) with their Q&A | 300 | −0.013 | −0.018 to −0.008 |
| Retrieval from Pearl, always 2 neighbours | 300 | −0.008 | −0.013 to −0.004 |
| Retrieval from Pearl, only neighbours with CLIP ≥ 0.85 (used for 23 of 300) | 300 | −0.002 | −0.004 to −0.001 |
| Beam search (4 beams) | 300 | −0.037 | −0.043 to −0.031 |
| MBR decoding (6 samples + greedy, the scorer as utility) | 300 | +0.002 | −0.000 to +0.005 (n.s.), 6× slower |
| Consensus of all 6 systems vs best single system | 1,000 | +0.001 | −0.001 to +0.004 (n.s.) |

**Task 1 (spoken):**

| Change | n | ΔF1 | 95% range |
|---|---|---|---|
| Submitted system vs organisers' baseline | 300 | +0.119 | +0.112 to +0.126 |
| Fine-tuned model with audio in (QLoRA-550) vs Whisper cascade | 300 | +0.056 | +0.049 to +0.062 |
| Output clean-up (baseline) | 300 | +0.043 | +0.039 to +0.046 |
| Submitted system vs QLoRA-550 (more data, 16-bit) | 300 | +0.030 | +0.025 to +0.036 |
| Whisper cascade vs prompted audio model | 300 | +0.016 | +0.009 to +0.022 |
| Stop rules + repetition block (baseline) | 300 | +0.004 | +0.002 to +0.007 |
| Whisper → fine-tuned model vs audio straight in | 300 | −0.007 | −0.013 to −0.001 |
| Detailed "be specific" prompt, zero-shot (audio) | 300 | −0.030 | −0.036 to −0.023 |

So, after fine-tuning, feeding the audio straight into the model beats transcribing it with Whisper first.

**Consensus (post-hoc, not submitted):**
- Method: for each question, keep the answer, among those of several fine-tuned systems, with the highest average BERTScore to the other systems' answers. No reference answers are used to choose.
- With the 3 best systems: 0.7675, +0.002 over the best single system (+0.001 to +0.004, significant but small). Picks: 46% from 7B-2pass, 38% from 7B-1pass, 15% from 3B-2pass.
- Oracle (always picking the best of 6 answers, which needs the references): 0.795. So the systems often disagree in useful ways.

**Why the prompted baseline needed clean-up:**
- 92% of the raw baseline answers contained an invented "Human:" follow-up turn, and 31% had repetition loops.
- Raw answers averaged 28 words, against 21 for the gold answers.
- Clean-up alone fixed most of this, which explains the +0.031.
- After fine-tuning, invented turns and loops dropped to 0%. The share of answers judged as Egyptian dialect rose from 52–63% to 66%, against 77% for the gold answers; formal Arabic (MSA) fell from 28% to 1%.

### 7. Written vs spoken questions (Task 1 vs Task 2)
- **Fine-tuning on written questions closed the gap to spoken ones**, even though no audio was used in training. On the same 300 dev questions:

  | System | Task 2 (written) | Task 1 (spoken) | Gap |
  |---|---|---|---|
  | Organisers' baseline | 0.6618 | 0.6255 | 0.036 |
  | QLoRA, 550 examples | 0.7247 | 0.7142 | 0.011 |
  | LoRA, 7,025 examples (submitted) | 0.7462 | 0.7445 | 0.002 |

  On all 1,000 dev questions the gap is +0.005 (+0.002 to +0.008): small but real.
- **By region (submitted 3B, Task 2 / Task 1):** Gulf/Levant/Iraq (n=219) 0.766 / 0.760; Africa (n=96) 0.761 / 0.760; no place named (n=683) 0.742 / 0.737; mixed (n=2) 0.684 / 0.720.
- **Answer form, baseline vs fine-tuned (Task 1, 300 questions):**
  - Raw baseline answers: 96% had English, 95% an invented "Human:" turn, 31% repetition loops; 38% judged Egyptian dialect, 33% formal Arabic (MSA); 31 words on average.
  - Fine-tuned (QLoRA-550, audio in): 4% English, no invented turns or loops, 72% Egyptian dialect, 1% MSA, 16 words.
- **The detailed prompt hurt spoken questions most** (−0.030 vs −0.020 for written): the share of Egyptian answers fell to 19%, and some answers switched to another dialect (Moroccan) or contained stray non-Arabic characters.
- **Whisper cascade:** Whisper made errors in about a quarter of the words (WER 23.8%). It helped the untuned model (+0.016) but hurt the fine-tuned one (−0.007), so the model handles the speech better itself.

### 8. Error analysis of the best Task 2 system (7B-2pass, dev, 1,000 questions)
- **Distribution of F1 per question:** median 0.760. 5th percentile 0.679, 95th percentile 0.862.
- **7B vs 3B (both 2 passes):** the 7B model is better on 55% of the questions. The gain is broad rather than concentrated in a few questions.
- **By question type:**

  | Type | n | F1 7B | F1 3B |
  |---|---|---|---|
  | what (إيه) | 833 | 0.761 | 0.755 |
  | how (إزاي) | 50 | 0.764 | 0.755 |
  | name (اسم) | 37 | **0.827** | 0.823 |
  | where / which city or country | 31 | **0.809** | 0.798 |
  | statement without a question | 18 | 0.747 | 0.737 |
  | why (ليه) | 17 | 0.750 | 0.764 (the only type where the 3B model is ahead) |

  Questions with short, factual answers (naming a place or entity) score highest. Open "what does this mean / why" questions score lowest.
- **By region named:**

  | Region | n | F1 7B |
  |---|---|---|
  | Gulf/Levant/Iraq | 219 | 0.781 |
  | Africa | 96 | 0.780 |
  | No place named | 683 | 0.758 |

  The 7B model's gain over the 3B model is largest where no place is named (+0.008).
- **Answer length:**
  - Shorter gold answers get higher F1: ≤12 words 0.797, 13–20 words 0.766, 21–30 words 0.756, >30 words 0.757.
  - The model's answers are a little shorter than the gold answers: median 18 vs 20 words.
  - The bigger the length difference from the gold answer, the lower the F1 (r = −0.21).
- **Country grounding:** 286 gold answers name exactly one country. Of these, the model's answer names the same country in 217 (76%), a different country only in 5 (2%), and no country in 64 (22%). Wrong countries are rare; the main gap is being too generic.
- **Script:** 2.5% of the answers contain Latin letters, usually copied signs or brand names.
- **Typical failures (the worst dev items, F1 ≈ 0.61–0.63):**
  1. *Generic instead of specific:* the gold answer says the flag is Iraq's and describes it, but the model says "the flag represents national identity…".
  2. *Reading signs in other scripts:* a Kurdish banner ("Roja Yekem Li Dibistanê", first day of school) was read but misinterpreted as a New Year 2025 celebration.
  3. *Events and protests:* the model guesses a generic celebration or protest when the gold answer describes a specific political message (for example, rejecting foreign intervention in Libya).
  4. *A metric artefact:* the model correctly says "Kingdom Tower" but adds extra (partly invented) detail, while the gold answer is a short sentence. BERTScore penalises the extra length, giving 0.61 for a correct answer.
- **Best cases (F1 ≈ 0.98):** recognising a well-known landmark or flag pair (Doha skyline; the Khufu and Khafre pyramids at Giza; the Libyan and Turkish flags), with almost the same wording as the gold answer.

### 9. Compute and efficiency
- All runs used free T4 GPUs. About 17 GPU hours led to Submission 1, about 26 more covered the later 3B and 7B runs, and generating Submission 2's devtest answers took 0.9 h.
- **Speed on a T4:**
  - 3B 16-bit LoRA: 1.86 s per training example, 0.41 answers per second.
  - 3B 4-bit QLoRA: 8–9 s per example, 0.17 answers per second. The T4 has no native bf16, and 4-bit dequantisation is slow.
  - 7B fp16 split over 2 GPUs: 3.3 s per example, 0.37 answers per second.
- Training loss (average of the last 50 examples): 3B 1.22 after 1 pass and 1.00 after 2; 7B 1.10 after 1 pass and 0.94 after 2.

### 10. Limitations and lessons learned
- **Lessons:**
  - On this task, *training* signal mattered far more than *prompting* or *retrieval*. The detailed prompt and few-shot examples hurt or did nothing without fine-tuning, and every form of retrieval-augmented prompting hurt the fine-tuned model.
  - Quality kept rising with data, passes and model size, and had not saturated, so there is headroom with more compute.
- **Limitations:**
  - Selection and ablations used the dev set. Some ablations used only the first 300 dev questions.
  - The metric rewards length and wording similarity. A correct but longer answer can score below a vaguer one with the right length (see §8).
  - Specific events, flags and signs in non-Arabic scripts remain weak.
  - Only free T4 GPUs were available, so 7B was the largest model tried and only 2 passes were run.
  - Task 1 used the 3B model only; the better 7B model was not run on spoken questions. The model was never trained on audio, and the Task 1 ablations used 300 dev questions.
- **Future work:**
  - Retrieval-augmented *training*, so the model learns when to trust the context.
  - Distillation from a stronger open Arabic VLM.
  - More passes or a larger model.
  - Length-aware decoding.
  - Run the 7B model on Task 1, and fine-tune on spoken questions (for example, synthesised speech of the training questions).

### 11. Other references used in the work
Radford et al. 2023 (Whisper) · Hu et al. 2022 (LoRA) · Dettmers et al. 2023 (QLoRA) · Zhou et al. 2023 (LIMA, a small curated first data set) · Xu et al. 2025 (Qwen2.5-Omni technical report) · Radford et al. 2021 (CLIP) · Freitag et al. 2022 (MBR decoding) · Zhang et al. 2020 (BERTScore) · Liu et al. 2022 (choosing in-context examples) · Efron & Tibshirani 1993 / Koehn 2004 (bootstrap significance tests) · the Pearl benchmark (UBC-NLP).

### 12. Figures (vector PDFs for the paper, in `figures/pdf/`; rebuild with `python src/make_paper_figures.py <dev_arz.parquet>`)
- `f1_ladder_task2.pdf`, `f1_ladder_task1.pdf`: dev F1 at each step, per task. Main results figures.
- `written_vs_spoken.pdf`: (a) the written–spoken gap shrinking with fine-tuning; (b) both tasks by region.
- `f1_vs_examples.pdf`: Task 2 dev F1 against training examples seen, for 3B r=16, 3B r=64 and 7B (one column wide).
- `ablations_task2.pdf`, `ablations_task1.pdf`: every paired test as a forest plot (appendix, or the key rows in the main text).
- `error_analysis.pdf`: Task 2 F1 by question type and by gold answer length, 3B vs 7B.
- `loss_7b_vs_3b.pdf`, `run5_loss.pdf`, `run6_loss.pdf`, `run7_loss.pdf`: training loss curves (appendix).
- `architecture.pdf`: the system diagram (a raster image inside a PDF). It shows both the text and the audio input, for the 3B model (36 layers, 252 adapters, 29.9 M parameters); the 7B has 28 layers, 196 adapters and 40.4 M.

### 13. Suggested 4-page layout
- **Main text:**
  1. Introduction: both tasks, the language, main results. Task 2: 0.746 on devtest (rank 17), 0.765 dev for the 7B system. Task 1: 0.744 dev with the same model, trained only on written questions.
  2. Data and resources: §1–2.
  3. System: §3, with a compact hyperparameter table.
  4. Experiments and results: the two ladder tables or figures (§5) and one ablation table combining the key rows of §6 for both tasks, with official scores separated from later experiments.
  5. Analysis: written vs spoken (§7, with `written_vs_spoken.pdf`), then the Task 2 error analysis (§8) with 2–3 examples.
  6. Conclusion and limitations: §10.
- **Appendix (unlimited):** full ablation tables, prompt text, training schedule, loss curves, error examples in Arabic with English glosses, and compute details.
