# ============================================================================================
# Decoding tests: paste each CELL below as a new code cell at the END of the Pearl notebook
# (MMCQA_pearl_rag_REAL). They reuse its loaded model, scorer and the same 300 dev questions.
# If Colab disconnected: Runtime -> Run all first (finished Pearl work is skipped), then these.
# Times are for a T4: CELL 2 ~30 min, CELL 3 ~25 min, CELL 4 ~17 min (only if its file exists).
# ============================================================================================


# ===== CELL 1: setup (seconds) ==============================================================
import time
DEC = OUT / "decoding"
for d in ["preds", "submission"]:
    (DEC / d).mkdir(parents=True, exist_ok=True)
IDS300 = [r["id"] for r in RAG_ROWS]
model.set_adapter("default") if hasattr(model, "set_adapter") else None
GREEDY = dict(no_rag)                                   # current answers (greedy) = the baseline here

def mbr_pick(cands):
    "Keep the candidate with the highest mean BERTScore (the official mmBERT scorer) against the other candidates."
    m = len(cands)
    if m == 1:
        return cands[0]
    a, b = [], []
    for i in range(m):
        for j in range(m):
            if i != j:
                a.append(backbone._clean(cands[i]) or "-"); b.append(backbone._clean(cands[j]) or "-")
    _, _, f = backbone.get_scorer().score(a, b, verbose=False, batch_size=backbone.BATCH_SIZE)
    f = np.asarray([float(x) for x in f]).reshape(m, m - 1).mean(1)
    return cands[int(f.argmax())]

def mbr_answers(rows, mode, path, n=6, greedy=None):
    "n sampled answers per question (+ the greedy answer if known), then MBR. Resumable. Returns True when complete."
    path = Path(path); done = read_preds(path) if path.exists() else {}
    samp = dict(GEN, do_sample=True, temperature=0.7, top_p=0.95)
    todo = [r for r in rows if r["id"] not in done]; t0 = time.time()
    with open(path, "a", encoding="utf-8") as fh:
        for k, r in enumerate(todo):
            if time.time() > DEADLINE:
                print("time budget reached; run again to continue"); return False
            msgs = C.build_msgs(r, C.PROMPT_NEW, mode=mode)
            try:
                outs = C.generate(model, proc, dtype, [msgs] * n, samp)
            except Exception as e:
                print("sampling failed:", type(e).__name__); torch.cuda.empty_cache(); outs = []
            cands = [C.clean(o) for o in outs if str(o).strip()]
            if greedy and r["id"] in greedy:
                cands.append(C.clean(greedy[r["id"]]))
            cands = list(dict.fromkeys(cands)) or [""]
            fh.write(json.dumps({"id": r["id"], "answer": mbr_pick(cands), "n_cands": len(cands)}, ensure_ascii=False) + "\n"); fh.flush()
            if (k + 1) % 25 == 0 or k + 1 == len(todo):
                rate = (k + 1) / (time.time() - t0)
                print(f"{path.name}: {k + 1}/{len(todo)} | {rate:.2f} q/s | eta {(len(todo) - k - 1) / max(rate, 1e-6) / 60:.0f} min", flush=True)
    return True
print("ready | greedy answers for the 300:", sum(i in GREEDY for i in IDS300))


# ===== CELL 2: MBR decoding on the 300 dev questions (~30 min) ================================
mbr_answers(RAG_ROWS, "text", DEC / "preds" / "T2_dev_mbr.jsonl", n=6, greedy=GREEDY)


# ===== CELL 3: beam search, 4 beams (~25 min) ===============================================
GEN_BEAM = dict(GEN, num_beams=4)
try:
    test = C.generate(model, proc, dtype, [C.build_msgs(r, C.PROMPT_NEW) for r in RAG_ROWS[:2]], GEN_BEAM)
    BEAM_OK = all(str(t).strip() for t in test)
    print("beam search works:", BEAM_OK, "| example:", test[0][:120])
except Exception as e:
    BEAM_OK = False; torch.cuda.empty_cache(); print("beam search not supported here:", type(e).__name__, str(e)[:200])
if BEAM_OK:
    C.answer_all(model, proc, dtype, RAG_ROWS, lambda r: C.build_msgs(r, C.PROMPT_NEW), GEN_BEAM,
                 DEC / "preds" / "T2_dev_beam4.jsonl", DEADLINE, batch=2)


# ===== CELL 4: checkpoint averaging ("soup") of LoRA-2,000 and LoRA-7,025 (~17 min) =========
# Needs Run 1's adapters/lora16_2000/ (both files) in Drive mmcqa_inputs/adapters/lora16_2000/. Skipped if missing.
A2000 = find("adapters/lora16_2000/adapter_config.json")
if not A2000:
    print("lora16_2000 not found in", INPUT_DIRS, "-> soup skipped (optional)")
else:
    if "a2000" not in model.peft_config:
        model.load_adapter(str(Path(A2000).parent), adapter_name="a2000")
    if "soup" not in model.peft_config:
        model.add_weighted_adapter(adapters=["default", "a2000"], weights=[0.5, 0.5], adapter_name="soup", combination_type="cat")
    model.set_adapter("soup"); model.eval()
    C.answer_all(model, proc, dtype, RAG_ROWS, lambda r: C.build_msgs(r, C.PROMPT_NEW), GEN, DEC / "preds" / "T2_dev_soup.jsonl", DEADLINE)
    model.set_adapter("default")


# ===== CELL 5: which decoding is better? (1 min) ============================================
PD = {"greedy (current submission)": GREEDY}
for name, label in [("mbr", "MBR, 6 samples + greedy"), ("beam4", "beam search, 4 beams"), ("soup", "soup of LoRA-2,000 + LoRA-7,025")]:
    f = DEC / "preds" / f"T2_dev_{name}.jsonl"
    if f.exists():
        p = read_preds(f); got = sum(i in p for i in IDS300)
        if got == len(IDS300): PD[label] = p
        else: print(label, "not finished:", got, "of", len(IDS300))
SD = {k: score_preds(p, IDS300) for k, p in PD.items()}
DECRES = pd.DataFrame({"decoding": list(SD), "F1": [v.mean() for v in SD.values()],
                       "words": [np.mean([len(C.clean(PD[k][i]).split()) for i in IDS300]) for k in SD]})
display(DECRES.round(4)); DECRES.to_csv(DEC / "decoding_results.csv", index=False)
DEC_VERDICT = {}
for k in list(SD)[1:]:
    text, lo, hi = boot(SD["greedy (current submission)"], SD[k]); DEC_VERDICT[k] = lo
    print(f"{k} vs greedy: {text}")
json.dump({k: float(v) for k, v in DEC_VERDICT.items()}, open(DEC / "decoding_verdict.json", "w"), indent=1)


# ===== CELL 6 (only if CELL 5 shows a REAL gain): devtest for both tasks -> 2 new zip files ====
# Time: soup ~1.5 h, beam ~2 h, MBR ~3-4 h for both tasks. The best variant with a real gain is used automatically.
best = max(DEC_VERDICT, key=DEC_VERDICT.get) if DEC_VERDICT else None
if not best or DEC_VERDICT[best] <= 0:
    print("no real gain -> keep your current submission")
else:
    tag = {"MBR": "mbr", "beam": "beam4", "soup": "soup"}[[k for k in ["MBR", "beam", "soup"] if best.startswith(k)][0]]
    print("making devtest answers with:", best)
    if tag == "soup": model.set_adapter("soup")
    old = {t: read_preds(Path(p)) for t, p in [("qa", find("devtest_qa_new.jsonl")), ("sqa", find("devtest_sqa_new.jsonl"))] if p}
    for task, mode in [("qa", "text"), ("sqa", "audio")]:
        raw = DEC / "preds" / f"devtest_{task}_{tag}.jsonl"
        make = lambda r, m=mode: C.build_msgs(r, C.PROMPT_NEW, mode=m)
        if tag == "mbr":
            ok = mbr_answers(DT_ROWS, mode, raw, n=6, greedy=old.get(task))
        else:
            ok = C.answer_all(model, proc, dtype, DT_ROWS, make, GEN_BEAM if tag == "beam4" else GEN, raw, DEADLINE, batch=2 if tag == "beam4" else 4)
        if not ok:
            print(task, "not finished: run this cell again to continue"); continue
        ans = read_preds(raw); out = DEC / "submission" / f"prediction_{task}_arz.jsonl"
        with open(out, "w", encoding="utf-8") as fh:
            for r in DT_ROWS:
                fh.write(json.dumps({"id": r["id"], "answer": C.clean(ans.get(r["id"], "")), "lang": "arz"}, ensure_ascii=False) + "\n")
        chk = subprocess.run([sys.executable, str(REPO / "format_checker" / "check_format.py"), "--pred", str(out), "--lang", "arz"]
                             + ([] if SMOKE else ["--ids", str(ROOT / "rows" / f"{task}_mena_devtest_arz.parquet")]), capture_output=True, text=True)
        print(chk.stdout[-300:], chk.stderr[-200:])
        import zipfile
        z = DEC / "submission" / f"submit_{'task2' if task == 'qa' else 'task1'}_arz_{tag}.zip"
        with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(out, "prediction.jsonl")
        print("READY:", z.name, "(Drive -> mmcqa_pearl/decoding/submission)")
    model.set_adapter("default")
