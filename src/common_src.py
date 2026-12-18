import os, re, json, time, math
from pathlib import Path
import torch, torch.nn.functional as F
import pandas as pd

ROOT = Path(os.environ.get("MMCQA_ROOT", "/kaggle/working/mmcqa"))
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
MODEL_ID = "Qwen/Qwen2.5-Omni-3B"
MAX_PIXELS = 512 * 28 * 28
TARGET_WORDS = int(os.environ.get("TARGET_WORDS", "20"))
SYSTEM = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of "
          "perceiving auditory and visual inputs, as well as generating text and speech.")
PROMPT_OFFICIAL = "Answer the question about the image in one or two sentences, in Egyptian Arabic. Give only the answer."
PROMPT_NEW = (f"Answer the question about this photo. The photo is from the Arab world (the Middle East or North Africa), "
              f"not necessarily from Egypt. Write the answer in Egyptian Arabic (العامية المصرية), the way a native Egyptian "
              f"speaker would say it, in one or two sentences of about {TARGET_WORDS} words. Be specific: name the exact place, "
              f"landmark, dish, brand, event or object when you can recognise it, and use any visible signs, logos or writing. "
              f"Do not use English and do not write formal Arabic (الفصحى). Give only the answer.")

def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)

def load(quantized=True, dtype=None):
    from transformers import BitsAndBytesConfig, Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration
    if dtype is None:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16   # the starter script's rule
    kw = dict(torch_dtype=dtype, device_map={"": 0}, attn_implementation="sdpa")
    if quantized:
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)
    proc = Qwen2_5OmniProcessor.from_pretrained(MODEL_ID, max_pixels=MAX_PIXELS)
    proc.tokenizer.padding_side = "left"
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(MODEL_ID, **kw)
    model.eval()
    log(f"model loaded | 4-bit={quantized} | dtype={dtype}")
    return model, proc, dtype

def build_msgs(row, instruction, mode="text", question=None, context=None):
    content = []
    if context:
        content.append({"type": "text", "text": context})
    content.append({"type": "image", "image": str(ROOT / row["image"])})
    if mode == "audio":
        content.append({"type": "audio", "audio": str(ROOT / row["audio"])})
    elif mode == "text":
        content.append({"type": "text", "text": question if question is not None else row["question"]})
    content.append({"type": "text", "text": instruction})
    return [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]}, {"role": "user", "content": content}]

def gen_settings(proc, kind):
    tok = proc.tokenizer
    im_end, eot = tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")
    pad = tok.pad_token_id if tok.pad_token_id is not None else eot
    if kind == "base":
        return dict(do_sample=False, max_new_tokens=64)
    return dict(do_sample=False, max_new_tokens=96, eos_token_id=[im_end, eot], pad_token_id=pad,
                no_repeat_ngram_size=4, repetition_penalty=1.05)

@torch.no_grad()
def generate(model, proc, dtype, batch_msgs, gen):
    from qwen_omni_utils import process_mm_info
    texts = proc.apply_chat_template(batch_msgs, add_generation_prompt=True, tokenize=False)
    audios, images, videos = process_mm_info(batch_msgs, use_audio_in_video=False)
    inputs = proc(text=texts, audio=audios, images=images, videos=videos, return_tensors="pt",
                  padding=True, use_audio_in_video=False)
    inputs = inputs.to(DEVICE).to(dtype)
    out = model.generate(**inputs, **gen)
    new = out[:, inputs["input_ids"].shape[1]:]
    res = [t.strip() for t in proc.batch_decode(new, skip_special_tokens=True, clean_up_tokenization_spaces=False)]
    del inputs, out; torch.cuda.empty_cache()
    return res

def answer_all(model, proc, dtype, rows, make_msgs, gen, path, deadline, batch=4):
    "Answer every row; each answer is saved at once; finished rows are skipped. Returns True when complete."
    path = Path(path); done = set()
    if path.exists():
        done = {json.loads(l)["id"] for l in open(path, encoding="utf-8") if l.strip()}
    todo = [r for r in rows if r["id"] not in done]
    t0 = time.time()
    with open(path, "a", encoding="utf-8") as fh:
        for b in range(0, len(todo), batch):
            if time.time() > deadline:
                log(f"time budget reached: {path.name} stopped at {b}/{len(todo)}"); return False
            chunk = todo[b:b + batch]
            try:
                outs = generate(model, proc, dtype, [make_msgs(r) for r in chunk], gen)
            except Exception as e:
                log(f"batch failed ({type(e).__name__}), retrying one by one"); torch.cuda.empty_cache(); outs = []
                for r in chunk:
                    try:
                        outs.append(generate(model, proc, dtype, [make_msgs(r)], gen)[0])
                    except Exception as e2:
                        log(f"  item failed: {type(e2).__name__}"); outs.append("")
            for r, o in zip(chunk, outs):
                fh.write(json.dumps({"id": r["id"], "answer": o}, ensure_ascii=False) + "\n"); fh.flush()
            k = b + len(chunk)
            if k == len(chunk) or k % 40 == 0 or k == len(todo):
                rate = k / (time.time() - t0)
                log(f"{path.name}: {k}/{len(todo)} | {rate:.2f} items/s | eta {(len(todo) - k) / max(rate, 1e-6) / 60:.0f} min")
    return True

def lora_targets(model):
    pat = re.compile(r"(^|\.)model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$")
    return sorted({n for n, _ in model.named_modules() if pat.search(n)})

def train(model, proc, dtype, rows, minutes, deadline, lr=2e-4, grad_acc=8, warmup=10, log_every=50, loss_file=None):
    "Loss on the answer only (it ends with <|im_end|> so the model learns to stop). Stops at the time cap."
    from qwen_omni_utils import process_mm_info
    from transformers import get_linear_schedule_with_warmup
    tok = proc.tokenizer
    prefix = tok("<|im_start|>assistant\n", add_special_tokens=False).input_ids
    im_start = tok.convert_tokens_to_ids("<|im_start|>")
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    sched = get_linear_schedule_with_warmup(opt, warmup, max(1, math.ceil(len(rows) / grad_acc)))
    scaler = torch.amp.GradScaler(DEVICE.type, enabled=(dtype == torch.float16 and DEVICE.type == "cuda"))
    losses, nan_run, t0, seen = [], 0, time.time(), 0
    model.train()
    for k, row in enumerate(rows):
        if (time.time() - t0) / 60 > minutes or time.time() > deadline:
            log(f"training time cap reached after {k} examples"); break
        try:
            msgs = build_msgs(row, PROMPT_NEW)
            prompt = proc.apply_chat_template([msgs], add_generation_prompt=True, tokenize=False)[0]
            full = prompt + str(row["answer"]).strip() + "<|im_end|>"
            _, images, _ = process_mm_info([msgs], use_audio_in_video=False)
            inputs = proc(text=[full], images=images, return_tensors="pt", padding=False)
            ids = inputs["input_ids"][0].tolist()
            s = [i for i, t in enumerate(ids) if t == im_start][-1] + len(prefix)
            inputs = inputs.to(DEVICE).to(dtype)
            with torch.autocast(DEVICE.type, dtype=dtype, enabled=DEVICE.type == "cuda"):
                out = model(**inputs)
            loss = F.cross_entropy(out.logits[0, s - 1:-1].float(), inputs["input_ids"][0, s:]) / grad_acc
            if not torch.isfinite(loss):
                nan_run += 1; opt.zero_grad(set_to_none=True)
                if nan_run >= 20:
                    raise RuntimeError("loss is not finite 20 times in a row (unstable training)")
                continue
            nan_run = 0
            scaler.scale(loss).backward()
            losses.append(loss.item() * grad_acc); seen += 1
        except torch.cuda.OutOfMemoryError:
            log("  out of memory on one example: skipped"); opt.zero_grad(set_to_none=True); torch.cuda.empty_cache(); continue
        if (k + 1) % grad_acc == 0:
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True)
        if (k + 1) % log_every == 0:
            avg = sum(losses[-log_every:]) / max(1, len(losses[-log_every:]))
            log(f"  {k + 1}/{len(rows)} | loss (last {log_every}) {avg:.3f} | {(time.time() - t0) / 60:.1f} min")
        if loss_file and (k + 1) % 25 == 0:
            json.dump(losses, open(loss_file, "w"))
    if loss_file:
        json.dump(losses, open(loss_file, "w"))
    model.eval()
    return seen, losses

def clean(ans):
    a = str(ans or ""); original = a
    a = re.split(r"\s*(?:\\n)?\s*(?:Human|Assistant|User)\s*:", a, maxsplit=1)[0]
    a = a.replace("\\n", "\n").split("\n\n")[0]
    a = re.sub(r"^\s*(?:الإجابة|إجابة|الجواب|Answer)\s*[:：]\s*", "", a)
    parts, seen = [], set()
    for p in re.split(r"(?<=[.!؟?،,])\s+", a):
        k = p.strip(" .،,")
        if k and k not in seen:
            seen.add(k); parts.append(p)
    a = " ".join(parts).strip()
    return a if a else original.strip().split("\n")[0][:300]

def load_clip():
    from transformers import CLIPModel, CLIPImageProcessor
    m = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", torch_dtype=torch.float16 if DEVICE.type == "cuda" else torch.float32).to(DEVICE).eval()
    return m, CLIPImageProcessor.from_pretrained("openai/clip-vit-base-patch32")

if os.environ.get("MMCQA_TEST_HOOK"):          # used only for offline testing of this notebook
    exec(open(os.environ["MMCQA_TEST_HOOK"]).read())