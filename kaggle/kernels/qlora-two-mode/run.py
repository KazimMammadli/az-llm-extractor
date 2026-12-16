"""Kaggle GPU kernel: QLoRA fine-tune of Qwen2.5-3B-Instruct with two annotation modes, evaluation, Q4_K_M GGUF.

Reads the source dataset built by `python kaggle/build_qlora_dataset.py <out> --variant two-mode`.

The training corpus (data/qlora/train_mixed.jsonl) mixes two prompt modes, stored per row and put in the user prompt:
GOLD (gold-style annotation) and WIKIANN (WikiANN-style annotation).
"""
import gc
import inspect
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# Must be set before torch is imported, otherwise the allocator ignores it.
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
IS_KAGGLE = bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE"))
WORK = Path("/kaggle/working") if IS_KAGGLE else Path("/content/out_qlora")
TMP_WORK = Path("/tmp/qlora")
WORK.mkdir(parents=True, exist_ok=True)
TMP_WORK.mkdir(parents=True, exist_ok=True)
OUT = WORK

subprocess.run(
    [
        sys.executable, "-m", "pip", "install", "-q",
        "bitsandbytes>=0.45.0", "peft>=0.14.0", "trl>=0.14.0",
        "accelerate>=1.3.0", "transformers>=4.49.0", "gguf", "seqeval",
    ],
    check=True,
)

if IS_KAGGLE:
    hits = sorted(Path("/kaggle/input").glob("**/data/qlora/train_mixed.jsonl"))
    assert hits, "az-llm-qlora-two-mode-src dataset not found (no data/qlora/train_mixed.jsonl under /kaggle/input)"
    DS = hits[0].parent.parent.parent
else:
    DS = Path("/content/work_qlora")
    assert (DS / "data" / "qlora" / "train_mixed.jsonl").is_file(), f"Missing {DS}/data/qlora/train_mixed.jsonl"

shutil.copytree(DS / "src", WORK / "src", dirs_exist_ok=True)
sys.path.insert(0, str(WORK))
os.chdir(str(WORK))

import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
    set_seed,
)

from src.extract import SYSTEM_PROMPT, parse_and_align
from src.metrics import bootstrap_f1_ci, evaluate_bio
from src.negatives import fp_metrics, load_negatives
from src.prompting import bio_to_entities

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
SEED = 42
set_seed(SEED)


def load_jsonl_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_jsonl_sents(path: Path) -> list[tuple[list[str], list[str]]]:
    return [(list(r["tokens"]), list(r["tags"])) for r in load_jsonl_rows(path)]


def load_conll(path: Path) -> list[tuple[list[str], list[str]]]:
    sents, toks, tags = [], [], []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            if toks:
                sents.append((toks, tags))
                toks, tags = [], []
            continue
        parts = line.split()
        if len(parts) >= 2:
            toks.append(parts[0])
            tags.append(parts[-1])
    if toks:
        sents.append((toks, tags))
    return sents


def format_user_prompt(mode: str, tokens: list[str]) -> str:
    return f"[MODE: {mode}] " + " ".join(tokens)


class MixedModeSftDataset(Dataset):
    def __init__(self, rows: list[dict], tok, max_len: int = 512):
        self.items = []
        for r in rows:
            mode, tokens, tags = r["mode"], r["tokens"], r["tags"]
            user_txt = format_user_prompt(mode, tokens)
            asst_txt = json.dumps({"entities": bio_to_entities(tokens, tags)}, ensure_ascii=False)
            prompt_msgs = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_txt},
            ]
            full_msgs = prompt_msgs + [{"role": "assistant", "content": asst_txt}]
            prompt_ids = tok.apply_chat_template(prompt_msgs, tokenize=True, add_generation_prompt=True)
            full_ids = tok.apply_chat_template(full_msgs, tokenize=True, add_generation_prompt=False)
            prompt_ids = list(prompt_ids.input_ids if hasattr(prompt_ids, "input_ids") else prompt_ids)
            full_ids = list(full_ids.input_ids if hasattr(full_ids, "input_ids") else full_ids)
            if len(full_ids) > max_len:
                full_ids = full_ids[:max_len]
            n_p = min(len(prompt_ids), len(full_ids))
            labels = [-100] * n_p + full_ids[n_p:]
            if any(x != -100 for x in labels):
                self.items.append({"input_ids": full_ids, "labels": labels})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def collate_sft(batch: list[dict], pad_id: int) -> dict:
    max_l = max(len(x["input_ids"]) for x in batch)
    bsz = len(batch)
    ids = torch.full((bsz, max_l), pad_id, dtype=torch.long)
    att = torch.zeros((bsz, max_l), dtype=torch.long)
    labs = torch.full((bsz, max_l), -100, dtype=torch.long)
    for i, item in enumerate(batch):
        n = len(item["input_ids"])
        ids[i, :n] = torch.tensor(item["input_ids"], dtype=torch.long)
        att[i, :n] = 1
        labs[i, :n] = torch.tensor(item["labels"], dtype=torch.long)
    return {"input_ids": ids, "attention_mask": att, "labels": labs}


# 1. Load datasets
data_dir = DS / "data"
train_rows = load_jsonl_rows(data_dir / "qlora" / "train_mixed.jsonl")
val_wiki = load_jsonl_sents(data_dir / "wikiann_az_validation.jsonl")
test_wiki = load_jsonl_sents(data_dir / "wikiann_az_test.jsonl")
val_gold = load_conll(data_dir / "resplit" / "val_gold.conll")
test_gold = load_conll(data_dir / "resplit" / "test_gold.conll")
neg_val = load_negatives(data_dir / "az_negatives_validation.jsonl")
neg_test = load_negatives(data_dir / "az_negatives_test.jsonl")
print(
    f"Loaded train_mixed={len(train_rows)}, val_gold={len(val_gold)}, val_wiki={len(val_wiki)}, "
    f"test_gold={len(test_gold)}, test_wiki={len(test_wiki)}",
    flush=True,
)

# 2. Load 4-bit Qwen2.5-3B-Instruct + LoRA
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=False)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token_id = tokenizer.eos_token_id

bnb_cfg = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)
base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, quantization_config=bnb_cfg, device_map={"": 0}, torch_dtype=torch.float16
)
base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
lora_cfg = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)
model = get_peft_model(base_model, lora_cfg)
for p in model.parameters():
    if p.requires_grad and p.dtype != torch.float32:
        p.data = p.data.float()
model.print_trainable_parameters()

# Stage A: supervised fine-tuning on both modes (1 epoch, fast T4 batching)
train_ds = MixedModeSftDataset(train_rows, tokenizer, max_len=384)
print(f"Encoded SFT train_ds={len(train_ds)}", flush=True)
ckpts_dir = TMP_WORK / "sft_ckpts"
total_steps = max(1, len(train_ds) // 16)  # effective batch stays 16 (4 x 4)
ta_params = inspect.signature(TrainingArguments.__init__).parameters
ta_kw = dict(
    output_dir=str(ckpts_dir),
    per_device_train_batch_size=4,  # 8 ran out of memory on a T4 (151k-vocab logits)
    gradient_accumulation_steps=4,
    num_train_epochs=1,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_steps=max(10, int(0.05 * total_steps)),
    weight_decay=0.01,
    fp16=True,
    optim="paged_adamw_8bit",
    dataloader_pin_memory=False,
    logging_steps=100,
    save_strategy="epoch",
    save_total_limit=1,
    report_to="none",
    seed=SEED,
    gradient_checkpointing=True,
)
# Batch similar lengths together (far less padding). The argument name changed in transformers 5.x.
if "group_by_length" in ta_params:
    ta_kw["group_by_length"] = True
elif "train_sampling_strategy" in ta_params:
    ta_kw["train_sampling_strategy"] = "group_by_length"
if "gradient_checkpointing_kwargs" in ta_params:
    ta_kw["gradient_checkpointing_kwargs"] = {"use_reentrant": False}

t0 = time.time()
trainer = Trainer(
    model=model, args=TrainingArguments(**ta_kw), train_dataset=train_ds,
    data_collator=lambda b: collate_sft(b, tokenizer.pad_token_id),
)
trainer.train()
sft_sec = round(time.time() - t0, 1)
sft_adapter = OUT / "qwen2.5-3b-qlora-sft"
model.save_pretrained(str(sft_adapter))
tokenizer.save_pretrained(str(sft_adapter))
shutil.rmtree(ckpts_dir, ignore_errors=True)
print(f"Stage A SFT complete in {sft_sec}s", flush=True)

del trainer
del model, base_model
gc.collect()
torch.cuda.empty_cache()


# Stage B: evaluation in both modes
def eval_mode(adapter_dir: Path, mode: str, sents: list[tuple[list[str], list[str]]], neg_rows: list[dict] | None = None, batch_size: int = 32, n_boot: int = 0) -> tuple[dict, dict | None]:
    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=False)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    bm = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb, device_map={"": 0}, torch_dtype=torch.float16)
    pm = PeftModel.from_pretrained(bm, str(adapter_dir))
    pm.eval()

    def _run(texts: list[str]) -> tuple[list[str], float, int]:
        prompts = [
            tok.apply_chat_template([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": t}], tokenize=False, add_generation_prompt=True)
            for t in texts
        ]
        outs, gtok, tb = [], 0, time.perf_counter()
        for i in range(0, len(prompts), batch_size):
            enc = tok(prompts[i : i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=640).to("cuda")
            in_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                gen = pm.generate(**enc, max_new_tokens=160, do_sample=False, pad_token_id=tok.pad_token_id)  # noqa: F821 (pm is the enclosing model; ruff loses it after the later `del`)
            for row in gen:
                nid = row[in_len:]
                gtok += int((nid != tok.pad_token_id).sum().item())
                outs.append(tok.decode(nid, skip_special_tokens=True).strip())
        return outs, time.perf_counter() - tb, gtok

    pos_raw, pos_wall, pos_toks = _run([format_user_prompt(mode, t) for t, _ in sents])
    gold_bios = [tags for _, tags in sents]
    pred_bios, valid_c, aln_c, prd_c = [], 0, 0, 0
    for (toks, _), raw in zip(sents, pos_raw):
        bio, ok, aln, prd = parse_and_align(toks, raw)
        pred_bios.append(bio)
        valid_c += int(ok)
        aln_c += aln
        prd_c += prd
    res = evaluate_bio(gold_bios, pred_bios)
    rep = res["seqeval"]
    pos_rep = {
        "model": adapter_dir.name, "mode": mode, "n_sentences": len(sents),
        "schema_validity_rate": round(valid_c / max(1, len(sents)), 4),
        "grounding_rate": round(aln_c / max(1, prd_c), 4),
        "micro_f1": round(rep["micro avg"]["f1-score"], 4),
        "precision": round(rep["micro avg"]["precision"], 4),
        "recall": round(rep["micro avg"]["recall"], 4),
        "per_f1": round(rep.get("PER", {}).get("f1-score", 0.0), 4),
        "org_f1": round(rep.get("ORG", {}).get("f1-score", 0.0), 4),
        "loc_f1": round(rep.get("LOC", {}).get("f1-score", 0.0), 4),
        "throughput_tok_s": round(pos_toks / max(0.01, pos_wall), 2),
    }
    if n_boot > 0:
        _, lo, hi = bootstrap_f1_ci(gold_bios, pred_bios, n=n_boot, seed=SEED)
        pos_rep["micro_f1_ci95"] = [round(lo, 4), round(hi, 4)]

    neg_rep = None
    if neg_rows:
        neg_raw, _, _ = _run([format_user_prompt(mode, r["tokens"]) for r in neg_rows])
        recs = []
        for r, raw in zip(neg_rows, neg_raw):
            bio, ok, _, prd = parse_and_align(r["tokens"], raw)
            recs.append({"pred": bio, "predicted_entities": prd, "source": r["source"], "valid_json": ok})
        neg_rep = {"n_sentences": len(neg_rows), **fp_metrics(recs)}

    del pm, bm
    gc.collect()
    torch.cuda.empty_cache()
    return pos_rep, neg_rep


vg, ng = eval_mode(sft_adapter, "GOLD", val_gold, neg_val)
vw, _ = eval_mode(sft_adapter, "WIKIANN", val_wiki, None)
val_summary = {"val_gold": vg, "val_wiki": vw, "neg_val": ng}
print(f"VAL: gold={vg['micro_f1']} (ORG={vg['org_f1']}) | wiki={vw['micro_f1']} | neg_fp={ng['false_positive_sentence_rate']}", flush=True)

winner_dir = OUT / "best_adapter"
shutil.rmtree(winner_dir, ignore_errors=True)
shutil.copytree(sft_adapter, winner_dir)

tg, nt = eval_mode(winner_dir, "GOLD", test_gold, neg_test, n_boot=1000)
tw, _ = eval_mode(winner_dir, "WIKIANN", test_wiki, None, n_boot=1000)

summary = {
    "model_id": MODEL_ID,
    "sft_sec": sft_sec,
    "val": val_summary,
    "test_gold": tg,
    "test_wikiann": tw,
    "neg_test_n245": nt,
}
(OUT / "qlora_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print("SAVED qlora_summary.json", flush=True)

# Stage C: Merge + Q4_K_M GGUF Export for CPU Ollama
try:
    merged_dir = TMP_WORK / "merged_fp16"
    shutil.rmtree(merged_dir, ignore_errors=True)
    bm = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16, device_map="cpu")
    pm = PeftModel.from_pretrained(bm, str(winner_dir))
    merged = pm.merge_and_unload()
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_dir))
    del merged, pm, bm
    gc.collect()

    llama_dir = TMP_WORK / "llama.cpp"
    if not llama_dir.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ggml-cpp/llama.cpp.git", str(llama_dir)], check=False)
        if not llama_dir.exists():
            subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ggerganov/llama.cpp.git", str(llama_dir)], check=True)
    subprocess.run(["cmake", "-B", str(llama_dir / "build"), "-S", str(llama_dir), "-DGGML_CUDA=OFF"], check=True)
    subprocess.run(["cmake", "--build", str(llama_dir / "build"), "--target", "llama-quantize", "-j4"], check=True)

    gguf_out = OUT / "gguf"
    gguf_out.mkdir(exist_ok=True)
    f16_gguf = TMP_WORK / "qwen2.5-3b-az-ner-f16.gguf"
    q4_gguf = gguf_out / "qwen2.5-3b-az-ner-Q4_K_M.gguf"
    subprocess.run([sys.executable, str(llama_dir / "convert_hf_to_gguf.py"), str(merged_dir), "--outfile", str(f16_gguf), "--outtype", "f16"], check=True)
    qbin = llama_dir / "build" / "bin" / "llama-quantize"
    subprocess.run([str(qbin), str(f16_gguf), str(q4_gguf), "Q4_K_M"], check=True)
    (gguf_out / "Modelfile").write_text(
        f'FROM ./{q4_gguf.name}\nSYSTEM """{SYSTEM_PROMPT}"""\nPARAMETER temperature 0\n',
        encoding="utf-8",
    )
    shutil.rmtree(merged_dir, ignore_errors=True)
    f16_gguf.unlink(missing_ok=True)
    print(f"GGUF EXPORT OK: {q4_gguf} ({q4_gguf.stat().st_size / 1e9:.2f} GB)", flush=True)
except Exception as exc:
    print(f"GGUF export skipped/failed (adapter+summary saved): {exc}", flush=True)

if not IS_KAGGLE:
    kaggle_user = os.environ.get("KAGGLE_USERNAME")
    if not kaggle_user:
        raise SystemExit("Set the KAGGLE_USERNAME environment variable to push the output dataset to Kaggle.")
    meta = {"title": "az-llm-qlora-two-mode-out", "id": f"{kaggle_user}/az-llm-qlora-two-mode-out", "licenses": [{"name": "other"}], "isPrivate": True}
    (OUT / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    r = subprocess.run(["kaggle", "datasets", "create", "-p", str(OUT), "--dir-mode", "zip"], capture_output=True, text=True)
    if r.returncode != 0:
        r = subprocess.run(["kaggle", "datasets", "version", "-p", str(OUT), "-m", "QLoRA adapter and GGUF", "--dir-mode", "zip"], capture_output=True, text=True)
    print(f"KAGGLE_PUSH_OUT rc={r.returncode}: {r.stdout.strip()} {r.stderr.strip()}", flush=True)
