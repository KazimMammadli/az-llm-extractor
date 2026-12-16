"""Kaggle GPU kernel: QLoRA fine-tune of Qwen2.5-3B-Instruct on WikiANN (az) train plus entity-free Wikipedia
sentences, epoch selection on validation, one test evaluation.

Reads the source dataset built by `python kaggle/build_qlora_dataset.py <out> --variant wikiann` (src/ and data/).
Writes the adapters and qlora_summary.json to the kernel output.
"""
import gc
import inspect
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

# Must be set before torch is imported, otherwise the allocator ignores it.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
IS_KAGGLE = bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE"))
if IS_KAGGLE:
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "peft>=0.13", "bitsandbytes>=0.44", "accelerate>=0.34", "seqeval"],
        check=True,
    )
WORK = Path(os.environ.get("QLORA_WORK", "/tmp/work_qlora" if IS_KAGGLE else "work_qlora"))
OUT = Path(os.environ.get("QLORA_OUT", "/kaggle/working" if IS_KAGGLE else "out_qlora"))
WORK.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

if os.environ.get("QLORA_SRC"):
    SRC_ROOT = Path(os.environ["QLORA_SRC"])
else:
    hits = sorted(Path("/kaggle/input").glob("**/data/wikiann_az_train.jsonl"))
    assert hits, "source dataset not found (no data/wikiann_az_train.jsonl under /kaggle/input); set QLORA_SRC"
    SRC_ROOT = hits[0].parent.parent
assert (SRC_ROOT / "src").is_dir(), f"{SRC_ROOT}/src missing"
os.chdir(str(SRC_ROOT))
sys.path.insert(0, str(SRC_ROOT))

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
from src.negatives import as_sentences, fp_metrics, load_negatives
from src.prompting import bio_to_entities

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
SEED = 42
set_seed(SEED)
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()


def load_jsonl_sentences(path: Path) -> list[tuple[list[str], list[str]]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            rows.append((list(obj["tokens"]), list(obj["tags"])))
    return rows


# 1. Load datasets cleanly and guarantee ZERO overlap with validation/test
data_dir = Path("data")
train_sents = load_jsonl_sentences(data_dir / "wikiann_az_train.jsonl")
val_sents = load_jsonl_sentences(data_dir / "wikiann_az_validation.jsonl")
test_sents = load_jsonl_sentences(data_dir / "wikiann_az_test.jsonl")

neg_pool_rows = load_negatives(data_dir / "az_negatives_pool.jsonl")
neg_val_rows = load_negatives(data_dir / "az_negatives_validation.jsonl")
neg_test_rows = load_negatives(data_dir / "az_negatives_test.jsonl")

forbidden = {" ".join(t) for t, _ in (val_sents + test_sents)}
forbidden |= {" ".join(r["tokens"]) for r in (neg_val_rows + neg_test_rows)}

clean_train = [(t, tags) for t, tags in train_sents if " ".join(t) not in forbidden]
clean_neg_pool = [r for r in neg_pool_rows if " ".join(r["tokens"]) not in forbidden]
rng = random.Random(SEED)
rng.shuffle(clean_neg_pool)
neg_train = as_sentences(clean_neg_pool[:2000])

all_train = clean_train + neg_train
rng.shuffle(all_train)
print(
    f"Train: {len(clean_train)} wikiann + {len(neg_train)} negatives = {len(all_train)} "
    f"(val={len(val_sents)}+{len(neg_val_rows)}, test={len(test_sents)}+{len(neg_test_rows)})",
    flush=True,
)

# 2. Load 4-bit QLoRA Qwen2.5-3B-Instruct (fp16 compute, fp32 LoRA trainable weights for T4)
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
    MODEL_ID,
    quantization_config=bnb_cfg,
    device_map={"": 0},
    torch_dtype=torch.float16,
)
base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
lora_cfg = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)
model = get_peft_model(base_model, lora_cfg)
for p in model.parameters():
    if p.requires_grad and p.dtype != torch.float32:
        p.data = p.data.float()
model.print_trainable_parameters()


class NerSftDataset(Dataset):
    def __init__(self, sents: list[tuple[list[str], list[str]]], tok, max_len: int = 768):
        self.items = []
        for tokens, tags in sents:
            user_txt = " ".join(tokens)
            asst_txt = json.dumps({"entities": bio_to_entities(tokens, tags)}, ensure_ascii=False)
            prompt_msgs = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_txt},
            ]
            full_msgs = prompt_msgs + [{"role": "assistant", "content": asst_txt}]
            prompt_ids = tok.apply_chat_template(prompt_msgs, tokenize=True, add_generation_prompt=True)
            full_ids = tok.apply_chat_template(full_msgs, tokenize=True, add_generation_prompt=False)
            if hasattr(prompt_ids, "input_ids"):
                prompt_ids = list(prompt_ids.input_ids)
            else:
                prompt_ids = list(prompt_ids)
            if hasattr(full_ids, "input_ids"):
                full_ids = list(full_ids.input_ids)
            else:
                full_ids = list(full_ids)
            if len(full_ids) > max_len:
                full_ids = full_ids[:max_len]
            labels = [-100] * min(len(prompt_ids), len(full_ids)) + full_ids[min(len(prompt_ids), len(full_ids)) :]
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


train_ds = NerSftDataset(all_train, tokenizer, max_len=512)
print(f"Encoded train_ds: {len(train_ds)} examples (dropped >512: {len(all_train) - len(train_ds)})", flush=True)
assert len(train_ds) > 10000, f"Too few encoded examples: {len(train_ds)}"

# 3. Train for 2 epochs, saving per-epoch adapters cleanly
ckpts_dir = WORK / "ckpts"
shutil.rmtree(ckpts_dir, ignore_errors=True)
total_steps = max(1, (len(train_ds) // 16) * 2)
ta_params = inspect.signature(TrainingArguments.__init__).parameters
ta_kw = dict(
    output_dir=str(ckpts_dir),
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    num_train_epochs=2,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_steps=max(10, int(0.05 * total_steps)),
    weight_decay=0.01,
    fp16=True,
    optim="paged_adamw_8bit",
    dataloader_pin_memory=False,
    logging_steps=100,
    save_strategy="epoch",
    save_total_limit=2,
    report_to="none",
    seed=SEED,
    gradient_checkpointing=True,
)
if "gradient_checkpointing_kwargs" in ta_params:
    ta_kw["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
args = TrainingArguments(**ta_kw)

t0 = time.time()
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    data_collator=lambda b: collate_sft(b, tokenizer.pad_token_id),
)
trainer.train()
train_sec = round(time.time() - t0, 1)
print(f"QLoRA training complete in {train_sec}s", flush=True)

ep_dirs = sorted(ckpts_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
final_adapter = OUT / "qwen2.5-3b-qlora-ep2"
model.save_pretrained(str(final_adapter))
tokenizer.save_pretrained(str(final_adapter))

del trainer, model, base_model
gc.collect()
torch.cuda.empty_cache()


# 4. Batched greedy evaluation helper matching src/extract.py semantics
def eval_adapter(adapter_dir: Path, split_sents: list[tuple[list[str], list[str]]], neg_rows: list[dict] | None = None, batch_size: int = 32, n_boot: int = 0) -> tuple[dict, dict | None]:
    eval_tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=False)
    eval_tok.padding_side = "left"
    if eval_tok.pad_token_id is None:
        eval_tok.pad_token_id = eval_tok.eos_token_id

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    bm = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb, device_map={"": 0}, torch_dtype=torch.float16)
    pm = PeftModel.from_pretrained(bm, str(adapter_dir))
    pm.eval()

    def _run_batch(texts: list[str]) -> tuple[list[str], float, int]:
        prompts = []
        for txt in texts:
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": txt},
            ]
            s = eval_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            prompts.append(s)
        outs: list[str] = []
        gen_toks = 0
        tb = time.perf_counter()
        for i in range(0, len(prompts), batch_size):
            chunk = prompts[i : i + batch_size]
            enc = eval_tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=640).to("cuda")
            in_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                gen = pm.generate(**enc, max_new_tokens=160, do_sample=False, pad_token_id=eval_tok.pad_token_id)  # noqa: F821 (pm is the enclosing model; ruff loses it after the later `del`)
            for row in gen:
                new_ids = row[in_len:]
                gen_toks += int((new_ids != eval_tok.pad_token_id).sum().item())
                outs.append(eval_tok.decode(new_ids, skip_special_tokens=True).strip())
        wall = time.perf_counter() - tb
        return outs, wall, gen_toks

    # Positive WikiANN evaluation
    pos_texts = [" ".join(toks) for toks, _ in split_sents]
    pos_raw, pos_wall, pos_toks = _run_batch(pos_texts)
    gold_bios = [tags for _, tags in split_sents]
    pred_bios = []
    valid_cnt = aligned_cnt = pred_cnt = 0
    for (toks, _), raw in zip(split_sents, pos_raw):
        bio, ok, aln, prd = parse_and_align(toks, raw)
        pred_bios.append(bio)
        valid_cnt += int(ok)
        aligned_cnt += aln
        pred_cnt += prd

    bio_res = evaluate_bio(gold_bios, pred_bios)
    rep = bio_res["seqeval"]
    pos_report = {
        "model": adapter_dir.name,
        "n_sentences": len(split_sents),
        "schema_validity_rate": round(valid_cnt / max(1, len(split_sents)), 4),
        "grounding_rate": round(aligned_cnt / max(1, pred_cnt), 4),
        "micro_f1": round(rep["micro avg"]["f1-score"], 4),
        "precision": round(rep["micro avg"]["precision"], 4),
        "recall": round(rep["micro avg"]["recall"], 4),
        "per_f1": round(rep.get("PER", {}).get("f1-score", 0.0), 4),
        "org_f1": round(rep.get("ORG", {}).get("f1-score", 0.0), 4),
        "loc_f1": round(rep.get("LOC", {}).get("f1-score", 0.0), 4),
        "batch_wall_s": round(pos_wall, 2),
        "throughput_tok_s": round(pos_toks / max(0.01, pos_wall), 2),
        "error_breakdown": bio_res["error_breakdown"],
    }
    if n_boot > 0:
        pt, lo, hi = bootstrap_f1_ci(gold_bios, pred_bios, n=n_boot, seed=SEED)
        pos_report["micro_f1_ci95"] = [round(lo, 4), round(hi, 4)]

    neg_report = None
    if neg_rows:
        neg_texts = [" ".join(r["tokens"]) for r in neg_rows]
        neg_raw, neg_wall, _ = _run_batch(neg_texts)
        recs = []
        for r, raw in zip(neg_rows, neg_raw):
            bio, ok, aln, prd = parse_and_align(r["tokens"], raw)
            recs.append({"pred": bio, "predicted_entities": prd, "source": r["source"], "valid_json": ok})
        neg_report = {
            "model": adapter_dir.name,
            "n_sentences": len(neg_rows),
            "schema_validity_rate": round(sum(1 for x in recs if x["valid_json"]) / max(1, len(recs)), 4),
            **fp_metrics(recs),
            "batch_wall_s": round(neg_wall, 2),
        }

    del pm, bm
    gc.collect()
    torch.cuda.empty_cache()
    return pos_report, neg_report


# Dev selection across saved epochs
cands = [("ep1", ep_dirs[0])] if ep_dirs else []
cands.append(("ep2", final_adapter))

best_name, best_dir, best_score = None, None, -1.0
val_results = {}
for tag, cdir in cands:
    vp, vn = eval_adapter(cdir, val_sents, neg_val_rows, batch_size=32, n_boot=0)
    val_results[tag] = {"val": vp, "neg_val": vn}
    # Selection metric: validation micro F1 penalized lightly only if neg FP > 5%
    score = vp["micro_f1"] - 0.1 * max(0.0, (vn["false_positive_sentence_rate"] - 0.05))
    print(f"VAL [{tag}]: f1={vp['micro_f1']} (PER={vp['per_f1']}, ORG={vp['org_f1']}, LOC={vp['loc_f1']}) | neg_fp={vn['false_positive_sentence_rate']} | json={vp['schema_validity_rate']}", flush=True)
    if score >= best_score:
        best_score, best_name, best_dir = score, tag, cdir

winner_out = OUT / "best_adapter"
if winner_out.exists():
    shutil.rmtree(winner_out)
shutil.copytree(best_dir, winner_out)

# One-shot locked test eval on best_dir
tp, tn = eval_adapter(winner_out, test_sents, neg_test_rows, batch_size=32, n_boot=1000)
print(f"TEST [{best_name}]: f1={tp['micro_f1']} CI={tp.get('micro_f1_ci95')} (PER={tp['per_f1']}, ORG={tp['org_f1']}, LOC={tp['loc_f1']}) | neg_fp={tn['false_positive_sentence_rate']}", flush=True)

summary = {
    "model_id": MODEL_ID,
    "train_sec": train_sec,
    "winner_epoch": best_name,
    "val_results": val_results,
    "test_n1000": tp,
    "neg_test_n245": tn,
}
(OUT / "qlora_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
shutil.copytree(SRC_ROOT / "src", OUT / "src", dirs_exist_ok=True)  # read by kernels/gguf-export
print("SAVED qlora_summary.json", flush=True)
