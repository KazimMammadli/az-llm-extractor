"""Kaggle CPU kernel: merge the best QLoRA adapter into Qwen2.5-3B-Instruct and export Q4_K_M GGUF.

Runs on CPU (no GPU quota). The training kernel's merge failed because the preinstalled torchao (0.10)
is too old for peft; torchao is not needed for an fp16 merge, so it is removed first.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

OUT = Path("/kaggle/working")
TMP = Path("/tmp/gguf")
TMP.mkdir(parents=True, exist_ok=True)

subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "peft>=0.14.0", "gguf", "sentencepiece"], check=True)

hits = [p.parent for p in Path("/kaggle/input").rglob("adapter_config.json") if p.parent.name == "best_adapter"]
assert hits, "best_adapter not found: attach the output of az-llm-qlora-wikiann or az-llm-qlora-two-mode"
ADAPTER = hits[0]
SRC_ROOT = ADAPTER.parent
print("adapter:", ADAPTER, flush=True)
# Read SYSTEM_PROMPT (the prompt the model was trained/evaluated with) without importing src.extract,
# which would pull in unrelated dependencies (seqeval, ...).
import ast
_tree = ast.parse((SRC_ROOT / "src" / "extract.py").read_text(encoding="utf-8"))
SYSTEM_PROMPT = next(
    ast.literal_eval(n.value) for n in _tree.body
    if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "SYSTEM_PROMPT" for t in n.targets)
)
print("system prompt chars:", len(SYSTEM_PROMPT), flush=True)

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = json.loads((ADAPTER / "adapter_config.json").read_text())["base_model_name_or_path"]
merged_dir = TMP / "merged_fp16"
bm = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16, device_map="cpu")
merged = PeftModel.from_pretrained(bm, str(ADAPTER)).merge_and_unload()
merged.save_pretrained(str(merged_dir), safe_serialization=True)
AutoTokenizer.from_pretrained(str(ADAPTER)).save_pretrained(str(merged_dir))
del bm, merged
print("merged fp16 saved", flush=True)

llama = TMP / "llama.cpp"
subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(llama)], check=True)
# Do NOT install llama.cpp's requirements file: it downgrades transformers to 4.x, which cannot read the
# tokenizer_config.json written by transformers 5.x. Only install llama.cpp's own (matching) gguf package.
subprocess.run([sys.executable, "-m", "pip", "install", "-q", str(llama / "gguf-py")], check=True)
subprocess.run(["cmake", "-B", str(llama / "build"), "-S", str(llama), "-DGGML_CUDA=OFF", "-DLLAMA_CURL=OFF"], check=True)
subprocess.run(["cmake", "--build", str(llama / "build"), "--target", "llama-quantize", "-j4"], check=True)

f16 = TMP / "qwen2.5-3b-az-ner-f16.gguf"
q4 = OUT / "qwen2.5-3b-az-ner-Q4_K_M.gguf"
subprocess.run([sys.executable, str(llama / "convert_hf_to_gguf.py"), str(merged_dir), "--outfile", str(f16), "--outtype", "f16"], check=True)
subprocess.run([str(llama / "build" / "bin" / "llama-quantize"), str(f16), str(q4), "Q4_K_M"], check=True)
f16.unlink(missing_ok=True)

(OUT / "Modelfile").write_text(f'FROM ./{q4.name}\nSYSTEM """{SYSTEM_PROMPT}"""\nPARAMETER temperature 0\n', encoding="utf-8")
sha = hashlib.sha256(q4.read_bytes()).hexdigest()
(OUT / "gguf_meta.json").write_text(json.dumps({"base": MODEL_ID, "adapter": "best_adapter (SFT winner)", "quant": "Q4_K_M", "bytes": q4.stat().st_size, "sha256": sha}, indent=2) + "\n")
print(f"GGUF OK: {q4} {q4.stat().st_size / 1e9:.2f} GB sha256={sha}", flush=True)
