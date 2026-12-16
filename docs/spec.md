# Design and component specification

**Scope:** structured extraction of Azerbaijani `PER` / `ORG` / `LOC` with LLMs, evaluation, serving and review tooling. The repository is standalone: it has no code dependency on [azerbaijani-ner](https://github.com/KazimMammadli/azerbaijani-ner) or [azerbaijani-pii](https://github.com/KazimMammadli/azerbaijani-pii) (azerbaijani-ner supplies only the gold re-split for the QLoRA corpus). Results are in [results.md](results.md); goals and status in [plan.md](plan.md).

## 1. Goals

1. Extract entities with an open LLM under a strict JSON schema and score them with strict `seqeval` IOB2 F1 on WikiANN `az`.
2. Control false positives on sentences without entities (entity-free FP rate) and expose per-entity confidence.
3. Serve the extractor locally (Ollama, CPU) or through any OpenAI-compatible vLLM endpoint.
4. Export pre-annotations for Label Studio and model the review effort.
5. Compare prompting (up to 14B) with a QLoRA fine-tune of Qwen2.5-3B.

The earlier fine-tuned XLM-RoBERTa-base score on the same WikiANN test (0.8822) is kept only as a reference. The current azerbaijani-ner results (xlm-roberta-large + CRF, F1 0.9211) are on its own human-corrected gold test and are not comparable to the WikiANN numbers here.

## 2. Data flow

```
WikiANN az (train / validation / test, cached JSONL: src/data.py)    entity-free sets (scripts/build_negatives.py)
        |                                                                   |
        +---------------> prompt build (src/prompting.py): v1 / v2 / v3, static / knn / knn_mixed shots
                                      |
                          LLM call: vLLM (src/vllm_eval.py, Kaggle 2x T4) | Ollama / OpenAI-compatible (src/runtime.py, src/api)
                                      |  guided JSON  {"entities": [{"text", "type"}]}
                          span alignment (src/schema.py)  ->  IOB2 tags / character offsets
                                      |
                          filters (src/postprocess.py): lowercase filter, confidence threshold tau
                                      |  confidence: src/confidence.py (raw token logprobs)
                          metrics (src/metrics.py) -> reports/runs/extract_*.json + predictions_*.jsonl
                                      |                       |
                          src/verify_predictions.py     src/hitl.py -> Label Studio pre-annotations
```

## 3. Components

### 3.1 Schema and alignment (`src/schema.py`)
- `Entity(text: str, type: Literal["PER", "ORG", "LOC"])` and `ExtractionResult(entities: list[Entity])`, both `extra="forbid"`.
- Tokens are NFC-normalized once. Entities are aligned longest first with a non-overlapping mask: (1) exact token match; (2) Azerbaijani case-folded match (`İ`->`i`, `I`->`ı`) allowing up to 2 whitelisted case/locative suffixes on the last token only; (3) punctuation-normalized match. Unaligned entities are reported; grounding = aligned / predicted.

### 3.2 Prompting (`src/prompting.py`, `scripts/derive_conventions.py`)
- Prompt v1 (two fixed examples), v2 (train-derived conventions plus shots), v3 (also states that many sentences have no entity). Shot modes: `static`, `knn`, `knn_mixed`, `knn_plus_neg`; TF-IDF retrieval over `train` (and the entity-free pool for the mixed modes). Texts equal to the query are never returned; validation/test texts are excluded from the pools.

### 3.3 Entity-free sets (`src/negatives.py`, `scripts/build_negatives.py`)
- Wikipedia-derived sentences plus hand-written everyday sentences, article-disjoint pool / validation / test; FP metrics with Wilson CIs.

### 3.4 Post-processing and confidence (`src/postprocess.py`, `src/confidence.py`, `src/select_config.py`)
- Lowercase filter; `conf = exp(mean raw logprob)` per entity; threshold tau applied after the filter. `select_config` implements the validation-only selection objectives (`f1`, `fp_constrained`, `conf_select`).

### 3.5 Evaluation (`src/metrics.py`, `src/vllm_eval.py`, `src/extract.py`)
- Strict IOB2 spans, one-to-one overlap matching for the error breakdown (correct, wrong_type, boundary, boundary_and_type, missed, spurious), sentence-level bootstrap CI, full per-sentence predictions saved next to each report. `src/verify_predictions.py` recomputes every stored number.

### 3.6 Runtimes and serving (`src/runtime.py`, `src/api/`, `Dockerfile`, `docker-compose.yml`)
- Ollama client (`temperature` 0, schema as `format`), optional llama.cpp wrappers (implemented, not run locally), and a FastAPI service: `POST /extract` (offsets, filtered and unaligned entities, grounding, latency), `GET /health`, web UI at `/`. Backends: `BACKEND=ollama` or `openai` (vLLM). Requests are capped at 2,000 characters and input text is not logged.

### 3.7 Human-in-the-loop (`src/hitl.py`, `labelstudio_config.xml`)
- Pre-annotations with NFC character offsets, one-to-one comparison with gold, and a time-saving model with assumed timings (8.0 s manual per span, 1.5 s accept, 5.0 s fix, 8.0 s missed) and a fix-time sensitivity table. It is not a timed human study.

### 3.8 QLoRA fine-tune (`scripts/build_qlora_corpus.py`, `kaggle/build_qlora_dataset.py`, `kaggle/kernels/`)
- Corpus builder (two-mode run): gold re-split train sentences from azerbaijani-ner (`--gold-dir` or `AZ_NER_GOLD_DIR`), WikiANN train, entity-free Wikipedia and synthetic office-style sentences, two annotation modes, validation/test texts removed by exact match.
- `kernels/qlora-wikiann` (WikiANN train + entity-free sentences) and `kernels/qlora-two-mode` (gold and WikiANN annotation modes): QLoRA training, validation, one test evaluation. `kernels/gguf-export`: merge adapter, Q4_K_M GGUF. Kernel metadata uses `YOUR_KAGGLE_USERNAME` placeholders (set `KAGGLE_USERNAME`). Weights are not released. Details: [results.md, section 6](results.md#6-qlora-fine-tune-of-qwen25-3b).

## 4. Acceptance criteria and status

1. Unit tests pass (`pytest`, 223 tests; 222 pass and 1 is skipped in CI) and `ruff check src scripts tests kaggle` is clean. Done.
2. `python -m src.verify_predictions reports/runs/extract_vllm-*.json` passes for all 86 vLLM reports. Done.
3. Local Ollama CPU context sweep (`reports/ollama_context_bench.json`) and 100-sentence extraction (`reports/runs/extract_qwen2.5-3b-q4_n100.json`). Done.
4. HITL pre-labels and summary (`reports/hitl_labelstudio_prelabels.json`, `reports/hitl_summary.json`). Done.
5. Kaggle 2x T4 vLLM benchmark (`reports/vllm_benchmark_results.json`) and validated prompt, filter and threshold experiments. Done.
6. QLoRA fine-tune evaluation (`reports/qlora_wikiann_eval.json`, `reports/qlora_two_mode_eval.json`). Done; weights not released.
7. Local GPU / llama.cpp CUDA benchmarks and the Q4_K_M / Q5_K_M / Q8_0 comparison. Not done (no CUDA backend in the local packages; larger GGUF downloads were cancelled).
