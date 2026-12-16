# Plan: goals and status

Goals of az-llm-extractor and where each one stands. Evidence for every "Done" item is in [results.md](results.md); the short summary is in the [README](../README.md).

| # | Goal | Status | Evidence |
|---|---|---|---|
| 1 | Guided-JSON `PER` / `ORG` / `LOC` extraction for Azerbaijani with a strict schema, aligned back to characters, scored with strict `seqeval` | Done | [results.md, sections 1 to 3](results.md#1-setup-and-metrics) |
| 2 | Prompt design chosen on validation only: annotation conventions and kNN shots (v2) | Done | 7B FP16 test F1 0.6096 (v1) to 0.8592 (v2) |
| 3 | False-positive control on entity-free text: prompt v3, `knn_mixed`, lowercase filter | Done | 7B entity-free FP rate 0.3918 (v2) to 0.0531, F1 0.8611 |
| 4 | Per-entity confidence from logprobs and a validation-selected threshold; 14B comparison | Done | 14B AWQ, tau=0.97: F1 0.8563, FP rate 0.0327; confidence AUC 0.81 on 7B validation |
| 5 | Human-in-the-loop pre-labels for Label Studio with an explicit time-saving model | Done (model only) | 50 sentences; timings are assumptions, no timed study ([section 7](results.md#7-human-in-the-loop-pre-labels)) |
| 6 | Cloud serving benchmark: 7B FP16 vs AWQ, continuous batching on Kaggle 2x T4 | Done | [section 8](results.md#8-local-cpu-runs-and-vllm-throughput) |
| 7 | FastAPI + Docker demo with Ollama (CPU) or any OpenAI-compatible vLLM backend | Done | `docker compose up --build`; CPU model is weaker than the vLLM results |
| 8 | QLoRA fine-tune of Qwen2.5-3B compared with prompting | Done | WikiANN fine-tune: test F1 0.879 [0.8598, 0.898], FP rate 0.0286; two-mode run: gold test F1 0.8791 [0.866, 0.8915], WikiANN 0.8371, FP rate 0.0163; weights not released ([section 6](results.md#6-qlora-fine-tune-of-qwen25-3b)) |
| 9 | Reproducibility: every reported number re-derivable from saved predictions | Done | `python -m src.verify_predictions reports/runs/extract_vllm-*.json` passes for all 86 vLLM reports |
| 10 | Local GPU (RTX 3060 6 GB) and llama.cpp CUDA benchmarks | Not done | The local Ollama and llama.cpp packages had no CUDA backend |
| 11 | Local GGUF quantization comparison (Q4_K_M, Q5_K_M, Q8_0) | Not done | Q5_K_M and Q8_0 downloads were cancelled; only Q4_K_M ran, on CPU |
| 12 | Timed human annotation study | Not done | Savings are an assumed-timing model |
| 13 | Release of the fine-tuned weights | Not done | Weights stay private |

## Out of scope

- A new NER benchmark or new annotations: gold data and the WikiANN audit live in [azerbaijani-ner](https://github.com/KazimMammadli/azerbaijani-ner).
- PII detection: see [azerbaijani-pii](https://github.com/KazimMammadli/azerbaijani-pii).
