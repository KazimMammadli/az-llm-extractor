# az-llm-extractor

[![CI](https://github.com/KazimMammadli/az-llm-extractor/actions/workflows/ci.yml/badge.svg)](https://github.com/KazimMammadli/az-llm-extractor/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Code style: Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

Azerbaijani `PER` / `ORG` / `LOC` extraction with open LLMs: guided-JSON decoding, kNN few-shot prompts, false-positive control on entity-free text, per-entity confidence from logprobs, pre-labels for Label Studio, a FastAPI/Docker demo, and a QLoRA fine-tune of Qwen2.5-3B (trained on Kaggle).

## Results at a glance

Strict entity-level micro F1 on the WikiANN `az` test split (n=1,000, 95% bootstrap CI) and the false-positive (FP) rate on 245 entity-free test sentences. Terms are defined in the [glossary](#glossary).

| System | WikiANN az test F1 (95% CI) | Entity-free FP rate |
|---|---:|---:|
| Qwen2.5-7B FP16, first 2-shot prompt (v1) | 0.6096 [0.5815, 0.6386] | not measured |
| Qwen2.5-7B FP16, v3 + knn_mixed (k=16) + lowercase filter | 0.8611 [0.8414, 0.8809] | 0.0531 (13/245) |
| Qwen2.5-14B AWQ, same + tau=0.97 (selected on validation by a pre-registered rule) | 0.8563 [0.8356, 0.8757] | 0.0327 (8/245) |
| Qwen2.5-3B FP16, v3 + knn_mixed (k=8) + lowercase filter (same-size prompting) | 0.8230 [0.8, 0.8442] | 0.1755 (43/245) |
| **Qwen2.5-3B QLoRA fine-tune on WikiANN train** (no retrieval, no filter) | **0.879** [0.8598, 0.898] | 0.0286 (7/245) |
| Qwen2.5-3B QLoRA, two annotation modes (gold + WikiANN style) | 0.8371 [0.815, 0.8563] | 0.0163 (4/245) |
| Earlier fine-tuned XLM-RoBERTa-base, same WikiANN test (reference) | 0.8822 | not measured |

- **Validation-only selection.** Prompts, filters, thresholds and the 14B setting were chosen on validation (`reports/selection_*.json`, [pre-registration](reports/lowercase_rule_preregistration.md)) before the matching test run.
- **False positives are controlled without hurting F1.** From the v2 prompt to v3 + knn_mixed + lowercase filter, the 7B entity-free FP rate falls from 0.3918 to 0.0531 while WikiANN F1 goes from 0.8592 to 0.8611.
- **Confidence ranks errors.** On 7B validation, per-entity confidence has AUC 0.81; reviewing the lowest-confidence 20% of entities catches 63% of errors (random: 20%).
- **Fine-tuning beats prompting at the same size and matches larger models.** The 3B QLoRA model trained on WikiANN reaches 0.879 against 0.8230 for 3B prompting, is above the 7B and 14B prompt setups (CIs overlap), and cuts entity-free false positives from 0.1755 to 0.0286, with no retrieval pool or filter at inference. A second run trained on two annotation styles at once trades WikiANN F1 (0.8371) for the human-corrected gold test of azerbaijani-ner (0.8791; that repo's xlm-roberta-large + CRF: 0.9211). The 0.8822 row is an earlier XLM-R-base model on the same WikiANN test; WikiANN scores are helped by template overlap (see [limitations](#limitations)).

All tables, protocols and caveats: [docs/results.md](docs/results.md).

## Demo

![Web UI showing live extraction with qwen2.5-3b-q4 on Ollama](docs/demo_ui.png)

```bash
docker compose up --build        # web UI at http://localhost:8080
curl -s http://localhost:8080/extract \
  -H 'content-type: application/json' \
  -d '{"text": "İlham Əliyev Bakı Dövlət Universitetində çıxış etdi."}' | python -m json.tool
```

Example response (abridged):

```json
{
  "entities": [
    {"text": "İlham Əliyev", "type": "PER", "start": 0, "end": 12},
    {"text": "Bakı Dövlət Universitetində", "type": "ORG", "start": 13, "end": 40}
  ],
  "filtered": [], "unaligned": [], "valid_json": true, "grounding": 1.0,
  "model": "qwen2.5-3b-q4", "backend": "ollama", "prompt": "v3", "k": 8, "examples": [...]
}
```

Other endpoints: `GET /health` and a minimal web UI at `/`. The Compose stack runs the base Qwen2.5-3B Q4_K_M model on CPU through Ollama with `K=8`: it takes about 9 to 11 s per sentence and is weaker than the 7B/14B vLLM results above. To use a GPU vLLM server instead: `BACKEND=openai MODEL=Qwen/Qwen2.5-7B-Instruct BASE_URL=http://your-vllm-host:8000 K=16 python -m src.api`. Requests are capped at 2,000 characters and input text is not logged. All settings are in [.env.example](.env.example).

## How it works

1. **Prompt build.** Prompt v3 with annotation conventions, plus k shots retrieved by TF-IDF similarity from WikiANN `train` and an entity-free pool (`knn_mixed`), `src/prompting.py`.
2. **Guided JSON decoding.** The model must emit `{"entities": [{"text", "type"}]}` (strict Pydantic schema), served by vLLM or Ollama.
3. **Span-to-character alignment.** Each entity string is located in the input with Unicode NFC, Azerbaijani case-folding (`İ`->`i`, `I`->`ı`), a few inflectional suffixes on the last token, and punctuation normalization; strings that cannot be aligned are reported, not guessed (`src/schema.py`).
4. **Filters.** The lowercase filter drops spans starting with a lowercase letter; optionally a confidence threshold tau (`src/postprocess.py`).
5. **Confidence.** Per-entity confidence is `exp(mean raw token logprob)` over the entity's tokens (`src/confidence.py`).
6. **Label Studio export.** Entities with offsets become pre-annotations for review (`src/hitl.py`, `labelstudio_config.xml`).

## Quick start

```bash
git clone https://github.com/KazimMammadli/az-llm-extractor.git && cd az-llm-extractor
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt          # core + service + pytest + ruff
# CUDA machines only: pip install -r requirements-optional.txt   (vllm==0.14.0, llama-cpp-python)

# data (cached in data/, gitignored)
python -m src.data --split train && python -m src.data --split validation && python -m src.data --split test
python -m scripts.build_negatives            # entity-free pool / validation / test

# checks
pytest -q                                    # 223 tests (222 pass, 1 skipped in CI)
ruff check src scripts tests kaggle
python -m src.verify_predictions reports/runs/extract_vllm-*.json   # re-derive every reported number

# evaluation and pre-labels
python -m src.vllm_eval --model Qwen/Qwen2.5-7B-Instruct --label vllm-qwen2.5-7b-fp16 --tp 2   # GPU (Kaggle 2x T4)
python -m src.hitl --model qwen2.5-3b-q4 --limit 50                                            # Label Studio pre-labels
```

The Compose demo needs `models/qwen2.5-3b-instruct-q4_k_m.gguf` (not in the repository). QLoRA: build a source dataset with `python kaggle/build_qlora_dataset.py <out> --variant wikiann` (the two-mode variant first needs `python -m scripts.build_qlora_corpus --gold-dir <azerbaijani-ner>/data/resplit`), then run the matching kernel in `kaggle/kernels/`; set `KAGGLE_USERNAME`, because the kernel metadata uses `YOUR_KAGGLE_USERNAME` placeholders. Details: [docs/results.md](docs/results.md#6-qlora-fine-tune-of-qwen25-3b).

<details><summary>Fedora / Podman note</summary>

If `docker.service` is disabled, run `sudo systemctl enable --now docker`, or use rootless Podman: `systemctl --user start podman.socket && export DOCKER_HOST=unix:///run/user/$(id -u)/podman/podman.sock`. `docker-compose.yml` uses a fully qualified image name and `:z` SELinux mount labels.
</details>

## Repository layout

```text
src/            core library: schema + aligner, prompting, negatives, postprocess, confidence, metrics,
                runtime clients, vllm_eval, select_config, verify_predictions, hitl; src/api = FastAPI demo
scripts/        derive_conventions, build_negatives, apply_postprocess, sweep_conf, apply_conf_threshold,
                build_qlora_corpus
kaggle/         build_qlora_dataset.py; kernels/qlora-wikiann and kernels/qlora-two-mode (QLoRA training + eval),
                kernels/gguf-export (merge adapter, Q4_K_M GGUF)
notebooks/      Kaggle notebooks: vllm_benchmark, extraction_eval, prompt_tuning, negatives,
                confidence_threshold, confidence_14b_validation, confidence_14b_test
reports/        summary files (selection_*.json, hitl_*.json, negatives_*, qlora_wikiann_eval.json, qlora_two_mode_eval.json, ...)
reports/runs/   raw run reports (extract_*.json), per-sentence predictions, sweeps; README.md = file-name glossary
tests/          223 unit tests
docs/           results.md (all tables), spec.md (design), plan.md (goals and status)
Dockerfile, docker-compose.yml, Modelfile*, labelstudio_config.xml, requirements*.txt, pyproject.toml
```

## Glossary

- **Guided JSON decoding**: generation is constrained by a grammar so the output always follows the JSON schema; it guarantees structure, not correct entities.
- **v1 / v2 / v3 (prompt versions)**: v1 = first 2-shot prompt; v2 = adds train-derived WikiANN annotation conventions and kNN shots; v3 = also says many sentences contain no entity.
- **kNN shots / `knn_mixed`**: few-shot examples chosen per input by TF-IDF similarity. `knn` searches WikiANN `train` only; `knn_mixed` searches `train` and an entity-free pool together, so entity-free inputs get entity-free examples.
- **Lowercase filter**: drops predicted entities whose first token starts with a lowercase letter (proper names are capitalized).
- **tau (confidence threshold)**: drops predicted entities whose confidence is below tau (chosen on validation).
- **Entity-free FP rate**: share of sentences without any entity for which the system predicts at least one.
- **Grounding**: share of predicted entity strings that could be aligned to the input text.
- **HITL (human in the loop)**: model pre-labels that a human annotator reviews and corrects (here in Label Studio).

## Limitations

- **Silver labels and template overlap.** WikiANN labels are partly automatic, and its test split shares sentence templates with `train`. The azerbaijani-ner audit found 19.1% exact and 44.0% template duplicates, and silver labels reaching only 80.5% F1 against human gold. Retrieval prompts and the fine-tune both benefit from this overlap; train/validation/test exclusion here is by exact text only ([template-similarity table](docs/results.md#template-similarity)).
- **No local GPU or quantization comparison.** Local runs are CPU only (Ollama); the RTX 3060 / llama.cpp CUDA benchmarks and a Q4_K_M vs Q5_K_M vs Q8_0 comparison were not run. The larger models were evaluated with vLLM on Kaggle 2x T4.
- **HITL time savings are a model, not a measurement.** Assumed timings, 50 sentences, 3B Q4 pre-labels; no timed human study.
- **Entity-free sets are partly LLM-audited.** The Wikipedia-derived sets have an estimated 2 to 5% label noise (LLM judgement, not human ground truth).
- **QLoRA weights are not released.** The corpus builder and Kaggle kernels are included ([details](docs/results.md#6-qlora-fine-tune-of-qwen25-3b)).

## Related projects

- [azerbaijani-pii](https://github.com/KazimMammadli/azerbaijani-pii): personal-data (PII) detection and masking for Azerbaijani text: synthetic-data generator, GLiNER fine-tuning, rule layer and leakage evaluation. Weights not released.
- [azerbaijani-ner](https://github.com/KazimMammadli/azerbaijani-ner): Azerbaijani Named Entity Recognition: WikiANN leakage audit, leak-free group re-split, word-level IOB2 CRF, and multi-domain benchmarks. Weights not released. Source of the gold re-split used for the QLoRA corpus.

## Citation

See [CITATION.cff](CITATION.cff), or:

```bibtex
@software{mammadli_az_llm_extractor,
  author  = {Mammadli, Kazim},
  title   = {az-llm-extractor: Azerbaijani PER/ORG/LOC extraction with LLMs},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/KazimMammadli/az-llm-extractor},
  license = {MIT}
}
```

## Contributing and license

See [CONTRIBUTING.md](CONTRIBUTING.md). Released under the [MIT License](LICENSE).
