# Results

Detailed experiment tables for az-llm-extractor. The short version is in the [README](../README.md#results-at-a-glance); terms (v1/v2/v3, knn_mixed, tau, entity-free FP rate, grounding) are defined in its [glossary](../README.md#glossary).

Every number below is copied from a file in `reports/`; raw per-run reports and per-sentence predictions are in `reports/runs/` (see [`reports/runs/README.md`](../reports/runs/README.md) for the file-name glossary). Re-derive them with `python -m src.verify_predictions reports/runs/extract_vllm-*.json`; all 86 `extract_vllm-*.json` reports pass (see [Verification](#verification)).

## Contents

1. [Setup and metrics](#1-setup-and-metrics)
2. [Model size and quantization with the first prompt](#2-model-size-and-quantization-with-the-first-prompt)
3. [Prompt v2: annotation conventions and kNN shots](#3-prompt-v2-annotation-conventions-and-knn-shots)
4. [Entity-free text: prompt v3, knn_mixed, lowercase filter](#4-entity-free-text-prompt-v3-knn_mixed-lowercase-filter)
5. [14B model and per-entity confidence threshold](#5-14b-model-and-per-entity-confidence-threshold)
6. [QLoRA fine-tune of Qwen2.5-3B](#6-qlora-fine-tune-of-qwen25-3b)
7. [Human-in-the-loop pre-labels](#7-human-in-the-loop-pre-labels)
8. [Local CPU runs and vLLM throughput](#8-local-cpu-runs-and-vllm-throughput)
9. [Error analysis](#9-error-analysis)
10. [Verification](#10-verification)
11. [Not done](#11-not-done)
12. [Fedora / Podman note](#12-fedora--podman-note)

## 1. Setup and metrics

- **Data.** WikiANN `az` (silver labels, `PER` / `ORG` / `LOC`): `train` n=10,000, `validation` n=1,000 (`data_sha256: 2ae4aab02306d4cdab6686470de5cef0c3058492c33db33dbc855146fe24b9f4`), `test` n=1,000 (`data_sha256: 34b0e6ac2de82beb730b2e8734b8f7eb43cddc535666cb81242e34b7a23473a1`). The test split has 955 unique sentences (45 duplicates) and 91 `"İSTİQAMƏTLƏNDİRMƏ"` (redirect) sentences.
- **Entity-free sets.** Sentences without any person, organization or place name, used to measure false positives. Wikipedia (`wikimedia/wikipedia`, `20231101.az`) filtered by a capitalization rule, plus hand-written everyday sentences: pool 3,000 Wikipedia sentences, validation 200 + 45, test 200 + 45 (n=245 each). Pool, validation and test are article-disjoint (`reports/negatives_manifest.json`). An LLM-judged audit of 60 Wikipedia sentences found 1 clear entity (1.7%) and at most 3 including borderline cases (5.0%) (`reports/negatives_audit.md`); this is an LLM estimate, not human ground truth. WikiANN `az` train itself has no entity-free sentence (`zero_entity_sentences = 0` of 10,000, `reports/conventions_train_stats.json`).
- **Metrics.** Strict entity-level micro F1 (`seqeval`, IOB2) on the original whitespace tokens, 95% bootstrap CI over sentences. Entity-free false-positive (FP) rate = share of entity-free sentences with at least one predicted entity, with a Wilson 95% CI. Decoding is greedy (`temperature` 0).
- **Protocol.** Prompts, shot counts, filters and thresholds were chosen on `validation` and written to `reports/selection_*.json` (or `reports/lowercase_rule_preregistration.md`) before the matching `test` run. The lowercase rule itself was inspired by validation errors, so its validation gain is in-sample; the test run is the out-of-sample check.
- **Schema validity.** Guided JSON decoding gives a schema validity of 1.0 in 78 of the 87 `extract_*.json` reports. The other 9 contain one truncated output each (0.999 for the 14B model on n=1,000; 0.9959 for the 3B model on the n=245 entity-free test set).

### Headline table

| System | WikiANN az test F1 (95% CI) | Entity-free FP rate (test, n=245) |
|---|---:|---:|
| Qwen2.5-7B FP16, first 2-shot prompt (v1) | 0.6096 [0.5815, 0.6386] | not measured |
| Qwen2.5-7B FP16, v3 + knn_mixed (k=16) + lowercase filter | 0.8611 [0.8414, 0.8809] | 0.0531 (13/245) |
| Qwen2.5-14B AWQ, same + tau=0.97 (selected on validation) | 0.8563 [0.8356, 0.8757] | 0.0327 (8/245) |
| Qwen2.5-3B FP16, v3 + knn_mixed (k=8) + lowercase filter | 0.8230 [0.8, 0.8442] | 0.1755 (43/245) |
| Qwen2.5-3B QLoRA fine-tune on WikiANN train | 0.879 [0.8598, 0.898] | 0.0286 (7/245) |
| Qwen2.5-3B QLoRA, two annotation modes | 0.8371 [0.815, 0.8563] | 0.0163 (4/245) |
| Earlier fine-tuned XLM-RoBERTa-base (same WikiANN test) | 0.8822 | not measured |

The 7B row appears in two runs of the same configuration: 0.8608 (first run, used in the lowercase-filter table in section 4) and 0.8611 (second run that also stored logprobs, used in the confidence tables in section 5). The headline uses the second run so that the 7B and 14B rows come from the same pipeline; entity-free FP rate is 0.0531 in both.

## 2. Model size and quantization with the first prompt

Prompt v1 (two fixed WikiANN `train` examples, identical for every model), Pydantic schema, span aligner and metrics as in the code; Kaggle 2x Tesla T4, `vllm==0.14.0`, notebook `notebooks/kaggle_extraction_eval.ipynb`, evaluator `src/vllm_eval.py`, all 1,000 test sentences. All three runs have `request_error_count = 0` and `truncated_count = 0`.

| Model | Quant | TP | Micro F1 (95% CI) | P | R | PER / ORG / LOC F1 | Grounding | Batch wall / throughput |
|---|---|---:|---:|---:|---:|---|---:|---:|
| Qwen2.5-3B-Instruct | fp16 | 1 | **0.4296** [0.394, 0.4632] | 0.4950 | 0.3794 | 0.4800 / 0.2996 / 0.4644 | 0.9457 | 34.49 s / 715.17 tok/s |
| Qwen2.5-7B-Instruct-AWQ | awq | 1 | **0.5712** [0.5413, 0.5998] | 0.5675 | 0.5750 | 0.6483 / 0.4060 / 0.6002 | 0.9604 | 143.03 s / 207.59 tok/s |
| Qwen2.5-7B-Instruct | fp16 | 2 | **0.6096** [0.5815, 0.6386] | 0.6257 | 0.5943 | 0.6859 / 0.4643 / 0.6334 | 0.9662 | 53.04 s / 530.48 tok/s |

Controlled comparisons (same prompt and runtime, n=1,000):

- 3B FP16 to 7B FP16: micro F1 +0.1800 (0.4296 to 0.6096); missed entities drop from 473 to 249 (`reports/runs/extract_vllm-qwen2.5-7b-fp16_n1000.json`: correct=769, wrong_type=68, boundary=154, boundary_and_type=54, missed=249, spurious=184).
- 7B AWQ to 7B FP16: +0.0384 (0.5712 to 0.6096). The bootstrap CIs overlap, so this gap is not established at n=1,000.
- Throughput is not comparable across rows: 7B AWQ ran on one T4 (`TP=1`) and 7B FP16 on two (`TP=2`).

Subset of 100 sentences (same `seed=42` sample), including the local CPU run:

| Model | Runtime / quant | Micro F1 (95% CI) | P | R | PER / ORG / LOC F1 |
|---|---|---:|---:|---:|---|
| `qwen2.5-3b-q4` | Ollama CPU / Q4_K_M | **0.2888** | 0.2564 | 0.3306 | 0.3368 / 0.1250 / 0.4186 |
| `vllm-qwen2.5-3b-fp16` | vLLM / fp16 (TP=1) | **0.3909** [0.2996, 0.4932] | 0.4343 | 0.3554 | 0.5600 / 0.3158 / 0.2955 |
| `vllm-qwen2.5-7b-awq` | vLLM / awq (TP=1) | **0.6224** [0.5362, 0.7027] | 0.6250 | 0.6198 | 0.7595 / 0.5517 / 0.5577 |
| `vllm-qwen2.5-7b-fp16` | vLLM / fp16 (TP=2) | **0.6407** [0.5455, 0.7281] | 0.6727 | 0.6116 | 0.7407 / 0.6230 / 0.5618 |

The local row used an earlier 2-shot prompt, a different runtime and 4-bit weights at once, so it is not comparable to the later prompt results.

## 3. Prompt v2: annotation conventions and kNN shots

Notebook `notebooks/kaggle_prompt_tuning.ipynb` on Kaggle 2x T4. v2 adds WikiANN `az` annotation conventions derived only from `train` (`scripts/derive_conventions.py`, `reports/conventions_train_stats.json`) and few-shot examples retrieved by TF-IDF similarity (kNN) from a `train`-only pool; any pool sentence whose text appears in validation or test is excluded. `src.select_config` picked the highest validation micro F1 (ties: fewer shots, then no redirect rule) and wrote `reports/selection_vllm-7b-fp16.json` before the test split was evaluated. The redirect rule (`-redir` rows) rewrites `"İSTİQAMƏTLƏNDİRMƏ <title>"` sentences to one span over the title.

### Validation (Qwen2.5-7B FP16, TP=2, n=1,000)

| Config | Redirect rule | Micro F1 (95% CI) | P | R | PER / ORG / LOC F1 | Mean prompt tokens |
|---|---|---:|---:|---:|---|---:|
| `v1` | no | 0.6197 [0.5892, 0.6475] | 0.6233 | 0.6162 | 0.6999 / 0.4474 / 0.6522 | 384.9 |
| `v1-redir` | yes | 0.6542 [0.6253, 0.681] | 0.6590 | 0.6495 | 0.7200 / 0.5368 / 0.6710 | 384.9 |
| `v2-static-k8` | no | 0.7209 [0.6934, 0.7453] | 0.7313 | 0.7108 | 0.8253 / 0.5875 / 0.7200 | 1204.9 |
| `v2-static-k8-redir` | yes | 0.7224 [0.6945, 0.747] | 0.7319 | 0.7131 | 0.8253 / 0.5942 / 0.7200 | 1204.9 |
| `v2-knn-k8` | no | 0.8665 [0.8469, 0.8836] | 0.8610 | 0.8721 | 0.8764 / 0.8229 / 0.8862 | 1076.8 |
| `v2-knn-k8-redir` | yes | 0.8665 [0.8469, 0.8836] | 0.8610 | 0.8721 | 0.8764 / 0.8229 / 0.8862 | 1076.8 |
| **`v2-knn-k16` (selected)** | no | 0.8764 [0.8577, 0.8937] | 0.8754 | 0.8774 | 0.8883 / 0.8324 / 0.8952 | 1601.0 |
| `v2-knn-k16-redir` | yes | 0.8764 [0.8577, 0.8937] | 0.8754 | 0.8774 | 0.8883 / 0.8324 / 0.8952 | 1601.0 |

`v2-knn-k16` and `v2-knn-k16-redir` tie at 0.8764; the no-redirect variant is chosen by the tie-break.

### Test (v2-knn-k16 against v1, n=1,000)

| Model | Quant | TP | v1 test F1 | v2-knn-k16 test F1 (95% CI) | Delta | P | R | PER / ORG / LOC F1 | with redirect rule |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| Qwen2.5-3B-Instruct | fp16 | 1 | 0.4296 | **0.8257** [0.8026, 0.8464] | +0.3961 | 0.8083 | 0.8439 | 0.8472 / 0.7874 / 0.8365 | 0.8257 [0.8026, 0.8464] |
| Qwen2.5-7B-Instruct-AWQ | awq | 1 | 0.5712 | **0.8569** [0.8359, 0.8761] | +0.2857 | 0.8314 | 0.8841 | 0.8863 / 0.8215 / 0.8582 | 0.8599 [0.8394, 0.8789] |
| Qwen2.5-7B-Instruct | fp16 | 2 | 0.6096 | **0.8592** [0.8387, 0.8779] | +0.2496 | 0.8441 | 0.8748 | 0.8794 / 0.8160 / 0.8739 | 0.8604 [0.8399, 0.8786] |

All runs: schema validity 1.0, `request_error_count = 0`, `truncated_count = 0`, mean prompt length 1581.2 tokens.

On the full test set, the earlier fine-tuned XLM-RoBERTa-base (0.8822) is still above the best prompt-only v2 result (7B FP16, 0.8592 [0.8387, 0.8779]); the gap shrank from 0.27 to 0.02. The external `f1_dedup = 0.8456` uses a deduplication defined in the azerbaijani-ner project and is not comparable. On a subset of 808 test sentences that removes sentences also present in train and duplicates, 7B FP16 v2 scores 0.8537 (v1: 0.6425).

### Template similarity

Test sentences bucketed by maximum TF-IDF similarity to the `train` pool (7B FP16, strict F1, v1 and v2-knn-k16):

| Max similarity to train pool | n | v1 | v2-knn-k16 |
|---|---:|---:|---:|
| < 0.50 (no close train example) | 583 | 0.6359 | **0.8045** |
| 0.50 to 0.70 | 219 | 0.5968 | 0.9126 |
| 0.70 to 0.85 | 118 | 0.5812 | 0.9593 |
| >= 0.85 (near-template) | 80 | 0.5100 | 0.9500 |

The gain is largest on near-template sentences, but it is also +0.17 on the 583 sentences without a close train example. Retrieved shots use the same train supervision a fine-tuned model learns from. Exclusion of validation/test texts is by exact match only, so WikiANN template near-duplicates still help every WikiANN number in this repository (see [Limitations](../README.md#limitations)).

## 4. Entity-free text: prompt v3, knn_mixed, lowercase filter

With v2, the model is told that nearly every sentence has an entity, and WikiANN `train` has no entity-free sentence. The fix uses no extra training:

- **Prompt v3** says many sentences contain no entity and common nouns are never entities on their own.
- **knn_mixed** retrieves shots from WikiANN `train` plus an entity-free pool, so an entity-free input gets entity-free examples (`{"entities": []}`). `knn_plus_neg` (the k-1 most similar positive examples plus the single most similar entity-free example) was also tried.
- **Selection** (`src.select_config --objective fp_constrained`, `reports/selection_neg_vllm-3b-fp16.json`): lowest validation FP rate subject to WikiANN validation F1 >= v2 baseline minus 0.01. Chosen on the 3B model: `v3-knn_mixed`. The same configuration was then applied to the 7B model.

Notebook: `notebooks/kaggle_negatives.ipynb`.

### Validation (3B FP16, k=8; WikiANN n=1,000, entity-free n=245)

| Config | WikiANN F1 (95% CI) | Entity-free FP rate (95% CI) |
|---|---:|---:|
| `v2-knn` | 0.8192 [0.7965, 0.84] | 0.6082 [0.5458, 0.6672] |
| `v3-knn` | 0.8212 [0.7977, 0.8422] | 0.5061 [0.4439, 0.5681] |
| `v3-knn_plus_neg` | 0.8265 [0.8046, 0.8464] | 0.5102 [0.4479, 0.5722] |
| `v3-knn_mixed` (selected) | 0.8243 [0.8027, 0.8453] | 0.3878 [0.3289, 0.4501] |

### Test (WikiANN n=1,000; entity-free n=245)

| Model | Prompt | WikiANN F1 (95% CI) | Entity-free FP rate (95% CI) | FP, Wikipedia | FP, hand-written |
|---|---|---:|---:|---:|---:|
| 3B FP16, k=8 | v2 | 0.8218 [0.8005, 0.8431] | **0.5429** [0.4803, 0.6041] | 0.57 (114/200) | 0.4222 (19/45) |
| 3B FP16, k=8 | v3 + knn_mixed | 0.8174 [0.7945, 0.8388] | **0.3429** [0.2863, 0.4043] | 0.365 (73/200) | 0.2444 (11/45) |
| 7B FP16, k=16 | v2 | 0.8592 [0.8387, 0.8779] | **0.3918** [0.3328, 0.4542] | 0.45 (90/200) | 0.1333 (6/45) |
| 7B FP16, k=16 | v3 + knn_mixed | 0.8575 [0.8376, 0.8779] | **0.1592** [0.1187, 0.2102] | 0.19 (38/200) | 0.0222 (1/45) |

WikiANN F1 is essentially unchanged (within the CIs) while the entity-free FP rate falls from 0.5429 to 0.3429 (3B) and from 0.3918 to 0.1592 (7B). The 7B v3 model tags an entity in 1 of 45 hand-written sentences. The 7B v2 test run was repeated once and reproduced 0.8592 exactly.

### Lowercase-start filter

Rule (`src/postprocess.py`, pre-registered in `reports/lowercase_rule_preregistration.md` before it was applied to test): drop every predicted entity whose first token starts with a lowercase letter. Azerbaijani proper names are capitalized; only 51 of 12,925 train gold spans (0.395%) start lowercase, mostly label noise. All four pre-registered test configurations are reported:

| Config (test) | WikiANN F1 before -> after (95% CI after) | Entity-free FP rate before -> after |
|---|---:|---:|
| 3B FP16, k=8, v2 | 0.8218 -> **0.8263** [0.8052, 0.8469] | 0.5429 -> **0.2816** |
| 3B FP16, k=8, v3 + knn_mixed | 0.8174 -> **0.8230** [0.8, 0.8442] | 0.3429 -> **0.1755** |
| 7B FP16, k=16, v2 | 0.8592 -> **0.8640** [0.8439, 0.8824] | 0.3918 -> **0.1837** |
| 7B FP16, k=16, v3 + knn_mixed | 0.8575 -> **0.8608** [0.8411, 0.8805] | 0.1592 -> **0.0531** |

The filter raises F1 slightly (+0.0033 to +0.0056) and cuts entity-free false positives by roughly half or more, out of sample.

## 5. 14B model and per-entity confidence threshold

Notebooks: `notebooks/kaggle_confidence_threshold.ipynb` (7B), `notebooks/kaggle_confidence_14b_validation.ipynb` and `notebooks/kaggle_confidence_14b_test.ipynb` (14B).

- **Confidence.** For every predicted entity, `conf = exp(mean raw logprob)` over the generated tokens of its text and type string values (`src/confidence.py`; vLLM raw logprobs, before temperature and grammar mask). It was reconstructed for 1000 of 1000 validation and test records.
- **Threshold tau.** After the lowercase filter, spans with `conf < tau` are dropped (`scripts/sweep_conf.py`, `scripts/apply_conf_threshold.py`).
- **Pre-registered selection** (`conf_select`, `reports/selection_confidence.json`): over the 7B and 14B validation sweeps, the lowest entity-free FP rate subject to WikiANN validation F1 >= 0.8726 (the 7B v3 lowercase-filter baseline 0.8776 minus 0.005). Selected: **Qwen2.5-14B-Instruct-AWQ with tau=0.97** (validation F1 0.8777, FP rate 0.0449), before any 14B test run. The 14B model runs on 2x T4 with a reduced `max_num_seqs` (64) so the logprob sampler warm-up fits in memory.

Test results (v3 + knn_mixed, k=16):

| Test config (v3 + knn_mixed, k=16) | WikiANN F1 (95% CI) | P | R | Entity-free FP rate (95% CI) | FP sentences |
|---|---:|---:|---:|---:|---:|
| 7B FP16, lowercase filter (no threshold) | 0.8611 [0.8414, 0.8809] | 0.8598 | 0.8624 | 0.0531 [0.0313, 0.0887] | 13/245 |
| 7B FP16, lowercase filter + tau=0.85 | 0.8616 [0.8416, 0.8812] | 0.8622 | 0.8609 | 0.0531 [0.0313, 0.0887] | 13/245 |
| 14B AWQ, lowercase filter (no threshold) | 0.8605 [0.8387, 0.8801] | 0.8467 | 0.8748 | 0.0612 [0.0375, 0.0985] | 15/245 |
| **14B AWQ, lowercase filter + tau=0.97 (selected)** | 0.8563 [0.8356, 0.8757] | 0.8801 | 0.8338 | 0.0327 [0.0166, 0.0631] | 8/245 |

- Scaling 7B to 14B gives no WikiANN F1 gain on test (0.8611 vs 0.8605). The calibrated threshold roughly halves the 14B FP rate (0.0612 to 0.0327) for -0.0042 F1 (0.8605 to 0.8563). The 14B runs have schema validity 0.999 (one truncated output in 1,000).
- Confidence ranks errors (7B validation): AUC 0.81. Reviewing the lowest-confidence 10% of entities catches 37% of all errors (random: 10%); the lowest 20% catches 63% (random: 20%). Source: the entity confidences in `reports/runs/predictions_vllm-7b-fp16-v3-knn_mixed-k16-lc_validation_n1000.jsonl`; a re-check that counts an entity as correct only when its exact span and type are in gold gives AUC 0.82, 39% and 65%.
- Practical choice: 7B with the lowercase filter for the best F1 at half the model size; 14B AWQ with tau=0.97 when false alarms on entity-free text matter most.

Validation sweeps (tau = 0 is the lowercase filter alone), `reports/runs/conf_sweep_vllm-7b-fp16.md` and `reports/runs/conf_sweep_vllm-14b-awq.md`:

**Qwen2.5-7B-Instruct FP16 (validation)**

| tau | WikiANN F1 (95% CI) | P | R | Entity-free FP rate (95% CI) |
|---:|---:|---:|---:|---:|
| 0 | 0.8776 [0.8597, 0.8943] | 0.8816 | 0.8736 | 0.0612 [0.0375, 0.0985] |
| 0.8 | 0.8777 [0.8598, 0.8948] | 0.8834 | 0.8721 | 0.0612 [0.0375, 0.0985] |
| 0.85 | 0.8780 [0.8607, 0.8951] | 0.8847 | 0.8713 | 0.0571 [0.0343, 0.0936] |
| 0.9 | 0.8741 [0.8558, 0.891] | 0.8864 | 0.8622 | 0.0571 [0.0343, 0.0936] |
| 0.95 | 0.8685 [0.8497, 0.8866] | 0.8961 | 0.8425 | 0.0490 [0.0282, 0.0836] |
| 0.97 | 0.8655 [0.8471, 0.8835] | 0.9064 | 0.8282 | 0.0449 [0.0253, 0.0786] |
| 0.99 | 0.8524 [0.834, 0.87] | 0.9326 | 0.7850 | 0.0245 [0.0113, 0.0524] |

**Qwen2.5-14B-Instruct AWQ (validation)**

| tau | WikiANN F1 (95% CI) | P | R | Entity-free FP rate (95% CI) |
|---:|---:|---:|---:|---:|
| 0 | 0.8811 [0.8636, 0.8981] | 0.8735 | 0.8887 | 0.0857 [0.0567, 0.1275] |
| 0.8 | 0.8811 [0.8636, 0.8981] | 0.8735 | 0.8887 | 0.0857 [0.0567, 0.1275] |
| 0.85 | 0.8810 [0.8635, 0.8985] | 0.8741 | 0.8880 | 0.0816 [0.0535, 0.1227] |
| 0.9 | 0.8809 [0.8635, 0.8984] | 0.8770 | 0.8849 | 0.0735 [0.047, 0.1131] |
| 0.95 | 0.8828 [0.8652, 0.8997] | 0.8963 | 0.8698 | 0.0571 [0.0343, 0.0936] |
| 0.97 | 0.8777 [0.8609, 0.8945] | 0.9038 | 0.8531 | 0.0449 [0.0253, 0.0786] |
| 0.99 | 0.8659 [0.8483, 0.8833] | 0.9251 | 0.8138 | 0.0327 [0.0166, 0.0631] |

## 6. QLoRA fine-tune of Qwen2.5-3B

Two parameter-efficient fine-tunes of `Qwen/Qwen2.5-3B-Instruct`, trained on a Kaggle T4 GPU with the kernels in this repository. Weights are not released.

Shared setup: 4-bit NF4 base with double quantization, LoRA r=16, alpha=32, dropout 0.05 on all attention and MLP projections, learning rate 2e-4 (cosine), effective batch 16, 8-bit paged AdamW, greedy decoding at evaluation. The target is the same JSON the prompt-based models emit (`{"entities": [...]}`). Every training sentence whose text equals a validation or test sentence (WikiANN, entity-free, and for the two-mode run also gold) is dropped; this is an exact-match filter only.

Kaggle setup: build the private source dataset with `python kaggle/build_qlora_dataset.py <out-dir> --variant wikiann|two-mode` (set `KAGGLE_USERNAME` or pass `--kaggle-user`), then push the matching kernel; kernel metadata uses `YOUR_KAGGLE_USERNAME` placeholders. `kaggle/kernels/gguf-export` merges a trained adapter into the base model and exports a `Q4_K_M` GGUF for Ollama.

### 6.1 WikiANN fine-tune (`kaggle/kernels/qlora-wikiann`)

Training data: WikiANN `az` train (9,005 sentences after exclusion) plus 2,000 entity-free Wikipedia sentences from the negative pool; the user prompt is the plain sentence, as in the prompt-based runs. Two epochs (12,480.5 s); the epoch is picked on validation (micro F1, with a small penalty only if the entity-free FP rate exceeds 5%), then test is run once. Numbers: `reports/qlora_wikiann_eval.json`.

| Split / adapter | Micro F1 (95% CI) | P | R | PER / ORG / LOC F1 | Schema valid | Grounding | Entity-free FP rate (95% CI) |
|---|---:|---:|---:|---|---:|---:|---:|
| validation, epoch 1 | 0.8469 | 0.8459 | 0.8478 | 0.8707 / 0.7943 / 0.8625 | 0.999 | 0.991 | 0.0408 [0.0223, 0.0735] |
| validation, epoch 2 (selected) | 0.8775 | 0.8846 | 0.8706 | 0.8917 / 0.8438 / 0.8887 | 0.999 | 0.9969 | 0.0122 [0.0042, 0.0354] |
| **test, epoch 2** | **0.879** [0.8598, 0.898] | 0.871 | 0.8872 | 0.8878 / 0.8401 / 0.8993 | 1.0 | 0.9962 | **0.0286** [0.0139, 0.0578] |

Entity-free test: 3 of 200 Wikipedia sentences and 4 of 45 hand-written sentences get a false entity.

### 6.2 Two annotation modes (`kaggle/kernels/qlora-two-mode`)

The azerbaijani-ner gold labels and the WikiANN silver labels follow different conventions, so this run trains on both and tells the model which one to use with `[MODE: GOLD]` or `[MODE: WIKIANN]` in the prompt. Corpus (`scripts/build_qlora_corpus.py`, needs `--gold-dir` = the `data/resplit` folder of [azerbaijani-ner](https://github.com/KazimMammadli/azerbaijani-ner), or `AZ_NER_GOLD_DIR`):

- `GOLD` rows: human-corrected gold train sentences, up to 2,500 entity-free Wikipedia sentences and synthetic office-style entity-free sentences (headers, roles, memo notes; up to 500 generated, seed 42).
- `WIKIANN` rows: WikiANN `az` train, 1,000 further entity-free pool sentences and 200 of the synthetic office sentences.

One epoch, maximum 384 tokens (11,174.9 s). Validation is reported, then test is run once. Numbers: `reports/qlora_two_mode_eval.json`.

Validation: gold-style F1 0.8813 (n=1,676), WikiANN-style F1 0.8462 (n=1,000), entity-free FP rate 0.0082 [0.0022, 0.0293] (2/245).

| Test set | Micro F1 (95% CI) | P | R | PER / ORG / LOC F1 | Schema valid | Grounding |
|---|---:|---:|---:|---|---:|---:|
| azerbaijani-ner gold test (n=1,677) | **0.8791** [0.866, 0.8915] | 0.8757 | 0.8826 | 0.8747 / 0.6809 / 0.9075 | 1.0 | 0.9965 |
| WikiANN az test (n=1,000) | **0.8371** [0.815, 0.8563] | 0.8246 | 0.8501 | 0.8499 / 0.739 / 0.8939 | 1.0 | 0.9963 |

Entity-free test FP rate: **0.0163** [0.0064, 0.0412] (4/245: 2 of 200 Wikipedia sentences, 2 of 45 hand-written sentences).

### How to read the fine-tune results

- **Same size:** on WikiANN test the WikiANN fine-tune (0.879) is well above 3B prompting (0.8230 with v3 + knn_mixed + lowercase filter) and has about a sixth of its entity-free FP rate (0.0286 against 0.1755).
- **Larger models:** it is also above the 7B and 14B prompt setups (0.8611, 0.8563), but the CIs overlap, so that difference is not established. It needs no retrieval pool and no filter at inference.
- **Two modes:** learning the gold convention costs WikiANN F1 (0.8371) but gives 0.8791 on the human-corrected gold test and the lowest entity-free FP rate (0.0163). The azerbaijani-ner encoder (xlm-roberta-large + CRF) reports 0.9211 on its gold test; ORG is the main gap here (0.6809).
- **Template overlap:** WikiANN `test` shares sentence templates with `train` (azerbaijani-ner found 19.1% exact and 44.0% template duplicates, and silver labels reach only 80.5% F1 against human gold). Exclusion is by exact text only, so WikiANN scores of both kNN prompting and fine-tuning are helped by templates (see the [template-similarity table](#template-similarity)).

## 7. Human-in-the-loop pre-labels

`src/hitl.py` exports Label Studio pre-annotations (NFC character offsets; labeling config `labelstudio_config.xml`) and compares them with gold using strict one-to-one span matching (`reports/hitl_summary.json`, `reports/hitl_labelstudio_prelabels.json`). Sample: 50 sentences pre-labeled by the local 3B Q4 model, so the numbers show the export and the review model, not the benefit with the 7B or 14B models.

- Micro F1 0.2917 (95% bootstrap CI [0.1806, 0.4]); 61 gold spans, 83 predicted spans.
- Exact span acceptance rate 0.253 (21/83); exact gold recall 0.3443 (21/61).
- One-to-one breakdown (gold side): correct 21, wrong_type 10, boundary 15, boundary_and_type 4, missed 11 (sum 61). Predicted side: correct 21, wrong_type 10, boundary 15, boundary_and_type 4, spurious 33 (sum 83).
- **Time-saved model** (assumed timings: 8.0 s manual per span, 1.5 s to accept, 5.0 s to fix a prediction, 8.0 s to add a missed span; **not a timed human study**): 429.5 s with pre-labels against 488.0 s manually, 12.0% saved. Sensitivity to the fix time: 3 s gives 37.4% (305.5 s), 5 s gives 12.0% (429.5 s), 6 s gives -0.7% (491.5 s), 8 s gives -26.1% (615.5 s).
- With confidence scores (section 5), reviewers can start with the lowest-confidence entities first.

## 8. Local CPU runs and vLLM throughput

### Local context-length benchmark (`qwen2.5-3b-q4`, Ollama 0.12.11, CPU)

`reports/ollama_context_bench.json`: one run per point, 66-token prompt, 128 generated tokens, `num_ctx` varied without filling the KV cache; the reported `vram_mb` of 12 is idle desktop GPU memory while inference ran on the CPU.

| num_ctx | Prompt tok/s | Eval tok/s | Total latency (128 generated tokens) |
|---:|---:|---:|---:|
| 1024 | 1138.7 | 17.62 | 7531.55 ms |
| 2048 | 1144.4 | 17.2 | 7712.43 ms |
| 4096 | 1093.16 | 16.76 | 7916.78 ms |
| 8192 | 1037.72 | 17.42 | 7622.44 ms |

With a 66-token prompt, `num_ctx` between 1024 and 8192 shows no measurable throughput effect (16.76 to 17.62 tok/s is run-to-run noise).

### vLLM throughput on 2x Tesla T4

`reports/vllm_benchmark_results.json`; `vllm==0.14.0`, `TRITON_ATTN` backend, `max_model_len=2048`, `max_tokens=128`, one run per batch size, 2-prompt warmup, 32 prompts sharing a common prefix with prefix caching and no chat template (`notebooks/kaggle_vllm_benchmark.ipynb` does not keep cell outputs; the JSON is the record).

| Model | Quant | TP | Batch size | Batch wall time (s) | Throughput (tok/s) | Per-GPU throughput (tok/s) | Reserved VRAM per GPU |
|---|---|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen2.5-7B-Instruct-AWQ` | awq | 1 | 1 | 32.067 | 3.99 | 3.99 | 14.26 GB |
| `Qwen/Qwen2.5-7B-Instruct-AWQ` | awq | 1 | 4 | 32.258 | 15.87 | 15.87 | 14.26 GB |
| `Qwen/Qwen2.5-7B-Instruct-AWQ` | awq | 1 | 8 | 32.103 | 31.9 | 31.9 | 14.26 GB |
| `Qwen/Qwen2.5-7B-Instruct-AWQ` | awq | 1 | 16 | 32.922 | 62.21 | 62.21 | 14.26 GB |
| `Qwen/Qwen2.5-7B-Instruct-AWQ` | awq | 1 | 32 | 33.778 | 121.26 | 121.26 | 14.26 GB |
| `Qwen/Qwen2.5-7B-Instruct` | fp16 | 2 | 1 | 5.112 | 25.04 | 12.52 | 14.07 GB |
| `Qwen/Qwen2.5-7B-Instruct` | fp16 | 2 | 4 | 4.427 | 115.66 | 57.83 | 14.07 GB |
| `Qwen/Qwen2.5-7B-Instruct` | fp16 | 2 | 8 | 4.646 | 220.4 | 110.2 | 14.07 GB |
| `Qwen/Qwen2.5-7B-Instruct` | fp16 | 2 | 16 | 5.129 | 399.31 | 199.66 | 14.07 GB |
| `Qwen/Qwen2.5-7B-Instruct` | fp16 | 2 | 32 | 6.674 | 613.72 | 306.86 | 14.07 GB |

- Batching from 1 to 32 raises throughput 30.4x for AWQ (3.99 to 121.26 tok/s) and 24.5x for FP16 (25.04 to 613.72 tok/s). FP16 7B (about 15.2 GB of weights) does not fit on one 16 GB T4, so it needs `TP=2`; its total throughput is about 5x AWQ `TP=1` and about 2.5x per GPU.
- AWQ is slower here (about 250 ms per step). The cause was not profiled. `awq_marlin` needs compute capability 8.0 or higher, so it is unavailable on the Turing T4 regardless of settings. Unverified hypotheses: AWQ dequantization overhead on Turing, interaction with the `TRITON_ATTN` backend, or an eager-mode fallback; vLLM logs were not saved.
- Time to first token and per-request latency were not measured; the table reports batch wall time only.
- FlashInfer JIT compilation failed with `ninja` errors on Kaggle, so `VLLM_ATTENTION_BACKEND=TRITON_ATTN` was set (observed interactively; logs not saved).

## 9. Error analysis

- **Local 3B Q4, 100 sentences, first prompt** (`reports/runs/extract_qwen2.5-3b-q4_n100.json`): correct 40, wrong_type 16, boundary 23, boundary_and_type 13, missed 29, spurious 39. This breakdown comes from an earlier gold-centric matcher (split or merged predictions could go uncounted), so it is not comparable to the one-to-one breakdowns in sections 2 and 7; strict `seqeval` P/R/F1 are unaffected. The model over-predicts (39 spurious against 40 correct), splits long organization names, and confuses types (for example a place name tagged as a person).
- **Silver-label noise.** WikiANN labels are partly automatic: for example `"Üzeyir Hacıbəyovun"` is labeled `ORG` in WikiANN while the models predict `PER`. This limits attainable F1 and is why 7B and 14B reach about the same score.
- **Fine-tunes.** ORG is the weakest type in both runs (WikiANN fine-tune 0.8401 on WikiANN; two-mode run 0.6809 on gold and 0.739 on WikiANN; `reports/qlora_wikiann_eval.json`, `reports/qlora_two_mode_eval.json`).

## 10. Verification

`python -m src.verify_predictions` re-derives each report from its per-sentence predictions (it needs the cached WikiANN / entity-free data from the Quick start): F1, bootstrap CI, error breakdown, FP rates, and, for post-processed reports, that every filtered prediction equals the rule applied to the stored unfiltered one. Run over the whole directory it reports OK for all 86 `reports/runs/extract_vllm-*.json` files. The local Ollama report (`extract_qwen2.5-3b-q4_n100.json`) stores only 10 per-sentence examples and cannot be re-derived.

```bash
python -m src.verify_predictions reports/runs/extract_vllm-*.json
# OK   reports/runs/extract_vllm-qwen2.5-7b-fp16_n1000.json: split=test F1=0.6096 n=1000
```

## 11. Not done

- **Local GPU and llama.cpp CUDA benchmarks (RTX 3060 6 GB).** The Fedora 44 Ollama (0.12.11) and llama.cpp (b6153) packages have no CUDA backend (`llama-bench` required `libhipblas.so.3`). The `llama-cpp-python` CUDA code in `src/runtime.py` and `src/bench_quant.py` was not run.
- **Local GGUF quantization comparison (Q4_K_M, Q5_K_M, Q8_0).** The Q5_K_M and Q8_0 downloads were throttled (about 20 to 47 KB/s) and cancelled, so no local quantization report exists. 7B extraction quality was evaluated with vLLM on Kaggle instead (section 2).
- **A timed human annotation study** for the HITL savings; only the assumed-timing model exists (section 7).
- **Released fine-tuned weights;** the QLoRA weights stay private (section 6).

## 12. Fedora / Podman note

If `docker.service` is disabled, enable it (`sudo systemctl enable --now docker`) or use rootless Podman: `systemctl --user start podman.socket && export DOCKER_HOST=unix:///run/user/$(id -u)/podman/podman.sock`. `docker-compose.yml` uses a fully qualified image name and `:z` SELinux mount labels.
