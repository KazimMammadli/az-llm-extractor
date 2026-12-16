# Lowercase-start span filter: pre-registration

Written before the rule is applied to any test-split report. Only train data and validation reports were used to define and check it.

## The rule (`lowercase_drop`, `src/postprocess.py`)

After the model output has been aligned to tokens (IOB2), drop every predicted entity span whose **first token starts with a lowercase letter**.

- `starts_lowercase(token)`: first character is alphabetic and lowercase. Azerbaijani letters count (`ı`, `ə`, `ö`, `ü`, `ç`, `ş`, `ğ` are lowercase; `İ`, `Ə`, ... are not). Digits, punctuation and the empty string give False.
- `drop_lowercase_spans(tokens, bio)` sets the tokens of each such span to `O` and returns the dropped `(text, type)` pairs. Pure and deterministic; no parameters.
- Nothing else changes: types, boundaries and all other spans are untouched. The redirect rule is not combined with it (`-redir` reports are not post-processed).

## Basis

WikiANN az **train gold** (n = 10,000 sentences): only **51 of 12,925 spans (0.395%)** start with a lowercase letter, and those are mostly label noise (e.g. `qapıçı`, `hücumçusu`). A predicted span that starts lowercase is therefore almost always a common noun wrongly tagged as an entity. The rule was fixed from these train statistics and from validation predictions before any use on test.

Caveat: the idea came from inspecting validation errors, so the validation gains below are in-sample for the rule's design (the rule itself has no tunable parameter). The test run is the out-of-sample check.

## Validation results (before / after), produced by `scripts/apply_postprocess.py`

All `-lc` reports were re-derived with the evaluation's own summary code (`src.extract.summarize_records`; `src.negatives.summarize_negatives` for entity-free sets) and pass `python -m src.verify_predictions` (which also checks that every `pred` equals the rule applied to `pred_before_lc`). Reports: `reports/runs/extract_<label>-<name>-lc_<split>_n<N>.json`. `-redir` reports were skipped. 95% CIs: bootstrap (F1) and Wilson (FP rate), as in the originals.

### WikiANN validation (n = 1,000)

| Config | F1 before (95% CI) | F1 after (95% CI) | dF1 | P before->after | R before->after | dropped spans |
|---|---|---|---:|---|---|---:|
| `3b-fp16-v2-knn` | 0.8192 [0.7965, 0.84] | 0.8302 [0.8085, 0.8493] | +0.0110 | 0.8069 -> 0.8293 | 0.8319 -> 0.8312 | 38 |
| `3b-fp16-v3-knn` | 0.8212 [0.7977, 0.8422] | 0.8301 [0.8082, 0.8493] | +0.0089 | 0.8202 -> 0.8391 | 0.8221 -> 0.8213 | 31 |
| `3b-fp16-v3-knn_mixed` | 0.8243 [0.8027, 0.8453] | 0.8341 [0.8136, 0.8543] | +0.0098 | 0.8212 -> 0.8425 | 0.8274 -> 0.8259 | 36 |
| `3b-fp16-v3-knn_plus_neg` | 0.8265 [0.8046, 0.8464] | 0.8352 [0.8143, 0.8546] | +0.0087 | 0.8255 -> 0.8456 | 0.8274 -> 0.8251 | 35 |
| `7b-fp16-v1` | 0.6197 [0.5892, 0.6475] | 0.6274 [0.5969, 0.6546] | +0.0077 | 0.6233 -> 0.6389 | 0.6162 -> 0.6162 | 32 |
| `7b-fp16-v2-knn-k16` | 0.8764 [0.8577, 0.8937] | 0.8780 [0.8595, 0.8951] | +0.0016 | 0.8754 -> 0.8817 | 0.8774 -> 0.8743 | 14 |
| `7b-fp16-v2-knn-k8` | 0.8665 [0.8469, 0.8836] | 0.8689 [0.8501, 0.8866] | +0.0024 | 0.8610 -> 0.8696 | 0.8721 -> 0.8683 | 19 |
| `7b-fp16-v2-static-k8` | 0.7209 [0.6934, 0.7453] | 0.7236 [0.6962, 0.7489] | +0.0027 | 0.7313 -> 0.7384 | 0.7108 -> 0.7093 | 15 |

### Entity-free validation (n = 245: 200 Wikipedia + 45 hand-written)

Only the 3B model was run on the entity-free validation set; there are no 7B entity-free validation reports.

| Config | FP rate before (95% CI) | FP rate after (95% CI) | FP entities/sentence before -> after | dropped spans |
|---|---|---|---|---:|
| `3b-fp16-v2-knn` | 0.6082 [0.5458, 0.6672] (149/245) | 0.3061 [0.2518, 0.3665] (75/245) | 0.7429 -> 0.3102 | 106 |
| `3b-fp16-v3-knn` | 0.5061 [0.4439, 0.5681] (124/245) | 0.2367 [0.1878, 0.2938] (58/245) | 0.6327 -> 0.2408 | 96 |
| `3b-fp16-v3-knn_mixed` | 0.3878 [0.3289, 0.4501] (95/245) | 0.1714 [0.1294, 0.2236] (42/245) | 0.4735 -> 0.1837 | 71 |
| `3b-fp16-v3-knn_plus_neg` | 0.5102 [0.4479, 0.5722] (125/245) | 0.2163 [0.1694, 0.2721] (53/245) | 0.6367 -> 0.2204 | 102 |

Notes:
- Models: `3b` = Qwen2.5-3B-Instruct FP16, k = 8 for v2/v3 configs; `7b` = Qwen2.5-7B-Instruct FP16 (k as in the config name).
- The filter changes WikiANN recall by at most about -0.003 and raises precision, so F1 rises by +0.002 to +0.011; the entity-free false-positive rate roughly halves for the 3B configs.
- `7b-fp16-v3-knn_mixed-k16` has **no validation run**: only the 3B model was used for config selection, and the 7B v3 config was run on test only. Its row cannot be given here.
- `grounding_rate` and `raw_predicted_sentence_rate` count what the model emitted and are unchanged by the filter.

## Pre-registered decision

Apply `lowercase_drop` to these configs on test exactly once: 3B v3-knn_mixed (k=8), 3B v2-knn (k=8), 7B v3-knn_mixed-k16, 7B v2-knn-k16, for both WikiANN test and neg-test. Report all four regardless of outcome.

- Command per report (test reports need the explicit flag): `python -m scripts.apply_postprocess --allow-test reports/runs/extract_<label>-<name>_test_n1000.json reports/runs/extract_<label>-<name>_neg-test_n245.json`, then `python -m src.verify_predictions` on the outputs.
- No other configs, thresholds or rule variants will be tried on test. The un-filtered test numbers stay in the report next to the filtered ones.
