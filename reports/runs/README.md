# Raw run files

One evaluation run produces a pair of files with the same label:

- `extract_<label>.json` - metrics summary of the run (F1 with bootstrap CI, schema validity, grounding rate, error breakdown, run settings).
- `predictions_<label>.jsonl` - per-sentence outputs (raw model text, parsed tags) the summary is computed from.

`predictions_file` inside each summary is relative to this folder, so the pair must stay together. Every number can be
re-derived from the predictions:

```bash
python -m src.verify_predictions reports/runs/extract_*.json
```

Other files here: `conf_sweep_<model tag>.{json,md}` (confidence-threshold sweeps on validation), `*_status.json`
(exit codes of the Kaggle notebook runs that produced the files). Summary and selection files live one level up in `reports/`.

## Reading a run label

Example: `extract_vllm-7b-fp16-v3-knn_mixed-k16-lc_validation_n1000.json`

`<model tag>-<prompt version>-<shots>[-k<N>][-redir][-lc][-conf<tau>]_<split>_n<sentences>`

| Part | Meaning |
|---|---|
| `vllm-7b-fp16`, `vllm-3b-fp16` | Qwen2.5-7B / 3B Instruct, fp16, served with vLLM |
| `vllm-7b-awq`, `vllm-14b-awq` | Qwen2.5-7B / 14B Instruct, 4-bit AWQ, served with vLLM |
| `qwen2.5-3b-q4` | Qwen2.5-3B Instruct, Q4_K_M GGUF, local Ollama run |
| `vllm-qwen2.5-3b-fp16`, `-7b-fp16`, `-7b-awq` | first vLLM benchmark runs (original fixed 2-shot prompt, no config suffix), WikiANN test |
| `v1` | first prompt: fixed 2-shot examples |
| `v2` | adds the WikiANN annotation conventions to the prompt |
| `v3` | also tells the model that many sentences have no entity |
| `static` | the same fixed few-shot examples for every sentence |
| `knn` | few-shot examples retrieved per sentence (TF-IDF nearest neighbours among sentences with entities) |
| `knn_mixed` | nearest neighbours over sentences with and without entities |
| `knn_plus_neg` | k-1 nearest sentences with entities plus the single nearest entity-free sentence |
| `k8`, `k16` | number of few-shot examples (default 8 when no `k` is given) |
| `-redir` | ablation with the redirect-page rule, applied to the same predictions: in redirect pages (first word `İSTİQAMƏTLƏNDİRMƏ`) everything after that word becomes one entity span (type of the first predicted span, else ORG) |
| `-lc` | post-processed: entities whose first token starts with a lowercase letter are dropped |
| `-conf0.97`, `-conf0.85` | post-processed on top of `-lc`: entities with model confidence below the threshold are dropped |
| `stepB` | re-run that also saved token log-probabilities, needed to compute per-entity confidence |
| `neg-<split>` | entity-free sentence set of that split (measures false positives) instead of WikiANN |
| `validation`, `test` | split the run was evaluated on (config choices were made on validation only) |
| `_n1000`, `_n245`, `_n100` | number of sentences evaluated |

`-lc` and `-conf` runs are derived offline from a base run (`scripts/apply_postprocess.py`, `scripts/apply_conf_threshold.py`),
so they have no separate model run behind them.
