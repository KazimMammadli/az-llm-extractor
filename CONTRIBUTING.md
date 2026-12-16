# Contributing to az-llm-extractor

Contributions, bug reports and evaluation improvements are welcome.

## Development setup

```bash
git clone https://github.com/KazimMammadli/az-llm-extractor.git
cd az-llm-extractor
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt     # core + service + pytest + ruff
```

## Tests, lint and report verification

Before opening a pull request:

```bash
ruff check src scripts tests kaggle
pytest -v
```

If you add or change evaluation reports under `reports/runs/`, verify that each summary matches its `predictions_*.jsonl` (needs the cached data from `python -m src.data` and `python -m scripts.build_negatives`):

```bash
python -m src.verify_predictions reports/runs/extract_vllm-*.json
```

## Guidelines

- **No test-set leakage.** Choose prompts, shots, filters and thresholds on `train` and `validation` only, record the choice (for example in `reports/selection_*.json`) and only then run `test`.
- **Keep core modules light.** Import heavy GPU or training packages (`vllm`, `llama_cpp`, `datasets`) lazily so the API image stays small.
- **No secrets or large binaries.** Do not commit `.env`, API keys, Kaggle tokens, model weights (`models/`) or cached datasets (`data/`). Kaggle kernel metadata keeps the `YOUR_KAGGLE_USERNAME` placeholder.
- **Plain names.** Name experiments after what they do; avoid internal project codes in docs and file names.
- **Focused pull requests** with unit tests for new logic.
