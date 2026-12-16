import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
RUNS_DIR = REPORTS_DIR / "runs"  # raw run files: extract_*.json, predictions_*.jsonl, conf_sweep_*, *_status.json

ENTITY_TYPES = ("PER", "ORG", "LOC")
SEED = 42

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
LLAMACPP_DIR = Path(os.environ.get("LLAMACPP_DIR", str(Path.home() / ".local" / "opt" / "llama.cpp")))

# External reference baseline from standalone az-ner (dev-xlmr-plain-s42 on WikiANN az test)
XLMR_BASELINE = {
    "model": "XLM-RoBERTa-base (fine-tuned, az-ner)",
    "f1": 0.8822,
    "f1_dedup": 0.8456,
    "per_f1": 0.8826,
    "org_f1": 0.8552,
    "loc_f1": 0.9118,
}

# sha256 of data/wikiann_az_test.jsonl (1,000 sentences); guards against silent test-set drift
WIKIANN_AZ_TEST_SHA256 = "34b0e6ac2de82beb730b2e8734b8f7eb43cddc535666cb81242e34b7a23473a1"

# sha256 of every local WikiANN az cache; the Kaggle notebooks assert these before running
WIKIANN_AZ_SHA256 = {
    "test": WIKIANN_AZ_TEST_SHA256,
    "validation": "2ae4aab02306d4cdab6686470de5cef0c3058492c33db33dbc855146fe24b9f4",
    "train": "c8fc9b6970c67ae4df54096113d1e16ea15b8fb6287777465dbe8019a2233211",
}

# sha256 of the entity-free negative sets built by scripts/build_negatives.py (see reports/negatives_manifest.json).
# "pool" = kNN few-shot material only; "validation"/"test" = evaluated sets (wiki + hand-written everyday sentences).
NEGATIVES_SHA256 = {
    "pool": "c92c2065b8748890e56a5c03ffeec06eeaa2a3f0c59d648b9194f9c187bf3b2c",
    "validation": "cfcd5e609a0ab73600cb82fb8c4509c7fcd75b572e9adc9ae3af569aa5d138eb",
    "test": "9870bd2286565758b829ad757bdf5df7c947791b81671381e8e6a30c7df908a5",
}
