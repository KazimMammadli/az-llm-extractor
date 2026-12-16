"""Build the private Kaggle source dataset (az-llm-qlora-src) used by the QLoRA training kernel.

Needs the corpus from scripts/build_qlora_corpus.py (data/qlora/) and the gold re-split folder
(--gold-dir or env AZ_NER_GOLD_DIR; the data/resplit folder of https://github.com/KazimMammadli/azerbaijani-ner).
The Kaggle username comes from --kaggle-user or the KAGGLE_USERNAME env var.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET_NAME = "az-llm-qlora-src"
GOLD_DIR_ENV = "AZ_NER_GOLD_DIR"


def build(out: Path, gold_dir: Path, kaggle_user: str) -> None:
    meta = {
        "id": f"{kaggle_user}/{DATASET_NAME}",
        "title": DATASET_NAME,
        "licenses": [{"name": "other"}],
        "isPrivate": True,
    }
    if out.exists() and any(out.iterdir()):
        if not (out / "dataset-metadata.json").exists():
            raise SystemExit(f"{out} is not empty and is not an earlier build of this dataset; refusing to delete it.")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    (out / "src").mkdir()
    for p in sorted((ROOT / "src").glob("*.py")):
        shutil.copy2(p, out / "src" / p.name)

    (out / "data" / "qlora").mkdir(parents=True)
    for name in ["train_mixed.jsonl", "office_hardneg_train.jsonl", "MANIFEST.json"]:
        shutil.copy2(ROOT / "data" / "qlora" / name, out / "data" / "qlora" / name)

    for name in [
        "wikiann_az_validation.jsonl",
        "wikiann_az_test.jsonl",
        "az_negatives_validation.jsonl",
        "az_negatives_test.jsonl",
    ]:
        shutil.copy2(ROOT / "data" / name, out / "data" / name)

    (out / "data" / "resplit").mkdir(parents=True)
    for name in ["val_gold.conll", "test_gold.conll"]:
        shutil.copy2(gold_dir / name, out / "data" / "resplit" / name)

    shutil.copy2(ROOT / "kaggle" / "kernels" / "qlora-train" / "run.py", out / "run.py")
    (out / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Built {DATASET_NAME} -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--gold-dir", type=Path, default=None, help=f"data/resplit folder of the azerbaijani-ner repo (or env {GOLD_DIR_ENV})")
    ap.add_argument("--kaggle-user", default=os.environ.get("KAGGLE_USERNAME"), help="Kaggle username (or env KAGGLE_USERNAME)")
    args = ap.parse_args()
    gold = args.gold_dir or (Path(os.environ[GOLD_DIR_ENV]) if os.environ.get(GOLD_DIR_ENV) else None)
    if gold is None or not gold.is_dir():
        raise SystemExit(f"Gold re-split folder not found: pass --gold-dir or set {GOLD_DIR_ENV}.")
    if not args.kaggle_user:
        raise SystemExit("Kaggle username not set: pass --kaggle-user or set KAGGLE_USERNAME.")
    build(args.out, gold, args.kaggle_user)
