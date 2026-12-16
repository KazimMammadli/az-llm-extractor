"""Build a private Kaggle source dataset for one of the QLoRA kernels.

--variant wikiann   -> az-llm-qlora-wikiann-src for kernels/qlora-wikiann: src/ and the cached WikiANN splits and
                       entity-free sets in data/ (python -m src.data --split ..., python -m scripts.build_negatives).
--variant two-mode  -> az-llm-qlora-two-mode-src for kernels/qlora-two-mode: also needs the corpus from
                       scripts/build_qlora_corpus.py (data/qlora/) and the gold re-split folder
                       (--gold-dir or env AZ_NER_GOLD_DIR; the data/resplit folder of
                       https://github.com/KazimMammadli/azerbaijani-ner).

The Kaggle username comes from --kaggle-user or the KAGGLE_USERNAME env var.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GOLD_DIR_ENV = "AZ_NER_GOLD_DIR"
EVAL_FILES = [
    "wikiann_az_validation.jsonl",
    "wikiann_az_test.jsonl",
    "az_negatives_validation.jsonl",
    "az_negatives_test.jsonl",
]
WIKIANN_TRAIN_FILES = ["wikiann_az_train.jsonl", "az_negatives_pool.jsonl"]


def build(out: Path, variant: str, kaggle_user: str, gold_dir: Path | None = None) -> None:
    name = f"az-llm-qlora-{variant}-src"
    meta = {"id": f"{kaggle_user}/{name}", "title": name, "licenses": [{"name": "other"}], "isPrivate": True}
    if out.exists() and any(out.iterdir()):
        if not (out / "dataset-metadata.json").exists():
            raise SystemExit(f"{out} is not empty and is not an earlier build of this dataset; refusing to delete it.")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    (out / "src").mkdir()
    for p in sorted((ROOT / "src").glob("*.py")):
        shutil.copy2(p, out / "src" / p.name)

    (out / "data").mkdir()
    files = EVAL_FILES + (WIKIANN_TRAIN_FILES if variant == "wikiann" else [])
    for fname in files:
        shutil.copy2(ROOT / "data" / fname, out / "data" / fname)

    if variant == "two-mode":
        (out / "data" / "qlora").mkdir()
        for fname in ["train_mixed.jsonl", "office_hardneg_train.jsonl", "MANIFEST.json"]:
            shutil.copy2(ROOT / "data" / "qlora" / fname, out / "data" / "qlora" / fname)
        (out / "data" / "resplit").mkdir()
        for fname in ["val_gold.conll", "test_gold.conll"]:
            shutil.copy2(gold_dir / fname, out / "data" / "resplit" / fname)

    (out / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Built {name} -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--variant", choices=["wikiann", "two-mode"], required=True)
    ap.add_argument("--gold-dir", type=Path, default=None, help=f"data/resplit folder of the azerbaijani-ner repo (or env {GOLD_DIR_ENV})")
    ap.add_argument("--kaggle-user", default=os.environ.get("KAGGLE_USERNAME"), help="Kaggle username (or env KAGGLE_USERNAME)")
    args = ap.parse_args()
    if not args.kaggle_user:
        raise SystemExit("Kaggle username not set: pass --kaggle-user or set KAGGLE_USERNAME.")
    gold = None
    if args.variant == "two-mode":
        gold = args.gold_dir or (Path(os.environ[GOLD_DIR_ENV]) if os.environ.get(GOLD_DIR_ENV) else None)
        if gold is None or not gold.is_dir():
            raise SystemExit(f"Gold re-split folder not found: pass --gold-dir or set {GOLD_DIR_ENV}.")
    build(args.out, args.variant, args.kaggle_user, gold)
