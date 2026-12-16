import json
import random
from pathlib import Path

from src.config import DATA_DIR, SEED

Sentence = tuple[list[str], list[str]]


def load_wikiann_az(split: str = "test", cache_path: Path | None = None) -> list[Sentence]:
    """Load WikiANN Azerbaijani split and optionally cache to JSONL."""
    if cache_path and cache_path.exists():
        sents: list[Sentence] = []
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                sents.append((row["tokens"], row["tags"]))
        return sents

    from datasets import load_dataset  # lazy: heavy, only needed when the cache is missing

    ds = load_dataset("unimelb-nlp/wikiann", "az", split=split)
    names = ds.features["ner_tags"].feature.names
    sents = [(list(r["tokens"]), [names[t] for t in r["ner_tags"]]) for r in ds]

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("w", encoding="utf-8") as f:
            for toks, tags in sents:
                f.write(json.dumps({"tokens": toks, "tags": tags}, ensure_ascii=False) + "\n")
    return sents


def sample_indices(n_total: int, limit: int | None, seed: int = SEED) -> list[int]:
    """Return the sorted dataset indices of the deterministic subset used by sample_sentences."""
    if limit is None or limit >= n_total:
        return list(range(n_total))
    idx = list(range(n_total))
    random.Random(seed).shuffle(idx)
    return sorted(idx[:limit])


def sample_sentences(sents: list[Sentence], limit: int | None, seed: int = SEED) -> list[Sentence]:
    """Return a deterministic subset of sentences."""
    return [sents[i] for i in sample_indices(len(sents), limit, seed)]


def default_cache(split: str) -> Path:
    return DATA_DIR / f"wikiann_az_{split}.jsonl"


def default_test_cache() -> Path:
    return default_cache("test")


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Download and cache WikiANN az split")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out = Path(args.out) if args.out else (DATA_DIR / f"wikiann_az_{args.split}.jsonl")
    sents = load_wikiann_az(args.split, cache_path=out)
    print(f"Cached {len(sents)} sentences to {out}")


if __name__ == "__main__":
    main()
