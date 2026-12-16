"""Entity-free ("negative") Azerbaijani sentences: loading, validation and false-positive metrics.

WikiANN az has no sentence without an entity (0 / 10000 in train), so F1 on WikiANN says nothing about
what a model does on text that contains no person/organization/place. The negative sets
(data/az_negatives_{pool,validation,test}.jsonl, built by scripts/build_negatives.py) fill that gap:

* "pool"       - ~3000 Wikipedia sentences, used ONLY as kNN few-shot material (never evaluated on);
* "validation" - 200 wikipedia + 45 hand-written everyday sentences, for choosing a prompt config;
* "test"       - 200 wikipedia + 45 hand-written everyday sentences, evaluated once.

Metric: a sentence is a false positive if the model's grounded prediction contains >= 1 span.
"""

import json
import math
from collections import Counter
from pathlib import Path

from src.config import DATA_DIR
from src.metrics import extract_spans

NEG_SPLITS = ("pool", "validation", "test")
NEG_EVAL_SPLITS = ("validation", "test")
NEG_SOURCES = ("wiki", "synthetic_handwritten")


def negatives_path(split: str) -> Path:
    if split not in NEG_SPLITS:
        raise ValueError(f"unknown negatives split {split!r}")
    return DATA_DIR / f"az_negatives_{split}.jsonl"


def load_negatives(path: Path) -> list[dict]:
    """Read and validate a negatives JSONL: {"tokens", "tags" (all O), "source", "id"} per line."""
    rows: list[dict] = []
    seen_ids: set[str] = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        tokens, tags = row["tokens"], row["tags"]
        if not tokens or len(tokens) != len(tags) or any(t != "O" for t in tags):
            raise ValueError(f"{path}: negative sentence {row.get('id')!r} must be non-empty with all-O tags")
        if row["source"] not in NEG_SOURCES:
            raise ValueError(f"{path}: unknown source {row['source']!r} for {row.get('id')!r}")
        if row["id"] in seen_ids:
            raise ValueError(f"{path}: duplicate id {row['id']!r}")
        seen_ids.add(row["id"])
        rows.append(row)
    return rows


def as_sentences(rows: list[dict]) -> list[tuple[list[str], list[str]]]:
    return [(list(r["tokens"]), list(r["tags"])) for r in rows]


def wilson_ci(k: int, n: int, z: float = 1.96) -> list[float]:
    """Wilson score 95% interval for a proportion k / n (deterministic, no resampling)."""
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def _fp_block(recs: list[dict]) -> dict:
    n = len(recs)
    span_counts = [extract_spans(r["pred"]) for r in recs]
    n_fp = sum(1 for sp in span_counts if sp)
    n_spans = sum(len(sp) for sp in span_counts)
    types = Counter(t for sp in span_counts for t, _, _ in sp)
    return {
        "n": n,
        "false_positive_sentences": n_fp,
        "false_positive_sentence_rate": round(n_fp / n, 4) if n else 0.0,
        "false_positive_sentence_rate_ci95": wilson_ci(n_fp, n),
        "false_positive_entities": n_spans,
        "false_positive_entities_per_sentence": round(n_spans / n, 4) if n else 0.0,
        "false_positive_type_counts": {t: types.get(t, 0) for t in ("PER", "ORG", "LOC")},
    }


def fp_metrics(records: list[dict]) -> dict:
    """False-positive metrics over records of an entity-free evaluation set.

    Each record needs `pred` (grounded IOB2 tags), `predicted_entities` and `source`.
    `false_positive_sentence_rate` = fraction of sentences whose `pred` has >= 1 span;
    `false_positive_entities_per_sentence` = total predicted spans / sentences;
    `raw_predicted_sentence_rate` also counts entities the model emitted but that could not be
    aligned to the tokens (they never reach the user as spans).
    """
    total = _fp_block(records)
    n = total["n"]
    n_raw = sum(1 for r in records if r["predicted_entities"] > 0)
    out = {k: v for k, v in total.items() if k != "n"}
    out["raw_predicted_sentence_rate"] = round(n_raw / n, 4) if n else 0.0
    out["by_source"] = {
        src: _fp_block([r for r in records if r["source"] == src])
        for src in NEG_SOURCES
        if any(r["source"] == src for r in records)
    }
    return out


def false_positive_examples(records: list[dict], limit: int = 20) -> list[dict]:
    """The first `limit` records whose grounded prediction has a span: {id, source, text, raw}."""
    fps = [r for r in records if any(t != "O" for t in r["pred"])]
    return [{"id": r["id"], "source": r["source"], "text": " ".join(r["tokens"]), "raw": r["raw"]} for r in fps[:limit]]


def summarize_negatives(model: str, records: list[dict]) -> dict:
    """Summary of a run over an entity-free set (no gold entities -> F1 is undefined and omitted)."""
    answered = [r for r in records if not r["request_error"]]
    n_total, n_answered = len(records), len(answered)
    valid = sum(int(r["valid_json"]) for r in answered)
    aligned = sum(r["aligned_entities"] for r in records)
    predicted = sum(r["predicted_entities"] for r in records)
    latencies = [r["total_ms"] for r in answered]
    return {
        "kind": "negatives",
        "model": model,
        "n_sentences": n_total,
        "n_answered": n_answered,
        "request_error_count": n_total - n_answered,
        "request_error_rate": round((n_total - n_answered) / n_total, 4) if n_total else 0.0,
        "truncated_count": sum(int(r["truncated"]) for r in answered),
        "schema_validity_rate": round(valid / n_answered, 4) if n_answered else 0.0,
        "grounding_rate": round(aligned / predicted, 4) if predicted else 1.0,
        "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        **fp_metrics(records),
    }


# keys re-derived from the predictions file by src.verify_predictions for a negatives report
NEG_CHECKED_KEYS = (
    "n_sentences",
    "n_answered",
    "request_error_count",
    "truncated_count",
    "schema_validity_rate",
    "grounding_rate",
    "false_positive_sentences",
    "false_positive_sentence_rate",
    "false_positive_sentence_rate_ci95",
    "false_positive_entities",
    "false_positive_entities_per_sentence",
    "false_positive_type_counts",
    "raw_predicted_sentence_rate",
    "by_source",
)
