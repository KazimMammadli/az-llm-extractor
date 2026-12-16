"""Re-derive every reported metric from saved per-sentence predictions.

Usage: python -m src.verify_predictions reports/runs/extract_<label>_n<N>.json [...]
Exits non-zero if any stored number disagrees with the recomputation, or if the
gold tags in the predictions file differ from the local WikiANN cache of the report's split.

Negatives reports (`"kind": "negatives"`, extract_*_neg-<split>_n<N>.json) are checked against
data/az_negatives_<split>.jsonl instead: tokens/ids/sources must match the file, every gold tag must be
"O", and the false-positive metrics are recomputed from the saved predictions.

Post-processed reports (`"postprocess": "lowercase_drop"`, the `-lc` reports of scripts/apply_postprocess.py and
vllm_eval) additionally must satisfy: every record's `pred` equals the rule applied to its `pred_before_lc`, and
`lc_dropped` / `lc_dropped_spans` list exactly the spans the rule removed.

Confidence-threshold reports (`"postprocess": "lc_conf_threshold"`, scripts/apply_conf_threshold.py and
scripts/sweep_conf.py) must satisfy: every record's `pred` equals lowercase_drop(`pred_before_lc`) followed by
`apply_conf_threshold(..., entity_confidences, report["conf_tau"])`, and `lc_dropped` / `conf_dropped` and the report's
`lc_dropped_spans` / `conf_dropped_spans` / `conf_unscored_records` are exactly what that recomputation gives.
Records that carry `entity_confidences` (vllm_eval --with-logprobs, any report kind) are additionally checked
against their own `raw` text: the entity list must equal the schema-validated entities of `raw` and the `aligned`
flags must equal the span alignment of the tokens.
"""

import argparse
import json
import sys
from pathlib import Path

from src.config import NEGATIVES_SHA256, WIKIANN_AZ_SHA256
from src.data import Sentence, default_cache, load_wikiann_az, sample_indices
from src.extract import summarize_records
from src.negatives import NEG_CHECKED_KEYS, load_negatives, negatives_path, summarize_negatives
from src.postprocess import CONF_RULE_NAME, RULE_NAME, apply_conf_threshold, drop_lowercase_spans

CHECKED_KEYS = (
    "n_sentences",
    "n_answered",
    "request_error_count",
    "truncated_count",
    "schema_validity_rate",
    "grounding_rate",
    "micro_f1",
    "micro_f1_ci95",
    "precision",
    "recall",
    "per_f1",
    "org_f1",
    "loc_f1",
    "error_breakdown",
    "pred_error_breakdown",
)


def load_split(split: str) -> list[Sentence]:
    return load_wikiann_az(split, cache_path=default_cache(split))


def load_neg_split(split: str) -> list[dict]:
    return load_negatives(negatives_path(split))


def check_confidences(records: list[dict]) -> list[str]:
    """Consistency of saved `entity_confidences` with each record's `raw` answer and tokens (see module docstring)."""
    from pydantic import ValidationError

    from src.confidence import mark_alignment
    from src.schema import ExtractionResult

    errors: list[str] = []
    for r in records:
        confs = r.get("entity_confidences")
        if confs is None:
            continue
        i = r.get("dataset_index")
        try:
            ents = ExtractionResult.model_validate_json(r["raw"]).entities
        except (ValidationError, ValueError):
            ents = []
        try:
            if [(c["text"], c["type"]) for c in confs] != [(e.text, e.type) for e in ents]:
                errors.append(f"entity_confidences entities differ from the entities of raw at dataset_index={i}")
                continue
            if any(not 0.0 <= c["conf"] <= 1.0 or not 0.0 <= c["conf_min"] <= c["conf"] + 1e-6 for c in confs):
                errors.append(f"entity_confidences out of range (need 0 <= conf_min <= conf <= 1) at dataset_index={i}")
            if [c["aligned"] for c in confs] != [c["aligned"] for c in mark_alignment(r["tokens"], confs)]:
                errors.append(f"entity_confidences aligned flags differ from the span alignment at dataset_index={i}")
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"malformed entity_confidences at dataset_index={i}: {exc!r}")
    return errors


def _check_lc_fields(report: dict, records: list[dict], errors: list[str]) -> int:
    total = 0
    for r in records:
        i = r.get("dataset_index")
        new_bio, dropped = drop_lowercase_spans(r["tokens"], r["pred_before_lc"])
        if [list(d) for d in dropped] != r["lc_dropped"]:
            errors.append(f"lc_dropped differs from the rule at dataset_index={i}")
        total += len(dropped)
    if "lc_dropped_spans" in report and report["lc_dropped_spans"] != total:
        errors.append(f"lc_dropped_spans: report={report['lc_dropped_spans']} recomputed={total}")
    return total


def check_postprocess(report: dict, records: list[dict]) -> list[str]:
    """Consistency of a post-processed report (see module docstring); [] for a plain report."""
    kind = report.get("postprocess")
    if kind is None:
        return []
    if kind not in (RULE_NAME, CONF_RULE_NAME):
        return [f"unknown postprocess {kind!r}"]
    errors: list[str] = []
    for r in records:
        if "pred_before_lc" not in r or "lc_dropped" not in r:
            errors.append(f"missing pred_before_lc / lc_dropped at dataset_index={r.get('dataset_index')}")
            return errors
    if kind == RULE_NAME:
        for r in records:
            new_bio, _ = drop_lowercase_spans(r["tokens"], r["pred_before_lc"])
            if new_bio != r["pred"]:
                errors.append(f"pred is not lowercase_drop(pred_before_lc) at dataset_index={r.get('dataset_index')}")
        _check_lc_fields(report, records, errors)
        return errors

    tau = report.get("conf_tau")
    if not isinstance(tau, (int, float)) or isinstance(tau, bool):
        return ["conf_tau missing from the report"]
    conf_total = unscored = 0
    for r in records:
        i = r.get("dataset_index")
        if "entity_confidences" not in r or "conf_dropped" not in r:
            errors.append(f"missing entity_confidences / conf_dropped at dataset_index={i}")
            continue
        lc_bio, _ = drop_lowercase_spans(r["tokens"], r["pred_before_lc"])
        try:
            new_bio, cdrop = apply_conf_threshold(r["tokens"], lc_bio, r["entity_confidences"], tau)
        except Exception as exc:  # noqa: BLE001 - tampered confidences must be reported, not crash the verifier
            errors.append(f"cannot recompute the confidence threshold at dataset_index={i}: {exc}")
            continue
        if new_bio != r["pred"]:
            errors.append(f"pred is not conf_threshold(lowercase_drop(pred_before_lc)) at dataset_index={i}")
        if [[t, ty, c] for t, ty, c in cdrop] != [list(d) for d in r["conf_dropped"]]:
            errors.append(f"conf_dropped differs from the rule at dataset_index={i}")
        conf_total += len(cdrop)
        unscored += r["entity_confidences"] is None
    _check_lc_fields(report, records, errors)
    for key, val in (("conf_dropped_spans", conf_total), ("conf_unscored_records", unscored)):
        if key in report and report[key] != val:
            errors.append(f"{key}: report={report[key]} recomputed={val}")
    return errors


def verify_negatives_report(report_path: Path, report: dict, rows: list[dict] | None = None) -> list[str]:
    """Verify an entity-free (negatives) report. `rows` overrides data/az_negatives_<split>.jsonl (tests)."""
    split = report["split"]
    if rows is None:
        rows = load_neg_split(split)
    pred_path = report_path.parent / report["predictions_file"]
    records = [json.loads(line) for line in pred_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    errors: list[str] = []
    if "data_sha256" in report and split in NEGATIVES_SHA256 and report["data_sha256"] != NEGATIVES_SHA256[split]:
        errors.append(f"data_sha256 {report['data_sha256']} != expected sha of the negatives {split} file")
    seen: set[int] = set()
    for r in records:
        i = r["dataset_index"]
        if not 0 <= i < len(rows):
            errors.append(f"dataset_index={i} out of range for the negatives {split} file ({len(rows)} rows)")
            continue
        if i in seen:
            errors.append(f"duplicate dataset_index={i}")
        seen.add(i)
        row = rows[i]
        if r["tokens"] != row["tokens"] or r["gold"] != row["tags"] or r.get("id") != row["id"] or r.get("source") != row["source"]:
            errors.append(f"tokens/gold/id/source differ from the negatives {split} file at dataset_index={i}")
        if any(g != "O" for g in r["gold"]):
            errors.append(f"gold tags are not all-O at dataset_index={i}")
    errors += check_postprocess(report, records)
    errors += check_confidences(records)
    recomputed = summarize_negatives(report["model"], records)
    for key in NEG_CHECKED_KEYS:
        if key in report and report[key] != recomputed[key]:
            errors.append(f"{key}: report={report[key]} recomputed={recomputed[key]}")
    return errors


def verify_report(report_path: Path, sents: list[Sentence] | None = None) -> list[str]:
    """Return a list of mismatch descriptions (empty list == verified).

    Gold is checked against the split named in report["split"] (default "test", for legacy
    reports); `sents` overrides the local cache of that split (used by tests). For negatives reports
    (`"kind": "negatives"`) `sents` is the list of rows of data/az_negatives_<split>.jsonl instead.
    """
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("kind") == "negatives":
        return verify_negatives_report(report_path, report, sents)
    split = report.get("split", "test")
    if sents is None:
        sents = load_split(split)
    pred_path = report_path.parent / report["predictions_file"]
    records = [json.loads(line) for line in pred_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    subset = report.get("subset")
    if subset:
        keep = set(sample_indices(len(sents), subset["limit"], subset["seed"]))
        records = [r for r in records if r["dataset_index"] in keep]

    errors: list[str] = []
    if "data_sha256" in report and split in WIKIANN_AZ_SHA256 and report["data_sha256"] != WIKIANN_AZ_SHA256[split]:
        errors.append(f"data_sha256 {report['data_sha256']} != expected sha of the {split} split")
    for r in records:
        tokens, gold = sents[r["dataset_index"]]
        if r["tokens"] != tokens or r["gold"] != gold:
            errors.append(f"gold/tokens differ from local {split} data at dataset_index={r['dataset_index']}")

    errors += check_postprocess(report, records)
    errors += check_confidences(records)
    recomputed = summarize_records(report["model"], records, seed=report.get("seed", 42))
    for key in CHECKED_KEYS:
        if key in report and report[key] != recomputed[key]:
            errors.append(f"{key}: report={report[key]} recomputed={recomputed[key]}")
    return errors


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify extract_*.json reports against predictions_*.jsonl")
    ap.add_argument("reports", nargs="+")
    args = ap.parse_args()

    cache: dict[str, list[Sentence]] = {}
    neg_cache: dict[str, list[dict]] = {}
    failed = False
    for rp in args.reports:
        report = json.loads(Path(rp).read_text(encoding="utf-8"))
        if "predictions_file" not in report:
            print(f"SKIP {rp}: no predictions_file (legacy report)")
            continue
        split = report.get("split", "test")
        is_neg = report.get("kind") == "negatives"
        pp = f" postprocess={report['postprocess']}" if report.get("postprocess") else ""
        if is_neg:
            if split not in neg_cache:
                neg_cache[split] = load_neg_split(split)
            errs = verify_report(Path(rp), neg_cache[split])
        else:
            if split not in cache:
                cache[split] = load_split(split)
            errs = verify_report(Path(rp), cache[split])
        if errs:
            failed = True
            print(f"FAIL {rp}")
            for e in errs[:20]:
                print(f"  - {e}")
        elif is_neg:
            print(
                f"OK   {rp}: negatives split={split} FP sentence rate={report['false_positive_sentence_rate']} "
                f"n={report['n_sentences']}{pp}"
            )
        else:
            print(f"OK   {rp}: split={split} F1={report['micro_f1']} n={report['n_sentences']}{pp}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
