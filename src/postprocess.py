"""Lowercase-start span filter ("lowercase_drop"): a predicted entity is dropped when its first token
starts with a lowercase letter.

Rationale (WikiANN az TRAIN gold, n=10000 sentences): only 51 of 12925 gold spans (0.395%) start with a
lowercase letter (51/12925), and those are mostly label noise (e.g. "qapıçı", "hücumçusu"). A model span whose first
token is lowercase is therefore almost always a common noun wrongly tagged as an entity. The rule was fixed
from TRAIN statistics and VALIDATION predictions only, before any test use
(see reports/lowercase_rule_preregistration.md).

Everything here is pure and deterministic. `starts_lowercase` / `drop_lowercase_spans` are the rule;
`apply_to_records` and `lowercase_drop_report` rebuild a saved evaluation report through the SAME
summary code the evaluation uses (src.extract.summarize_records for WikiANN reports,
src.negatives.summarize_negatives for entity-free reports), so the `-lc` reports are derived exactly like
the originals and can be re-checked by `python -m src.verify_predictions`.

The confidence-threshold stage adds a second, parameterised rule on top: `apply_conf_threshold` drops aligned spans whose source
entity has a model confidence (src.confidence, from vLLM logprobs) below `tau`. It always runs AFTER the
lowercase rule (`conf_threshold_records` / `conf_threshold_report`: lc first, then threshold), and the pre-declared
`TAU_GRID` is the only set of thresholds that is ever evaluated.
"""

import re

from src.metrics import extract_spans
from src.schema import Entity, entities_to_bio_with_spans

RULE_NAME = "lowercase_drop"
LC_SUFFIX = "-lc"
TRAIN_LOWERCASE_SPANS = 51
TRAIN_TOTAL_SPANS = 12925


def starts_lowercase(token: str) -> bool:
    """True iff the first character is a lowercase letter (Azerbaijani ı, ə, ö, ü, ç, ş, ğ included).

    Digits, punctuation, uppercase letters (İ, Ə, ...) and the empty string give False.
    """
    c = token[:1]
    return bool(c) and c.isalpha() and c.islower()


def drop_lowercase_spans(tokens: list[str], bio: list[str]) -> tuple[list[str], list[tuple[str, str]]]:
    """Set to "O" every predicted span whose first token starts lowercase.

    Returns (new_bio, dropped) with dropped = [(" ".join(span tokens), type), ...] in sentence order.
    The input list is not modified.
    """
    if len(tokens) != len(bio):
        raise ValueError(f"tokens/bio length mismatch: {len(tokens)} != {len(bio)}")
    new_bio = list(bio)
    dropped: list[tuple[str, str]] = []
    for typ, s, e in extract_spans(bio):
        if starts_lowercase(tokens[s]):
            new_bio[s:e] = ["O"] * (e - s)
            dropped.append((" ".join(tokens[s:e]), typ))
    return new_bio, dropped


def apply_to_records(records: list[dict]) -> list[dict]:
    """Records with `pred` filtered; the original is kept as `pred_before_lc`, dropped spans as `lc_dropped`."""
    out = []
    for r in records:
        if "pred_before_lc" in r:
            raise ValueError("records already carry pred_before_lc (lowercase_drop applied twice?)")
        new_bio, dropped = drop_lowercase_spans(r["tokens"], r["pred"])
        out.append({**r, "pred_before_lc": r["pred"], "pred": new_bio, "lc_dropped": [[t, ty] for t, ty in dropped]})
    return out


_NAME_RE = re.compile(r"^(extract|predictions)_(.+?)(_(?:neg-)?(?:train|validation|test)_n\d+\.jsonl?)$")


def lc_filename(name: str) -> str:
    """extract_<base>_<split>_n<N>.json -> extract_<base>-lc_<split>_n<N>.json (same for predictions_*.jsonl and neg-<split>)."""
    m = _NAME_RE.match(name)
    if not m:
        raise ValueError(f"unrecognised report/predictions file name: {name!r}")
    return f"{m.group(1)}_{m.group(2)}{LC_SUFFIX}{m.group(3)}"


def lowercase_drop_report(report: dict, records: list[dict], seed: int | None = None) -> tuple[dict, list[dict]]:
    """Build the `-lc` variant of an evaluation report from its (un-filtered) prediction records.

    `report` is the original report dict (WikiANN, or `"kind": "negatives"`); run metadata is copied,
    metrics are recomputed on the filtered predictions with the evaluation's own summary functions.
    Returns (new_report, new_records). `predictions_file` of the new report is the `-lc` file name; the
    caller writes the records there. `grounding_rate` and `raw_predicted_sentence_rate` count what the model
    emitted and are therefore unchanged by the filter.
    """
    from src.extract import summarize_records
    from src.negatives import false_positive_examples, summarize_negatives

    if report.get("postprocess"):
        raise ValueError(f"report already post-processed ({report['postprocess']!r})")
    new_records = apply_to_records(records)
    name = report["model"] + LC_SUFFIX
    if report.get("kind") == "negatives":
        summary = summarize_negatives(name, new_records)
    else:
        summary = summarize_records(name, new_records, seed=report.get("seed", 42) if seed is None else seed)
        summary["avg_latency_ms"] = report.get("avg_latency_ms", summary["avg_latency_ms"])
    out = dict(report)
    out.update(summary)
    out["predictions_file"] = lc_filename(report["predictions_file"])
    out["postprocess"] = RULE_NAME
    out["postprocess_source_model"] = report["model"]
    out["lc_dropped_spans"] = sum(len(r["lc_dropped"]) for r in new_records)
    out["examples"] = new_records[:10]
    if report.get("kind") == "negatives":
        out["false_positive_examples"] = false_positive_examples(new_records)
    return out, new_records


# ---------------------------------------------------------------------------------------------- confidence threshold
CONF_RULE_NAME = "lc_conf_threshold"
# Pre-declared threshold grid (fixed before any confidence-threshold run); tau = 0 is exactly the lowercase_drop report.
TAU_GRID = (0.0, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.99)


def conf_suffix(tau: float) -> str:
    """Report-name suffix of the lc + threshold variant, e.g. '-lc-conf0.9'."""
    return f"{LC_SUFFIX}-conf{tau:g}"


def conf_filename(name: str, tau: float) -> str:
    """extract_<base>_<split>_n<N>.json -> extract_<base>-lc-conf<tau>_<split>_n<N>.json (same for predictions_*)."""
    m = _NAME_RE.match(name)
    if not m:
        raise ValueError(f"unrecognised report/predictions file name: {name!r}")
    return f"{m.group(1)}_{m.group(2)}{conf_suffix(tau)}{m.group(3)}"


def apply_conf_threshold(
    tokens: list[str], bio: list[str], entity_confidences: list[dict] | None, tau: float
) -> tuple[list[str], list[tuple[str, str, float]]]:
    """Set to "O" every predicted span whose source entity has `conf` < tau.

    `entity_confidences` is the per-record list saved by vllm_eval --with-logprobs ({text, type, conf, ...}, in the
    model's entity order). Entities are mapped to spans with the SAME alignment as parse_and_align
    (src.schema.entities_to_bio_with_spans), so a span is dropped iff the entity that produced it is below tau.
    `bio` may already be lowercase-filtered: spans that are not in `bio` any more are left alone, but every span of `bio`
    must come from an aligned entity (ValueError otherwise - the confidences do not belong to this prediction).
    tau <= 0 or `entity_confidences is None` (reconstruction failed) leaves `bio` unchanged.
    Returns (new_bio, dropped) with dropped = [(text, type, conf), ...] in sentence order; `bio` is not modified.
    """
    if len(tokens) != len(bio):
        raise ValueError(f"tokens/bio length mismatch: {len(tokens)} != {len(bio)}")
    new_bio = list(bio)
    if entity_confidences is None or tau <= 0:
        return new_bio, []
    ents = [Entity(text=c["text"], type=c["type"]) for c in entity_confidences]
    _, _, spans = entities_to_bio_with_spans(tokens, ents)
    by_span = {(ents[i].type, s, e): i for i, s, e in spans}
    present = extract_spans(bio)
    unknown = [sp for sp in present if sp not in by_span]
    if unknown:
        raise ValueError(f"prediction spans {unknown} do not come from the given entities")
    dropped: list[tuple[str, str, float]] = []
    for typ, s, e in present:  # sentence order
        c = entity_confidences[by_span[(typ, s, e)]]
        if c["conf"] < tau:
            new_bio[s:e] = ["O"] * (e - s)
            dropped.append((c["text"], typ, c["conf"]))
    return new_bio, dropped


def conf_threshold_records(records: list[dict], tau: float) -> list[dict]:
    """lc first, then the confidence threshold. Records keep the un-filtered `pred_before_lc`.

    Adds `lc_dropped` ([[span text, type], ...]) and `conf_dropped` ([[text, type, conf], ...]).
    """
    out = []
    for r in records:
        if "pred_before_lc" in r:
            raise ValueError("records already carry pred_before_lc (post-processing applied twice?)")
        if "entity_confidences" not in r:
            raise ValueError("records carry no entity_confidences (evaluation was run without --with-logprobs)")
        lc_bio, lc_dropped = drop_lowercase_spans(r["tokens"], r["pred"])
        new_bio, conf_dropped = apply_conf_threshold(r["tokens"], lc_bio, r["entity_confidences"], tau)
        out.append(
            {
                **r,
                "pred_before_lc": r["pred"],
                "pred": new_bio,
                "lc_dropped": [[t, ty] for t, ty in lc_dropped],
                "conf_dropped": [[t, ty, c] for t, ty, c in conf_dropped],
            }
        )
    return out


def conf_threshold_report(report: dict, records: list[dict], tau: float, seed: int | None = None) -> tuple[dict, list[dict]]:
    """Build the lc + confidence-threshold variant of an evaluation report from its un-filtered records.

    Same construction as `lowercase_drop_report` (metrics re-derived with the evaluation's own summary code);
    adds `conf_tau`, `conf_dropped_spans` and `conf_unscored_records` (records whose confidences could not be
    reconstructed: no threshold is applied to them) and sets `"postprocess": "lc_conf_threshold"`.
    """
    from src.extract import summarize_records
    from src.negatives import false_positive_examples, summarize_negatives

    if report.get("postprocess"):
        raise ValueError(f"report already post-processed ({report['postprocess']!r})")
    new_records = conf_threshold_records(records, tau)
    name = report["model"] + conf_suffix(tau)
    if report.get("kind") == "negatives":
        summary = summarize_negatives(name, new_records)
    else:
        summary = summarize_records(name, new_records, seed=report.get("seed", 42) if seed is None else seed)
        summary["avg_latency_ms"] = report.get("avg_latency_ms", summary["avg_latency_ms"])
    out = dict(report)
    out.update(summary)
    out["predictions_file"] = conf_filename(report["predictions_file"], tau)
    out["postprocess"] = CONF_RULE_NAME
    out["postprocess_source_model"] = report["model"]
    out["conf_tau"] = tau
    out["lc_dropped_spans"] = sum(len(r["lc_dropped"]) for r in new_records)
    out["conf_dropped_spans"] = sum(len(r["conf_dropped"]) for r in new_records)
    out["conf_unscored_records"] = sum(1 for r in new_records if r["entity_confidences"] is None)
    out["examples"] = new_records[:10]
    if report.get("kind") == "negatives":
        out["false_positive_examples"] = false_positive_examples(new_records)
    return out, new_records
