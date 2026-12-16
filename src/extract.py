import argparse
import json
from pathlib import Path

from src.config import RUNS_DIR, SEED, XLMR_BASELINE
from src.data import default_test_cache, load_wikiann_az, sample_indices
from src.metrics import bootstrap_f1_ci, evaluate_bio
from src.runtime import llamacpp_py_chat, ollama_chat
from src.schema import EXTRACTION_JSON_SCHEMA, ExtractionResult, entities_to_bio_with_stats

SYSTEM_PROMPT = (
    "You are an Azerbaijani Named Entity Recognition (NER) extractor.\n"
    "Extract entities from the user's sentence using ONLY these types:\n"
    "- PER: person names (first, last, patronymic, pseudonyms)\n"
    "- ORG: organizations, companies, universities, government bodies, parties, sports clubs\n"
    "- LOC: geographical locations, countries, cities, rivers, mountains, buildings\n"
    "Rules:\n"
    "1. Return exact substrings from the input sentence (keep Azerbaijani suffixes attached).\n"
    "2. Do not invent entities not present in the sentence.\n"
    "3. Return JSON matching the schema: {\"entities\": [{\"text\": ..., \"type\": \"PER\"|\"ORG\"|\"LOC\"}]}.\n"
    "4. If no entities exist, return {\"entities\": []}."
)

# Few-shot examples drawn from WikiANN az train split (indices 1727 and 1606), hand-picked so
# their silver labels agree with SYSTEM_PROMPT (avoids teaching label noise such as
# historical states or common nouns tagged ORG). Together they cover PER, ORG, suffixed LOC,
# and a country name nested inside an ORG span.
FEW_SHOT_USER_1 = "Tofiq Köçərli – Azərbaycan Milli Elmlər Akademiyasının akademiki ."
FEW_SHOT_ASST_1 = json.dumps(
    {
        "entities": [
            {"text": "Tofiq Köçərli", "type": "PER"},
            {"text": "Azərbaycan Milli Elmlər Akademiyasının", "type": "ORG"},
        ]
    },
    ensure_ascii=False,
)

FEW_SHOT_USER_2 = (
    "Mütəxəssis hazırlığı Böyük Britaniyanın Heriot-Vatt Universiteti ilə əməkdaşlıq "
    "çərçivəsində həyata keçirilir ."
)
FEW_SHOT_ASST_2 = json.dumps(
    {
        "entities": [
            {"text": "Böyük Britaniyanın", "type": "LOC"},
            {"text": "Heriot-Vatt Universiteti", "type": "ORG"},
        ]
    },
    ensure_ascii=False,
)


def build_messages(tokens: list[str]) -> list[dict[str, str]]:
    """Build the shared 2-shot chat prompt (used by Ollama, llama-cpp-python and vLLM paths)."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": FEW_SHOT_USER_1},
        {"role": "assistant", "content": FEW_SHOT_ASST_1},
        {"role": "user", "content": FEW_SHOT_USER_2},
        {"role": "assistant", "content": FEW_SHOT_ASST_2},
        {"role": "user", "content": " ".join(tokens)},
    ]


def parse_and_align(tokens: list[str], content: str) -> tuple[list[str], bool, int, int]:
    """Validate raw model output against the schema and align entities to IOB2 tags.

    Returns (bio, valid_json, aligned_entities, predicted_entities).
    """
    try:
        entities = ExtractionResult.model_validate_json(content).entities
    except Exception:
        return ["O"] * len(tokens), False, 0, 0
    bio, aligned = entities_to_bio_with_stats(tokens, entities)
    return bio, True, aligned, len(entities)


def extract_sentence(
    model: str,
    tokens: list[str],
    num_ctx: int = 2048,
    llamacpp_llm=None,
) -> tuple[list[str], dict]:
    """Run guided JSON NER extraction for one tokenized sentence."""
    messages = build_messages(tokens)
    try:
        if llamacpp_llm is not None:
            stats = llamacpp_py_chat(
                llm=llamacpp_llm,
                messages=messages,
                json_schema=EXTRACTION_JSON_SCHEMA,
                temperature=0.0,
                max_tokens=256,
            )
        else:
            stats = ollama_chat(
                model=model,
                messages=messages,
                json_schema=EXTRACTION_JSON_SCHEMA,
                num_ctx=num_ctx,
                temperature=0.0,
                num_predict=256,
            )
    except Exception as exc:
        return ["O"] * len(tokens), {
            "valid_json": False,
            "request_error": True,
            "done_reason": "",
            "truncated": False,
            "eval_tps": 0.0,
            "e2e_tps": 0.0,
            "total_ms": 0.0,
            "vram_mb": -1,
            "aligned_entities": 0,
            "predicted_entities": 0,
            "raw": "",
            "error": str(exc),
        }

    bio, valid_json, aligned, n_pred = parse_and_align(tokens, stats.content)
    meta = {
        "valid_json": valid_json,
        "request_error": False,
        "done_reason": stats.done_reason,
        "truncated": stats.done_reason == "length",
        "eval_tps": stats.eval_tps,
        "e2e_tps": stats.e2e_tps,
        "total_ms": stats.total_ms,
        "vram_mb": stats.vram_mb,
        "aligned_entities": aligned,
        "predicted_entities": n_pred,
        "raw": stats.content,
    }
    return bio, meta


def summarize_records(model: str, records: list[dict], seed: int = SEED) -> dict:
    """Aggregate per-sentence prediction records into the shared evaluation summary.

    Each record needs: gold, pred, valid_json, request_error, truncated, total_ms,
    aligned_entities, predicted_entities (eval_tps / vram_mb optional).
    """
    gold_all = [r["gold"] for r in records]
    pred_all = [r["pred"] for r in records]
    answered = [r for r in records if not r["request_error"]]
    n_total, n_answered = len(records), len(answered)
    error_count = n_total - n_answered
    valid_count = sum(int(r["valid_json"]) for r in answered)
    truncated_count = sum(int(r["truncated"]) for r in answered)
    aligned_total = sum(r["aligned_entities"] for r in records)
    predicted_total = sum(r["predicted_entities"] for r in records)
    latencies = [r["total_ms"] for r in answered]
    tps_list = [r.get("eval_tps", 0.0) for r in answered if r.get("eval_tps", 0.0) > 0]
    vram_list = [r.get("vram_mb", -1) for r in answered if r.get("vram_mb", -1) > 0]

    metrics = evaluate_bio(gold_all, pred_all)
    seq = metrics["seqeval"]
    _, ci_lo, ci_hi = bootstrap_f1_ci(gold_all, pred_all, n=1000, seed=seed)

    return {
        "model": model,
        "n_sentences": n_total,
        "n_answered": n_answered,
        "request_error_count": error_count,
        "request_error_rate": round(error_count / n_total, 4) if n_total else 0.0,
        "truncated_count": truncated_count,
        "schema_validity_rate": round(valid_count / n_answered, 4) if n_answered else 0.0,
        "grounding_rate": round(aligned_total / predicted_total, 4) if predicted_total else 1.0,
        "micro_f1": round(seq["micro avg"]["f1-score"], 4),
        "micro_f1_ci95": [ci_lo, ci_hi],
        "precision": round(seq["micro avg"]["precision"], 4),
        "recall": round(seq["micro avg"]["recall"], 4),
        "per_f1": round(seq.get("PER", {}).get("f1-score", 0.0), 4),
        "org_f1": round(seq.get("ORG", {}).get("f1-score", 0.0), 4),
        "loc_f1": round(seq.get("LOC", {}).get("f1-score", 0.0), 4),
        "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        "avg_eval_tps": round(sum(tps_list) / len(tps_list), 2) if tps_list else 0.0,
        "peak_vram_snapshot_mb": max(vram_list) if vram_list else -1,
        "error_breakdown": metrics["error_breakdown"],
        "pred_error_breakdown": metrics["pred_error_breakdown"],
        "xlmr_reference": XLMR_BASELINE,
    }


def write_predictions(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run_eval(
    model: str,
    limit: int = 100,
    seed: int = SEED,
    num_ctx: int = 2048,
    gguf_path: str | None = None,
    n_gpu_layers: int = -1,
    predictions_path: Path | None = None,
) -> dict:
    """Evaluate structured LLM extraction on WikiANN az test sample."""
    llamacpp_llm = None
    if gguf_path is not None:
        from llama_cpp import Llama

        llamacpp_llm = Llama(
            model_path=gguf_path,
            n_ctx=num_ctx,
            n_gpu_layers=n_gpu_layers,
            verbose=False,
        )

    sents = load_wikiann_az("test", cache_path=default_test_cache())
    indices = sample_indices(len(sents), limit, seed)

    records: list[dict] = []
    for i, ds_idx in enumerate(indices):
        tokens, gold_tags = sents[ds_idx]
        pred_tags, meta = extract_sentence(model, tokens, num_ctx=num_ctx, llamacpp_llm=llamacpp_llm)
        records.append(
            {
                "index": i,
                "dataset_index": ds_idx,
                "tokens": tokens,
                "gold": gold_tags,
                "pred": pred_tags,
                "raw": meta["raw"],
                "valid_json": meta["valid_json"],
                "request_error": meta["request_error"],
                "done_reason": meta["done_reason"],
                "truncated": meta["truncated"],
                "total_ms": meta["total_ms"],
                "eval_tps": meta["eval_tps"],
                "vram_mb": meta["vram_mb"],
                "aligned_entities": meta["aligned_entities"],
                "predicted_entities": meta["predicted_entities"],
            }
        )
        if (i + 1) % 25 == 0:
            print(f"[{model}] processed {i + 1}/{len(indices)} ...")

    if predictions_path is not None:
        write_predictions(predictions_path, records)

    summary = summarize_records(model, records, seed=seed)
    summary["examples"] = records[:10]
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Structured JSON NER extraction with local LLM")
    ap.add_argument("--model", required=True, help="Model label or Ollama model name")
    ap.add_argument("--gguf", default=None, help="Optional GGUF path to run via llama-cpp-python CUDA")
    ap.add_argument("--n-gpu-layers", type=int, default=-1)
    ap.add_argument("--limit", type=int, default=100, help="Number of WikiANN test sentences")
    ap.add_argument("--num-ctx", type=int, default=2048)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    slug = args.model.replace(":", "_")
    pred_path = RUNS_DIR / f"predictions_{slug}_n{args.limit}.jsonl"
    res = run_eval(
        model=args.model,
        limit=args.limit,
        num_ctx=args.num_ctx,
        gguf_path=args.gguf,
        n_gpu_layers=args.n_gpu_layers,
        predictions_path=pred_path,
    )
    res.update({"predictions_file": pred_path.name, "subset": None, "seed": SEED})
    out_path = Path(args.out or (RUNS_DIR / f"extract_{slug}_n{args.limit}.json"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"Done {args.model} (n={args.limit}): F1={res['micro_f1']} {res['micro_f1_ci95']} "
        f"(P={res['precision']}, R={res['recall']}), valid={res['schema_validity_rate']}, "
        f"grounding={res['grounding_rate']}, avg_lat={res['avg_latency_ms']}ms"
    )


if __name__ == "__main__":
    main()
