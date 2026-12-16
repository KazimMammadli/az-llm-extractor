import argparse
import json
import unicodedata
from pathlib import Path

from src.config import REPORTS_DIR, SEED
from src.data import default_test_cache, load_wikiann_az, sample_sentences
from src.extract import extract_sentence
from src.metrics import bootstrap_f1_ci, evaluate_bio, extract_spans


def bio_to_labelstudio_results(tokens: list[str], bio: list[str]) -> list[dict]:
    """Convert token-level IOB2 tags into Label Studio character-offset span results (NFC-normalized)."""
    norm_tokens = [unicodedata.normalize("NFC", t) for t in tokens]
    spans = extract_spans(bio)
    if not spans:
        return []
    offsets: list[tuple[int, int]] = []
    pos = 0
    for tok in norm_tokens:
        offsets.append((pos, pos + len(tok)))
        pos += len(tok) + 1

    results = []
    for idx, (ent_type, s, e) in enumerate(spans):
        start_c = offsets[s][0]
        end_c = offsets[e - 1][1]
        ent_text = " ".join(norm_tokens[s:e])
        results.append(
            {
                "id": f"pre_{idx}",
                "from_name": "label",
                "to_name": "text",
                "type": "labels",
                "value": {
                    "start": start_c,
                    "end": end_c,
                    "text": ent_text,
                    "labels": [ent_type],
                },
            }
        )
    return results


def compute_hitl_summary(
    model: str,
    gold_all: list[list[str]],
    pred_all: list[list[str]],
    latencies: list[float],
    manual_sec_per_span: float = 8.0,
    review_accept_sec: float = 1.5,
    review_fix_sec: float = 5.0,
) -> dict:
    """Compute one-to-one HITL span metrics, time-saved estimate, and sensitivity table."""
    ev = evaluate_bio(gold_all, pred_all)
    eb = ev["error_breakdown"]
    pb = ev["pred_error_breakdown"]
    total_gold_spans = sum(len(extract_spans(g)) for g in gold_all)
    total_pred_spans = sum(len(extract_spans(p)) for p in pred_all)

    accepted = pb["correct"]
    fixes = pb["wrong_type"] + pb["boundary"] + pb["boundary_and_type"] + pb["spurious"]
    missed = eb["missed"]

    manual_sec = total_gold_spans * manual_sec_per_span

    def _hitl_sec(fix_s: float) -> float:
        return accepted * review_accept_sec + fixes * fix_s + missed * manual_sec_per_span

    hitl_sec = _hitl_sec(review_fix_sec)
    time_saved_pct = ((manual_sec - hitl_sec) / manual_sec * 100.0) if manual_sec > 0 else 0.0

    sensitivity = []
    for fix_s in (3.0, 5.0, 6.0, 8.0):
        hs = _hitl_sec(fix_s)
        pct = ((manual_sec - hs) / manual_sec * 100.0) if manual_sec > 0 else 0.0
        sensitivity.append(
            {
                "review_fix_sec": fix_s,
                "estimated_hitl_seconds": round(hs, 1),
                "estimated_time_saved_pct": round(pct, 1),
            }
        )

    f1, ci_lo, ci_hi = bootstrap_f1_ci(gold_all, pred_all, n=1000, seed=SEED)
    return {
        "model": model,
        "n_sentences": len(gold_all),
        "micro_f1": f1,
        "micro_f1_ci95": [ci_lo, ci_hi],
        "total_gold_spans": total_gold_spans,
        "total_pred_spans": total_pred_spans,
        "span_acceptance_rate": round(accepted / total_pred_spans, 4) if total_pred_spans else 0.0,
        "gold_recall_exact": round(accepted / total_gold_spans, 4) if total_gold_spans else 0.0,
        "error_breakdown": eb,
        "pred_error_breakdown": pb,
        "estimated_manual_seconds": round(manual_sec, 1),
        "estimated_hitl_seconds": round(hitl_sec, 1),
        "estimated_time_saved_pct": round(time_saved_pct, 1),
        "sensitivity": sensitivity,
        "timing_assumption_note": (
            f"Assumed timings ({manual_sec_per_span}s manual/span, {review_accept_sec}s accept, "
            f"{review_fix_sec}s fix); not a timed human study."
        ),
        "avg_llm_prelabel_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
    }


def build_hitl_report(
    model: str,
    limit: int = 50,
    seed: int = SEED,
    gguf_path: str | None = None,
    n_gpu_layers: int = -1,
    manual_sec_per_span: float = 8.0,
    review_accept_sec: float = 1.5,
    review_fix_sec: float = 5.0,
) -> tuple[list[dict], dict]:
    """Run LLM pre-labeling on sample sentences, export Label Studio JSON, and measure HITL savings."""
    llamacpp_llm = None
    if gguf_path is not None:
        from llama_cpp import Llama

        llamacpp_llm = Llama(model_path=gguf_path, n_ctx=2048, n_gpu_layers=n_gpu_layers, verbose=False)

    sents = load_wikiann_az("test", cache_path=default_test_cache())
    sample = sample_sentences(sents, limit=limit, seed=seed)

    ls_tasks: list[dict] = []
    gold_all: list[list[str]] = []
    pred_all: list[list[str]] = []
    latencies: list[float] = []

    for i, (tokens, gold_tags) in enumerate(sample):
        pred_tags, meta = extract_sentence(model, tokens, llamacpp_llm=llamacpp_llm)
        gold_all.append(gold_tags)
        pred_all.append(pred_tags)
        if not meta["request_error"]:
            latencies.append(meta["total_ms"])

        norm_text = " ".join(unicodedata.normalize("NFC", t) for t in tokens)
        ls_tasks.append(
            {
                "id": i + 1,
                "data": {"text": norm_text},
                "predictions": [
                    {
                        "model_version": model,
                        "result": bio_to_labelstudio_results(tokens, pred_tags),
                    }
                ],
            }
        )

    summary = compute_hitl_summary(
        model=model,
        gold_all=gold_all,
        pred_all=pred_all,
        latencies=latencies,
        manual_sec_per_span=manual_sec_per_span,
        review_accept_sec=review_accept_sec,
        review_fix_sec=review_fix_sec,
    )
    return ls_tasks, summary


def main() -> None:
    ap = argparse.ArgumentParser(description="HITL pre-labeling with local LLM + Label Studio export")
    ap.add_argument("--model", required=True)
    ap.add_argument("--gguf", default=None)
    ap.add_argument("--n-gpu-layers", type=int, default=-1)
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--out-ls", default=str(REPORTS_DIR / "hitl_labelstudio_prelabels.json"))
    ap.add_argument("--out-summary", default=str(REPORTS_DIR / "hitl_summary.json"))
    args = ap.parse_args()

    tasks, summary = build_hitl_report(
        model=args.model, limit=args.limit, gguf_path=args.gguf, n_gpu_layers=args.n_gpu_layers
    )
    Path(args.out_ls).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_ls).write_text(json.dumps(tasks, indent=2, ensure_ascii=False), encoding="utf-8")
    Path(args.out_summary).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
