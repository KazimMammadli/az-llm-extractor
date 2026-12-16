"""Batch guided-JSON NER evaluation with vLLM (built for Kaggle 2x T4).

Uses exactly the same prompt (src.extract.build_messages), schema, span aligner and
metrics (src.extract.summarize_records) as the local Ollama path, so results are
directly comparable. Writes per-sentence predictions so every number can be re-derived
with `python -m src.verify_predictions`.
"""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from src.confidence import confidences_for_output
from src.config import NEGATIVES_SHA256, RUNS_DIR, SEED, WIKIANN_AZ_SHA256, WIKIANN_AZ_TEST_SHA256
from src.data import default_cache, default_test_cache, load_wikiann_az, sample_indices
from src.extract import build_messages, parse_and_align, summarize_records, write_predictions
from src.negatives import (
    NEG_EVAL_SPLITS,
    as_sentences,
    false_positive_examples,
    load_negatives,
    negatives_path,
    summarize_negatives,
)
from src.postprocess import LC_SUFFIX, lc_filename, lowercase_drop_report
from src.prompting import (
    NEG_SHOT_MODES,
    SHOT_MODES,
    ShotRetriever,
    build_messages_v2,
    build_messages_v3,
    redirect_postprocess,
    sentence_text,
)
from src.schema import EXTRACTION_JSON_SCHEMA

SUBSET_LIMIT = 100


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(
    model_id: str,
    label: str,
    quantization: str | None = None,
    tp: int = 1,
    limit: int | None = None,
    seed: int = SEED,
    max_model_len: int = 2048,
    gpu_memory_utilization: float = 0.90,
    max_tokens: int = 256,
    out_dir: Path = RUNS_DIR,
    allow_data_mismatch: bool = False,
) -> dict:
    # T4 (sm_75): FlashInfer JIT fails, Triton attention works. Must be set before importing vllm.
    os.environ.setdefault("VLLM_ATTENTION_BACKEND", "TRITON_ATTN")
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    import torch
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    cache = default_test_cache()
    sents = load_wikiann_az("test", cache_path=cache)
    data_sha = file_sha256(cache)
    if data_sha != WIKIANN_AZ_TEST_SHA256 and not allow_data_mismatch:
        raise RuntimeError(f"test data sha256 mismatch: {data_sha} != {WIKIANN_AZ_TEST_SHA256}")

    indices = sample_indices(len(sents), limit, seed)
    convs = [build_messages(sents[i][0]) for i in indices]

    llm = LLM(
        model=model_id,
        quantization=quantization,
        tensor_parallel_size=tp,
        dtype="half",
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        seed=seed,
    )
    sp = SamplingParams(
        temperature=0.0,
        max_tokens=max_tokens,
        structured_outputs=StructuredOutputsParams(json=EXTRACTION_JSON_SCHEMA),
    )
    llm.chat(convs[:2], sp, use_tqdm=False)  # warmup (compiles grammar / CUDA graphs)

    t0 = time.perf_counter()
    outs = llm.chat(convs, sp, use_tqdm=True)
    wall_s = time.perf_counter() - t0

    records: list[dict] = []
    gen_tokens = 0
    for k, (ds_idx, out) in enumerate(zip(indices, outs)):
        tokens, gold = sents[ds_idx]
        o = out.outputs[0]
        bio, valid, aligned, n_pred = parse_and_align(tokens, o.text)
        gen_tokens += len(o.token_ids)
        records.append(
            {
                "index": k,
                "dataset_index": ds_idx,
                "tokens": tokens,
                "gold": gold,
                "pred": bio,
                "raw": o.text,
                "valid_json": valid,
                "request_error": False,
                "done_reason": o.finish_reason,
                "truncated": o.finish_reason == "length",
                "total_ms": 0.0,
                "aligned_entities": aligned,
                "predicted_entities": n_pred,
            }
        )

    n = len(indices)
    pred_name = f"predictions_{label}_n{n}.jsonl"
    write_predictions(out_dir / pred_name, records)

    run_meta = {
        "runtime": "vllm",
        "vllm_version": vllm.__version__,
        "model_id": model_id,
        "quantization": quantization or "fp16",
        "tensor_parallel_size": tp,
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "max_model_len": max_model_len,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": seed,
        "data_sha256": data_sha,
        "predictions_file": pred_name,
        "batch_wall_s": round(wall_s, 2),
        "generated_tokens": gen_tokens,
        "throughput_tok_s": round(gen_tokens / wall_s, 2) if wall_s > 0 else 0.0,
        "latency_note": "Single offline batch; per-request latency/TTFT not measured.",
    }

    def _summary(recs: list[dict], subset: dict | None) -> dict:
        s = summarize_records(label, recs, seed=seed)
        s["avg_latency_ms"] = None
        s.update(run_meta)
        s["subset"] = subset
        s["examples"] = recs[:10]
        return s

    out_dir.mkdir(parents=True, exist_ok=True)
    full = _summary(records, None)
    (out_dir / f"extract_{label}_n{n}.json").write_text(
        json.dumps(full, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Same n=100 subset (seed=42) as the local Ollama run, for an apples-to-apples comparison
    if n > SUBSET_LIMIT:
        keep = set(sample_indices(len(sents), SUBSET_LIMIT, seed))
        sub = [r for r in records if r["dataset_index"] in keep]
        sub_summary = _summary(sub, {"limit": SUBSET_LIMIT, "seed": seed, "of": n})
        (out_dir / f"extract_{label}_n{SUBSET_LIMIT}.json").write_text(
            json.dumps(sub_summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    print(
        f"[{label}] n={n}: F1={full['micro_f1']} {full['micro_f1_ci95']} "
        f"P={full['precision']} R={full['recall']} valid={full['schema_validity_rate']} "
        f"grounding={full['grounding_rate']} truncated={full['truncated_count']} "
        f"wall={run_meta['batch_wall_s']}s thr={run_meta['throughput_tok_s']} tok/s"
    )
    return full


V1_N_SHOTS = 2  # the static few-shot pair baked into src.extract.build_messages


PROMPTS = ("v1", "v2", "v3")


def normalize_config(cfg: dict) -> dict:
    """Validate a prompt config and fill defaults: {name, prompt, shots, k, n_shots}.

    prompt v1: the fixed 2-shot prompt. v2 / v3: conventions prompt (v3 = negative-aware rule 4) with
    `shots` in SHOT_MODES ("static", "knn", "knn_mixed", "knn_plus_neg"); the last two need the negative pool.
    """
    name = cfg.get("name")
    if not name or not isinstance(name, str) or name.endswith(("-redir", LC_SUFFIX)):
        raise ValueError(f"config needs a name not ending in '-redir' or '{LC_SUFFIX}': {cfg!r}")
    prompt = cfg.get("prompt", "v1")
    if prompt not in PROMPTS:
        raise ValueError(f"unknown prompt {prompt!r} in config {name!r}")
    if prompt == "v1":
        return {"name": name, "prompt": "v1", "shots": None, "k": V1_N_SHOTS, "n_shots": V1_N_SHOTS}
    shots = cfg.get("shots", "static")
    if shots not in SHOT_MODES:
        raise ValueError(f"unknown shots {shots!r} in config {name!r}")
    k = int(cfg.get("k", 8))
    if k < 0:
        raise ValueError(f"k must be >= 0 in config {name!r}")
    return {"name": name, "prompt": prompt, "shots": shots, "k": k, "n_shots": k}


def _collect(
    indices: list[int], items: list[tuple[list[str], list[str]]], outs, extras: list[dict] | None = None, decode=None
):
    """Per-sentence prediction records from vLLM outputs: (records, generated tokens, prompt lengths).

    With `decode` (token ids -> text; run_configs passes one when --with-logprobs is on) every record also gets
    `entity_confidences`: [{text, type, conf, conf_min, aligned}] aligned with the model's entity list (src.confidence),
    or None when the offsets/logprobs of that generation could not be reconstructed (counted in the report).
    """
    records: list[dict] = []
    gen_tokens = 0
    prompt_lens: list[int] = []
    for k_, (ds_idx, (tokens, gold), out) in enumerate(zip(indices, items, outs)):
        o = out.outputs[0]
        bio, valid, aligned, n_pred = parse_and_align(tokens, o.text)
        gen_tokens += len(o.token_ids)
        ptoks = getattr(out, "prompt_token_ids", None)
        if ptoks is not None:
            prompt_lens.append(len(ptoks))
        rec = {"index": k_, "dataset_index": ds_idx}
        if extras is not None:
            rec.update(extras[k_])
        rec.update(
            {
                "tokens": tokens,
                "gold": gold,
                "pred": bio,
                "raw": o.text,
                "valid_json": valid,
                "request_error": False,
                "done_reason": o.finish_reason,
                "truncated": o.finish_reason == "length",
                "total_ms": 0.0,
                "aligned_entities": aligned,
                "predicted_entities": n_pred,
            }
        )
        if decode is not None:
            rec["entity_confidences"] = confidences_for_output(
                tokens, o.text, o.token_ids, getattr(o, "logprobs", None), decode
            )
        records.append(rec)
    return records, gen_tokens, prompt_lens


def _prompt_stats(prompt_lens: list[int]) -> dict | None:
    if not prompt_lens:
        return None
    return {"min": min(prompt_lens), "mean": round(sum(prompt_lens) / len(prompt_lens), 1), "max": max(prompt_lens)}


def _logprob_meta(recs: list[dict]) -> dict:
    """Reconstruction bookkeeping of one report's records (--with-logprobs)."""
    failures = sum(1 for r in recs if r.get("entity_confidences") is None)
    return {"logprob_reconstruction_failures": failures, "logprob_records_scored": len(recs) - failures}


def _make_decode(llm):
    """token ids -> generated text, special tokens dropped (the same text vLLM reports as `output.text`)."""
    tok = llm.get_tokenizer()

    def decode(ids: list[int]) -> str:
        try:
            return tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        except TypeError:  # tokenizer wrappers without the cleanup keyword
            return tok.decode(ids, skip_special_tokens=True)

    return decode


def _engine_logprobs_mode(llm) -> str:
    """The logprobs mode the engine actually runs with (best effort; 'unknown' when not introspectable)."""
    for obj in (getattr(llm, "llm_engine", None), llm):
        mc = getattr(obj, "model_config", None)
        mode = getattr(mc, "logprobs_mode", None)
        if mode is not None:
            return str(getattr(mode, "value", mode))
    return "unknown"


def run_configs(
    model_id: str,
    label: str,
    configs: list[dict],
    quantization: str | None = None,
    tp: int = 1,
    split: str = "test",
    limit: int | None = None,
    seed: int = SEED,
    max_model_len: int = 4096,
    gpu_memory_utilization: float = 0.90,
    max_tokens: int = 256,
    out_dir: Path = RUNS_DIR,
    with_negatives: bool = False,
    max_num_seqs: int | None = None,
    lowercase_filter: bool = True,
    with_logprobs: bool = False,
) -> dict[str, dict]:
    """Load the LLM once and evaluate several prompt configs on `split`.

    For each config a base report (`<label>-<name>`) and a redirect-rule report
    (`<label>-<name>-redir`) are written. v2/v3 shots come from a train-only pool that excludes
    every validation/test sentence text. Returns {report name: summary}.

    `with_negatives` additionally evaluates every config on the entity-free set of the SAME split
    (data/az_negatives_<split>.jsonl, sha-checked) and writes `extract_<label>-<name>_neg-<split>_n<N>.json`
    with false-positive metrics (the redirect rule cannot fire on these sentences, so there is one report per
    config). The negative shot pool (data/az_negatives_pool.jsonl, sha-checked, disjoint from both eval sets)
    is only loaded when a config uses `knn_mixed` / `knn_plus_neg`.

    `lowercase_filter` (default on) additionally writes the `-lc` variant (src.postprocess.lowercase_drop_report:
    predicted spans whose first token is lowercase are dropped) of every base report and every negatives
    report, `extract_<label>-<name>-lc_<split>_n<N>.json` (+ predictions), derived exactly like the originals.
    The `-redir` reports are not post-processed.

    `with_logprobs` (confidence-threshold runs) samples with `SamplingParams(logprobs=1)` (temperature 0 and structured outputs unchanged;
    the engine's logprobs mode is NOT overridden, so vLLM 0.14's default "raw_logprobs" applies: log-softmax of the
    unprocessed logits, i.e. before temperature, penalties and the JSON-grammar mask; vLLM always returns the logprob
    of the SAMPLED token in addition to the top-1). Every prediction record then carries `entity_confidences`
    (src.confidence) and every report records the mode and how many records could not be reconstructed.
    """
    if split not in WIKIANN_AZ_SHA256:
        raise ValueError(f"unknown split {split!r}")
    if with_negatives and split not in NEG_EVAL_SPLITS:
        raise ValueError(f"--with-negatives needs split in {NEG_EVAL_SPLITS}, got {split!r}")
    cfgs = [normalize_config(c) for c in configs]
    if len({c["name"] for c in cfgs}) != len(cfgs):
        raise ValueError("config names must be unique")

    os.environ.setdefault("VLLM_ATTENTION_BACKEND", "TRITON_ATTN")
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    import torch
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    def _load(name: str):
        cache = default_cache(name)
        sha = file_sha256(cache)
        if sha != WIKIANN_AZ_SHA256[name]:
            raise RuntimeError(f"{name} data sha256 mismatch: {sha} != {WIKIANN_AZ_SHA256[name]}")
        return load_wikiann_az(name, cache_path=cache), sha

    def _load_neg(name: str):
        path = negatives_path(name)
        sha = file_sha256(path)
        if sha != NEGATIVES_SHA256[name]:
            raise RuntimeError(f"negatives {name} sha256 mismatch: {sha} != {NEGATIVES_SHA256[name]}")
        return load_negatives(path), sha

    sents, data_sha = _load(split)
    neg_rows = neg_sha = None
    if with_negatives:
        neg_rows, neg_sha = _load_neg(split)
    need_pool = any(c["prompt"] != "v1" and c["shots"] in NEG_SHOT_MODES for c in cfgs)
    pool_sentences = pool_sha = None
    if need_pool:
        pool_rows, pool_sha = _load_neg("pool")
        pool_sentences = as_sentences(pool_rows)
        if neg_rows is not None:  # the negative few-shot pool must never contain an evaluated sentence
            overlap = {sentence_text(t) for t, _ in pool_sentences} & {sentence_text(r["tokens"]) for r in neg_rows}
            if overlap:
                raise RuntimeError(f"negative pool overlaps the {split} negatives: {sorted(overlap)[:3]}")
    retriever = None
    if any(c["prompt"] != "v1" for c in cfgs):
        train, _ = _load("train")
        val, _ = _load("validation")
        test, _ = _load("test")
        retriever = ShotRetriever.from_splits(train, val, test, negatives=pool_sentences)
    indices = sample_indices(len(sents), limit, seed)
    n = len(indices)
    neg_indices = sample_indices(len(neg_rows), limit, seed) if neg_rows is not None else []
    n_neg = len(neg_indices)

    llm = LLM(
        model=model_id,
        quantization=quantization,
        tensor_parallel_size=tp,
        dtype="half",
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        seed=seed,
        # Lower max_num_seqs when logprobs make the sampler warm-up (max_num_seqs dummy requests) OOM, e.g. 14B on 2x T4.
        **({"max_num_seqs": max_num_seqs} if max_num_seqs else {}),
    )
    sp_kwargs = {}
    decode = None
    logprobs_meta = None
    if with_logprobs:
        sp_kwargs["logprobs"] = 1
        decode = _make_decode(llm)
        logprobs_meta = {
            "enabled": True,
            "num_logprobs": 1,
            "mode_requested": "engine default (logprobs_mode not overridden)",
            "mode_engine": _engine_logprobs_mode(llm),
            "semantics": "logprob of each SAMPLED token; vLLM 'raw_logprobs' = before temperature/penalties/grammar mask",
        }
    sp = SamplingParams(
        temperature=0.0,
        max_tokens=max_tokens,
        structured_outputs=StructuredOutputsParams(json=EXTRACTION_JSON_SCHEMA),
        **sp_kwargs,
    )
    llm.chat([build_messages(sents[i][0]) for i in indices[:2]], sp, use_tqdm=False)  # warmup

    gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict] = {}

    def _convs(cfg: dict, token_lists: list[list[str]]) -> list[list[dict]]:
        if cfg["prompt"] == "v1":
            return [build_messages(t) for t in token_lists]
        builder = build_messages_v3 if cfg["prompt"] == "v3" else build_messages_v2
        if cfg["shots"] == "static":
            static_shots = retriever.static(cfg["k"], seed=seed)
            return [builder(t, static_shots) for t in token_lists]
        return [builder(t, retriever.shots_for(cfg["shots"], t, cfg["k"])) for t in token_lists]

    def _common_meta(cfg: dict, report_name: str, data_sha256: str, pred_name: str, wall_s: float, gen_tokens: int, pstats, recs: list[dict]):
        meta = {
            "runtime": "vllm",
            "vllm_version": vllm.__version__,
            "model_id": model_id,
            "label": label,
            "split": split,
            "config_name": cfg["name"],
            "config": cfg,
            "quantization": quantization or "fp16",
            "tensor_parallel_size": tp,
            "gpus": gpus,
            "max_model_len": max_model_len,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "seed": seed,
            "data_sha256": data_sha256,
            "predictions_file": pred_name,
            "batch_wall_s": round(wall_s, 2),
            "generated_tokens": gen_tokens,
            "throughput_tok_s": round(gen_tokens / wall_s, 2) if wall_s > 0 else 0.0,
            "prompt_tokens": pstats,
            "subset": None,
            "latency_note": "Single offline batch; per-request latency/TTFT not measured.",
        }
        if logprobs_meta is not None:
            meta["logprobs"] = {**logprobs_meta, **_logprob_meta(recs)}
        return meta

    def _write_lc(summary: dict, recs: list[dict], key: str, file_stem: str) -> None:
        lc_summary, lc_recs = lowercase_drop_report(summary, recs, seed=seed)
        write_predictions(out_dir / lc_summary["predictions_file"], lc_recs)
        (out_dir / lc_filename(f"{file_stem}.json")).write_text(
            json.dumps(lc_summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        results[key] = lc_summary
        if lc_summary.get("kind") == "negatives":
            print(
                f"[{lc_summary['model']}] FP sentence rate={lc_summary['false_positive_sentence_rate']} "
                f"{lc_summary['false_positive_sentence_rate_ci95']} dropped_spans={lc_summary['lc_dropped_spans']}"
            )
        else:
            print(
                f"[{lc_summary['model']}] F1={lc_summary['micro_f1']} {lc_summary['micro_f1_ci95']} "
                f"P={lc_summary['precision']} R={lc_summary['recall']} dropped_spans={lc_summary['lc_dropped_spans']}"
            )

    for cfg in cfgs:
        convs = _convs(cfg, [sents[i][0] for i in indices])

        t0 = time.perf_counter()
        outs = llm.chat(convs, sp, use_tqdm=True)
        wall_s = time.perf_counter() - t0

        records, gen_tokens, prompt_lens = _collect(indices, [sents[i] for i in indices], outs, decode=decode)
        redir_records = [{**r, "pred_before_redirect": r["pred"], "pred": redirect_postprocess(r["tokens"], r["pred"])} for r in records]

        prompt_stats = _prompt_stats(prompt_lens)
        for redirect, recs in ((False, records), (True, redir_records)):
            report_name = f"{label}-{cfg['name']}" + ("-redir" if redirect else "")
            pred_name = f"predictions_{report_name}_{split}_n{n}.jsonl"
            write_predictions(out_dir / pred_name, recs)
            summary = summarize_records(report_name, recs, seed=seed)
            summary["avg_latency_ms"] = None
            summary.update(_common_meta(cfg, report_name, data_sha, pred_name, wall_s, gen_tokens, prompt_stats, recs))
            summary.update({"redirect_rule": redirect, "examples": recs[:10]})
            (out_dir / f"extract_{report_name}_{split}_n{n}.json").write_text(
                json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            results[report_name] = summary
            if lowercase_filter and not redirect:
                _write_lc(summary, recs, f"{report_name}{LC_SUFFIX}", f"extract_{report_name}_{split}_n{n}")
            print(
                f"[{report_name}] {split} n={n}: F1={summary['micro_f1']} {summary['micro_f1_ci95']} "
                f"P={summary['precision']} R={summary['recall']} valid={summary['schema_validity_rate']} "
                f"truncated={summary['truncated_count']} prompt_tokens={prompt_stats}"
            )

        if neg_rows is None:
            continue
        # ---- entity-free sentences of the same split: false-positive measurement ----
        neg_convs = _convs(cfg, [neg_rows[i]["tokens"] for i in neg_indices])
        t0 = time.perf_counter()
        neg_outs = llm.chat(neg_convs, sp, use_tqdm=True)
        neg_wall_s = time.perf_counter() - t0
        neg_records, neg_gen, neg_plens = _collect(
            neg_indices,
            [(neg_rows[i]["tokens"], neg_rows[i]["tags"]) for i in neg_indices],
            neg_outs,
            extras=[{"id": neg_rows[i]["id"], "source": neg_rows[i]["source"]} for i in neg_indices],
            decode=decode,
        )
        neg_stats = _prompt_stats(neg_plens)
        report_name = f"{label}-{cfg['name']}"
        pred_name = f"predictions_{report_name}_neg-{split}_n{n_neg}.jsonl"
        write_predictions(out_dir / pred_name, neg_records)
        neg_summary = summarize_negatives(report_name, neg_records)
        neg_summary.update(_common_meta(cfg, report_name, neg_sha, pred_name, neg_wall_s, neg_gen, neg_stats, neg_records))
        neg_summary.update(
            {
                "negative_pool_sha256": pool_sha if cfg["prompt"] != "v1" and cfg["shots"] in NEG_SHOT_MODES else None,
                "examples": neg_records[:10],
                "false_positive_examples": false_positive_examples(neg_records),
            }
        )
        (out_dir / f"extract_{report_name}_neg-{split}_n{n_neg}.json").write_text(
            json.dumps(neg_summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        results[f"{report_name}_neg-{split}"] = neg_summary
        if lowercase_filter:
            _write_lc(
                neg_summary, neg_records, f"{report_name}{LC_SUFFIX}_neg-{split}", f"extract_{report_name}_neg-{split}_n{n_neg}"
            )
        print(
            f"[{report_name}] neg-{split} n={n_neg}: FP sentence rate={neg_summary['false_positive_sentence_rate']} "
            f"{neg_summary['false_positive_sentence_rate_ci95']} FP entities/sentence="
            f"{neg_summary['false_positive_entities_per_sentence']} by_source="
            f"{ {k: v['false_positive_sentence_rate'] for k, v in neg_summary['by_source'].items()} } "
            f"valid={neg_summary['schema_validity_rate']} truncated={neg_summary['truncated_count']} prompt_tokens={neg_stats}"
        )
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="vLLM batch guided-JSON NER eval on WikiANN az test")
    ap.add_argument("--model", required=True, help="HF model id, e.g. Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--label", required=True, help="Short label used in report file names")
    ap.add_argument("--quantization", default=None, help="e.g. awq; omit for fp16")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="Default: full test split (1000)")
    ap.add_argument("--split", default="test", choices=sorted(WIKIANN_AZ_SHA256), help="only with --configs")
    ap.add_argument("--configs", default=None, help="JSON list of prompt configs; omit for the legacy single v1 run")
    ap.add_argument(
        "--with-negatives",
        action="store_true",
        help="also evaluate each config on the entity-free negatives of the same split (needs --configs)",
    )
    ap.add_argument(
        "--no-lowercase-filter",
        action="store_true",
        help="--configs: do not write the -lc (lowercase-start spans dropped) report variants",
    )
    ap.add_argument(
        "--with-logprobs",
        action="store_true",
        help="--configs: sample with logprobs=1 and store per-entity confidences (entity_confidences) in every prediction record",
    )
    ap.add_argument("--max-model-len", type=int, default=None, help="default 2048 (legacy) / 4096 (--configs)")
    ap.add_argument("--gpu-mem-util", type=float, default=0.90)
    ap.add_argument("--max-num-seqs", type=int, default=None, help="vLLM max_num_seqs (default: engine default)")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--out-dir", default=str(RUNS_DIR))
    ap.add_argument("--allow-data-mismatch", action="store_true")
    args = ap.parse_args()
    if args.configs is not None:
        run_configs(
            model_id=args.model,
            label=args.label,
            configs=json.loads(args.configs),
            quantization=args.quantization,
            tp=args.tp,
            split=args.split,
            limit=args.limit,
            max_model_len=args.max_model_len or 4096,
            gpu_memory_utilization=args.gpu_mem_util,
            max_tokens=args.max_tokens,
            out_dir=Path(args.out_dir),
            with_negatives=args.with_negatives,
            lowercase_filter=not args.no_lowercase_filter,
            with_logprobs=args.with_logprobs,
            max_num_seqs=args.max_num_seqs,
        )
        return
    if args.with_negatives:
        ap.error("--with-negatives requires --configs")
    if args.with_logprobs:
        ap.error("--with-logprobs requires --configs")
    if args.split != "test":
        ap.error("--split other than test requires --configs")
    run(
        model_id=args.model,
        label=args.label,
        quantization=args.quantization,
        tp=args.tp,
        limit=args.limit,
        max_model_len=args.max_model_len or 2048,
        gpu_memory_utilization=args.gpu_mem_util,
        max_tokens=args.max_tokens,
        out_dir=Path(args.out_dir),
        allow_data_mismatch=args.allow_data_mismatch,
    )


if __name__ == "__main__":
    main()
