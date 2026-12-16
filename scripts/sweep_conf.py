"""Offline confidence-threshold sweep on a VALIDATION WikiANN report and its entity-free (negatives) report.

Usage:
  python -m scripts.sweep_conf --wikiann-report reports/runs/extract_<label>-<name>_validation_n1000.json \\
      --neg-report reports/runs/extract_<label>-<name>_neg-validation_n245.json [--out-dir reports/runs]

Both reports must come from `src.vllm_eval --with-logprobs` (records carry `entity_confidences`) and be the
UN-post-processed base reports. For every tau of the pre-declared grid `src.postprocess.TAU_GRID`
([0, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.99]) the predictions are filtered by the lowercase rule first and
then by the confidence threshold (`src.postprocess.conf_threshold_records`) and re-scored with the evaluation's own
summary code: WikiANN micro-F1 with the bootstrap 95% CI (src.metrics.bootstrap_f1_ci via summarize_records) and the
entity-free false-positive sentence rate with its Wilson 95% CI (summarize_negatives). tau = 0 is exactly the `-lc` report.

Writes reports/runs/conf_sweep_<label>.json (+ .md table), consumed by `src.select_config --objective conf_select`.

Guard: test-split reports are refused (by file name, then by the report's `split`) unless --allow-test is passed.
"""

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.apply_postprocess import TestSplitRefused, _name_is_test  # noqa: E402
from src.config import RUNS_DIR  # noqa: E402
from src.extract import summarize_records  # noqa: E402
from src.negatives import summarize_negatives  # noqa: E402
from src.postprocess import TAU_GRID, conf_threshold_records  # noqa: E402

SWEEP_VERSION = 1


def sweep_path(label: str, out_dir: Path) -> Path:
    return Path(out_dir) / f"conf_sweep_{label}.json"


def model_size_b(model_id: str) -> float | None:
    """Parameter count in billions parsed from a HF model id ('Qwen/Qwen2.5-14B-Instruct-AWQ' -> 14.0)."""
    m = re.search(r"(\d+(?:\.\d+)?)[bB](?![a-zA-Z])", model_id.split("/")[-1])
    return float(m.group(1)) if m else None


def _load(report_path: Path, allow_test: bool) -> tuple[dict, list[dict]]:
    report_path = Path(report_path)
    if _name_is_test(report_path.name) and not allow_test:
        raise TestSplitRefused(f"{report_path.name}: test-split report; pass --allow-test to use it")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("split", "test") == "test" and not allow_test:
        raise TestSplitRefused(f"{report_path.name}: split is 'test'; pass --allow-test to use it")
    if report.get("postprocess"):
        raise ValueError(f"{report_path.name}: already post-processed ({report['postprocess']}); pass the base report")
    if "predictions_file" not in report:
        raise ValueError(f"{report_path.name}: no predictions_file")
    pred_path = report_path.parent / report["predictions_file"]
    if _name_is_test(pred_path.name) and not allow_test:
        raise TestSplitRefused(f"{pred_path.name}: test-split predictions; pass --allow-test to use them")
    records = [json.loads(line) for line in pred_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not records or any("entity_confidences" not in r for r in records):
        raise ValueError(f"{pred_path.name}: records carry no entity_confidences (run src.vllm_eval with --with-logprobs)")
    return report, records


def sweep(
    wikiann_report: Path,
    neg_report: Path,
    out_dir: Path = RUNS_DIR,
    allow_test: bool = False,
    grid: tuple[float, ...] = TAU_GRID,
    label: str | None = None,
) -> dict:
    """Run the sweep, write conf_sweep_<label>.json / .md into `out_dir`, return the result dict."""
    wrep, wrecs = _load(Path(wikiann_report), allow_test)
    nrep, nrecs = _load(Path(neg_report), allow_test)
    if wrep.get("kind") == "negatives" or nrep.get("kind") != "negatives":
        raise ValueError("expected a WikiANN report and a negatives report (in that order)")
    label = label or wrep.get("label")
    for key in ("label", "split", "config_name", "model_id", "quantization"):
        if wrep.get(key) != nrep.get(key):
            raise ValueError(f"WikiANN and negatives reports disagree on {key!r}: {wrep.get(key)!r} != {nrep.get(key)!r}")
    if label is None:
        raise ValueError("no label in the reports; pass label=")
    split = wrep["split"]
    seed = wrep.get("seed", 42)

    rows = []
    for tau in grid:
        w = conf_threshold_records(wrecs, tau)
        n = conf_threshold_records(nrecs, tau)
        ws = summarize_records(f"{wrep['model']}-lc-conf{tau:g}", w, seed=seed)
        ns = summarize_negatives(f"{nrep['model']}-lc-conf{tau:g}", n)
        rows.append(
            {
                "tau": tau,
                "micro_f1": ws["micro_f1"],
                "micro_f1_ci95": ws["micro_f1_ci95"],
                "precision": ws["precision"],
                "recall": ws["recall"],
                "false_positive_sentence_rate": ns["false_positive_sentence_rate"],
                "false_positive_sentence_rate_ci95": ns["false_positive_sentence_rate_ci95"],
                "false_positive_entities_per_sentence": ns["false_positive_entities_per_sentence"],
                "wikiann_lc_dropped_spans": sum(len(r["lc_dropped"]) for r in w),
                "wikiann_conf_dropped_spans": sum(len(r["conf_dropped"]) for r in w),
                "neg_lc_dropped_spans": sum(len(r["lc_dropped"]) for r in n),
                "neg_conf_dropped_spans": sum(len(r["conf_dropped"]) for r in n),
            }
        )
    out = {
        "sweep_version": SWEEP_VERSION,
        "label": label,
        "split": split,
        "config_name": wrep["config_name"],
        "config": wrep.get("config"),
        "model_id": wrep.get("model_id"),
        "model_size_b": model_size_b(wrep.get("model_id") or ""),
        "quantization": wrep.get("quantization"),
        "tensor_parallel_size": wrep.get("tensor_parallel_size"),
        "wikiann_report": Path(wikiann_report).name,
        "negatives_report": Path(neg_report).name,
        "wikiann_data_sha256": wrep.get("data_sha256"),
        "negatives_data_sha256": nrep.get("data_sha256"),
        "n_wikiann": len(wrecs),
        "n_negatives": len(nrecs),
        "wikiann_unscored_records": sum(1 for r in wrecs if r["entity_confidences"] is None),
        "negatives_unscored_records": sum(1 for r in nrecs if r["entity_confidences"] is None),
        "logprobs": wrep.get("logprobs"),
        "grid": list(grid),
        "rule": "lowercase_drop first, then drop aligned spans whose entity conf (exp of the mean sampled-token logprob over its text+type tokens) < tau",
        "rows": rows,
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sweep_path(label, out_dir).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / f"conf_sweep_{label}.md").write_text(to_markdown(out), encoding="utf-8")
    return out


def to_markdown(sw: dict) -> str:
    lines = [
        f"# Confidence-threshold sweep: {sw['label']} ({sw['config_name']}, split={sw['split']})",
        "",
        f"WikiANN report `{sw['wikiann_report']}` (n={sw['n_wikiann']}), negatives report `{sw['negatives_report']}` (n={sw['n_negatives']}). "
        "Spans starting lowercase are dropped first, then spans whose entity confidence is below tau. tau = 0 is the `-lc` report.",
        "",
        "| tau | WikiANN F1 (95% CI) | P | R | FP sentence rate (95% CI) | FP entities/sent | dropped spans WikiANN (conf) | dropped spans neg (conf) |",
        "|---:|---|---:|---:|---|---:|---:|---:|",
    ]
    for r in sw["rows"]:
        lines.append(
            f"| {r['tau']:g} | {r['micro_f1']:.4f} [{r['micro_f1_ci95'][0]:.4f}, {r['micro_f1_ci95'][1]:.4f}] | {r['precision']:.4f} | {r['recall']:.4f} "
            f"| {r['false_positive_sentence_rate']:.4f} [{r['false_positive_sentence_rate_ci95'][0]:.4f}, {r['false_positive_sentence_rate_ci95'][1]:.4f}] "
            f"| {r['false_positive_entities_per_sentence']:.4f} | {r['wikiann_conf_dropped_spans']} | {r['neg_conf_dropped_spans']} |"
        )
    lines.append("")
    if sw["wikiann_unscored_records"] or sw["negatives_unscored_records"]:
        lines.append(
            f"Records whose confidences could not be reconstructed (no threshold applied): WikiANN {sw['wikiann_unscored_records']}, "
            f"negatives {sw['negatives_unscored_records']}."
        )
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Confidence-threshold sweep on validation reports (pre-declared tau grid)")
    ap.add_argument("--wikiann-report", required=True)
    ap.add_argument("--neg-report", required=True)
    ap.add_argument("--label", default=None, help="default: the reports' label")
    ap.add_argument("--out-dir", default=str(RUNS_DIR))
    ap.add_argument("--allow-test", action="store_true", help="permit test-split reports (refused by default)")
    args = ap.parse_args(argv)
    try:
        sw = sweep(args.wikiann_report, args.neg_report, Path(args.out_dir), allow_test=args.allow_test, label=args.label)
    except TestSplitRefused as exc:
        print(f"REFUSED {exc}", file=sys.stderr)
        return 2
    print(f"{sw['label']} {sw['config_name']} split={sw['split']}")
    for r in sw["rows"]:
        print(
            f"tau={r['tau']:<5g} F1={r['micro_f1']} {r['micro_f1_ci95']} P={r['precision']} R={r['recall']} "
            f"FP-rate={r['false_positive_sentence_rate']} {r['false_positive_sentence_rate_ci95']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
