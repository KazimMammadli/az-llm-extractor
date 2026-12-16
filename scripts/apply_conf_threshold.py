"""Apply lowercase_drop + a confidence threshold (src.postprocess.conf_threshold_report) to saved reports.

Usage: python -m scripts.apply_conf_threshold --tau 0.9 reports/runs/extract_<label>-<name>_validation_n1000.json [...]

Every input is an UN-post-processed base report (WikiANN, or entity-free `"kind": "negatives"`) written by
`src.vllm_eval --with-logprobs`. For each, the lowercase rule is applied first, then every aligned span whose
entity confidence is below --tau is dropped, and
  extract_<label>-<name>-lc-conf<tau>_<split>_n<N>.json         (metrics recomputed with the evaluation's own summary code)
  predictions_<label>-<name>-lc-conf<tau>_<split>_n<N>.jsonl    (`pred`, `pred_before_lc`, `lc_dropped`, `conf_dropped`)
are written next to the input (or in --out-dir). Verify with `python -m src.verify_predictions`.

Guard: test-split reports are refused (before their content is read when the file name shows the split) unless
--allow-test is passed. The pre-registered confidence-threshold protocol touches test exactly once, for the (model, tau) chosen on
validation (reports/selection_confidence.json).
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.apply_postprocess import TestSplitRefused, _name_is_test  # noqa: E402
from src.extract import write_predictions  # noqa: E402
from src.postprocess import conf_filename, conf_threshold_report  # noqa: E402


def process_report(report_path: Path, tau: float, allow_test: bool = False, out_dir: Path | None = None) -> tuple[Path, dict]:
    """Write the lc + threshold report and predictions for one base report; returns (new report path, new report)."""
    report_path = Path(report_path)
    if not 0.0 <= tau <= 1.0:
        raise ValueError(f"tau must be in [0, 1], got {tau}")
    if _name_is_test(report_path.name) and not allow_test:
        raise TestSplitRefused(f"{report_path.name}: test-split report; pass --allow-test to process it")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("split", "test") == "test" and not allow_test:
        raise TestSplitRefused(f"{report_path.name}: split is 'test'; pass --allow-test to process it")
    if report.get("postprocess"):
        raise ValueError(f"{report_path.name}: already post-processed ({report['postprocess']})")
    if "predictions_file" not in report:
        raise ValueError(f"{report_path.name}: no predictions_file (legacy report)")
    if report.get("subset"):
        raise ValueError(f"{report_path.name}: subset reports are not supported")
    pred_path = report_path.parent / report["predictions_file"]
    if _name_is_test(pred_path.name) and not allow_test:
        raise TestSplitRefused(f"{pred_path.name}: test-split predictions; pass --allow-test to process them")
    records = [json.loads(line) for line in pred_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    new_report, new_records = conf_threshold_report(report, records, tau)
    out_dir = Path(out_dir) if out_dir is not None else report_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    write_predictions(out_dir / new_report["predictions_file"], new_records)
    out_path = out_dir / conf_filename(report_path.name, tau)
    out_path.write_text(json.dumps(new_report, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path, new_report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Apply lowercase_drop + a confidence threshold to extract_*.json reports")
    ap.add_argument("reports", nargs="+", help="base extract_*.json reports (WikiANN or negatives) from --with-logprobs runs")
    ap.add_argument("--tau", type=float, required=True, help="drop spans whose entity confidence is below this")
    ap.add_argument("--out-dir", default=None, help="default: next to each input report")
    ap.add_argument("--allow-test", action="store_true", help="permit test-split reports (refused by default)")
    args = ap.parse_args(argv)

    for rp in args.reports:
        try:
            out_path, rep = process_report(Path(rp), args.tau, allow_test=args.allow_test, out_dir=args.out_dir)
        except TestSplitRefused as exc:
            print(f"REFUSED {exc}", file=sys.stderr)
            return 2
        if rep.get("kind") == "negatives":
            metric = f"FP sentence rate={rep['false_positive_sentence_rate']} {rep['false_positive_sentence_rate_ci95']}"
        else:
            metric = f"F1={rep['micro_f1']} {rep['micro_f1_ci95']}"
        print(f"{out_path.name}: {metric} lc_dropped={rep['lc_dropped_spans']} conf_dropped={rep['conf_dropped_spans']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
