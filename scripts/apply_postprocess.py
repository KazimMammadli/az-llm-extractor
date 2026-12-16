"""Apply the lowercase_drop post-processing rule (src.postprocess) to saved evaluation reports.

Usage: python -m scripts.apply_postprocess reports/runs/extract_<label>-<name>_validation_n1000.json [...]

For every report (WikiANN, or entity-free `"kind": "negatives"`) this loads the report's predictions file,
drops every predicted span whose first token starts lowercase, and writes
  extract_<label>-<name>-lc_<split>_n<N>.json   (metrics recomputed with the evaluation's own summary code)
  predictions_<label>-<name>-lc_<split>_n<N>.jsonl   (`pred` filtered, `pred_before_lc`, `lc_dropped`)
next to the input (or in --out-dir). Run metadata is copied and `"postprocess": "lowercase_drop"` is added.
Verify the outputs with `python -m src.verify_predictions`.

Guard: reports of the TEST split are refused (before their content is read when the file name shows the
split) unless --allow-test is passed. The rule was fixed on train + validation first; see
reports/lowercase_rule_preregistration.md.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.extract import write_predictions  # noqa: E402
from src.postprocess import RULE_NAME, lc_filename, lowercase_drop_report  # noqa: E402


class TestSplitRefused(Exception):
    """A test-split report was passed without --allow-test."""

    __test__ = False  # not a pytest class


def _name_is_test(name: str) -> bool:
    return "_test_" in name or "neg-test" in name


def process_report(report_path: Path, allow_test: bool = False, out_dir: Path | None = None) -> tuple[Path, dict]:
    """Write the -lc report + predictions for one report; returns (new report path, new report dict)."""
    report_path = Path(report_path)
    if _name_is_test(report_path.name) and not allow_test:
        raise TestSplitRefused(f"{report_path.name}: test-split report; pass --allow-test to process it")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    split = report.get("split", "test")  # legacy reports without a split are test reports
    if split == "test" and not allow_test:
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

    new_report, new_records = lowercase_drop_report(report, records)
    out_dir = Path(out_dir) if out_dir is not None else report_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    write_predictions(out_dir / new_report["predictions_file"], new_records)
    out_path = out_dir / lc_filename(report_path.name)
    out_path.write_text(json.dumps(new_report, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path, new_report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=f"Apply the {RULE_NAME} post-processing rule to extract_*.json reports")
    ap.add_argument("reports", nargs="+", help="extract_*.json reports (WikiANN or negatives)")
    ap.add_argument("--out-dir", default=None, help="default: next to each input report")
    ap.add_argument("--allow-test", action="store_true", help="permit test-split reports (refused by default)")
    args = ap.parse_args(argv)

    for rp in args.reports:
        try:
            out_path, rep = process_report(Path(rp), allow_test=args.allow_test, out_dir=args.out_dir)
        except TestSplitRefused as exc:
            print(f"REFUSED {exc}", file=sys.stderr)
            return 2
        if rep.get("kind") == "negatives":
            metric = f"FP sentence rate={rep['false_positive_sentence_rate']} {rep['false_positive_sentence_rate_ci95']}"
        else:
            metric = f"F1={rep['micro_f1']} {rep['micro_f1_ci95']}"
        print(f"{out_path.name}: {metric} dropped_spans={rep['lc_dropped_spans']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
