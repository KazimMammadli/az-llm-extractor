"""Pre-registered prompt-config selection on VALIDATION reports only.

Objective `f1` (default): argmax validation micro-F1 over reports/runs/extract_<label>-*_validation_n*.json;
ties -> fewer shots, then the variant without the redirect rule. Post-processed `-lc` reports are never candidates. Only reports whose own "split" field is
"validation" are considered, so a test report can never influence the choice.
The chosen config (base name + redirect flag) is printed as JSON on stdout.

Objective `fp_constrained` (entity-free false-positive control): among the configs that have BOTH a WikiANN
validation report and a negatives-validation report (`--with-negatives` run), choose the one with the LOWEST
`false_positive_sentence_rate`, subject to WikiANN validation micro-F1 >= baseline F1 - 0.01, where the baseline
is the config named exactly `--baseline` (default "v2-knn"). Ties -> higher WikiANN F1, then fewer shots, then
name. F1 is taken from the no-redirect report of each config (the redirect rule cannot affect entity-free
sentences). Writes reports/selection_neg_<label>.json with every candidate. The rule is fixed here, in code,
before any run.

Objective `conf_select` (larger model + per-entity confidence threshold): candidates are the
(model label, tau) rows of the validation sweeps `reports/runs/conf_sweep_<label>.json` (scripts/sweep_conf.py; every row
is lowercase_drop followed by the confidence threshold tau). Baseline = the 7B v3-knn_mixed-k16 sweep at tau = 0
(lc only). Choose the candidate with the lowest neg-validation false-positive sentence rate subject to WikiANN
validation micro-F1 >= baseline F1 - 0.005; ties -> higher F1 -> smaller model -> lower tau. Writes
reports/selection_confidence.json with every candidate and the rule text. The rule is fixed here, in code, before any run.
"""

import argparse
import json
import sys
from pathlib import Path

from src.config import REPORTS_DIR

RULE = "argmax validation micro-F1, pre-registered"


def runs_dir_of(reports_dir: Path) -> Path:
    """Folder with the raw run files: `<reports_dir>/runs` when it exists, else `reports_dir` itself (flat layout).

    Selection files are always written to `reports_dir`; the extract_*.json / conf_sweep_*.json inputs are read from here.
    """
    reports_dir = Path(reports_dir)
    runs = reports_dir / "runs"
    return runs if runs.is_dir() else reports_dir

F1_MARGIN = 0.01
RULE_FP = (
    "fp_constrained (pre-registered): among configs with a WikiANN validation report and a negatives-validation "
    "report, choose the lowest false_positive_sentence_rate on the negatives validation set subject to WikiANN "
    "validation micro-F1 (no-redirect report) >= baseline micro-F1 - 0.01 (baseline = the config named exactly "
    "'{baseline}'); ties -> higher WikiANN validation micro-F1, then fewer shots, then config name."
)


CONF_F1_MARGIN = 0.005
CONF_BASELINE_LABEL = "vllm-7b-fp16"
CONF_CONFIG_NAME = "v3-knn_mixed-k16"
RULE_CONF = (
    "conf_select (pre-registered): candidates are the (model label, tau) rows of the validation sweeps "
    "reports/runs/conf_sweep_<label>.json, every row = lowercase_drop followed by the entity-confidence threshold tau "
    "(tau in the pre-declared grid {grid}); baseline = '{baseline}' config '{config}' at tau = 0 (lc only); choose the "
    "candidate with the lowest false_positive_sentence_rate on the negatives validation set subject to WikiANN "
    "validation micro-F1 >= baseline micro-F1 - {margin}; ties -> higher WikiANN validation micro-F1, then smaller "
    "model (parameter count), then lower tau, then label."
)


def load_candidates(label: str, reports_dir: Path) -> list[dict]:
    cands = []
    for p in sorted(runs_dir_of(reports_dir).glob(f"extract_{label}-*_validation_n*.json")):
        rep = json.loads(p.read_text(encoding="utf-8"))
        if rep.get("split") != "validation" or rep.get("label") != label or "config" not in rep:
            continue
        if rep.get("kind") == "negatives":  # defensive: negatives reports are handled by select_fp_constrained
            continue
        if rep.get("postprocess"):  # -lc reports are post-hoc variants, not prompt configs
            continue
        cfg = rep["config"]
        cands.append(
            {
                "report": p.name,
                "name": rep["model"].removeprefix(f"{label}-"),  # e.g. v2-knn-k8-redir
                "config": cfg,
                "redirect": bool(rep.get("redirect_rule")),
                "micro_f1": rep["micro_f1"],
                "ci95": rep["micro_f1_ci95"],
                "n_shots": cfg.get("n_shots", cfg.get("k", 0)),
            }
        )
    return cands


def select(label: str, reports_dir: Path = REPORTS_DIR) -> dict:
    cands = load_candidates(label, reports_dir)
    if not cands:
        raise SystemExit(f"no validation reports found for label {label!r} in {reports_dir}")
    best = min(cands, key=lambda c: (-c["micro_f1"], c["n_shots"], c["redirect"], c["name"]))
    cfg = best["config"]
    chosen = {
        "name": cfg["name"],
        "prompt": cfg["prompt"],
        "shots": cfg["shots"],
        "k": cfg["k"],
        "redirect": best["redirect"],
    }
    out = {
        "label": label,
        "chosen": chosen,
        "chosen_report_name": best["name"],
        "chosen_validation_micro_f1": best["micro_f1"],
        "candidates": [
            {"name": c["name"], "micro_f1": c["micro_f1"], "ci95": c["ci95"]}
            for c in sorted(cands, key=lambda c: -c["micro_f1"])
        ],
        "rule": RULE,
    }
    (reports_dir / f"selection_{label}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def load_fp_candidates(label: str, reports_dir: Path) -> tuple[list[dict], list[str]]:
    """Configs with both a WikiANN-validation (no-redirect) report and a negatives-validation report."""
    wiki: dict[str, dict] = {}
    for p in sorted(runs_dir_of(reports_dir).glob(f"extract_{label}-*_validation_n*.json")):
        rep = json.loads(p.read_text(encoding="utf-8"))
        if rep.get("split") != "validation" or rep.get("label") != label or "config" not in rep:
            continue
        if rep.get("kind") == "negatives" or rep.get("redirect_rule") or rep.get("postprocess"):
            continue
        wiki[rep["config"]["name"]] = {"report": p.name, "rep": rep}
    neg: dict[str, dict] = {}
    for p in sorted(runs_dir_of(reports_dir).glob(f"extract_{label}-*_neg-validation_n*.json")):
        rep = json.loads(p.read_text(encoding="utf-8"))
        if rep.get("kind") != "negatives" or rep.get("split") != "validation" or rep.get("label") != label:
            continue
        if rep.get("postprocess"):
            continue
        neg[rep["config"]["name"]] = {"report": p.name, "rep": rep}
    cands, skipped = [], []
    for name in sorted(set(wiki) | set(neg)):
        if name not in wiki or name not in neg:
            skipped.append(f"{name}: missing {'wikiann' if name not in wiki else 'negatives'} validation report")
            continue
        w, n = wiki[name]["rep"], neg[name]["rep"]
        cfg = w["config"]
        cands.append(
            {
                "name": name,
                "config": cfg,
                "wikiann_report": wiki[name]["report"],
                "negatives_report": neg[name]["report"],
                "micro_f1": w["micro_f1"],
                "ci95": w["micro_f1_ci95"],
                "false_positive_sentence_rate": n["false_positive_sentence_rate"],
                "false_positive_sentence_rate_ci95": n["false_positive_sentence_rate_ci95"],
                "false_positive_entities_per_sentence": n["false_positive_entities_per_sentence"],
                "n_shots": cfg.get("n_shots", cfg.get("k", 0)),
            }
        )
    return cands, skipped


def select_fp_constrained(
    label: str, baseline: str = "v2-knn", reports_dir: Path = REPORTS_DIR, margin: float = F1_MARGIN
) -> dict:
    cands, skipped = load_fp_candidates(label, reports_dir)
    if not cands:
        raise SystemExit(f"no config with both WikiANN and negatives validation reports for label {label!r} in {reports_dir}")
    base = next((c for c in cands if c["name"] == baseline), None)
    if base is None:
        raise SystemExit(f"baseline config {baseline!r} has no complete validation reports for label {label!r}")
    floor = base["micro_f1"] - margin
    for c in cands:
        c["eligible"] = c["micro_f1"] + 1e-9 >= floor  # reports store 4-decimal F1 values
    eligible = [c for c in cands if c["eligible"]]  # always contains the baseline
    best = min(eligible, key=lambda c: (c["false_positive_sentence_rate"], -c["micro_f1"], c["n_shots"], c["name"]))
    cfg = best["config"]
    chosen = {"name": cfg["name"], "prompt": cfg["prompt"], "shots": cfg["shots"], "k": cfg["k"], "redirect": False}
    out = {
        "label": label,
        "objective": "fp_constrained",
        "baseline": {
            "name": baseline,
            "micro_f1": base["micro_f1"],
            "false_positive_sentence_rate": base["false_positive_sentence_rate"],
        },
        "f1_margin": margin,
        "f1_floor": round(floor, 4),
        "chosen": chosen,
        "chosen_report_name": best["name"],
        "chosen_validation_micro_f1": best["micro_f1"],
        "chosen_false_positive_sentence_rate": best["false_positive_sentence_rate"],
        "candidates": sorted(
            cands, key=lambda c: (not c["eligible"], c["false_positive_sentence_rate"], -c["micro_f1"], c["n_shots"], c["name"])
        ),
        "skipped": skipped,
        "rule": RULE_FP.format(baseline=baseline),
    }
    (reports_dir / f"selection_neg_{label}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def select_conf(
    labels: list[str],
    baseline_label: str = CONF_BASELINE_LABEL,
    config_name: str = CONF_CONFIG_NAME,
    reports_dir: Path = REPORTS_DIR,
    margin: float = CONF_F1_MARGIN,
    out_name: str = "selection_confidence.json",
) -> dict:
    """Pre-registered (model, tau) selection from validation sweeps; see the module docstring (objective conf_select)."""
    from src.postprocess import TAU_GRID

    if baseline_label not in labels:
        raise SystemExit(f"baseline label {baseline_label!r} must be among the swept labels {labels}")
    sweeps: dict[str, dict] = {}
    for lab in labels:
        p = runs_dir_of(reports_dir) / f"conf_sweep_{lab}.json"
        if not p.exists():
            raise SystemExit(f"no sweep for label {lab!r}: {p} missing")
        sw = json.loads(p.read_text(encoding="utf-8"))
        if sw.get("split") != "validation" or sw.get("label") != lab:
            raise SystemExit(f"{p.name}: not a validation sweep of label {lab!r} (split={sw.get('split')!r})")
        if sw.get("config_name") != config_name:
            raise SystemExit(f"{p.name}: config {sw.get('config_name')!r} != required {config_name!r}")
        if [float(t) for t in sw.get("grid", [])] != [float(t) for t in TAU_GRID]:
            raise SystemExit(f"{p.name}: grid {sw.get('grid')} is not the pre-declared grid {list(TAU_GRID)}")
        sweeps[lab] = sw
    base_row = next((r for r in sweeps[baseline_label]["rows"] if r["tau"] == 0), None)
    if base_row is None:
        raise SystemExit(f"baseline sweep {baseline_label!r} has no tau = 0 row")
    floor = base_row["micro_f1"] - margin
    cands = []
    for lab, sw in sweeps.items():
        for r in sw["rows"]:
            cands.append(
                {
                    "label": lab,
                    "model_id": sw["model_id"],
                    "quantization": sw["quantization"],
                    "tensor_parallel_size": sw["tensor_parallel_size"],
                    "model_size_b": sw["model_size_b"],
                    "tau": r["tau"],
                    "micro_f1": r["micro_f1"],
                    "ci95": r["micro_f1_ci95"],
                    "false_positive_sentence_rate": r["false_positive_sentence_rate"],
                    "false_positive_sentence_rate_ci95": r["false_positive_sentence_rate_ci95"],
                    "false_positive_entities_per_sentence": r["false_positive_entities_per_sentence"],
                    "eligible": r["micro_f1"] + 1e-9 >= floor,  # reports store 4-decimal F1 values
                }
            )

    def key(c):
        size = c["model_size_b"] if c["model_size_b"] is not None else float("inf")
        return (c["false_positive_sentence_rate"], -c["micro_f1"], size, c["tau"], c["label"])

    eligible = [c for c in cands if c["eligible"]]  # always contains the baseline row
    best = min(eligible, key=key)
    cfg = sweeps[best["label"]]["config"] or {}
    out = {
        "objective": "conf_select",
        "labels": labels,
        "baseline": {
            "label": baseline_label,
            "config_name": config_name,
            "tau": 0,
            "micro_f1": base_row["micro_f1"],
            "false_positive_sentence_rate": base_row["false_positive_sentence_rate"],
        },
        "f1_margin": margin,
        "f1_floor": round(floor, 4),
        "chosen": {
            "label": best["label"],
            "model_id": best["model_id"],
            "quantization": best["quantization"],
            "tensor_parallel_size": best["tensor_parallel_size"],
            "config": {k: cfg.get(k) for k in ("name", "prompt", "shots", "k")},
            "tau": best["tau"],
        },
        "chosen_validation_micro_f1": best["micro_f1"],
        "chosen_false_positive_sentence_rate": best["false_positive_sentence_rate"],
        "candidates": sorted(cands, key=lambda c: (not c["eligible"],) + key(c)),
        "rule": RULE_CONF.format(grid=list(TAU_GRID), baseline=baseline_label, config=config_name, margin=margin),
    }
    (Path(reports_dir) / out_name).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Pick the prompt config by a pre-registered validation rule")
    ap.add_argument("--label", default=None, help="f1 / fp_constrained objectives")
    ap.add_argument("--labels", default=None, help="conf_select: comma-separated model labels with a conf_sweep_<label>.json")
    ap.add_argument("--baseline-label", default=CONF_BASELINE_LABEL, help="conf_select: label of the baseline sweep (tau = 0)")
    ap.add_argument("--reports-dir", default=str(REPORTS_DIR))
    ap.add_argument("--objective", choices=("f1", "fp_constrained", "conf_select"), default="f1")
    ap.add_argument("--baseline", default="v2-knn", help="fp_constrained: baseline config name")
    args = ap.parse_args()
    if args.objective == "conf_select":
        if not args.labels:
            ap.error("--objective conf_select needs --labels")
        out = select_conf([x for x in args.labels.split(",") if x], args.baseline_label, reports_dir=Path(args.reports_dir))
        for c in out["candidates"]:
            print(
                f"{c['label']:16s} tau={c['tau']:<5g} F1={c['micro_f1']} {c['ci95']} FP-rate={c['false_positive_sentence_rate']} "
                f"{c['false_positive_sentence_rate_ci95']} eligible={c['eligible']}",
                file=sys.stderr,
            )
        print(json.dumps(out["chosen"], ensure_ascii=False))
        return
    if not args.label:
        ap.error("--label is required for this objective")
    if args.objective == "fp_constrained":
        out = select_fp_constrained(args.label, args.baseline, Path(args.reports_dir))
        for c in out["candidates"]:
            print(
                f"{c['name']:28s} F1={c['micro_f1']} {c['ci95']} FP-rate={c['false_positive_sentence_rate']} "
                f"{c['false_positive_sentence_rate_ci95']} eligible={c['eligible']}",
                file=sys.stderr,
            )
        print(json.dumps(out["chosen"], ensure_ascii=False))
        return
    out = select(args.label, Path(args.reports_dir))
    for c in out["candidates"]:
        print(f"{c['name']:28s} F1={c['micro_f1']} {c['ci95']}", file=sys.stderr)
    print(json.dumps(out["chosen"], ensure_ascii=False))


if __name__ == "__main__":
    main()
