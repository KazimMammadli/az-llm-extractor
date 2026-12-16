"""lowercase_drop post-processing: the rule, the report rewriter (scripts/apply_postprocess.py) and verification.

No network, no GPU, no real report/data files.
"""

import json

import pytest

from scripts import apply_postprocess as ap
from src import postprocess as pp
from src import select_config, verify_predictions as vp
from src.extract import summarize_records, write_predictions
from src.negatives import summarize_negatives


# ------------------------------------------------------------------ rule
@pytest.mark.parametrize(
    "token,expected",
    [
        ("bakı", True), ("qapıçı", True), ("ı", True), ("ə", True), ("ö", True), ("ü", True), ("ş", True), ("ç", True),
        ("ğ", True), ("i", True), ("iPhone", True), ("hücumçusu", True),
        ("Bakı", False), ("İ", False), ("İlham", False), ("Ə", False), ("Əli", False), ("Ö", False), ("I", False),
        ("ABŞ", False),
        ("1990", False), ("5-ci", False), ("(", False), ("«Bakı»", False), ("-", False), ("_x", False), ("", False),
    ],
)
def test_starts_lowercase(token, expected):
    assert pp.starts_lowercase(token) is expected


def test_starts_lowercase_only_looks_at_the_first_character():
    assert pp.starts_lowercase("bAKI") is True
    assert pp.starts_lowercase("Bakı") is False and pp.starts_lowercase("İlham") is False


def test_drop_keeps_capitalised_and_drops_lowercase_spans():
    tokens = ["Əli", "qapıçı", "ilə", "bakı", "şəhəri", "ni", "Gəncə", "(", "rayon", ")", "və", "ə"]
    bio = ["B-PER", "O", "O", "B-LOC", "I-LOC", "O", "B-LOC", "I-LOC", "I-LOC", "I-LOC", "O", "B-ORG"]
    before = list(bio)
    new, dropped = pp.drop_lowercase_spans(tokens, bio)
    assert bio == before  # input untouched
    assert new == ["B-PER", "O", "O", "O", "O", "O", "B-LOC", "I-LOC", "I-LOC", "I-LOC", "O", "O"]
    assert dropped == [("bakı şəhəri", "LOC"), ("ə", "ORG")]
    # a capitalised span with lowercase inner tokens is kept whole
    assert pp.drop_lowercase_spans(["Bakı", "şəhəri"], ["B-LOC", "I-LOC"]) == (["B-LOC", "I-LOC"], [])
    # nothing to do
    assert pp.drop_lowercase_spans(["a"], ["O"]) == (["O"], [])
    assert pp.drop_lowercase_spans([], []) == ([], [])


def test_drop_uses_the_span_start_only_and_is_deterministic():
    tokens = ["1990", "il", "-", "Qarabağ", "klubu"]
    bio = ["B-ORG", "I-ORG", "O", "B-ORG", "I-ORG"]
    assert pp.drop_lowercase_spans(tokens, bio) == (bio, [])  # digit-initial span kept
    assert pp.drop_lowercase_spans(tokens, bio) == pp.drop_lowercase_spans(tokens, bio)
    with pytest.raises(ValueError, match="length mismatch"):
        pp.drop_lowercase_spans(["a", "b"], ["O"])


def test_module_documents_the_train_statistic():
    assert "51 of 12925" in pp.__doc__ and "before any test use" in pp.__doc__
    assert (pp.TRAIN_LOWERCASE_SPANS, pp.TRAIN_TOTAL_SPANS) == (51, 12925)


def test_lc_filename():
    assert pp.lc_filename("extract_vllm-3b-fp16-v3-knn_mixed_validation_n1000.json") == "extract_vllm-3b-fp16-v3-knn_mixed-lc_validation_n1000.json"
    assert pp.lc_filename("extract_x-v3-knn_mixed_neg-validation_n245.json") == "extract_x-v3-knn_mixed-lc_neg-validation_n245.json"
    assert pp.lc_filename("predictions_a_b_validation_n3.jsonl") == "predictions_a_b-lc_validation_n3.jsonl"
    with pytest.raises(ValueError):
        pp.lc_filename("extract_qwen2.5-3b-q4_n100.json")


# ------------------------------------------------------------------ report rewriting
def _rec(i, tokens, gold, pred, **extra):
    return {
        "index": i, "dataset_index": i, "tokens": tokens, "gold": gold, "pred": pred, "raw": "{}", "valid_json": True,
        "request_error": False, "done_reason": "stop", "truncated": False, "total_ms": 0.0,
        "aligned_entities": sum(p.startswith("B-") for p in pred), "predicted_entities": sum(p.startswith("B-") for p in pred), **extra,
    }


SENTS = [
    (["Əli", "Bakıda", "yaşayır"], ["B-PER", "B-LOC", "O"]),
    (["Qarabağ", "klubu", "qalib", "gəldi"], ["B-ORG", "O", "O", "O"]),
    (["Leyla", "Gəncədə", "oxuyur"], ["B-PER", "B-LOC", "O"]),
]
PREDS = [
    ["B-PER", "B-LOC", "B-ORG"],  # "yaşayır" is a lowercase false positive
    ["B-ORG", "I-ORG", "O", "O"],  # "Qarabağ klubu" boundary error, capitalised -> kept
    ["B-PER", "B-LOC", "O"],
]
NEG_ROWS = [
    {"tokens": ["bu", "gün", "hava", "yaxşıdır"], "tags": ["O"] * 4, "source": "wiki", "id": "wiki-0"},
    {"tokens": ["Sabah", "yağış", "yağacaq"], "tags": ["O"] * 3, "source": "wiki", "id": "wiki-1"},
    {"tokens": ["Anam", "plov", "bişirdi"], "tags": ["O"] * 3, "source": "synthetic_handwritten", "id": "syn-0"},
]
NEG_PREDS = [["B-LOC", "O", "O", "O"], ["B-LOC", "O", "O"], ["O", "B-ORG", "O"]]  # lowercase FPs in sentences 0 and 2


def _write_wiki_report(d, split="validation", name="lab-v3-knn", fname=None):
    recs = [_rec(i, t, g, p) for i, ((t, g), p) in enumerate(zip(SENTS, PREDS))]
    pred_name = f"predictions_{name}_{split}_n3.jsonl"
    write_predictions(d / pred_name, recs)
    rep = summarize_records(name, recs, seed=42)
    rep.update({"label": "lab", "split": split, "seed": 42, "runtime": "vllm", "config": {"name": "v3-knn", "k": 8}, "avg_latency_ms": None,
                "predictions_file": pred_name, "subset": None, "redirect_rule": False, "examples": recs[:10]})
    path = d / (fname or f"extract_{name}_{split}_n3.json")
    path.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    return path, rep


def _write_neg_report(d, split="validation", name="lab-v3-knn"):
    recs = [_rec(i, r["tokens"], r["tags"], p, id=r["id"], source=r["source"]) for i, (r, p) in enumerate(zip(NEG_ROWS, NEG_PREDS))]
    pred_name = f"predictions_{name}_neg-{split}_n3.jsonl"
    write_predictions(d / pred_name, recs)
    rep = summarize_negatives(name, recs)
    rep.update({"label": "lab", "split": split, "seed": 42, "runtime": "vllm", "config": {"name": "v3-knn", "k": 8},
                "predictions_file": pred_name, "negative_pool_sha256": "abc", "examples": recs[:10]})
    path = d / f"extract_{name}_neg-{split}_n3.json"
    path.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    return path, rep


def test_apply_to_wikiann_report_end_to_end(tmp_path):
    path, rep = _write_wiki_report(tmp_path)
    out_path, new = ap.process_report(path)
    assert out_path == tmp_path / "extract_lab-v3-knn-lc_validation_n3.json"
    assert json.loads(out_path.read_text(encoding="utf-8")) == new
    assert new["postprocess"] == "lowercase_drop" and new["model"] == "lab-v3-knn-lc"
    assert new["predictions_file"] == "predictions_lab-v3-knn-lc_validation_n3.jsonl"
    assert new["lc_dropped_spans"] == 1
    for k in ("label", "split", "seed", "runtime", "config", "subset", "redirect_rule", "avg_latency_ms"):
        assert new[k] == rep[k]  # run metadata copied (avg_latency_ms stays None as in vllm_eval reports)
    assert new["micro_f1"] > rep["micro_f1"] and new["precision"] > rep["precision"]
    assert "micro_f1_ci95" in new and len(new["micro_f1_ci95"]) == 2
    recs = [json.loads(line) for line in (tmp_path / new["predictions_file"]).read_text(encoding="utf-8").splitlines()]
    assert recs[0]["pred_before_lc"] == PREDS[0] and recs[0]["pred"] == ["B-PER", "B-LOC", "O"]
    assert recs[0]["lc_dropped"] == [["yaşayır", "ORG"]] and recs[1]["lc_dropped"] == [] and recs[1]["pred"] == PREDS[1]
    # the original report and predictions are untouched
    assert json.loads(path.read_text(encoding="utf-8")) == rep
    # same code path as the evaluation: metrics equal a direct recomputation on the filtered predictions
    direct = summarize_records(new["model"], recs, seed=42)
    assert all(new[k] == v for k, v in direct.items() if k not in ("model", "avg_latency_ms"))
    sents = [(t, g) for t, g in SENTS]
    assert vp.verify_report(out_path, sents) == []
    assert vp.verify_report(path, sents) == []  # originals still verify


def test_apply_to_negatives_report_end_to_end(tmp_path):
    path, rep = _write_neg_report(tmp_path)
    assert rep["false_positive_sentence_rate"] == round(3 / 3, 4)
    out_path, new = ap.process_report(path)
    assert out_path == tmp_path / "extract_lab-v3-knn-lc_neg-validation_n3.json"
    assert new["kind"] == "negatives" and new["postprocess"] == "lowercase_drop" and new["lc_dropped_spans"] == 2
    assert new["false_positive_sentences"] == 1 and new["false_positive_sentence_rate"] == round(1 / 3, 4)
    assert new["false_positive_entities"] == 1 and new["negative_pool_sha256"] == "abc"
    assert new["by_source"]["synthetic_handwritten"]["false_positive_sentences"] == 0
    assert new["raw_predicted_sentence_rate"] == rep["raw_predicted_sentence_rate"]  # raw emissions unchanged
    assert [e["id"] for e in new["false_positive_examples"]] == ["wiki-1"]
    assert new["false_positive_sentence_rate"] == summarize_negatives("x", [json.loads(line) for line in (tmp_path / new["predictions_file"]).read_text(encoding="utf-8").splitlines()])["false_positive_sentence_rate"]
    assert vp.verify_report(out_path, NEG_ROWS) == []


def test_verify_detects_tampered_lc_reports(tmp_path):
    path, _ = _write_wiki_report(tmp_path)
    out_path, new = ap.process_report(path)
    pred_path = tmp_path / new["predictions_file"]
    original = pred_path.read_text(encoding="utf-8")
    lines = [json.loads(line) for line in original.splitlines()]
    # 1. pred edited so it is no longer rule(pred_before_lc)
    lines[1]["pred"] = ["O"] * 4
    pred_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in lines), encoding="utf-8")
    assert any("not lowercase_drop" in e for e in vp.verify_report(out_path, SENTS))
    # 2. lc_dropped edited
    lines = [json.loads(line) for line in original.splitlines()]
    lines[0]["lc_dropped"] = []
    pred_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in lines), encoding="utf-8")
    assert any("lc_dropped differs" in e for e in vp.verify_report(out_path, SENTS))
    # 3. fields missing
    lines = [json.loads(line) for line in original.splitlines()]
    del lines[2]["pred_before_lc"]
    pred_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in lines), encoding="utf-8")
    assert any("missing pred_before_lc" in e for e in vp.verify_report(out_path, SENTS))
    pred_path.write_text(original, encoding="utf-8")
    # 4. a stored metric disagrees
    rep = json.loads(out_path.read_text(encoding="utf-8"))
    out_path.write_text(json.dumps(dict(rep, micro_f1=0.99)), encoding="utf-8")
    assert any("micro_f1" in e for e in vp.verify_report(out_path, SENTS))
    # 4b. the stored dropped-span count disagrees
    out_path.write_text(json.dumps(dict(rep, lc_dropped_spans=5)), encoding="utf-8")
    assert any("lc_dropped_spans" in e for e in vp.verify_report(out_path, SENTS))
    # 5. unknown postprocess tag
    out_path.write_text(json.dumps(dict(rep, postprocess="other")), encoding="utf-8")
    assert any("unknown postprocess" in e for e in vp.verify_report(out_path, SENTS))


def test_cli_main_and_verify_cli(tmp_path, monkeypatch, capsys):
    p1, _ = _write_wiki_report(tmp_path)
    p2, _ = _write_neg_report(tmp_path)
    assert ap.main([str(p1), str(p2), "--out-dir", str(tmp_path / "out")]) == 0
    out = capsys.readouterr().out
    assert "extract_lab-v3-knn-lc_validation_n3.json: F1=" in out and "FP sentence rate=0.3333" in out
    outs = sorted(str(f) for f in (tmp_path / "out").glob("extract_*.json"))
    assert len(outs) == 2 and len(list((tmp_path / "out").glob("predictions_*.jsonl"))) == 2
    monkeypatch.setattr(vp, "load_split", lambda split: SENTS)
    monkeypatch.setattr(vp, "load_neg_split", lambda split: NEG_ROWS)
    monkeypatch.setattr("sys.argv", ["verify", *outs])
    with pytest.raises(SystemExit) as ex:
        vp.main()
    assert ex.value.code == 0
    assert "postprocess=lowercase_drop" in capsys.readouterr().out


def test_already_processed_and_unsupported_reports_are_refused(tmp_path):
    path, _ = _write_wiki_report(tmp_path)
    out_path, _ = ap.process_report(path)
    with pytest.raises(ValueError, match="already post-processed"):
        ap.process_report(out_path)
    with pytest.raises(ValueError, match="pred_before_lc"):
        pp.apply_to_records([{"tokens": ["a"], "pred": ["O"], "pred_before_lc": ["O"]}])
    legacy = tmp_path / "extract_legacy_validation_n3.json"
    legacy.write_text(json.dumps({"model": "m", "split": "validation"}), encoding="utf-8")
    with pytest.raises(ValueError, match="no predictions_file"):
        ap.process_report(legacy)


def test_test_split_is_refused_without_allow_test(tmp_path, capsys):
    # by file name: refused without even reading the file (it does not exist)
    ghost = tmp_path / "extract_lab-v3-knn_test_n3.json"
    with pytest.raises(ap.TestSplitRefused):
        ap.process_report(ghost)
    ghost_neg = tmp_path / "extract_lab-v3-knn_neg-test_n3.json"
    with pytest.raises(ap.TestSplitRefused):
        ap.process_report(ghost_neg)
    assert ap.main([str(ghost)]) == 2 and "REFUSED" in capsys.readouterr().err
    assert not list(tmp_path.glob("*-lc*"))

    # by the report's own split, with a neutral file name; and a legacy report without split (defaults to test)
    path, _ = _write_wiki_report(tmp_path, split="test", fname="extract_neutral.json")
    with pytest.raises(ap.TestSplitRefused, match="split is 'test'"):
        ap.process_report(path)
    rep = json.loads(path.read_text(encoding="utf-8"))
    del rep["split"]
    path.write_text(json.dumps(rep), encoding="utf-8")
    with pytest.raises(ap.TestSplitRefused):
        ap.process_report(path)
    assert not list(tmp_path.glob("*-lc*"))

    # an explicit flag lifts the guard (both the name-based and the split-based one)
    (tmp_path / "t").mkdir()
    wp, _ = _write_wiki_report(tmp_path / "t", split="test")
    assert ap.main([str(wp)]) == 2
    assert ap.main([str(wp), "--allow-test"]) == 0
    assert (tmp_path / "t" / "extract_lab-v3-knn-lc_test_n3.json").exists()
    assert vp.verify_report(tmp_path / "t" / "extract_lab-v3-knn-lc_test_n3.json", SENTS) == []


def test_select_config_ignores_lc_reports(tmp_path):
    for name, f1, fp in (("v2-knn", 0.82, 0.60), ("v3-knn_mixed", 0.82, 0.40)):
        rep = {"model": f"lab-{name}", "label": "lab", "split": "validation", "micro_f1": f1, "micro_f1_ci95": [0.8, 0.84],
               "redirect_rule": False, "config": {"name": name, "prompt": "v3", "shots": "knn", "k": 8, "n_shots": 8}}
        (tmp_path / f"extract_lab-{name}_validation_n1000.json").write_text(json.dumps(rep), encoding="utf-8")
        neg = {"kind": "negatives", "model": f"lab-{name}", "label": "lab", "split": "validation", "false_positive_sentence_rate": fp,
               "false_positive_sentence_rate_ci95": [0.0, 1.0], "false_positive_entities_per_sentence": fp,
               "config": rep["config"]}
        (tmp_path / f"extract_lab-{name}_neg-validation_n245.json").write_text(json.dumps(neg), encoding="utf-8")
        # -lc variants with better numbers: must not become candidates or overwrite the plain reports
        lc = dict(rep, model=f"lab-{name}-lc", micro_f1=0.99, postprocess="lowercase_drop")
        (tmp_path / f"extract_lab-{name}-lc_validation_n1000.json").write_text(json.dumps(lc), encoding="utf-8")
        lcn = dict(neg, model=f"lab-{name}-lc", false_positive_sentence_rate=0.0, postprocess="lowercase_drop")
        (tmp_path / f"extract_lab-{name}-lc_neg-validation_n245.json").write_text(json.dumps(lcn), encoding="utf-8")
    out = select_config.select_fp_constrained("lab", "v2-knn", tmp_path)
    assert {c["name"] for c in out["candidates"]} == {"v2-knn", "v3-knn_mixed"}
    assert {c["false_positive_sentence_rate"] for c in out["candidates"]} == {0.6, 0.4}
    assert {c["micro_f1"] for c in select_config.select("lab", tmp_path)["candidates"]} == {0.82}
