from unittest.mock import patch

from src.data import sample_sentences
from src.extract import extract_sentence
from src.hitl import bio_to_labelstudio_results, compute_hitl_summary
from src.metrics import bootstrap_f1_ci, evaluate_bio, extract_spans
from src.runtime import InferenceStats
from src.schema import (
    EXTRACTION_JSON_SCHEMA,
    Entity,
    ExtractionResult,
    entities_to_bio,
    entities_to_bio_with_stats,
)


def test_entities_to_bio_exact_and_multiword():
    tokens = ["İlham", "Əliyev", "Bakı", "Dövlət", "Universitetində", "çıxış", "etdi", "."]
    ents = [
        Entity(text="İlham Əliyev", type="PER"),
        Entity(text="Bakı Dövlət Universitetində", type="ORG"),
    ]
    bio = entities_to_bio(tokens, ents)
    assert bio == ["B-PER", "I-PER", "B-ORG", "I-ORG", "I-ORG", "O", "O", "O"]


def test_entities_to_bio_order_independent_and_repeated():
    tokens = ["Bakı", "Dövlət", "Universiteti", "Bakıda", "yerləşir"]
    ents = [
        Entity(text="Bakı", type="LOC"),
        Entity(text="Bakı Dövlət Universiteti", type="ORG"),
    ]
    bio = entities_to_bio(tokens, ents)
    assert bio == ["B-ORG", "I-ORG", "I-ORG", "B-LOC", "O"]


def test_entities_to_bio_repeated_same_entity():
    tokens = ["Bakı", "və", "Bakı"]
    ents = [Entity(text="Bakı", type="LOC"), Entity(text="Bakı", type="LOC")]
    assert entities_to_bio(tokens, ents) == ["B-LOC", "O", "B-LOC"]


def test_entities_to_bio_empty_and_longer_than_tokens():
    assert entities_to_bio(["Bakı", "Dövlət"], [Entity(text="", type="LOC")]) == ["O", "O"]
    assert entities_to_bio(["Bakı", "Dövlət"], [Entity(text="Bakı Dövlət Universiteti", type="ORG")]) == ["O", "O"]


# --- A1: Azerbaijani suffix whitelist (no arbitrary prefix matches) ---
def test_a1_suffix_whitelist_rejects_derivations_and_truncations():
    assert entities_to_bio(["Bakılılar"], [Entity(text="Bakı", type="LOC")]) == ["O"]
    assert entities_to_bio(["Kürdəmir", "rayonu"], [Entity(text="Kür", type="LOC")]) == ["O", "O"]
    assert entities_to_bio(["anası"], [Entity(text="Ana", type="PER")]) == ["O"]
    assert entities_to_bio(["Bakı", "Dövlət", "Universiteti"], [Entity(text="Bakı Dövlət Univ", type="ORG")]) == [
        "O",
        "O",
        "O",
    ]


def test_a1_suffix_whitelist_allows_valid_inflections():
    assert entities_to_bio(["Bakıda"], [Entity(text="Bakı", type="LOC")]) == ["B-LOC"]
    assert entities_to_bio(["Universitetində"], [Entity(text="Universitet", type="ORG")]) == ["B-ORG"]
    assert entities_to_bio(["Kəlbəcər", "rayonunda"], [Entity(text="Kəlbəcər rayonu", type="LOC")]) == [
        "B-LOC",
        "I-LOC",
    ]
    assert entities_to_bio(["Odessaya"], [Entity(text="Odessa", type="LOC")]) == ["B-LOC"]


def test_a1_suffix_whitelist_vowel_accusative_and_locative_adjective():
    # Accusative after a vowel-final stem (-nı/-ni/-nu/-nü)
    assert entities_to_bio(["Bakını"], [Entity(text="Bakı", type="LOC")]) == ["B-LOC"]
    assert entities_to_bio(["Fransanı"], [Entity(text="Fransa", type="LOC")]) == ["B-LOC"]
    assert entities_to_bio(["Şuşanı"], [Entity(text="Şuşa", type="LOC")]) == ["B-LOC"]
    # Locative adjective (-dakı/-dəki/-takı/-təki)
    assert entities_to_bio(["Bakıdakı"], [Entity(text="Bakı", type="LOC")]) == ["B-LOC"]
    assert entities_to_bio(["Gəncədəki"], [Entity(text="Gəncə", type="LOC")]) == ["B-LOC"]
    # Derivations stay rejected
    assert entities_to_bio(["Bakılı"], [Entity(text="Bakı", type="LOC")]) == ["O"]
    assert entities_to_bio(["anası"], [Entity(text="Ana", type="PER")]) == ["O"]


# --- A2: Quotes (``/'') and dashes (-/—) punctuation normalization ---
def test_a2_punct_quotes_and_dashes():
    tokens_q = ["``", "Şəfqət", "bacısı", "''"]
    assert entities_to_bio(tokens_q, [Entity(text="`` Şəfqət bacısı ''", type="ORG")]) == [
        "B-ORG",
        "I-ORG",
        "I-ORG",
        "I-ORG",
    ]
    assert entities_to_bio(tokens_q, [Entity(text='"Şəfqət bacısı"', type="ORG")]) == [
        "B-ORG",
        "I-ORG",
        "I-ORG",
        "I-ORG",
    ]
    tokens_d = ["Bakı", "-", "Gəncə"]
    assert entities_to_bio(tokens_d, [Entity(text="Bakı-Gəncə", type="LOC")]) == ["B-LOC", "I-LOC", "I-LOC"]
    tokens_em = ["Bakı", "—", "Sumqayıt"]
    assert entities_to_bio(tokens_em, [Entity(text="Bakı—Sumqayıt", type="LOC")]) == ["B-LOC", "I-LOC", "I-LOC"]


# --- A3: NFD normalization consistency ---
def test_a3_nfd_normalization_alignment_and_offsets():
    nfd_semkir = "S\u0327\u0259mkir"  # NFD Şəmkir
    tokens = [nfd_semkir, "Bakıda"]
    ents = [Entity(text="Şəmkir", type="LOC"), Entity(text="Bakı", type="LOC")]
    bio, aligned = entities_to_bio_with_stats(tokens, ents)
    assert bio == ["B-LOC", "B-LOC"]
    assert aligned == 2
    ls = bio_to_labelstudio_results(tokens, bio)
    assert ls[0]["value"]["start"] == 0
    assert ls[0]["value"]["text"] == "Şəmkir"
    assert ls[1]["value"]["text"] == "Bakıda"


# --- A4 & A5: Strict IOB2 extract_spans + one-to-one error_breakdown invariants ---
def test_a5_strict_iob2_extract_spans():
    assert extract_spans(["I-PER", "I-PER"]) == []
    assert extract_spans(["B-PER", "I-LOC"]) == [("PER", 0, 1)]
    assert extract_spans(["B-PER", "I-PER", "O", "I-ORG"]) == [("PER", 0, 2)]


def test_a4_one_to_one_error_breakdown_invariants():
    # Case 1: 1 gold split into 2 preds
    gold1 = [["B-ORG", "I-ORG", "I-ORG", "I-ORG"]]
    pred1 = [["B-ORG", "I-ORG", "B-LOC", "I-LOC"]]
    ev1 = evaluate_bio(gold1, pred1)
    gb1 = ev1["error_breakdown"]
    pb1 = ev1["pred_error_breakdown"]
    assert sum(gb1[k] for k in ("correct", "wrong_type", "boundary", "boundary_and_type", "missed")) == 1
    assert sum(pb1[k] for k in ("correct", "wrong_type", "boundary", "boundary_and_type", "spurious")) == 2
    assert pb1["spurious"] == 1

    # Case 2: 2 golds merged into 1 pred
    gold2 = [["B-LOC", "B-LOC"]]
    pred2 = [["B-LOC", "I-LOC"]]
    ev2 = evaluate_bio(gold2, pred2)
    gb2 = ev2["error_breakdown"]
    pb2 = ev2["pred_error_breakdown"]
    assert sum(gb2[k] for k in ("correct", "wrong_type", "boundary", "boundary_and_type", "missed")) == 2
    assert sum(pb2[k] for k in ("correct", "wrong_type", "boundary", "boundary_and_type", "spurious")) == 1
    assert gb2["missed"] == 1


# --- A6: HITL calculation & sensitivity ---
def test_a6_hitl_calculation_and_sensitivity():
    gold = [["B-PER", "I-PER", "O", "B-LOC"]]
    pred = [["B-PER", "I-PER", "B-ORG", "O"]]
    summary = compute_hitl_summary("m", gold, pred, latencies=[100.0])
    # 2 gold spans * 8s = 16s manual; 1 correct*1.5 + 1 spurious*5 + 1 missed*8 = 14.5s
    assert summary["total_gold_spans"] == 2
    assert summary["total_pred_spans"] == 2
    assert summary["estimated_manual_seconds"] == 16.0
    assert summary["estimated_hitl_seconds"] == 14.5
    assert "sensitivity" in summary
    assert len(summary["sensitivity"]) == 4


# --- A7 & A8: extract_sentence mock (valid, invalid, exception, truncated) ---
def test_a7_a8_extract_sentence_modes():
    toks = ["İlham", "Əliyev", "Bakıda"]
    with patch(
        "src.extract.ollama_chat",
        return_value=InferenceStats('{"entities":[{"text":"İlham Əliyev","type":"PER"}]}', 10, 5, 100.0, 20.0, 50.0, 1.0, 12, "stop"),
    ):
        bio, meta = extract_sentence("m", toks)
        assert bio == ["B-PER", "I-PER", "O"]
        assert meta["valid_json"] is True
        assert meta["request_error"] is False
        assert meta["truncated"] is False
        assert meta["aligned_entities"] == 1
        assert meta["predicted_entities"] == 1

    with patch(
        "src.extract.ollama_chat",
        return_value=InferenceStats("{bad json", 10, 5, 100.0, 20.0, 50.0, 1.0, 12, "length"),
    ):
        bio, meta = extract_sentence("m", toks)
        assert bio == ["O", "O", "O"]
        assert meta["valid_json"] is False
        assert meta["truncated"] is True
        assert meta["request_error"] is False

    with patch("src.extract.ollama_chat", side_effect=TimeoutError("timeout")):
        bio, meta = extract_sentence("m", toks)
        assert bio == ["O", "O", "O"]
        assert meta["request_error"] is True
        assert meta["valid_json"] is False


# --- A9 & B: bootstrap CI, determinism, Label Studio offsets ---
def test_a9_bootstrap_f1_ci():
    gold = [["B-PER", "O"], ["B-LOC", "O"], ["O", "B-ORG"]]
    pred = [["B-PER", "O"], ["O", "O"], ["O", "B-ORG"]]
    f1, lo, hi = bootstrap_f1_ci(gold, pred, n=100, seed=42)
    assert 0.0 <= lo <= f1 <= hi <= 1.0


def test_sample_sentences_determinism():
    sents = [(["a", str(i)], ["O", "O"]) for i in range(20)]
    assert sample_sentences(sents, limit=5, seed=42) == sample_sentences(sents, limit=5, seed=42)


def test_extraction_result_schema_strictness():
    assert "entities" in EXTRACTION_JSON_SCHEMA.get("required", [])
    assert EXTRACTION_JSON_SCHEMA.get("additionalProperties") is False
    raw = '{"entities": [{"text": "Azərbaycan", "type": "LOC"}]}'
    res = ExtractionResult.model_validate_json(raw)
    assert len(res.entities) == 1
    assert res.entities[0].type == "LOC"


def test_bio_to_labelstudio_offsets():
    tokens = ["``", "Şəfqət", "''", "Bakıdadır"]
    bio = ["B-ORG", "I-ORG", "I-ORG", "B-LOC"]
    res = bio_to_labelstudio_results(tokens, bio)
    assert len(res) == 2
    assert res[0]["value"] == {"start": 0, "end": 12, "text": "`` Şəfqət ''", "labels": ["ORG"]}
    assert res[1]["value"] == {"start": 13, "end": 22, "text": "Bakıdadır", "labels": ["LOC"]}


def test_few_shot_examples_are_grounded_and_typed():
    import json

    from src import extract as X

    for user, asst in ((X.FEW_SHOT_USER_1, X.FEW_SHOT_ASST_1), (X.FEW_SHOT_USER_2, X.FEW_SHOT_ASST_2)):
        ents = ExtractionResult.model_validate_json(asst).entities
        bio, aligned = entities_to_bio_with_stats(user.split(), ents)
        assert aligned == len(ents)
    types = {e["type"] for a in (X.FEW_SHOT_ASST_1, X.FEW_SHOT_ASST_2) for e in json.loads(a)["entities"]}
    assert types == {"PER", "ORG", "LOC"}


def test_sample_indices_match_sample_sentences():
    from src.data import sample_indices

    sents = [([str(i)], ["O"]) for i in range(50)]
    idx = sample_indices(len(sents), 10, seed=42)
    assert idx == sorted(idx) and len(idx) == 10
    assert [sents[i] for i in idx] == sample_sentences(sents, 10, seed=42)
    assert sample_indices(len(sents), None) == list(range(50))
    assert sample_indices(len(sents), 999) == list(range(50))


def test_build_messages_shared_prompt():
    from src.extract import SYSTEM_PROMPT, build_messages

    msgs = build_messages(["Bakı", "gözəldir", "."])
    assert msgs[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert msgs[-1]["content"] == "Bakı gözəldir ."


def test_parse_and_align_and_summarize_records():
    from src.extract import parse_and_align, summarize_records

    toks = ["İlham", "Əliyev", "Bakıda", "idi", "."]
    gold = ["B-PER", "I-PER", "B-LOC", "O", "O"]
    bio, valid, aligned, n_pred = parse_and_align(
        toks, '{"entities": [{"text": "İlham Əliyev", "type": "PER"}, {"text": "Moskva", "type": "LOC"}]}'
    )
    assert valid and aligned == 1 and n_pred == 2
    assert bio == ["B-PER", "I-PER", "O", "O", "O"]
    assert parse_and_align(toks, "not json") == (["O"] * 5, False, 0, 0)

    def rec(pred, **kw):
        base = {"tokens": toks, "gold": gold, "pred": pred, "valid_json": True, "request_error": False,
                "truncated": False, "total_ms": 10.0, "eval_tps": 0.0, "vram_mb": -1,
                "aligned_entities": 1, "predicted_entities": 2}
        base.update(kw)
        return base

    records = [rec(bio), rec(gold, aligned_entities=2, predicted_entities=2), rec(["O"] * 5, request_error=True,
               valid_json=False, aligned_entities=0, predicted_entities=0, total_ms=0.0)]
    s = summarize_records("m", records, seed=42)
    assert s["n_sentences"] == 3 and s["n_answered"] == 2 and s["request_error_count"] == 1
    assert s["schema_validity_rate"] == 1.0
    assert s["grounding_rate"] == 0.75
    assert s["avg_latency_ms"] == 10.0
    assert sum(s["error_breakdown"][k] for k in ("correct", "wrong_type", "boundary", "boundary_and_type", "missed")) == 6


def test_verify_predictions_detects_tampering(tmp_path):
    import json

    from src.extract import summarize_records, write_predictions
    from src.verify_predictions import verify_report

    sents = [(["Bakı", "gözəldir"], ["B-LOC", "O"]), (["İlham", "gəldi"], ["B-PER", "O"])]
    records = [
        {"index": k, "dataset_index": k, "tokens": t, "gold": g, "pred": g, "raw": "", "valid_json": True,
         "request_error": False, "done_reason": "stop", "truncated": False, "total_ms": 0.0,
         "aligned_entities": 1, "predicted_entities": 1}
        for k, (t, g) in enumerate(sents)
    ]
    write_predictions(tmp_path / "p.jsonl", records)
    summary = summarize_records("m", records)
    summary.update({"predictions_file": "p.jsonl", "subset": None})
    rp = tmp_path / "r.json"
    rp.write_text(json.dumps(summary), encoding="utf-8")
    assert verify_report(rp, sents) == []

    summary["micro_f1"] = 0.99
    rp.write_text(json.dumps(summary), encoding="utf-8")
    assert any("micro_f1" in e for e in verify_report(rp, sents))

    bad_sents = [(["Bakı", "gözəldir"], ["O", "O"]), sents[1]]
    summary["micro_f1"] = 1.0
    rp.write_text(json.dumps(summary), encoding="utf-8")
    assert any("gold" in e for e in verify_report(rp, bad_sents))


def test_vllm_eval_end_to_end_with_fake_vllm(tmp_path, monkeypatch):
    """Exercise src.vllm_eval.run without a GPU: fake vllm/torch modules echo gold-derived JSON."""
    import json
    import sys
    import types

    from src import vllm_eval
    from src.metrics import extract_spans
    from src.verify_predictions import verify_report

    sents = [([f"Şəhər{i}", "Bakıda", "idi", "."], ["O", "B-LOC", "O", "O"]) for i in range(120)]
    monkeypatch.setattr(vllm_eval, "load_wikiann_az", lambda *a, **k: sents)
    monkeypatch.setattr(vllm_eval, "file_sha256", lambda p: vllm_eval.WIKIANN_AZ_TEST_SHA256)

    class _Out:
        def __init__(self, text):
            self.outputs = [types.SimpleNamespace(text=text, token_ids=[0] * 7, finish_reason="stop")]

    class FakeLLM:
        def __init__(self, **kw):
            self.kw = kw

        def chat(self, convs, sp, use_tqdm=False):
            outs = []
            for conv in convs:
                toks = conv[-1]["content"].split()
                gold = next(g for t, g in sents if t == toks)
                ents = [{"text": " ".join(toks[s:e]), "type": t} for t, s, e in extract_spans(gold)]
                outs.append(_Out(json.dumps({"entities": ents}, ensure_ascii=False)))
            return outs

    fake_vllm = types.SimpleNamespace(LLM=FakeLLM, SamplingParams=lambda **kw: kw, __version__="fake")
    fake_sp = types.SimpleNamespace(StructuredOutputsParams=lambda **kw: kw)
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(device_count=lambda: 0, get_device_name=lambda i: "")
    )
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", fake_sp)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    full = vllm_eval.run("fake/model", "fake", out_dir=tmp_path)
    assert full["n_sentences"] == 120 and full["micro_f1"] == 1.0 and full["schema_validity_rate"] == 1.0
    assert full["generated_tokens"] == 120 * 7
    assert (tmp_path / "predictions_fake_n120.jsonl").exists()
    sub = json.loads((tmp_path / "extract_fake_n100.json").read_text(encoding="utf-8"))
    assert sub["n_sentences"] == 100 and sub["subset"] == {"limit": 100, "seed": 42, "of": 120}
    assert verify_report(tmp_path / "extract_fake_n120.json", sents) == []
    assert verify_report(tmp_path / "extract_fake_n100.json", sents) == []
