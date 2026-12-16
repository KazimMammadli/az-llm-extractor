"""Per-entity confidences from vLLM logprobs, confidence-threshold post-processing, sweep, conf_select.

No network, no GPU, no real data files: tokenizers are byte-level fakes (so Azerbaijani letters really get split
across tokens), vLLM is a fake module.
"""

import json
import math
import random
import sys
import types

import pytest

from scripts import apply_conf_threshold as act
from scripts import sweep_conf as sc
from scripts.apply_postprocess import TestSplitRefused
from src import confidence as cf
from src import postprocess as pp
from src import select_config, verify_predictions as vp, vllm_eval
from src.config import NEGATIVES_SHA256, WIKIANN_AZ_SHA256
from src.extract import summarize_records, write_predictions
from src.metrics import extract_spans
from src.negatives import summarize_negatives
from src.schema import Entity, entities_to_bio_with_spans, entities_to_bio_with_stats


# ------------------------------------------------------------------ fake byte-level tokenizer
class ByteTok:
    """Token id -> byte string; decode = utf-8 'replace' of the concatenation (like HF byte-level BPE).

    Splitting the UTF-8 bytes of a text anywhere (even inside a character) gives a valid token sequence.
    """

    def __init__(self):
        self.vocab: list[bytes] = []
        self.index: dict[bytes, int] = {}
        self.special: set[int] = set()

    def tid(self, b: bytes, special=False) -> int:
        if b not in self.index:
            self.index[b] = len(self.vocab)
            self.vocab.append(b)
            if special:
                self.special.add(self.index[b])
        return self.index[b]

    def encode(self, text: str, cuts: list[int] | int = 1) -> list[int]:
        data = text.encode("utf-8")
        if isinstance(cuts, int):
            pieces = [data[i : i + cuts] for i in range(0, len(data), cuts)]
        else:
            pts = [0] + sorted(set(cuts)) + [len(data)]
            pieces = [data[a:b] for a, b in zip(pts, pts[1:]) if b > a]
        return [self.tid(p) for p in pieces]

    def decode(self, ids, skip_special_tokens=True, clean_up_tokenization_spaces=False):
        return b"".join(self.vocab[i] for i in ids if not (skip_special_tokens and i in self.special)).decode("utf-8", errors="replace")

    def byte_ranges(self, ids) -> list[tuple[int, int]]:
        out, pos = [], 0
        for i in ids:
            n = 0 if i in self.special else len(self.vocab[i])
            out.append((pos, pos + n))
            pos += n
        return out


def answer(ents) -> str:
    return json.dumps({"entities": [{"text": t, "type": ty} for t, ty in ents]}, ensure_ascii=False)


# ------------------------------------------------------------------ offsets
def test_token_char_ranges_ascii_and_special_tokens():
    tok = ByteTok()
    ids = tok.encode("ab cd", cuts=2) + [tok.tid(b"<eos>", special=True)]
    ranges = cf.token_char_ranges(ids, tok.decode, "ab cd")
    assert ranges == [(0, 2), (2, 4), (4, 5), (5, 5)]  # the special token has an empty range at the end


def test_token_char_ranges_multibyte_chars_split_across_tokens():
    tok = ByteTok()
    text = "aƏb"  # Ə = 2 bytes
    ids = tok.encode(text, cuts=1)
    assert len(ids) == 4
    ranges = cf.token_char_ranges(ids, tok.decode, text)
    # token 1 holds the first byte of Ə: it touches Ə, as does token 2 which completes it
    assert ranges == [(0, 1), (1, 2), (1, 2), (2, 3)]
    # a 3-byte character cut into three single-byte tokens ("₼" = E2 82 BC)
    text = "x₼y"
    ranges = cf.token_char_ranges(tok.encode(text, cuts=1), tok.decode, text)
    assert ranges == [(0, 1), (1, 2), (1, 2), (1, 2), (2, 3)]


def test_token_char_ranges_rejects_inconsistent_text_and_tolerates_cut_tail():
    tok = ByteTok()
    ids = tok.encode("abc", cuts=1)
    with pytest.raises(cf.ConfidenceError):
        cf.token_char_ranges(ids, tok.decode, "abd")
    assert cf.token_char_ranges([], tok.decode, "") == []
    # generation cut inside a character: engine text lacks the trailing replacement char, ranges stay valid
    ids = tok.encode("aƏ", cuts=1)[:2]
    assert cf.token_char_ranges(ids, tok.decode, "a") == [(0, 1), (1, 1)]


def test_token_char_ranges_rejects_non_prefix_decoders():
    odd = lambda ids: "".join(map(str, reversed(ids)))  # noqa: E731 - prefix decodes are not prefixes of the full decode
    with pytest.raises(cf.ConfidenceError):
        cf.token_char_ranges([1, 2, 3], odd)


# ------------------------------------------------------------------ JSON scanner
def test_scan_entities_positions_and_escapes():
    text = '{"entities": [{"text": "Əli \\"X\\" \\u018f", "type": "PER"}, {"text": "Bakı", "type": "LOC"}]}'
    refs = cf.scan_entities(text)
    assert [(r.text, r.type) for r in refs] == [('Əli "X" Ə', "PER"), ("Bakı", "LOC")]
    t0, t1 = refs[0].text_range, refs[1].text_range
    assert text[slice(*t0)] == 'Əli \\"X\\" \\u018f'  # raw content, quotes excluded
    assert text[slice(*t1)] == "Bakı" and text[slice(*refs[1].type_range)] == "LOC"
    assert cf.scan_entities('{"entities": []}') == []
    assert cf.scan_entities(' {\n "entities" : [ ] } \n') == []


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "[]",
        '{"entities": [',
        '{"entities": [{"text": "a"}]}',
        '{"entities": [{"text": "a", "type": 1}]}',
        '{"entities": [{"text": "a", "type": "PER", "x": "y"}]}',
        '{"entities": []} x',
        '{"entities": [], "entities": []}',
        '{"other": []}',
        '{"entities": [{"text": "a", "type": "PER"} {"text": "b", "type": "PER"}]}',
    ],
)
def test_scan_entities_rejects_non_schema_json(bad):
    with pytest.raises(cf.ConfidenceError):
        cf.scan_entities(bad)


# ------------------------------------------------------------------ confidences
ENTS = [("Əliyev Şəmistan", "PER"), ("Bakıda", "LOC"), ("Azərbaycan Dövlət Universiteti", "ORG")]


def _oracle(text, ents, byte_ranges, lps):
    """Byte-level oracle: a token counts for an entity iff its bytes intersect the entity's text or type value bytes."""
    data = text.encode("utf-8")
    out, cursor = [], 0
    for t, ty in ents:
        spans = []
        for val in (t, ty):
            needle = json.dumps(val, ensure_ascii=False)[1:-1].encode("utf-8")
            pos = data.index(needle, cursor)
            spans.append((pos, pos + len(needle)))
            cursor = pos + len(needle)
        sel = [lp for (a, b), lp in zip(byte_ranges, lps) if any(a < e and s < b for s, e in spans)]
        out.append((math.exp(sum(sel) / len(sel)), math.exp(min(sel))))
    return out


@pytest.mark.parametrize("seed", range(12))
def test_entity_confidences_match_byte_oracle_for_random_token_splits(seed):
    rng = random.Random(seed)
    tok = ByteTok()
    text = answer(ENTS)
    nbytes = len(text.encode("utf-8"))
    cuts = rng.sample(range(1, nbytes), rng.randint(nbytes // 4, nbytes - 1))  # random merges, may cut inside characters
    ids = tok.encode(text, cuts)
    lps = [-rng.random() * 3 for _ in ids]
    got = cf.entity_confidences(text, ids, lps, tok.decode)
    want = _oracle(text, ENTS, tok.byte_ranges(ids), lps)
    assert [(g["text"], g["type"]) for g in got] == ENTS
    for g, (conf, cmin) in zip(got, want):
        assert g["conf"] == pytest.approx(conf, abs=2e-6) and g["conf_min"] == pytest.approx(cmin, abs=2e-6)
        assert 0 < g["conf_min"] <= g["conf"] <= 1


def test_entity_confidences_aggregation_is_mean_logprob_over_text_and_type_tokens_only():
    tok = ByteTok()
    text = answer([("Bakı", "LOC"), ("Əli", "PER")])
    # tokens: pieces chosen so that value tokens are easy to pick
    pieces = ['{"entities": [{"text": "', "Bak", 'ı", "type": "', "LOC", '"}, {"text": "', "Ə", "li", '", "type": "', "PER", '"}]}']
    assert "".join(pieces) == text
    ids = [tok.tid(p.encode()) for p in pieces]
    lps = [-9.0, -0.1, -0.3, -0.2, -9.0, -1.0, -0.5, -0.7, -0.4, -9.0]  # -9 = structural tokens that must be ignored
    got = cf.entity_confidences(text, ids, lps, tok.decode)
    # entity 0: tokens "Bak" and 'ı", "type": "' (overlaps the value tail) and "LOC"
    assert got[0]["conf"] == pytest.approx(math.exp((-0.1 - 0.3 - 0.2) / 3), abs=1e-6)
    assert got[0]["conf_min"] == pytest.approx(math.exp(-0.3), abs=1e-6)
    # entity 1: "Ə", "li", "PER"; the token '", "type": "' starts with the closing quote (not content) and is excluded
    assert got[1]["conf"] == pytest.approx(math.exp((-1.0 - 0.5 - 0.4) / 3), abs=1e-6)
    assert got[1]["conf_min"] == pytest.approx(math.exp(-1.0), abs=1e-6)


def test_entity_confidences_split_character_counts_both_tokens():
    tok = ByteTok()
    text = answer([("Ə", "PER")])
    ids = tok.encode(text, cuts=1)
    lps = [-5.0] * len(ids)
    i_hi = text.encode("utf-8").index("Ə".encode("utf-8"))  # byte index of the first byte of Ə
    lps[i_hi], lps[i_hi + 1] = -1.0, -3.0  # both halves of the character are entity tokens
    type_start = text.encode("utf-8").index(b"PER")
    for j in range(3):
        lps[type_start + j] = -0.0
    got = cf.entity_confidences(text, ids, lps, tok.decode)[0]
    assert got["conf"] == pytest.approx(math.exp((-1.0 - 3.0 + 0.0 * 3) / 5), abs=1e-6)
    assert got["conf_min"] == pytest.approx(math.exp(-3.0), abs=1e-6)


def test_entity_confidences_errors():
    tok = ByteTok()
    text = answer([("Bakı", "LOC")])
    ids = tok.encode(text, cuts=4)
    with pytest.raises(cf.ConfidenceError):
        cf.entity_confidences(text, ids, [-0.1] * (len(ids) - 1), tok.decode)
    with pytest.raises(cf.ConfidenceError):
        cf.entity_confidences(text, ids, [float("nan")] * len(ids), tok.decode)
    empty = answer([("", "LOC")])  # empty text value: only the type tokens are scored
    got = cf.entity_confidences(empty, tok.encode(empty, cuts=1), [-0.5] * len(empty), tok.decode)
    assert got[0]["text"] == "" and got[0]["conf"] == pytest.approx(math.exp(-0.5), abs=1e-6)
    # -inf is a legitimate (huge negative) logprob: confidence 0, not an error
    got = cf.entity_confidences(text, ids, [float("-inf")] * len(ids), tok.decode)
    assert got[0]["conf"] == 0.0 and got[0]["conf_min"] == 0.0


def test_sampled_logprobs_and_confidences_for_output_never_crash():
    tok = ByteTok()
    tokens = ["Əli", "Bakıda", "idi"]
    text = answer([("Əli", "PER"), ("Bakıda", "LOC")])
    ids = tok.encode(text, cuts=3)
    other = len(tok.vocab) + 5
    lp = lambda x: types.SimpleNamespace(logprob=x, rank=1, decoded_token="?")  # noqa: E731
    good = [{t: lp(-0.1), other: lp(-3.0)} for t in ids]
    assert cf.sampled_logprobs(ids, good) == [-0.1] * len(ids)
    assert cf.sampled_logprobs(ids[:1], [{ids[0]: -0.2}]) == [-0.2]  # plain floats accepted
    res = cf.confidences_for_output(tokens, text, ids, good, tok.decode)
    assert [(r["text"], r["type"], r["aligned"]) for r in res] == [("Əli", "PER", True), ("Bakıda", "LOC", True)]
    assert all(r["conf"] == pytest.approx(math.exp(-0.1), abs=1e-6) for r in res)
    # failures -> None, never an exception
    assert cf.confidences_for_output(tokens, text, ids, None, tok.decode) is None
    assert cf.confidences_for_output(tokens, text, ids, good[:-1], tok.decode) is None
    assert cf.confidences_for_output(tokens, text, ids, [{**g} for g in good[:-1]] + [{other: lp(-1.0)}], tok.decode) is None
    assert cf.confidences_for_output(tokens, text + " ", ids, good, tok.decode) is None  # text != decoded ids
    assert cf.confidences_for_output(tokens, text, ids, good, lambda ids: 1 / 0) is None
    # not schema-valid JSON (e.g. truncated at max_tokens): nothing to score
    assert cf.confidences_for_output(tokens, '{"entities": [{"te', [], [], tok.decode) == []
    assert cf.confidences_for_output(tokens, "garbage", tok.encode("garbage"), [], tok.decode) == []


def test_alignment_flag_marks_unaligned_entities():
    confs = [{"text": "Bakıda", "type": "LOC", "conf": 0.9, "conf_min": 0.9}, {"text": "Moskva", "type": "LOC", "conf": 0.9, "conf_min": 0.9}]
    res = cf.mark_alignment(["Əli", "Bakıda", "idi"], confs)
    assert [r["aligned"] for r in res] == [True, False]


# ------------------------------------------------------------------ schema alignment helper
def test_entities_to_bio_with_spans_is_the_alignment_of_parse_and_align():
    toks = ["Bakı", "Dövlət", "Universiteti", "və", "Bakı"]
    ents = [Entity(text="Bakı", type="LOC"), Entity(text="Bakı Dövlət Universiteti", type="ORG"), Entity(text="Yoxdur", type="PER")]
    labels, aligned, spans = entities_to_bio_with_spans(toks, ents)
    assert labels == ["B-ORG", "I-ORG", "I-ORG", "O", "B-LOC"] and aligned == 2
    assert sorted(spans) == [(0, 4, 5), (1, 0, 3)]  # (entity index in the INPUT order, start, end); longest entity aligned first
    assert entities_to_bio_with_stats(toks, ents) == (labels, aligned)


# ------------------------------------------------------------------ apply_conf_threshold
def C(text, typ, conf):
    return {"text": text, "type": typ, "conf": conf, "conf_min": conf, "aligned": True}


def test_apply_conf_threshold_maps_entities_to_the_spans_parse_and_align_made():
    toks = ["Bakı", "Dövlət", "Universiteti", "və", "Bakı"]
    confs = [C("Bakı", "LOC", 0.2), C("Bakı Dövlət Universiteti", "ORG", 0.99)]
    bio, _, _ = entities_to_bio_with_spans(toks, [Entity(text=c["text"], type=c["type"]) for c in confs])
    new, dropped = pp.apply_conf_threshold(toks, bio, confs, 0.5)
    # the low-confidence "Bakı" entity owns the LAST token (the ORG entity was aligned first and took the first one)
    assert new == ["B-ORG", "I-ORG", "I-ORG", "O", "O"] and dropped == [("Bakı", "LOC", 0.2)]
    confs[1]["conf"] = 0.3
    new, dropped = pp.apply_conf_threshold(toks, bio, confs, 0.5)
    assert new == ["O"] * 5 and dropped == [("Bakı Dövlət Universiteti", "ORG", 0.3), ("Bakı", "LOC", 0.2)]
    assert bio == ["B-ORG", "I-ORG", "I-ORG", "O", "B-LOC"]  # input untouched


def test_apply_conf_threshold_boundary_tau_zero_unscored_and_unaligned():
    toks = ["Əli", "Bakıda", "idi"]
    bio = ["B-PER", "B-LOC", "O"]
    confs = [C("Əli", "PER", 0.8), C("Bakıda", "LOC", 0.5), {**C("Moskva", "LOC", 0.01), "aligned": False}]
    new, dropped = pp.apply_conf_threshold(toks, bio, confs, 0.8)
    assert new == ["B-PER", "O", "O"] and dropped == [("Bakıda", "LOC", 0.5)]  # conf == tau is kept; the unaligned entity is ignored
    assert pp.apply_conf_threshold(toks, bio, confs, 0.0) == (bio, [])
    assert pp.apply_conf_threshold(toks, bio, None, 0.99) == (bio, [])  # unscored record: nothing dropped
    assert pp.apply_conf_threshold(toks, ["O"] * 3, [], 0.9) == (["O"] * 3, [])
    with pytest.raises(ValueError):
        pp.apply_conf_threshold(toks, bio[:2], confs, 0.5)
    with pytest.raises(ValueError, match="do not come from"):
        pp.apply_conf_threshold(toks, ["B-PER", "B-LOC", "B-ORG"], confs, 0.5)


def test_conf_threshold_records_apply_lowercase_first_then_threshold():
    toks = ["yeni", "Bakı", "və", "Əli"]
    confs = [C("yeni", "ORG", 0.1), C("Bakı", "LOC", 0.4), C("Əli", "PER", 0.9)]
    pred = ["B-ORG", "B-LOC", "O", "B-PER"]
    rec = {"tokens": toks, "pred": pred, "entity_confidences": confs}
    (out,) = pp.conf_threshold_records([rec], 0.5)
    assert out["pred_before_lc"] == pred and out["pred"] == ["O", "O", "O", "B-PER"]
    assert out["lc_dropped"] == [["yeni", "ORG"]]  # lowercase span reported by the lc rule, not counted as a conf drop
    assert out["conf_dropped"] == [["Bakı", "LOC", 0.4]]
    (lc_only,) = pp.conf_threshold_records([rec], 0.0)
    assert lc_only["pred"] == pp.drop_lowercase_spans(toks, pred)[0] and lc_only["conf_dropped"] == []
    with pytest.raises(ValueError, match="entity_confidences"):
        pp.conf_threshold_records([{"tokens": toks, "pred": pred}], 0.5)
    with pytest.raises(ValueError, match="twice"):
        pp.conf_threshold_records([out], 0.5)


def test_conf_names():
    assert pp.conf_suffix(0.9) == "-lc-conf0.9" and pp.conf_suffix(0.0) == "-lc-conf0" and pp.conf_suffix(0.85) == "-lc-conf0.85"
    assert pp.conf_filename("extract_vllm-7b_validation_n1000.json", 0.9) == "extract_vllm-7b-lc-conf0.9_validation_n1000.json"
    assert pp.conf_filename("predictions_vllm-7b_neg-test_n245.jsonl", 0.95) == "predictions_vllm-7b-lc-conf0.95_neg-test_n245.jsonl"
    assert pp.TAU_GRID == (0.0, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.99)
    with pytest.raises(ValueError):
        pp.conf_filename("something.json", 0.5)


# ------------------------------------------------------------------ synthetic reports
def make_rec(i, tokens, gold, ents, source=None, rid=None, lps_scale=None):
    """A prediction record the way vllm_eval --with-logprobs writes it. ents = [(text, type, conf)]."""
    from src.extract import parse_and_align

    raw = answer([(t, ty) for t, ty, _ in ents])
    bio, valid, aligned, n_pred = parse_and_align(tokens, raw)
    confs = cf.mark_alignment(tokens, [{"text": t, "type": ty, "conf": c, "conf_min": c} for t, ty, c in ents])
    rec = {"index": i, "dataset_index": i}
    if rid is not None:
        rec.update({"id": rid, "source": source})
    rec.update(
        {
            "tokens": tokens, "gold": gold, "pred": bio, "raw": raw, "valid_json": valid, "request_error": False,
            "done_reason": "stop", "truncated": False, "total_ms": 0.0, "aligned_entities": aligned,
            "predicted_entities": n_pred, "entity_confidences": confs,
        }
    )
    return rec


WIKI = [
    (["Əli", "Bakıda", "yaşayır", "."], ["B-PER", "B-LOC", "O", "O"], [("Əli", "PER", 0.99), ("Bakıda", "LOC", 0.97), ("yaşayır", "ORG", 0.99)]),
    (["Azərbaycan", "Dövlət", "Universiteti", "açıldı"], ["B-ORG", "I-ORG", "I-ORG", "O"], [("Azərbaycan Dövlət Universiteti", "ORG", 0.6)]),
    (["Vüqar", "Gəncəyə", "getdi"], ["B-PER", "B-LOC", "O"], [("Vüqar", "PER", 0.8), ("Gəncəyə", "LOC", 0.9)]),
    (["Qarabağ", "qalib", "gəldi"], ["B-ORG", "O", "O"], [("Qarabağ", "LOC", 0.55), ("qalib", "PER", 0.3)]),
]
NEG = [
    (["Bu", "gün", "hava", "isti", "idi"], [("hava", "LOC", 0.4)], "wiki"),
    (["Sabah", "yağış", "yağacaq"], [("Sabah", "PER", 0.95)], "wiki"),
    (["Anam", "plov", "bişirdi"], [("Anam", "PER", 0.6), ("plov", "ORG", 0.9)], "synthetic_handwritten"),
    (["Saat", "on", "ikidir"], [], "synthetic_handwritten"),
]
NEG_ROWS = [{"tokens": t, "tags": ["O"] * len(t), "source": s, "id": f"n-{i}"} for i, (t, _, s) in enumerate(NEG)]


def write_reports(d, label="lab", name="v3-knn_mixed-k16", split="validation", model_id="Qwen/Qwen2.5-7B-Instruct", quant="fp16", tp=2, boost=0.0):
    """WikiANN + negatives base reports with confidences. `boost` shifts every confidence (to create several model variants)."""
    def shift(ents):
        return [(t, ty, round(min(0.999, max(0.01, c + boost)), 4)) for t, ty, c in ents]

    wrecs = [make_rec(i, t, g, shift(e)) for i, (t, g, e) in enumerate(WIKI)]
    nrecs = [make_rec(i, t, ["O"] * len(t), shift(e), source=s, rid=f"n-{i}") for i, (t, e, s) in enumerate(NEG) for t in [t]]
    meta = {"label": label, "split": split, "seed": 42, "runtime": "vllm", "config_name": name, "model_id": model_id, "quantization": quant,
            "tensor_parallel_size": tp, "config": {"name": name, "prompt": "v3", "shots": "knn_mixed", "k": 16, "n_shots": 16},
            "subset": None, "redirect_rule": False, "logprobs": {"enabled": True, "mode_engine": "raw_logprobs"}}
    wname = f"{label}-{name}"
    wp = f"predictions_{wname}_{split}_n{len(wrecs)}.jsonl"
    write_predictions(d / wp, wrecs)
    wrep = {**summarize_records(wname, wrecs, seed=42), **meta, "avg_latency_ms": None, "predictions_file": wp, "data_sha256": WIKIANN_AZ_SHA256[split], "examples": wrecs[:2]}
    wpath = d / f"extract_{wname}_{split}_n{len(wrecs)}.json"
    wpath.write_text(json.dumps(wrep), encoding="utf-8")
    npn = f"predictions_{wname}_neg-{split}_n{len(nrecs)}.jsonl"
    write_predictions(d / npn, nrecs)
    nrep = {**summarize_negatives(wname, nrecs), **meta, "predictions_file": npn, "data_sha256": NEGATIVES_SHA256[split], "examples": nrecs[:2]}
    npath = d / f"extract_{wname}_neg-{split}_n{len(nrecs)}.json"
    npath.write_text(json.dumps(nrep), encoding="utf-8")
    return wpath, npath, wrep, nrep, wrecs, nrecs


WIKI_SENTS = [(t, g) for t, g, _ in WIKI]


def test_conf_threshold_report_is_derived_like_the_evaluation_and_verifies(tmp_path):
    wpath, npath, wrep, nrep, wrecs, nrecs = write_reports(tmp_path)
    out_path, rep = act.process_report(wpath, 0.7)
    assert out_path.name == "extract_lab-v3-knn_mixed-k16-lc-conf0.7_validation_n4.json"
    assert rep["postprocess"] == "lc_conf_threshold" and rep["conf_tau"] == 0.7 and rep["model"] == "lab-v3-knn_mixed-k16-lc-conf0.7"
    assert rep["predictions_file"] == "predictions_lab-v3-knn_mixed-k16-lc-conf0.7_validation_n4.jsonl"
    recs = [json.loads(line) for line in (tmp_path / rep["predictions_file"]).read_text(encoding="utf-8").splitlines()]
    assert recs[0]["lc_dropped"] == [["yaşayır", "ORG"]] and recs[0]["conf_dropped"] == []
    assert recs[1]["pred"] == ["O"] * 4 and recs[1]["conf_dropped"] == [["Azərbaycan Dövlət Universiteti", "ORG", 0.6]]
    assert recs[3]["pred_before_lc"] == wrecs[3]["pred"] and recs[3]["pred"] == ["O"] * 3  # lc drops "qalib", conf drops "Qarabağ"
    assert rep["lc_dropped_spans"] == 2 and rep["conf_dropped_spans"] == 2 and rep["conf_unscored_records"] == 0
    direct = summarize_records(rep["model"], recs, seed=42)
    assert all(rep[k] == v for k, v in direct.items() if k not in ("model", "avg_latency_ms"))
    assert rep["micro_f1"] != wrep["micro_f1"]
    assert vp.verify_report(out_path, WIKI_SENTS) == []
    assert vp.verify_report(wpath, WIKI_SENTS) == []  # the base report (with confidences) still verifies
    # negatives variant
    nout, nr = act.process_report(npath, 0.7)
    assert nr["kind"] == "negatives" and nr["false_positive_sentence_rate"] < nrep["false_positive_sentence_rate"]
    assert vp.verify_report(nout, NEG_ROWS) == [] and vp.verify_report(npath, NEG_ROWS) == []
    # tau = 0 reproduces the -lc report of the same predictions exactly
    lc_rep, _ = pp.lowercase_drop_report(wrep, wrecs)
    zero_rep, _ = pp.conf_threshold_report(wrep, wrecs, 0.0)
    assert all(zero_rep[k] == v for k, v in lc_rep.items() if k not in ("model", "predictions_file", "postprocess", "examples"))


def test_verify_detects_tampered_confidence_reports(tmp_path):
    wpath, npath, *_ = write_reports(tmp_path)
    out_path, rep = act.process_report(wpath, 0.7)
    pred_path = tmp_path / rep["predictions_file"]
    base = [json.loads(line) for line in pred_path.read_text(encoding="utf-8").splitlines()]

    def check(mutate, expect, report=None, path=out_path):
        recs = json.loads(json.dumps(base))
        mutate(recs)
        write_predictions(pred_path, recs)
        if report is not None:
            path.write_text(json.dumps(report), encoding="utf-8")
        errs = vp.verify_report(path, WIKI_SENTS)
        write_predictions(pred_path, base)
        path.write_text(json.dumps(rep), encoding="utf-8")
        assert any(expect in e for e in errs), (expect, errs)

    check(lambda r: r[1].update(pred=["B-ORG", "I-ORG", "I-ORG", "O"]), "pred is not conf_threshold")
    check(lambda r: r[1]["entity_confidences"][0].update(conf=0.99), "pred is not conf_threshold")  # raise conf: the dropped span returns
    check(lambda r: r[1].update(conf_dropped=[]), "conf_dropped differs")
    check(lambda r: r[0].update(lc_dropped=[]), "lc_dropped differs")
    check(lambda r: r[0]["entity_confidences"][0].update(text="Əlİ"), "differ from the entities of raw")
    check(lambda r: r[2]["entity_confidences"][0].update(aligned=False), "aligned flags")
    check(lambda r: r[2]["entity_confidences"][0].update(conf=1.5), "out of range")
    check(lambda r: None, "conf_tau", report={k: v for k, v in rep.items() if k != "conf_tau"})
    check(lambda r: None, "pred is not conf_threshold", report={**rep, "conf_tau": 0.95})  # a different tau cannot reproduce pred / drops
    check(lambda r: None, "conf_dropped_spans", report={**rep, "conf_dropped_spans": 99})
    check(lambda r: None, "unknown postprocess", report={**rep, "postprocess": "other"})


# ------------------------------------------------------------------ sweep
def test_sweep_numbers_files_and_tau0_equals_lc(tmp_path):
    wpath, npath, wrep, nrep, wrecs, nrecs = write_reports(tmp_path)
    out = sc.sweep(wpath, npath, out_dir=tmp_path)
    assert (tmp_path / "conf_sweep_lab.json").exists() and (tmp_path / "conf_sweep_lab.md").exists()
    assert json.loads((tmp_path / "conf_sweep_lab.json").read_text(encoding="utf-8")) == out
    assert out["grid"] == list(pp.TAU_GRID) and [r["tau"] for r in out["rows"]] == list(pp.TAU_GRID)
    assert out["model_size_b"] == 7.0 and out["split"] == "validation" and out["config_name"] == "v3-knn_mixed-k16"
    rows = {r["tau"]: r for r in out["rows"]}
    lc_w, _ = pp.lowercase_drop_report(wrep, wrecs)
    lc_n, _ = pp.lowercase_drop_report(nrep, nrecs)
    assert rows[0]["micro_f1"] == lc_w["micro_f1"] and rows[0]["micro_f1_ci95"] == lc_w["micro_f1_ci95"]
    assert rows[0]["false_positive_sentence_rate"] == lc_n["false_positive_sentence_rate"]
    assert rows[0]["false_positive_sentence_rate_ci95"] == lc_n["false_positive_sentence_rate_ci95"]
    assert rows[0]["wikiann_conf_dropped_spans"] == 0 and rows[0]["neg_conf_dropped_spans"] == 0
    # every number equals what apply_conf_threshold's own report gives for that tau
    for tau in (0.7, 0.95):
        _, rep = act.process_report(wpath, tau, out_dir=tmp_path / "x")
        _, nr = act.process_report(npath, tau, out_dir=tmp_path / "x")
        assert rows[tau]["micro_f1"] == rep["micro_f1"] and rows[tau]["precision"] == rep["precision"] and rows[tau]["recall"] == rep["recall"]
        assert rows[tau]["false_positive_sentence_rate"] == nr["false_positive_sentence_rate"]
        assert rows[tau]["wikiann_conf_dropped_spans"] == rep["conf_dropped_spans"]
    # more thresholding never keeps more spans; the highest tau removes every aligned span with conf < 0.99
    dropped = [rows[t]["wikiann_conf_dropped_spans"] + rows[t]["neg_conf_dropped_spans"] for t in pp.TAU_GRID]
    assert dropped == sorted(dropped) and dropped[-1] > dropped[0]
    assert all(rows[t]["false_positive_sentence_rate"] >= rows[u]["false_positive_sentence_rate"] for t, u in zip(pp.TAU_GRID, pp.TAU_GRID[1:]))
    md = (tmp_path / "conf_sweep_lab.md").read_text(encoding="utf-8")
    assert "| tau |" in md and md.count("\n| ") >= len(pp.TAU_GRID)


def test_sweep_guards_test_split_and_bad_inputs(tmp_path):
    # file names that show the test split are refused before anything is read
    for name in ("extract_lab-x_test_n4.json", "extract_lab-x_neg-test_n4.json"):
        with pytest.raises(TestSplitRefused):
            sc._load(tmp_path / name, allow_test=False)
        with pytest.raises(TestSplitRefused):
            act.process_report(tmp_path / name, 0.9)
    # split field of the report is checked too (file name looks harmless)
    wpath, npath, *_ = write_reports(tmp_path, split="test")
    renamed = tmp_path / "extract_lab-harmless_n4.json"
    renamed.write_text(wpath.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(TestSplitRefused):
        sc.sweep(renamed, npath, out_dir=tmp_path)
    with pytest.raises(TestSplitRefused):
        act.process_report(renamed, 0.9)
    assert sc.main(["--wikiann-report", str(wpath), "--neg-report", str(npath), "--out-dir", str(tmp_path)]) == 2
    assert act.main(["--tau", "0.9", str(wpath)]) == 2
    out = sc.sweep(wpath, npath, out_dir=tmp_path / "t", allow_test=True)  # explicit opt-in works
    assert out["split"] == "test"
    _, rep = act.process_report(wpath, 0.9, allow_test=True, out_dir=tmp_path / "t")
    assert rep["conf_tau"] == 0.9
    with pytest.raises(ValueError):
        act.process_report(wpath, 1.5, allow_test=True)


def test_sweep_rejects_mismatched_postprocessed_or_confidence_free_reports(tmp_path):
    wpath, npath, wrep, nrep, wrecs, nrecs = write_reports(tmp_path)
    other_w, other_n, *_ = write_reports(tmp_path / "o", label="other")
    with pytest.raises(ValueError, match="disagree"):
        sc.sweep(wpath, other_n, out_dir=tmp_path)
    with pytest.raises(ValueError, match="negatives report"):
        sc.sweep(npath, wpath, out_dir=tmp_path)
    lc_path, _ = __import__("scripts.apply_postprocess", fromlist=["x"]).process_report(wpath)
    with pytest.raises(ValueError, match="post-processed"):
        sc.sweep(lc_path, npath, out_dir=tmp_path)
    for r in wrecs:
        r.pop("entity_confidences")
    write_predictions(tmp_path / wrep["predictions_file"], wrecs)
    with pytest.raises(ValueError, match="--with-logprobs"):
        sc.sweep(wpath, npath, out_dir=tmp_path)
    with pytest.raises(ValueError, match="--with-logprobs"):
        act.process_report(wpath, 0.5)


def test_sweep_counts_unscored_records_and_keeps_them_unthresholded(tmp_path):
    wpath, npath, wrep, nrep, wrecs, nrecs = write_reports(tmp_path)
    wrecs[1]["entity_confidences"] = None
    write_predictions(tmp_path / wrep["predictions_file"], wrecs)
    out = sc.sweep(wpath, npath, out_dir=tmp_path)
    assert out["wikiann_unscored_records"] == 1 and "could not be reconstructed" in (tmp_path / "conf_sweep_lab.md").read_text(encoding="utf-8")
    rep_path, rep = act.process_report(wpath, 0.99)
    assert rep["conf_unscored_records"] == 1
    recs = [json.loads(line) for line in (tmp_path / rep["predictions_file"]).read_text(encoding="utf-8").splitlines()]
    assert recs[1]["pred"] == wrecs[1]["pred"] and recs[1]["conf_dropped"] == []  # kept as predicted
    assert vp.verify_report(rep_path, WIKI_SENTS) == []


# ------------------------------------------------------------------ conf_select
def write_sweep(d, label, rows, model_id="Qwen/Qwen2.5-7B-Instruct", config="v3-knn_mixed-k16", split="validation", grid=None):
    """rows: {tau: (f1, fp_rate)}; missing taus of the grid are filled with a clearly ineligible row."""
    grid = list(grid or pp.TAU_GRID)
    out_rows = []
    for tau in grid:
        f1, fp = rows.get(tau, (0.5, 0.9))
        out_rows.append({"tau": tau, "micro_f1": f1, "micro_f1_ci95": [f1 - 0.02, f1 + 0.02], "precision": f1, "recall": f1,
                         "false_positive_sentence_rate": fp, "false_positive_sentence_rate_ci95": [fp - 0.05, fp + 0.05],
                         "false_positive_entities_per_sentence": fp})
    sw = {"label": label, "split": split, "config_name": config, "model_id": model_id, "model_size_b": sc.model_size_b(model_id),
          "quantization": "awq" if "AWQ" in model_id else "fp16", "tensor_parallel_size": 2,
          "config": {"name": config, "prompt": "v3", "shots": "knn_mixed", "k": 16, "n_shots": 16}, "grid": grid, "rows": out_rows}
    (d / f"conf_sweep_{label}.json").write_text(json.dumps(sw), encoding="utf-8")


M14 = "Qwen/Qwen2.5-14B-Instruct-AWQ"


def test_model_size_parsing():
    assert sc.model_size_b("Qwen/Qwen2.5-7B-Instruct") == 7.0
    assert sc.model_size_b("Qwen/Qwen2.5-14B-Instruct-AWQ") == 14.0
    assert sc.model_size_b("Qwen/Qwen2.5-0.5B-Instruct") == 0.5
    assert sc.model_size_b("some/model") is None


def test_conf_select_lowest_fp_subject_to_f1_margin(tmp_path):
    write_sweep(tmp_path, "vllm-7b-fp16", {0.0: (0.880, 0.30), 0.5: (0.879, 0.25), 0.8: (0.876, 0.15), 0.9: (0.870, 0.05)})
    write_sweep(tmp_path, "vllm-14b-awq", {0.0: (0.890, 0.28), 0.8: (0.880, 0.12), 0.95: (0.876, 0.02), 0.99: (0.80, 0.0)}, model_id=M14)
    out = select_config.select_conf(["vllm-7b-fp16", "vllm-14b-awq"], reports_dir=tmp_path)
    assert out["baseline"] == {"label": "vllm-7b-fp16", "config_name": "v3-knn_mixed-k16", "tau": 0, "micro_f1": 0.88, "false_positive_sentence_rate": 0.3}
    assert out["f1_margin"] == 0.005 and out["f1_floor"] == 0.875
    # 0.99 on 14B has FP 0.0 but F1 0.80 < floor; 0.9 on 7B has FP 0.05 but F1 0.87 < floor -> 14B tau 0.95 (FP 0.02, F1 0.876)
    assert out["chosen"] == {"label": "vllm-14b-awq", "model_id": M14, "quantization": "awq", "tensor_parallel_size": 2,
                             "config": {"name": "v3-knn_mixed-k16", "prompt": "v3", "shots": "knn_mixed", "k": 16}, "tau": 0.95}
    cands = out["candidates"]
    assert len(cands) == 2 * len(pp.TAU_GRID)
    assert [c["eligible"] for c in cands] == sorted((c["eligible"] for c in cands), reverse=True)  # eligible first
    assert cands[0]["label"] == "vllm-14b-awq" and cands[0]["tau"] == 0.95
    assert not next(c for c in cands if c["label"] == "vllm-7b-fp16" and c["tau"] == 0.9)["eligible"]
    assert json.loads((tmp_path / "selection_confidence.json").read_text(encoding="utf-8")) == out
    assert "lowest false_positive_sentence_rate" in out["rule"] and "0.005" in out["rule"]


def test_conf_select_margin_is_inclusive_and_baseline_always_eligible(tmp_path):
    write_sweep(tmp_path, "vllm-7b-fp16", {0.0: (0.880, 0.30), 0.7: (0.875, 0.20), 0.8: (0.8749, 0.01)})
    out = select_config.select_conf(["vllm-7b-fp16"], reports_dir=tmp_path)
    assert out["chosen"]["tau"] == 0.7  # F1 == baseline - 0.005 exactly is eligible; 0.8749 is not
    write_sweep(tmp_path, "vllm-7b-fp16", {0.0: (0.880, 0.30)})  # every other row is ineligible (F1 0.5)
    assert select_config.select_conf(["vllm-7b-fp16"], reports_dir=tmp_path)["chosen"]["tau"] == 0.0


def test_conf_select_tie_breaks_f1_then_smaller_model_then_lower_tau(tmp_path):
    # equal FP everywhere on the winning rows: higher F1 wins
    write_sweep(tmp_path, "vllm-7b-fp16", {0.0: (0.880, 0.30), 0.8: (0.878, 0.10), 0.9: (0.879, 0.10)})
    out = select_config.select_conf(["vllm-7b-fp16"], reports_dir=tmp_path)
    assert out["chosen"]["tau"] == 0.9
    # equal FP and F1 across models: the smaller model wins even though the 14B row is listed first
    write_sweep(tmp_path, "vllm-7b-fp16", {0.0: (0.880, 0.30), 0.9: (0.879, 0.10)})
    write_sweep(tmp_path, "vllm-14b-awq", {0.0: (0.880, 0.30), 0.9: (0.879, 0.10)}, model_id=M14)
    out = select_config.select_conf(["vllm-14b-awq", "vllm-7b-fp16"], reports_dir=tmp_path)
    assert out["chosen"]["label"] == "vllm-7b-fp16" and out["chosen"]["tau"] == 0.9
    # equal FP and F1 within one model: the lower tau wins
    write_sweep(tmp_path, "vllm-7b-fp16", {0.0: (0.880, 0.30), 0.8: (0.879, 0.10), 0.9: (0.879, 0.10), 0.95: (0.879, 0.10)})
    out = select_config.select_conf(["vllm-7b-fp16"], reports_dir=tmp_path)
    assert out["chosen"]["tau"] == 0.8


def test_conf_select_guards(tmp_path, monkeypatch, capsys):
    with pytest.raises(SystemExit, match="must be among"):
        select_config.select_conf(["vllm-14b-awq"], reports_dir=tmp_path)
    with pytest.raises(SystemExit, match="missing"):
        select_config.select_conf(["vllm-7b-fp16"], reports_dir=tmp_path)
    write_sweep(tmp_path, "vllm-7b-fp16", {0.0: (0.88, 0.3)}, split="test")
    with pytest.raises(SystemExit, match="validation sweep"):
        select_config.select_conf(["vllm-7b-fp16"], reports_dir=tmp_path)  # a test sweep can never be a candidate
    write_sweep(tmp_path, "vllm-7b-fp16", {0.0: (0.88, 0.3)}, config="v2-knn-k16")
    with pytest.raises(SystemExit, match="config"):
        select_config.select_conf(["vllm-7b-fp16"], reports_dir=tmp_path)
    write_sweep(tmp_path, "vllm-7b-fp16", {0.0: (0.88, 0.3)}, grid=[0.0, 0.5, 0.9])
    with pytest.raises(SystemExit, match="pre-declared grid"):
        select_config.select_conf(["vllm-7b-fp16"], reports_dir=tmp_path)
    assert not (tmp_path / "selection_confidence.json").exists()
    # CLI
    write_sweep(tmp_path, "vllm-7b-fp16", {0.0: (0.88, 0.3), 0.9: (0.879, 0.1)})
    monkeypatch.setattr(sys, "argv", ["select", "--objective", "conf_select", "--labels", "vllm-7b-fp16", "--reports-dir", str(tmp_path)])
    select_config.main()
    cap = capsys.readouterr()
    assert json.loads(cap.out.strip().splitlines()[-1])["tau"] == 0.9 and "FP-rate" in cap.err
    monkeypatch.setattr(sys, "argv", ["select", "--objective", "conf_select", "--reports-dir", str(tmp_path)])
    with pytest.raises(SystemExit):
        select_config.main()
    monkeypatch.setattr(sys, "argv", ["select", "--reports-dir", str(tmp_path)])
    with pytest.raises(SystemExit):
        select_config.main()  # --label still required for the other objectives


def test_select_ignores_postprocessed_conf_reports(tmp_path):
    """-lc-conf reports share the glob of the f1 / fp_constrained selectors but must never be candidates."""
    wpath, npath, *_ = write_reports(tmp_path, label="lab", name="v3-knn")
    act.process_report(wpath, 0.7)
    act.process_report(npath, 0.7)
    assert [c["name"] for c in select_config.load_candidates("lab", tmp_path)] == ["v3-knn"]
    cands, _ = select_config.load_fp_candidates("lab", tmp_path)
    assert [c["name"] for c in cands] == ["v3-knn"]


# ------------------------------------------------------------------ fake vLLM end to end (--with-logprobs)
def S(text, tags):
    toks = text.split()
    assert len(toks) == len(tags)
    return toks, tags


def _row(i, text, source="wiki", prefix="wiki"):
    toks = text.split()
    return {"tokens": toks, "tags": ["O"] * len(toks), "source": source, "id": f"{prefix}-{i}"}


class World:
    def __init__(self, monkeypatch):
        self.val = [S("Əli Gəncədə yaşayır", ["B-PER", "B-LOC", "O"]), S("Vüqar Bakıya getdi", ["B-PER", "B-LOC", "O"]),
                    S("Qarabağ klubu qalib gəldi", ["B-ORG", "O", "O", "O"]), S("Kəlbəcər rayonunda yaşayır Vüqar", ["B-LOC", "I-LOC", "O", "B-PER"])]
        self.train = [S("Bakı gözəl şəhərdir", ["B-LOC", "O", "O"]), S("Əli Bakıda yaşayır", ["B-PER", "B-LOC", "O"]),
                      S("Qarabağ klubu qalib gəldi", ["B-ORG", "O", "O", "O"]), S("Valeh Şuşaya getdi", ["B-PER", "B-LOC", "O"]),
                      S("Heç nə yoxdur burada", ["O"] * 4), S("Salplar kəndi böyükdür", ["B-LOC", "O", "O"])]
        self.test = [S("Anar Gəncədə idi", ["B-PER", "B-LOC", "O"])]
        self.neg_val = [_row(0, "Bu gün hava çox isti idi ."), _row(1, "Sabah yağış yağacaq ."),
                        _row(0, "Anam bu gün plov bişirdi .", "synthetic_handwritten", "syn"), _row(1, "Saat artıq on ikidir .", "synthetic_handwritten", "syn")]
        self.neg_test = [_row(10, "Qış fəslində gün tez qaralır ."), _row(11, "Süfrəni hazırladıq .")]
        splits = {"train": self.train, "validation": self.val, "test": self.test}
        neg_files = {"pool": [_row(i, f"Bu gün hava bir az soyuq {i} idi .") for i in range(4)], "validation": self.neg_val, "test": self.neg_test}
        monkeypatch.setattr(vllm_eval, "load_wikiann_az", lambda split, cache_path=None: splits[split])
        monkeypatch.setattr(vllm_eval, "load_negatives", lambda path: neg_files[path.stem.removeprefix("az_negatives_")])
        monkeypatch.setattr(
            vllm_eval, "file_sha256",
            lambda p: vllm_eval.WIKIANN_AZ_SHA256[p.name.split("_")[-1].split(".")[0]] if "wikiann" in p.name else "sha-" + p.stem.removeprefix("az_negatives_"),
        )
        for name in ("pool", "validation", "test"):
            monkeypatch.setitem(vllm_eval.NEGATIVES_SHA256, name, f"sha-{name}")

    def behave(self, text):
        gold = {" ".join(t): g for t, g in self.val + self.test}
        if text in gold:
            toks = text.split()
            return [{"text": " ".join(toks[s:e]), "type": t} for t, s, e in extract_spans(gold[text])]
        if "hava" in text or "plov" in text:  # entity-free sentences the model wrongly tags (first, capitalised word)
            return [{"text": text.split()[0], "type": "LOC"}]
        return []


def install_fake_vllm(monkeypatch, world, log, broken_logprobs_for=()):
    """Fake vLLM whose outputs carry byte-level token ids (1 byte/token: every Azerbaijani letter is split) and logprobs.

    Tokens inside the "text" value of an entity whose text is "Gəncədə" or "Bu" get logprob -2.0 (low confidence),
    all others -0.01. `broken_logprobs_for`: query texts whose output has no logprobs (reconstruction must fail soft).
    """
    tok = ByteTok()
    lpobj = lambda x: types.SimpleNamespace(logprob=x, rank=1, decoded_token="x")  # noqa: E731

    class Out:
        def __init__(self, text, query, plen):
            self.prompt_token_ids = [0] * plen
            ids = tok.encode(text, cuts=1)
            low = [0.0] * len(ids)
            data = text.encode("utf-8")
            for word in ("Gəncədə", "Bu"):
                needle = f'"text": "{word}"'.encode()
                pos = data.find(needle)
                if pos >= 0:
                    a = pos + len(b'"text": "')
                    for j in range(a, a + len(word.encode("utf-8"))):
                        low[j] = 1.0
            lps = [{t: lpobj(-2.0 if low[j] else -0.01), len(tok.vocab) + 99: lpobj(-4.0)} for j, t in enumerate(ids)]
            self.outputs = [types.SimpleNamespace(text=text, token_ids=ids, logprobs=None if query in broken_logprobs_for else lps, finish_reason="stop")]

    class FakeLLM:
        def __init__(self, **kw):
            log["init"] = kw

        def get_tokenizer(self):
            return tok

        def chat(self, convs, sp, use_tqdm=False):
            log.setdefault("sp", []).append(sp)
            return [Out(json.dumps({"entities": world.behave(c[-1]["content"])}, ensure_ascii=False), c[-1]["content"], len(c) * 10) for c in convs]

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=FakeLLM, SamplingParams=lambda **kw: kw, __version__="fake"))
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", types.SimpleNamespace(StructuredOutputsParams=lambda **kw: kw))
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=types.SimpleNamespace(device_count=lambda: 0, get_device_name=lambda i: "")))


CFGS = [{"name": "v3-knn_mixed-k4", "prompt": "v3", "shots": "knn_mixed", "k": 4}]


def test_run_configs_with_logprobs_end_to_end_sweep_select_apply_verify(tmp_path, monkeypatch):
    world = World(monkeypatch)
    log: dict = {}
    broken = ("Anam bu gün plov bişirdi .",)
    install_fake_vllm(monkeypatch, world, log, broken_logprobs_for=broken)
    res = vllm_eval.run_configs("fake/m", "fk", CFGS, split="validation", out_dir=tmp_path, with_negatives=True, with_logprobs=True)
    assert all(sp["logprobs"] == 1 and sp["temperature"] == 0.0 and "structured_outputs" in sp for sp in log["sp"])  # warmup + every batch
    n, n_neg = len(world.val), len(world.neg_val)
    name = "fk-v3-knn_mixed-k4"
    w = res[name]
    assert w["logprobs"]["enabled"] and w["logprobs"]["num_logprobs"] == 1 and w["logprobs"]["mode_engine"] == "unknown"
    assert "raw_logprobs" in w["logprobs"]["semantics"] and "not overridden" in w["logprobs"]["mode_requested"]
    assert w["logprobs"]["logprob_reconstruction_failures"] == 0 and w["logprobs"]["logprob_records_scored"] == n
    recs = [json.loads(line) for line in (tmp_path / w["predictions_file"]).read_text(encoding="utf-8").splitlines()]
    by_text = {" ".join(r["tokens"]): r for r in recs}
    gen = by_text["Əli Gəncədə yaşayır"]["entity_confidences"]
    assert [(c["text"], c["type"], c["aligned"]) for c in gen] == [("Əli", "PER", True), ("Gəncədə", "LOC", True)]
    assert gen[0]["conf"] > 0.95 and gen[1]["conf"] < 0.5 and gen[1]["conf_min"] <= gen[1]["conf"]
    # negatives: one record had no logprobs -> None, counted, no crash
    nneg = res[f"{name}_neg-validation"]
    assert nneg["logprobs"]["logprob_reconstruction_failures"] == 1 and nneg["logprobs"]["logprob_records_scored"] == n_neg - 1
    nrecs = [json.loads(line) for line in (tmp_path / nneg["predictions_file"]).read_text(encoding="utf-8").splitlines()]
    assert [r["entity_confidences"] is None for r in nrecs] == [False, False, True, False]
    # the -lc and -redir reports carry the confidences along; the lc variant still verifies
    assert all("entity_confidences" in json.loads(line) for line in (tmp_path / res[f"{name}-lc"]["predictions_file"]).read_text(encoding="utf-8").splitlines())
    assert verify_all(tmp_path, world) == []

    # sweep on the produced base reports -> selection -> apply at the chosen tau -> verify
    sw = sc.sweep(tmp_path / f"extract_{name}_validation_n{n}.json", tmp_path / f"extract_{name}_neg-validation_n{n_neg}.json", out_dir=tmp_path)
    rows = {r["tau"]: r for r in sw["rows"]}
    assert sw["negatives_unscored_records"] == 1 and sw["wikiann_unscored_records"] == 0
    assert rows[0.5]["false_positive_sentence_rate"] < rows[0.0]["false_positive_sentence_rate"]  # the low-confidence false positive "Bu" is removed
    assert rows[0.5]["micro_f1"] < rows[0.0]["micro_f1"]  # ... at the price of the low-confidence true entity "Gəncədə"
    assert rows[0.0]["false_positive_sentence_rate"] == 0.5 and rows[0.99]["wikiann_conf_dropped_spans"] == 1
    sel = select_config.select_conf(["fk"], baseline_label="fk", config_name="v3-knn_mixed-k4", reports_dir=tmp_path, margin=0.5)
    assert sel["chosen"]["tau"] in pp.TAU_GRID and sel["chosen"]["label"] == "fk"
    paths = []
    for rp in (f"extract_{name}_validation_n{n}.json", f"extract_{name}_neg-validation_n{n_neg}.json"):
        out_path, rep = act.process_report(tmp_path / rp, 0.5)
        paths.append(out_path)
        assert rep["conf_dropped_spans"] >= 1
    assert verify_all(tmp_path, world, extra=paths) == []


def verify_all(tmp_path, world, extra=()):
    errs = []
    for p in sorted(list(tmp_path.glob("extract_fk-*.json")) + list(extra)):
        rep = json.loads(p.read_text(encoding="utf-8"))
        rows = world.neg_val if rep.get("kind") == "negatives" else world.val
        errs += [f"{p.name}: {e}" for e in vp.verify_report(p, rows)]
    return errs


def test_run_configs_without_logprobs_is_unchanged(tmp_path, monkeypatch):
    world = World(monkeypatch)
    log: dict = {}
    install_fake_vllm(monkeypatch, world, log)
    # no tokenizer access and no logprobs requested when the option is off
    monkeypatch.setattr(sys.modules["vllm"].LLM, "get_tokenizer", lambda self: (_ for _ in ()).throw(AssertionError("tokenizer touched")))
    res = vllm_eval.run_configs("fake/m", "fk", CFGS, split="validation", out_dir=tmp_path, with_negatives=True)
    assert all("logprobs" not in sp for sp in log["sp"])
    assert all("logprobs" not in r for r in res.values())
    recs = [json.loads(line) for line in (tmp_path / res["fk-v3-knn_mixed-k4"]["predictions_file"]).read_text(encoding="utf-8").splitlines()]
    assert all("entity_confidences" not in r for r in recs)
    with pytest.raises(ValueError, match="entity_confidences"):  # such reports cannot be thresholded
        act.process_report(tmp_path / f"extract_fk-v3-knn_mixed-k4_validation_n{len(world.val)}.json", 0.5)


def test_test_split_run_is_allowed_with_logprobs_and_cli_flag_needs_configs(tmp_path, monkeypatch):
    world = World(monkeypatch)
    install_fake_vllm(monkeypatch, world, {})
    res = vllm_eval.run_configs("fake/m", "fk", CFGS, split="test", out_dir=tmp_path, with_negatives=True, with_logprobs=True)
    assert res["fk-v3-knn_mixed-k4"]["split"] == "test"
    wp = tmp_path / f"extract_fk-v3-knn_mixed-k4_test_n{len(world.test)}.json"
    out_path, rep = act.process_report(wp, 0.5, allow_test=True)  # Phase B: explicit opt-in on the single test pass
    assert rep["split"] == "test" and vp.verify_report(out_path, world.test) == []
    monkeypatch.setattr(sys, "argv", ["vllm_eval", "--model", "m", "--label", "l", "--with-logprobs"])
    with pytest.raises(SystemExit) as ex:
        vllm_eval.main()
    assert ex.value.code == 2


def test_verify_cli_accepts_confidence_reports(tmp_path, monkeypatch, capsys):
    wpath, npath, *_ = write_reports(tmp_path)
    paths = [str(act.process_report(wpath, 0.7)[0]), str(act.process_report(npath, 0.7)[0]), str(wpath)]
    monkeypatch.setattr(vp, "load_split", lambda split: WIKI_SENTS)
    monkeypatch.setattr(vp, "load_neg_split", lambda split: NEG_ROWS)
    monkeypatch.setattr(sys, "argv", ["verify", *paths])
    with pytest.raises(SystemExit) as ex:
        vp.main()
    assert ex.value.code == 0
    out = capsys.readouterr().out
    assert out.count("postprocess=lc_conf_threshold") == 2 and "FAIL" not in out


def test_run_configs_passes_max_num_seqs_to_llm(tmp_path, monkeypatch):
    import inspect

    from src import vllm_eval

    assert "max_num_seqs" in inspect.signature(vllm_eval.run_configs).parameters
    src = inspect.getsource(vllm_eval.run_configs)
    assert '"max_num_seqs": max_num_seqs' in src
