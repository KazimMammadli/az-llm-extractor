"""Entity-free negatives: filter heuristic, splits, retrieval modes, prompt v3, FP evaluation, fp_constrained selection.

No network, no GPU, no real data files (except the optional integrity test, skipped if data/ is absent).
"""

import hashlib
import json
import sys
import types
from collections import Counter

import pytest

from scripts import build_negatives as bn
from src import negatives as neg
from src import select_config, verify_predictions as vp, vllm_eval
from src.config import DATA_DIR, NEGATIVES_SHA256
from src.metrics import extract_spans
from src.prompting import (
    NEG_SHOT_MODES,
    SHOT_MODES,
    SYSTEM_PROMPT_V2,
    SYSTEM_PROMPT_V3,
    ShotRetriever,
    build_messages_v2,
    build_messages_v3,
)

# sha256 of SYSTEM_PROMPT_V2 as shipped in the commit that introduced v3: v2 behaviour must not change
SYSTEM_PROMPT_V2_SHA256 = "058ac4641f6aaaf765b720b2ca7736da34980579200311ba1efc6205595fc195"


def S(text, tags=None):
    toks = text.split()
    return toks, tags if tags is not None else ["O"] * len(toks)


def N(text):
    toks = text.split()
    return toks, ["O"] * len(toks)


# ------------------------------------------------------------------ filter heuristic
GOOD = "Bu gün hava çox yaxşıdır ."


def cls(sentence):
    return bn.classify_sentence(sentence)[1]


def test_classify_accepts_plain_sentence_and_length_bounds():
    assert cls("Bu gün hava çox yaxşıdır.") is None
    assert cls("Bu gün çox yaxşıdır.") is None  # 5 tokens incl. the final dot
    assert cls("Bu çox yaxşıdır.") == "length_5_25"  # 4 tokens
    assert cls(" ".join(["gün"] * 23).capitalize() + ".") is None  # 24 tokens
    assert cls(" ".join(["gün"] * 24).capitalize() + ".") is None  # 25 tokens
    assert cls(" ".join(["gün"] * 25).capitalize() + ".") == "length_5_25"  # 26 tokens


@pytest.mark.parametrize("word", ["Bakı", "Əli", "İlham", "Ömər", "Ürək", "Çin", "Şəki", "Ğ", "ABŞ", "Işıq"])
def test_capitalised_word_after_the_first_is_rejected(word):
    assert cls(f"Bu gün {word} çox yaxşıdır.") == "proper_name_capitals"


def test_inner_capitals_and_fragment_starts_rejected():
    assert cls("Bu gün iPhone çox yaxşıdır.") == "proper_name_capitals"
    assert cls("BMW gün çox yaxşıdır hələ.") == "proper_name_capitals"  # all-caps first token
    assert cls("bu gün hava çox yaxşıdır.") == "proper_name_capitals"  # lowercase start = split fragment
    assert cls("Bu gün Hava çox yaxşıdır.") == "proper_name_capitals"
    assert cls("1990-cı ildə hava çox yaxşı idi.") is None  # digit-initial first token is fine


@pytest.mark.parametrize(
    "sentence",
    [
        "Bu gün (hava) çox yaxşıdır.",
        "Bu gün hava çox yaxşıdır [1].",
        "Bu gün hava \"çox\" yaxşıdır.",
        "Bu gün hava «çox» yaxşıdır.",
        "Bu gün hava çox yaxşıdır, o'zbək dilində.",
        "Bu gün hava çox yaxşıdır www.sayt.az saytında.",
        "Bu gün hava çox yaxşıdır https://sayt.az ünvanında.",
        "Bu gün hava çox yaxşıdır kimi/tək deyil.",
    ],
)
def test_brackets_quotes_urls_and_symbols_rejected(sentence):
    assert cls(sentence) == "brackets_quotes_urls_symbols"


def test_script_and_shape_rules():
    assert cls("Bu gün hava çox хорошо dir.") == "non_latin_or_mixed_script"  # Cyrillic word
    assert cls("Bu gün hava çox yaxşıdır haвa.") == "non_latin_or_mixed_script"  # mixed Latin/Cyrillic token
    assert cls("Bu gün hava çox yaxşıdır αβγ.") == "non_latin_or_mixed_script"  # Greek
    assert cls("Bu gün hava çox yaxşıdır") == "terminal_punct_shape"  # no final mark
    assert cls("Bu gün q. yun. hava çox yaxşıdır.") == "terminal_punct_shape"  # abbreviation dot inside
    assert cls("Bu gün hava çox yaxşıdır?") is None and cls("Bu gün hava çox yaxşıdır!") is None
    assert cls("— Bu gün hava çox yaxşıdır.") == "terminal_punct_shape"  # starts with punctuation


def test_first_token_rule_uses_midsentence_case_counts():
    lower, cap = Counter(), Counter()
    bn.count_midsentence_case(["x"] + ["bu"] * 10 + ["Bu"] * 2 + ["Bakı"] * 20 + ["bakı"] * 1, lower, cap)
    bn.count_midsentence_case(["x", "indi", "indi", "İndi", "ışıq", "Işıq", "Işıq", "tən", "Tən"], lower, cap)
    ok = lambda w, r=0.5: bn.first_token_ok(w, lower, cap, r)  # noqa: E731
    assert ok("Bu")  # 10 lower vs 2 capitalised
    assert not ok("Bakı")  # 1 lower vs 20 capitalised
    assert not ok("Hələ")  # never seen mid-sentence -> rejected
    assert ok("İndi") and bn.az_lower("İndi") == "indi"  # Azerbaijani casing: İ -> i
    assert not ok("Işıq")  # ışıq: 1 lower vs 2 cap (I -> ı)
    assert not ok("Tən")  # tie (1 vs 1) is NOT "more often"
    assert ok("1990-cı")  # digit start
    bn.count_midsentence_case(["x", "ö", "ö", "o", "o"], lower, cap)
    assert not ok("Ö") and ok("O")  # a lone capital initial is rejected, the pronoun "O" is fine
    assert not ok("Bu", 0.9)  # stricter ratio: 10/12 < 0.9


def test_midsentence_counts_ignore_first_position():
    lower, cap = Counter(), Counter()
    bn.count_midsentence_case(["Bakı", "gözəl", "şəhərdir"], lower, cap)
    assert cap == Counter() and lower == Counter({"gözəl": 1, "şəhərdir": 1})


def _article(i, sents):
    return {"id": str(i), "title": f"t{i}", "text": "\n".join(sents)}


def make_corpus(n_articles=80, per_article=4):
    """Articles of clean sentences ('Bu a b və bu c çox yaxşıdır.') + traps (capitals, a name-initial sentence)."""
    words = [f"söz{chr(97 + i)}" for i in range(16)]  # söza... lowercase, Latin
    combos = [(a, b, c) for a in words for b in words for c in words]
    arts, k = [], 0
    for i in range(n_articles):
        sents = []
        for _ in range(per_article):
            a, b, c = combos[k]
            k += 1
            sents.append(f"Bu {a} {b} və bu {c} çox yaxşıdır.")
        sents.append("Bakı çox böyük şəhərdir və bu da çox yaxşıdır.")  # first-token rule must reject
        sents.append("Bu gün Gəncə çox gözəl idi hər kəs üçün.")  # mid-sentence capital
        sents.append("Qarabağ rayonu çox böyükdür və Bakı da böyükdür.")
        arts.append(_article(i, sents))
    return arts


def test_split_sentences_regex():
    got = bn.split_sentences("Bu gün hava yaxşıdır. Sabah yağış yağacaq! Əli gəldi? yox.\n\nBölmə başlığı\nİndi yeni sətir.")
    assert got == ["Bu gün hava yaxşıdır.", "Sabah yağış yağacaq!", "Əli gəldi? yox.", "Bölmə başlığı", "İndi yeni sətir."]


def test_build_pipeline_filters_excludes_wikiann_dedupes_and_splits_disjointly():
    arts = make_corpus()
    dup_art = _article("dup", ["Bu söza sözb və bu sözc çox yaxşıdır.", "Bu söza sözb və bu sözc çox yaxşıdır."])
    wikiann_text = "Bu söza söza və bu sözb çox yaxşıdır ."
    wikiann_keys = {bn.sentence_key(wikiann_text.split())}
    sizes = {"test": 10, "validation": 10, "pool": 60}
    res = bn.build(arts + [dup_art], wikiann_keys, seed=7, sizes=sizes, max_per_article=2, log=lambda *_: None)
    splits = res["splits"]
    assert {k: len(v) for k, v in splits.items()} == {"pool": 60, "validation": 10 + 45, "test": 10 + 45}
    funnel = {f["step"]: f for f in res["funnel"]}
    assert funnel["first_token_rule"]["rejected_here"] == 80  # one 'Bakı ...' sentence per article
    assert funnel["proper_name_capitals"]["rejected_here"] == 160  # two capital-trap sentences per article
    assert funnel["duplicate_text"]["rejected_here"] >= 1
    assert funnel["in_wikiann"]["rejected_here"] == 1

    all_texts = []
    for name, rows in splits.items():
        for r in rows:
            assert r["tags"] == ["O"] * len(r["tokens"]) and r["source"] in neg.NEG_SOURCES
            all_texts.append(bn.sentence_key(r["tokens"]))
            if r["source"] == "wiki":
                assert r["tokens"][0] == "Bu" and r["id"].startswith("wiki-")
    assert len(all_texts) == len(set(all_texts))  # disjoint by text, no duplicates anywhere
    assert not set(all_texts) & wikiann_keys
    ids = [r["id"] for rows in splits.values() for r in rows]
    assert len(ids) == len(set(ids))
    # disjoint by source article as well
    arts_by_split = {n: {r["id"].split("-")[1] for r in rows if r["source"] == "wiki"} for n, rows in splits.items()}
    assert not (arts_by_split["pool"] & arts_by_split["validation"])
    assert not (arts_by_split["pool"] & arts_by_split["test"]) and not (arts_by_split["validation"] & arts_by_split["test"])
    # at most `max_per_article` sentences from one article per split
    for rows in splits.values():
        per = Counter(r["id"].split("-")[1] for r in rows if r["source"] == "wiki")
        assert max(per.values()) <= 2
    # reproducible with the same seed, different with another seed
    again = bn.build(arts + [dup_art], wikiann_keys, seed=7, sizes=sizes, log=lambda *_: None)["splits"]
    assert again == splits
    other = bn.build(arts + [dup_art], wikiann_keys, seed=8, sizes=sizes, log=lambda *_: None)["splits"]
    assert other["pool"] != splits["pool"]


def test_build_stops_early_and_errors_when_corpus_too_small():
    arts = make_corpus(n_articles=80)
    res = bn.build(arts, set(), sizes={"test": 5, "validation": 5, "pool": 20}, target_eligible=40, log=lambda *_: None, check_every=10)
    assert res["articles_scanned"] < 80  # stopped as soon as 40 sentences qualified
    with pytest.raises(RuntimeError, match="not enough"):
        bn.build(make_corpus(n_articles=3), set(), sizes={"test": 50, "validation": 50, "pool": 50}, log=lambda *_: None)


def test_wikiann_exclusion_is_case_and_spacing_insensitive():
    toks = "Bu gün hava çox yaxşıdır .".split()
    keys = {bn.sentence_key("BU GÜN HAVA ÇOX YAXŞIDIR .".split())}
    assert bn.sentence_key(toks) in keys


# ------------------------------------------------------------------ hand-written set
def test_everyday_set_is_clean_balanced_and_split_45_45():
    sents = [s for v in bn.EVERYDAY.values() for s in v]
    assert len(sents) == 90 and len(set(sents)) == 90
    assert all(len(v) == 9 for v in bn.EVERYDAY.values())
    for s in sents:
        assert bn.synthetic_problems(s) == [], s
    syn = bn.split_synthetic(seed=42)
    assert len(syn["validation"]) == 45 and len(syn["test"]) == 45
    ids_v = {r["id"] for r in syn["validation"]}
    ids_t = {r["id"] for r in syn["test"]}
    assert not ids_v & ids_t and len(ids_v | ids_t) == 90
    assert all(r["source"] == "synthetic_handwritten" and set(r["tags"]) == {"O"} for r in syn["validation"] + syn["test"])
    assert bn.split_synthetic(seed=42) == syn and bn.split_synthetic(seed=1) != syn
    for topic in bn.EVERYDAY:
        n_val = sum(r["id"].startswith(f"syn-{topic}-") for r in syn["validation"])
        assert n_val in (4, 5)


def test_synthetic_problems_detects_names_quotes_scripts():
    assert bn.synthetic_problems("Bu gün Bakıda hava yaxşıdır.")
    assert bn.synthetic_problems("Bu gün \"hava\" yaxşıdır.")
    assert bn.synthetic_problems("Bu gün hava хорошо.")
    assert bn.synthetic_problems("Bu gün hava yaxşıdır")


@pytest.mark.skipif(
    not all((DATA_DIR / f"az_negatives_{s}.jsonl").exists() for s in neg.NEG_SPLITS),
    reason="negatives data files not present",
)
def test_negatives_files_match_sha_are_disjoint_and_allO():
    rows = {}
    for split in neg.NEG_SPLITS:
        path = neg.negatives_path(split)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == NEGATIVES_SHA256[split]
        rows[split] = neg.load_negatives(path)
    assert [len(rows["pool"]), len(rows["validation"]), len(rows["test"])] == [3000, 245, 245]
    for split in ("validation", "test"):
        c = Counter(r["source"] for r in rows[split])
        assert c == {"wiki": 200, "synthetic_handwritten": 45}
    assert all(r["source"] == "wiki" for r in rows["pool"])
    keys = {s: {bn.sentence_key(r["tokens"]) for r in rs} for s, rs in rows.items()}
    assert not keys["pool"] & keys["validation"] and not keys["pool"] & keys["test"] and not keys["validation"] & keys["test"]
    ids = [r["id"] for rs in rows.values() for r in rs]
    assert len(ids) == len(set(ids))
    wiki_files = [DATA_DIR / f"wikiann_az_{s}.jsonl" for s in ("train", "validation", "test")]
    if all(p.exists() for p in wiki_files):
        for p in wiki_files:
            for line in p.read_text(encoding="utf-8").splitlines():
                k = bn.sentence_key(json.loads(line)["tokens"])
                assert all(k not in ks for ks in keys.values())


# ------------------------------------------------------------------ prompt v3
def test_system_prompt_v3_rule4_and_v2_unchanged():
    assert hashlib.sha256(SYSTEM_PROMPT_V2.encode()).hexdigest() == SYSTEM_PROMPT_V2_SHA256
    assert "Nearly every sentence" in SYSTEM_PROMPT_V2 and "Nearly every sentence" not in SYSTEM_PROMPT_V3
    rule4 = next(line for line in SYSTEM_PROMPT_V3.splitlines() if line.startswith("4. "))
    assert rule4 == (
        "4. Many sentences contain no entity at all. If the sentence contains no person, organization or place name, "
        'return {"entities": []}. Common nouns and everyday words (for example hava, gün, ev, iş, or şəhər used as a '
        "common noun) are never entities on their own; tag only proper names."
    )
    # everything except rule 4 is identical to v2 (rules 1-3 and the 5-8 conventions are untouched)
    v2_rest = [ln for ln in SYSTEM_PROMPT_V2.splitlines() if not ln.startswith("4. ")]
    v3_rest = [ln for ln in SYSTEM_PROMPT_V3.splitlines() if not ln.startswith("4. ")]
    assert v2_rest == v3_rest
    for needle in ("5. A common noun", "6. A parenthetical", "7. Quotation marks", "8. If the sentence starts"):
        assert needle in SYSTEM_PROMPT_V3


def test_build_messages_v3_renders_all_o_shot_as_empty_entities():
    shots = [S("Bu gün hava çox soyuqdur ."), S("Əli Bakıda yaşayır", ["B-PER", "B-LOC", "O"])]
    msgs = build_messages_v3(["Salam", "dünya"], shots)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert msgs[0]["content"] == SYSTEM_PROMPT_V3
    assert msgs[1]["content"] == "Bu gün hava çox soyuqdur ."
    assert msgs[2]["content"] == '{"entities": []}'
    assert json.loads(msgs[4]["content"]) == {"entities": [{"text": "Əli", "type": "PER"}, {"text": "Bakıda", "type": "LOC"}]}
    assert msgs[-1] == {"role": "user", "content": "Salam dünya"}
    assert build_messages_v2(["x"], shots)[0]["content"] == SYSTEM_PROMPT_V2  # v2 unchanged
    assert build_messages_v2(["x"], shots)[2] == msgs[2]


# ------------------------------------------------------------------ retriever modes
def make_positives():
    return [
        S("Əli Bakıda yaşayır", ["B-PER", "B-LOC", "O"]),
        S("Leyla Gəncədə oxuyur", ["B-PER", "B-LOC", "O"]),
        S("Qarabağ klubu qalib gəldi", ["B-ORG", "O", "O", "O"]),
        S("Neftçi klubu Bakıda oynadı", ["B-ORG", "O", "B-LOC", "O"]),
        S("Heydər Əliyev Prezident idi", ["B-PER", "I-PER", "O", "O"]),
        S("Kəlbəcər rayonunda yaşayır Vüqar", ["B-LOC", "I-LOC", "O", "B-PER"]),
    ]


def make_negatives():
    return [
        N("Bu gün hava çox soyuq idi ."),
        N("Səhər yeməyində çay və çörək yedik ."),
        N("Axşam yağış yağmağa başladı ."),
        N("Mən hər gün işə gedirəm ."),
        N("Uşaqlar həyətdə oynayırdılar ."),
    ]


def test_negative_pool_validation_dedupe_and_exclusion():
    pos = make_positives()
    with pytest.raises(ValueError, match="all-O"):
        ShotRetriever(pos, negatives=[S("Əli gəldi", ["B-PER", "O"])])
    with pytest.raises(ValueError):
        ShotRetriever(pos, negatives=[([], [])])
    negs = make_negatives()
    r = ShotRetriever(
        pos,
        exclude_texts=["Mən hər gün işə gedirəm ."],
        negatives=negs + [negs[0], N("Əli Bakıda yaşayır")],  # duplicate; same text as a positive
    )
    texts = [" ".join(t) for t, _ in r.negatives]
    assert r.n_negatives == 4 and "Mən hər gün işə gedirəm ." not in texts and texts.count("Bu gün hava çox soyuq idi .") == 1
    assert "Əli Bakıda yaşayır" not in texts
    assert len(ShotRetriever(pos)) == len(pos) and ShotRetriever(pos).n_negatives == 0


def test_knn_is_unchanged_by_the_presence_of_negatives():
    pos = make_positives()
    plain, with_neg = ShotRetriever(pos), ShotRetriever(pos, negatives=make_negatives())
    for q in (["Əli", "Gəncədə", "yaşayır"], ["Bu", "gün", "hava", "yaxşıdır"], ["Neftçi", "klubu", "qalib", "gəldi"]):
        assert plain.knn(q, 3) == with_neg.knn(q, 3)


def test_knn_mixed_retrieves_negatives_for_entity_free_query():
    r = ShotRetriever(make_positives(), negatives=make_negatives())
    q = ["Bu", "gün", "hava", "çox", "isti", "idi", "."]
    shots = r.knn_mixed(q, 3)
    assert len(shots) == 3 and sum(set(tags) == {"O"} for _, tags in shots) >= 2
    shots = r.knn_mixed(q, 2)
    assert all(set(tags) == {"O"} for _, tags in shots)  # the two nearest neighbours are entity-free
    assert " ".join(shots[-1][0]) == "Bu gün hava çox soyuq idi ."  # most similar last
    # an entity-bearing query keeps retrieving positives
    shots_pos = r.knn_mixed(["Əli", "Bakıda", "yaşayır", "."], 3)
    assert any(any(t != "O" for t in tags) for _, tags in shots_pos)
    assert " ".join(shots_pos[-1][0]) == "Əli Bakıda yaşayır"
    # k larger than both pools together -> everything once
    assert len(r.knn_mixed(q, 100)) == len(r) + r.n_negatives


def test_knn_plus_neg_has_exactly_one_negative_first_and_positives_from_knn():
    r = ShotRetriever(make_positives(), negatives=make_negatives())
    q = ["Əli", "Bakıda", "yaşayır", "."]
    shots = r.knn_plus_neg(q, 4)
    assert len(shots) == 4
    n_neg = sum(set(tags) == {"O"} for _, tags in shots)
    assert n_neg == 1 and set(shots[0][1]) == {"O"}  # the negative is in the first (least-similar) position
    assert shots[1:] == r.knn(q, 3)  # k-1 positives, exactly the plain kNN ones
    # the single negative is the nearest negative of the query
    q2 = ["Bu", "gün", "hava", "çox", "isti", "idi", "."]
    assert " ".join(r.knn_plus_neg(q2, 3)[0][0]) == "Bu gün hava çox soyuq idi ."
    assert r.knn_plus_neg(q, 1) == [shots[0]] and r.knn_plus_neg(q, 0) == []
    assert all(any(t != "O" for t in tags) for _, tags in r.knn_plus_neg(q, 5)[1:])


def test_negative_modes_are_deterministic_and_never_return_the_query():
    pos, negs = make_positives(), make_negatives()
    r1, r2 = ShotRetriever(pos, negatives=negs), ShotRetriever(list(pos), negatives=list(negs))
    for mode in ("knn", "knn_mixed", "knn_plus_neg"):
        for q in (negs[0][0], pos[0][0], ["Tamam", "yeni", "cümlə"]):
            a = r1.shots_for(mode, q, 4)
            assert a == r1.shots_for(mode, q, 4) == r2.shots_for(mode, q, 4)
            assert all(" ".join(t) != " ".join(q) for t, _ in a)
    # all-ties case: identical similarity -> lowest index wins; the result is stable
    tie = ShotRetriever(pos, negatives=[N("aa bb cc"), N("aa bb dd")])
    first = tie.knn_mixed(["aa", "bb", "zz"], 2)
    assert first == tie.knn_mixed(["aa", "bb", "zz"], 2)
    # a negative with the query's own text is skipped; fallback when it is the only negative
    only = ShotRetriever(pos, negatives=[N("tək cümlə burada")])
    assert only.knn_plus_neg(["tək", "cümlə", "burada"], 3) == only.knn(["tək", "cümlə", "burada"], 3)


def test_negative_modes_require_a_pool_and_shots_for_dispatch():
    r = ShotRetriever(make_positives())
    for mode in NEG_SHOT_MODES:
        with pytest.raises(ValueError, match="negative pool"):
            r.shots_for(mode, ["a", "b"], 2)
    assert r.shots_for("knn", ["Əli", "gəldi"], 2) == r.knn(["Əli", "gəldi"], 2)
    with pytest.raises(ValueError):
        r.shots_for("static", ["a"], 1)
    assert set(SHOT_MODES) == {"static", "knn", "knn_mixed", "knn_plus_neg"}


# ------------------------------------------------------------------ FP metrics
def _rec(i, tokens, pred, source="wiki", n_pred=None, valid=True):
    return {
        "index": i, "dataset_index": i, "id": f"x-{i}", "source": source, "tokens": tokens, "gold": ["O"] * len(tokens),
        "pred": pred, "raw": "", "valid_json": valid, "request_error": False, "done_reason": "stop", "truncated": False,
        "total_ms": 0.0, "aligned_entities": len(extract_spans(pred)),
        "predicted_entities": len(extract_spans(pred)) if n_pred is None else n_pred,
    }


def test_fp_metrics_numbers_and_by_source():
    recs = [
        _rec(0, ["a", "b"], ["O", "O"]),
        _rec(1, ["a", "b"], ["B-LOC", "O"]),
        _rec(2, ["a", "b", "c"], ["B-PER", "I-PER", "B-ORG"], source="synthetic_handwritten"),
        _rec(3, ["a", "b"], ["O", "O"], source="synthetic_handwritten", n_pred=1),  # emitted but unaligned
    ]
    m = neg.fp_metrics(recs)
    assert m["false_positive_sentences"] == 2 and m["false_positive_sentence_rate"] == 0.5
    assert m["false_positive_entities"] == 3 and m["false_positive_entities_per_sentence"] == 0.75
    assert m["false_positive_type_counts"] == {"PER": 1, "ORG": 1, "LOC": 1}
    assert m["raw_predicted_sentence_rate"] == 0.75
    assert m["by_source"]["wiki"]["false_positive_sentence_rate"] == 0.5
    assert m["by_source"]["synthetic_handwritten"]["false_positive_entities_per_sentence"] == 1.0
    assert m["false_positive_sentence_rate_ci95"][0] < 0.5 < m["false_positive_sentence_rate_ci95"][1]
    assert neg.fp_metrics([])["false_positive_sentence_rate"] == 0.0 and neg.wilson_ci(0, 0) == [0.0, 0.0]
    assert neg.wilson_ci(0, 10)[0] == 0.0 and neg.wilson_ci(10, 10)[1] == 1.0
    s = neg.summarize_negatives("m", recs)
    assert s["kind"] == "negatives" and s["n_sentences"] == 4 and s["schema_validity_rate"] == 1.0
    assert "micro_f1" not in s


# ------------------------------------------------------------------ run_configs + verify (fake vLLM)
RED = "İSTİQAMƏTLƏNDİRMƏ"


def _install_fake_vllm(monkeypatch, behaviour, convs_log):
    class _Out:
        def __init__(self, text, plen):
            self.prompt_token_ids = [0] * plen
            self.outputs = [types.SimpleNamespace(text=text, token_ids=[0] * 5, finish_reason="stop")]

    class FakeLLM:
        def __init__(self, **kw):
            pass

        def chat(self, convs, sp, use_tqdm=False):
            outs = []
            for conv in convs:
                convs_log.append(conv)
                ents = behaviour(conv[-1]["content"], conv)
                outs.append(_Out(json.dumps({"entities": ents}, ensure_ascii=False), len(conv) * 10))
            return outs

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=FakeLLM, SamplingParams=lambda **kw: kw, __version__="fake"))
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", types.SimpleNamespace(StructuredOutputsParams=lambda **kw: kw))
    monkeypatch.setitem(
        sys.modules, "torch", types.SimpleNamespace(cuda=types.SimpleNamespace(device_count=lambda: 0, get_device_name=lambda i: ""))
    )


def _row(i, text, source="wiki", prefix="wiki"):
    toks = text.split()
    return {"tokens": toks, "tags": ["O"] * len(toks), "source": source, "id": f"{prefix}-{i}"}


class World:
    """Tiny stand-in for WikiANN + negatives files, patched into vllm_eval."""

    def __init__(self, monkeypatch):
        self.train = make_positives() + [S("Valeh Bakıya getdi", ["B-PER", "B-LOC", "O"])]
        self.val = [S(f"Şəhər{i} Bakıda idi", ["O", "B-LOC", "O"]) for i in range(6)]
        self.test = [S("Əli Gəncədə idi", ["B-PER", "B-LOC", "O"])]
        self.pool = [_row(i, t) for i, t in enumerate(
            ["Bu gün hava çox soyuq idi .", "Səhər yeməyində çay və çörək yedik .", "Axşam yağış yağmağa başladı .",
             "Mən hər gün işə gedirəm .", "Uşaqlar həyətdə oynayırdılar .", "Gecə qar yağdı və hər yer ağardı ."]
        )]
        self.neg_val = [
            _row(0, "Bu gün hava çox isti idi ."), _row(1, "Sabah yağış yağacaq ."),
            _row(0, "Anam bu gün plov bişirdi .", "synthetic_handwritten", "syn"),
            _row(1, "Saat artıq on ikidir .", "synthetic_handwritten", "syn"),
        ]
        self.neg_test = [_row(10, "Qış fəslində gün tez qaralır ."), _row(11, "Süfrəni hazırladıq .")]
        self.loaded: list[str] = []
        splits = {"train": self.train, "validation": self.val, "test": self.test}
        neg_files = {"pool": self.pool, "validation": self.neg_val, "test": self.neg_test}
        monkeypatch.setattr(vllm_eval, "load_wikiann_az", lambda split, cache_path=None: splits[split])
        monkeypatch.setattr(vllm_eval, "load_negatives", lambda path: self.loaded.append(path.stem.removeprefix("az_negatives_")) or neg_files[path.stem.removeprefix("az_negatives_")])
        monkeypatch.setattr(
            vllm_eval, "file_sha256",
            lambda p: vllm_eval.WIKIANN_AZ_SHA256[p.name.split("_")[-1].split(".")[0]] if "wikiann" in p.name else "sha-" + p.stem.removeprefix("az_negatives_"),
        )
        for name in neg.NEG_SPLITS:
            monkeypatch.setitem(vllm_eval.NEGATIVES_SHA256, name, f"sha-{name}")


def _fp_behaviour(world):
    """Gold for WikiANN val; on negatives tag the first word as LOC when the text mentions 'hava' or 'plov'."""
    gold = {" ".join(t): g for t, g in world.val + world.test}

    def behave(text, conv=None):
        if text in gold:
            toks = text.split()
            return [{"text": " ".join(toks[s:e]), "type": t} for t, s, e in extract_spans(gold[text])]
        if "hava" in text or "plov" in text:
            return [{"text": text.split()[0], "type": "LOC"}]
        return []

    return behave


def test_run_configs_with_negatives_end_to_end(tmp_path, monkeypatch):
    world = World(monkeypatch)
    convs = []
    _install_fake_vllm(monkeypatch, _fp_behaviour(world), convs)
    cfgs = [
        {"name": "v2-knn", "prompt": "v2", "shots": "knn", "k": 3},
        {"name": "v3-knn_mixed", "prompt": "v3", "shots": "knn_mixed", "k": 3},
        {"name": "v3-knn_plus_neg", "prompt": "v3", "shots": "knn_plus_neg", "k": 3},
        {"name": "v1", "prompt": "v1"},
    ]
    res = vllm_eval.run_configs("fake/m", "fk", cfgs, split="validation", out_dir=tmp_path, with_negatives=True)
    assert "pool" in world.loaded and "validation" in world.loaded and "test" not in world.loaded  # test negatives untouched
    n, n_neg = len(world.val), len(world.neg_val)
    # all the usual WikiANN reports are still written
    for c in cfgs:
        for suf in ("", "-redir"):
            assert (tmp_path / f"extract_fk-{c['name']}{suf}_validation_n{n}.json").exists()
    # one negatives report (no -redir variant) + predictions per config
    for c in cfgs:
        rp = tmp_path / f"extract_fk-{c['name']}_neg-validation_n{n_neg}.json"
        pp = tmp_path / f"predictions_fk-{c['name']}_neg-validation_n{n_neg}.jsonl"
        assert rp.exists() and pp.exists()
        rep = json.loads(rp.read_text(encoding="utf-8"))
        assert rep["kind"] == "negatives" and rep["split"] == "validation" and rep["label"] == "fk"
        assert rep["data_sha256"] == "sha-validation" and rep["config"]["name"] == c["name"]
        assert rep["false_positive_sentences"] == 2 and rep["false_positive_sentence_rate"] == 0.5  # "hava" + "plov"
        assert rep["false_positive_entities_per_sentence"] == 0.5
        assert rep["by_source"]["wiki"]["false_positive_sentence_rate"] == 0.5
        assert rep["by_source"]["synthetic_handwritten"]["false_positive_sentence_rate"] == 0.5
        assert {e["source"] for e in rep["false_positive_examples"]} == {"wiki", "synthetic_handwritten"}
        assert verify_neg(rp, world.neg_val) == []
    assert "fk-v3-knn_mixed_neg-validation" in res and res["fk-v3-knn_mixed_neg-validation"]["negative_pool_sha256"] == "sha-pool"
    assert res["fk-v1_neg-validation"]["negative_pool_sha256"] is None  # v1 / plain knn never use the pool
    assert res["fk-v2-knn_neg-validation"]["negative_pool_sha256"] is None
    # WikiANN F1 unaffected (model echoes gold)
    assert res["fk-v2-knn"]["micro_f1"] == 1.0 and res["fk-v3-knn_mixed"]["config"]["prompt"] == "v3"

    # --- leakage checks over every prompt that was built ---
    prompts = [c for c in convs if c[0]["role"] == "system"]
    neg_eval_texts = {" ".join(r["tokens"]) for r in world.neg_val}
    wikiann_eval = {" ".join(t) for t, _ in world.val + world.test}
    pool_texts = {" ".join(r["tokens"]) for r in world.pool}
    for c in prompts:
        query = c[-1]["content"]
        shot_users = [m["content"] for m in c[1:-1] if m["role"] == "user"]
        assert query not in shot_users  # never the query itself
        assert not set(shot_users) & neg_eval_texts  # negatives eval sentences never used as shots
        assert not set(shot_users) & wikiann_eval  # nor WikiANN validation/test sentences
    v3_prompts = [c for c in prompts if c[0]["content"] == SYSTEM_PROMPT_V3]
    v2_prompts = [c for c in prompts if c[0]["content"] == SYSTEM_PROMPT_V2]
    assert v3_prompts and v2_prompts
    # entity-free queries with knn_mixed get entity-free shots rendered as {"entities": []}
    mixed_neg = [c for c in v3_prompts if c[-1]["content"] == "Bu gün hava çox isti idi ."]
    assert any(m["content"] == '{"entities": []}' for c in mixed_neg for m in c if m["role"] == "assistant")
    shot_users = {m["content"] for c in v3_prompts for m in c[1:-1] if m["role"] == "user"}
    assert shot_users & pool_texts  # negatives from the pool really appear as shots in v3 prompts
    v2_shot_users = {m["content"] for c in v2_prompts for m in c[1:-1] if m["role"] == "user"}
    assert not v2_shot_users & pool_texts  # plain knn never sees negatives


def verify_neg(report_path, rows):
    return vp.verify_report(report_path, rows)


def test_pipeline_run_configs_then_select_then_verify(tmp_path, monkeypatch, capsys):
    """Notebook flow on fakes: Phase A reports -> fp_constrained selection -> verify, with the real file names."""
    world = World(monkeypatch)
    base = _fp_behaviour(world)

    def behave(text, conv):
        ents = base(text, conv)
        if text in {" ".join(t) for t, _ in world.val + world.test}:
            return ents  # WikiANN: echo gold
        has_neg_shot = any(m["role"] == "assistant" and m["content"] == '{"entities": []}' for m in conv)
        if conv[0]["content"] == SYSTEM_PROMPT_V3:
            # v3 stops tagging "plov"; only a negative shot also stops "hava"
            return [] if has_neg_shot or "hava" not in text else ents
        return ents

    _install_fake_vllm(monkeypatch, behave, [])
    cfgs = [
        {"name": "v2-knn", "prompt": "v2", "shots": "knn", "k": 3},
        {"name": "v3-knn", "prompt": "v3", "shots": "knn", "k": 3},
        {"name": "v3-knn_mixed", "prompt": "v3", "shots": "knn_mixed", "k": 3},
        {"name": "v3-knn_plus_neg", "prompt": "v3", "shots": "knn_plus_neg", "k": 3},
    ]
    vllm_eval.run_configs("fake/m", "fk", cfgs, split="validation", out_dir=tmp_path, with_negatives=True)
    monkeypatch.setattr(sys, "argv", ["select", "--label", "fk", "--reports-dir", str(tmp_path), "--objective", "fp_constrained", "--baseline", "v2-knn"])
    select_config.main()
    out = capsys.readouterr().out
    chosen = json.loads(out.strip().splitlines()[-1])
    assert chosen == {"name": "v3-knn_mixed", "prompt": "v3", "shots": "knn_mixed", "k": 3, "redirect": False}
    sel = json.loads((tmp_path / "selection_neg_fk.json").read_text(encoding="utf-8"))
    rates = {c["name"]: c["false_positive_sentence_rate"] for c in sel["candidates"]}
    assert rates == {"v2-knn": 0.5, "v3-knn": 0.25, "v3-knn_mixed": 0.0, "v3-knn_plus_neg": 0.0}
    assert sel["baseline"]["name"] == "v2-knn" and all(c["eligible"] for c in sel["candidates"])
    # the F1-only selector still works on the same directory and never picks a negatives report
    assert select_config.select("fk", tmp_path)["chosen"]["name"] in {c["name"] for c in cfgs}
    # every produced report verifies through the CLI (WikiANN reports against the patched wikiann loader)
    monkeypatch.setattr(vp, "load_neg_split", lambda split: world.neg_val)
    monkeypatch.setattr(vp, "load_split", lambda split: world.val)
    reports = sorted(str(f) for f in tmp_path.glob("extract_fk-*.json"))
    assert len(reports) == 4 * 5  # per config: base, -redir, -lc (WikiANN) + negatives, negatives -lc
    monkeypatch.setattr(sys, "argv", ["verify", *reports])
    with pytest.raises(SystemExit) as ex:
        vp.main()
    assert ex.value.code == 0


def test_negative_pool_only_loaded_when_needed_and_guards(tmp_path, monkeypatch):
    world = World(monkeypatch)
    _install_fake_vllm(monkeypatch, _fp_behaviour(world), [])
    vllm_eval.run_configs(
        "fake/m", "fk", [{"name": "v2-knn", "prompt": "v2", "shots": "knn", "k": 2}], split="validation", out_dir=tmp_path,
        with_negatives=True,
    )
    assert world.loaded == ["validation"]  # pool NOT loaded for plain knn
    world.loaded.clear()
    vllm_eval.run_configs("fake/m", "fk", [{"name": "v3-knn_mixed", "prompt": "v3", "shots": "knn_mixed", "k": 2}], split="validation", out_dir=tmp_path)
    assert world.loaded == ["pool"]  # pool needed, negatives eval not requested
    assert not list(tmp_path.glob("*neg-validation*")) or all("v2-knn" in p.name for p in tmp_path.glob("*neg-validation*"))

    with pytest.raises(ValueError, match="with-negatives"):
        vllm_eval.run_configs("x", "m", [{"name": "a"}], split="train", out_dir=tmp_path, with_negatives=True)
    with pytest.raises(ValueError):
        vllm_eval.run_configs("x", "m", [{"name": "a", "prompt": "v9"}], split="validation", out_dir=tmp_path)
    # normalize: v3 + new shot modes are valid, v2 output format unchanged
    assert vllm_eval.normalize_config({"name": "n", "prompt": "v3", "shots": "knn_plus_neg", "k": 5}) == {
        "name": "n", "prompt": "v3", "shots": "knn_plus_neg", "k": 5, "n_shots": 5}
    assert vllm_eval.normalize_config({"name": "n", "prompt": "v2", "shots": "knn", "k": 4}) == {
        "name": "n", "prompt": "v2", "shots": "knn", "k": 4, "n_shots": 4}
    with pytest.raises(ValueError):
        vllm_eval.normalize_config({"name": "n", "prompt": "v3", "shots": "random"})

    # hash mismatch of a negatives file and pool/eval overlap are refused
    monkeypatch.setitem(vllm_eval.NEGATIVES_SHA256, "validation", "other")
    with pytest.raises(RuntimeError, match="negatives validation sha256 mismatch"):
        vllm_eval.run_configs("x", "m", [{"name": "a", "prompt": "v1"}], split="validation", out_dir=tmp_path, with_negatives=True)
    monkeypatch.setitem(vllm_eval.NEGATIVES_SHA256, "validation", "sha-validation")
    world.pool.append(world.neg_val[0])  # pool now contains an evaluated sentence
    with pytest.raises(RuntimeError, match="overlaps"):
        vllm_eval.run_configs(
            "x", "m", [{"name": "a", "prompt": "v3", "shots": "knn_mixed", "k": 2}], split="validation", out_dir=tmp_path,
            with_negatives=True,
        )


def test_verify_negatives_report_detects_tampering(tmp_path, monkeypatch):
    world = World(monkeypatch)
    _install_fake_vllm(monkeypatch, _fp_behaviour(world), [])
    vllm_eval.run_configs(
        "fake/m", "fk", [{"name": "v3-knn", "prompt": "v3", "shots": "knn", "k": 2}], split="validation", out_dir=tmp_path,
        with_negatives=True,
    )
    n_neg = len(world.neg_val)
    rp = tmp_path / f"extract_fk-v3-knn_neg-validation_n{n_neg}.json"
    pp = tmp_path / f"predictions_fk-v3-knn_neg-validation_n{n_neg}.jsonl"
    rep = json.loads(rp.read_text(encoding="utf-8"))
    assert verify_neg(rp, world.neg_val) == []

    # 1. stored FP metric disagrees with the predictions
    bad = dict(rep, false_positive_sentence_rate=0.0)
    rp.write_text(json.dumps(bad), encoding="utf-8")
    assert any("false_positive_sentence_rate" in e for e in verify_neg(rp, world.neg_val))
    bad = json.loads(json.dumps(rep))
    bad["by_source"]["wiki"]["false_positive_sentences"] = 0
    rp.write_text(json.dumps(bad), encoding="utf-8")
    assert any("by_source" in e for e in verify_neg(rp, world.neg_val))
    rp.write_text(json.dumps(rep), encoding="utf-8")

    # 2. a prediction was edited after the fact (a false positive removed)
    lines = [json.loads(line) for line in pp.read_text(encoding="utf-8").splitlines()]
    original = pp.read_text(encoding="utf-8")
    fp_i = next(i for i, r in enumerate(lines) if any(t != "O" for t in r["pred"]))
    lines[fp_i]["pred"] = ["O"] * len(lines[fp_i]["pred"])
    pp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in lines), encoding="utf-8")
    assert any("false_positive" in e for e in verify_neg(rp, world.neg_val))
    pp.write_text(original, encoding="utf-8")

    # 3. gold tags in the predictions are not all-O
    lines = [json.loads(line) for line in original.splitlines()]
    lines[0]["gold"][0] = "B-LOC"
    pp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in lines), encoding="utf-8")
    errs = verify_neg(rp, world.neg_val)
    assert any("not all-O" in e for e in errs) and any("differ" in e for e in errs)
    pp.write_text(original, encoding="utf-8")

    # 4. the negatives file differs (tokens / ids / tags) from what the report was computed on
    other = [dict(r) for r in world.neg_val]
    other[1] = dict(other[1], tokens=["başqa", "cümlə"], tags=["O", "O"])
    assert any("differ" in e for e in verify_neg(rp, other))
    other = [dict(r) for r in world.neg_val]
    other[0] = dict(other[0], id="wiki-999")
    assert any("differ" in e for e in verify_neg(rp, other))
    assert any("out of range" in e for e in verify_neg(rp, world.neg_val[:2]))

    # 5. wrong file hash recorded
    rp.write_text(json.dumps(dict(rep, data_sha256="0" * 64)), encoding="utf-8")
    assert any("data_sha256" in e for e in verify_neg(rp, world.neg_val))
    rp.write_text(json.dumps(rep), encoding="utf-8")

    # CLI path loads the negatives of the report's split (not the WikiANN split)
    requested = []
    monkeypatch.setattr(vp, "load_neg_split", lambda split: requested.append(split) or world.neg_val)
    monkeypatch.setattr(sys, "argv", ["verify", str(rp)])
    with pytest.raises(SystemExit) as ex:
        vp.main()
    assert ex.value.code == 0 and requested == ["validation"]


# ------------------------------------------------------------------ select_config fp_constrained
def _wiki_rep(d, label, name, f1, n_shots=8, split="validation", redirect=False, prompt="v3"):
    rep = {
        "model": f"{label}-{name}" + ("-redir" if redirect else ""), "label": label, "split": split, "micro_f1": f1,
        "micro_f1_ci95": [round(f1 - 0.02, 4), round(f1 + 0.02, 4)], "redirect_rule": redirect,
        "config": {"name": name, "prompt": prompt, "shots": "knn", "k": n_shots, "n_shots": n_shots},
    }
    (d / f"extract_{rep['model']}_{split}_n1000.json").write_text(json.dumps(rep), encoding="utf-8")


def _neg_rep(d, label, name, fp, n_shots=8, split="validation", prompt="v3"):
    rep = {
        "kind": "negatives", "model": f"{label}-{name}", "label": label, "split": split, "false_positive_sentence_rate": fp,
        "false_positive_sentence_rate_ci95": [max(0.0, fp - 0.05), min(1.0, fp + 0.05)], "false_positive_entities_per_sentence": fp,
        "config": {"name": name, "prompt": prompt, "shots": "knn", "k": n_shots, "n_shots": n_shots},
    }
    (d / f"extract_{label}-{name}_neg-{split}_n245.json").write_text(json.dumps(rep), encoding="utf-8")


def _add(d, label, name, f1, fp, n_shots=8, prompt="v3"):
    _wiki_rep(d, label, name, f1, n_shots, prompt=prompt)
    _neg_rep(d, label, name, fp, n_shots, prompt=prompt)


def test_fp_constrained_picks_lowest_fp_subject_to_f1_margin(tmp_path):
    L = "lab"
    _add(tmp_path, L, "v2-knn", 0.8400, 0.60, prompt="v2")
    _add(tmp_path, L, "v3-knn", 0.8350, 0.30)  # F1 within margin, FP lower
    _add(tmp_path, L, "v3-knn_mixed", 0.8200, 0.05)  # lowest FP but F1 more than 0.01 below baseline -> ineligible
    _add(tmp_path, L, "v3-knn_plus_neg", 0.8300, 0.20)  # exactly baseline - 0.01 -> eligible, lowest eligible FP
    out = select_config.select_fp_constrained(L, "v2-knn", tmp_path)
    assert out["chosen"] == {"name": "v3-knn_plus_neg", "prompt": "v3", "shots": "knn", "k": 8, "redirect": False}
    assert out["objective"] == "fp_constrained" and out["f1_floor"] == 0.83
    by = {c["name"]: c for c in out["candidates"]}
    assert by["v3-knn_mixed"]["eligible"] is False and by["v3-knn"]["eligible"] and by["v2-knn"]["eligible"]
    assert [c["name"] for c in out["candidates"]][-1] == "v3-knn_mixed"  # ineligible sorted last
    assert out["baseline"] == {"name": "v2-knn", "micro_f1": 0.84, "false_positive_sentence_rate": 0.6}
    assert "v2-knn" in out["rule"] and "0.01" in out["rule"]
    assert all({"micro_f1", "ci95", "false_positive_sentence_rate", "false_positive_sentence_rate_ci95"} <= set(c) for c in out["candidates"])
    saved = json.loads((tmp_path / f"selection_neg_{L}.json").read_text(encoding="utf-8"))
    assert saved["chosen"] == out["chosen"] and len(saved["candidates"]) == 4
    assert not (tmp_path / f"selection_{L}.json").exists()  # does not overwrite the F1 selection file

    # just outside the margin -> excluded
    _add(tmp_path, L, "v3-knn_plus_neg", 0.8299, 0.20)
    assert select_config.select_fp_constrained(L, "v2-knn", tmp_path)["chosen"]["name"] == "v3-knn"


def test_fp_constrained_tie_breaks_and_baseline_default(tmp_path):
    L = "lab"
    _add(tmp_path, L, "v2-knn", 0.84, 0.40, prompt="v2")
    _add(tmp_path, L, "a", 0.84, 0.20, n_shots=8)
    _add(tmp_path, L, "b", 0.85, 0.20, n_shots=8)  # same FP, higher F1 -> wins
    _add(tmp_path, L, "c", 0.85, 0.20, n_shots=4)  # same FP and F1, fewer shots -> wins
    assert select_config.select_fp_constrained(L, "v2-knn", tmp_path)["chosen"]["name"] == "c"
    _add(tmp_path, L, "d", 0.85, 0.20, n_shots=4)  # exact tie -> name order ("c" < "d")
    assert select_config.select_fp_constrained(L, "v2-knn", tmp_path)["chosen"]["name"] == "c"
    # nothing beats the baseline -> baseline is chosen (never worse than the pre-registered fallback)
    d2 = tmp_path / "second"
    d2.mkdir()
    _add(d2, L, "v2-knn", 0.84, 0.10, prompt="v2")
    _add(d2, L, "x", 0.84, 0.30)
    assert select_config.select_fp_constrained(L, "v2-knn", d2)["chosen"]["name"] == "v2-knn"
    # --baseline NAME: a different baseline changes the F1 floor
    out = select_config.select_fp_constrained(L, "b", tmp_path)
    assert out["baseline"]["name"] == "b" and out["f1_floor"] == 0.84
    assert out["chosen"]["name"] == "c"


def test_fp_constrained_ignores_test_other_labels_redirect_and_incomplete(tmp_path):
    L = "lab"
    _add(tmp_path, L, "v2-knn", 0.84, 0.50, prompt="v2")
    _add(tmp_path, L, "good", 0.84, 0.25)
    # test-split reports (even with great numbers) can never be selected
    _wiki_rep(tmp_path, L, "leak", 0.99, split="test")
    _neg_rep(tmp_path, L, "leak", 0.0, split="test")
    # another label is ignored
    _add(tmp_path, "other", "better", 0.95, 0.0)
    # redirect variants do not provide the F1 of a config
    _wiki_rep(tmp_path, L, "redironly", 0.95, redirect=True)
    _neg_rep(tmp_path, L, "redironly", 0.0)
    # a config with only one of the two reports is skipped (and listed)
    _wiki_rep(tmp_path, L, "nowiki-neg", 0.90)
    _neg_rep(tmp_path, L, "negonly", 0.0)
    out = select_config.select_fp_constrained(L, "v2-knn", tmp_path)
    assert out["chosen"]["name"] == "good"
    assert {c["name"] for c in out["candidates"]} == {"v2-knn", "good"}
    assert any("negonly" in s for s in out["skipped"]) and any("nowiki-neg" in s for s in out["skipped"])
    assert any("redironly" in s for s in out["skipped"])


def test_fp_constrained_errors_and_f1_objective_unchanged(tmp_path, monkeypatch, capsys):
    with pytest.raises(SystemExit):
        select_config.select_fp_constrained("none", "v2-knn", tmp_path)
    _add(tmp_path, "lab", "v3-knn", 0.84, 0.2)
    with pytest.raises(SystemExit, match="baseline"):
        select_config.select_fp_constrained("lab", "v2-knn", tmp_path)
    # CLI: --objective fp_constrained prints the chosen config JSON and writes selection_neg_<label>.json
    _add(tmp_path, "lab", "v2-knn", 0.84, 0.5, prompt="v2")
    monkeypatch.setattr(sys, "argv", ["select", "--label", "lab", "--reports-dir", str(tmp_path), "--objective", "fp_constrained", "--baseline", "v2-knn"])
    select_config.main()
    cap = capsys.readouterr()
    assert json.loads(cap.out.strip().splitlines()[-1])["name"] == "v3-knn" and "FP-rate" in cap.err
    # default objective still the old argmax-F1 rule and ignores negatives reports
    monkeypatch.setattr(sys, "argv", ["select", "--label", "lab", "--reports-dir", str(tmp_path)])
    select_config.main()
    assert (tmp_path / "selection_lab.json").exists()
    assert json.loads((tmp_path / "selection_lab.json").read_text(encoding="utf-8"))["rule"] == select_config.RULE
