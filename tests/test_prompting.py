import json
import sys
import types

import pytest

from src import select_config, vllm_eval
from src.extract import SYSTEM_PROMPT
from src.metrics import extract_spans
from src.prompting import (
    REDIRECT_DEFAULT_TYPE,
    SYSTEM_PROMPT_V2,
    ShotRetriever,
    az_upper,
    bio_to_entities,
    build_messages_v2,
    redirect_postprocess,
)
from src.verify_predictions import verify_report

RED = "İSTİQAMƏTLƏNDİRMƏ"


def S(text, tags):
    toks = text.split()
    assert len(toks) == len(tags)
    return toks, tags


def make_train():
    return [
        S("Bakı gözəl şəhərdir", ["B-LOC", "O", "O"]),
        S("Əli Bakıda yaşayır", ["B-PER", "B-LOC", "O"]),
        S("Əli Bakıda yaşayır", ["B-PER", "B-LOC", "O"]),  # duplicate text
        S("Heç nə yoxdur burada", ["O", "O", "O", "O"]),  # no entity
        S("Qarabağ klubu qalib gəldi", ["B-ORG", "O", "O", "O"]),
        S("Salplar ( sinif ) kəndi", ["B-LOC", "I-LOC", "I-LOC", "I-LOC", "O"]),
        S(f"{RED} Honkonq Çin Universiteti", ["O", "B-ORG", "I-ORG", "I-ORG"]),
        S("Kəlbəcər rayonunda yaşayır Vüqar", ["B-LOC", "I-LOC", "O", "B-PER"]),
        S("Valeh Bakıya getdi", ["B-PER", "B-LOC", "O"]),
        S("Leyla Gəncədə oxuyur", ["B-PER", "B-LOC", "O"]),
        S("Heydər Əliyev Prezident idi", ["B-PER", "I-PER", "O", "O"]),
        S("Neftçi klubu Bakıda oynadı", ["B-ORG", "O", "B-LOC", "O"]),
    ]


# ---------------- conventions script ----------------
def test_derive_conventions_on_tiny_split(tmp_path, monkeypatch):
    from scripts import derive_conventions as dc

    sents = [
        S("Kəlbəcər rayonunda yaşayır", ["B-LOC", "I-LOC", "O"]),
        S("Salplar ( sinif ) kəndi", ["B-LOC", "I-LOC", "I-LOC", "I-LOC", "O"]),
        S("Bakı şəhəri böyükdür", ["B-LOC", "O", "O"]),
        S("Xarkov şəhəri", ["B-LOC", "O"]),
        S("Ayaks `` Qalatasaray '' yaxşıdır", ["B-ORG", "O", "B-ORG", "O", "O"]),
        S("istiqamətləndirmə Honkonq Çin Universiteti", ["O", "B-ORG", "I-ORG", "I-ORG"]),
        S(f"{RED} Əli Vəliyev", ["O", "B-PER", "I-PER"]),
        S(f"{RED} Zaqatala", ["O", "B-LOC"]),
        S("Heç nə yoxdur", ["O", "O", "O"]),
    ]
    stats = dc.compute_stats(sents)
    assert stats["n_sentences"] == 9 and stats["zero_entity_sentences"] == 1
    assert stats["trailing_nouns"]["rayon"]["inside"] == 1
    assert stats["trailing_nouns"]["şəhər"]["outside"] == 2
    p = stats["parentheses_after_entity"]
    assert p["total"] == 1 and p["open_inside_span"] == 1 and p["whole_parenthetical_inside"] == 1
    r = stats["redirects"]
    assert r["total"] == 3 and r["single_span_over_tokens_1_to_end"] == 3  # lowercase variant matched too
    assert r["type_distribution_of_single_spans"] == {"ORG": 1, "PER": 1, "LOC": 1}
    assert stats["quotes"]["quote_tagged_inside_entity"] == 0

    train_file = tmp_path / "train.jsonl"
    train_file.write_text("".join(json.dumps({"tokens": t, "tags": g}) + "\n" for t, g in sents), encoding="utf-8")
    seen = []
    monkeypatch.setattr(dc, "default_cache", lambda split: seen.append(split) or train_file)
    out = tmp_path / "stats.json"
    monkeypatch.setattr(sys, "argv", ["derive_conventions", "--out", str(out)])
    dc.main()
    assert seen == ["train"]  # ONLY the train split is ever requested
    assert json.loads(out.read_text(encoding="utf-8"))["n_sentences"] == 9


# ---------------- prompting helpers ----------------
def test_bio_to_entities_and_az_upper():
    toks, tags = S("Əli Vəli Bakıda yaşayır", ["B-PER", "I-PER", "B-LOC", "O"])
    assert bio_to_entities(toks, tags) == [{"text": "Əli Vəli", "type": "PER"}, {"text": "Bakıda", "type": "LOC"}]
    assert bio_to_entities(["a"], ["O"]) == []
    assert az_upper("istiqamətləndirmə") == RED and az_upper("ıi") == "Iİ"


def test_system_prompt_v2_extends_v1_and_has_conventions():
    base = SYSTEM_PROMPT.split("4. If no entities")[0]
    assert SYSTEM_PROMPT_V2.startswith(base)
    assert "If no entities exist" not in SYSTEM_PROMPT_V2
    for needle in ("Nearly every sentence", "parenthetical", "rayon", "şəhər", "İSTİQAMƏTLƏNDİRMƏ"):
        assert needle in SYSTEM_PROMPT_V2


def test_build_messages_v2_structure():
    shots = [S("Əli Bakıda yaşayır", ["B-PER", "B-LOC", "O"]), S("Gəncə böyükdür", ["B-LOC", "O"])]
    msgs = build_messages_v2(["Salam", "Bakı"], shots)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert msgs[0]["content"] == SYSTEM_PROMPT_V2
    assert msgs[1]["content"] == "Əli Bakıda yaşayır"
    assert json.loads(msgs[2]["content"]) == {
        "entities": [{"text": "Əli", "type": "PER"}, {"text": "Bakıda", "type": "LOC"}]
    }
    assert msgs[-1] == {"role": "user", "content": "Salam Bakı"}
    assert build_messages_v2(["x"], [])[-1]["content"] == "x" and len(build_messages_v2(["x"], [])) == 2


# ---------------- retriever ----------------
def test_pool_excludes_eval_texts_duplicates_and_empty():
    train = make_train()
    r = ShotRetriever.from_splits(
        train,
        validation=[S("Valeh Bakıya getdi", ["O", "O", "O"])],  # labels irrelevant, text match
        test=[S("Leyla Gəncədə oxuyur", ["O", "O", "O"])],
    )
    texts = [" ".join(t) for t, _ in r.pool]
    assert "Valeh Bakıya getdi" not in texts and "Leyla Gəncədə oxuyur" not in texts
    assert texts.count("Əli Bakıda yaşayır") == 1
    assert "Heç nə yoxdur burada" not in texts
    assert len(texts) == len(set(texts)) == len(train) - 4  # 2 excluded + 1 dup + 1 no-entity
    assert all(any(t != "O" for t in tags) for _, tags in r.pool)


def test_knn_deterministic_excludes_query_and_orders_least_to_most_similar():
    train = make_train()
    r = ShotRetriever(train)
    q = ["Qarabağ", "klubu", "qalib", "gəldi"]  # identical text exists in pool
    shots = r.knn(q, 3)
    assert len(shots) == 3
    assert all(" ".join(t) != " ".join(q) for t, _ in shots)
    assert r.knn(q, 3) == shots
    r2 = ShotRetriever(list(train))
    assert r2.knn(q, 3) == shots
    q2 = ["Neftçi", "klubu", "Bakıda", "oynayır"]
    shots2 = r.knn(q2, 2)
    assert " ".join(shots2[-1][0]) == "Neftçi klubu Bakıda oynadı"  # most similar last
    assert len(r.knn(q2, 100)) == len(r) - 0  # k larger than pool -> whole pool (query not in pool)


def test_knn_tie_break_by_pool_index():
    pool = [S("Aa Bb", ["B-PER", "O"]), S("Aa Bb", ["B-PER", "O"]), S("Cc Dd", ["B-LOC", "O"])]
    r = ShotRetriever(pool)  # first two are duplicates -> pool of 2
    assert len(r) == 2
    r = ShotRetriever([S("Aa Bb x", ["B-PER", "O", "O"]), S("Aa Bb y", ["B-LOC", "O", "O"])])
    got = r.knn(["Aa", "Bb", "z"], 2)
    assert [" ".join(t) for t, _ in got] == ["Aa Bb y", "Aa Bb x"]  # equal sims: index 0 ranked first -> last


def test_static_is_deterministic_and_stratified():
    train = make_train() * 1 + [
        S("Nərmin Gəncədə yaşayır", ["B-PER", "B-LOC", "O"]),
        S("Tofiq Bakı Dövlət Universitetində oxuyur", ["B-PER", "B-ORG", "I-ORG", "I-ORG", "O"]),
    ]
    r = ShotRetriever(train)
    a = r.static(5, seed=42)
    assert a == r.static(5, seed=42) and a == ShotRetriever(train).static(5, seed=42)
    types_ = {t for tokens, tags in a for t, _, _ in extract_spans(tags)}
    assert {"PER", "ORG", "LOC"} <= types_
    texts = [" ".join(t) for t, _ in a]
    assert any(t.startswith(RED) for t in texts)
    assert any("(" in t for t in texts)
    assert len(set(texts)) == len(texts) == 5
    assert len(r.static(2)) == 2 and len(r.static(1000)) <= len(r)


# ---------------- redirect rule ----------------
@pytest.mark.parametrize("first", [RED, "istiqamətləndirmə", "İstiqamətləndirmə", "İSTİQAMƏTLƏNDİRMƏ".lower(), "İSTİQAMƏTLƏNDİRMƏ"])
def test_redirect_postprocess_variants(first):
    toks = [first, "Honkonq", "Çin", "Universiteti"]
    out = redirect_postprocess(toks, ["O", "B-PER", "O", "O"])
    assert out == ["O", "B-PER", "I-PER", "I-PER"]  # type of first predicted span
    assert redirect_postprocess(toks, ["O"] * 4) == ["O", f"B-{REDIRECT_DEFAULT_TYPE}", f"I-{REDIRECT_DEFAULT_TYPE}", f"I-{REDIRECT_DEFAULT_TYPE}"]
    assert REDIRECT_DEFAULT_TYPE == "ORG"


def test_redirect_postprocess_nfd_and_edge_cases():
    import unicodedata

    toks = [unicodedata.normalize("NFD", RED), "Bakı", "(", "film", ")"]
    assert redirect_postprocess(toks, ["O"] * 5) == ["O", "B-ORG", "I-ORG", "I-ORG", "I-ORG"]
    assert redirect_postprocess([RED, "Bakı"], ["B-LOC", "O"]) == ["O", "B-LOC"]
    assert redirect_postprocess([RED], ["O"]) == ["O"]  # nothing after the marker
    plain = ["Bakı", "gözəldir"]
    bio = ["B-LOC", "O"]
    assert redirect_postprocess(plain, bio) is bio
    assert redirect_postprocess(["İSTİQAMƏT", "x"], ["O", "O"]) == ["O", "O"]


# ---------------- run_configs with fake vllm ----------------
def _install_fake_vllm(monkeypatch, tmp_sents, use_prompt_ids=True):
    class _Out:
        def __init__(self, text, plen):
            self.prompt_token_ids = [0] * plen if use_prompt_ids else None
            self.outputs = [types.SimpleNamespace(text=text, token_ids=[0] * 7, finish_reason="stop")]

    gold_by_text = {" ".join(t): g for t, g in tmp_sents["eval"]}
    state = {"inits": 0}

    class FakeLLM:
        def __init__(self, **kw):
            state["inits"] += 1

        def chat(self, convs, sp, use_tqdm=False):
            outs = []
            for conv in convs:
                text = conv[-1]["content"]
                gold = gold_by_text[text]
                ents = [{"text": " ".join(text.split()[s:e]), "type": t} for t, s, e in extract_spans(gold)]
                if text.startswith(RED):
                    ents = []  # model misses redirects; the -redir rule should repair them
                outs.append(_Out(json.dumps({"entities": ents}, ensure_ascii=False), len(conv) * 10))
            return outs

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=FakeLLM, SamplingParams=lambda **kw: kw, __version__="fake"))
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", types.SimpleNamespace(StructuredOutputsParams=lambda **kw: kw))
    monkeypatch.setitem(
        sys.modules, "torch", types.SimpleNamespace(cuda=types.SimpleNamespace(device_count=lambda: 0, get_device_name=lambda i: ""))
    )
    return state


def test_run_configs_end_to_end_with_fake_vllm(tmp_path, monkeypatch):
    train = make_train()
    val = [S(f"Şəhər{i} Bakıda idi", ["O", "B-LOC", "O"]) for i in range(30)] + [S(f"{RED} Honkonq Çin Universiteti", ["O", "B-ORG", "I-ORG", "I-ORG"])]
    test = [S("Əli Gəncədə idi", ["B-PER", "B-LOC", "O"])]
    splits = {"train": train, "validation": val, "test": test}
    state = _install_fake_vllm(monkeypatch, {"eval": val})
    loaded = []
    monkeypatch.setattr(vllm_eval, "load_wikiann_az", lambda split, cache_path=None: loaded.append(split) or splits[split])
    monkeypatch.setattr(vllm_eval, "file_sha256", lambda p: vllm_eval.WIKIANN_AZ_SHA256[p.name.split("_")[-1].split(".")[0]])

    cfgs = [
        {"name": "v1", "prompt": "v1"},
        {"name": "v2-static-k3", "prompt": "v2", "shots": "static", "k": 3},
        {"name": "v2-knn-k4", "prompt": "v2", "shots": "knn", "k": 4},
    ]
    res = vllm_eval.run_configs("fake/model", "fake", cfgs, split="validation", out_dir=tmp_path)
    assert state["inits"] == 1  # model loaded once
    assert set(res) == {f"fake-{n}{s}" for n in ("v1", "v2-static-k3", "v2-knn-k4") for s in ("", "-redir", "-lc")}
    n = len(val)
    for name, summ in res.items():
        assert summ["split"] == "validation" and summ["data_sha256"] == vllm_eval.WIKIANN_AZ_SHA256["validation"]
        assert (tmp_path / f"predictions_{name}_validation_n{n}.jsonl").exists()
        assert (tmp_path / f"extract_{name}_validation_n{n}.json").exists()
        assert summ["prompt_tokens"]["max"] >= summ["prompt_tokens"]["min"] > 0
        assert verify_report(tmp_path / f"extract_{name}_validation_n{n}.json", val) == []
    assert res["fake-v1"]["micro_f1"] < 1.0 and res["fake-v1-redir"]["micro_f1"] == 1.0
    assert res["fake-v1-redir"]["redirect_rule"] is True and res["fake-v1"]["redirect_rule"] is False
    recs = [json.loads(line) for line in (tmp_path / f"predictions_fake-v1-redir_validation_n{n}.jsonl").read_text(encoding="utf-8").splitlines()]
    assert recs[-1]["raw"] == '{"entities": []}' and recs[-1]["pred_before_redirect"] == ["O"] * 4
    assert res["fake-v2-knn-k4"]["config"] == {"name": "v2-knn-k4", "prompt": "v2", "shots": "knn", "k": 4, "n_shots": 4}


def test_run_configs_rejects_bad_configs_and_hash_mismatch(tmp_path, monkeypatch):
    val = [S("Əli Gəncədə idi", ["B-PER", "B-LOC", "O"])]
    _install_fake_vllm(monkeypatch, {"eval": val})
    monkeypatch.setattr(vllm_eval, "load_wikiann_az", lambda split, cache_path=None: val)
    monkeypatch.setattr(vllm_eval, "file_sha256", lambda p: "bad")
    with pytest.raises(ValueError):
        vllm_eval.run_configs("x", "m", [{"name": "a-redir", "prompt": "v1"}], split="validation", out_dir=tmp_path)
    with pytest.raises(ValueError):
        vllm_eval.run_configs("x", "m", [{"name": "a", "prompt": "v9"}], split="validation", out_dir=tmp_path)
    with pytest.raises(ValueError):
        vllm_eval.run_configs("x", "m", [{"name": "a"}, {"name": "a"}], split="validation", out_dir=tmp_path)
    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        vllm_eval.run_configs("x", "m", [{"name": "a", "prompt": "v1"}], split="validation", out_dir=tmp_path)


# ---------------- select_config ----------------
def _write_report(d, label, name, f1, n_shots, redirect, split="validation", prompt="v2"):
    cfg_name = name.removesuffix("-redir")
    rep = {
        "model": f"{label}-{name}", "label": label, "split": split, "micro_f1": f1, "micro_f1_ci95": [f1 - 0.02, f1 + 0.02],
        "redirect_rule": redirect,
        "config": {"name": cfg_name, "prompt": prompt, "shots": "knn" if prompt == "v2" else None, "k": n_shots, "n_shots": n_shots},
    }
    (d / f"extract_{label}-{name}_{split}_n1000.json").write_text(json.dumps(rep), encoding="utf-8")


def test_select_config_argmax_and_tie_breaks(tmp_path):
    L = "lab"
    _write_report(tmp_path, L, "v1", 0.60, 2, False, prompt="v1")
    _write_report(tmp_path, L, "v1-redir", 0.62, 2, True, prompt="v1")
    _write_report(tmp_path, L, "v2-knn-k16", 0.70, 16, False)
    _write_report(tmp_path, L, "v2-knn-k16-redir", 0.72, 16, True)
    _write_report(tmp_path, L, "v2-knn-k8", 0.72, 8, False)
    _write_report(tmp_path, L, "v2-knn-k8-redir", 0.72, 8, True)
    # a test report with a higher F1 must never be considered
    _write_report(tmp_path, L, "v2-test-leak", 0.99, 8, False, split="test")
    # other label must be ignored
    _write_report(tmp_path, "lab2", "v2-other", 0.95, 8, False)
    out = select_config.select(L, tmp_path)
    assert out["chosen"] == {"name": "v2-knn-k8", "prompt": "v2", "shots": "knn", "k": 8, "redirect": False}
    assert out["rule"] == "argmax validation micro-F1, pre-registered"
    assert {c["name"] for c in out["candidates"]} == {
        "v1", "v1-redir", "v2-knn-k16", "v2-knn-k16-redir", "v2-knn-k8", "v2-knn-k8-redir"
    }
    assert json.loads((tmp_path / f"selection_{L}.json").read_text(encoding="utf-8"))["chosen"] == out["chosen"]
    # clear winner with redirect
    _write_report(tmp_path, L, "v2-knn-k16-redir", 0.80, 16, True)
    out = select_config.select(L, tmp_path)
    assert out["chosen"]["name"] == "v2-knn-k16" and out["chosen"]["redirect"] is True


def test_select_config_no_reports(tmp_path):
    with pytest.raises(SystemExit):
        select_config.select("none", tmp_path)


# ---------------- verify_predictions uses report["split"] ----------------
def test_verify_uses_report_split(tmp_path, monkeypatch):
    from src import verify_predictions as vp
    from src.extract import summarize_records, write_predictions

    val = [S("Bakı gözəldir", ["B-LOC", "O"])]
    test = [S("İlham gəldi", ["B-PER", "O"])]
    recs = [
        {"index": 0, "dataset_index": 0, "tokens": val[0][0], "gold": val[0][1], "pred": val[0][1], "raw": "",
         "valid_json": True, "request_error": False, "done_reason": "stop", "truncated": False, "total_ms": 0.0,
         "aligned_entities": 1, "predicted_entities": 1}
    ]
    write_predictions(tmp_path / "p.jsonl", recs)
    rep = summarize_records("m", recs)
    rep.update({"predictions_file": "p.jsonl", "subset": None, "split": "validation"})
    rp = tmp_path / "r.json"
    rp.write_text(json.dumps(rep), encoding="utf-8")
    requested = []
    monkeypatch.setattr(vp, "load_split", lambda split: requested.append(split) or {"validation": val, "test": test}[split])
    assert vp.verify_report(rp) == [] and requested == ["validation"]
    # same predictions declared as test -> gold mismatch against the test split
    rep["split"] = "test"
    rp.write_text(json.dumps(rep), encoding="utf-8")
    assert any("differ from local test data" in e for e in vp.verify_report(rp))
    # legacy report without split defaults to test
    del rep["split"]
    rp.write_text(json.dumps(rep), encoding="utf-8")
    requested.clear()
    vp.verify_report(rp)
    assert requested == ["test"]
    # wrong data hash is flagged
    rep.update({"split": "validation", "data_sha256": "0" * 64})
    rp.write_text(json.dumps(rep), encoding="utf-8")
    assert any("data_sha256" in e for e in vp.verify_report(rp, val))
