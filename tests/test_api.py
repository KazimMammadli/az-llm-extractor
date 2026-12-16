import json
import logging

import httpx
import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.backends import (
    BackendError,
    BackendResult,
    BackendTimeout,
    OllamaBackend,
    OpenAICompatBackend,
    make_backend_from_env,
)
from src.api.tokenize import tokenize_with_offsets

@pytest.fixture(autouse=True)
def _default_v1(monkeypatch):
    """Existing tests run the cheap v1 path; v2 tests opt in via env."""
    monkeypatch.setenv("PROMPT", "v1")


TEXT = "İlham Əliyev Bakı Dövlət Universitetində çıxış etdi."


class FakeBackend:
    name = "fake"
    model = "fake-model"

    def __init__(self, content="", done_reason="stop", exc=None, healthy=True):
        self.content, self.done_reason, self.exc, self.healthy = content, done_reason, exc, healthy

    def chat(self, messages, json_schema):
        if self.exc:
            raise self.exc
        return BackendResult(self.content, self.done_reason, 12.5, 100, 20)

    def health(self):
        return self.healthy


def ents(*pairs):
    return json.dumps({"entities": [{"text": t, "type": ty} for t, ty in pairs]}, ensure_ascii=False)


def client(**kw):
    return TestClient(create_app(FakeBackend(**kw)))


def post(c, text):
    return c.post("/extract", json={"text": text})


def test_happy_path_offsets():
    c = client(content=ents(("İlham Əliyev", "PER"), ("Bakı Dövlət Universitetində", "ORG")))
    r = post(c, TEXT)
    assert r.status_code == 200
    d = r.json()
    assert d["valid_json"] and not d["truncated"] and d["grounding"] == 1.0
    assert d["unaligned"] == [] and d["model"] == "fake-model" and d["backend"] == "fake"
    assert d["latency_ms"] == 12.5 and d["total_ms"] >= 0
    per, org = d["entities"]
    assert (per["type"], per["start"], per["end"]) == ("PER", 0, 12)
    assert (org["type"], org["start"]) == ("ORG", 13)
    assert org["end"] == 13 + len("Bakı Dövlət Universitetində")
    for e in d["entities"]:
        assert TEXT[e["start"] : e["end"]] == e["text"]


def test_suffix_entity_uses_original_surface():
    text = "Bakıda yağış yağır."
    d = post(client(content=ents(("Bakı", "LOC"))), text).json()
    (e,) = d["entities"]
    assert (e["text"], e["start"], e["end"]) == ("Bakıda", 0, 6)


def test_punctuation_tokens():
    text = "Bakı, Gəncə ."
    d = post(client(content=ents(("Bakı", "LOC"), ("Gəncə", "LOC"))), text).json()
    assert [(e["text"], e["start"], e["end"]) for e in d["entities"]] == [("Bakı", 0, 4), ("Gəncə", 6, 11)]


def test_unaligned_and_grounding():
    d = post(client(content=ents(("Bakı", "LOC"), ("Paris", "LOC"))), "Bakı gözəldir.").json()
    assert [e["text"] for e in d["entities"]] == ["Bakı"]
    assert d["unaligned"] == [{"text": "Paris", "type": "LOC"}]
    assert d["grounding"] == 0.5


def test_no_entities_grounding_none():
    d = post(client(content=ents()), "Salam dünya").json()
    assert d["entities"] == [] and d["grounding"] is None and d["valid_json"]


def test_invalid_json_is_200():
    r = post(client(content="not json {"), TEXT)
    assert r.status_code == 200
    d = r.json()
    assert d["valid_json"] is False and d["entities"] == [] and d["unaligned"] == []


def test_truncated_flag():
    assert post(client(content=ents(), done_reason="length"), TEXT).json()["truncated"] is True


@pytest.mark.parametrize("text", ["", "   \n\t ", "a" * 2001])
def test_invalid_input_422(text):
    assert post(client(content=ents()), text).status_code == 422


def test_missing_text_422():
    assert client(content=ents()).post("/extract", json={}).status_code == 422


def test_timeout_504():
    r = post(client(exc=BackendTimeout("http://secret:1")), TEXT)
    assert r.status_code == 504 and "secret" not in r.text


def test_backend_error_502_no_leak():
    r = post(client(exc=BackendError("failed http://10.0.0.5:11434/api/chat")), TEXT)
    assert r.status_code == 502
    assert "10.0.0.5" not in r.text and "11434" not in r.text and "detail" in r.json()


def test_health():
    r = client().get("/health")
    assert r.status_code == 200 and r.json() == {
        "status": "ok", "backend": "fake", "model": "fake-model", "prompt": "v1", "shots": None, "k": 0, "lowercase_filter": True,
    }
    r = client(healthy=False).get("/health")
    assert r.status_code == 503 and r.json()["status"] == "unavailable"


def test_health_never_raises():
    class Boom(FakeBackend):
        def health(self):
            raise RuntimeError("x")

    assert TestClient(create_app(Boom())).get("/health").status_code == 503


def test_index_served():
    r = client().get("/")
    assert r.status_code == 200 and "Extract" in r.text


def test_request_id_header():
    r = client(content=ents()).get("/health")
    assert len(r.headers["X-Request-ID"]) == 32
    r2 = post(client(content=ents()), TEXT)
    assert r2.headers["X-Request-ID"] == r2.json()["request_id"]


def test_log_has_no_input_text(caplog):
    secret = "Məxfi Mətn Əhməd"
    with caplog.at_level(logging.INFO, logger="azner.api"):
        post(client(content=ents(("Əhməd", "PER"))), secret)
    recs = [json.loads(r.getMessage()) for r in caplog.records if r.name == "azner.api"]
    (rec,) = [r for r in recs if r["path"] == "/extract"]
    assert rec["status"] == 200 and rec["n_tokens"] == 3 and rec["n_entities"] == 1 and rec["valid_json"] is True
    assert {"request_id", "method", "total_ms", "backend", "model"} <= rec.keys()
    assert "Məxfi" not in caplog.text and "Əhməd" not in caplog.text


# ---- tokenizer ----
def test_tokenizer_hyphen_and_punct():
    toks = tokenize_with_offsets("Heriot-Vatt Universiteti, (Bakı).")
    assert [t for t, _, _ in toks] == ["Heriot-Vatt", "Universiteti", ",", "(", "Bakı", ")", "."]


def test_tokenizer_offsets_slice_back():
    text = "  İlham Əliyev's  Bakı—Gəncə ."
    for tok, s, e in tokenize_with_offsets(text):
        assert text[s:e] == tok
    assert tokenize_with_offsets("") == []


# ---- env factory ----
def test_make_backend_defaults(monkeypatch):
    for k in ("BACKEND", "MODEL", "BASE_URL", "API_KEY", "REQUEST_TIMEOUT"):
        monkeypatch.delenv(k, raising=False)
    b = make_backend_from_env()
    assert isinstance(b, OllamaBackend) and b.model == "qwen2.5-3b-q4"
    assert b.base_url == "http://127.0.0.1:11434" and b.timeout == 60.0
    monkeypatch.setenv("BACKEND", "openai")
    b = make_backend_from_env()
    assert isinstance(b, OpenAICompatBackend) and b.base_url == "http://127.0.0.1:8000" and b.api_key is None
    monkeypatch.setenv("API_KEY", "k")
    monkeypatch.setenv("REQUEST_TIMEOUT", "5")
    b = make_backend_from_env()
    assert b.api_key == "k" and b.timeout == 5.0


def test_make_backend_unknown(monkeypatch):
    monkeypatch.setenv("BACKEND", "nope")
    with pytest.raises(ValueError):
        make_backend_from_env()


# ---- backends over MockTransport ----
MSGS = [{"role": "user", "content": "x"}]
SCHEMA = {"type": "object"}


def test_openai_backend_payload_and_parse():
    seen = {}

    def handler(request):
        seen["req"] = request
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"entities": []}'}, "finish_reason": "length"}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 3},
            },
        )

    b = OpenAICompatBackend("http://h:8000/", "m", 5, api_key="sek", transport=httpx.MockTransport(handler))
    res = b.chat(MSGS, SCHEMA)
    req = seen["req"]
    assert str(req.url) == "http://h:8000/v1/chat/completions"
    assert req.headers["authorization"] == "Bearer sek"
    body = json.loads(req.content)
    assert body["model"] == "m" and body["temperature"] == 0 and body["max_tokens"] == 256
    assert body["messages"] == MSGS
    assert body["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "extraction", "schema": SCHEMA, "strict": True},
    }
    assert (res.content, res.done_reason, res.prompt_tokens, res.completion_tokens) == ('{"entities": []}', "length", 7, 3)


def test_openai_backend_no_auth_and_errors():
    seen = {}

    def ok(request):
        seen["h"] = request.headers
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}]})

    OpenAICompatBackend("http://h", "m", 5, transport=httpx.MockTransport(ok)).chat(MSGS, SCHEMA)
    assert "authorization" not in seen["h"]

    def timeout(request):
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(BackendTimeout):
        OpenAICompatBackend("http://h", "m", 5, transport=httpx.MockTransport(timeout)).chat(MSGS, SCHEMA)
    with pytest.raises(BackendError) as ei:
        OpenAICompatBackend("http://h", "m", 5, transport=httpx.MockTransport(lambda r: httpx.Response(500))).chat(MSGS, SCHEMA)
    assert not isinstance(ei.value, BackendTimeout) and "http://h" not in str(ei.value)


def test_openai_health():
    ok = httpx.MockTransport(lambda r: httpx.Response(200 if r.url.path == "/v1/models" else 404))
    assert OpenAICompatBackend("http://h", "m", transport=ok).health() is True
    bad = httpx.MockTransport(lambda r: httpx.Response(503))
    assert OpenAICompatBackend("http://h", "m", transport=bad).health() is False

    def boom(r):
        raise httpx.ConnectError("no", request=r)

    assert OpenAICompatBackend("http://h", "m", transport=httpx.MockTransport(boom)).health() is False


_REAL_CLIENT = httpx.Client


def _patch_runtime_client(monkeypatch, handler):
    real = _REAL_CLIENT

    def factory(*a, **kw):
        kw["transport"] = httpx.MockTransport(handler)
        return real(*a, **kw)

    monkeypatch.setattr("src.runtime.httpx.Client", factory)
    monkeypatch.setattr("src.runtime.get_gpu_vram_mb", lambda: -1)


def test_ollama_backend_payload_and_parse(monkeypatch):
    seen = {}

    def handler(request):
        seen["req"] = request
        return httpx.Response(
            200,
            json={
                "message": {"content": '{"entities": []}'},
                "done_reason": "length",
                "prompt_eval_count": 9,
                "eval_count": 4,
            },
        )

    _patch_runtime_client(monkeypatch, handler)
    res = OllamaBackend("http://h:11434/", "qwen", 5).chat(MSGS, SCHEMA)
    assert str(seen["req"].url) == "http://h:11434/api/chat"
    body = json.loads(seen["req"].content)
    assert body["model"] == "qwen" and body["stream"] is False and body["format"] == SCHEMA
    assert body["options"] == {"num_ctx": 4096, "temperature": 0.0, "num_predict": 256}
    assert (res.content, res.done_reason, res.prompt_tokens, res.completion_tokens) == ('{"entities": []}', "length", 9, 4)


def test_ollama_backend_error_mapping(monkeypatch):
    def timeout(request):
        raise httpx.ReadTimeout("slow", request=request)

    _patch_runtime_client(monkeypatch, timeout)
    with pytest.raises(BackendTimeout):
        OllamaBackend("http://h", "m", 5).chat(MSGS, SCHEMA)
    _patch_runtime_client(monkeypatch, lambda r: httpx.Response(500))
    with pytest.raises(BackendError) as ei:
        OllamaBackend("http://h", "m", 5).chat(MSGS, SCHEMA)
    assert not isinstance(ei.value, BackendTimeout)


def test_ollama_health():
    ok = httpx.MockTransport(lambda r: httpx.Response(200 if r.url.path == "/api/tags" else 404))
    assert OllamaBackend("http://h", "m", transport=ok).health() is True
    assert OllamaBackend("http://h", "m", transport=httpx.MockTransport(lambda r: httpx.Response(500))).health() is False


def test_configure_logging_emits_json_lines_to_stderr(capsys):
    import logging

    from src.api.app import configure_logging

    lg = logging.getLogger("azner.api")
    for h in list(lg.handlers):
        lg.removeHandler(h)
    configure_logging()
    lg.info('{"request_id": "abc", "status": 200}')
    err = capsys.readouterr().err
    assert '{"request_id": "abc", "status": 200}' in err
    configure_logging()  # idempotent: no duplicate handlers
    assert len(lg.handlers) == 1


# ---- prompt v2 + kNN ----
def _write_train(path, n=10):
    rows = []
    for i in range(n):
        rows.append({"tokens": ["Əli", f"X{i}", "Bakıda", "yaşayır", "."], "tags": ["B-PER", "O", "B-LOC", "O", "O"]})
    rows.append({"tokens": ["Heç", "nə", "yoxdur", "."], "tags": ["O"] * 4})
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


class CapturingBackend(FakeBackend):
    def chat(self, messages, json_schema):
        self.messages = messages
        return super().chat(messages, json_schema)


def test_v2_knn_messages_and_response(monkeypatch, tmp_path):
    from src.prompting import SYSTEM_PROMPT_V2

    f = tmp_path / "train.jsonl"
    _write_train(f)
    monkeypatch.setenv("PROMPT", "v2")
    monkeypatch.setenv("SHOTS", "knn")
    monkeypatch.setenv("K", "4")
    monkeypatch.setenv("TRAIN_DATA", str(f))
    fb = CapturingBackend(content=ents(("Əli", "PER")))
    with TestClient(create_app(fb)) as c:
        d = post(c, "Əli Bakıda işləyir.").json()
        assert c.get("/health").json()["k"] == 4
    assert fb.messages[0] == {"role": "system", "content": SYSTEM_PROMPT_V2}
    assert len(fb.messages) == 1 + 2 * 4 + 1
    assert fb.messages[-1]["content"] == "Əli Bakıda işləyir ."
    assert d["prompt"] == "v2" and d["k"] == 4 and 1 <= len(d["examples"]) <= 3
    ex = d["examples"][0]
    assert ex["text"].startswith("Əli X") and {"text": "Əli", "type": "PER"} in ex["entities"]


def test_v1_path_response(monkeypatch):
    fb = CapturingBackend(content=ents())
    d = post(TestClient(create_app(fb)), TEXT).json()
    assert d["prompt"] == "v1" and d["k"] == 0 and d["examples"] == []
    assert len(fb.messages) == 6  # system + 2 shots + query


def test_v2_missing_train_fails_fast(monkeypatch, tmp_path):
    monkeypatch.setenv("PROMPT", "v2")
    monkeypatch.setenv("TRAIN_DATA", str(tmp_path / "nope.jsonl"))
    with pytest.raises(RuntimeError, match="train cache"):
        with TestClient(create_app(FakeBackend())):
            pass


def test_num_ctx_env_reaches_ollama_chat(monkeypatch):
    seen = {}

    def fake(**kw):
        seen.update(kw)
        from src.runtime import InferenceStats

        return InferenceStats("{}", 1, 1, 0.0, 0.0, 0.0, 0.0, 0, done_reason="stop")

    monkeypatch.setenv("NUM_CTX", "3000")
    monkeypatch.setattr("src.api.backends.ollama_chat", fake)
    OllamaBackend("http://h", "m").chat(MSGS, SCHEMA)
    assert seen["num_ctx"] == 3000


# ---- prompt v3 + knn_mixed + lowercase filter ----
def _write_neg_pool(path, n=6):
    rows = [
        {"tokens": ["Bu", "gün", "hava", f"yaxşıdır{i}", "."], "tags": ["O"] * 5, "source": "wiki", "id": f"pool-{i}"}
        for i in range(n)
    ]
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def _v3_env(monkeypatch, tmp_path, **extra):
    train, pool = tmp_path / "train.jsonl", tmp_path / "pool.jsonl"
    _write_train(train)
    _write_neg_pool(pool)
    monkeypatch.setenv("PROMPT", "v3")
    monkeypatch.setenv("SHOTS", "knn_mixed")
    monkeypatch.setenv("K", "4")
    monkeypatch.setenv("TRAIN_DATA", str(train))
    monkeypatch.setenv("NEG_POOL", str(pool))
    for k, v in extra.items():
        monkeypatch.setenv(k, v)


def test_defaults_are_v3_knn_mixed_with_lowercase_filter(monkeypatch, tmp_path):
    from src.api.app import PromptConfig

    _v3_env(monkeypatch, tmp_path)
    for name in ("PROMPT", "SHOTS", "K", "LOWERCASE_FILTER"):
        monkeypatch.delenv(name, raising=False)
    cfg = PromptConfig()
    assert (cfg.prompt, cfg.shots, cfg.k, cfg.lowercase_filter) == ("v3", "knn_mixed", 16, True)
    assert cfg.needs_negatives and cfg.retriever.negatives


def test_v3_knn_mixed_messages_health_and_response(monkeypatch, tmp_path):
    from src.prompting import SYSTEM_PROMPT_V3

    _v3_env(monkeypatch, tmp_path)
    fb = CapturingBackend(content=ents())
    with TestClient(create_app(fb)) as c:
        d = post(c, "Bu gün hava yaxşıdır.").json()
        h = c.get("/health").json()
    assert h == {"status": "ok", "backend": "fake", "model": "fake-model", "prompt": "v3", "shots": "knn_mixed", "k": 4,
                 "lowercase_filter": True}
    assert fb.messages[0] == {"role": "system", "content": SYSTEM_PROMPT_V3}
    assert len(fb.messages) == 1 + 2 * 4 + 1 and fb.messages[-1]["content"] == "Bu gün hava yaxşıdır ."
    # the entity-free query retrieves entity-free shots (assistant turns are {"entities": []})
    assistant = [m["content"] for m in fb.messages if m["role"] == "assistant"]
    assert assistant.count('{"entities": []}') >= 3
    assert d["prompt"] == "v3" and d["k"] == 4 and d["entities"] == [] and d["filtered"] == []
    assert d["examples"][0]["entities"] == [] and d["examples"][0]["text"].startswith("Bu gün hava")


def test_v3_missing_negative_pool_fails_fast(monkeypatch, tmp_path):
    _v3_env(monkeypatch, tmp_path, NEG_POOL=str(tmp_path / "nope.jsonl"))
    with pytest.raises(RuntimeError, match="entity-free pool"):
        with TestClient(create_app(FakeBackend())):
            pass
    # the pool is not needed for modes that do not use it
    monkeypatch.setenv("SHOTS", "knn")
    with TestClient(create_app(FakeBackend(content=ents()))) as c:
        assert c.get("/health").json()["shots"] == "knn"


def test_v3_excludes_evaluated_negatives_from_shots(monkeypatch, tmp_path):
    _v3_env(monkeypatch, tmp_path)
    held = {"tokens": ["Bu", "gün", "hava", "yaxşıdır0", "."], "tags": ["O"] * 5, "source": "wiki", "id": "val-0"}
    (tmp_path / "az_negatives_validation.jsonl").write_text(json.dumps(held, ensure_ascii=False) + "\n", encoding="utf-8")
    from src.api.app import PromptConfig

    cfg = PromptConfig()
    texts = [" ".join(t) for t, _ in cfg.retriever.negatives]
    assert "Bu gün hava yaxşıdır0 ." not in texts and len(texts) == 5


LC_TEXT = "Əli bakı şəhərində işləyir."


def _lc_content():
    return ents(("Əli", "PER"), ("bakı şəhərində", "LOC"), ("işləyir", "ORG"))


def test_lowercase_filter_drops_and_reports_spans(monkeypatch, tmp_path):
    _v3_env(monkeypatch, tmp_path)
    with TestClient(create_app(FakeBackend(content=_lc_content()))) as c:
        d = post(c, LC_TEXT).json()
    assert [(e["text"], e["type"]) for e in d["entities"]] == [("Əli", "PER")]
    assert d["filtered"] == [
        {"text": "bakı şəhərində", "type": "LOC", "reason": "lowercase"},
        {"text": "işləyir", "type": "ORG", "reason": "lowercase"},
    ]
    e = d["entities"][0]
    assert LC_TEXT[e["start"] : e["end"]] == "Əli"
    assert d["valid_json"] is True and d["unaligned"] == []


def test_lowercase_filter_disabled_by_env(monkeypatch, tmp_path):
    _v3_env(monkeypatch, tmp_path, LOWERCASE_FILTER="0")
    with TestClient(create_app(FakeBackend(content=_lc_content()))) as c:
        d = post(c, LC_TEXT).json()
        assert c.get("/health").json()["lowercase_filter"] is False
    assert [e["text"] for e in d["entities"]] == ["Əli", "bakı şəhərində", "işləyir"]
    assert d["filtered"] == []


def test_lowercase_filter_keeps_capitalised_and_applies_to_v1(monkeypatch):
    # PROMPT=v1 (autouse): the filter is a post-processing step independent of the prompt
    d = post(client(content=ents(("İlham Əliyev", "PER"), ("çıxış", "ORG"))), TEXT).json()
    assert [e["text"] for e in d["entities"]] == ["İlham Əliyev"]
    assert d["filtered"] == [{"text": "çıxış", "type": "ORG", "reason": "lowercase"}]
    assert post(client(content=ents(("çıxış", "ORG"))), TEXT).json()["entities"] == []


def test_invalid_lowercase_filter_value_is_rejected(monkeypatch):
    monkeypatch.setenv("LOWERCASE_FILTER", "maybe")
    from src.api.app import PromptConfig

    with pytest.raises(ValueError, match="LOWERCASE_FILTER"):
        PromptConfig()
