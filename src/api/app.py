"""FastAPI demo app.

Prompt configuration (environment variables):
  PROMPT      v3 (default) | v2 | v1. v3 = convention-aware system prompt that treats entity-free sentences as
              normal; v2 = the same conventions but "nearly every sentence has an entity"; v1 = old 2-shot prompt.
  SHOTS       knn_mixed (default) | knn | static | knn_plus_neg. knn retrieves the K most similar TRAIN sentences
              per request (TF-IDF); knn_mixed retrieves over TRAIN plus an entity-free pool, so entity-free inputs
              get entity-free shots; static uses K fixed stratified shots. Only used with PROMPT=v2/v3.
  K           number of few-shot examples (default 16; docker-compose sets 8). Reported as 0 for PROMPT=v1.
  TRAIN_DATA  JSONL train cache (default data/wikiann_az_train.jsonl, relative to the repo root / WORKDIR).
              Required for PROMPT=v2/v3; startup fails fast if missing. If data/wikiann_az_validation.jsonl and
              data/wikiann_az_test.jsonl exist (next to TRAIN_DATA), their texts are excluded from the shot pool.
  NEG_POOL    JSONL pool of entity-free sentences (default data/az_negatives_pool.jsonl). Required (fail fast) for
              SHOTS=knn_mixed / knn_plus_neg; az_negatives_{validation,test}.jsonl next to it are excluded from it.
  LOWERCASE_FILTER  1 (default) | 0. Drops predicted entities whose first token starts lowercase (src.postprocess);
              they are returned in the response as `filtered` instead of `entities`.
  NUM_CTX     Ollama context window (default 4096; read by OllamaBackend).
Backend selection env vars are documented in src/api/backends.py (BACKEND, MODEL, BASE_URL, ...).
"""

import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from src.api.backends import BackendError, BackendTimeout, ChatBackend, make_backend_from_env
from src.api.tokenize import tokenize_with_offsets
from src.data import load_wikiann_az
from src.extract import build_messages, parse_and_align
from src.metrics import extract_spans
from src.negatives import as_sentences, load_negatives
from src.postprocess import drop_lowercase_spans
from src.prompting import (
    NEG_SHOT_MODES,
    SHOT_MODES,
    ShotRetriever,
    bio_to_entities,
    build_messages_v2,
    build_messages_v3,
    sentence_text,
)
from src.schema import EXTRACTION_JSON_SCHEMA, ExtractionResult, entities_to_bio_with_stats

logger = logging.getLogger("azner.api")
STATIC_DIR = Path(__file__).parent / "static"
REPO_ROOT = Path(__file__).resolve().parents[2]
N_EXAMPLES = 3


_TRUE = ("1", "true", "yes", "on")
_FALSE = ("0", "false", "no", "off")


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    v = raw.strip().lower()
    if v in _TRUE:
        return True
    if v in _FALSE:
        return False
    raise ValueError(f"invalid {name}: {raw!r} (expected 1 or 0)")


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


class PromptConfig:
    def __init__(self) -> None:
        self.prompt = os.environ.get("PROMPT", "v3").strip().lower()
        self.shots = os.environ.get("SHOTS", "knn_mixed").strip().lower()
        if self.prompt not in ("v1", "v2", "v3"):
            raise ValueError(f"unknown PROMPT: {self.prompt!r} (expected 'v1', 'v2' or 'v3')")
        if self.shots not in SHOT_MODES:
            raise ValueError(f"unknown SHOTS: {self.shots!r} (expected one of {', '.join(SHOT_MODES)})")
        self.uses_shots = self.prompt != "v1"
        self.k = int(os.environ.get("K", "16")) if self.uses_shots else 0
        self.lowercase_filter = _env_flag("LOWERCASE_FILTER", True)
        self.train_path = _resolve(Path(os.environ.get("TRAIN_DATA", "data/wikiann_az_train.jsonl")))
        self.neg_pool_path = _resolve(Path(os.environ.get("NEG_POOL", "data/az_negatives_pool.jsonl")))
        self.retriever: ShotRetriever | None = None
        if self.uses_shots:
            self.retriever = self._build_retriever()

    @property
    def needs_negatives(self) -> bool:
        return self.uses_shots and self.shots in NEG_SHOT_MODES

    def _load_negative_pool(self, excl: list[str]) -> list:
        if not self.neg_pool_path.is_file():
            raise RuntimeError(
                f"SHOTS={self.shots} needs the entity-free pool at {self.neg_pool_path}; build it with "
                "`python -m scripts.build_negatives` or set NEG_POOL"
            )
        for split in ("validation", "test"):  # never offer an evaluated entity-free sentence as a shot
            p = self.neg_pool_path.parent / f"az_negatives_{split}.jsonl"
            if p.is_file():
                excl += [sentence_text(r["tokens"]) for r in load_negatives(p)]
        return as_sentences(load_negatives(self.neg_pool_path))

    def _build_retriever(self) -> ShotRetriever:
        if not self.train_path.is_file():
            raise RuntimeError(
                f"PROMPT={self.prompt} needs the train cache at {self.train_path}; create it with "
                "`python -m src.data --split train` or set TRAIN_DATA"
            )
        train = load_wikiann_az("train", self.train_path)
        excl: list[str] = []
        for split in ("validation", "test"):
            p = self.train_path.parent / f"wikiann_az_{split}.jsonl"
            if p.is_file():
                excl += [sentence_text(t) for t, _ in load_wikiann_az(split, p)]
        negatives = self._load_negative_pool(excl) if self.needs_negatives else None
        r = ShotRetriever(train, exclude_texts=excl, negatives=negatives)
        if self.k > 0 and len(r) and self.shots != "static":
            r.shots_for(self.shots, ["Bakı"], 1)  # build the TF-IDF index eagerly
        return r

    def shots_for(self, tokens: list[str]):
        if self.shots == "static":
            return self.retriever.static(self.k)
        return self.retriever.shots_for(self.shots, tokens, self.k)

    def messages(self, tokens: list[str]) -> tuple[list[dict[str, str]], list]:
        if self.prompt == "v1":
            return build_messages(tokens), []
        shots = self.shots_for(tokens)
        builder = build_messages_v3 if self.prompt == "v3" else build_messages_v2
        return builder(tokens, shots), shots


class ExtractRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    text: str = Field(..., min_length=1, max_length=2000)


class EntityOut(BaseModel):
    text: str
    type: str
    start: int
    end: int


class UnalignedOut(BaseModel):
    text: str
    type: str


class FilteredOut(BaseModel):
    text: str
    type: str
    reason: str = "lowercase"


class ExampleOut(BaseModel):
    text: str
    entities: list[UnalignedOut]


class ExtractResponse(BaseModel):
    entities: list[EntityOut]
    filtered: list[FilteredOut]
    unaligned: list[UnalignedOut]
    model: str
    backend: str
    latency_ms: float
    total_ms: float
    valid_json: bool
    truncated: bool
    grounding: float | None
    request_id: str
    prompt: str
    k: int
    examples: list[ExampleOut]


def configure_logging() -> None:
    """Attach a plain-message stderr handler so the JSON access lines reach the container logs."""
    if logger.handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


def _log(**fields) -> None:
    logger.info(json.dumps(fields, ensure_ascii=False))


def create_app(backend: ChatBackend | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if getattr(app.state, "backend", None) is None:
            app.state.backend = make_backend_from_env()
        if getattr(app.state, "prompt_cfg", None) is None:
            app.state.prompt_cfg = await run_in_threadpool(PromptConfig)  # fails fast if train data is missing
        yield

    configure_logging()
    app = FastAPI(title="Azerbaijani NER extractor", lifespan=lifespan)
    app.state.backend = backend
    app.state.prompt_cfg = None

    def _backend(request: Request) -> ChatBackend:
        b = request.app.state.backend
        if b is None:  # app used without lifespan (e.g. TestClient without context manager)
            b = request.app.state.backend = make_backend_from_env()
        return b

    def _cfg(request: Request) -> PromptConfig:
        c = request.app.state.prompt_cfg
        if c is None:  # no lifespan
            c = request.app.state.prompt_cfg = PromptConfig()
        return c

    @app.middleware("http")
    async def access_log(request: Request, call_next):
        rid = uuid.uuid4().hex
        request.state.request_id = rid
        request.state.log_extra = {}
        t0 = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["X-Request-ID"] = rid
            return response
        finally:
            b = request.app.state.backend
            _log(
                request_id=rid,
                method=request.method,
                path=request.url.path,
                status=status,
                total_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                backend=getattr(b, "name", None),
                model=getattr(b, "model", None),
                **request.state.log_extra,
            )

    @app.exception_handler(BackendTimeout)
    async def _timeout(request: Request, exc: BackendTimeout):
        return JSONResponse({"detail": "backend timed out"}, status_code=504)

    @app.exception_handler(BackendError)
    async def _backend_err(request: Request, exc: BackendError):
        return JSONResponse({"detail": "backend unavailable or returned an error"}, status_code=502)

    @app.get("/health")
    async def health(request: Request):
        b = _backend(request)
        try:
            ok = bool(await run_in_threadpool(b.health))
        except Exception:
            ok = False
        cfg = _cfg(request)
        body = {
            "status": "ok" if ok else "unavailable",
            "backend": b.name,
            "model": b.model,
            "prompt": cfg.prompt,
            "shots": cfg.shots if cfg.uses_shots else None,
            "k": cfg.k,
            "lowercase_filter": cfg.lowercase_filter,
        }
        return JSONResponse(body, status_code=200 if ok else 503)

    @app.get("/", include_in_schema=False)
    async def index():
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html")

    @app.post("/extract", response_model=ExtractResponse)
    async def extract(req: ExtractRequest, request: Request):
        t0 = time.perf_counter()
        b = _backend(request)
        text = req.text
        toks = tokenize_with_offsets(text)
        tokens = [t for t, _, _ in toks]
        request.state.log_extra["n_tokens"] = len(tokens)

        cfg = _cfg(request)
        messages, shots = await run_in_threadpool(cfg.messages, tokens)
        result = await run_in_threadpool(b.chat, messages, EXTRACTION_JSON_SCHEMA)
        examples = [
            ExampleOut(
                text=sentence_text(st),
                entities=[UnalignedOut(text=e["text"], type=e["type"]) for e in bio_to_entities(st, tg)],
            )
            for st, tg in reversed(shots)  # knn returns least-to-most similar; show most similar first
        ][:N_EXAMPLES]

        bio, valid, aligned, predicted = parse_and_align(tokens, result.content)
        entities, filtered, unaligned = [], [], []
        if valid:
            if cfg.lowercase_filter:
                kept_bio, _ = drop_lowercase_spans(tokens, bio)
                kept = set(extract_spans(kept_bio))
                for typ, s, e in extract_spans(bio):
                    if (typ, s, e) not in kept:
                        filtered.append(FilteredOut(text=text[toks[s][1] : toks[e - 1][2]], type=typ))
                bio = kept_bio
            for typ, s, e in extract_spans(bio):
                start, end = toks[s][1], toks[e - 1][2]
                entities.append(EntityOut(text=text[start:end], type=typ, start=start, end=end))
            for ent in ExtractionResult.model_validate_json(result.content).entities:
                _, n = entities_to_bio_with_stats(tokens, [ent])
                if n == 0:
                    unaligned.append(UnalignedOut(text=ent.text, type=ent.type))
        grounding = round(aligned / predicted, 4) if predicted else None
        request.state.log_extra.update(n_entities=len(entities), n_filtered=len(filtered), valid_json=valid)
        return ExtractResponse(
            entities=entities,
            filtered=filtered,
            unaligned=unaligned,
            model=b.model,
            backend=b.name,
            latency_ms=result.latency_ms,
            total_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            valid_json=valid,
            truncated=result.done_reason == "length",
            grounding=grounding,
            request_id=request.state.request_id,
            prompt=cfg.prompt,
            k=cfg.k,
            examples=examples,
        )

    return app


app = create_app()
