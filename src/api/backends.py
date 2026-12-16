import os
import time
from dataclasses import dataclass
from typing import Protocol

import httpx

from src.runtime import ollama_chat


@dataclass
class BackendResult:
    content: str
    done_reason: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int


class BackendError(Exception):
    """Backend failed (connection, HTTP error, malformed response)."""


class BackendTimeout(BackendError):
    """Backend did not answer within the configured timeout."""


class ChatBackend(Protocol):
    name: str
    model: str

    def chat(self, messages: list[dict[str, str]], json_schema: dict) -> BackendResult: ...

    def health(self) -> bool: ...


class OllamaBackend:
    name = "ollama"

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout: float = 60.0,
        transport: httpx.BaseTransport | None = None,
        num_ctx: int | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.num_ctx = num_ctx if num_ctx is not None else int(os.environ.get("NUM_CTX", "4096"))
        self.timeout = timeout
        self._transport = transport

    def chat(self, messages: list[dict[str, str]], json_schema: dict) -> BackendResult:
        t0 = time.perf_counter()
        try:
            stats = ollama_chat(
                model=self.model,
                messages=messages,
                json_schema=json_schema,
                num_ctx=self.num_ctx,
                temperature=0.0,
                num_predict=256,
                base_url=self.base_url,
                timeout=self.timeout,
            )
        except httpx.TimeoutException as exc:
            raise BackendTimeout("backend timed out") from exc
        except Exception as exc:
            raise BackendError("backend request failed") from exc
        return BackendResult(
            content=stats.content,
            done_reason=stats.done_reason,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            prompt_tokens=stats.prompt_tokens,
            completion_tokens=stats.completion_tokens,
        )

    def health(self) -> bool:
        try:
            with httpx.Client(timeout=min(self.timeout, 5.0), transport=self._transport) as c:
                return c.get(f"{self.base_url}/api/tags").status_code == 200
        except Exception:
            return False


class OpenAICompatBackend:
    name = "openai"

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout: float = 60.0,
        api_key: str | None = None,
        transport: httpx.BaseTransport | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.api_key = api_key
        self._transport = transport

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def chat(self, messages: list[dict[str, str]], json_schema: dict) -> BackendResult:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": 256,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "extraction", "schema": json_schema, "strict": True},
            },
        }
        t0 = time.perf_counter()
        try:
            with httpx.Client(timeout=self.timeout, transport=self._transport) as c:
                resp = c.post(f"{self.base_url}/v1/chat/completions", json=payload, headers=self._headers())
                resp.raise_for_status()
                data = resp.json()
            choice = data["choices"][0]
            content = choice["message"]["content"] or ""
            finish = str(choice.get("finish_reason") or "")
            usage = data.get("usage") or {}
            p_tok = int(usage.get("prompt_tokens", 0))
            c_tok = int(usage.get("completion_tokens", 0))
        except httpx.TimeoutException as exc:
            raise BackendTimeout("backend timed out") from exc
        except Exception as exc:
            raise BackendError("backend request failed") from exc
        return BackendResult(
            content=content,
            done_reason=finish,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
        )

    def health(self) -> bool:
        try:
            with httpx.Client(timeout=min(self.timeout, 5.0), transport=self._transport) as c:
                return c.get(f"{self.base_url}/v1/models", headers=self._headers()).status_code == 200
        except Exception:
            return False


def make_backend_from_env() -> ChatBackend:
    kind = os.environ.get("BACKEND", "ollama").strip().lower()
    model = os.environ.get("MODEL", "qwen2.5-3b-q4")
    timeout = float(os.environ.get("REQUEST_TIMEOUT", "60"))
    if kind == "ollama":
        return OllamaBackend(os.environ.get("BASE_URL", "http://127.0.0.1:11434"), model, timeout)
    if kind == "openai":
        return OpenAICompatBackend(
            os.environ.get("BASE_URL", "http://127.0.0.1:8000"),
            model,
            timeout,
            api_key=os.environ.get("API_KEY") or None,
        )
    raise ValueError(f"unknown BACKEND: {kind!r} (expected 'ollama' or 'openai')")
