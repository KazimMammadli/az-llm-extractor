import json
import os
import subprocess
import time
from dataclasses import dataclass

import httpx

from src.config import LLAMACPP_DIR, OLLAMA_URL


@dataclass
class InferenceStats:
    content: str
    prompt_tokens: int
    completion_tokens: int
    prompt_tps: float
    eval_tps: float
    total_ms: float
    load_ms: float
    vram_mb: int
    done_reason: str = ""
    e2e_tps: float = 0.0


def get_gpu_vram_mb() -> int:
    """Return a point-in-time snapshot of max memory.used (MiB) across GPUs (not true peak VRAM)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        return max(int(x.strip()) for x in out.strip().splitlines() if x.strip())
    except Exception:
        return -1


def llamacpp_env() -> dict[str, str]:
    env = os.environ.copy()
    ld = str(LLAMACPP_DIR)
    env["LD_LIBRARY_PATH"] = f"{ld}:{env['LD_LIBRARY_PATH']}" if env.get("LD_LIBRARY_PATH") else ld
    return env


def ollama_chat(
    model: str,
    messages: list[dict[str, str]],
    json_schema: dict | None = None,
    num_ctx: int = 2048,
    temperature: float = 0.0,
    num_predict: int = 256,
    keep_alive: str | int | None = None,
    base_url: str = OLLAMA_URL,
    timeout: float = 120.0,
) -> InferenceStats:
    """Call Ollama /api/chat with optional JSON schema guided decoding."""
    payload: dict = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {
            "num_ctx": num_ctx,
            "temperature": temperature,
            "num_predict": num_predict,
        },
    }
    if json_schema is not None:
        payload["format"] = json_schema
    if keep_alive is not None:
        payload["keep_alive"] = keep_alive

    t0 = time.perf_counter()
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(f"{base_url}/api/chat", json=payload)
        resp.raise_for_status()
        data = resp.json()
    wall_ms = (time.perf_counter() - t0) * 1000.0

    p_cnt = int(data.get("prompt_eval_count", 0))
    p_ns = int(data.get("prompt_eval_duration", 0))
    e_cnt = int(data.get("eval_count", 0))
    e_ns = int(data.get("eval_duration", 0))
    load_ns = int(data.get("load_duration", 0))
    tot_ns = int(data.get("total_duration", 0))

    p_tps = (p_cnt / (p_ns / 1e9)) if p_ns > 0 else 0.0
    e_tps = (e_cnt / (e_ns / 1e9)) if e_ns > 0 else 0.0
    tot_ms = tot_ns / 1e6 if tot_ns > 0 else wall_ms
    e2e = (e_cnt / (tot_ms / 1000.0)) if tot_ms > 0 and e_cnt > 0 else 0.0

    return InferenceStats(
        content=data.get("message", {}).get("content", ""),
        prompt_tokens=p_cnt,
        completion_tokens=e_cnt,
        prompt_tps=round(p_tps, 2),
        eval_tps=round(e_tps, 2),
        total_ms=round(tot_ms, 2),
        load_ms=round(load_ns / 1e6, 2),
        vram_mb=get_gpu_vram_mb(),
        done_reason=str(data.get("done_reason", "")),
        e2e_tps=round(e2e, 2),
    )


def unload_ollama_model(model: str, base_url: str = OLLAMA_URL) -> None:
    """Unload an Ollama model from VRAM/RAM using keep_alive=0."""
    try:
        with httpx.Client(timeout=15.0) as client:
            client.post(f"{base_url}/api/generate", json={"model": model, "keep_alive": 0})
    except Exception:
        pass


def run_llama_bench(
    model_path: str,
    n_prompt: int = 512,
    n_gen: int = 128,
    n_depth: int = 0,
    flash_attn: int = 1,
    n_gpu_layers: int = 99,
    threads: int = 8,
    reps: int = 3,
    bench_bin: str | None = None,
) -> list[dict]:
    """Run llama-bench and return parsed JSON rows."""
    exe = bench_bin or str(LLAMACPP_DIR / "llama-bench")
    cmd = [
        exe,
        "-m",
        model_path,
        "-p",
        str(n_prompt),
        "-n",
        str(n_gen),
        "-d",
        str(n_depth),
        "-fa",
        str(flash_attn),
        "-ngl",
        str(n_gpu_layers),
        "-t",
        str(threads),
        "-r",
        str(reps),
        "-o",
        "json",
    ]
    out = subprocess.check_output(cmd, env=llamacpp_env(), text=True, timeout=300)
    return json.loads(out)


def llamacpp_py_chat(
    llm,
    messages: list[dict[str, str]],
    json_schema: dict | None = None,
    temperature: float = 0.0,
    max_tokens: int = 256,
) -> InferenceStats:
    """Run chat completion on an already-loaded llama_cpp.Llama instance."""
    kwargs: dict = {
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_schema is not None:
        kwargs["response_format"] = {"type": "json_object", "schema": json_schema}

    t0 = time.perf_counter()
    resp = llm.create_chat_completion(**kwargs)
    wall_ms = (time.perf_counter() - t0) * 1000.0

    usage = resp.get("usage", {})
    p_cnt = int(usage.get("prompt_tokens", 0))
    e_cnt = int(usage.get("completion_tokens", 0))
    content = resp["choices"][0]["message"]["content"] or ""
    e2e = (e_cnt / (wall_ms / 1000.0)) if wall_ms > 0 and e_cnt > 0 else 0.0
    finish = str(resp["choices"][0].get("finish_reason", ""))

    return InferenceStats(
        content=content,
        prompt_tokens=p_cnt,
        completion_tokens=e_cnt,
        prompt_tps=0.0,
        eval_tps=0.0,
        total_ms=round(wall_ms, 2),
        load_ms=0.0,
        vram_mb=get_gpu_vram_mb(),
        done_reason=finish,
        e2e_tps=round(e2e, 2),
    )
