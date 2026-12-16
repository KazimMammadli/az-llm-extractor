import argparse
import json
import subprocess
import time
from pathlib import Path

from src.config import LLAMACPP_DIR, REPORTS_DIR
from src.runtime import (
    get_gpu_vram_mb,
    llamacpp_env,
    ollama_chat,
    run_llama_bench,
    unload_ollama_model,
)


def bench_ollama_contexts(
    models: list[str],
    contexts: list[int],
    prompt_text: str | None = None,
) -> list[dict]:
    """Benchmark Ollama models across context window sizes with OOM/error protection."""
    if prompt_text is None:
        prompt_text = (
            "Azərbaycan Respublikası Prezidenti İlham Əliyev Bakı Dövlət Universitetində "
            "keçirilən beynəlxalq konfransda çıxış etdi. Mətni qısa xülasə et."
        )
    rows: list[dict] = []
    for model in models:
        for ctx in contexts:
            try:
                _ = ollama_chat(
                    model=model,
                    messages=[{"role": "user", "content": prompt_text}],
                    num_ctx=ctx,
                    num_predict=64,
                )
                res = ollama_chat(
                    model=model,
                    messages=[{"role": "user", "content": prompt_text}],
                    num_ctx=ctx,
                    num_predict=128,
                )
                rows.append(
                    {
                        "runtime": "ollama",
                        "model": model,
                        "num_ctx": ctx,
                        "prompt_tokens": res.prompt_tokens,
                        "completion_tokens": res.completion_tokens,
                        "prompt_tps": res.prompt_tps,
                        "eval_tps": res.eval_tps,
                        "total_ms": res.total_ms,
                        "vram_mb": res.vram_mb,
                    }
                )
                print(
                    f"[ollama] {model} ctx={ctx}: eval={res.eval_tps} tok/s, "
                    f"prompt={res.prompt_tps} tok/s, lat={res.total_ms}ms, vram={res.vram_mb}MB"
                )
            except Exception as exc:
                rows.append({"runtime": "ollama", "model": model, "num_ctx": ctx, "error": str(exc)})
                print(f"[ollama] {model} ctx={ctx}: ERROR {exc}")
        unload_ollama_model(model)
    return rows


def measure_llamacpp_ctx_vram(
    model_path: str,
    ctx: int,
    ngl: int = 99,
    timeout_s: float = 120.0,
    cli_bin: str | None = None,
) -> dict:
    """Run llama-cli in single-turn mode at a given context length and measure speed & peak VRAM."""
    exe = cli_bin or str(LLAMACPP_DIR / "llama-cli")
    cmd = [
        exe,
        "-m",
        model_path,
        "-c",
        str(ctx),
        "-ngl",
        str(ngl),
        "-n",
        "64",
        "--temp",
        "0",
        "-st",
        "-p",
        "Azərbaycanın paytaxtı Bakı şəhəridir. Qısa davam et:",
    ]
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        env=llamacpp_env(),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    peak_vram = 0
    while proc.poll() is None:
        v = get_gpu_vram_mb()
        if v > peak_vram:
            peak_vram = v
        if time.perf_counter() - t0 > timeout_s:
            proc.kill()
            proc.wait()
            raise TimeoutError(f"llama-cli timed out after {timeout_s}s at ctx={ctx}")
        time.sleep(0.25)
    _, err = proc.communicate(timeout=10)
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if proc.returncode != 0:
        raise RuntimeError(f"llama-cli failed ({proc.returncode}): {err[-500:]}")
    return {
        "model": Path(model_path).name,
        "num_ctx": ctx,
        "ngl": ngl,
        "wall_ms": wall_ms,
        "peak_vram_mb": peak_vram,
    }


def bench_llamacpp_gguf(
    gguf_paths: list[str],
    contexts: list[int],
    bench_bin: str | None = None,
    cli_bin: str | None = None,
) -> dict:
    """Run llama-bench for GGUF files and context-length VRAM checks."""
    bench_rows: list[dict] = []
    ctx_rows: list[dict] = []
    for p in gguf_paths:
        name = Path(p).name
        print(f"[llama-bench] {name} ...")
        try:
            raw = run_llama_bench(p, n_prompt=512, n_gen=128, n_gpu_layers=99, reps=3, bench_bin=bench_bin)
            for r in raw:
                n_p = int(r.get("n_prompt", 0))
                n_g = int(r.get("n_gen", 0))
                phase = "pp" if (n_p > 0 and n_g == 0) else ("tg" if (n_g > 0 and n_p == 0) else "mixed")
                bench_rows.append(
                    {
                        "model": name,
                        "phase": phase,
                        "model_type": r.get("model_type"),
                        "n_prompt": n_p,
                        "n_gen": n_g,
                        "avg_ts": round(float(r.get("avg_ts", 0.0)), 2),
                        "stddev_ts": round(float(r.get("stddev_ts", 0.0)), 2),
                    }
                )
        except Exception as exc:
            bench_rows.append({"model": name, "error": str(exc)})
            print(f"[llama-bench] {name}: ERROR {exc}")

        for ctx in contexts:
            try:
                cr = measure_llamacpp_ctx_vram(p, ctx=ctx, ngl=99, cli_bin=cli_bin)
                ctx_rows.append(cr)
                print(
                    f"[llama-cli] {name} ctx={ctx}: wall={cr['wall_ms']}ms, "
                    f"peak_vram={cr['peak_vram_mb']}MB"
                )
            except Exception as exc:
                ctx_rows.append({"model": name, "num_ctx": ctx, "error": str(exc)})
                print(f"[llama-cli] {name} ctx={ctx}: ERROR {exc}")
    return {"llama_bench": bench_rows, "context_vram": ctx_rows}


def bench_llamacpp_py_gguf(gguf_paths: list[str], contexts: list[int], n_gpu_layers: int = -1) -> list[dict]:
    """Benchmark GGUF models using llama-cpp-python (CUDA) across context lengths."""
    import gc
    from llama_cpp import Llama
    from src.runtime import llamacpp_py_chat

    prompt_text = (
        "Azərbaycan Respublikası Prezidenti İlham Əliyev Bakı Dövlət Universitetində "
        "keçirilən beynəlxalq konfransda çıxış etdi. Mətni qısa xülasə et."
    )
    rows: list[dict] = []
    for p in gguf_paths:
        name = Path(p).name
        for ctx in contexts:
            llm = None
            try:
                t_load = time.perf_counter()
                llm = Llama(model_path=p, n_ctx=ctx, n_gpu_layers=n_gpu_layers, verbose=False)
                load_ms = round((time.perf_counter() - t_load) * 1000.0, 2)
                _ = llamacpp_py_chat(llm, [{"role": "user", "content": prompt_text}], max_tokens=32)
                res = llamacpp_py_chat(llm, [{"role": "user", "content": prompt_text}], max_tokens=128)
                rows.append(
                    {
                        "runtime": "llama-cpp-python",
                        "model": name,
                        "num_ctx": ctx,
                        "n_gpu_layers": n_gpu_layers,
                        "load_ms": load_ms,
                        "completion_tokens": res.completion_tokens,
                        "e2e_tps": res.e2e_tps,
                        "total_ms": res.total_ms,
                        "vram_snapshot_mb": res.vram_mb,
                    }
                )
                print(
                    f"[llama-cpp-py] {name} ctx={ctx}: e2e={res.e2e_tps} tok/s, "
                    f"lat={res.total_ms}ms, vram={res.vram_mb}MB"
                )
            except Exception as exc:
                rows.append({"runtime": "llama-cpp-python", "model": name, "num_ctx": ctx, "error": str(exc)})
                print(f"[llama-cpp-py] {name} ctx={ctx}: ERROR {exc}")
            finally:
                if llm is not None:
                    del llm
                    gc.collect()
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark local Ollama & llama.cpp models")
    ap.add_argument("--ollama-models", nargs="*", default=[])
    ap.add_argument("--gguf", nargs="*", default=[])
    ap.add_argument("--llamacpp-py", action="store_true", help="Benchmark GGUF via llama-cpp-python CUDA")
    ap.add_argument("--contexts", nargs="*", type=int, default=[1024, 2048, 4096, 8192])
    ap.add_argument("--out", default=str(REPORTS_DIR / "ollama_context_bench.json"))
    args = ap.parse_args()

    results: dict = {"ollama": [], "llamacpp": {}, "llamacpp_py": []}
    if args.ollama_models:
        results["ollama"] = bench_ollama_contexts(args.ollama_models, args.contexts)
    if args.gguf and args.llamacpp_py:
        results["llamacpp_py"] = bench_llamacpp_py_gguf(args.gguf, args.contexts)
    elif args.gguf:
        results["llamacpp"] = bench_llamacpp_gguf(args.gguf, args.contexts)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved benchmark report to {out_path}")


if __name__ == "__main__":
    main()
