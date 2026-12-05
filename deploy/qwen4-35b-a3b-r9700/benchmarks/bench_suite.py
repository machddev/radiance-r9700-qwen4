#!/usr/bin/env python3
"""OpenAI-compatible LLM inference benchmark suite (zero prefix-cache reuse).

Measures:
  1. Context-length scaling (0.6K -> 124K tokens): SSE Prefill tok/s, TTFT, Post-TTFT Decode tok/s
  2. Real-world domain decode (Code, Math & Logic, Technical Prose, Structured JSON, Long-Context 4K)
  3. Multi-session concurrency scaling (C = 1, 2, 4, 8, 16, 32, 64, 128)
"""
import argparse
import concurrent.futures
import json
import math
import statistics
import time
import urllib.request

BASE_PARAGRAPHS = [
    "Modern GPU architectures execute thousands of lightweight threads grouped into wavefronts across compute units equipped with high-bandwidth matrix engines and low-latency scratchpad memory. Careful tiling keeps intermediate operands resident in registers while overlapping global loads with arithmetic instructions.",
    "Sparse Mixture-of-Experts transformers decouple total parameter capacity from per-token compute by routing each hidden state through a lightweight gating network to a small subset of specialized feed-forward experts. Tensor parallelism shards expert projections across multiple accelerators linked over PCIe.",
    "Hybrid attention architectures combine linear-time recurrent state-space layers with periodic sparse full-attention blocks, enabling constant-memory sequence modeling across very long contexts while preserving exact token-level recall for distant needles in the prompt.",
    "Lossless speculative decoding accelerates autoregressive generation without altering the output probability distribution by verifying multiple candidate tokens drafted in parallel against the target model in a single batched forward pass, accepting the longest exact-matching prefix.",
    "Bit-exact inference requires deterministic reduction ordering, full-precision accumulation of recurrent states, and zero-ULP lossless weight encoding so greedy and sampled log-probabilities remain strictly identical to the unoptimized reference across every token.",
]


def build_prompt_of_tokens(target_tokens: int, tag: str) -> str:
    nonce = f"[RUN {tag} {time.time_ns()}] "
    words_needed = max(20, int(target_tokens / 1.32))
    out = [nonce]
    w = len(nonce.split())
    idx = 0
    while w < words_needed:
        seg = f"(Sec {idx}) " + BASE_PARAGRAPHS[idx % len(BASE_PARAGRAPHS)]
        out.append(seg)
        w += len(seg.split())
        idx += 1
    out.append("\n\nSummarize the key architectural principles discussed above in a clear, structured technical breakdown.")
    return " ".join(out)


def stream_request(url: str, model: str, prompt: str, max_tokens: int, timeout: int = 1200) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    t_first = None
    chunks = 0
    usage = {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                ev = json.loads(body)
            except Exception:
                continue
            if ev.get("usage"):
                usage = ev["usage"]
            choices = ev.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks += 1
    t_end = time.perf_counter()
    if t_first is None:
        t_first = t_end
    pt = int(usage.get("prompt_tokens", 0))
    ct = int(usage.get("completion_tokens", chunks))
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    ttft = max(1e-6, t_first - t0)
    gen_time = max(1e-6, t_end - t_first)
    wall = max(1e-6, t_end - t0)
    return {
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "cached_tokens": cached,
        "ttft_s": ttft,
        "gen_s": gen_time,
        "wall_s": wall,
        "prefill_tok_s": pt / ttft if pt > 0 else 0.0,
        "decode_tok_s": max(ct - 1, 1) / gen_time if ct > 1 else (ct / wall),
        "tpot_ms": (gen_time * 1000.0 / max(ct - 1, 1)) if ct > 1 else (wall * 1000.0),
    }


def bench_context_scaling(url: str, model: str, mode: str, lengths: list[int], gen_tokens: int = 192) -> list[dict]:
    results = []
    for L in lengths:
        trials = 2 if L <= 16384 else 1
        runs = []
        for tr in range(trials):
            prompt = build_prompt_of_tokens(L, f"ctx_{mode}_{L}_t{tr}")
            runs.append(stream_request(url, model, prompt, gen_tokens))
        entry = {
            "target_ctx": L,
            "prompt_tokens": int(statistics.median(r["prompt_tokens"] for r in runs)),
            "completion_tokens": int(statistics.median(r["completion_tokens"] for r in runs)),
            "cached_tokens": max(r["cached_tokens"] for r in runs),
            "prefill_tok_s": round(statistics.median(r["prefill_tok_s"] for r in runs), 1),
            "decode_tok_s": round(statistics.median(r["decode_tok_s"] for r in runs), 2),
            "ttft_s": round(statistics.median(r["ttft_s"] for r in runs), 4),
            "tpot_ms": round(statistics.median(r["tpot_ms"] for r in runs), 2),
        }
        print(
            f"  ctx={L:6d} (pt={entry['prompt_tokens']:6d}, cached={entry['cached_tokens']}): "
            f"PP={entry['prefill_tok_s']:8.1f} tok/s (TTFT={entry['ttft_s']:.3f}s) | "
            f"TG={entry['decode_tok_s']:6.1f} tok/s ({entry['tpot_ms']:.2f} ms/tok)",
            flush=True,
        )
        results.append(entry)
    return results


def bench_domains(url: str, model: str, mode: str, gen_tokens: int = 256) -> dict:
    long_doc = build_prompt_of_tokens(4096, f"qa_{mode}")
    domains = {
        "Code (Python)": "Write a complete Python 3 implementation of a thread-safe LRU cache with O(1) get/put using a doubly linked list and dictionary, plus a Dijkstra shortest-path solver with binary heap, full type annotations, and unit tests.",
        "Math & Logic": "Solve step-by-step: (1) Prove sqrt(2) is irrational; (2) Derive the closed-form formula for the sum of cubes 1^3 + 2^3 + ... + n^3 by induction; (3) Find the smallest positive integer x such that x ≡ 2 (mod 3), x ≡ 3 (mod 5), and x ≡ 2 (mod 7).",
        "Technical Prose": "Provide a rigorous systems-engineering explanation of how FlashAttention eliminates HBM materialization of the N×N attention matrix, how online softmax maintains numerical stability, and how tensor-parallel AllReduce overlaps with GEMM epilogues.",
        "Structured JSON": "Output a valid, richly detailed JSON object containing an array of 8 synthetic GPU benchmark records. Each record must include fields: model_name, architecture, vram_gb, tdp_watts, quantization, context_lengths (array of objects with length, pp_tps, tg_tps, ttft_ms), and thermal_telemetry (edge_c, junction_c, mem_c, sclk_mhz, mclk_mhz).",
        "Long-Context 4K": long_doc,
    }
    out = {}
    for name, prompt in domains.items():
        trials = [
            stream_request(url, model, f"[Dom {mode} {name} t{tr} {time.time_ns()}]\n" + prompt, gen_tokens)
            for tr in range(2)
        ]
        out[name] = {
            "prompt_tokens": int(statistics.median(r["prompt_tokens"] for r in trials)),
            "completion_tokens": int(statistics.median(r["completion_tokens"] for r in trials)),
            "decode_tok_s": round(statistics.median(r["decode_tok_s"] for r in trials), 2),
            "ttft_s": round(statistics.median(r["ttft_s"] for r in trials), 4),
            "trials_decode_tok_s": [round(r["decode_tok_s"], 2) for r in trials],
        }
        print(f"  domain={name:16s}: TG={out[name]['decode_tok_s']:6.1f} tok/s (TTFT={out[name]['ttft_s']*1000:.1f} ms)", flush=True)
    return out


def bench_concurrency(url: str, model: str, mode: str, levels: list[int], prompt_tokens: int = 512, gen_tokens: int = 128) -> dict:
    out = {}
    for c in levels:
        prompts = [build_prompt_of_tokens(prompt_tokens, f"conc_{mode}_c{c}_i{i}") for i in range(c)]
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
            recs = [f.result() for f in [ex.submit(stream_request, url, model, p, gen_tokens) for p in prompts]]
        wall = max(1e-6, time.perf_counter() - t0)
        tot_pt = sum(r["prompt_tokens"] for r in recs)
        tot_ct = sum(r["completion_tokens"] for r in recs)
        ttfts = sorted(r["ttft_s"] for r in recs)
        tpots = sorted(r["tpot_ms"] for r in recs)
        p95_idx = min(len(ttfts) - 1, int(math.ceil(0.95 * len(ttfts))) - 1)
        out[f"c{c}"] = {
            "concurrency": c,
            "wall_s": round(wall, 3),
            "total_prompt_tokens": tot_pt,
            "total_gen_tokens": tot_ct,
            "total_cached_tokens": sum(r["cached_tokens"] for r in recs),
            "agg_gen_tok_s": round(tot_ct / wall, 1),
            "agg_total_tok_s": round((tot_pt + tot_ct) / wall, 1),
            "median_user_tok_s": round(statistics.median(r["decode_tok_s"] for r in recs), 1),
            "p50_ttft_s": round(statistics.median(ttfts), 3),
            "p95_ttft_s": round(ttfts[p95_idx], 3),
            "p50_tpot_ms": round(statistics.median(tpots), 2),
            "p95_tpot_ms": round(tpots[p95_idx], 2),
        }
        e = out[f"c{c}"]
        print(
            f"  C={c:3d}: agg_gen={e['agg_gen_tok_s']:7.1f} tok/s | agg_tot={e['agg_total_tok_s']:8.1f} | "
            f"user_med={e['median_user_tok_s']:5.1f} tok/s | p95_ttft={e['p95_ttft_s']*1000:6.0f}ms",
            flush=True,
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8012/v1/chat/completions")
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--mode", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sections", default="context,domains,concurrency",
                    help="Comma-separated sections to run: context,domains,concurrency")
    ap.add_argument("--merge", default="", help="Optional existing JSON to merge into")
    args = ap.parse_args()

    sections = {s.strip() for s in args.sections.split(",") if s.strip()}
    stream_request(args.url, args.model, "Reply with OK.", 8)
    res = {}
    if args.merge:
        try:
            with open(args.merge) as f:
                res = json.load(f)
        except FileNotFoundError:
            res = {}
    res["mode"] = args.mode
    res["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
    if "context" in sections:
        res["context_scaling"] = bench_context_scaling(
            args.url, args.model, args.mode,
            [512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 120000, 240000, 480000, 940000],
        )
    if "domains" in sections:
        res["domains"] = bench_domains(args.url, args.model, args.mode)
    if "concurrency" in sections:
        res["concurrency"] = bench_concurrency(args.url, args.model, args.mode, [1, 2, 4, 8, 16, 32, 64, 128])
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
