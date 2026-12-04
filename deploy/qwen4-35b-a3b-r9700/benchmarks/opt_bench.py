#!/usr/bin/env python3
"""Comprehensive benchmark + 0ULP lossless verification harness for Qwen4-35B-A3B on Radiance."""
import argparse
import concurrent.futures
import json
import math
import statistics
import sys
import time
import urllib.request

BASE_TEXT = (
    "Modern tensor-parallel inference distributes matrix multiplications across GPUs to "
    "increase aggregate memory bandwidth and compute throughput while keeping KV caches "
    "resident in high-bandwidth VRAM. Hybrid architectures combine linear-time gated delta "
    "recurrences with periodic sparse full-attention layers and routed mixture-of-experts "
    "feed-forward blocks, enabling long-context reasoning with low per-token FLOPs. "
)

ORACLE_PROMPTS = [
    ("math", "Compute 37 * 89 + 144 / 12 step by step, then state the final integer."),
    ("code", "Write a concise Python function `merge_intervals(intervals)` that merges overlapping [start, end] intervals."),
    ("facts", "List the 8 planets of the Solar System in order from the Sun with one short fact each."),
    ("logic", "Alice is taller than Bob. Charlie is shorter than Bob. Dana is taller than Alice. Order them from tallest to shortest and explain."),
    ("json", "Return a valid JSON object with keys `name`, `primes` (first 6 primes), and `squares` (1^2 to 5^2)."),
    ("longctx", ("Context paragraph:\n" + (BASE_TEXT * 16) + "\nQuestion: Summarize the two main architectural components mentioned above in two sentences.")),
]

def post_json(base, path, payload, timeout=300):
    req = urllib.request.Request(
        base + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())

def stream_chat(base, model, messages, max_tokens, temperature=0.0, seed=42, logprobs=False):
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": 1.0,
        "top_k": 1,
        "seed": seed,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = 3
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    chunks = []
    usage = {}
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            ch = obj.get("choices") or []
            if ch:
                delta = ch[0].get("delta") or {}
                txt = delta.get("content") or ""
                if txt:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    chunks.append(txt)
    t_end = time.perf_counter() - t0
    if ttft is None:
        ttft = t_end
    return {
        "text": "".join(chunks),
        "ttft": ttft,
        "total_s": t_end,
        "decode_s": max(t_end - ttft, 1e-6),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
    }

def run_oracle(base, model):
    out = {}
    for name, prompt in ORACLE_PROMPTS:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 1,
            "seed": 42,
            "max_tokens": 128,
            "logprobs": True,
            "top_logprobs": 3,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        r = post_json(base, "/v1/chat/completions", payload)
        ch = r["choices"][0]
        lps = []
        lp_obj = ch.get("logprobs")
        if lp_obj and lp_obj.get("content"):
            for item in lp_obj["content"]:
                lps.append((item.get("token"), item.get("logprob")))
        out[name] = {
            "text": ch["message"]["content"],
            "tokens": r.get("usage", {}).get("completion_tokens", 0),
            "logprobs": lps,
        }
    return out

def compare_oracle(ref, cur):
    ok = True
    max_lp_diff = 0.0
    mismatches = []
    for name in ref:
        r_txt = ref[name]["text"]
        c_txt = cur[name]["text"]
        if r_txt != c_txt:
            ok = False
            mismatches.append((name, f"text mismatch (ref len {len(r_txt)} vs cur len {len(c_txt)})"))
        rlp = ref[name].get("logprobs") or []
        clp = cur[name].get("logprobs") or []
        if len(rlp) == len(clp):
            for (rt, rv), (ct, cv) in zip(rlp, clp):
                if rt != ct:
                    ok = False
                if rv is not None and cv is not None:
                    d = abs(rv - cv)
                    if d > max_lp_diff:
                        max_lp_diff = d
        elif rlp or clp:
            mismatches.append((name, f"logprob len mismatch {len(rlp)} vs {len(clp)}"))
    return ok, max_lp_diff, mismatches

def bench_decode(base, model, run_tag):
    # Warmup
    stream_chat(base, model, [{"role": "user", "content": f"Warmup {run_tag}: count 1 to 10."}], 32)
    # 1. Short-context decode (256 gen tokens, 3 trials, unique salt)
    short_tps = []
    for i in range(3):
        p = f"[run={run_tag} trial={i}] Write a detailed step-by-step tutorial on building a lock-free ring buffer in C++20 with memory_order explanations."
        res = stream_chat(base, model, [{"role": "user", "content": p}], 256)
        tps = max(res["completion_tokens"] - 1, 1) / res["decode_s"]
        short_tps.append(tps)
    # 2. 4K-context decode (128 gen tokens, 2 trials, unique salt)
    ctx4k_tps = []
    for i in range(2):
        p = f"[run={run_tag} ctx4k={i}]\n" + (BASE_TEXT * 64) + "\nNow write a 150-word technical critique of the trade-offs described above."
        res = stream_chat(base, model, [{"role": "user", "content": p}], 128)
        tps = max(res["completion_tokens"] - 1, 1) / res["decode_s"]
        ctx4k_tps.append(tps)
    return {
        "decode_short_tok_s": round(statistics.median(short_tps), 2),
        "decode_short_trials": [round(x, 2) for x in short_tps],
        "decode_4k_tok_s": round(statistics.median(ctx4k_tps), 2),
        "decode_4k_trials": [round(x, 2) for x in ctx4k_tps],
    }

def bench_prefill(base, model, run_tag):
    out = {}
    for label, reps in [("prefill_4k", 68), ("prefill_16k", 272)]:
        speeds = []
        ttfts = []
        ptoks = []
        for i in range(2):
            p = f"[unique-prefill-{run_tag}-{label}-{i}-{time.time_ns()}]\n" + (BASE_TEXT * reps) + "\nAnswer with one word: OK."
            res = stream_chat(base, model, [{"role": "user", "content": p}], 1)
            assert res["cached_tokens"] == 0, f"Unexpected cache hit: {res}"
            speeds.append(res["prompt_tokens"] / res["ttft"])
            ttfts.append(res["ttft"])
            ptoks.append(res["prompt_tokens"])
        out[label + "_tok_s"] = round(statistics.median(speeds), 1)
        out[label + "_ttft_s"] = round(statistics.median(ttfts), 3)
        out[label + "_tokens"] = ptoks[0]
    return out

def bench_concurrency(base, model, run_tag, levels=(8, 16, 32)):
    out = {}
    for c in levels:
        def worker(idx):
            p = (
                f"[conc-{run_tag}-c{c}-id{idx}-{time.time_ns()}]\n"
                + (BASE_TEXT * 8)
                + f"\nWrite a detailed 120-word explanation of topic #{idx}: parallel computing and memory hierarchy."
            )
            return stream_chat(base, model, [{"role": "user", "content": p}], 128, seed=100 + idx)

        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
            futs = [ex.submit(worker, i) for i in range(c)]
            results = [f.result() for f in futs]
        wall = time.perf_counter() - t0
        tot_gen = sum(r["completion_tokens"] for r in results)
        tot_prompt = sum(r["prompt_tokens"] for r in results)
        per_req_tps = [max(r["completion_tokens"] - 1, 1) / r["decode_s"] for r in results]
        ttfts = [r["ttft"] for r in results]
        out[f"c{c}"] = {
            "agg_gen_tok_s": round(tot_gen / wall, 1),
            "agg_total_tok_s": round((tot_gen + tot_prompt) / wall, 1),
            "wall_s": round(wall, 3),
            "median_req_tok_s": round(statistics.median(per_req_tps), 1),
            "p95_ttft_s": round(sorted(ttfts)[int(0.95 * (len(ttfts) - 1))], 3),
            "total_gen_tokens": tot_gen,
            "total_prompt_tokens": tot_prompt,
        }
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8012")
    ap.add_argument("--model", default="qwen4-35b-a3b-iq8r")
    ap.add_argument("--label", default="run")
    ap.add_argument("--record-oracle", default="")
    ap.add_argument("--check-oracle", default="")
    ap.add_argument("--concurrency", default="8,16,32")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    tag = f"{args.label}-{int(time.time())}"
    res = {"label": args.label, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}

    if args.record_oracle:
        ora = run_oracle(args.url, args.model)
        with open(args.record_oracle, "w") as f:
            json.dump(ora, f, indent=2)
        res["oracle_recorded"] = len(ora)
        print(f"Oracle recorded ({len(ora)} prompts) -> {args.record_oracle}")

    if args.check_oracle:
        with open(args.check_oracle) as f:
            ref = json.load(f)
        cur = run_oracle(args.url, args.model)
        ok, max_diff, mismatches = compare_oracle(ref, cur)
        res["oracle_ok"] = ok
        res["oracle_max_logprob_diff"] = max_diff
        res["oracle_mismatches"] = mismatches
        print(f"Oracle check: PASS={ok}  max_logprob_diff={max_diff:.3e}  mismatches={mismatches}")

    print("Running decode benchmark ...")
    res["decode"] = bench_decode(args.url, args.model, tag)
    print("  decode:", res["decode"])

    print("Running prefill benchmark ...")
    res["prefill"] = bench_prefill(args.url, args.model, tag)
    print("  prefill:", res["prefill"])

    levels = [int(x) for x in args.concurrency.split(",") if x]
    print(f"Running concurrency benchmark {levels} ...")
    res["concurrency"] = bench_concurrency(args.url, args.model, tag, levels)
    for k, v in res["concurrency"].items():
        print(f"  {k}:", v)

    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)
        print(f"Saved results -> {args.out}")

if __name__ == "__main__":
    main()
