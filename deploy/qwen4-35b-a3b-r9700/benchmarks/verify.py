#!/usr/bin/env python3
"""Verify Qwen4-35B-A3B-FP8 Radiance TP=2 server:
1. Health & /v1/models check
2. Two identical greedy requests (temp=0, top_p=1.0, top_k=1, seed=42) -> bit-exact match
3. Concurrent multi-request batching test (4 parallel prompts)
"""
import concurrent.futures
import json
import sys
import time
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8012"
MODEL = "qwen4-35b-a3b-iq8r"

def req_json(path, payload=None, timeout=180):
    url = BASE + path
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json"} if data else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())

print("1. Checking /health and /v1/models ...")
print("  /health:", urllib.request.urlopen(BASE + "/health", timeout=10).read().decode().strip())
models = req_json("/v1/models")
print("  /v1/models:", [m["id"] for m in models.get("data", [])])

print("\n2. Testing bit-exact greedy reproducibility (2 identical requests) ...")
greedy_payload = {
    "model": MODEL,
    "messages": [
        {"role": "user", "content": "List the first 10 prime numbers separated by commas, and nothing else."}
    ],
    "temperature": 0.0,
    "top_p": 1.0,
    "top_k": 1,
    "seed": 42,
    "max_tokens": 64,
    "chat_template_kwargs": {"enable_thinking": False},
}
t0 = time.time()
r1 = req_json("/v1/chat/completions", greedy_payload)
t1 = time.time()
r2 = req_json("/v1/chat/completions", greedy_payload)
t2 = time.time()

c1 = r1["choices"][0]["message"]["content"]
c2 = r2["choices"][0]["message"]["content"]
print(f"  Run 1 ({t1-t0:.2f}s, {r1.get('usage', {})}): {c1!r}")
print(f"  Run 2 ({t2-t1:.2f}s, {r2.get('usage', {})}): {c2!r}")
assert c1 == c2, f"MISMATCH:\n  1: {c1!r}\n  2: {c2!r}"
print("  PASS: Outputs are bit-exact identical!")

print("\n3. Testing concurrent continuous batching (4 simultaneous requests) ...")
prompts = [
    "In one sentence, explain what RDNA 4 is.",
    "In one sentence, explain what tensor parallelism is.",
    "In one sentence, explain what a Mixture of Experts model is.",
    "In one sentence, explain what KV caching is.",
]
def run_one(i, p):
    st = time.time()
    resp = req_json("/v1/chat/completions", {
        "model": MODEL,
        "messages": [{"role": "user", "content": p}],
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 1,
        "seed": 42 + i,
        "max_tokens": 80,
        "chat_template_kwargs": {"enable_thinking": False},
    })
    return i, time.time() - st, resp["choices"][0]["message"]["content"], resp.get("usage", {})

t_batch0 = time.time()
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    futs = [ex.submit(run_one, i, p) for i, p in enumerate(prompts)]
    results = [f.result() for f in futs]
t_batch1 = time.time()

total_comp_toks = 0
for i, dt, txt, usage in sorted(results):
    total_comp_toks += usage.get("completion_tokens", 0)
    print(f"  [{i}] ({dt:.2f}s, {usage.get('completion_tokens', 0)} tok): {txt[:120]!r}")
wall = t_batch1 - t_batch0
print(f"  PASS: 4 concurrent requests completed in {wall:.2f}s wall ({total_comp_toks/wall:.1f} agg tok/s)")
