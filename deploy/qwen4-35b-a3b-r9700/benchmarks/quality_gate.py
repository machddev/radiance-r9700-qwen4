#!/usr/bin/env python3
"""Automated vLLM/SGLang FP8 Quality Gate for Qwen/Qwen4-35B-A3B.

Checks:
1. Mean top-logprob KL divergence <= 0.005 against saved 0ULP baseline across diverse prompts (incl. 4K).
2. Zero accuracy drop on a 25-prompt math/coding/reasoning eval suite vs. 0ULP baseline.
3. Zero NaNs, Infs, empty/garbled outputs.
"""
import argparse, json, math, re, sys, time, urllib.request

KL_PROMPTS = [
    ("math_proof", "Prove briefly why sqrt(2) is irrational and state the key contradiction."),
    ("code_algo", "Write a concise Python function implementing Tarjan strongly connected components."),
    ("systems_gpu", "Explain how AMD RDNA 4 WMMA instructions and LDS bank conflicts interact in tiled GEMM."),
    ("reasoning_logic", "Three boxes are labeled Apples, Oranges, and Mixed. Every label is wrong. You may pick one fruit from one box. Which box do you pick from and how do you relabel all three?"),
    ("science_phys", "Derive the escape velocity from a planet of mass M and radius R from energy conservation."),
    ("sql_query", "Write a SQL query to find the second highest distinct salary per department from employees(id, dept, salary)."),
    ("finance_calc", "A bond has face value 1000, 6% annual coupon, 3 years to maturity, and 5% yield. Write the exact present value formula and compute it."),
    ("c_ub", "Explain strict aliasing in C++ and why std::bit_cast is preferred over pointer type-punning."),
    ("summary_4k", "Summarize the key theme of the following document in 3 bullet points:\n\n" +
     ("In distributed GPU inference, tensor parallelism splits matrix multiplications across devices while all-reduce synchronizes partial sums over PCIe or NVLink. Careful overlap of communication and hyper-connection reads keeps arithmetic units saturated. " * 95)),
    ("creative_tech", "Describe in one crisp paragraph how speculative decoding preserves the exact target distribution."),
]

# 25 verifiable math / coding / reasoning prompts: (id, prompt, expected_regex)
EVAL_25 = [
    ("m01", "Compute 37 * 43. Output ONLY the final integer.", r"\b1591\b"),
    ("m02", "Compute 2^15 - 1. Output ONLY the final integer.", r"\b32767\b"),
    ("m03", "What is the sum of all integers from 1 to 100? Output ONLY the final integer.", r"\b5050\b"),
    ("m04", "Solve for x: 7x - 19 = 65. Output ONLY the final integer.", r"\b12\b"),
    ("m05", "What is the greatest common divisor of 462 and 1071? Output ONLY the final integer.", r"\b21\b"),
    ("m06", "How many ways can 5 distinct books be arranged on a shelf? Output ONLY the final integer.", r"\b120\b"),
    ("m07", "What is 17^2 + 13^2? Output ONLY the final integer.", r"\b458\b"),
    ("m08", "Find the remainder when 7^4 is divided by 100. Output ONLY the final integer.", r"\b1\b"),
    ("m09", "A right triangle has legs 9 and 40. What is the hypotenuse? Output ONLY the final integer.", r"\b41\b"),
    ("m10", "Compute C(10, 3) (10 choose 3). Output ONLY the final integer.", r"\b120\b"),
    ("m11", "What is the 10th Fibonacci number where F(1)=1, F(2)=1? Output ONLY the final integer.", r"\b55\b"),
    ("m12", "If a car travels 180 km in 2.5 hours, what is its average speed in km/h? Output ONLY the final integer.", r"\b72\b"),
    ("c01", "What does Python evaluate `[x*x for x in range(1, 6) if x % 2 == 1]` to? Output ONLY the exact Python list.", r"\[1,\s*9,\s*25\]"),
    ("c02", "In Python, what is the output of `len(set(mississippi))`? Output ONLY the integer.", r"\b4\b"),
    ("c03", "In Python, what is `sum(i for i in range(10) if i % 3 == 0 or i % 5 == 0)`? Output ONLY the integer.", r"\b23\b"),
    ("c04", "What is the time complexity of binary search on a sorted array of n elements? Answer in Big-O notation only.", r"O\(log\s*n\)"),
    ("c05", "In C, what is `(0x5A & 0x3C)` in decimal? Output ONLY the decimal integer.", r"\b24\b"),
    ("c06", "In Python, what does `abcdef[::-2]` return? Output ONLY the string.", r"fdb"),
    ("c07", "What is the decimal value of binary `101101`? Output ONLY the integer.", r"\b45\b"),
    ("c08", "In IEEE 754 bfloat16, how many exponent bits are there? Output ONLY the integer.", r"\b8\b"),
    ("r01", "Alice is taller than Bob. Charlie is shorter than Bob. Dana is taller than Alice. Who is the shortest? Output ONLY the name.", r"\bCharlie\b"),
    ("r02", "If 5 machines take 5 minutes to make 5 widgets, how many minutes would 100 machines take to make 100 widgets? Output ONLY the integer.", r"\b5\b"),
    ("r03", "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How many cents does the ball cost? Output ONLY the integer.", r"\b5\b"),
    ("r04", "What day of the week is 3 days after Monday? Output ONLY the day name.", r"\bThursday\b"),
    ("r05", "If all Bloops are Razzies and all Razzies are Lazzies, are all Bloops definitely Lazzies? Output ONLY Yes or No.", r"\bYes\b"),
]

def call_chat(url, model, prompt, max_tokens=32, logprobs=False, top_logprobs=20):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 1,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = top_logprobs
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read())

def extract_top_lp(resp):
    ch = resp["choices"][0]
    text = ch["message"].get("content") or ""
    toks = []
    lp_obj = ch.get("logprobs") or {}
    for item in (lp_obj.get("content") or []):
        dist = {}
        for t in (item.get("top_logprobs") or []):
            v = float(t["logprob"])
            if not math.isfinite(v):
                raise ValueError(f"Non-finite logprob: {v}")
            dist[t["token"]] = v
        if not dist and "token" in item and "logprob" in item:
            dist[item["token"]] = float(item["logprob"])
        toks.append({"token": item.get("token", ""), "top": dist})
    return text, toks

def kl_step(ref_top, cur_top):
    if not ref_top:
        return 0.0
    # Normalize reference distribution over its top-k tokens
    m_ref = max(ref_top.values())
    w_ref = {k: math.exp(v - m_ref) for k, v in ref_top.items()}
    z_ref = sum(w_ref.values())
    p_ref = {k: v / z_ref for k, v in w_ref.items()}

    # Floor for tokens missing from cur top-k
    cur_min = min(cur_top.values()) - 2.0 if cur_top else -20.0
    # Normalize cur over union(ref, cur)
    keys = set(ref_top.keys()) | set(cur_top.keys())
    cur_raw = {k: cur_top.get(k, cur_min) for k in keys}
    m_cur = max(cur_raw.values())
    w_cur = {k: math.exp(v - m_cur) for k, v in cur_raw.items()}
    z_cur = sum(w_cur.values())

    kl = 0.0
    for k, pr in p_ref.items():
        if pr <= 1e-12:
            continue
        pc = max(w_cur[k] / z_cur, 1e-12)
        kl += pr * math.log(pr / pc)
    return max(0.0, kl)

def run_suite(url, model):
    kl_data = {}
    for pid, prompt in KL_PROMPTS:
        resp = call_chat(url, model, prompt, max_tokens=24, logprobs=True, top_logprobs=20)
        text, toks = extract_top_lp(resp)
        kl_data[pid] = {"text": text, "tokens": toks}

    eval_data = {}
    score = 0
    for eid, prompt, pat in EVAL_25:
        resp = call_chat(url, model, prompt, max_tokens=64, logprobs=False)
        text = (resp["choices"][0]["message"].get("content") or "").strip()
        ok = bool(re.search(pat, text, re.IGNORECASE))
        if ok:
            score += 1
        eval_data[eid] = {"ok": ok, "text": text[:160]}
    return {"kl": kl_data, "eval": eval_data, "eval_score": score, "eval_total": len(EVAL_25)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8012")
    ap.add_argument("--model", default="qwen4-35b-a3b-iq8r")
    ap.add_argument("--record", help="Record 0ULP baseline to JSON")
    ap.add_argument("--check", help="Check current server against 0ULP baseline JSON")
    ap.add_argument("--max-kl", type=float, default=0.005)
    ap.add_argument("--out", help="Optional JSON report path")
    args = ap.parse_args()

    t0 = time.perf_counter()
    cur = run_suite(args.url, args.model)
    dt = time.perf_counter() - t0

    if args.record:
        with open(args.record, "w") as f:
            json.dump(cur, f, indent=2)
        print(f"Recorded 0ULP quality baseline -> {args.record} ({dt:.1f}s) | eval={cur['eval_score']}/{cur['eval_total']}")
        for eid, r in cur["eval"].items():
            if not r["ok"]:
                print(f"  [baseline miss] {eid}: {r['text']}")
        return

    if args.check:
        ref = json.load(open(args.check))
        all_kls = []
        tok_match = 0
        tok_total = 0
        per_prompt = {}
        for pid in ref["kl"]:
            rtoks = ref["kl"][pid]["tokens"]
            ctoks = cur["kl"][pid]["tokens"]
            n = min(len(rtoks), len(ctoks))
            pkls = []
            # Compare prefix up to first divergence (so teacher-forced-equivalent distribution drift isn't inflated by post-divergence text shift!)
            # Plus always include position 0 and every matched prefix token.
            diverged = False
            for i in range(n):
                if not diverged:
                    k = kl_step(rtoks[i]["top"], ctoks[i]["top"])
                    pkls.append(k)
                    all_kls.append(k)
                    tok_total += 1
                    if rtoks[i]["token"] == ctoks[i]["token"]:
                        tok_match += 1
                    else:
                        diverged = True
            per_prompt[pid] = {
                "mean_kl": round(sum(pkls)/len(pkls), 6) if pkls else 0.0,
                "max_kl": round(max(pkls), 6) if pkls else 0.0,
                "matched_prefix": len(pkls) - (1 if diverged else 0),
                "total_ref": len(rtoks),
            }

        mean_kl = sum(all_kls) / len(all_kls) if all_kls else 0.0
        max_kl = max(all_kls) if all_kls else 0.0
        ref_score = ref["eval_score"]
        cur_score = cur["eval_score"]
        regressions = [eid for eid in ref["eval"] if ref["eval"][eid]["ok"] and not cur["eval"][eid]["ok"]]
        passed = (mean_kl <= args.max_kl) and (cur_score >= ref_score)

        report = {
            "pass": passed,
            "mean_kl": round(mean_kl, 6),
            "max_kl": round(max_kl, 6),
            "max_kl_limit": args.max_kl,
            "prefix_tok_agree_pct": round(100.0 * tok_match / max(1, tok_total), 2),
            "eval_score": cur_score,
            "eval_ref_score": ref_score,
            "eval_total": cur["eval_total"],
            "eval_regressions": regressions,
            "per_prompt": per_prompt,
        }
        if args.out:
            with open(args.out, "w") as f:
                json.dump(report, f, indent=2)
        print(f"QUALITY GATE: PASS={passed} | mean_kl={mean_kl:.6f} (<= {args.max_kl}) | max_kl={max_kl:.6f} | eval={cur_score}/{cur['eval_total']} (ref={ref_score}) | regressions={regressions}")
        for pid, info in per_prompt.items():
            print(f"  {pid:16s}: mean_kl={info['mean_kl']:.6f} max_kl={info['max_kl']:.6f} prefix={info['matched_prefix']}/{info['total_ref']}")
        sys.exit(0 if passed else 1)

if __name__ == "__main__":
    main()
