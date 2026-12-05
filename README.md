# Radiance 2.4.1 — Dual AMD R9700 (gfx1201) Qwen4-35B-A3B Fork

A performance-tuned fork of [Radiance 2.4.1](https://codeberg.org/StillDeadcode/radiance) (Apache-2.0) built to push **Qwen/Qwen4-35B-A3B** up to its full native **1M (`1,048,576`) context window** on **dual AMD Radeon AI PRO R9700 (`gfx1201`, 64 GB VRAM, TP=2, PCIe 5.0 P2P) + 96 GB DDR5** with a **single compiled binary** supporting instant CLI switching (zero recompile) between:

- **`./run.sh --0ulp`** *(aliases `--strict-0ulp`, `--lossless`)* — **Strict bit-exact `0.000e+00 ULP` lossless mode**: zero register spills across all active hot kernels (`priv=0, spv=0`), single-pass LDS coded AllReduce, 2D full-occupancy `hc_up_mix_pf3` (`CH=32, RT=128`), and zero-loop unrolled `K=256` `dn_wide` MoE. Sustains **`16.8K tok/s`** exact prefill (`15.8K` @ `128K`, **`9.6K` @ `1M`**), **`287 tok/s`** peak decode (**`198 tok/s` @ `256K`**, **`112 tok/s` @ `512K`**, **`75.8 tok/s` @ `1M`**), and **`1,909 agg gen tok/s`** (`11,398 total tok/s`) @ `C=128` — verified at literal **`0.000e+00`** max logprob diff (`mismatches=[]`) against the unoptimized oracle.
- **`./run.sh --fast`** *(default, alias `--vllm-mode`)* — **vLLM / SGLang FP8-grade production mode**: **`17.2K tok/s`** prefill (`16.1K` @ `128K`, `14.9K` @ `256K`, **`9.8K` @ `1M`**), **`81.8 tok/s` decode @ `1M` context**, **`1,934–1,954 agg gen tok/s`** (`11,776 total tok/s`, **`p95 TTFT = 4.50s`**) @ `C=128`, verified at **`mean_kl = 0.002412 ≤ 0.005`** (`100%` `24/24` prefix match across all 10 prompts, `25/25` eval with `0` regressions), lossless BF16 KV cache, and FP32 GDN state.
- **`./run.sh --dflash2`** — **Peak short-context & `C=1..128` serving** via `RadixArk/Qwen4-35B-A3B-Dflash2`: **`345 tok/s`** Math & Logic, **`322 tok/s`** Python Code (`342–359 tok/s` short decode), **`17.4K tok/s`** prefill (`1.01s` @ `18K`, **`10.0K tok/s` / `103.9s` @ `1M`**), and leads the entire concurrency ladder from `C=1` through `C=128` (**`1,171` @ `C=16`**, **`1,524` @ `C=32`**, **`1,811` @ `C=64`**, **`2,021.4 tok/s`** / **`12,068 total tok/s`** @ `C=128`).

> Upstream Radiance documentation is preserved verbatim in [RADIANCE_UPSTREAM.md](RADIANCE_UPSTREAM.md).

---

## Headline Comparison (Dual R9700 · `1384 MHz` MCLK · Zero Prefix Cache)

| Metric | Stock Baseline | `./run.sh --0ulp` *(Strict 0ULP)* | `./run.sh --fast` *(vLLM/SGLang FP8)* | `./run.sh --dflash2` *(DFlash2)* | Best vs. Baseline |
|---|---:|---:|---:|---:|---:|
| **Decode Short (TG)** | 157.8 tok/s | 292.0 tok/s *(peak 303)* | 299.3 tok/s *(peak 308)* | **342.1 tok/s** *(peak **359**)* | **2.17×** *(2.27× peak)* |
| **5-Domain Decode Mean** | — *(170.0 no-spec)* | **274.3 tok/s** *(1.61×)* | **274.3 tok/s** *(JSON: **299**)* | 272.6 tok/s *(Math: **345**, Code: **322**)* | **1.61×** vs exact no-spec |
| **Decode @ 256K Context** | — *(137.3 no-spec)* | **197.8 tok/s** | 187.4 tok/s | 125.7 tok/s | Hot in 512K VRAM ring |
| **Decode @ 512K Context** | — *(74.7 no-spec)* | 112.1 tok/s | **112.6 tok/s** | 100.7 tok/s | Ring → DDR5 KV boundary |
| **Decode @ 1M Context (`1,039,862` tok)** | — *(50.5 no-spec)* | 75.8 tok/s | **81.8 tok/s** | 63.2 tok/s | **4× reading speed @ 1M** |
| **Prefill 18K (TTFT)** | 13.0K (1.45s) | 16.8K (1.05s) *(no-spec)* | 17.2K (1.02s) | **17.4K (1.01s)** | **1.34×** |
| **Prefill 128K / 256K** | — | 15.8K / 14.6K *(no-spec)* | 16.1K / 14.9K | **16.3K (8.0s) / 15.1K (17.4s)** | Lossless BF16 KV |
| **Prefill 512K / 1M (TTFT)** | — | 12.6K / 9.6K *(no-spec)* | 12.8K / 9.8K | **13.0K (40.6s) / 10.0K (103.9s)** | Full 1M in **104s** |
| **C=16 Aggregate Gen** | 777.2 tok/s | 1,132.3 tok/s *(95 tok/s/u)* | 1,120.5 tok/s | **1,170.6 tok/s** *(100 tok/s/u)* | **1.51×** |
| **C=32 Aggregate Gen** | 777.5 tok/s | 1,408.8 tok/s *(61 tok/s/u)* | 1,385.8 tok/s | **1,524.1 tok/s** *(66 tok/s/u)* | **1.96×** |
| **C=64 Aggregate Gen** | 790.5 tok/s | 1,659.5 tok/s *(37 tok/s/u)* | 1,731.8 tok/s | **1,811.2 tok/s** *(41 tok/s/u)* | **2.29×** |
| **C=128 Aggregate Gen** | 802.7 tok/s | 1,909.3 tok/s *(22.4/u)* | 1,934–1,954 tok/s *(22.8/u)* | **2,021.4 tok/s** *(24.0/u)* | **2.52×** |
| **C=128 Total Throughput** | 4,768 tok/s | 11,398 tok/s *(p95 4.71s)* | 11,563–11,776 tok/s *(p95 **4.50s**)* | **12,068 tok/s** *(p95 4.81s)* | **2.53×** (`-76%` p95 TTFT) |
| **Quality / Oracle Gate** | Ref (`0ULP`) | **`0.000e+00 ULP`** (`0` diff) | **`KL=0.002412 ≤ 0.005`**, **`25/25`** | Lossless DFlash2 + `wht6` | **`100%` prefix match (10/10)** |

---

## Hardware Setup (Reference Benchmarks)

- **GPUs:** 2× AMD Radeon AI PRO R9700 32 GB (64 GB total VRAM, RDNA 4 / `gfx1201`, PCIe 5.0 x8/x8 P2P)
- **CPU:** AMD Ryzen 9 9950X (16-Core / 32-Thread)
- **Motherboard:** ASRock X870 Taichi Creator
- **RAM:** 96 GB (2×48 GB) Corsair Vengeance DDR5-4800 *(hosts 19.07 GiB n-gram + 40 GiB 2M-token BF16 KV mirror)*
- **OS / Stack:** Ubuntu 24.04.5 LTS, Linux 7.0.0, ROCm 7.2.4, Radiance 2.4.1 (TP=2)

---

## Benchmarks & Publication Figures (Zero Prefix Cache)

### 1. Full 1M Context-Length Scaling (`0.6K → 1,039,862` Tokens, 12 Doubling Steps)
Measured on the full **1M multi-agent configuration** (`max-model-len: 1048576`, `max-num-seqs: 32`, `kv-resident: 524288` hot in VRAM ring + `kv-host-tokens: 2097152` mirrored in DDR5 RAM, 100% resident experts in VRAM):
- **Prefill:** Peaks at **`17,420 tok/s`** (`1.01s` @ `18K`), holding **`16,307 tok/s`** @ `128K` (`8.01s`), **`15,093 tok/s`** @ `256K` (`17.4s`), **`12,952 tok/s`** @ `512K` (`40.6s`), and **`10,004 tok/s`** all the way to **`1,039,862` tokens** (`103.9s` TTFT).
- **Decode (`TG192`):** Sustains **`287 → 198 tok/s`** (`--0ulp`) across the entire `0.6K–256K` VRAM ring, **`112.6 tok/s`** at the `512K` ring boundary, and **`81.8 tok/s` (`--fast`) / `75.8 tok/s` (`--0ulp`) / `50.5 tok/s` (`No-Spec`)** at **`1M` tokens**.

![Context-Length Scaling](deploy/qwen4-35b-a3b-r9700/benchmarks/figures/fig1_context_scaling.png)

### 2. Multi-Session Concurrency (`C = 1 → 128`) & Pareto Frontier
- **DFlash2 (`--dflash2`)** leads across the entire `C=1..128` concurrency ladder: **`285 tok/s` @ `C=1`**, **`426 tok/s` @ `C=2`**, **`624 tok/s` @ `C=4`**, **`890 tok/s` @ `C=8`**, **`1,171 tok/s` @ `C=16`**, **`1,524 tok/s` @ `C=32`**, **`1,811 tok/s` @ `C=64`**, and **`2,021.4 agg gen tok/s` (`12,068 total tok/s`, `24.0 tok/s/user`) @ `C=128`**.
- **Strict `0ULP` (`--0ulp`)** reaches **`1,909 tok/s` @ `C=128`** (`2.38×` baseline) with literal `0.000e+00` logprob diff, while **`--fast`** reaches **`1,934–1,954 tok/s`** (`KL=0.002412`, `100%` prefix match, `25/25` eval).

![Concurrency Scaling & Pareto Frontier](deploy/qwen4-35b-a3b-r9700/benchmarks/figures/fig2_concurrency_pareto.png)

### 3. Real-World Domain Decode (`TG256`, Zero Prefix Cache, 1M Server Config)
- **DFlash2:** **`345 tok/s`** Math & Logic (`2.01×`), **`322 tok/s`** Python Code (`1.88×`), `292 tok/s` Structured JSON.
- **`--0ulp` & `--fast` MTP-3 (5-domain mean `274 tok/s`, `1.61×` exact no-spec):** `299 tok/s` Structured JSON, `292 tok/s` Math & Logic, **`264 tok/s` Long-Context 4K (`1.61×`)**, `264 tok/s` Python Code, `263 tok/s` Technical Prose.

![Real-World Domain Decode](deploy/qwen4-35b-a3b-r9700/benchmarks/figures/fig3_domain_workloads.png)

### 4. End-to-End Optimization Impact (Baseline vs. `--0ulp` vs. `--fast` vs. `--dflash2`)
![End-to-End Optimization Impact](deploy/qwen4-35b-a3b-r9700/benchmarks/figures/fig4_optimization_impact.png)

### 5. Production Tail Latency (`p95 TTFT`) & Total System Throughput
Zero-spill prefill kernels, RAM-hosted embeddings, and LDS coded / `wht6` AllReduce cut `C=128` **p95 TTFT by 76% vs. stock baseline (`18.46s → 4.50s` `--fast` / `4.71s` `--0ulp`)** while driving **11.4K–12.1K total tok/s** across 128 concurrent sessions.

![Tail Latency & Total Throughput Scaling](deploy/qwen4-35b-a3b-r9700/benchmarks/figures/fig6_latency_ttft_scaling.png)

---

## Key Engine & Kernel Optimizations in This Fork

| Area | Mode | Change (ELF-Verified `priv=0, spv=0`) | Files |
|---|---|---|---|
| **Zero-Spill GDN Chunk Scan** | Both | Eliminated register spills across all 8 `r4d_gdn_chunk_scan` instantiations (`vgpr=256, priv=20..68 → vgpr=190..198, priv=0`; `-11.8%` GPU time) | `libr4d/r4d_gdn_chunk_scan_k128_v128_c64_bf16.hip` |
| **Zero-Spill `PTW=1` INT8 WMMA Prefill** | Both | 16-wave/WG `PTW=1` tiling (`32w/WGP`, `+33%` occupancy) dropped `gemm_8a8_prefill<128/256>` `vgpr=240, priv=12/20 → 146/159, priv=0` (`-24.8%` GPU time) | `libr4d/r4d_gemm_8a8_prefill.h`, `libr4d/r4d_gemm_i8a8.hip` |
| **Zero-Spill MoE + `K256S` Unrolled `dn_wide`** | Both / Opt-in | Eliminated duplicate `rx` accumulator & spilling `MT=4, FK=256` kernel (`0` spills across all of `r4d_moe.hip.o`), added zero-loop 2-pass `K256S` on `dn_wide` (`vgpr 167 → 106`, `-37.0%` GPU time); eliminated 48B stack spills in `router_gemm_topk_scatter`; runtime-gated `RAD_MOE_DEC_SK` | `libr4d/r4d_moe.hip`, `libr4d/r4d_moe_sort.h` |
| **Zero-Spill `lm_head` WMMA** | Both | `kKsUnroll` eliminated spills in `r4dchain_lm_wmma<3,1,1,5>` / `lm_wmma_kernel<3,1,1,5>` (`priv=16/12 → 0`) | `libr4d/r4d_logits_gemm_i8.hip` |
| **2D Full-Occupancy `hc_up_mix_pf3`** | Both | 2D `CH=32, RT=128` tile (`256` threads = 4 M-waves × 2 N-waves, `vgpr=153, lds=20 KB, priv=0`, full `32w/WGP`; `-15.9%` GPU time) + 8-wave `hc_down_pf2_nt17` (`189 VGPRs`) + `bf16x12` lossless support | `libr4d/r4d_hc_bf16.hip`, `arch/common/rad_block_hc.h`, `arch/common/rad_linear.h`, `libr4d/r4d_fp8_layout.cpp`, `libr4d/r4d_rows.cpp` |
| **Single-Pass LDS Coded AR + Safe Overlap** | Both / `--fast` | Added `r4d_archk_wait_lds` + dynamic LDS `s_dec` (`vgpr=54–79, priv=0`, 2-WG/WGP co-resident), capped `wht6` `ar_hc_write` (`RAD_WHT6_HC_NB_CAP=24`), and defaulted `RAD_FLASH_OVERLAP=0` to prevent Lane 0/1 buffer aliasing on long prompts (`100%` needle recall verified to `1M`) | `libr4d/r4d_ar_seq.h`, `libr4d/r4d_ar_oneshot_2rank_exact.hip`, `libr4d/r4d_ar_oneshot_2rank_wht6.hip`, `libr4d/r4d_ar_entry.hip`, `arch/qwen4exp_fp8/qwen4exp_fp8.cpp` |
| **Zero-LDS Sparse Attention** | Both | `VREG1` single-wave register-transpose BF16 paged attention (`h=256, gqa=8, bs=4`, `lds=0, priv=0`, extended to `q_len <= 16`) | `libr4d/r4d_attn_paged_h256_gqa8_bs4.hip`, `libr4d/r4d_attn_paged_gqa8.hip` |
| **Full 1M Context + 32 Agents + Hybrid MTP / DFlash2** | All | `max-model-len: 1048576` + `max-num-seqs: 32` + `kv-resident: 524288` (512K VRAM ring) + `kv-host-tokens: 2097152` (40 GiB DDR5 KV mirror) + 100% resident experts + `RadixArk/Qwen4-35B-A3B-Dflash2` drafter | `deploy/qwen4-35b-a3b-r9700/configs/`, `arch/qwen4exp_fp8/qwen4_dflash2.h`, `core/sched/scheduler.{h,cpp}` |
| **Hardware Floor & PCIe P2P** | All | Reproducible R9700 OverDrive SMU commit order (`-80 mV`, `1385 MHz` MCLK, `330 W`) + dynamic upstream PCIe ACS disable (`gpu-tune.sh`) | `deploy/qwen4-35b-a3b-r9700/scripts/gpu-tune.sh` |

---

## Quick Start

### 1. Prerequisites
- Dual AMD RDNA 4 (`gfx1201`) GPUs with ROCm 7.x (`hipcc`, CMake, Ninja/Make)
- Recommended Linux kernel parameters in `/etc/default/grub` (`GRUB_CMDLINE_LINUX_DEFAULT`):
  ```text
  iommu=pt amdgpu.ppfeaturemask=0xfff7ffff pcie_aspm=off
  ```
  Then run `sudo update-grub && sudo reboot`.

### 2. Clone & Build (Single Binary for All Modes)
```bash
git clone https://github.com/machddev/radiance-r9700-qwen4.git
cd radiance-r9700-qwen4

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DRAD_GPU_TARGETS=gfx1201
cmake --build build --target radiance libr4d qwen4exp_fp8 libavx spechub libquant rad-convert -j$(nproc)
```
*(No manual `.tune` cache install required — built-in R9700 kernel heuristics outperform legacy `.tune` files across all modes.)*

### 3. Convert Model Weights to `.rad`
Download `Qwen/Qwen4-35B-A3B-FP8` (and optionally `RadixArk/Qwen4-35B-A3B-Dflash2`) into `./models/`, then convert once using the lossless recipes (the same `qwen4-35b-a3b-iq8r-opt.rad` container serves both `--fast` and `--0ulp`):

```bash
mkdir -p models

# Production container (used by BOTH --0ulp and --fast)
RADIANCE_HOME=$PWD/build/radiance_home \
./build/bin/rad-convert ./models/Qwen4-35B-A3B-FP8 \
  -o ./models/qwen4-35b-a3b-iq8r-opt.rad \
  --recipe ./deploy/qwen4-35b-a3b-r9700/recipes/qwen4-35b-a3b-iq8r-opt.recipe \
  --max-ctx 131072 --no-error

# Optional: DFlash2 block-diffusion drafter (used by --dflash2)
RADIANCE_HOME=$PWD/build/radiance_home \
./build/bin/rad-convert ./models/Qwen4-35B-A3B-FP8 \
  --draft-model ./models/Qwen4-35B-A3B-Dflash2 \
  -o ./models/qwen4-35b-a3b-iq8r-dflash2.rad \
  --recipe ./deploy/qwen4-35b-a3b-r9700/recipes/qwen4-35b-a3b-iq8r-dflash2.recipe \
  --max-ctx 131072 --no-error
```

### 4. Optional: R9700 OverDrive & PCIe P2P Tuning (`330 W`, `-80 mV`, `1385 MHz MCLK`)
On RDNA 4 (`amdgpu`), closing the last DRM fd resets live MCLK back to `1258 MHz`, and writing `power1_cap` *after* `pp_od_clk_voltage` also resets MCLK. The included script applies the verified SMU commit order and disables PCIe ACS on upstream bridges dynamically:

```bash
sudo install -m 755 deploy/qwen4-35b-a3b-r9700/scripts/gpu-tune.sh /usr/local/sbin/gpu-tune.sh
```
*(Optional: allow passwordless execution via `/etc/sudoers.d/gpu-tune` so `run.sh` re-applies it automatically after server startup. Adjust `OD_OFFSET`, `OD_MCLK`, and `OD_CAP_UW` conservatively for your silicon and cooling.)*

### 5. Run & Switch Modes Without Recompiling
```bash
# Strict bit-exact 0ULP lossless mode (0.000e+00 max logprob diff, full 1M context)
./deploy/qwen4-35b-a3b-r9700/scripts/run.sh --0ulp

# Production fast mode (default — vLLM/SGLang FP8 quality gate: KL=0.002412, 25/25 eval)
./deploy/qwen4-35b-a3b-r9700/scripts/run.sh --fast

# Peak short-context & C=1..128 throughput (DFlash2, full 1M context)
./deploy/qwen4-35b-a3b-r9700/scripts/run.sh --dflash2

# Stop
./deploy/qwen4-35b-a3b-r9700/scripts/stop.sh
```

Connect any OpenAI-compatible client to:
- **Base URL:** `http://<host>:8012/v1`
- **Model:** `Qwen/Qwen4-35B-A3B`
- **API Key:** not required

### 6. Reproduce Quality Gate, Benchmarks & Figures
```bash
# Verify quality gate (KL <= 0.005 + 25-prompt math/code/reasoning eval)
python3 deploy/qwen4-35b-a3b-r9700/benchmarks/quality_gate.py \
  --url http://127.0.0.1:8012 --record /tmp/ref_0ulp.json   # run on --0ulp first
python3 deploy/qwen4-35b-a3b-r9700/benchmarks/quality_gate.py \
  --url http://127.0.0.1:8012 --check /tmp/ref_0ulp.json    # check against --fast

# Run full zero-cache 1M benchmark suite (0.6K -> 1M, 5 domains, C=1..128)
python3 deploy/qwen4-35b-a3b-r9700/benchmarks/bench_suite.py \
  --url http://127.0.0.1:8012/v1/chat/completions \
  --model Qwen/Qwen4-35B-A3B \
  --mode mtp3 \
  --out deploy/qwen4-35b-a3b-r9700/benchmarks/data/mtp3.json

# Regenerate all 5 publication-grade 300-DPI figures
python3 deploy/qwen4-35b-a3b-r9700/benchmarks/generate_figures.py
```

---

## License & Attribution

Licensed under the **Apache License 2.0** (see [LICENSE](LICENSE)). Built on [Radiance](https://codeberg.org/StillDeadcode/radiance) by StillDeadcode.
