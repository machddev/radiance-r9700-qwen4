# Radiance 2.4.1 — Dual AMD R9700 (gfx1201) Qwen4-35B-A3B Fork

A performance-tuned fork of [Radiance 2.4.1](https://codeberg.org/StillDeadcode/radiance) (Apache-2.0) built to push **Qwen/Qwen4-35B-A3B** to the bare-metal hardware ceiling on **dual AMD Radeon AI PRO R9700 (`gfx1201`, TP=2, PCIe 5.0 P2P)** with a **single compiled binary** supporting instant CLI switching (zero recompile) between:

- **`./run.sh --0ulp`** *(aliases `--strict-0ulp`, `--lossless`)* — **Strict bit-exact `0.000e+00 ULP` lossless mode**: zero register spills across all active hot kernels (`priv=0, spv=0`), single-pass LDS coded AllReduce + 4K FlashOverlap, 2D full-occupancy `hc_up_mix_pf3` (`CH=32, RT=128`), and zero-loop unrolled `K=256` `dn_wide` MoE. Hits **`18.4K tok/s`** exact prefill (`0.97s` @ `17.6K`, `7.03s` @ `124K`), **`317 tok/s`** 5-domain decode mean (`360 tok/s` @ 4K, **`383 tok/s`** @ 124K with lossless hybrid drafting), and **`1,983–2,016 agg gen tok/s`** (`12,181 total tok/s`) @ `C=128` — verified at literal **`0.000e+00`** max logprob diff (`mismatches=[]`) against the unoptimized oracle!
- **`./run.sh --fast`** *(default, alias `--vllm-mode`)* — **vLLM / SGLang FP8-grade production mode**: **`2,021 agg gen tok/s`** (`12,080 total tok/s`, **`p95 TTFT = 4.20s`**, `2.52×` stock baseline) @ `C=128`, **`17.9K tok/s`** prefill (`0.995s` @ `17.6K`), **`255.4 tok/s`** @ `124K` context, verified at **`mean_kl = 0.002389 ≤ 0.005`** (`0.000000` KL on 9/10 prompts, `25/25` eval with `0` regressions), lossless BF16 KV cache, and FP32 GDN state.
- **`./run.sh --dflash2`** — **Peak short-context & mid-concurrency serving** via `RadixArk/Qwen4-35B-A3B-Dflash2`: **`381 tok/s`** Math & Logic (`311 tok/s` 5-domain mean, `346–384 tok/s` short decode), **`18.1K tok/s`** prefill (`0.975s` @ `17.6K`), and leads `C=1..64` (**`1,183 tok/s`** @ `C=16`, **`1,503 tok/s`** @ `C=32`, **`1,810 tok/s`** @ `C=64`, **`1,993 tok/s`** @ `C=128`).

> Upstream Radiance documentation is preserved verbatim in [RADIANCE_UPSTREAM.md](RADIANCE_UPSTREAM.md).

---

## Headline Comparison (Dual R9700 · `1384 MHz` MCLK · Zero Prefix Cache)

| Metric | Stock Baseline | `./run.sh --0ulp` *(Strict 0ULP)* | `./run.sh --fast` *(vLLM/SGLang FP8)* | `./run.sh --dflash2` *(DFlash2)* | Best vs. Baseline |
|---|---:|---:|---:|---:|---:|
| **Decode Short (TG)** | 157.8 tok/s | 297.6–308.1 tok/s | 303.6–314.3 tok/s | **346.3 tok/s** *(peak 384)* | **2.19×** *(2.43× peak)* |
| **5-Domain Decode Mean** | — *(180.9 no-spec)* | **317.4 tok/s** *(1.75×)* | 283.3 tok/s | 311.0 tok/s *(Math: **380.8**)* | **1.75×** vs exact no-spec |
| **Decode @ 124K Context** | — *(167.6 no-spec)* | **382.8 tok/s** *(hybrid)* | 255.4 tok/s | 236.4 tok/s | **100%+ retention @ 124K** |
| **Prefill 4.4K (TTFT)** | 13.1K (0.36s) | **17.5K (0.25s)** *(no-spec)* | 16.6K (0.27s) | 16.7K–17.3K (0.26s) | **1.33×** |
| **Prefill 8.8K / 17.6K** | 13.0K (1.45s) | **18.4K / 18.2K (0.97s)** | 17.9K / 17.7K (0.99s) | 17.9K / **18.1K (0.97s)** | **1.41×** *(sub-second 18K!)* |
| **Prefill 124K (TTFT)** | — | **17.6K (7.03s)** *(no-spec)* | 17.0K (7.30s) | 17.2K (7.23s) | Sustained to 124K |
| **C=16 Aggregate Gen** | 777.2 tok/s | 1,101.6 tok/s *(117 tok/s/u)* | 1,074.6 tok/s | **1,183.3 tok/s** *(100 tok/s/u)* | **1.52×** |
| **C=32 Aggregate Gen** | 777.5 tok/s | 1,331–1,488 tok/s | 1,427.7 tok/s | **1,502.5 tok/s** *(66 tok/s/u)* | **1.93×** |
| **C=64 Aggregate Gen** | 790.5 tok/s | 1,518–1,576 tok/s | 1,725.2 tok/s | **1,810.1 tok/s** *(40.5 tok/s/u)* | **2.29×** |
| **C=128 Aggregate Gen** | 802.7 tok/s | **1,983–2,016 tok/s** *(25.2/u)* | **2,020.8 tok/s** *(22.7/u)* | 1,993.1 tok/s *(23.2/u)* | **2.52×** |
| **C=128 Total Throughput** | 4,768 tok/s | 11,841–**12,181 tok/s** | **12,080 tok/s** *(p95 4.20s)* | 11,899 tok/s *(p95 4.22s)* | **2.55×** (`-77%` p95 TTFT) |
| **Quality / Oracle Gate** | Ref (`0ULP`) | **`0.000e+00 ULP`** (`0` diff) | **`KL=0.002389 ≤ 0.005`**, **`25/25`** | Lossless DFlash2 + `wht6` | `0.000000` KL on 9/10 prompts |

---

## Hardware Setup (Reference Benchmarks)

- **GPUs:** 2× AMD Radeon AI PRO R9700 32 GB (64 GB total VRAM, RDNA 4 / `gfx1201`, PCIe 5.0 x8/x8 P2P)
- **CPU:** AMD Ryzen 9 9950X (16-Core / 32-Thread)
- **Motherboard:** ASRock X870 Taichi Creator
- **RAM:** 96 GB (2×48 GB) Corsair Vengeance DDR5-4800
- **OS / Stack:** Ubuntu 24.04.5 LTS, Linux 7.0.0, ROCm 7.2.4, Radiance 2.4.1 (TP=2)

---

## Benchmarks & Publication Figures (Zero Prefix Cache)

### 1. Context-Length Scaling (`0.6K → 124K` Tokens)
- **Exact `0ULP` Prefill:** Peaks at **`18,385 tok/s`** (`0.479s` @ `8.8K`) and **`18,196 tok/s`** (`0.970s` sub-second TTFT @ `17.6K`), holding **`17,639 tok/s`** all the way to **`124,069` tokens** (`7.03s` TTFT) with zero register spills across every active prefill kernel.
- **Long-Context Decode:** Lossless `--0ulp` (MTP-3 + `draft-hybrid: on`) sustains **`357 tok/s` @ 4.4K**, **`394 tok/s` @ 71K**, and **`383 tok/s` @ 124K**; `--fast` holds **`255.4 tok/s` @ 124K** with lossless BF16 KV cache and FP32 GDN state.

![Context-Length Scaling](deploy/qwen4-35b-a3b-r9700/benchmarks/figures/fig1_context_scaling.png)

### 2. Multi-Session Concurrency (`C = 1 → 128`) & Pareto Frontier
- **All three serving modes now cluster near `2,000 agg gen tok/s` at `C=128`:** **`2,021 tok/s`** (`12,080 total tok/s`) on `--fast`, **`1,983–2,016 tok/s`** (`12,181 total tok/s`) in strict `0.000e+00 ULP` `--0ulp` mode, and **`1,993 tok/s`** on `--dflash2` — keeping all 128 simultaneous users above **`22.7–25.2 tok/s/user`**.
- **DFlash2 (`--dflash2`)** dominates `C=1..64` (`271 tok/s` @ `C=1`, `622 tok/s` @ `C=4`, `870 tok/s` @ `C=8`, **`1,183 tok/s` @ `C=16`**, **`1,503 tok/s` @ `C=32`**, **`1,810 tok/s` @ `C=64`**).

![Concurrency Scaling & Pareto Frontier](deploy/qwen4-35b-a3b-r9700/benchmarks/figures/fig2_concurrency_pareto.png)

### 3. Real-World Domain Decode (`TG256`, Zero Prefix Cache)
- **Strict `--0ulp` MTP-3 (5-domain mean `317 tok/s`, `1.75×` exact no-spec):** `330 tok/s` Math & Logic, `293 tok/s` Python Code, `322 tok/s` Structured JSON, **`360 tok/s` Long-Context 4K (`2.03×`)**, `282 tok/s` Technical Prose.
- **DFlash2 (5-domain mean `311 tok/s`, `1.72×`):** **`381 tok/s` Math & Logic (`2.09×`)**, `333 tok/s` Structured JSON (`1.83×`), `297 tok/s` Python Code, `272 tok/s` 4K QA & Prose.

![Real-World Domain Decode](deploy/qwen4-35b-a3b-r9700/benchmarks/figures/fig3_domain_workloads.png)

### 4. End-to-End Optimization Impact (Baseline vs. `--0ulp` vs. `--fast` vs. `--dflash2`)
![End-to-End Optimization Impact](deploy/qwen4-35b-a3b-r9700/benchmarks/figures/fig4_optimization_impact.png)

### 5. Production Tail Latency (`p95 TTFT`) & Total System Throughput
Combining zero-spill prefill kernels, RAM-hosted embeddings (`12,288`-token batching with 100% resident experts), `prefill-span: 4`, and `nb_cap=24` FlashOverlap cuts `C=128` **p95 TTFT by 77% vs. stock baseline (`18.46s → 4.20s` `--fast` / `4.25s` `--0ulp`)** while driving **12,080–12,181 total tok/s** across 128 concurrent sessions.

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
| **Single-Pass LDS Coded AR + 4K FlashOverlap** | Both / `--fast` | Added `r4d_archk_wait_lds` + dynamic LDS `s_dec` (`vgpr=54–79, priv=0`, 2-WG/WGP co-resident), lowered coded & FlashOverlap thresholds (`2048`/`3072` tokens -> `+1,146` PF4K / `+1,869` PF16K in strict `0ULP`), and capped `wht6` `ar_hc_write` to `RAD_WHT6_HC_NB_CAP=24` during FlashOverlap (`-327 ms` `C=128` p95 TTFT) | `libr4d/r4d_ar_seq.h`, `libr4d/r4d_ar_oneshot_2rank_exact.hip`, `libr4d/r4d_ar_oneshot_2rank_wht6.hip`, `libr4d/r4d_ar_entry.hip`, `arch/qwen4exp_fp8/qwen4exp_fp8.cpp` |
| **Zero-LDS Sparse Attention** | Both | `VREG1` single-wave register-transpose BF16 paged attention (`h=256, gqa=8, bs=4`, `lds=0, priv=0`, extended to `q_len <= 16`) | `libr4d/r4d_attn_paged_h256_gqa8_bs4.hip`, `libr4d/r4d_attn_paged_gqa8.hip` |
| **RAM Embed + 12K Batch + Hybrid MTP / DFlash2** | All | `embedding-placement: ram` + `max-num-batched-tokens: 12288` + `prefill-span: 4` + clean 0-row built-in heuristics + lossless `draft-hybrid: on` + `RadixArk/Qwen4-35B-A3B-Dflash2` drafter | `deploy/qwen4-35b-a3b-r9700/configs/`, `arch/qwen4exp_fp8/qwen4_dflash2.h`, `core/sched/scheduler.{h,cpp}` |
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
cmake --build build --target radiance libr4d qwen4exp_fp8 libavx spechub rad-convert -j$(nproc)
```
*(No manual `.tune` cache install required — built-in R9700 kernel heuristics outperform legacy `.tune` files across both `--0ulp` and `--fast`!)*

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
# Strict bit-exact 0ULP lossless mode (0.000e+00 max logprob diff, ~2,016 tok/s @ C=128)
./deploy/qwen4-35b-a3b-r9700/scripts/run.sh --0ulp

# Production fast mode (default — vLLM/SGLang FP8 quality gate: KL=0.002389, 25/25 eval)
./deploy/qwen4-35b-a3b-r9700/scripts/run.sh --fast

# Peak short-context & C=1..64 throughput (DFlash2)
./deploy/qwen4-35b-a3b-r9700/scripts/run.sh --dflash2

# Optional runtime kernel override (e.g., Split-K MoE decode) without recompiling:
RAD_MOE_DEC_SK=4 ./deploy/qwen4-35b-a3b-r9700/scripts/run.sh --fast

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

# Run full zero-cache benchmark suite (0.6K -> 124K, 5 domains, C=1..128)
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
