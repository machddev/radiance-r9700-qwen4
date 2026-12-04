# Radiance 2.4.1 — Dual AMD R9700 (gfx1201) Qwen4-35B-A3B Fork

A performance-tuned fork of [Radiance 2.4.1](https://codeberg.org/StillDeadcode/radiance) (Apache-2.0) built to push **Qwen/Qwen4-35B-A3B** to the bare-metal hardware ceiling on **dual AMD Radeon AI PRO R9700 (`gfx1201`, TP=2, PCIe 5.0 P2P)** with a **single compiled binary** supporting instant CLI switching (zero recompile) between:

- **`./run.sh --fast`** *(default, alias `--vllm-mode`)* — **vLLM / SGLang FP8-grade production mode**: `2,019 agg gen tok/s` (`12,069 total tok/s`) @ `C=128` (`2.52×` stock baseline), **`18.2K tok/s`** prefill (`0.97s` TTFT @ `17.6K`), **`250.5 tok/s`** decode @ `124K` context, verified at **`mean_kl = 0.003065 <= 0.005`** (`0.000000` KL on all short prompts, `100%` prefix match, `25/25` eval with `0` regressions), lossless BF16 KV cache, and FP32 GDN state.
- **`./run.sh --0ulp`** *(aliases `--strict-0ulp`, `--lossless`)* — **Strict bit-exact `0.000e+00 ULP` lossless mode**: exact TP wire, `RAD_FAST_MODE=0`, literal `0.000e+00` max logprob diff (`mismatches=[]`) against the unoptimized oracle.
- **`./run.sh --dflash2`** — **Peak single-stream short-context chat** via `RadixArk/Qwen4-35B-A3B-Dflash2` (`325 tok/s` 5-domain mean, **`411 tok/s`** Math & Logic, `336–376 tok/s` short decode).

> Upstream Radiance documentation is preserved verbatim in [RADIANCE_UPSTREAM.md](RADIANCE_UPSTREAM.md).

---

## Headline Comparison (Dual R9700 · `1384 MHz` MCLK · Zero Prefix Cache)

| Metric | Stock Baseline | `./run.sh --0ulp` *(Strict 0ULP)* | `./run.sh --fast` *(vLLM/SGLang FP8)* | `--fast` vs. Baseline |
|---|---:|---:|---:|---:|
| **Decode Short** | 157.8 tok/s | 298.7 tok/s | **304.7 tok/s** *(DF2: 336–411)* | **1.93×** *(DF2: 2.60×)* |
| **Decode @ 124K Context** | — | 168.1 tok/s | **250.5 tok/s** | **84% peak retention @ 124K** |
| **Prefill 4.4K (TTFT)** | 13.1K tok/s (0.36s) | 15.3K tok/s (0.29s) | **17.0K–17.4K tok/s (0.26s)** | **1.33×** |
| **Prefill 17.6K (TTFT)** | 13.0K tok/s (1.45s) | 16.1K tok/s (1.10s) | **18.2K tok/s (0.97s)** | **1.40×** *(sub-second 18K!)* |
| **Prefill 124K (TTFT)** | — | 16.9K tok/s (7.32s) | **17.1K tok/s (7.24s)** | Sustained to 124K |
| **C=16 Aggregate Gen** | 777.2 tok/s | 1,068.5 tok/s | **1,096.3 tok/s** *(91.0 tok/s/u)* | **1.41×** |
| **C=32 Aggregate Gen** | 777.5 tok/s | 1,305.5 tok/s | **1,416.8 tok/s** *(60.5 tok/s/u)* | **1.82×** |
| **C=64 Aggregate Gen** | 790.5 tok/s | 1,534.8 tok/s | **1,732.6 tok/s** *(37.6 tok/s/u)* | **2.19×** |
| **C=128 Aggregate Gen** | 802.7 tok/s | 1,738.9 tok/s | **2,018.9 tok/s** *(22.8 tok/s/u)* | **2.52×** |
| **C=128 Total Throughput** | 4,768 tok/s | 10,381 tok/s | **12,069 tok/s** *(p95 TTFT 4.23s)* | **2.53×** (`-26%` p95 TTFT) |
| **Quality / Oracle Gate** | Ref (`0ULP`) | **`0.000e+00 ULP`** (`0` mismatches) | **`KL=0.003065 ≤ 0.005`**, **`25/25` eval** | `0.000000` KL on short prompts |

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
- **`--fast` Prefill:** Peaks at **18,230 tok/s** (`0.968s` TTFT @ `17.6K`), holding **17,136 tok/s** all the way to **`124,070` tokens** (`7.24s` TTFT).
- **`--fast` Decode:** Sustained **`281 tok/s` @ 4.4K**, **`268 tok/s` @ 35K**, and **`250.5 tok/s` @ 124K** with lossless BF16 KV cache and FP32 GDN state.

![Context-Length Scaling](deploy/qwen4-35b-a3b-r9700/benchmarks/figures/fig1_context_scaling.png)

### 2. Multi-Session Concurrency (`C = 1 → 128`) & Pareto Frontier
- **`--fast` MTP-3** pushes the entire serving Pareto envelope outward from **`C=16` through `C=128`**: **`1,096 tok/s` @ C=16**, **`1,417 tok/s` @ C=32**, **`1,733 tok/s` @ C=64**, and **`2,019 agg gen tok/s` (`12,069 total tok/s`) @ C=128** while keeping all 128 simultaneous users above **`22.8 tok/s/user`**.
- **DFlash2 (`--dflash2`)** remains king for low-concurrency chat (`C=2..8`: **`424 tok/s` @ C=2**, **`646 tok/s` @ C=4**).

![Concurrency Scaling & Pareto Frontier](deploy/qwen4-35b-a3b-r9700/benchmarks/figures/fig2_concurrency_pareto.png)

### 3. Real-World Domain Decode (`TG256`, Zero Prefix Cache)
- **DFlash2 (5-domain mean `325 tok/s`, `1.80×`):** `411 tok/s` Math & Logic (`2.26×`), `328 tok/s` Python Code (`1.81×`), `326 tok/s` Structured JSON (`1.80×`), `283 tok/s` 4K QA, `276 tok/s` Technical Prose.
- **`--fast` MTP-3 (5-domain mean `295 tok/s`, `1.64×`):** `321 tok/s` Math & Logic, `298 tok/s` Python Code, `298 tok/s` Structured JSON, **`284 tok/s` 4K QA**, `275 tok/s` Technical Prose.

![Real-World Domain Decode](deploy/qwen4-35b-a3b-r9700/benchmarks/figures/fig3_domain_workloads.png)

### 4. End-to-End 3-Way Optimization Impact (Baseline vs. `--0ulp` vs. `--fast`)
![End-to-End Optimization Impact](deploy/qwen4-35b-a3b-r9700/benchmarks/figures/fig4_optimization_impact.png)

### 5. Quality–Throughput Pareto Frontier & Empirical Ablations
Every fast-mode knob was gated against a strict **vLLM / SGLang FP8 production standard** (`mean_kl ≤ 0.005`, `25/25` math/code/reasoning eval with `0` regressions, and `≥ 8-bit` weights & KV cache). Knobs that breached KL or regressed speed (`e4m3` HC, `i8` KV cache, `f16` GDN state, `deterministic: false`, `G8_USEL` tiled QSA, `MOE_PF_FK256`) were empirically rejected, while **RAM embedding + 12,288-token batching**, **fused `wht6 ≥ 384 KB` + FlashOverlap**, and a **clean 25-row deterministic fast `.tune` cache** delivered all the gains cleanly inside the gate.

![Quality-Throughput Pareto & Empirical Ablations](deploy/qwen4-35b-a3b-r9700/benchmarks/figures/fig5_quality_pareto_ablation.png)

### 6. Production Tail Latency (`p95 TTFT`) & Total System Throughput
Combining RAM-hosted embeddings (`485 MiB/card` freed for a `4.04 GiB` activation arena with 100% resident experts), `12,288`-token batching, and `wht6 ≥ 384 KB` cuts `C=128` **p95 TTFT by 26% (`5.75s → 4.23s`)** while driving **12,069 total tok/s** across 128 concurrent sessions.

![Tail Latency & Total Throughput Scaling](deploy/qwen4-35b-a3b-r9700/benchmarks/figures/fig6_latency_ttft_scaling.png)

---

## Key Engine & Kernel Optimizations in This Fork

| Area | Mode | Change | Files |
|---|---|---|---|
| **Zero-LDS Sparse Attention** | Both | `VREG1` single-wave register-transpose BF16 paged attention (`h=256, gqa=8, bs=4`, `lds=0, priv=0`, extended to `q_len <= 16`) | `libr4d/r4d_attn_paged_h256_gqa8_bs4.hip`, `libr4d/r4d_attn_paged_gqa8.hip`, `libr4d/r4d_rows.cpp` |
| **Zero-Spill INT8 WMMA Prefill** | Both | Eliminated in-loop scratch spills in `gemm_8a8_prefill_kernel<RB=0, SB=128>` | `libr4d/r4d_gemm_8a8_prefill.h` |
| **8-Wave Hyper-Connections** | Both | Reduced `hc_down_pf2_nt17` to `189 VGPRs / priv=0` (+33% occupancy), fused `hc_read_bf16`, skipped dead `pq/ps` writes under `xrot` | `libr4d/r4d_hc_bf16.hip`, `arch/common/rad_block_hc.h` |
| **0ULP Lossless `bf16x12`** | Both | Added bit-exact 12.25-bit `bf16x12` support for `LinearQ` (`ple_key`, `ple_value`, `qsa_qk`) and `hc_read_bf16x12` | `arch/common/rad_linear.h`, `libr4d/r4d_hc_bf16.hip`, `libr4d/r4d_fp8_layout.cpp`, `libr4d/r4d_rows.cpp` |
| **4-Slice FlashOverlap + Coded / `wht6` AR** | Both / `--fast` | Overlaps 4-slice TP=2 AllReduce (`ar_gather_inv` / `ar_hc_write`) with HC reads in attention & FFN; added `pre_inv`/`BY_INV` support for `wht6 ≥ 384 KB` (`579 µs` vs `1,383 µs` exact) | `arch/qwen4exp_fp8/qwen4exp_fp8.cpp`, `arch/common/rad_block_hc.h`, `libr4d/r4d_ar_entry.hip`, `libr4d/r4d_ar_oneshot_2rank_exact.hip`, `libr4d/r4d_ar_oneshot_2rank_wht6.hip` |
| **MoE `i8a8` Double-K + Runtime Split-K** | Both / Opt-in | Bit-exact `FK=256` Double-K (`64 <= T <= 1024`, `vgpr=186, priv=0`), 64-row `dmt=4` prefill tiles, plus runtime-gated `RAD_MOE_DEC_SK` Split-K decode path (`0` when `RAD_FAST_MODE=0`) | `libr4d/r4d_moe.hip` |
| **RAM Embedding + 12K Batch + Dual Tune** | `--fast` | `embedding-placement: ram` + `max-num-batched-tokens: 12288` keeps 100% of experts resident in VRAM (`9.45 GiB` BF16 KV) with a separate clean 25-row fast `.tune` cache (`radiance_home_fast`) | `deploy/qwen4-35b-a3b-r9700/configs/tp2-fast.yaml`, `deploy/qwen4-35b-a3b-r9700/tune/` |
| **DFlash2 Drafter + Gated Context Skip** | `--dflash2` | Wired `RadixArk/Qwen4-35B-A3B-Dflash2` (block-diffusion drafter) + lossless `draft_lo` tracking when `C > draft-max-lanes` | `arch/qwen4exp_fp8/qwen4_dflash2.h`, `core/sched/scheduler.{h,cpp}` |
| **Hardware Floor & PCIe P2P** | Both | Reproducible R9700 OverDrive SMU commit order (`-80 mV`, `1385 MHz` MCLK, `330 W`) + dynamic upstream PCIe ACS disable (`gpu-tune.sh`) | `deploy/qwen4-35b-a3b-r9700/scripts/gpu-tune.sh` |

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
cmake --build build --target radiance libr4d libavx spechub rad-convert -j$(nproc)
```

*(Optional)* Install the pre-tuned R9700 `.tune` caches (the `--0ulp` cache stays strictly bit-exact; `run.sh --fast` automatically populates `build/radiance_home_fast` from `tune/fast/` on first run):
```bash
mkdir -p build/radiance_home/tune
cp deploy/qwen4-35b-a3b-r9700/tune/0ulp/gfx1201-x2-AMD_Radeon_Graphics.tune \
   build/radiance_home/tune/
```

### 3. Convert Model Weights to `.rad`
Download `Qwen/Qwen4-35B-A3B-FP8` (and optionally `RadixArk/Qwen4-35B-A3B-Dflash2`) into `./models/`, then convert once using the lossless recipes (the same `qwen4-35b-a3b-iq8r-opt.rad` container serves both `--fast` and `--0ulp`!):

```bash
mkdir -p models

# Production container (used by BOTH --fast and --0ulp)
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
# Production fast mode (default — vLLM/SGLang FP8 quality gate: KL=0.003065, 25/25 eval)
./deploy/qwen4-35b-a3b-r9700/scripts/run.sh --fast

# Strict bit-exact 0ULP lossless mode (0.000e+00 max logprob diff vs oracle)
./deploy/qwen4-35b-a3b-r9700/scripts/run.sh --0ulp

# Peak single-stream short-context chat (DFlash2)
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
  --mode fast_mtp3 \
  --out deploy/qwen4-35b-a3b-r9700/benchmarks/data/fast_mtp3.json

# Regenerate all 6 publication-grade 300-DPI figures
python3 deploy/qwen4-35b-a3b-r9700/benchmarks/generate_figures.py
```

---

## License & Attribution

Licensed under the **Apache License 2.0** (see [LICENSE](LICENSE)). Built on [Radiance](https://codeberg.org/StillDeadcode/radiance) by StillDeadcode.
