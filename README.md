# Radiance 2.4.1 — Dual AMD R9700 (gfx1201) 0ULP Lossless Qwen4-35B-A3B Fork

A performance-tuned fork of [Radiance 2.4.1](https://codeberg.org/StillDeadcode/radiance) (Apache-2.0) focused on maximizing **decode**, **prefill**, and **high-concurrency (C=1..128)** throughput for **Qwen4-35B-A3B** on **dual AMD Radeon AI PRO R9700 (`gfx1201`, TP=2, PCIe 5.0 P2P)** while preserving **strict `0.000e+00 ULP` lossless equivalence** (exact BF16 KV cache, FP32 GDN state, exact TP wire, zero mismatches against the unoptimized oracle).

> Upstream Radiance documentation is preserved verbatim in [RADIANCE_UPSTREAM.md](RADIANCE_UPSTREAM.md).

---

## Hardware Setup (Reference Benchmarks)

- **GPUs:** 2× AMD Radeon AI PRO R9700 32 GB (64 GB total VRAM, RDNA 4 / `gfx1201`, PCIe 5.0 x8/x8 P2P)
- **CPU:** AMD Ryzen 9 9950X (16-Core / 32-Thread)
- **Motherboard:** ASRock X870 Taichi Creator
- **RAM:** 96 GB (2×48 GB) Corsair Vengeance DDR5-4800
- **OS / Stack:** Ubuntu 24.04.5 LTS, Linux 7.0.0, ROCm 7.2.4, Radiance 2.4.1 (TP=2)

---

## Benchmarks (Zero Prefix Cache · `0.000e+00 ULP` Oracle Verified)

### 1. Context-Length Scaling (`0.6K → 124K` Tokens)
- **Prefill:** Sustained **16.0K–17.4K tok/s** all the way to **124K tokens** (`0.29s` TTFT @ 4.4K, `1.02s` @ 17.6K, `4.16s` @ 70.9K, `7.32s` @ 124K).
- **Decode:** Flat long-context decode with **245 tok/s @ 124K context** (DFlash2) and **168 tok/s @ 124K** exact No-Spec (`-6.7%` vs short context).

![Context-Length Scaling](deploy/qwen4-35b-a3b-r9700/benchmarks/figures/fig1_context_scaling.png)

### 2. Multi-Session Concurrency (`C = 1 → 128`) & Pareto Frontier
- **DFlash2** leads `C=1..32` (**424 tok/s @ C=2**, **646 tok/s @ C=4**, **1,088 tok/s @ C=16**, **1,370 tok/s @ C=32**).
- **MTP-3** leads `C=64..128` (**1,535 tok/s @ C=64**, **1,739 agg gen tok/s / 10,381 total tok/s @ C=128**, keeping all 128 users above `21.8 tok/s/user`).

![Concurrency Scaling & Pareto Frontier](deploy/qwen4-35b-a3b-r9700/benchmarks/figures/fig2_concurrency_pareto.png)

### 3. Real-World Domain Decode (`TG256`, Zero Prefix Cache)
- **DFlash2 (5-domain mean `325 tok/s`, `1.80×`):** `411 tok/s` Math & Logic (`2.26×`), `328 tok/s` Python Code (`1.81×`), `326 tok/s` Structured JSON (`1.80×`), `283 tok/s` 4K Long-Context QA (`1.60×`), `276 tok/s` Technical Prose (`1.52×`).
- **MTP-3 (5-domain mean `291 tok/s`, `1.62×`):** `330 tok/s` Math & Logic, `305 tok/s` Structured JSON, `277 tok/s` 4K QA, `275 tok/s` Python Code, `270 tok/s` Technical Prose.

![Real-World Domain Decode](deploy/qwen4-35b-a3b-r9700/benchmarks/figures/fig3_domain_workloads.png)

### 4. End-to-End 0ULP Optimization Impact
![End-to-End 0ULP Optimization Impact](deploy/qwen4-35b-a3b-r9700/benchmarks/figures/fig4_optimization_impact.png)

---

## Key 0ULP Optimizations Included in This Fork

| Area | Change | Files |
|---|---|---|
| **Zero-LDS Sparse Attention** | `VREG1` single-wave register-transpose BF16 paged attention (`h=256, gqa=8, bs=4`, `lds=0, priv=0`) | `libr4d/r4d_attn_paged_h256_gqa8_bs4.hip`, `libr4d/r4d_attn_paged_gqa8.hip`, `libr4d/r4d_attn_decode_h256_gqa6.hip` |
| **Zero-Spill INT8 WMMA Prefill** | Eliminated in-loop scratch spills in `gemm_8a8_prefill_kernel<RB=0, SB=128>` | `libr4d/r4d_gemm_8a8_prefill.h` |
| **8-Wave Hyper-Connections** | Reduced `hc_down_pf2_nt17` to `189 VGPRs / priv=0` (+33% occupancy), fused `hc_read_bf16`, skipped dead `pq/ps` writes under `xrot` | `libr4d/r4d_hc_bf16.hip`, `arch/common/rad_block_hc.h` |
| **0ULP Lossless `bf16x12`** | Added bit-exact 12.25-bit `bf16x12` support for `LinearQ` (`ple_key`, `ple_value`, `qsa_qk`) and `hc_read_bf16x12` | `arch/common/rad_linear.h`, `libr4d/r4d_hc_bf16.hip`, `libr4d/r4d_fp8_layout.cpp`, `libr4d/r4d_rows.cpp` |
| **MoE `i8a8` Double-K & Batching** | Bit-exact `FK=256` Double-K (`64 <= T <= 1024`, `vgpr=186, priv=0`), 64-row `dmt=4` prefill tiles, tuned down-decode column grouping (`G2=96, G4=240, G8=512`) | `libr4d/r4d_moe.hip` |
| **4-Slice FlashOverlap + Coded AR** | Overlaps 4-slice TP=2 exact coded AllReduce (`ar_gather_inv` / `ar_hc_write`) with HC reads in attention & FFN | `arch/qwen4exp_fp8/qwen4exp_fp8.cpp`, `libr4d/r4d_ar_entry.hip`, `libr4d/r4d_ar_oneshot_2rank_exact.hip` |
| **DFlash2 Drafter + Gated Context Skip** | Wired `RadixArk/Qwen4-35B-A3B-Dflash2` (8-token block-diffusion drafter) and skipped DFlash2 context passes when `C > draft-max-lanes` with lossless `draft_lo` tracking | `arch/qwen4exp_fp8/qwen4_dflash2.h`, `core/sched/scheduler.{h,cpp}` |
| **Scheduler & Deployment** | `busy-prefill-chunk: off` for full-batch prompt ingestion + reproducible R9700 OverDrive SMU commit order (`gpu-tune.sh`) | `deploy/qwen4-35b-a3b-r9700/` |

---

## Quick Start

### 1. Prerequisites
- Dual AMD RDNA 4 (`gfx1201`) GPUs with ROCm 7.x (`hipcc`, CMake, Ninja/Make)
- Recommended Linux kernel parameters in `/etc/default/grub` (`GRUB_CMDLINE_LINUX_DEFAULT`):
  ```text
  iommu=pt amdgpu.ppfeaturemask=0xfff7ffff pcie_aspm=off
  ```
  Then run `sudo update-grub && sudo reboot`.

### 2. Clone & Build
```bash
git clone https://github.com/machddev/radiance-r9700-qwen4.git
cd radiance-r9700-qwen4

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DRAD_GPU_TARGETS=gfx1201
cmake --build build --target radiance libr4d libavx spechub rad-convert -j$(nproc)
```

### 3. Convert Model Weights to `.rad`
Download `Qwen/Qwen4-35B-A3B-FP8` (and optionally `RadixArk/Qwen4-35B-A3B-Dflash2`) into `./models/`, then convert using the provided 0ULP recipes:

```bash
mkdir -p models

# Option A: Production Hybrid 0ULP bf16x12 + MTP-3 (best overall & C=64..128)
RADIANCE_HOME=$PWD/build/radiance_home \
./build/bin/rad-convert ./models/Qwen4-35B-A3B-FP8 \
  -o ./models/qwen4-35b-a3b-iq8r-opt.rad \
  --recipe ./deploy/qwen4-35b-a3b-r9700/recipes/qwen4-35b-a3b-iq8r-opt.recipe \
  --max-ctx 131072 --no-error

# Option B (Optional): DFlash2 8-token block-diffusion drafter (best single-stream & C=1..32)
RADIANCE_HOME=$PWD/build/radiance_home \
./build/bin/rad-convert ./models/Qwen4-35B-A3B-FP8 \
  --draft-model ./models/Qwen4-35B-A3B-Dflash2 \
  -o ./models/qwen4-35b-a3b-iq8r-dflash2.rad \
  --recipe ./deploy/qwen4-35b-a3b-r9700/recipes/qwen4-35b-a3b-iq8r-dflash2.recipe \
  --max-ctx 131072 --no-error
```

### 4. Optional: R9700 OverDrive Tuning (`330 W`, `-70 mV`, `1380 MHz MCLK`)
On RDNA 4 (`amdgpu`), closing the last DRM fd resets live MCLK back to `1258 MHz`, and writing `power1_cap` *after* `pp_od_clk_voltage` also resets MCLK. The included script applies the verified SMU commit order automatically:

```bash
sudo install -m 755 deploy/qwen4-35b-a3b-r9700/scripts/gpu-tune.sh /usr/local/sbin/gpu-tune.sh
```
*(Optional: allow passwordless execution via `/etc/sudoers.d/gpu-tune` so `run.sh` re-applies it automatically after server startup. Adjust `OD_OFFSET`, `OD_MCLK`, and `OD_CAP_UW` for your silicon and cooling.)*

### 5. Run & Stop the OpenAI-Compatible Server
```bash
# Start (default MTP-3 config, binds 0.0.0.0:8012)
./deploy/qwen4-35b-a3b-r9700/scripts/run.sh

# Or start with DFlash2
CONFIG=$PWD/deploy/qwen4-35b-a3b-r9700/configs/tp2-dflash2.yaml \
  ./deploy/qwen4-35b-a3b-r9700/scripts/run.sh

# Stop
./deploy/qwen4-35b-a3b-r9700/scripts/stop.sh
```

Connect any OpenAI-compatible client to:
- **Base URL:** `http://<host>:8012/v1`
- **Model:** `Qwen/Qwen4-35B-A3B`
- **API Key:** not required

### 6. Reproduce Benchmarks & Figures
```bash
# Run full zero-cache benchmark suite against the running server
python3 deploy/qwen4-35b-a3b-r9700/benchmarks/bench_suite.py \
  --url http://127.0.0.1:8012/v1/chat/completions \
  --model Qwen/Qwen4-35B-A3B \
  --mode mtp3 \
  --out deploy/qwen4-35b-a3b-r9700/benchmarks/data/mtp3.json

# Regenerate all 4 publication-grade 300-DPI figures
python3 deploy/qwen4-35b-a3b-r9700/benchmarks/generate_figures.py
```

---

## License & Attribution

Licensed under the **Apache License 2.0** (see [LICENSE](LICENSE)). Built on [Radiance](https://codeberg.org/StillDeadcode/radiance) by StillDeadcode.
