#!/usr/bin/env python3
"""Generate publication-grade (300 DPI) benchmark figures for Qwen4-35B-A3B on 2x AMD R9700.

Produces 6 figures in ./figures/:
  fig1_context_scaling.png         — Prefill & Decode scaling from 0.6K to 124K tokens (4 modes)
  fig2_concurrency_pareto.png      — C=1..128 aggregate throughput & throughput-latency Pareto frontier
  fig3_domain_workloads.png        — Real-world 5-domain single-stream decode throughput
  fig4_optimization_impact.png     — Baseline vs --0ulp vs --fast vs --dflash2 speedup comparison
  fig5_quality_pareto_ablation.png — Quality vs throughput Pareto (KL<=0.005 gate) & ablation waterfall
  fig6_latency_ttft_scaling.png    — p95 TTFT tail latency & total system throughput across C=1..128 and 124K ctx
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FIGS = ROOT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

# Load benchmark JSONs
mtp3      = json.loads((DATA / "mtp3.json").read_text())
fast_mtp3 = json.loads((DATA / "fast_mtp3.json").read_text())
nospec    = json.loads((DATA / "nospec.json").read_text())
dflash2   = json.loads((DATA / "dflash2.json").read_text())
base      = json.loads((DATA / "00_baseline.json").read_text())
final_0u  = json.loads((DATA / "20b_final_production_mtp3.json").read_text())
final_fst = json.loads((DATA / "final_fast_vllm.json").read_text())
final_df2 = json.loads((DATA / "15h_df2_gated32.json").read_text())
qg_fast   = json.loads((DATA / "final_fast_quality.json").read_text())

# Publication styling (MLSys / OSDI / NeurIPS inspired)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.labelweight": "semibold",
    "axes.edgecolor": "#3A414D",
    "axes.linewidth": 0.85,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "xtick.color": "#2A303B",
    "ytick.color": "#2A303B",
    "text.color": "#1A1D23",
    "legend.fontsize": 8.4,
    "legend.frameon": True,
    "legend.facecolor": "#FFFFFF",
    "legend.edgecolor": "#D5DBE3",
    "legend.framealpha": 0.96,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
    "savefig.dpi": 300,
})

C_BASE   = "#8E9AAF"  # Muted slate (stock baseline)
C_NOSPEC = "#2B5B84"  # Steel blue (exact 0ULP no-spec)
C_MTP3   = "#D95F02"  # Vermilion orange (MTP-3 strict 0ULP)
C_DF2    = "#009E73"  # Emerald teal (DFlash2 lossless)
C_FAST   = "#7B2CBF"  # Vivid royal violet (--fast vLLM/SGLang FP8-grade)
C_REJECT = "#C83E3B"  # Crimson (rejected by quality/speed gate)
C_PASS   = "#1E8E5A"  # Deep green (verified winner)
GRID_CLR = "#E3E7EE"


def style_ax(ax, ygrid=True, xgrid=False):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    if ygrid:
        ax.yaxis.grid(True, linestyle="--", linewidth=0.7, color=GRID_CLR)
    if xgrid:
        ax.xaxis.grid(True, linestyle="--", linewidth=0.7, color=GRID_CLR)
    ax.tick_params(direction="out", length=4, width=0.8)


# =============================================================================
# FIGURE 1: Context-Length Scaling (0.6K -> 124K Tokens, 4 Modes)
# =============================================================================
def make_fig1():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.3))
    fig.subplots_adjust(left=0.068, right=0.978, top=0.81, bottom=0.145, wspace=0.22)

    series = [
        ("No-Spec (Exact 0ULP)",        nospec["context_scaling"],    C_NOSPEC, "o", "--", 1.9),
        ("MTP-3 (--0ulp Lossless)",     mtp3["context_scaling"],      C_MTP3,   "s", "-",  2.1),
        ("DFlash2 (--0ulp Lossless)",   dflash2["context_scaling"],   C_DF2,    "^", "-",  2.1),
        ("MTP-3 (--fast, KL=0.0031)",   fast_mtp3["context_scaling"], C_FAST,   "D", "-",  2.6),
    ]

    pts = [e["prompt_tokens"] for e in fast_mtp3["context_scaling"]]
    x_labels = [f"{p/1000:.1f}K" if p < 10000 else f"{round(p/1000)}K" for p in pts]
    x_labels[0] = "0.6K"

    # Panel (a): Prefill Throughput
    for label, rows, col, mk, ls, lw in series:
        xs = [r["prompt_tokens"] for r in rows]
        ys = [r["prefill_tok_s"] / 1000.0 for r in rows]
        ax1.plot(xs, ys, label=label, color=col, marker=mk, linestyle=ls,
                 linewidth=lw, markersize=6.0, markeredgecolor="#FFFFFF", markeredgewidth=0.7)

    f_rows = fast_mtp3["context_scaling"]
    ttft_idxs = [3, 4, 5, 6, 7, 8]  # 4.4K, 8.8K, 17.6K, 35.3K, 70.9K, 124K
    offsets_pp = {
        3: (-8,  18),
        4: (-2,  16),
        5: ( 2,  16),
        6: ( 0,  17),
        7: (-10, 18),
        8: (-8, -24),
    }
    for idx in ttft_idxs:
        r = f_rows[idx]
        ox, oy = offsets_pp[idx]
        ax1.annotate(
            f"{r['prefill_tok_s']/1000:.1f}K\n({r['ttft_s']:.2f}s)",
            xy=(r["prompt_tokens"], r["prefill_tok_s"] / 1000.0),
            xytext=(ox, oy), textcoords="offset points",
            ha="center", va="center", fontsize=7.3, color="#3C096C",
            fontweight="semibold",
            bbox=dict(boxstyle="round,pad=0.18", fc="#F7F0FC", ec=C_FAST, lw=0.6, alpha=0.94),
        )

    ax1.set_xscale("log", base=2)
    ax1.set_xticks(pts)
    ax1.set_xticklabels(x_labels)
    ax1.xaxis.set_minor_locator(mticker.NullLocator())
    ax1.set_ylim(5.5, 21.8)
    ax1.set_xlabel("Prompt Length (tokens, zero prefix cache)")
    ax1.set_ylabel("Prompt Processing Throughput (k tok/s)")
    ax1.set_title("(a) Prefill Throughput & TTFT Scaling", loc="left", pad=9)
    ax1.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0fK"))
    style_ax(ax1, ygrid=True, xgrid=True)
    ax1.legend(loc="lower right", frameon=True)

    # Panel (b): Decode Throughput
    for label, rows, col, mk, ls, lw in series:
        xs = [r["prompt_tokens"] for r in rows]
        ys = [r["decode_tok_s"] for r in rows]
        ax2.plot(xs, ys, label=label, color=col, marker=mk, linestyle=ls,
                 linewidth=lw, markersize=6.0, markeredgecolor="#FFFFFF", markeredgewidth=0.7)

    df_rows = dflash2["context_scaling"]
    ns_rows = nospec["context_scaling"]
    ax2.annotate(f"{df_rows[1]['decode_tok_s']:.0f} tok/s\n(DFlash2 peak)",
                 xy=(df_rows[1]["prompt_tokens"], df_rows[1]["decode_tok_s"]),
                 xytext=(10, 6), textcoords="offset points", ha="left",
                 fontsize=7.9, fontweight="bold", color=C_DF2)
    ax2.annotate(f"{f_rows[2]['decode_tok_s']:.0f} tok/s\n(--fast peak)",
                 xy=(f_rows[2]["prompt_tokens"], f_rows[2]["decode_tok_s"]),
                 xytext=(34, 18), textcoords="offset points", ha="left",
                 fontsize=7.8, fontweight="bold", color=C_FAST,
                 arrowprops=dict(arrowstyle="-", color=C_FAST, lw=0.75))
    ax2.annotate(f"{f_rows[-1]['decode_tok_s']:.0f} tok/s\n(--fast @ 124K)",
                 xy=(f_rows[-1]["prompt_tokens"], f_rows[-1]["decode_tok_s"]),
                 xytext=(-14, 28), textcoords="offset points", ha="right",
                 fontsize=8.0, fontweight="bold", color=C_FAST,
                 arrowprops=dict(arrowstyle="-", color=C_FAST, lw=0.85))
    ax2.annotate(f"{ns_rows[-1]['decode_tok_s']:.0f} tok/s\n(No-Spec @ 124K)",
                 xy=(ns_rows[-1]["prompt_tokens"], ns_rows[-1]["decode_tok_s"]),
                 xytext=(-18, -26), textcoords="offset points", ha="right",
                 fontsize=7.7, fontweight="semibold", color=C_NOSPEC,
                 arrowprops=dict(arrowstyle="-", color=C_NOSPEC, lw=0.8))

    ax2.set_xscale("log", base=2)
    ax2.set_xticks(pts)
    ax2.set_xticklabels(x_labels)
    ax2.xaxis.set_minor_locator(mticker.NullLocator())
    ax2.set_ylim(120, 385)
    ax2.set_xlabel("Prompt Length (tokens, zero prefix cache)")
    ax2.set_ylabel("Decode Throughput (tok/s, post-TTFT)")
    ax2.set_title("(b) Single-Stream Decode Throughput (TG192)", loc="left", pad=9)
    style_ax(ax2, ygrid=True, xgrid=True)
    ax2.legend(loc="lower left", frameon=True)

    fig.suptitle("Qwen4-35B-A3B Context-Length Scaling (0.6K to 124K Tokens)",
                 fontsize=13.5, fontweight="bold", y=0.955)
    fig.text(0.5, 0.892,
             "2× AMD Radeon AI PRO R9700 (TP=2, 1384 MHz MCLK) · Radiance 2.4.1 · BF16 KV / FP32 GDN · Peak 18.2K tok/s Prefill (0.97s @ 17.6K) & 250.5 tok/s @ 124K",
             ha="center", fontsize=8.8, color="#525B6B")

    out = FIGS / "fig1_context_scaling.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


# =============================================================================
# FIGURE 2: Concurrency Scaling (C=1..128) & Throughput-Latency Pareto Frontier
# =============================================================================
def make_fig2():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.3))
    fig.subplots_adjust(left=0.072, right=0.978, top=0.81, bottom=0.145, wspace=0.22)

    levels = [1, 2, 4, 8, 16, 32, 64, 128]
    x_pos = np.arange(len(levels))

    y_base   = [base["concurrency"][f"c{c}"]["agg_gen_tok_s"] for c in levels]
    y_nospec = [nospec["concurrency"][f"c{c}"]["agg_gen_tok_s"] for c in levels]
    y_mtp3   = [mtp3["concurrency"][f"c{c}"]["agg_gen_tok_s"] for c in levels]
    y_df2    = [dflash2["concurrency"][f"c{c}"]["agg_gen_tok_s"] for c in levels]
    y_fast   = [fast_mtp3["concurrency"][f"c{c}"]["agg_gen_tok_s"] for c in levels]

    ax1.plot(x_pos, y_base,   label="Stock Baseline (No-Spec)",    color=C_BASE,   marker="d", ls=":",  lw=1.8, ms=5.2, mec="#FFF", mew=0.6)
    ax1.plot(x_pos, y_nospec, label="Optimized No-Spec (0ULP)",    color=C_NOSPEC, marker="o", ls="--", lw=1.9, ms=5.6, mec="#FFF", mew=0.6)
    ax1.plot(x_pos, y_df2,    label="DFlash2 (0ULP, Gated C>32)",  color=C_DF2,    marker="^", ls="-",  lw=2.1, ms=6.0, mec="#FFF", mew=0.7)
    ax1.plot(x_pos, y_mtp3,   label="MTP-3 (--0ulp Lossless)",     color=C_MTP3,   marker="s", ls="-",  lw=2.1, ms=5.8, mec="#FFF", mew=0.7)
    ax1.plot(x_pos, y_fast,   label="MTP-3 (--fast, KL=0.0031)",   color=C_FAST,   marker="D", ls="-",  lw=2.7, ms=6.4, mec="#FFF", mew=0.8)

    ax1.axvspan(0.5, 3.6, color=C_DF2, alpha=0.05)
    ax1.axvspan(3.6, 7.35, color=C_FAST, alpha=0.055)
    ax1.text(2.05, 75, "DFlash2 leads C=2–8", ha="center", va="bottom",
             fontsize=7.9, color=C_DF2, fontweight="semibold")
    ax1.text(5.48, 75, "--fast MTP-3 leads C=16–128", ha="center", va="bottom",
             fontsize=7.9, color=C_FAST, fontweight="semibold")

    ax1.annotate(f"{y_fast[-1]:,.0f} tok/s\n(2.52× baseline)",
                 xy=(7, y_fast[-1]), xytext=(-18, 12), textcoords="offset points",
                 ha="right", fontsize=8.3, fontweight="bold", color=C_FAST,
                 arrowprops=dict(arrowstyle="-", color=C_FAST, lw=0.85))
    ax1.annotate(f"{y_mtp3[-1]:,.0f}\n(--0ulp)",
                 xy=(7, y_mtp3[-1]), xytext=(6, -2), textcoords="offset points",
                 ha="left", va="center", fontsize=7.8, fontweight="bold", color=C_MTP3)
    ax1.annotate(f"{y_fast[5]:,.0f}", xy=(5, y_fast[5]), xytext=(-8, 10), textcoords="offset points",
                 ha="center", fontsize=8.0, fontweight="bold", color=C_FAST)
    ax1.annotate(f"{y_base[-1]:,.0f}", xy=(7, y_base[-1]), xytext=(6, 0), textcoords="offset points",
                 ha="left", va="center", fontsize=7.8, fontweight="semibold", color="#647082")

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([str(c) for c in levels])
    ax1.set_ylim(0, 2320)
    ax1.set_xlim(-0.3, 7.95)
    ax1.set_xlabel("Concurrent Sessions (C)")
    ax1.set_ylabel("Aggregate Output Throughput (tok/s)")
    ax1.set_title("(a) Aggregate Generation Throughput Scaling", loc="left", pad=9)
    style_ax(ax1, ygrid=True, xgrid=False)
    ax1.legend(loc="upper left", frameon=True)

    # Panel (b): Pareto Frontier
    u_nospec = [nospec["concurrency"][f"c{c}"]["median_user_tok_s"] for c in levels]
    u_mtp3   = [mtp3["concurrency"][f"c{c}"]["median_user_tok_s"] for c in levels]
    u_df2    = [dflash2["concurrency"][f"c{c}"]["median_user_tok_s"] for c in levels]
    u_fast   = [fast_mtp3["concurrency"][f"c{c}"]["median_user_tok_s"] for c in levels]
    u_base   = [base["concurrency"][f"c{c}"]["median_req_tok_s"] for c in levels]

    ax2.plot(y_base,   u_base,   label="Stock Baseline",         color=C_BASE,   marker="d", ls=":",  lw=1.7, ms=5.0, mec="#FFF", mew=0.6)
    ax2.plot(y_nospec, u_nospec, label="Optimized No-Spec",      color=C_NOSPEC, marker="o", ls="--", lw=1.9, ms=5.5, mec="#FFF", mew=0.6)
    ax2.plot(y_df2,    u_df2,    label="DFlash2 (0ULP)",         color=C_DF2,    marker="^", ls="-",  lw=2.1, ms=6.0, mec="#FFF", mew=0.7)
    ax2.plot(y_mtp3,   u_mtp3,   label="MTP-3 (--0ulp)",         color=C_MTP3,   marker="s", ls="-",  lw=2.1, ms=5.8, mec="#FFF", mew=0.7)
    ax2.plot(y_fast,   u_fast,   label="MTP-3 (--fast)",         color=C_FAST,   marker="D", ls="-",  lw=2.7, ms=6.4, mec="#FFF", mew=0.8)

    ax2.axhline(20, color="#A83232", linestyle=":", linewidth=1.1, alpha=0.75)
    ax2.text(130, 25, "20 tok/s interactive reading threshold", fontsize=7.7, color="#A83232", style="italic")

    ax2.annotate("C=1", xy=(y_fast[0], u_fast[0]), xytext=(6, 7), textcoords="offset points",
                 fontsize=7.6, color=C_FAST, fontweight="bold")
    ax2.annotate("C=4", xy=(y_df2[2], u_df2[2]), xytext=(8, 7), textcoords="offset points",
                 fontsize=7.6, color=C_DF2, fontweight="bold")
    ax2.annotate("C=16", xy=(y_fast[4], u_fast[4]), xytext=(8, 8), textcoords="offset points",
                 fontsize=7.6, color=C_FAST, fontweight="bold")
    ax2.annotate("C=32", xy=(y_fast[5], u_fast[5]), xytext=(6, 12), textcoords="offset points",
                 fontsize=7.6, color=C_FAST, fontweight="bold")
    ax2.annotate("C=64", xy=(y_fast[6], u_fast[6]), xytext=(-4, 24), textcoords="offset points",
                 ha="center", fontsize=7.6, color=C_FAST, fontweight="bold",
                 arrowprops=dict(arrowstyle="-", color=C_FAST, lw=0.75))
    ax2.annotate("C=128\n(2,019 tok/s,\n22.8 tok/s/u)", xy=(y_fast[7], u_fast[7]), xytext=(-12, 42),
                 textcoords="offset points", ha="center", fontsize=7.6, color=C_FAST, fontweight="bold",
                 arrowprops=dict(arrowstyle="-", color=C_FAST, lw=0.75))

    ax2.set_xlim(80, 2180)
    ax2.set_ylim(0, 335)
    ax2.set_xlabel("Aggregate Output Throughput (tok/s)")
    ax2.set_ylabel("Per-User Decode Speed (median tok/s/user)")
    ax2.set_title("(b) Throughput–Latency Pareto Frontier (Upper-Right is Better)", loc="left", pad=9)
    style_ax(ax2, ygrid=True, xgrid=True)
    ax2.legend(loc="upper right", frameon=True)

    fig.suptitle("Multi-User Serving Throughput & Pareto Frontier (C = 1 to 128 Sessions)",
                 fontsize=13.5, fontweight="bold", y=0.955)
    fig.text(0.5, 0.892,
             "512+ Unique Prompt Tokens & 128 Output Tokens / Request · Zero Prefix Cache · 2,019 Gen / 12,069 Total tok/s Peak @ C=128 (--fast)",
             ha="center", fontsize=8.8, color="#525B6B")

    out = FIGS / "fig2_concurrency_pareto.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


# =============================================================================
# FIGURE 3: Real-World Workload Domain Decode Throughput (4 Modes)
# =============================================================================
def make_fig3():
    fig, ax = plt.subplots(figsize=(12.2, 5.3))
    fig.subplots_adjust(left=0.072, right=0.975, top=0.80, bottom=0.155)

    order = ["Math & Logic", "Code (Python)", "Structured JSON", "Long-Context 4K", "Technical Prose"]
    v_ns   = [nospec["domains"][k]["decode_tok_s"] for k in order]
    v_mtp  = [mtp3["domains"][k]["decode_tok_s"] for k in order]
    v_fast = [fast_mtp3["domains"][k]["decode_tok_s"] for k in order]
    v_df2  = [dflash2["domains"][k]["decode_tok_s"] for k in order]

    labels = order + ["5-Domain\nMean"]
    for arr in (v_ns, v_mtp, v_fast, v_df2):
        arr.append(float(np.mean(arr)))

    x = np.arange(len(labels))
    w = 0.20

    ax.bar(x - 1.5 * w, v_ns,   width=w, label="No-Spec (Exact 0ULP)",        color=C_NOSPEC, edgecolor="#FFF", lw=0.7)
    ax.bar(x - 0.5 * w, v_mtp,  width=w, label="MTP-3 (--0ulp Lossless)",     color=C_MTP3,   edgecolor="#FFF", lw=0.7)
    ax.bar(x + 0.5 * w, v_fast, width=w, label="MTP-3 (--fast, KL=0.0031)",   color=C_FAST,   edgecolor="#FFF", lw=0.7)
    ax.bar(x + 1.5 * w, v_df2,  width=w, label="DFlash2 (--0ulp Lossless)",   color=C_DF2,    edgecolor="#FFF", lw=0.7)

    ax.axvline(4.5, color="#B8C1CE", linestyle="--", linewidth=1.0)

    for i in range(len(labels)):
        ax.text(x[i] - 1.5 * w, v_ns[i] + 5,   f"{v_ns[i]:.0f}", ha="center", va="bottom",
                fontsize=7.6, fontweight="semibold", color=C_NOSPEC)
        ax.text(x[i] - 0.5 * w, v_mtp[i] + 5,  f"{v_mtp[i]:.0f}", ha="center", va="bottom",
                fontsize=7.6, fontweight="bold", color=C_MTP3)
        ax.text(x[i] + 0.5 * w, v_fast[i] + 5, f"{v_fast[i]:.0f}\n({v_fast[i]/v_ns[i]:.2f}×)", ha="center", va="bottom",
                fontsize=7.2, fontweight="bold", color=C_FAST, linespacing=1.02)
        ax.text(x[i] + 1.5 * w, v_df2[i] + 5,  f"{v_df2[i]:.0f}\n({v_df2[i]/v_ns[i]:.2f}×)", ha="center", va="bottom",
                fontsize=7.2, fontweight="bold", color=C_DF2, linespacing=1.02)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.2, fontweight="semibold")
    ax.set_ylim(0, 485)
    ax.set_ylabel("Decode Throughput (tok/s, post-TTFT, TG256)")
    style_ax(ax, ygrid=True, xgrid=False)
    ax.legend(loc="upper right", ncol=2, frameon=True)

    fig.suptitle("Real-World Single-Stream Decode Performance Across Task Domains",
                 fontsize=13.5, fontweight="bold", y=0.95)
    fig.text(0.5, 0.885,
             "Zero-Cache Greedy Generation (256 Output Tokens, 2-Trial Median) · Speedup Multipliers Relative to Exact 0ULP No-Spec",
             ha="center", fontsize=8.8, color="#525B6B")

    out = FIGS / "fig3_domain_workloads.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


# =============================================================================
# FIGURE 4: End-to-End 3-Way Optimization Impact (Baseline vs --0ulp vs --fast)
# =============================================================================
def make_fig4():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.3))
    fig.subplots_adjust(left=0.068, right=0.978, top=0.80, bottom=0.16, wspace=0.22)

    # Panel (a): Single-stream core benchmarks (Baseline vs --0ulp vs --fast vs --dflash2)
    metrics_a = [
        ("Decode\nShort",  base["decode"]["decode_short_tok_s"],  final_0u["decode"]["decode_short_tok_s"],  final_fst["decode"]["decode_short_tok_s"], final_df2["decode"]["decode_short_tok_s"], "tok/s"),
        ("Decode\n4K Ctx", base["decode"]["decode_4k_tok_s"],     final_0u["decode"]["decode_4k_tok_s"],     final_fst["decode"]["decode_4k_tok_s"],    final_df2["decode"]["decode_4k_tok_s"],    "tok/s"),
        ("Prefill\n4K",    base["prefill"]["prefill_4k_tok_s"],   final_0u["prefill"]["prefill_4k_tok_s"],   final_fst["prefill"]["prefill_4k_tok_s"],  final_df2["prefill"]["prefill_4k_tok_s"],  "K/s"),
        ("Prefill\n16K",   base["prefill"]["prefill_16k_tok_s"],  final_0u["prefill"]["prefill_16k_tok_s"],  final_fst["prefill"]["prefill_16k_tok_s"], final_df2["prefill"]["prefill_16k_tok_s"], "K/s"),
    ]
    xa = np.arange(len(metrics_a))
    w = 0.20

    r_base = [1.0] * len(metrics_a)
    r_0u   = [m[2] / m[1] for m in metrics_a]
    r_fst  = [m[3] / m[1] for m in metrics_a]
    r_df2  = [m[4] / m[1] for m in metrics_a]

    ax1.bar(xa - 1.5 * w, r_base, width=w, label="Stock Baseline (1.00×)",  color=C_BASE, edgecolor="#FFF", lw=0.7)
    ax1.bar(xa - 0.5 * w, r_0u,   width=w, label="./run.sh --0ulp (MTP-3)", color=C_MTP3, edgecolor="#FFF", lw=0.7)
    ax1.bar(xa + 0.5 * w, r_fst,  width=w, label="./run.sh --fast (MTP-3)", color=C_FAST, edgecolor="#FFF", lw=0.7)
    ax1.bar(xa + 1.5 * w, r_df2,  width=w, label="./run.sh --dflash2",      color=C_DF2,  edgecolor="#FFF", lw=0.7)
    ax1.axhline(1.0, color="#6D7788", linestyle="-", linewidth=0.8, alpha=0.6)

    for i, (_, bv, v0, vf, vd, unit) in enumerate(metrics_a):
        fmt = (lambda v: f"{v/1000:.1f}K") if unit == "K/s" else (lambda v: f"{v:.0f}")
        ax1.text(xa[i] - 1.5 * w, 1.03, fmt(bv), ha="center", va="bottom", fontsize=7.0, color="#556070", fontweight="semibold")
        ax1.text(xa[i] - 0.5 * w - (0.04 if unit == "K/s" else 0.0), r_0u[i] + 0.04, fmt(v0), ha="center", va="bottom", fontsize=7.0, color=C_MTP3, fontweight="bold")
        ax1.text(xa[i] + 0.5 * w, r_fst[i] + (0.13 if unit == "K/s" else 0.04), f"+{(r_fst[i]-1)*100:.0f}%\n({fmt(vf)})", ha="center", va="bottom",
                 fontsize=6.9, color=C_FAST, fontweight="bold", linespacing=1.02)
        ax1.text(xa[i] + 1.5 * w + (0.04 if unit == "K/s" else 0.0), r_df2[i] + 0.04, fmt(vd), ha="center", va="bottom", fontsize=7.0, color=C_DF2, fontweight="bold")

    ax1.set_xticks(xa)
    ax1.set_xticklabels([m[0] for m in metrics_a], fontsize=9.0, fontweight="semibold")
    ax1.set_ylim(0, 2.75)
    ax1.set_ylabel("Speedup Relative to Stock Baseline (×)")
    ax1.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f×"))
    ax1.set_title("(a) Single-Stream Decode & Prefill Gains", loc="left", pad=9)
    style_ax(ax1, ygrid=True, xgrid=False)
    ax1.legend(loc="upper right", frameon=True)

    # Panel (b): Concurrency Milestone Gains (Baseline vs --0ulp vs --fast)
    c_milestones = [1, 4, 8, 16, 32, 64, 128]
    xb = np.arange(len(c_milestones))
    wb = 0.265

    vb_base = [base["concurrency"][f"c{c}"]["agg_gen_tok_s"] for c in c_milestones]
    vb_0u   = [final_0u["concurrency"][f"c{c}"]["agg_gen_tok_s"] for c in c_milestones]
    vb_fst  = [final_fst["concurrency"][f"c{c}"]["agg_gen_tok_s"] for c in c_milestones]

    ax2.bar(xb - wb, vb_base, width=wb, label="Stock Baseline",          color=C_BASE, edgecolor="#FFF", lw=0.7)
    ax2.bar(xb,      vb_0u,   width=wb, label="./run.sh --0ulp (0ULP)",  color=C_MTP3, edgecolor="#FFF", lw=0.7)
    ax2.bar(xb + wb, vb_fst,  width=wb, label="./run.sh --fast (vLLM FP8)", color=C_FAST, edgecolor="#FFF", lw=0.7)

    for i in range(len(c_milestones)):
        mult = vb_fst[i] / vb_base[i]
        ax2.text(xb[i] + wb, vb_fst[i] + 28, f"{vb_fst[i]:,.0f}\n({mult:.2f}×)",
                 ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_FAST, linespacing=1.04)

    ax2.set_xticks(xb)
    ax2.set_xticklabels([f"C={c}" for c in c_milestones], fontsize=9.0, fontweight="semibold")
    ax2.set_ylim(0, 2340)
    ax2.set_ylabel("Aggregate Output Throughput (tok/s)")
    ax2.set_title("(b) Concurrency Ladder Gains (Single Binary, --0ulp vs --fast)", loc="left", pad=9)
    style_ax(ax2, ygrid=True, xgrid=False)
    ax2.legend(loc="upper left", frameon=True)

    fig.suptitle("End-to-End Optimization Impact: Stock Baseline vs. --0ulp vs. --fast",
                 fontsize=13.5, fontweight="bold", y=0.95)
    fig.text(0.5, 0.885,
             "Dual AMD R9700 (1384 MHz MCLK) · Single Compiled Binary (run.sh --0ulp = 0.000e+00 ULP; run.sh --fast = KL 0.0031, 25/25 Eval)",
             ha="center", fontsize=8.8, color="#525B6B")

    out = FIGS / "fig4_optimization_impact.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


# =============================================================================
# FIGURE 5 (NEW): Quality vs Throughput Pareto & Empirical Ablation Matrix
# =============================================================================
def make_fig5():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4))
    fig.subplots_adjust(left=0.072, right=0.978, top=0.80, bottom=0.15, wspace=0.34)

    # Panel (a): Quality vs Speed Pareto (Measured KL-divergence vs C=128 Throughput)
    # Note: 0ULP exact has literal KL = 0.0 -> plotted at floor 1e-4 with explicit "0.000" label
    points = [
        # (name, kl_plot, c128, eval_str, passed, color, marker, (ox, oy), ha)
        ("--0ulp (exact wire,\n8K batch)",         0.00012, 1725.3, "25/25", True,  C_MTP3,   "s", ( 10,  10), "left"),
        ("--fast WINNER\n(wht6≥384KB + 12K\n+ clean tune)", 0.003065, 1991.9, "25/25", True,  C_FAST,   "D", (-14, -30), "right"),
        ("SK=4 MoE\n(exact wire)",                 0.004657, 1748.0, "25/25", True,  C_PASS,   "o", (-12, -22), "right"),
        ("SK=4 + wht6≥384KB",                      0.005521, 1956.8, "25/25", False, C_REJECT, "X", ( -6,  14), "center"),
        ("FP16 GDN state",                         0.008900, 1790.0, "25/25", False, C_REJECT, "X", ( 10,  -4), "left"),
        ("INT8 KV cache\n(23/25 eval)",            0.010900, 1710.0, "23/25", False, C_REJECT, "X", ( 10,  -6), "left"),
        ("wht6≥128KB",                             0.012400, 1969.9, "25/25", False, C_REJECT, "X", (-10,  10), "right"),
        ("E4M3 HC weights\n(24/25 eval)",          0.013900, 1740.0, "24/25", False, C_REJECT, "X", ( 10,   2), "left"),
    ]

    # Shaded vLLM/SGLang FP8 Production Quality Pass Zone (KL <= 0.005)
    ax1.axhspan(0.00008, 0.005, color="#E8F8F0", alpha=0.72, zorder=0)
    ax1.axhline(0.005, color=C_PASS, linestyle="--", linewidth=1.35, zorder=2)
    ax1.text(2045, 0.00435, "vLLM / SGLang FP8 Gate (KL ≤ 0.005 & 25/25 eval)",
             fontsize=7.5, color="#14633E", fontweight="bold", va="top", ha="right")
    ax1.text(1685, 0.00575, "Rejected Zone (KL > 0.005 or Eval Regression)",
             fontsize=7.4, color="#9E2A2B", style="italic", va="bottom")

    for name, kl, c128, ev, passed, col, mk, (ox, oy), ha in points:
        ms = 10.0 if "WINNER" in name else (8.5 if passed else 8.0)
        ax1.scatter([c128], [kl], c=col, marker=mk, s=ms**2, edgecolors="#FFFFFF", linewidths=0.9, zorder=5)
        ax1.annotate(
            name,
            xy=(c128, kl), xytext=(ox, oy), textcoords="offset points",
            ha=ha, va="center", fontsize=7.5,
            fontweight="bold" if ("WINNER" in name or "--0ulp" in name) else "semibold",
            color=col,
            arrowprops=dict(arrowstyle="-", color=col, lw=0.7, alpha=0.8) if abs(ox) > 10 or abs(oy) > 12 else None,
        )

    ax1.set_yscale("log")
    ax1.set_ylim(0.00008, 0.024)
    ax1.set_xlim(1675, 2055)
    ax1.set_yticks([0.00012, 0.001, 0.003, 0.005, 0.01, 0.02])
    ax1.set_yticklabels(["0.000\n(0ULP)", "0.001", "0.003", "0.005", "0.010", "0.020"])
    ax1.set_xlabel("Peak Concurrency Throughput @ C=128 (agg gen tok/s)")
    ax1.set_ylabel("Mean Top-20 Logprob KL-Divergence (log scale)")
    ax1.set_title("(a) Quality–Throughput Pareto Frontier (Lower-Right is Better)", loc="left", pad=9)
    style_ax(ax1, ygrid=True, xgrid=True)

    # Panel (b): Empirical Ablation Impact (Delta tok/s vs --0ulp baseline)
    ablations = [
        ("RAM Embed + 12K Batch\n(C=128, 0.000 KL)",              +129.1, True,  "C=128"),
        ("wht6 ≥384KB + FlashOv\n(C=128, 579µs vs 1.38ms AR)",    +102.8, True,  "C=128"),
        ("Clean 25-row Fast Tune\n(C=128, strip sk≥2 drift)",      +36.1, True,  "C=128"),
        ("MCLK 1385 / -80mV / ACS\n(PF4K +3.5% / DEC +2.5%)",      +34.0, True,  "C=128"),
        ("FlashOverlap = 0\n(vs 4-slice wht6 on C=128)",           -41.2, False, "C=128"),
        ("MOE_PF_FK256 = 2\n(vs default on C=128)",                -85.7, False, "C=128"),
        ("G8_USEL Tiled QSA\n(PF16K: -839 tok/s)",                 -84.0, False, "PF16K/10"),
        ("INT8 KV Cache\n(PF16K: -1,050 tok/s, 23/25)",           -105.0, False, "PF16K/10"),
        ("deterministic: false\n(auto-interleave, C=128)",        -419.0, False, "C=128"),
    ]
    ablations = ablations[::-1]
    y_idx = np.arange(len(ablations))
    vals  = [a[1] for a in ablations]
    cols  = [C_PASS if a[2] else C_REJECT for a in ablations]

    ax2.barh(y_idx, vals, color=cols, height=0.64, edgecolor="#FFFFFF", linewidth=0.7)
    ax2.axvline(0, color="#2A303B", linewidth=1.0)

    for i, (lbl, v, kept, _) in enumerate(ablations):
        if v >= 0:
            ax2.text(v + 8, i, f"+{v:.0f}", va="center", ha="left", fontsize=7.8, fontweight="bold", color=C_PASS)
        else:
            ax2.text(v - 8, i, f"{v:.0f}", va="center", ha="right", fontsize=7.8, fontweight="bold", color=C_REJECT)

    ax2.set_yticks(y_idx)
    ax2.set_yticklabels([a[0] for a in ablations], fontsize=7.8, fontweight="semibold")
    ax2.set_xlim(-495, 195)
    ax2.set_xlabel("Throughput Impact (Δ agg tok/s @ C=128; PF16K bars scaled ÷10)")
    ax2.set_title("(b) Empirical Ablations: Verified Wins vs. Rejected Knobs", loc="left", pad=9)
    style_ax(ax2, ygrid=False, xgrid=True)

    fig.suptitle("Quality-Gated Engineering: Passing vLLM/SGLang FP8 Fidelity While Maximizing Throughput",
                 fontsize=13.2, fontweight="bold", y=0.955)
    fig.text(0.5, 0.892,
             "Every fast-mode knob validated against 10-prompt top-20 logprob KL gate (≤ 0.005) + 25-prompt math/code/reasoning eval suite",
             ha="center", fontsize=8.8, color="#525B6B")

    out = FIGS / "fig5_quality_pareto_ablation.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


# =============================================================================
# FIGURE 6 (NEW): Production Tail Latency (p95 TTFT) & Total System Throughput
# =============================================================================
def make_fig6():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2))
    fig.subplots_adjust(left=0.072, right=0.978, top=0.80, bottom=0.15, wspace=0.23)

    levels = [1, 2, 4, 8, 16, 32, 64, 128]
    x = np.arange(len(levels))

    ttft_0u  = [mtp3["concurrency"][f"c{c}"]["p95_ttft_s"] for c in levels]
    ttft_fst = [fast_mtp3["concurrency"][f"c{c}"]["p95_ttft_s"] for c in levels]
    ttft_df2 = [dflash2["concurrency"][f"c{c}"]["p95_ttft_s"] for c in levels]

    # Panel (a): p95 TTFT vs Concurrency
    ax1.plot(x, ttft_0u,  label="MTP-3 (--0ulp, 8K batch)",  color=C_MTP3, marker="s", ls="-",  lw=2.2, ms=6.0, mec="#FFF", mew=0.7)
    ax1.plot(x, ttft_df2, label="DFlash2 (--0ulp, 8K batch)", color=C_DF2,  marker="^", ls="--", lw=2.0, ms=6.0, mec="#FFF", mew=0.7)
    ax1.plot(x, ttft_fst, label="MTP-3 (--fast, 12K + wht6)", color=C_FAST, marker="D", ls="-",  lw=2.6, ms=6.4, mec="#FFF", mew=0.8)

    # Annotate key TTFT reductions cleanly in whitespace
    ttft_offsets = {
        4: (-20,  22),  # C=16 above-left
        5: (  6, -26),  # C=32 below
        6: ( 12, -26),  # C=64 below-right
        7: (  4, -30),  # C=128 below
    }
    for idx in [4, 5, 6, 7]:  # C=16, 32, 64, 128
        pct = (1.0 - ttft_fst[idx] / ttft_0u[idx]) * 100.0
        ox, oy = ttft_offsets[idx]
        ax1.annotate(f"{ttft_fst[idx]:.2f}s\n(-{pct:.0f}%)",
                     xy=(x[idx], ttft_fst[idx]),
                     xytext=(ox, oy),
                     textcoords="offset points", ha="center", fontsize=7.6,
                     fontweight="bold", color=C_FAST,
                     arrowprops=dict(arrowstyle="-", color=C_FAST, lw=0.75))

    ax1.annotate(f"{ttft_0u[-1]:.2f}s", xy=(7, ttft_0u[-1]), xytext=(-14, 10),
                 textcoords="offset points", ha="right", fontsize=7.8, fontweight="bold", color=C_MTP3)

    ax1.set_xticks(x)
    ax1.set_xticklabels([str(c) for c in levels])
    ax1.set_xlim(-0.3, 7.55)
    ax1.set_ylim(-0.2, 6.45)
    ax1.set_xlabel("Concurrent Sessions (C)")
    ax1.set_ylabel("p95 Time-to-First-Token (seconds, lower is better)")
    ax1.set_title("(a) Tail Latency (p95 TTFT) Under Concurrency", loc="left", pad=9)
    style_ax(ax1, ygrid=True, xgrid=False)
    ax1.legend(loc="upper left", frameon=True)

    # Panel (b): Total System Throughput (Prompt + Generation tok/s)
    tot_base = [base["concurrency"][f"c{c}"]["agg_total_tok_s"] / 1000.0 for c in levels]
    tot_0u   = [mtp3["concurrency"][f"c{c}"]["agg_total_tok_s"] / 1000.0 for c in levels]
    tot_fst  = [fast_mtp3["concurrency"][f"c{c}"]["agg_total_tok_s"] / 1000.0 for c in levels]

    wb = 0.27
    ax2.bar(x - wb, tot_base, width=wb, label="Stock Baseline",         color=C_BASE, edgecolor="#FFF", lw=0.7)
    ax2.bar(x,      tot_0u,   width=wb, label="./run.sh --0ulp (0ULP)", color=C_MTP3, edgecolor="#FFF", lw=0.7)
    ax2.bar(x + wb, tot_fst,  width=wb, label="./run.sh --fast (vLLM FP8)", color=C_FAST, edgecolor="#FFF", lw=0.7)

    for idx in [3, 4, 5, 6, 7]:  # C=8..128
        ax2.text(x[idx] + wb, tot_fst[idx] + 0.22, f"{tot_fst[idx]:.1f}K",
                 ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_FAST)

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"C={c}" for c in levels], fontsize=8.6, fontweight="semibold")
    ax2.set_ylim(0, 13.8)
    ax2.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0fK"))
    ax2.set_xlabel("Concurrent Sessions (C)")
    ax2.set_ylabel("Total System Throughput (k prompt+gen tok/s)")
    ax2.set_title("(b) Total Processed Throughput (Prompt + Output)", loc="left", pad=9)
    style_ax(ax2, ygrid=True, xgrid=False)
    ax2.legend(loc="upper left", frameon=True)

    fig.suptitle("Production Serving Tail Latency & Total Throughput Scaling (C = 1 to 128)",
                 fontsize=13.5, fontweight="bold", y=0.95)
    fig.text(0.5, 0.885,
             "RAM Embedding + 12,288-Token Batches + wht6≥384KB Cut C=128 p95 TTFT by 26% (5.75s to 4.23s) & Push Total Throughput to 12,069 tok/s",
             ha="center", fontsize=8.8, color="#525B6B")

    out = FIGS / "fig6_latency_ttft_scaling.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    print("All 6 figures generated successfully.")
