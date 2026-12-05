#!/usr/bin/env python3
"""Generate publication-grade (300 DPI) benchmark figures for Qwen4-35B-A3B on 2x AMD R9700.

Produces 5 figures in ./figures/:
  fig1_context_scaling.png         — Prefill & Decode scaling from 0.6K to 1M tokens (12 doubling steps, 4 modes)
  fig2_concurrency_pareto.png      — C=1..128 aggregate throughput & throughput-latency Pareto frontier
  fig3_domain_workloads.png        — Real-world 5-domain single-stream decode throughput
  fig4_optimization_impact.png     — Baseline vs --0ulp vs --fast vs --dflash2 speedup comparison
  fig6_latency_ttft_scaling.png    — p95 TTFT tail latency & total system throughput across C=1..128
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

# Load refreshed Radiance 2.5.0 1M + v3 benchmark JSONs (FlashOverlap=4, 1385 MHz MCLK)
mtp3      = json.loads((DATA / "mtp3.json").read_text())
fast_mtp3 = json.loads((DATA / "fast_mtp3.json").read_text())
nospec    = json.loads((DATA / "nospec.json").read_text())
dflash2   = json.loads((DATA / "dflash2.json").read_text())
base      = json.loads((DATA / "00_baseline.json").read_text())
final_0u  = json.loads((DATA / "final_0ulp_v3.json").read_text())
final_fst = json.loads((DATA / "final_fast_v3.json").read_text())
final_df2 = json.loads((DATA / "final_dflash2_v3.json").read_text())
qg_fast   = json.loads((DATA / "final_fast_v3_quality.json").read_text())
KL_FAST   = qg_fast["mean_kl"]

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
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.8,
    "xtick.color": "#2A303B",
    "ytick.color": "#2A303B",
    "text.color": "#1A1D23",
    "legend.fontsize": 8.3,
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
C_DF2    = "#009E73"  # Emerald teal (DFlash2)
C_FAST   = "#7B2CBF"  # Vivid royal violet (--fast vLLM/SGLang FP8-grade)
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


def fmt_ctx_label(pt: int) -> str:
    if pt >= 950_000:
        return "1M"
    if pt >= 490_000:
        return "512K"
    if pt >= 245_000:
        return "256K"
    if pt >= 120_000:
        return "128K"
    if pt >= 10_000:
        return f"{round(pt/1000)}K"
    if pt < 900:
        return "0.6K"
    return f"{pt/1000:.1f}K"


# =============================================================================
# FIGURE 1: Context-Length Scaling (0.6K -> 1M Tokens, 12 Doubling Steps, 4 Modes)
# =============================================================================
def make_fig1():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.5))
    fig.subplots_adjust(left=0.062, right=0.982, top=0.81, bottom=0.145, wspace=0.20)

    series = [
        ("No-Spec (Exact 0ULP)",                 nospec["context_scaling"],    C_NOSPEC, "o", "--", 2.0),
        ("MTP-3 (--0ulp Lossless)",              mtp3["context_scaling"],      C_MTP3,   "s", "-",  2.3),
        ("MTP-3 (--fast, KL=%.4f)" % KL_FAST,    fast_mtp3["context_scaling"], C_FAST,   "D", "-",  2.3),
        ("DFlash2 (--dflash2)",                  dflash2["context_scaling"],   C_DF2,    "^", "-",  2.2),
    ]

    pts = [e["prompt_tokens"] for e in dflash2["context_scaling"]]
    x_labels = [fmt_ctx_label(p) for p in pts]

    # Panel (a): Prefill Throughput (0.6K -> 1M)
    for label, rows, col, mk, ls, lw in series:
        xs = [r["prompt_tokens"] for r in rows]
        ys = [r["prefill_tok_s"] / 1000.0 for r in rows]
        ax1.plot(xs, ys, label=label, color=col, marker=mk, linestyle=ls,
                 linewidth=lw, markersize=5.6, markeredgecolor="#FFFFFF", markeredgewidth=0.65)

    df_rows = dflash2["context_scaling"]
    f_rows  = fast_mtp3["context_scaling"]
    m_rows  = mtp3["context_scaling"]
    ns_rows = nospec["context_scaling"]

    # Highlight DFlash2 / top prefill frontier across key doubling milestones up to 1M
    pp_ann = [
        (3, (-12,  19), df_rows[3]),   # 4.4K
        (4, (  0,  19), f_rows[4]),    # 8.8K (peak ~15.6K)
        (8, (  6,  19), df_rows[8]),   # 128K
        (9, ( 10,  19), df_rows[9]),   # 256K
        (10, (12,  19), df_rows[10]),  # 512K
        (11, (-6,  22), df_rows[11]),  # 1M
    ]
    for idx, (ox, oy), r in pp_ann:
        ttft_s = f"{r['ttft_s']:.2f}s" if r["ttft_s"] < 10 else f"{r['ttft_s']:.1f}s"
        ax1.annotate(
            f"{r['prefill_tok_s']/1000:.1f}K\n({ttft_s})",
            xy=(r["prompt_tokens"], r["prefill_tok_s"] / 1000.0),
            xytext=(ox, oy), textcoords="offset points",
            ha="center", va="center", fontsize=7.1, color="#005A40",
            fontweight="semibold",
            bbox=dict(boxstyle="round,pad=0.17", fc="#ECF9F4", ec=C_DF2, lw=0.6, alpha=0.95),
            arrowprops=dict(arrowstyle="-", color=C_DF2, lw=0.65),
        )

    ax1.axvline(525312, color="#6B7280", linestyle=":", linewidth=1.0, alpha=0.75)
    ax1.text(525312 * 0.88, 5.8, "512K VRAM ring\nto DDR5 RAM mirror",
             ha="right", va="bottom", fontsize=7.2, color="#525B6B", style="italic")

    ax1.set_xscale("log", base=2)
    ax1.set_xticks(pts)
    ax1.set_xticklabels(x_labels)
    ax1.xaxis.set_minor_locator(mticker.NullLocator())
    ax1.set_ylim(5.2, 18.8)
    ax1.set_xlim(pts[0] * 0.72, pts[-1] * 1.45)
    ax1.set_xlabel("Prompt Length (tokens, zero prefix cache)")
    ax1.set_ylabel("Prompt Processing Throughput (k tok/s)")
    ax1.set_title("(a) Prefill Throughput & TTFT Scaling (0.6K to 1M)", loc="left", pad=9)
    ax1.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0fK"))
    style_ax(ax1, ygrid=True, xgrid=True)
    ax1.legend(loc="lower left", frameon=True)

    # Panel (b): Decode Throughput (0.6K -> 1M)
    for label, rows, col, mk, ls, lw in series:
        xs = [r["prompt_tokens"] for r in rows]
        ys = [r["decode_tok_s"] for r in rows]
        ax2.plot(xs, ys, label=label, color=col, marker=mk, linestyle=ls,
                 linewidth=lw, markersize=5.6, markeredgecolor="#FFFFFF", markeredgewidth=0.65)

    ax2.axvline(525312, color="#6B7280", linestyle=":", linewidth=1.0, alpha=0.75)
    ax2.text(525312 * 0.88, 305, "512K VRAM ring\nboundary (RAM beyond)",
             ha="right", va="top", fontsize=7.2, color="#525B6B", style="italic")

    # Key decode milestones
    ax2.annotate(f"{f_rows[1]['decode_tok_s']:.0f} tok/s\n(--fast peak)",
                 xy=(f_rows[1]["prompt_tokens"], f_rows[1]["decode_tok_s"]),
                 xytext=(14, 10), textcoords="offset points", ha="left",
                 fontsize=7.6, fontweight="bold", color=C_FAST,
                 arrowprops=dict(arrowstyle="-", color=C_FAST, lw=0.75))
    ax2.annotate(f"{m_rows[9]['decode_tok_s']:.0f} tok/s\n(--0ulp @ 256K)",
                 xy=(m_rows[9]["prompt_tokens"], m_rows[9]["decode_tok_s"]),
                 xytext=(-38, 52), textcoords="offset points", ha="center",
                 fontsize=7.4, fontweight="bold", color=C_MTP3,
                 arrowprops=dict(arrowstyle="-", color=C_MTP3, lw=0.75))
    ax2.annotate(f"{f_rows[-1]['decode_tok_s']:.1f} tok/s (--fast @ 1M)\n{m_rows[-1]['decode_tok_s']:.1f} tok/s (--0ulp @ 1M)",
                 xy=(f_rows[-1]["prompt_tokens"], f_rows[-1]["decode_tok_s"]),
                 xytext=(8, 102), textcoords="offset points", ha="right",
                 fontsize=7.3, fontweight="bold", color=C_FAST,
                 bbox=dict(boxstyle="round,pad=0.22", fc="#F7F0FC", ec=C_FAST, lw=0.6, alpha=0.96),
                 arrowprops=dict(arrowstyle="-", color=C_FAST, lw=0.75))
    ax2.annotate(f"{ns_rows[-1]['decode_tok_s']:.1f} tok/s\n(No-Spec @ 1M)",
                 xy=(ns_rows[-1]["prompt_tokens"], ns_rows[-1]["decode_tok_s"]),
                 xytext=(-24, -22), textcoords="offset points", ha="right",
                 fontsize=7.4, fontweight="semibold", color=C_NOSPEC,
                 arrowprops=dict(arrowstyle="-", color=C_NOSPEC, lw=0.75))

    ax2.set_xscale("log", base=2)
    ax2.set_xticks(pts)
    ax2.set_xticklabels(x_labels)
    ax2.xaxis.set_minor_locator(mticker.NullLocator())
    ax2.set_ylim(55, 325)
    ax2.set_xlim(pts[0] * 0.72, pts[-1] * 1.45)
    ax2.set_xlabel("Prompt Length (tokens, zero prefix cache)")
    ax2.set_ylabel("Decode Throughput (tok/s, post-TTFT)")
    ax2.set_title("(b) Single-Stream Decode Throughput (TG192, 0.6K to 1M)", loc="left", pad=9)
    style_ax(ax2, ygrid=True, xgrid=True)
    ax2.legend(loc="lower left", frameon=True)

    fig.suptitle("Qwen4-35B-A3B Full 1M Context-Length Scaling (Radiance 2.5.0, 0.6K to 1,039,862 Tokens)",
                 fontsize=13.2, fontweight="bold", y=0.955)
    fig.text(0.5, 0.892,
             f"2× AMD R9700 (TP=2, 1385 MHz MCLK) · BF16 KV (512K VRAM Ring + 2M DDR5 Mirror) · {df_rows[-1]['prefill_tok_s']/1000:.1f}K tok/s Prefill & {f_rows[-1]['decode_tok_s']:.1f} / {m_rows[-1]['decode_tok_s']:.1f} tok/s Decode @ 1M",
             ha="center", fontsize=8.7, color="#525B6B")

    out = FIGS / "fig1_context_scaling.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


# =============================================================================
# FIGURE 2: Concurrency Scaling (C=1..128) & Throughput-Latency Pareto Frontier
# =============================================================================
def make_fig2():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4))
    fig.subplots_adjust(left=0.072, right=0.978, top=0.81, bottom=0.145, wspace=0.22)

    levels = [1, 2, 4, 8, 16, 32, 64, 128]
    x_pos = np.arange(len(levels))

    y_base   = [base["concurrency"][f"c{c}"]["agg_gen_tok_s"] for c in levels]
    y_nospec = [nospec["concurrency"][f"c{c}"]["agg_gen_tok_s"] for c in levels]
    y_mtp3   = [mtp3["concurrency"][f"c{c}"]["agg_gen_tok_s"] for c in levels]
    y_df2    = [dflash2["concurrency"][f"c{c}"]["agg_gen_tok_s"] for c in levels]
    y_fast   = [fast_mtp3["concurrency"][f"c{c}"]["agg_gen_tok_s"] for c in levels]

    ax1.plot(x_pos, y_base,   label="Stock Baseline (No-Spec)",           color=C_BASE,   marker="d", ls=":",  lw=1.8, ms=5.2, mec="#FFF", mew=0.6)
    ax1.plot(x_pos, y_nospec, label="Optimized No-Spec (0ULP)",           color=C_NOSPEC, marker="o", ls="--", lw=1.9, ms=5.6, mec="#FFF", mew=0.6)
    ax1.plot(x_pos, y_mtp3,   label="MTP-3 (--0ulp Lossless)",            color=C_MTP3,   marker="s", ls="-",  lw=2.2, ms=5.8, mec="#FFF", mew=0.7)
    ax1.plot(x_pos, y_fast,   label="MTP-3 (--fast, KL=%.4f)" % KL_FAST,  color=C_FAST,   marker="D", ls="-",  lw=2.3, ms=6.0, mec="#FFF", mew=0.7)
    ax1.plot(x_pos, y_df2,    label="DFlash2 (--dflash2)",                color=C_DF2,    marker="^", ls="-",  lw=2.6, ms=6.4, mec="#FFF", mew=0.8)

    ax1.axvspan(0.6, 7.35, color=C_FAST, alpha=0.045)
    ax1.text(4.0, 55, f"MTP-3 (--fast) leads C=1-128 (up to {max(y_fast):,.0f} tok/s; max-num-seqs=32 1M cfg)", ha="center", va="bottom",
             fontsize=7.5, color=C_FAST, fontweight="semibold")

    ax1.annotate(f"{max(y_fast):,.0f} tok/s (--fast)\n{max(y_fast)/y_base[6]:.2f}× baseline",
                 xy=(6, y_fast[6]), xytext=(-18, 22), textcoords="offset points",
                 ha="right", fontsize=8.0, fontweight="bold", color=C_FAST,
                 arrowprops=dict(arrowstyle="-", color=C_FAST, lw=0.85))
    ax1.annotate(f"{y_mtp3[-1]:,.0f} (--0ulp)",
                 xy=(7, y_mtp3[-1]), xytext=(7, -6), textcoords="offset points",
                 ha="left", va="center", fontsize=7.5, fontweight="bold", color=C_MTP3)
    ax1.annotate(f"{y_nospec[-1]:,.0f} (No-Spec)\n{y_df2[-1]:,.0f} (DF2)", xy=(7, y_nospec[-1]), xytext=(7, -8), textcoords="offset points",
                 ha="left", va="center", fontsize=7.3, fontweight="semibold", color=C_NOSPEC)
    ax1.annotate(f"{y_base[-1]:,.0f}", xy=(7, y_base[-1]), xytext=(7, 0), textcoords="offset points",
                 ha="left", va="center", fontsize=7.5, fontweight="semibold", color="#647082")

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([str(c) for c in levels])
    ax1.set_ylim(0, max(max(y_fast), max(y_base)) * 1.24)
    ax1.set_xlim(-0.3, 8.45)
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
    ax2.plot(y_mtp3,   u_mtp3,   label="MTP-3 (--0ulp)",         color=C_MTP3,   marker="s", ls="-",  lw=2.1, ms=5.8, mec="#FFF", mew=0.7)
    ax2.plot(y_fast,   u_fast,   label="MTP-3 (--fast)",         color=C_FAST,   marker="D", ls="-",  lw=2.5, ms=6.2, mec="#FFF", mew=0.8)
    ax2.plot(y_df2,    u_df2,    label="DFlash2 (--dflash2)",    color=C_DF2,    marker="^", ls="-",  lw=2.1, ms=5.8, mec="#FFF", mew=0.7)

    ax2.axhline(20, color="#A83232", linestyle=":", linewidth=1.1, alpha=0.75)
    ax2.text(130, 25, "20 tok/s interactive reading threshold", fontsize=7.7, color="#A83232", style="italic")

    ax2.annotate("C=1", xy=(y_fast[0], u_fast[0]), xytext=(8, 4), textcoords="offset points",
                 fontsize=7.6, color=C_FAST, fontweight="bold")
    ax2.annotate("C=4", xy=(y_fast[2], u_fast[2]), xytext=(8, 8), textcoords="offset points",
                 fontsize=7.6, color=C_FAST, fontweight="bold")
    ax2.annotate(f"C=16\n({y_fast[4]:,.0f})", xy=(y_fast[4], u_fast[4]), xytext=(-14, 18), textcoords="offset points",
                 ha="center", fontsize=7.5, color=C_FAST, fontweight="bold",
                 arrowprops=dict(arrowstyle="-", color=C_FAST, lw=0.75))
    ax2.annotate(f"C=32\n({y_fast[5]:,.0f} tok/s,\n{u_fast[5]:.1f} tok/s/u)",
                 xy=(y_fast[5], u_fast[5]), xytext=(-20, 42), textcoords="offset points",
                 ha="center", fontsize=7.5, color=C_FAST, fontweight="bold",
                 arrowprops=dict(arrowstyle="-", color=C_FAST, lw=0.75))
    ax2.annotate(f"C=64\n({y_fast[6]:,.0f} tok/s,\n{u_fast[6]:.1f} tok/s/u)",
                 xy=(y_fast[6], u_fast[6]), xytext=(0, 86),
                 textcoords="offset points", ha="center", fontsize=7.5, color=C_FAST, fontweight="bold",
                 arrowprops=dict(arrowstyle="-", color=C_FAST, lw=0.75))

    ax2.set_xlim(80, max(max(y_fast), max(y_base)) * 1.12)
    ax2.set_ylim(0, 300)
    ax2.set_xlabel("Aggregate Output Throughput (tok/s)")
    ax2.set_ylabel("Per-User Decode Speed (median tok/s/user)")
    ax2.set_title("(b) Throughput–Latency Pareto Frontier (Upper-Right is Better)", loc="left", pad=9)
    style_ax(ax2, ygrid=True, xgrid=True)
    ax2.legend(loc="upper right", frameon=True)

    fig.suptitle("Multi-User Serving Throughput & Pareto Frontier (Radiance 2.5.0, C = 1 to 128 Sessions)",
                 fontsize=13.2, fontweight="bold", y=0.955)
    fig.text(0.5, 0.892,
             f"512+ Unique Prompt Tokens & 128 Output Tokens / Request · 1M Config (max-num-seqs=32) · {max(y_fast):,.0f} Gen / {fast_mtp3['concurrency']['c64']['agg_total_tok_s']:,.0f} Total tok/s @ C=64 (--fast) · {max(y_mtp3):,.0f} Strict 0ULP",
             ha="center", fontsize=8.5, color="#525B6B")

    out = FIGS / "fig2_concurrency_pareto.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


# =============================================================================
# FIGURE 3: Real-World Workload Domain Decode Throughput (4 Modes)
# =============================================================================
def make_fig3():
    fig, ax = plt.subplots(figsize=(12.4, 5.4))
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

    ax.bar(x - 1.5 * w, v_ns,   width=w, label="No-Spec (Exact 0ULP)",                 color=C_NOSPEC, edgecolor="#FFF", lw=0.7)
    ax.bar(x - 0.5 * w, v_mtp,  width=w, label="MTP-3 (--0ulp Lossless)",              color=C_MTP3,   edgecolor="#FFF", lw=0.7)
    ax.bar(x + 0.5 * w, v_fast, width=w, label="MTP-3 (--fast, KL=%.4f)" % KL_FAST,    color=C_FAST,   edgecolor="#FFF", lw=0.7)
    ax.bar(x + 1.5 * w, v_df2,  width=w, label="DFlash2 (--dflash2)",                  color=C_DF2,    edgecolor="#FFF", lw=0.7)

    ax.axvline(4.5, color="#B8C1CE", linestyle="--", linewidth=1.0)

    for i in range(len(labels)):
        ax.text(x[i] - 1.5 * w, v_ns[i] + 5,   f"{v_ns[i]:.0f}", ha="center", va="bottom",
                fontsize=7.6, fontweight="semibold", color=C_NOSPEC)
        ax.text(x[i] - 0.5 * w, v_mtp[i] + 5,  f"{v_mtp[i]:.0f}\n({v_mtp[i]/v_ns[i]:.2f}×)", ha="center", va="bottom",
                fontsize=7.1, fontweight="bold", color=C_MTP3, linespacing=1.02)
        ax.text(x[i] + 0.5 * w, v_fast[i] + 5, f"{v_fast[i]:.0f}", ha="center", va="bottom",
                fontsize=7.5, fontweight="bold", color=C_FAST)
        ax.text(x[i] + 1.5 * w, v_df2[i] + 5,  f"{v_df2[i]:.0f}\n({v_df2[i]/v_ns[i]:.2f}×)", ha="center", va="bottom",
                fontsize=7.1, fontweight="bold", color=C_DF2, linespacing=1.02)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.2, fontweight="semibold")
    ax.set_ylim(0, 420)
    ax.set_ylabel("Decode Throughput (tok/s, post-TTFT, TG256)")
    style_ax(ax, ygrid=True, xgrid=False)
    ax.legend(loc="upper right", ncol=2, frameon=True)

    fig.suptitle("Real-World Single-Stream Decode Performance Across Task Domains (1M Server Config)",
                 fontsize=13.5, fontweight="bold", y=0.95)
    fig.text(0.5, 0.885,
             f"Zero-Cache Greedy Generation (TG256, 2-Trial Median) · 5-Domain Mean: --0ulp {v_mtp[-1]:.0f} tok/s ({v_mtp[-1]/v_ns[-1]:.2f}×), --fast {v_fast[-1]:.0f} tok/s, DFlash2 {v_df2[-1]:.0f} tok/s (Math: {v_df2[0]:.0f})",
             ha="center", fontsize=8.6, color="#525B6B")

    out = FIGS / "fig3_domain_workloads.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


# =============================================================================
# FIGURE 4: End-to-End Optimization Impact (Baseline vs --0ulp vs --fast vs --dflash2)
# =============================================================================
def make_fig4():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4))
    fig.subplots_adjust(left=0.068, right=0.978, top=0.80, bottom=0.16, wspace=0.22)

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
        ax1.text(xa[i] - 1.5 * w, 1.03, fmt(bv), ha="center", va="bottom", fontsize=6.8, color="#556070", fontweight="semibold")
        ax1.text(xa[i] - 0.5 * w, r_0u[i] + 0.04, fmt(v0), ha="center", va="bottom", fontsize=6.8, color=C_MTP3, fontweight="bold")
        ax1.text(xa[i] + 0.5 * w, r_fst[i] + 0.04,
                 f"+{(r_fst[i]-1)*100:.0f}%\n({fmt(vf)})" if i == 1 else fmt(vf),
                 ha="center", va="bottom", fontsize=6.5, color=C_FAST, fontweight="bold", linespacing=1.02)
        ax1.text(xa[i] + 1.5 * w, r_df2[i] + (0.14 if i in (2, 3) else 0.04),
                 f"+{(r_df2[i]-1)*100:.0f}%\n({fmt(vd)})" if i in (0, 2, 3) else fmt(vd),
                 ha="center", va="bottom", fontsize=6.5, color=C_DF2, fontweight="bold", linespacing=1.02)

    ax1.set_xticks(xa)
    ax1.set_xticklabels([m[0] for m in metrics_a], fontsize=9.0, fontweight="semibold")
    ax1.set_ylim(0, 2.75)
    ax1.set_ylabel("Speedup Relative to Stock Baseline (×)")
    ax1.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f×"))
    ax1.set_title("(a) Single-Stream Decode & Prefill Gains", loc="left", pad=9)
    style_ax(ax1, ygrid=True, xgrid=False)
    ax1.legend(loc="upper right", frameon=True)

    # Panel (b): Concurrency Milestone Gains (full C=1..128 from 1M bench_suite)
    c_milestones = [1, 4, 8, 16, 32, 64, 128]
    xb = np.arange(len(c_milestones))
    wb = 0.265

    vb_base = [base["concurrency"][f"c{c}"]["agg_gen_tok_s"] for c in c_milestones]
    vb_0u   = [mtp3["concurrency"][f"c{c}"]["agg_gen_tok_s"] for c in c_milestones]
    vb_fst  = [fast_mtp3["concurrency"][f"c{c}"]["agg_gen_tok_s"] for c in c_milestones]

    ax2.bar(xb - wb, vb_base, width=wb, label="Stock Baseline",             color=C_BASE, edgecolor="#FFF", lw=0.7)
    ax2.bar(xb,      vb_0u,   width=wb, label="./run.sh --0ulp (0ULP)",     color=C_MTP3, edgecolor="#FFF", lw=0.7)
    ax2.bar(xb + wb, vb_fst,  width=wb, label="./run.sh --fast (wht6)",     color=C_FAST, edgecolor="#FFF", lw=0.7)

    for i in range(len(c_milestones)):
        best_v = max(vb_0u[i], vb_fst[i])
        best_c = C_MTP3 if vb_0u[i] >= vb_fst[i] else C_FAST
        best_x = xb[i] if vb_0u[i] >= vb_fst[i] else xb[i] + wb
        mult = best_v / vb_base[i]
        ax2.text(best_x, best_v + 24, f"{best_v:,.0f}\n({mult:.2f}×)",
                 ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=best_c, linespacing=1.04)

    ax2.set_xticks(xb)
    ax2.set_xticklabels([f"C={c}" for c in c_milestones], fontsize=9.0, fontweight="semibold")
    ax2.set_ylim(0, max(max(vb_fst), max(vb_base)) * 1.24)
    ax2.set_ylabel("Aggregate Output Throughput (tok/s)")
    ax2.set_title("(b) Concurrency Ladder Gains (Radiance 2.5.0, --0ulp vs --fast)", loc="left", pad=9)
    style_ax(ax2, ygrid=True, xgrid=False)
    ax2.legend(loc="upper left", frameon=True)

    fig.suptitle("End-to-End Optimization Impact: Stock Baseline vs. Radiance 2.5.0 (--0ulp / --fast / --dflash2)",
                 fontsize=12.8, fontweight="bold", y=0.95)
    fig.text(0.5, 0.885,
             "Dual AMD R9700 (1385 MHz MCLK) · Single Compiled Binary (run.sh --0ulp = 0.000e+00 ULP; --fast = 9/10 Prompts 0.0000 KL, 0 Eval Regressions)",
             ha="center", fontsize=8.5, color="#525B6B")

    out = FIGS / "fig4_optimization_impact.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


# =============================================================================
# FIGURE 6: Production Tail Latency (p95 TTFT) & Total System Throughput
# =============================================================================
def make_fig6():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.3))
    fig.subplots_adjust(left=0.072, right=0.978, top=0.80, bottom=0.15, wspace=0.23)

    levels = [1, 2, 4, 8, 16, 32, 64, 128]
    x = np.arange(len(levels))

    ttft_base = [base["concurrency"][f"c{c}"]["p95_ttft_s"] for c in levels]
    ttft_0u   = [mtp3["concurrency"][f"c{c}"]["p95_ttft_s"] for c in levels]
    ttft_fst  = [fast_mtp3["concurrency"][f"c{c}"]["p95_ttft_s"] for c in levels]
    ttft_df2  = [dflash2["concurrency"][f"c{c}"]["p95_ttft_s"] for c in levels]

    # Panel (a): p95 TTFT vs Concurrency
    ax1.plot(x, ttft_base, label="Stock Baseline (No-Spec)",   color=C_BASE, marker="d", ls=":",  lw=1.9, ms=5.4, mec="#FFF", mew=0.6)
    ax1.plot(x, ttft_0u,   label="MTP-3 (--0ulp, LDS AR)",     color=C_MTP3, marker="s", ls="-",  lw=2.1, ms=5.8, mec="#FFF", mew=0.7)
    ax1.plot(x, ttft_df2,  label="DFlash2 (--dflash2)",        color=C_DF2,  marker="^", ls="--", lw=2.0, ms=5.8, mec="#FFF", mew=0.7)
    ax1.plot(x, ttft_fst,  label="MTP-3 (--fast, wht6)",       color=C_FAST, marker="D", ls="-",  lw=2.5, ms=6.2, mec="#FFF", mew=0.8)

    ttft_offsets = {
        4: (-20,  20),
        5: (-14,  24),
        6: (-22,  26),
        7: ( 12, -30),
    }
    for idx in [4, 5, 6, 7]:
        pct = (1.0 - ttft_fst[idx] / ttft_base[idx]) * 100.0
        ox, oy = ttft_offsets[idx]
        lbl = f"{ttft_fst[idx]:.2f}s\n(-{pct:.0f}%)" if pct >= 0 else f"{ttft_fst[idx]:.2f}s"
        ax1.annotate(lbl,
                     xy=(x[idx], ttft_fst[idx]),
                     xytext=(ox, oy),
                     textcoords="offset points", ha="center", fontsize=7.6,
                     fontweight="bold", color=C_FAST,
                     arrowprops=dict(arrowstyle="-", color=C_FAST, lw=0.75))

    ax1.annotate(f"{ttft_base[-1]:.2f}s\n(base)", xy=(7, ttft_base[-1]), xytext=(-14, 12),
                 textcoords="offset points", ha="right", fontsize=7.6, fontweight="semibold", color="#647082")

    ax1.set_xticks(x)
    ax1.set_xticklabels([str(c) for c in levels])
    ax1.set_xlim(-0.3, 7.85)
    ax1.set_ylim(-0.3, max(max(ttft_base), max(ttft_fst), max(ttft_df2)) * 1.18)
    ax1.set_xlabel("Concurrent Sessions (C)")
    ax1.set_ylabel("p95 Time-to-First-Token (seconds, lower is better)")
    ax1.set_title("(a) Tail Latency (p95 TTFT) Under Concurrency", loc="left", pad=9)
    style_ax(ax1, ygrid=True, xgrid=False)
    ax1.legend(loc="upper left", frameon=True)

    # Panel (b): Total System Throughput (Prompt + Generation tok/s)
    tot_base = [base["concurrency"][f"c{c}"]["agg_total_tok_s"] / 1000.0 for c in levels]
    tot_0u   = [mtp3["concurrency"][f"c{c}"]["agg_total_tok_s"] / 1000.0 for c in levels]
    tot_df2  = [dflash2["concurrency"][f"c{c}"]["agg_total_tok_s"] / 1000.0 for c in levels]
    tot_fst  = [fast_mtp3["concurrency"][f"c{c}"]["agg_total_tok_s"] / 1000.0 for c in levels]

    wb = 0.21
    ax2.bar(x - 1.5 * wb, tot_base, width=wb, label="Stock Baseline",         color=C_BASE, edgecolor="#FFF", lw=0.7)
    ax2.bar(x - 0.5 * wb, tot_0u,   width=wb, label="./run.sh --0ulp (0ULP)", color=C_MTP3, edgecolor="#FFF", lw=0.7)
    ax2.bar(x + 0.5 * wb, tot_df2,  width=wb, label="./run.sh --dflash2",     color=C_DF2,  edgecolor="#FFF", lw=0.7)
    ax2.bar(x + 1.5 * wb, tot_fst,  width=wb, label="./run.sh --fast (wht6)", color=C_FAST, edgecolor="#FFF", lw=0.7)

    for idx in [3, 4, 5, 6, 7]:
        best_v = max(tot_0u[idx], tot_df2[idx], tot_fst[idx])
        best_c = C_DF2 if tot_df2[idx] >= max(tot_0u[idx], tot_fst[idx]) else C_FAST
        best_x = x[idx] + (0.5 * wb if best_c == C_DF2 else 1.5 * wb)
        ax2.text(best_x, best_v + 0.18, f"{best_v:.1f}K",
                 ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=best_c)

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"C={c}" for c in levels], fontsize=8.6, fontweight="semibold")
    ax2.set_ylim(0, max(max(tot_fst), max(tot_base)) * 1.24)
    ax2.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0fK"))
    ax2.set_xlabel("Concurrent Sessions (C)")
    ax2.set_ylabel("Total System Throughput (k prompt+gen tok/s)")
    ax2.set_title("(b) Total Processed Throughput (Prompt + Output)", loc="left", pad=9)
    style_ax(ax2, ygrid=True, xgrid=False)
    ax2.legend(loc="upper left", frameon=True)

    fig.suptitle("Production Serving Tail Latency & Total Throughput Scaling (Radiance 2.5.0, C = 1 to 128)",
                 fontsize=13.0, fontweight="bold", y=0.95)
    c32_drop = (1.0 - ttft_fst[5] / ttft_base[5]) * 100.0
    fig.text(0.5, 0.885,
             f"1M Server Config (max-num-seqs=32) · C=32 p95 TTFT Cut {c32_drop:.0f}% ({ttft_base[5]:.2f}s to {ttft_fst[5]:.2f}s) · Peak Total Throughput {max(tot_fst)*1000:,.0f} tok/s (--fast @ C=64)",
             ha="center", fontsize=8.5, color="#525B6B")

    out = FIGS / "fig6_latency_ttft_scaling.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig6()
    print("All 5 figures generated successfully.")
