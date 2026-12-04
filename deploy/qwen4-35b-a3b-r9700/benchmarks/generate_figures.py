#!/usr/bin/env python3
"""Generate research-paper-grade (300 DPI) benchmark figures for Qwen4-35B-A3B on 2x AMD R9700."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

# Load benchmark JSONs
mtp3 = json.loads((DATA / "mtp3.json").read_text())
nospec = json.loads((DATA / "nospec.json").read_text())
dflash2 = json.loads((DATA / "dflash2.json").read_text())
base = json.loads((DATA / "00_baseline.json").read_text())
final_mtp = json.loads((DATA / "16b_final_production_mtp3.json").read_text())
final_df2 = json.loads((DATA / "15h_df2_gated32.json").read_text())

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
    "legend.fontsize": 8.8,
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
C_MTP3   = "#D95F02"  # Vermilion orange (MTP-3 lossless)
C_DF2    = "#009E73"  # Emerald teal (DFlash2 lossless)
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

def fmt_k(v):
    if v >= 10000:
        return f"{v/1000:.0f}K"
    if v >= 1000:
        return f"{v/1000:.1f}K" if (v % 1000) >= 100 else f"{v/1000:.0f}K"
    return str(int(v))


# =============================================================================
# FIGURE 1: Context-Length Scaling (PP & TG from 635 -> 124,069 tokens)
# =============================================================================
def make_fig1():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.1))
    fig.subplots_adjust(left=0.07, right=0.975, top=0.81, bottom=0.145, wspace=0.22)

    series = [
        ("No-Spec (Exact 0ULP)", nospec["context_scaling"], C_NOSPEC, "o", "--", 2.0),
        ("MTP-3 (Lossless 0ULP)", mtp3["context_scaling"], C_MTP3, "s", "-", 2.3),
        ("DFlash2 (Lossless 0ULP)", dflash2["context_scaling"], C_DF2, "^", "-", 2.3),
    ]

    # Shared x positions (exact prompt_tokens)
    pts = [e["prompt_tokens"] for e in mtp3["context_scaling"]]
    x_ticks = pts
    x_labels = [f"{p/1000:.1f}K" if p < 10000 else f"{round(p/1000)}K" for p in pts]
    x_labels[0] = "0.6K"

    # Panel (a): Prefill Throughput
    for label, rows, col, mk, ls, lw in series:
        xs = [r["prompt_tokens"] for r in rows]
        ys = [r["prefill_tok_s"] / 1000.0 for r in rows]
        ax1.plot(xs, ys, label=label, color=col, marker=mk, linestyle=ls,
                 linewidth=lw, markersize=6.2, markeredgecolor="#FFFFFF", markeredgewidth=0.7)

    # Annotate key TTFT milestones on DFlash2 / MTP-3 peak curve
    df_rows = dflash2["context_scaling"]
    ttft_idxs = [3, 5, 6, 7, 8]  # 4.4K, 17.6K, 35.3K, 70.9K, 124K
    offsets_pp = {3: (0, -22), 5: (0, 12), 6: (0, 12), 7: (0, 12), 8: (-8, -24)}
    for idx in ttft_idxs:
        r = df_rows[idx]
        ox, oy = offsets_pp[idx]
        ax1.annotate(
            f"{r['prefill_tok_s']/1000:.1f}K\n({r['ttft_s']:.2f}s)",
            xy=(r["prompt_tokens"], r["prefill_tok_s"] / 1000.0),
            xytext=(ox, oy), textcoords="offset points",
            ha="center", va="center", fontsize=7.6, color="#1D352D",
            fontweight="semibold",
            bbox=dict(boxstyle="round,pad=0.2", fc="#F4FBF8", ec=C_DF2, lw=0.6, alpha=0.92),
        )

    ax1.set_xscale("log", base=2)
    ax1.set_xticks(x_ticks)
    ax1.set_xticklabels(x_labels)
    ax1.xaxis.set_minor_locator(mticker.NullLocator())
    ax1.set_ylim(5.0, 20.5)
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
                 linewidth=lw, markersize=6.2, markeredgecolor="#FFFFFF", markeredgewidth=0.7)

    # Annotate key TG points cleanly (zero overlap)
    r_df_peak = df_rows[1]
    ax2.annotate(f"{r_df_peak['decode_tok_s']:.0f} tok/s",
                 xy=(r_df_peak["prompt_tokens"], r_df_peak["decode_tok_s"]),
                 xytext=(8, 9), textcoords="offset points", ha="left",
                 fontsize=8.2, fontweight="bold", color=C_DF2)
    r_df_end = df_rows[-1]
    ax2.annotate(f"{r_df_end['decode_tok_s']:.0f} tok/s\n(124K ctx)",
                 xy=(r_df_end["prompt_tokens"], r_df_end["decode_tok_s"]),
                 xytext=(-6, 26), textcoords="offset points", ha="right",
                 fontsize=8.0, fontweight="bold", color=C_DF2,
                 arrowprops=dict(arrowstyle="-", color=C_DF2, lw=0.85))

    # MTP-3 peak at 2.2K and 71K
    mtp_rows = mtp3["context_scaling"]
    ax2.annotate(f"{mtp_rows[2]['decode_tok_s']:.0f} tok/s",
                 xy=(mtp_rows[2]["prompt_tokens"], mtp_rows[2]["decode_tok_s"]),
                 xytext=(0, 10), textcoords="offset points", ha="center",
                 fontsize=8.2, fontweight="bold", color=C_MTP3)
    ax2.annotate(f"{mtp_rows[7]['decode_tok_s']:.0f} tok/s\n(71K ctx)",
                 xy=(mtp_rows[7]["prompt_tokens"], mtp_rows[7]["decode_tok_s"]),
                 xytext=(-26, 24), textcoords="offset points", ha="center",
                 fontsize=7.9, fontweight="bold", color=C_MTP3,
                 arrowprops=dict(arrowstyle="-", color=C_MTP3, lw=0.85))

    # No-spec start (above line, clear of legend) and end
    ns_rows = nospec["context_scaling"]
    ax2.annotate(f"{ns_rows[0]['decode_tok_s']:.0f} tok/s",
                 xy=(ns_rows[0]["prompt_tokens"], ns_rows[0]["decode_tok_s"]),
                 xytext=(2, 9), textcoords="offset points", ha="left",
                 fontsize=8.0, fontweight="semibold", color=C_NOSPEC)
    ax2.annotate(f"{ns_rows[-1]['decode_tok_s']:.0f} tok/s\n(-6.7% @ 124K)",
                 xy=(ns_rows[-1]["prompt_tokens"], ns_rows[-1]["decode_tok_s"]),
                 xytext=(-24, -27), textcoords="offset points", ha="center",
                 fontsize=7.8, fontweight="semibold", color=C_NOSPEC,
                 arrowprops=dict(arrowstyle="-", color=C_NOSPEC, lw=0.8))

    ax2.set_xscale("log", base=2)
    ax2.set_xticks(x_ticks)
    ax2.set_xticklabels(x_labels)
    ax2.xaxis.set_minor_locator(mticker.NullLocator())
    ax2.set_ylim(120, 380)
    ax2.set_xlabel("Prompt Length (tokens, zero prefix cache)")
    ax2.set_ylabel("Decode Throughput (tok/s, post-TTFT)")
    ax2.set_title("(b) Single-Stream Decode Throughput (TG192)", loc="left", pad=9)
    style_ax(ax2, ygrid=True, xgrid=True)
    ax2.legend(loc="lower left", frameon=True)

    fig.suptitle("Qwen4-35B-A3B Context-Length Scaling (0.6K to 124K Tokens)",
                 fontsize=13.5, fontweight="bold", y=0.955)
    fig.text(0.5, 0.892,
             "2× AMD Radeon AI PRO R9700 (TP=2, PCIe 5.0 x8/x8 P2P) · Radiance 2.4.1 · BF16 KV / FP32 GDN · 0.000e+00 ULP Lossless · Zero Prefix Cache",
             ha="center", fontsize=9.0, color="#525B6B")

    out = ROOT / "figures" / "fig1_context_scaling.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


# =============================================================================
# FIGURE 2: Concurrency Scaling (C=1..128) & Throughput-Latency Pareto Frontier
# =============================================================================
def make_fig2():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.1))
    fig.subplots_adjust(left=0.075, right=0.975, top=0.81, bottom=0.145, wspace=0.23)

    levels = [1, 2, 4, 8, 16, 32, 64, 128]
    x_pos = np.arange(len(levels))

    y_base   = [base["concurrency"][f"c{c}"]["agg_gen_tok_s"] for c in levels]
    y_nospec = [nospec["concurrency"][f"c{c}"]["agg_gen_tok_s"] for c in levels]
    y_mtp3   = [mtp3["concurrency"][f"c{c}"]["agg_gen_tok_s"] for c in levels]
    y_df2    = [dflash2["concurrency"][f"c{c}"]["agg_gen_tok_s"] for c in levels]

    # Panel (a): Aggregate Output Throughput vs Concurrency
    ax1.plot(x_pos, y_base,   label="Stock Baseline (No-Spec)", color=C_BASE,   marker="d", ls=":",  lw=1.9, ms=5.5, mec="#FFF", mew=0.6)
    ax1.plot(x_pos, y_nospec, label="Optimized No-Spec (0ULP)", color=C_NOSPEC, marker="o", ls="--", lw=2.0, ms=6.0, mec="#FFF", mew=0.6)
    ax1.plot(x_pos, y_df2,    label="DFlash2 (Gated @ C>32)",   color=C_DF2,    marker="^", ls="-",  lw=2.3, ms=6.5, mec="#FFF", mew=0.7)
    ax1.plot(x_pos, y_mtp3,   label="MTP-3 (Lossless 0ULP)",    color=C_MTP3,   marker="s", ls="-",  lw=2.4, ms=6.2, mec="#FFF", mew=0.7)

    # Subtle shaded crossover regions (labels cleanly anchored at bottom whitespace)
    ax1.axvspan(0.5, 5.2, color=C_DF2, alpha=0.05)
    ax1.axvspan(5.2, 7.35, color=C_MTP3, alpha=0.05)
    ax1.text(2.85, 70, "DFlash2 leads C=1–32", ha="center", va="bottom",
             fontsize=8.0, color=C_DF2, fontweight="semibold")
    ax1.text(6.28, 70, "MTP-3 leads C=64–128", ha="center", va="bottom",
             fontsize=8.0, color=C_MTP3, fontweight="semibold")

    # Direct endpoint & key callouts (zero overlap)
    ax1.annotate(f"{y_mtp3[-1]:,.0f} tok/s\n(2.17× baseline)",
                 xy=(7, y_mtp3[-1]), xytext=(-24, 16), textcoords="offset points",
                 ha="right", fontsize=8.2, fontweight="bold", color=C_MTP3,
                 arrowprops=dict(arrowstyle="-", color=C_MTP3, lw=0.85))
    ax1.annotate(f"{y_df2[5]:,.0f}", xy=(5, y_df2[5]), xytext=(-12, 10), textcoords="offset points",
                 ha="center", fontsize=8.0, fontweight="bold", color=C_DF2)
    ax1.annotate(f"{y_nospec[-1]:,.0f}", xy=(7, y_nospec[-1]), xytext=(-10, -34), textcoords="offset points",
                 ha="center", fontsize=8.0, fontweight="semibold", color=C_NOSPEC,
                 arrowprops=dict(arrowstyle="-", color=C_NOSPEC, lw=0.8))
    ax1.annotate(f"{y_base[-1]:,.0f}", xy=(7, y_base[-1]), xytext=(-12, 9), textcoords="offset points",
                 ha="center", fontsize=8.0, fontweight="semibold", color="#647082")

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([str(c) for c in levels])
    ax1.set_ylim(0, 2020)
    ax1.set_xlim(-0.3, 7.35)
    ax1.set_xlabel("Concurrent Sessions (C)")
    ax1.set_ylabel("Aggregate Output Throughput (tok/s)")
    ax1.set_title("(a) Aggregate Generation Throughput Scaling", loc="left", pad=9)
    style_ax(ax1, ygrid=True, xgrid=False)
    ax1.legend(loc="upper left", frameon=True)

    # Panel (b): Pareto Frontier (Aggregate tok/s vs Per-User Decode Speed)
    u_nospec = [nospec["concurrency"][f"c{c}"]["median_user_tok_s"] for c in levels]
    u_mtp3   = [mtp3["concurrency"][f"c{c}"]["median_user_tok_s"] for c in levels]
    u_df2    = [dflash2["concurrency"][f"c{c}"]["median_user_tok_s"] for c in levels]
    u_base   = [base["concurrency"][f"c{c}"]["median_req_tok_s"] for c in levels]

    ax2.plot(y_base,   u_base,   label="Stock Baseline",          color=C_BASE,   marker="d", ls=":",  lw=1.8, ms=5.2, mec="#FFF", mew=0.6)
    ax2.plot(y_nospec, u_nospec, label="Optimized No-Spec",       color=C_NOSPEC, marker="o", ls="--", lw=2.0, ms=5.8, mec="#FFF", mew=0.6)
    ax2.plot(y_df2,    u_df2,    label="DFlash2 (Lossless)",      color=C_DF2,    marker="^", ls="-",  lw=2.3, ms=6.5, mec="#FFF", mew=0.7)
    ax2.plot(y_mtp3,   u_mtp3,   label="MTP-3 (Lossless)",        color=C_MTP3,   marker="s", ls="-",  lw=2.4, ms=6.2, mec="#FFF", mew=0.7)

    # Interactive reading speed threshold (20 tok/s/user)
    ax2.axhline(20, color="#A83232", linestyle=":", linewidth=1.1, alpha=0.75)
    ax2.text(110, 25, "20 tok/s interactive reading threshold", fontsize=7.8, color="#A83232", style="italic")

    # Label concurrency markers along Pareto frontier (clean separation)
    pareto_labels_df2 = {0: ("C=1", (6, 7)), 2: ("C=4", (8, 8)), 4: ("C=16", (6, 8)), 5: ("C=32", (4, 10))}
    for i, (txt, (ox, oy)) in pareto_labels_df2.items():
        ax2.annotate(txt, xy=(y_df2[i], u_df2[i]), xytext=(ox, oy), textcoords="offset points",
                     fontsize=7.6, color=C_DF2, fontweight="bold")
    ax2.annotate("C=64", xy=(y_mtp3[6], u_mtp3[6]), xytext=(-26, 20), textcoords="offset points",
                 ha="center", fontsize=7.6, color=C_MTP3, fontweight="bold",
                 arrowprops=dict(arrowstyle="-", color=C_MTP3, lw=0.75))
    ax2.annotate("C=128\n(21.8 tok/s/u)", xy=(y_mtp3[7], u_mtp3[7]), xytext=(-8, 36), textcoords="offset points",
                 ha="center", fontsize=7.6, color=C_MTP3, fontweight="bold",
                 arrowprops=dict(arrowstyle="-", color=C_MTP3, lw=0.75))

    ax2.set_xlim(80, 1890)
    ax2.set_ylim(0, 325)
    ax2.set_xlabel("Aggregate Output Throughput (tok/s)")
    ax2.set_ylabel("Per-User Decode Speed (median tok/s/user)")
    ax2.set_title("(b) Throughput–Latency Pareto Frontier (Upper-Right is Better)", loc="left", pad=9)
    style_ax(ax2, ygrid=True, xgrid=True)
    ax2.legend(loc="upper right", frameon=True)

    fig.suptitle("Multi-User Serving Throughput & Pareto Frontier (C = 1 to 128 Sessions)",
                 fontsize=13.5, fontweight="bold", y=0.955)
    fig.text(0.5, 0.892,
             "512+ Unique Prompt Tokens & 128 Output Tokens / Request · Zero Prefix Cache · 10,381 Total tok/s Peak @ C=128 (MTP-3)",
             ha="center", fontsize=9.0, color="#525B6B")

    out = ROOT / "figures" / "fig2_concurrency_pareto.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


# =============================================================================
# FIGURE 3: Real-World Workload Domain Decode Throughput
# =============================================================================
def make_fig3():
    fig, ax = plt.subplots(figsize=(11.2, 5.2))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.80, bottom=0.16)

    order = ["Math & Logic", "Code (Python)", "Structured JSON", "Long-Context 4K", "Technical Prose"]
    v_ns  = [nospec["domains"][k]["decode_tok_s"] for k in order]
    v_mtp = [mtp3["domains"][k]["decode_tok_s"] for k in order]
    v_df2 = [dflash2["domains"][k]["decode_tok_s"] for k in order]

    # Append Mean across all 5 domains
    labels = order + ["5-Domain\nMean"]
    v_ns.append(float(np.mean(v_ns)))
    v_mtp.append(float(np.mean(v_mtp)))
    v_df2.append(float(np.mean(v_df2)))

    x = np.arange(len(labels))
    w = 0.255

    b1 = ax.bar(x - w, v_ns,  width=w, label="No-Spec (Exact 0ULP)",   color=C_NOSPEC, edgecolor="#FFFFFF", linewidth=0.7)
    b2 = ax.bar(x,     v_mtp, width=w, label="MTP-3 (Lossless 0ULP)",  color=C_MTP3,   edgecolor="#FFFFFF", linewidth=0.7)
    b3 = ax.bar(x + w, v_df2, width=w, label="DFlash2 (Lossless 0ULP)", color=C_DF2,   edgecolor="#FFFFFF", linewidth=0.7)

    # Separator line before Mean
    ax.axvline(4.5, color="#B8C1CE", linestyle="--", linewidth=1.0)

    # Direct bar annotations + speedup multipliers
    for i in range(len(labels)):
        ax.text(x[i] - w, v_ns[i] + 5,  f"{v_ns[i]:.0f}", ha="center", va="bottom",
                fontsize=8.2, fontweight="semibold", color=C_NOSPEC)
        ax.text(x[i],     v_mtp[i] + 5, f"{v_mtp[i]:.0f}\n({v_mtp[i]/v_ns[i]:.2f}×)", ha="center", va="bottom",
                fontsize=7.8, fontweight="bold", color=C_MTP3, linespacing=1.05)
        ax.text(x[i] + w, v_df2[i] + 5, f"{v_df2[i]:.0f}\n({v_df2[i]/v_ns[i]:.2f}×)", ha="center", va="bottom",
                fontsize=7.8, fontweight="bold", color=C_DF2, linespacing=1.05)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.2, fontweight="semibold")
    ax.set_ylim(0, 480)
    ax.set_ylabel("Decode Throughput (tok/s, post-TTFT, TG256)")
    style_ax(ax, ygrid=True, xgrid=False)
    ax.legend(loc="upper right", ncol=3, frameon=True)

    fig.suptitle("Real-World Single-Stream Decode Performance Across Task Domains",
                 fontsize=13.5, fontweight="bold", y=0.95)
    fig.text(0.5, 0.885,
             "Zero-Cache Greedy Generation (256 Output Tokens, 2-Trial Median) · Speedup Multipliers Relative to Exact 0ULP No-Spec Baseline",
             ha="center", fontsize=9.0, color="#525B6B")

    out = ROOT / "figures" / "fig3_domain_workloads.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


# =============================================================================
# FIGURE 4: End-to-End 0ULP Optimization Progression (Baseline vs Final)
# =============================================================================
def make_fig4():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.1))
    fig.subplots_adjust(left=0.075, right=0.975, top=0.80, bottom=0.165, wspace=0.24)

    # Panel (a): Single-Stream Core Benchmarks (normalized or split bar? Use 2 clean bar groups: Decode & Prefill)
    # Better yet: Panel (a) = Single-Stream Decode & Prefill (% speedup over baseline, with raw values printed!)
    metrics_a = [
        ("Decode\nShort",  base["decode"]["decode_short_tok_s"],  final_mtp["decode"]["decode_short_tok_s"],  final_df2["decode"]["decode_short_tok_s"], "tok/s"),
        ("Decode\n4K Ctx", base["decode"]["decode_4k_tok_s"],     final_mtp["decode"]["decode_4k_tok_s"],     final_df2["decode"]["decode_4k_tok_s"],    "tok/s"),
        ("Prefill\n4K",    base["prefill"]["prefill_4k_tok_s"],   final_mtp["prefill"]["prefill_4k_tok_s"],   final_df2["prefill"]["prefill_4k_tok_s"],  "K/s"),
        ("Prefill\n16K",   base["prefill"]["prefill_16k_tok_s"],  final_mtp["prefill"]["prefill_16k_tok_s"],  final_df2["prefill"]["prefill_16k_tok_s"], "K/s"),
    ]
    xa = np.arange(len(metrics_a))
    w = 0.255
    r_base = [1.0] * len(metrics_a)
    r_mtp  = [m[2] / m[1] for m in metrics_a]
    r_df2  = [m[3] / m[1] for m in metrics_a]

    ax1.bar(xa - w, r_base, width=w, label="Stock Baseline (1.00×)",    color=C_BASE, edgecolor="#FFF", lw=0.7)
    ax1.bar(xa,     r_mtp,  width=w, label="Final MTP-3 (0ULP)",        color=C_MTP3, edgecolor="#FFF", lw=0.7)
    ax1.bar(xa + w, r_df2,  width=w, label="Final DFlash2 (0ULP)",      color=C_DF2,  edgecolor="#FFF", lw=0.7)
    ax1.axhline(1.0, color="#6D7788", linestyle="-", linewidth=0.8, alpha=0.6)

    for i, (_, bv, mv, dv, unit) in enumerate(metrics_a):
        fmt = (lambda v: f"{v/1000:.1f}K") if unit == "K/s" else (lambda v: f"{v:.0f}")
        ax1.text(xa[i] - w, 1.04, fmt(bv), ha="center", va="bottom", fontsize=7.5, color="#556070", fontweight="semibold")
        # Stagger Prefill 4K/16K slightly vertically so adjacent labels never crowd
        extra_m = 0.05 if unit == "K/s" and r_mtp[i] >= r_df2[i] else 0.0
        extra_d = 0.05 if unit == "K/s" and r_df2[i] > r_mtp[i] else 0.0
        ax1.text(xa[i] - (0.02 if unit == "K/s" else 0.0), r_mtp[i] + 0.04 + extra_m,
                 f"+{(r_mtp[i]-1)*100:.0f}%\n({fmt(mv)})", ha="center", va="bottom",
                 fontsize=7.2, fontweight="bold", color=C_MTP3, linespacing=1.05)
        ax1.text(xa[i] + w + (0.04 if unit == "K/s" else 0.0), r_df2[i] + 0.04 + extra_d,
                 f"+{(r_df2[i]-1)*100:.0f}%\n({fmt(dv)})", ha="center", va="bottom",
                 fontsize=7.2, fontweight="bold", color=C_DF2, linespacing=1.05)

    ax1.set_xticks(xa)
    ax1.set_xticklabels([m[0] for m in metrics_a], fontsize=9.0, fontweight="semibold")
    ax1.set_ylim(0, 2.78)
    ax1.set_ylabel("Speedup Relative to Stock Baseline (×)")
    ax1.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f×"))
    ax1.set_title("(a) Single-Stream Decode & Prefill Gains", loc="left", pad=9)
    style_ax(ax1, ygrid=True, xgrid=False)
    ax1.legend(loc="upper right", frameon=True)

    # Panel (b): Concurrency Milestone Gains (Absolute tok/s, Baseline vs Final MTP-3 & Best)
    c_milestones = [1, 4, 8, 16, 32, 64, 128]
    xb = np.arange(len(c_milestones))
    wb = 0.36
    b_vals = [base["concurrency"][f"c{c}"]["agg_gen_tok_s"] for c in c_milestones]
    f_vals = [final_mtp["concurrency"][f"c{c}"]["agg_gen_tok_s"] for c in c_milestones]

    ax2.bar(xb - wb/2, b_vals, width=wb, label="Stock Baseline",           color=C_BASE, edgecolor="#FFF", lw=0.7)
    ax2.bar(xb + wb/2, f_vals, width=wb, label="Final Optimized (MTP-3)",  color=C_MTP3, edgecolor="#FFF", lw=0.7)

    for i, c in enumerate(c_milestones):
        pct = (f_vals[i] / b_vals[i] - 1.0) * 100.0
        ax2.text(xb[i] - wb/2, b_vals[i] + 22, f"{b_vals[i]:.0f}", ha="center", va="bottom",
                 fontsize=7.4, color="#556070", fontweight="semibold")
        ax2.text(xb[i] + wb/2, f_vals[i] + 22, f"{f_vals[i]:.0f}\n(+{pct:.0f}%)", ha="center", va="bottom",
                 fontsize=7.4, fontweight="bold", color=C_MTP3, linespacing=1.05)

    ax2.set_xticks(xb)
    ax2.set_xticklabels([f"C={c}" for c in c_milestones], fontsize=8.8, fontweight="semibold")
    ax2.set_ylim(0, 2050)
    ax2.set_ylabel("Aggregate Output Throughput (tok/s)")
    ax2.set_title("(b) Multi-Session Concurrency Gains (C = 1 to 128)", loc="left", pad=9)
    style_ax(ax2, ygrid=True, xgrid=False)
    ax2.legend(loc="upper left", frameon=True)

    # Subtle 0ULP verification stamp placed cleanly in upper-left whitespace below legend (zero bar overlap)
    ax2.text(0.025, 0.78,
             "Oracle Check: 0.000e+00 ULP (0 mismatches)\nAll kernels & bf16x12 weights strictly bit-exact",
             transform=ax2.transAxes, ha="left", va="top", fontsize=7.6, color="#1D352D",
             bbox=dict(boxstyle="round,pad=0.35", fc="#F2FAF6", ec=C_DF2, lw=0.8))

    fig.suptitle("End-to-End 0ULP Optimization Impact: Stock Radiance vs. Tuned Dual-R9700",
                 fontsize=13.5, fontweight="bold", y=0.955)
    fig.text(0.5, 0.892,
             "VREG1 Attention · Zero-Spill INT8 WMMA · 8-Wave HC · MoE Double-K · 4-Slice FlashOverlap · Hybrid 0ULP bf16x12 · OverDrive (330W / 1380 MHz MCLK)",
             ha="center", fontsize=8.7, color="#525B6B")

    out = ROOT / "figures" / "fig4_optimization_impact.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
