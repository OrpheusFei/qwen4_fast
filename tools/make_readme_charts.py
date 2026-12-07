#!/usr/bin/env python3
"""Generate publication-grade dark-mode benchmark charts for qwen4_fast README."""
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import FuncFormatter

OUT_DIR = "/home/ubuntu/qwen4_fast/assets"
os.makedirs(OUT_DIR, exist_ok=True)

# Clean GitHub-dark palette
BG       = "#0d1117"
PANEL    = "#161b22"
GRID     = "#30363d"
TEXT     = "#e6edf3"
MUTED    = "#8b949e"
CYAN     = "#39d0d8"
BLUE     = "#58a6ff"
GREEN    = "#3fb950"
PURPLE   = "#bc8cff"
AMBER    = "#d29922"
CORAL    = "#f78166"
RED      = "#f85149"
SLATE    = "#484f58"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT,
    "text.color": TEXT,
    "xtick.color": MUTED,
    "ytick.color": TEXT,
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "legend.facecolor": PANEL,
    "legend.edgecolor": GRID,
})


def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(True, axis=grid_axis, color=GRID, linestyle="--", linewidth=0.7, alpha=0.65)
    ax.set_axisbelow(True)


# =============================================================================
# CHART 1: Short-Context Speed & Latency Head-to-Head (1x RTX 5090)
# =============================================================================
def make_chart_comparison():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.4), dpi=220, gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.patch.set_facecolor(BG)

    # Left: HumanEval-164 Coding Throughput
    labels = [
        "qwen4_fast --fp4\n(peak problem)",
        "qwen4_fast --fp6\n(peak, exact BF16 LM)",
        "qwen4_fast --fp4\n(164-problem avg)",
        "qwengine*\n(reported peak)",
        "qwen4_fast --fp6\n(164-prob avg · 94.5%)",
        "BF16 Ref (unquant)\n(164-prob avg · 92.7%)",
        "Perence V24*\n(closed, internal)",
    ]
    vals = [1679.3, 1567.6, 1480.9, 1400.0, 1354.9, 1197.0, 1083.0]
    colors = [CYAN, PURPLE, BLUE, SLATE, "#8957e5", "#3b5978", SLATE]
    hatches = ["", "", "", "//", "", "", "//"]

    y = np.arange(len(labels))[::-1]
    bars = ax1.barh(y, vals, height=0.62, color=colors, edgecolor="#0d1117", linewidth=0.8)
    for bar, h in zip(bars, hatches):
        if h:
            bar.set_hatch(h)
            bar.set_edgecolor("#6e7681")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.3)
    ax1.set_xlim(0, 1980)
    ax1.set_xlabel("Tokens / second (higher is better)", fontsize=10, labelpad=8)
    ax1.set_title("HumanEval-164 Coding Speed (1× RTX 5090)", pad=12, color=TEXT)
    style_ax(ax1, grid_axis="x")

    for yi, v, c in zip(y, vals, colors):
        suffix = "+" if v == 1400.0 else ""
        fw = "bold" if c != SLATE else "normal"
        col = TEXT if c != SLATE else MUTED
        ax1.text(v + 24, yi, f"{v:,.0f}{suffix} tok/s", va="center", ha="left", fontsize=9.5, fontweight=fw, color=col)

    ax1.text(0.0, -0.21, "*External engine figures from published reports; qwen4_fast runs inside default 256K-allocated binary.",
             transform=ax1.transAxes, fontsize=8.1, color=MUTED)

    # Right: Latency Breakdown (ms, lower is better)
    metrics = ["T=1 Raw\n(no-spec)", "T=8 Verify\n(target)", "Full Spec Step\n(draft+ver+rb)", "DFlash2 Draft\n(K=8, ms)"]
    fp4_ms = [2.629, 4.176, 4.190, 0.326]
    fp6_ms = [2.942, 4.330, 4.712, 0.327]
    qwe_ms = [3.080, 4.150, 4.543, 0.370]
    per_ms = [np.nan, 4.960, 5.410, 0.397]

    x = np.arange(len(metrics))
    w = 0.20
    b1 = ax2.bar(x - 1.5*w, fp4_ms, w, label="qwen4_fast --fp4", color=CYAN)
    b2 = ax2.bar(x - 0.5*w, fp6_ms, w, label="qwen4_fast --fp6 (exact BF16 LM)", color=PURPLE)
    b3 = ax2.bar(x + 0.5*w, qwe_ms, w, label="qwengine (open)", color="#6e7681", hatch="//", edgecolor=PANEL)
    b4 = ax2.bar(x + 1.5*w, [0 if np.isnan(v) else v for v in per_ms], w, label="Perence V24 (closed)", color="#484f58", hatch="..", edgecolor=PANEL)

    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics, fontsize=9.3)
    ax2.set_ylim(0, 7.15)
    ax2.set_ylabel("Latency in milliseconds (lower is better)", fontsize=10, labelpad=8)
    ax2.set_title("Per-Step Kernel Latency Comparison (ms)", pad=12, color=TEXT)
    style_ax(ax2, grid_axis="y")
    ax2.legend(loc="upper left", ncol=2, fontsize=8.0, frameon=True, columnspacing=1.0, handletextpad=0.5)

    for bars_grp, vals_grp, col in [(b1, fp4_ms, CYAN), (b2, fp6_ms, PURPLE), (b3, qwe_ms, MUTED), (b4, per_ms, MUTED)]:
        for bar, v in zip(bars_grp, vals_grp):
            if np.isnan(v):
                continue
            txt = f"{v:.2f}" if v >= 1.0 else f"{v:.2f}"
            ax2.text(bar.get_x() + bar.get_width()/2, v + 0.11, txt,
                     ha="center", va="bottom", fontsize=7.5, color=col, fontweight="bold" if col in (CYAN, PURPLE) else "normal")

    fig.suptitle("qwen4_fast (Waves 20–21) — Short-Context Speed & Latency on 1× RTX 5090", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.05, 1, 0.94])
    out = os.path.join(OUT_DIR, "chart_engine_comparison.png")
    plt.savefig(out, dpi=220, facecolor=BG)
    plt.close(fig)
    print("Saved", out)


# =============================================================================
# CHART 2: Long-Context Scaling (2K -> 1,000,000 Tokens on 1x RTX 5090)
# =============================================================================
def make_chart_longctx():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.5), dpi=220)
    fig.patch.set_facecolor(BG)

    ctx_all  = np.array([2048, 4096, 8192, 32768, 131072, 261632, 524288, 1000000])
    ctx_lbls = ["2K", "4K", "8K", "32K", "128K", "256K", "512K", "1M"]
    xpos     = np.arange(len(ctx_all))

    # Left: Decode Speed (tok/s)
    # 2K-256K = FP8 KV (default); 512K-1M = INT4 KV (1M mode)
    fp4_df2   = [881.3, 709.8, 838.9, 763.7, 521.7, 401.2, 283.2, 181.9]
    fp4_nospec= [373.8, 368.1, 361.5, 324.4, 238.3, 177.9, 103.3, np.nan]
    fp6_x     = [0, 2, 3, 4, 5]
    fp6_df2   = [594.1, 667.4, 664.6, 429.2, 333.3]

    # Shade FP8 KV vs INT4 KV zones
    ax1.axvspan(-0.4, 5.45, color="#1f6feb", alpha=0.06)
    ax1.axvspan(5.45, 7.45, color="#bc8cff", alpha=0.08)
    ax1.text(2.5, 975, "Default FP8 KV (27.8 GiB)", ha="center", va="top", fontsize=8.8, color=BLUE, fontweight="bold")
    ax1.text(6.45, 975, "INT4 KV\n(30.9 GiB)", ha="center", va="top", fontsize=8.8, color=PURPLE, fontweight="bold")

    ax1.axhline(380.4, color=AMBER, linestyle=":", linewidth=1.2, alpha=0.75)
    ax1.text(7.32, 392, "Raw 0-ctx (380 tok/s)", ha="right", va="bottom", fontsize=8.2, color=AMBER)

    ax1.plot(xpos, fp4_df2, color=CYAN, marker="o", markersize=7.5, linewidth=2.6, label="--fp4 DFlash2 (lossless, 100% Needle PASS)", zorder=5)
    ax1.plot(fp6_x, fp6_df2, color=PURPLE, marker="s", markersize=6.2, linewidth=2.0, linestyle="--", label="--fp6 DFlash2 (exact BF16 LM)", zorder=4)
    ax1.plot(xpos[:7], fp4_nospec[:7], color=AMBER, marker="^", markersize=6.2, linewidth=2.0, label="--fp4 NoSpec Raw (1 tok/step)", zorder=4)

    # Point annotations on main DFlash2 curve
    offsets = [(0, 12), (0, -18), (0, 12), (0, 12), (0, 12), (0, 12), (0, 12), (0, 12)]
    for xi, v, (dx, dy) in zip(xpos, fp4_df2, offsets):
        ax1.annotate(f"{v:.0f}", (xi, v), textcoords="offset points", xytext=(dx, dy),
                     ha="center", fontsize=8.8, fontweight="bold", color=CYAN)
    for xi, v in zip([0, 3, 5, 6], [373.8, 324.4, 177.9, 103.3]):
        ax1.annotate(f"{v:.0f}", (xi, v), textcoords="offset points", xytext=(0, -15),
                     ha="center", fontsize=8.2, color=AMBER)

    ax1.set_xticks(xpos)
    ax1.set_xticklabels(ctx_lbls, fontsize=9.5, fontweight="bold")
    ax1.set_xlim(-0.4, 7.45)
    ax1.set_ylim(0, 1020)
    ax1.set_xlabel("Filled Context Length (tokens)", fontsize=10, labelpad=8)
    ax1.set_ylabel("Decode Speed (tok/s)", fontsize=10, labelpad=8)
    ax1.set_title("Decode Scaling: 2K → 1,000,000 Tokens (100% Needle PASS)", pad=12)
    style_ax(ax1, grid_axis="y")
    ax1.legend(loc="lower left", fontsize=8.4, frameon=True)

    # Right: Prefill Speed (Wave 19 vs Wave 21)
    pf_w21 = [19241, 18582, 17596, 15224, 9015, 5712, 2955, 1656]
    pf_w19 = [9475,  9240,  8730,  6622,  3313, 1988, 1098, np.nan]

    ax2.plot(xpos, [v/1000 for v in pf_w21], color=GREEN, marker="o", markersize=7.5, linewidth=2.6, label="Wave 21 (--fp4, C=2688 + Par Conv1D)", zorder=5)
    ax2.plot(xpos[:7], [v/1000 for v in pf_w19[:7]], color=SLATE, marker="o", markersize=5.5, linewidth=1.9, linestyle="--", label="Wave 19 Baseline (C=512)", zorder=4)
    ax2.fill_between(xpos[:7], [v/1000 for v in pf_w19[:7]], [v/1000 for v in pf_w21[:7]], color=GREEN, alpha=0.10)

    # Highlight speedup callouts
    for xi, v21, v19 in [(0, 19.24, 9.48), (2, 17.60, 8.73), (3, 15.22, 6.62), (4, 9.02, 3.31), (5, 5.71, 1.99), (6, 2.96, 1.10)]:
        ax2.annotate(f"{v21:.1f}k", (xi, v21), textcoords="offset points", xytext=(0, 10),
                     ha="center", fontsize=8.8, fontweight="bold", color=GREEN)
        ratio = v21 / v19
        if xi in (2, 4, 5, 6):
            mid = (v21 + v19) / 2
            ax2.text(xi, mid, f"{ratio:.1f}×", ha="center", va="center", fontsize=8.4, fontweight="bold",
                     color=TEXT, bbox=dict(boxstyle="round,pad=0.18", facecolor="#238636", edgecolor="none", alpha=0.85))
    ax2.annotate("1.66k", (7, 1.656), textcoords="offset points", xytext=(0, 10),
                 ha="center", fontsize=8.8, fontweight="bold", color=GREEN)
    ax2.annotate("18.6k", (1, 18.582), textcoords="offset points", xytext=(0, 10),
                 ha="center", fontsize=8.5, fontweight="bold", color=GREEN)

    ax2.set_xticks(xpos)
    ax2.set_xticklabels(ctx_lbls, fontsize=9.5, fontweight="bold")
    ax2.set_xlim(-0.4, 7.45)
    ax2.set_ylim(0, 22.8)
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}k"))
    ax2.set_xlabel("Filled Context Length (tokens)", fontsize=10, labelpad=8)
    ax2.set_ylabel("Prompt Prefill Throughput (tok/s)", fontsize=10, labelpad=8)
    ax2.set_title("Prefill Acceleration: 2.0×–2.9× Faster (Waves 19 → 21)", pad=12)
    style_ax(ax2, grid_axis="y")
    ax2.legend(loc="upper right", fontsize=8.6, frameon=True)

    fig.suptitle("qwen4_fast — Verified Long-Context Scaling up to 1,000,000 Tokens on 1× RTX 5090 (32 GiB)", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.01, 1, 0.94])
    out = os.path.join(OUT_DIR, "chart_longctx_scaling.png")
    plt.savefig(out, dpi=220, facecolor=BG)
    plt.close(fig)
    print("Saved", out)


# =============================================================================
# CHART 3: 32 GiB VRAM Budget (Why 1M Fits!) + Accuracy-vs-Speed Pareto
# =============================================================================
def make_chart_vram_accuracy():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.6), dpi=220, gridspec_kw={"width_ratios": [1.12, 1.0]})
    fig.patch.set_facecolor(BG)

    # Left: Stacked VRAM Budget on 1x RTX 5090 (31.36 GiB usable)
    cfgs = [
        "256K Default\n--fp4 (FP8 KV)",
        "256K Default\n--fp6 (FP8 KV)",
        "1M Context\n--fp4 (INT4 KV)",
        "1M Standard\nFP8 KV (OOM)",
        "1M Standard\nBF16 KV (OOM)",
    ]
    model_g   = np.array([23.04, 23.67, 23.04, 23.04, 23.04])
    df_rt_g   = np.array([2.19,  2.19,  2.19,  2.19,  2.19])
    kv_g      = np.array([2.54,  2.54,  5.62, 10.16, 20.00])
    totals    = model_g + df_rt_g + kv_g

    y = np.arange(len(cfgs))[::-1]
    ax1.barh(y, model_g, height=0.56, color="#305078")
    ax1.barh(y, df_rt_g, left=model_g, height=0.56, color="#5a4585")
    kv_cols = [CYAN, CYAN, GREEN, RED, RED]
    for yi, m, d, k, kc in zip(y, model_g, df_rt_g, kv_g, kv_cols):
        ax1.barh(yi, k, left=m+d, height=0.56, color=kc, edgecolor="#0d1117", linewidth=0.6)

    ax1.axvline(31.36, color=RED, linestyle="--", linewidth=2.0, zorder=6)
    ax1.text(31.9, 4.78, "RTX 5090 Limit (31.36 GiB usable)", color=RED, fontsize=8.6, fontweight="bold", va="center")

    for yi, tot, k in zip(y, totals, kv_g):
        if tot <= 31.36:
            free = 31.36 - tot
            ax1.text(max(tot + 0.55, 32.0), yi, f"{tot:.2f} GiB  (✓ {free:.2f} GiB free)", va="center", fontsize=8.7, fontweight="bold", color=GREEN if k > 4 else CYAN)
        else:
            ax1.text(tot + 0.55, yi, f"{tot:.1f} GiB  (✗ OOM)", va="center", fontsize=8.7, fontweight="bold", color=RED)

    ax1.set_yticks(y)
    ax1.set_yticklabels(cfgs, fontsize=9.2)
    ax1.set_xlim(0, 56.5)
    ax1.set_ylim(-0.6, 5.15)
    ax1.set_xlabel("GPU VRAM Usage (GiB)", fontsize=10, labelpad=6)
    ax1.set_title("How 1,000,000 Tokens Fits on One 32 GiB RTX 5090", pad=12)
    style_ax(ax1, grid_axis="x")
    handles = [
        mpatches.Patch(color="#305078", label="Target Weights (~23 GiB)"),
        mpatches.Patch(color="#5a4585", label="DFlash2 + Runtime (~2.2 GiB)"),
        mpatches.Patch(color=CYAN, label="FP8 KV (2.54 GiB @ 256K)"),
        mpatches.Patch(color=GREEN, label="INT4 KV (5.62 GiB @ 1M)"),
        mpatches.Patch(color=RED, label="Overflow / OOM"),
    ]
    ax1.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=3, fontsize=7.8, frameon=True, columnspacing=0.9)

    # Right: Accuracy vs Speed Pareto (HumanEval-164, all 164 problems)
    pts = [
        ("BF16 REF\n(unquantized)",               1197.0, 92.68, MUTED,     "o",  95, (-6, -30)),
        ("Wave 18 --fp6",                         1275.9, 93.90, "#7c5cbf", "o",  95, (-72, 10)),
        ("Wave 18 --fp4",                         1374.4, 91.46, "#2c7da0", "o",  95, (-55, -30)),
        ("Wave 21 --fp6 ★\n(Zero-Loss Flagship)", 1354.9, 94.51, PURPLE,    "*", 280, (12, -10)),
        ("Wave 21 --fp4 ★\n(Max Speed)",          1480.9, 91.46, CYAN,      "*", 280, (-72, 16)),
    ]

    # Evolution arrows (Wave 18 -> Wave 21)
    ax2.annotate("", xy=(1349, 94.47), xytext=(1281, 93.94),
                 arrowprops=dict(arrowstyle="->", color=PURPLE, lw=2.0, alpha=0.9))
    ax2.annotate("", xy=(1473, 91.46), xytext=(1382, 91.46),
                 arrowprops=dict(arrowstyle="->", color=CYAN, lw=2.0, alpha=0.9))
    ax2.text(1428, 91.32, "+107 tok/s (0% loss)", ha="center", va="top", fontsize=8.2, color=CYAN, fontweight="bold")
    ax2.text(1328, 93.86, "+79 tok/s\n+0.6% acc", ha="center", va="top", fontsize=8.2, color=PURPLE, fontweight="bold")

    ax2.axhline(92.68, color=MUTED, linestyle=":", linewidth=1.1, alpha=0.75)
    ax2.text(1545, 92.76, "Unquantized BF16 Ref (92.68%)", ha="right", va="bottom", fontsize=8.0, color=MUTED)

    for lbl, x_v, y_v, col, mk, sz, (dx, dy) in pts:
        ax2.scatter([x_v], [y_v], s=sz, color=col, marker=mk, zorder=6, edgecolors=BG, linewidths=0.8)
        ax2.annotate(f"{lbl}\n{x_v:,.0f} tok/s · {y_v:.2f}%", (x_v, y_v),
                     textcoords="offset points", xytext=(dx, dy),
                     fontsize=8.3, fontweight="bold" if "★" in lbl else "normal", color=col if "★" in lbl else TEXT)

    ax2.set_xlim(1155, 1555)
    ax2.set_ylim(90.45, 95.35)
    ax2.set_xlabel("HumanEval-164 Average Speed across all 164 problems (tok/s)", fontsize=9.8, labelpad=8)
    ax2.set_ylabel("HumanEval-164 pass@1 Accuracy (%)", fontsize=10, labelpad=8)
    ax2.set_title("Accuracy vs Speed Pareto (HumanEval-164, Greedy)", pad=12)
    style_ax(ax2, grid_axis="both")

    fig.suptitle("qwen4_fast — Memory Efficiency (1M in 30.85 GiB) & Zero-Loss Accuracy Frontier", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.06, 1, 0.94])
    out = os.path.join(OUT_DIR, "chart_vram_accuracy.png")
    plt.savefig(out, dpi=220, facecolor=BG)
    plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    make_chart_comparison()
    make_chart_longctx()
    make_chart_vram_accuracy()
