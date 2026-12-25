"""Task 5: Generate 3 publication-grade static research figures (PNG + SVG + CSV) for Phase 7."""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter
import numpy as np
import pandas as pd

from src.io import save

OUT = Path(__file__).resolve().parent
F = OUT / "figures"

INK = "#142F46"
MUTE = "#52697B"
GRID = "#DAE4E9"
BLUE = "#155FBC"
GOLD = "#BC5A13"
TEAL = "#00816F"
PLUM = "#854697"
RED = "#B83227"
SLATE = "#78909C"
AMBER = "#D97706"
LIGHT_TEAL = "#4DB6AC"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "text.color": INK,
        "axes.labelcolor": MUTE,
        "axes.edgecolor": GRID,
        "xtick.color": MUTE,
        "ytick.color": MUTE,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.axisbelow": True,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "font.size": 9.8,
        "svg.hashsalt": "ieor-phase-7",
        "axes.labelpad": 6,
    }
)

SCALES = [12, 50, 100, 250, 500, 1000]
X_POS = np.arange(len(SCALES))


def page(no: int, title: str, sub: str, note: str, figsize=(14.6, 8.6)):
    fig = plt.figure(figsize=figsize, facecolor="white")
    fig.text(
        0.048,
        0.952,
        f"PARALLEL LAGRANGIAN DECOMPOSITION & SCALABILITY (12-1,000 SKUS)     /     PHASE 7                  FIG.  {no:02d}",
        color=TEAL,
        fontsize=9.8,
        weight="bold",
    )
    fig.text(0.048, 0.892, title, fontsize=19.2, weight="bold")
    fig.text(0.048, 0.852, sub, fontsize=10.2, color=MUTE, parse_math=False)
    fig.add_artist(Line2D([0.048, 0.958], [0.062, 0.062], color=GRID, lw=1))
    fig.text(0.048, 0.026, note, color=MUTE, fontsize=9.0, parse_math=False)
    return fig


def save_fig(fig, stem: str) -> None:
    fig.savefig(F / f"{stem}.png", dpi=180)
    fig.savefig(F / f"{stem}.svg", metadata={"Date": None})
    plt.close(fig)


def fig1_wall_time_scaling(df_b4: pd.DataFrame, df_b5: pd.DataFrame) -> None:
    """Figure 1: Wall-clock scaling curves (12 -> 1,000 SKUs) for B4 & B5."""
    chart_df = pd.concat([df_b4, df_b5], ignore_index=True)[
        [
            "model_label",
            "n_skus",
            "method",
            "n_workers_or_threads",
            "total_wall_seconds",
            "hit_time_limit",
            "iterations",
            "method_gap_pct",
            "dual_lb",
            "primal_ub",
        ]
    ]
    save(chart_df, F / "01_scalability_wall_time.csv")

    fig = page(
        1,
        "Wall-clock runtime scaling from 12 to 1,000 SKUs: Monolithic vs. Serial & Parallel LR",
        "Synthetic CA_1-calibrated benchmarks (H=8, Lost Sales, 1% MIPGap, 60s TimeLimit, 4-thread equal budget)    /    Hollow markers denote TIME_LIMIT",
        "B4 (deterministic): Monolithic Gurobi stays faster up to 500 SKUs (hits 60s TL at 1,000). B5 (robust): Parallel LR crosses over between 12 and 50 SKUs and beats Monolithic at 50-250 SKUs.",
    )

    panels = [
        (fig.add_axes([0.068, 0.225, 0.405, 0.525]), df_b4, "B4 Deterministic MILP (Gamma = 0.0)"),
        (fig.add_axes([0.550, 0.225, 0.405, 0.525]), df_b5, "B5 Robust MILP (Gamma = 1.0, kappa = 1.0)"),
    ]

    styles = [
        ("Monolithic_Gurobi", BLUE, "o", "-", "Monolithic Gurobi (4 threads, 1% gap)"),
        ("Lagrangian_Serial", GOLD, "^", "--", "Serial LR (1 thread, max 40 iters)"),
        ("Lagrangian_Parallel", TEAL, "s", "-", "Parallel LR (W=4 x 1 thread, max 40 iters)"),
    ]

    for idx_p, (ax, df, ptitle) in enumerate(panels):
        ax.grid(True, color=GRID, lw=0.8)
        ax.axhline(60.0, color=RED, ls=":", lw=1.5, label="60s TimeLimit cap")

        for method, col, mk, ls, leg in styles:
            sub = df[df.method == method].set_index("n_skus").loc[SCALES]
            ys = sub.total_wall_seconds.to_numpy(dtype=float)
            tls = sub.hit_time_limit.to_numpy(dtype=bool)
            ax.plot(X_POS, ys, color=col, lw=2.4, ls=ls, label=leg, zorder=3)
            # Filled markers for completed runs, white-filled red-edged markers for TIME_LIMIT
            for xi, yi, is_tl in zip(X_POS, ys, tls, strict=True):
                if is_tl:
                    ax.scatter(
                        [xi], [yi], s=68, marker=mk, facecolor="white", edgecolor=RED, linewidths=2.0, zorder=5
                    )
                else:
                    ax.scatter(
                        [xi], [yi], s=58, marker=mk, facecolor=col, edgecolor="white", linewidths=0.9, zorder=4
                    )

        if idx_p == 0:
            # B4 annotations (clean open whitespace; legend sits cleanly below panels)
            ax.annotate(
                "Monolithic faster 12-500 SKUs\n(1.6s -> 26.0s, all <1% OPT)",
                xy=(3, 17.16),
                xytext=(2.65, 5.5),
                fontsize=8.1,
                color=BLUE,
                weight="bold",
                arrowprops=dict(arrowstyle="->", color=BLUE),
            )
            ax.annotate(
                "Serial LR hits 60s TL\nfrom N=250 (27 -> 9 iters)",
                xy=(3, 62.50),
                xytext=(0.25, 67.5),
                fontsize=8.0,
                color=GOLD,
                weight="bold",
                arrowprops=dict(arrowstyle="->", color=GOLD),
            )
            ax.annotate(
                "All 3 hit TL at N=1,000\n(Mono 3.4% vs Par 9.0% gap)",
                xy=(5, 61.3),
                xytext=(3.05, 73.5),
                fontsize=7.9,
                color=RED,
                arrowprops=dict(arrowstyle="->", color=RED),
            )
        else:
            # B5 annotations: crossover & N=500 win
            ax.axvspan(0.45, 3.15, color="#E6F4F1", alpha=0.55, zorder=1)
            ax.annotate(
                "Speed crossover (12->50 SKUs):\nParallel LR 15.2s vs Mono 19.1s\n& 23.1s vs 38.0s at N=100",
                xy=(2.0, 23.07),
                xytext=(1.75, 6.0),
                fontsize=8.0,
                color=TEAL,
                weight="bold",
                arrowprops=dict(arrowstyle="->", color=TEAL),
            )
            ax.annotate(
                "Mono hits 60s TL from N=250;\nat N=500 Par LR beats Mono\nDual LB (+2.85%) & Gap",
                xy=(4.0, 62.47),
                xytext=(0.35, 68.5),
                fontsize=7.9,
                color=RED,
                weight="bold",
                arrowprops=dict(arrowstyle="->", color=RED),
            )

        ax.set_xticks(X_POS, [str(s) for s in SCALES], fontsize=9.2)
        ax.set_ylim(0, 84)
        ax.set_xlabel("Problem scale  N  (number of SKUs, H = 8 weeks)")
        ax.set_ylabel("Total wall-clock time  /  seconds")
        ax.set_title(ptitle, loc="left", fontsize=11.0, weight="bold", pad=10)

    handles, leg_labels = panels[0][0].get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        loc="lower center",
        bbox_to_anchor=(0.51, 0.080),
        ncol=4,
        frameon=True,
        facecolor="white",
        edgecolor=GRID,
        fontsize=8.2,
    )

    save_fig(fig, "01_scalability_wall_time")


def fig2_quality_and_memory(df_b4: pd.DataFrame, df_b5: pd.DataFrame, df_mem: pd.DataFrame) -> None:
    """Figure 2: Optimality Gap, Dual LB vs Primal UB bands, and Peak RSS Memory scaling."""
    qual_df = pd.concat([df_b4, df_b5], ignore_index=True)[
        [
            "model_label",
            "n_skus",
            "method",
            "dual_lb",
            "primal_ub",
            "best_global_lb",
            "best_global_ub",
            "method_gap_pct",
            "true_gap_vs_best_lb_pct",
            "dual_gap_vs_best_ub_pct",
            "hit_time_limit",
        ]
    ]
    save(qual_df, F / "02_solution_quality_summary.csv")
    save(df_mem, F / "02_memory_scaling_summary.csv")

    fig = page(
        2,
        "Solution quality (Optimality Gap, Dual LB vs. Primal UB) and peak RSS memory scaling",
        "Top: Method optimality gap across 12-1,000 SKUs (B4 & B5)    /    Bottom-Left: B5 Dual LB vs. Primal UB (normalized)    /    Bottom-Right: Aggregate Peak RSS (MB)",
        "Dual LB stays within 0.2%-1.5% of optimal (and exceeds Monolithic LB by +2.85% on B5 N=500); Parallel LR carries ~400 MB Windows spawn fixed overhead but slower marginal RSS growth.",
        figsize=(14.8, 9.6),
    )

    # Panel A (Top-Left): B4 Optimality Gap (%)
    ax1 = fig.add_axes([0.068, 0.505, 0.405, 0.285])
    ax1.grid(True, color=GRID, lw=0.8)
    for method, col, mk, ls, leg in (
        ("Monolithic_Gurobi", BLUE, "o", "-", "Monolithic Gurobi (4T)"),
        ("Lagrangian_Serial", GOLD, "^", "--", "Serial LR (1T)"),
        ("Lagrangian_Parallel", TEAL, "s", "-", "Parallel LR (W=4)"),
    ):
        sub = df_b4[df_b4.method == method].set_index("n_skus").loc[SCALES]
        ax1.plot(X_POS, sub.method_gap_pct, color=col, lw=2.2, ls=ls, marker=mk, ms=6.0, markeredgecolor="white", label=leg)
    ax1.annotate("Serial LR: 50.1%\n(only 9 iters in 60s)", xy=(5, 50.06), xytext=(2.8, 43.0), fontsize=7.8, color=GOLD, weight="bold", arrowprops=dict(arrowstyle="->", color=GOLD))
    ax1.annotate("Parallel LR: 4.4%-9.0%", xy=(4, 4.39), xytext=(0.95, 19.5), fontsize=7.8, color=TEAL, weight="bold", arrowprops=dict(arrowstyle="->", color=TEAL))
    ax1.set_xticks(X_POS, [str(s) for s in SCALES], fontsize=8.8)
    ax1.set_ylim(0, 56)
    ax1.set_ylabel("Optimality gap  /  %")
    ax1.set_title("A. B4 Deterministic: Optimality Gap (60s budget)", loc="left", fontsize=10.4, weight="bold", pad=8)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.6)

    # Panel B (Top-Right): B5 Optimality Gap (%)
    ax2 = fig.add_axes([0.550, 0.505, 0.405, 0.285])
    ax2.grid(True, color=GRID, lw=0.8)
    for method, col, mk, ls, leg in (
        ("Monolithic_Gurobi", BLUE, "o", "-", "Monolithic Gurobi (4T)"),
        ("Lagrangian_Serial", GOLD, "^", "--", "Serial LR (1T)"),
        ("Lagrangian_Parallel", TEAL, "s", "-", "Parallel LR (W=4)"),
    ):
        sub = df_b5[df_b5.method == method].set_index("n_skus").loc[SCALES]
        ax2.plot(X_POS, sub.method_gap_pct, color=col, lw=2.2, ls=ls, marker=mk, ms=6.0, markeredgecolor="white", label=leg)
    ax2.annotate("B5 N=500: Par LR (13.45%)\nbeats Mono (13.79%)", xy=(4, 13.45), xytext=(2.2, 34.0), fontsize=7.9, color=TEAL, weight="bold", arrowprops=dict(arrowstyle="->", color=TEAL))
    ax2.annotate("Serial LR: 74.2%\n(5 iters in 60s)", xy=(5, 74.19), xytext=(3.15, 62.0), fontsize=7.8, color=GOLD, weight="bold", arrowprops=dict(arrowstyle="->", color=GOLD))
    ax2.set_xticks(X_POS, [str(s) for s in SCALES], fontsize=8.8)
    ax2.set_ylim(0, 82)
    ax2.set_ylabel("Optimality gap  /  %")
    ax2.set_title("B. B5 Robust (G=1.0, k=1.0): Optimality Gap (60s budget)", loc="left", fontsize=10.4, weight="bold", pad=8)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.6)

    # Panel C (Bottom-Left): Dual LB vs Primal UB normalized to best global LB (= 100%) on B5
    ax3 = fig.add_axes([0.068, 0.135, 0.405, 0.285])
    ax3.grid(True, color=GRID, lw=0.8)
    b5_m = df_b5[df_b5.method == "Monolithic_Gurobi"].set_index("n_skus").loc[SCALES]
    b5_p = df_b5[df_b5.method == "Lagrangian_Parallel"].set_index("n_skus").loc[SCALES]
    ref_lb = b5_m.best_global_lb.to_numpy(dtype=float)

    mono_lb_pct = 100.0 * b5_m.dual_lb.to_numpy(dtype=float) / ref_lb
    mono_ub_pct = 100.0 * b5_m.primal_ub.to_numpy(dtype=float) / ref_lb
    par_lb_pct = 100.0 * b5_p.dual_lb.to_numpy(dtype=float) / ref_lb
    par_ub_pct = 100.0 * b5_p.primal_ub.to_numpy(dtype=float) / ref_lb

    ax3.axhline(100.0, color=SLATE, ls=":", lw=1.1)
    ax3.fill_between(X_POS, mono_lb_pct, mono_ub_pct, color=BLUE, alpha=0.12)
    ax3.fill_between(X_POS, par_lb_pct, par_ub_pct, color=TEAL, alpha=0.14)
    ax3.plot(X_POS, mono_ub_pct, color=BLUE, lw=2.1, marker="o", ms=5.5, label="Monolithic Primal UB (% of Best LB)")
    ax3.plot(X_POS, mono_lb_pct, color=BLUE, lw=1.9, ls="--", marker="o", ms=4.5, mfc="white", label="Monolithic Dual LB")
    ax3.plot(X_POS, par_ub_pct, color=TEAL, lw=2.1, marker="s", ms=5.5, label="Parallel LR Primal UB (heuristic)")
    ax3.plot(X_POS, par_lb_pct, color=TEAL, lw=2.1, ls="--", marker="s", ms=5.0, mfc="white", label="Parallel LR Dual LB")
    ax3.annotate("Par LR LB = 100.0%\nvs Mono LB = 97.2%", xy=(4, 100.0), xytext=(2.6, 94.5), fontsize=7.8, color=TEAL, weight="bold", arrowprops=dict(arrowstyle="->", color=TEAL))
    ax3.set_xticks(X_POS, [str(s) for s in SCALES], fontsize=8.8)
    ax3.set_ylim(92, 134)
    ax3.set_xlabel("Problem scale  N  (number of SKUs)")
    ax3.set_ylabel("Objective / Best global LB  (%)")
    ax3.set_title("C. B5 Dual LB vs. Primal UB Envelope (normalized)", loc="left", fontsize=10.4, weight="bold", pad=8)
    ax3.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.0)

    # Panel D (Bottom-Right): Aggregate Peak RSS Memory (MB) across 12-1,000 SKUs (B5 + B4 mono ref)
    ax4 = fig.add_axes([0.550, 0.135, 0.405, 0.285])
    ax4.grid(True, color=GRID, lw=0.8)
    m_b5 = df_mem[df_mem.model_label == "B5"]
    m_b4 = df_mem[df_mem.model_label == "B4"]
    for method, col, mk, ls, leg in (
        ("Monolithic_Gurobi", BLUE, "o", "-", "B5 Monolithic Gurobi (4T)"),
        ("Lagrangian_Serial", GOLD, "^", "--", "B5 Serial LR (1T, lowest RSS)"),
        ("Lagrangian_Parallel", TEAL, "s", "-", "B5 Parallel LR (master + 4 workers)"),
    ):
        sub = m_b5[m_b5.method == method].set_index("n_skus").loc[SCALES]
        ax4.plot(X_POS, sub.peak_total_rss_mb, color=col, lw=2.2, ls=ls, marker=mk, ms=5.8, markeredgecolor="white", label=leg)
    sub_b4m = m_b4[m_b4.method == "Monolithic_Gurobi"].set_index("n_skus").loc[SCALES]
    ax4.plot(X_POS, sub_b4m.peak_total_rss_mb, color=SLATE, lw=1.6, ls=":", marker="d", ms=4.5, label="B4 Monolithic Gurobi (4T)")

    ax4.annotate("~400 MB fixed spawn\noverhead (4 workers)", xy=(0, 516.8), xytext=(0.55, 750), fontsize=7.8, color=TEAL, weight="bold", arrowprops=dict(arrowstyle="->", color=TEAL))
    ax4.annotate("Serial LR saves 168 MB\nvs B5 Mono at N=1,000", xy=(5, 764.7), xytext=(2.75, 120), fontsize=7.8, color=GOLD, weight="bold", arrowprops=dict(arrowstyle="->", color=GOLD))
    ax4.set_xticks(X_POS, [str(s) for s in SCALES], fontsize=8.8)
    ax4.set_ylim(0, 1340)
    ax4.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax4.set_xlabel("Problem scale  N  (number of SKUs)")
    ax4.set_ylabel("Aggregate Peak RSS  /  MB")
    ax4.set_title("D. Peak Memory (RSS) Scaling: Monolithic vs. LR", loc="left", fontsize=10.4, weight="bold", pad=8)
    ax4.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.3)

    save_fig(fig, "02_solution_quality_and_memory")


def fig3_timing_breakdown_and_speedup(df_timing: pd.DataFrame) -> None:
    """Figure 3: Parallel LR timing share breakdown (stacked bars) + Strong-scaling speedup."""
    par_main = df_timing[
        (df_timing.experiment_group == "main_scaling")
        & (df_timing.method == "Lagrangian_Parallel")
    ].copy()
    strong = df_timing[df_timing.experiment_group == "strong_scaling"].copy()
    save(par_main, F / "03_parallel_timing_breakdown.csv")
    save(strong, F / "03_strong_scaling_speedup.csv")

    fig = page(
        3,
        "Parallel LR wall-clock timing breakdown and multi-worker strong-scaling speedup",
        "Left: Additive share of Startup / Build+Coeff / Subproblem Solve / IPC / Recovery (W=4)    /    Right: Strong-scaling Speedup S(W) for W=1, 2, 4 (20 fixed iterations)",
        "IPC stays strictly 1.1%-6.4% across all scales; at N=500, W=4 reaches 3.34x (83.6% eff.) on B4 and 3.32x (83.0% eff.) on B5 (steady-state 3.57x-4.11x excluding spawn).",
    )

    # Left panel: Stacked vertical percentage bars for B4 & B5 (N=12..1000)
    ax1 = fig.add_axes([0.068, 0.245, 0.455, 0.505])
    ax1.grid(axis="y", color=GRID, lw=0.8)

    order_pairs = [(ml, n) for ml in ("B4", "B5") for n in SCALES]
    labels = [f"{ml}\n{n}" for ml, n in order_pairs]
    x = np.arange(len(order_pairs))
    idx_df = par_main.set_index(["model_label", "n_skus"])

    s_solve = np.array([float(idx_df.loc[k, "solve_pct"]) for k in order_pairs])
    s_rec = np.array([float(idx_df.loc[k, "recovery_pct"]) for k in order_pairs])
    s_start = np.array([float(idx_df.loc[k, "startup_pct"]) for k in order_pairs])
    s_ipc = np.array([float(idx_df.loc[k, "ipc_pct"]) for k in order_pairs])
    s_other = np.array(
        [
            float(idx_df.loc[k, "build_pct"])
            + float(idx_df.loc[k, "coeff_pct"])
            + float(idx_df.loc[k, "coord_pct"])
            for k in order_pairs
        ]
    )

    w = 0.66
    b0 = np.zeros_like(s_solve)
    ax1.bar(x, s_solve, width=w, bottom=b0, color=BLUE, label="Subproblem MILP solve")
    b1 = b0 + s_solve
    ax1.bar(x, s_rec, width=w, bottom=b1, color=TEAL, label="Primal feasibility recovery")
    b2 = b1 + s_rec
    ax1.bar(x, s_start, width=w, bottom=b2, color=AMBER, label="Process startup (Windows spawn)")
    b3 = b2 + s_start
    ax1.bar(x, s_ipc, width=w, bottom=b3, color=RED, label="IPC & barrier sync (1.1%-6.4%)")
    b4 = b3 + s_ipc
    ax1.bar(x, s_other, width=w, bottom=b4, color=SLATE, label="Model build + coeff update + coord")

    # Separator between B4 and B5
    ax1.axvline(5.5, color=INK, ls="--", lw=1.1, alpha=0.6)
    ax1.text(2.5, 103.5, "B4 Deterministic (W=4)", ha="center", fontsize=8.8, weight="bold", color=INK)
    ax1.text(8.5, 103.5, "B5 Robust G=1.0 (W=4)", ha="center", fontsize=8.8, weight="bold", color=INK)

    for xi, sv in zip(x, s_solve, strict=True):
        if sv >= 20:
            ax1.text(xi, sv / 2.0, f"{sv:.0f}%", ha="center", va="center", color="white", fontsize=7.6, weight="bold")

    ax1.set_xticks(x, labels, fontsize=7.8)
    ax1.set_ylim(0, 110)
    ax1.set_xlabel("Model & problem scale  N  (SKUs)")
    ax1.set_ylabel("Share of total wall-clock time  /  %")
    ax1.set_title("A. Parallel LR (W=4) wall-clock breakdown", loc="left", fontsize=10.8, weight="bold", pad=10)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.50, -0.175), ncol=2, frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.5)

    # Right panel: Strong-scaling Speedup S(W) for W = 1, 2, 4
    ax2 = fig.add_axes([0.585, 0.245, 0.370, 0.505])
    ax2.grid(True, color=GRID, lw=0.8)

    ws = np.array([1, 2, 4], dtype=float)
    ax2.plot(ws, ws, color=SLATE, ls=":", lw=1.8, label="Ideal linear speedup  S(W) = W")

    curve_specs = [
        ("B4", 500, BLUE, "o", "-", "B4 N=500 (wall: 3.34x, E=83.6%)"),
        ("B5", 500, TEAL, "s", "-", "B5 N=500 (wall: 3.32x, E=83.0%)"),
        ("B4", 100, PLUM, "^", "--", "B4 N=100 (wall: 2.59x, E=64.7%)"),
        ("B5", 100, GOLD, "d", "--", "B5 N=100 (wall: 2.04x, E=51.0%)"),
    ]
    sidx = strong.set_index(["model_label", "n_skus", "n_workers_or_threads"])
    for ml, n, col, mk, ls, leg in curve_specs:
        sp = [float(sidx.loc[(ml, n, int(w)), "speedup_vs_w1"]) for w in ws]
        ax2.plot(ws, sp, color=col, lw=2.3, ls=ls, marker=mk, ms=6.8, markeredgecolor="white", label=leg)

    # Also plot steady-state (ex-startup) marker at W=4 for N=500 B5 & B4
    b4_500_st = float(sidx.loc[("B4", 500, 4), "steady_speedup_vs_w1"])
    b5_500_st = float(sidx.loc[("B5", 500, 4), "steady_speedup_vs_w1"])
    ax2.scatter([4.0], [b4_500_st], s=60, marker="o", facecolor="white", edgecolor=BLUE, linewidths=1.8, zorder=5)
    ax2.scatter([4.0], [b5_500_st], s=60, marker="s", facecolor="white", edgecolor=TEAL, linewidths=1.8, zorder=5)
    ax2.annotate(
        f"Steady-state (ex-spawn):\nB4 N=500: {b4_500_st:.2f}x\nB5 N=500: {b5_500_st:.2f}x",
        xy=(4.0, b5_500_st),
        xytext=(2.15, 3.65),
        fontsize=7.8,
        color=INK,
        weight="bold",
        arrowprops=dict(arrowstyle="->", color=TEAL),
    )
    ax2.annotate(
        "W=2 cache-locality\neffect (2.22x-2.28x)",
        xy=(2.0, 2.28),
        xytext=(1.12, 2.82),
        fontsize=7.7,
        color=BLUE,
        arrowprops=dict(arrowstyle="->", color=BLUE),
    )

    ax2.set_xticks([1, 2, 4], ["W = 1\n(Serial)", "W = 2\nworkers", "W = 4\nworkers"], fontsize=9.0)
    ax2.set_xlim(0.85, 4.25)
    ax2.set_ylim(0.8, 4.45)
    ax2.set_xlabel("Persistent worker processes  W  (1 Gurobi thread each)")
    ax2.set_ylabel("Speedup  S(W) = T(1) / T(W)")
    ax2.set_title("B. Strong-scaling speedup & efficiency (20 iters)", loc="left", fontsize=10.8, weight="bold", pad=10)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.3)

    save_fig(fig, "03_timing_breakdown_and_speedup")


def run_all() -> None:
    F.mkdir(exist_ok=True)
    df_b4 = pd.read_csv(OUT / "scaling_benchmark_b4.csv", float_precision="round_trip")
    df_b5 = pd.read_csv(OUT / "scaling_benchmark_b5.csv", float_precision="round_trip")
    df_timing = pd.read_csv(OUT / "timing_breakdown.csv", float_precision="round_trip")
    df_mem = pd.read_csv(OUT / "memory_profile.csv", float_precision="round_trip")

    fig1_wall_time_scaling(df_b4, df_b5)
    fig2_quality_and_memory(df_b4, df_b5, df_mem)
    fig3_timing_breakdown_and_speedup(df_timing)
    print("Generated 3 Phase 7 research figures (PNG + SVG + CSV) in phase7/figures/")


if __name__ == "__main__":
    run_all()
