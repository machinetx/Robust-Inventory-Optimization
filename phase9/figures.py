"""Task 3: Generate 4 publication-grade final research figures (PNG + SVG + CSV) for Phase 9."""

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
ROOT = OUT.parent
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
GREEN_DARK = "#0B5D4B"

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
        "font.size": 9.6,
        "svg.hashsalt": "ieor-phase-9",
        "axes.labelpad": 6,
    }
)


def page(no: int, title: str, sub: str, note: str, figsize=(15.0, 8.8)):
    fig = plt.figure(figsize=figsize, facecolor="white")
    fig.text(
        0.045,
        0.953,
        f"FINAL 52-WEEK OUT-OF-TIME TESTING & RESEARCH SYNTHESIS     /     PHASE 9        FIG.  {no:02d}",
        color=TEAL,
        fontsize=9.6,
        weight="bold",
        parse_math=False,
    )
    fig.text(0.045, 0.896, title, fontsize=18.5, weight="bold", parse_math=False)
    fig.text(0.045, 0.858, sub, fontsize=10.0, color=MUTE, parse_math=False)
    fig.add_artist(Line2D([0.045, 0.960], [0.062, 0.062], color=GRID, lw=1))
    fig.text(0.045, 0.026, note, color=MUTE, fontsize=8.9, parse_math=False)
    return fig


def save_fig(fig, stem: str) -> None:
    fig.savefig(F / f"{stem}.png", dpi=180)
    fig.savefig(F / f"{stem}.svg", metadata={"Date": None})
    plt.close(fig)


def fig1_testing_panorama(df_sum: pd.DataFrame) -> None:
    """Figure 1: 52-Week Testing Full Policy Ranking (Profit, % of B6, Fill Rate, Fixed Cost)."""
    ls = df_sum[df_sum.fulfillment_mode == "lost_sales"].copy()
    # Deduplicate identical R1/R2 ties for visual cleanliness while keeping all distinct policies in CSV
    save(ls, F / "01_testing_52w_panorama.csv")

    keep = [
        "B6_Oracle",
        "B5_G5.0_K1.0",
        "B5_G1.0_K1.0",
        "B5_G7.0_K0.5",
        "B4",
        "B2+R1",
        "Lagrangian_B5_G1.0_K1.0",
        "B1-Flexible+R1",
        "B1-Strict+R2",
        "B1-Strict+R1",
        "B2+R2",
        "B0+R1",
        "B3+R1",
    ]
    plot_df = ls[ls.policy_label.isin(keep)].sort_values(
        "terminal_adjusted_economic_profit", ascending=True
    ).reset_index(drop=True)

    pretty_names = {
        "B6_Oracle": "B6 Oracle (Offline Upper Bound)",
        "B5_G5.0_K1.0": "B5 Robust (G=5.0, k=1.0)",
        "B5_G1.0_K1.0": "B5 Robust (G=1.0, k=1.0)",
        "B5_G7.0_K0.5": "B5 Robust (G=7.0, k=0.5)",
        "B4": "B4 Deterministic MILP",
        "B2+R1": "B2+R1 (Classical)",
        "Lagrangian_B5_G1.0_K1.0": "Lagrangian B5 (G=1.0, k=1.0)",
        "B1-Flexible+R1": "B1-Flexible+R1 (Val Best Cl.)",
        "B1-Strict+R2": "B1-Strict+R2",
        "B1-Strict+R1": "B1-Strict+R1",
        "B2+R2": "B2+R2 / B1-Flex+R2",
        "B0+R1": "B0+R1 / B0+R2",
        "B3+R1": "B3+R1 / B3+R2",
    }
    fam_colors = {
        "offline_oracle_upper_bound": PLUM,
        "robust_milp": TEAL,
        "deterministic_milp": BLUE,
        "lagrangian_decomposition": AMBER,
        "classical_baseline": SLATE,
    }

    fig = page(
        1,
        "52-week out-of-time Testing panorama: Profit ranking, fill rate & fixed cost",
        "CA_1 12 SKU (Periods 226-277, 2015-05-23 to 2016-05-20, Lost Sales main mode)    /    Zero post-hoc tuning",
        "All pre-registered B5 models beat B4 & every classical baseline (94.75%-95.29% of B6); B2+R1 trails B4 with 12.5x higher warehouse deferral (36.0% vs 2.9%).",
    )

    # Panel A: Horizontal bar chart of 52w profit + % of B6
    ax1 = fig.add_axes([0.195, 0.145, 0.345, 0.640])
    ax1.grid(True, axis="x", color=GRID, lw=0.8)
    y = np.arange(len(plot_df))
    colors = [fam_colors[f] for f in plot_df.policy_family]
    ax1.barh(y, plot_df.terminal_adjusted_economic_profit, height=0.66, color=colors, edgecolor="white")
    ax1.set_yticks(y)
    ax1.set_yticklabels([pretty_names[k] for k in plot_df.policy_label], fontsize=8.6)
    ax1.set_xlim(22000, 41200)
    ax1.xaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    ax1.set_xlabel("52-week terminal-adjusted economic profit (USD)")
    ax1.set_title("A. 52-week economic profit & efficiency (% of B6)", loc="left", fontsize=10.8, weight="bold", pad=10)

    for yi, r in enumerate(plot_df.itertuples()):
        lbl = f"${r.terminal_adjusted_economic_profit:,.0f} ({r.pct_of_b6_profit:.1f}%)"
        col = INK if r.policy_family != "classical_baseline" else MUTE
        wt = "bold" if r.policy_family in ("robust_milp", "offline_oracle_upper_bound") else "normal"
        ax1.text(
            r.terminal_adjusted_economic_profit + 220,
            yi,
            lbl,
            va="center",
            fontsize=8.0,
            color=col,
            weight=wt,
            parse_math=False,
        )

    # Panel B: Fill Rate (%) vs Fixed Ordering Cost ($) scatter
    ax2 = fig.add_axes([0.605, 0.195, 0.355, 0.590])
    ax2.grid(True, color=GRID, lw=0.8)

    for r in plot_df.itertuples():
        col = fam_colors[r.policy_family]
        mk = "*" if r.policy_id == "B6" else ("D" if r.policy_family == "lagrangian_decomposition" else ("s" if r.policy_family == "robust_milp" else ("o" if r.policy_id == "B4" else "^")))
        sz = 180 if r.policy_id == "B6" else (85 if r.policy_family != "classical_baseline" else 68)
        ax2.scatter(
            100.0 * r.micro_immediate_fill_rate,
            r.fixed_order_cost,
            color=col,
            marker=mk,
            s=sz,
            edgecolor="white",
            linewidth=0.9,
            zorder=5,
        )

    # Custom non-overlapping callouts (absolute target xytext coordinates)
    callouts = {
        "B6_Oracle": ((94.6, 1050), "B6 Oracle (100.0%, $2.29k)"),
        "B5_G5.0_K1.0": ((94.4, 5950), "B5 (G=5.0, k=1.0)\n98.46%, $3.50k"),
        "B5_G1.0_K1.0": ((91.6, 2000), "B5 (G=1.0, k=1.0) & LR_B5\n98.21%-98.24%, $3.55k-$3.66k"),
        "B4": ((91.8, 7650), "B4 (97.59%, $3.27k)"),
        "B2+R1": ((89.6, 4050), "B2+R1 (97.91%, 36% def)"),
        "B1-Flexible+R1": ((86.4, 5800), "B1-Flex+R1\n(95.68%, 40% def)"),
        "B1-Strict+R1": ((88.5, 2950), "B1-Strict+R1 (88.1%)"),
        "B1-Strict+R2": ((86.3, 1000), "B1-Strict+R2 (86.9%)"),
        "B2+R2": ((90.0, 9950), "B2+R2 / B1-Flex+R2\n(94.6%, $11.1k)"),
        "B0+R1": ((92.8, 13200), "B0 & B3 (98.2%, $14.5k-$14.6k)"),
    }
    for r in plot_df.itertuples():
        if r.policy_label not in callouts:
            continue
        (tx, ty), txt = callouts[r.policy_label]
        x0 = 100.0 * r.micro_immediate_fill_rate
        y0 = r.fixed_order_cost
        ax2.annotate(
            txt,
            xy=(x0, y0),
            xytext=(tx, ty),
            fontsize=7.6,
            color=fam_colors[r.policy_family] if r.policy_family != "classical_baseline" else MUTE,
            weight="bold" if r.policy_family in ("robust_milp", "offline_oracle_upper_bound") else "normal",
            arrowprops=dict(
                arrowstyle="->",
                color=SLATE if r.policy_family == "classical_baseline" else fam_colors[r.policy_family],
                lw=0.85,
                alpha=0.8,
            ),
            parse_math=False,
        )

    ax2.set_xlim(85.5, 101.2)
    ax2.set_ylim(500, 16200)
    ax2.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    ax2.set_xlabel("Micro immediate fill rate (%) — higher is better")
    ax2.set_ylabel("52-week fixed ordering cost (USD) — lower is better")
    ax2.set_title("B. Service level vs. fixed ordering cost friction", loc="left", fontsize=10.8, weight="bold", pad=10)

    legend_handles = [
        Line2D([0], [0], marker="*", color="w", markerfacecolor=PLUM, markersize=11, label="B6 Offline Oracle"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=TEAL, markersize=8, label="B5 Robust MILP"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=BLUE, markersize=8, label="B4 Deterministic MILP"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=AMBER, markersize=7, label="Lagrangian Decomposition"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor=SLATE, markersize=8, label="Classical Baselines (B0-B3)"),
    ]
    ax2.legend(handles=legend_handles, loc="upper left", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.8)

    save_fig(fig, "01_testing_52w_panorama")


def fig2_validation_vs_testing(df_decomp: pd.DataFrame, df_sum: pd.DataFrame, df_val: pd.DataFrame) -> None:
    """Figure 2: 26-Week Validation vs. 52-Week Testing Generalization (JOV/VOR/EVPI & % of B6)."""
    save(df_decomp, F / "02_validation_vs_testing_generalization.csv")

    fig = page(
        2,
        "Out-of-time generalization: 26-week Validation vs. 52-week Testing",
        "Left: Weekly-normalized JOV / VOR / EVPI decomposition (% of total B6 - B1-Flex+R1 gap)    /    Right: Profit efficiency (% of B6) stability across splits",
        "JOV & Backorder VOR strengthen out-of-time; Lost Sales VOR at G=1.0 softens (+$0.98/wk vs +$13.66/wk), while G=5.0 turns +$4.42/wk under +32.4% higher Testing volatility.",
    )

    # Panel A: Stacked horizontal bar of % share of (B6 - B1-Flex+R1) gap
    ax1 = fig.add_axes([0.135, 0.205, 0.370, 0.565])
    ax1.grid(True, axis="x", color=GRID, lw=0.8)

    ls_d = df_decomp[df_decomp.fulfillment_mode == "lost_sales"].set_index("metric_id")
    bo_d = df_decomp[df_decomp.fulfillment_mode == "backorder"].set_index("metric_id")

    bars = [
        ("Lost Sales\nValidation (26w)", ls_d.loc["JOV_vs_best_classical", "share_of_total_gap_val_pct"], ls_d.loc["VOR_b5_k1_vs_b4", "share_of_total_gap_val_pct"], 100.0 - ls_d.loc["JOV_vs_best_classical", "share_of_total_gap_val_pct"] - ls_d.loc["VOR_b5_k1_vs_b4", "share_of_total_gap_val_pct"], ls_d.loc["total_improvement_space", "validation_weekly_usd"]),
        ("Lost Sales\nTesting (52w)", ls_d.loc["JOV_vs_best_classical", "share_of_total_gap_test_pct"], ls_d.loc["VOR_b5_k1_vs_b4", "share_of_total_gap_test_pct"], 100.0 - ls_d.loc["JOV_vs_best_classical", "share_of_total_gap_test_pct"] - ls_d.loc["VOR_b5_k1_vs_b4", "share_of_total_gap_test_pct"], ls_d.loc["total_improvement_space", "testing_weekly_usd"]),
        ("Backorder\nValidation (26w)", bo_d.loc["JOV_vs_best_classical", "share_of_total_gap_val_pct"], bo_d.loc["VOR_b5_k1_vs_b4", "share_of_total_gap_val_pct"], 100.0 - bo_d.loc["JOV_vs_best_classical", "share_of_total_gap_val_pct"] - bo_d.loc["VOR_b5_k1_vs_b4", "share_of_total_gap_val_pct"], bo_d.loc["total_improvement_space", "validation_weekly_usd"]),
        ("Backorder\nTesting (52w)", bo_d.loc["JOV_vs_best_classical", "share_of_total_gap_test_pct"], bo_d.loc["VOR_b5_k1_vs_b4", "share_of_total_gap_test_pct"], 100.0 - bo_d.loc["JOV_vs_best_classical", "share_of_total_gap_test_pct"] - bo_d.loc["VOR_b5_k1_vs_b4", "share_of_total_gap_test_pct"], bo_d.loc["total_improvement_space", "testing_weekly_usd"]),
    ]

    y_pos = np.array([3.2, 2.2, 1.0, 0.0])
    for idx, (lbl, jov, vor, evpi, wk_tot) in enumerate(bars):
        yp = y_pos[idx]
        ax1.barh(yp, jov, height=0.56, color=BLUE, label="JOV (B4 - B1-Flex+R1)" if idx == 0 else "")
        ax1.barh(yp, vor, left=jov, height=0.56, color=TEAL, label="VOR (B5 G=1.0,k=1.0 - B4)" if idx == 0 else "")
        ax1.barh(yp, evpi, left=jov + vor, height=0.56, color="#CBD5E1", label="Remaining EVPI (B6 - B5)" if idx == 0 else "")
        ax1.text(jov / 2, yp, f"{jov:.1f}%", ha="center", va="center", color="white", fontsize=8.4, weight="bold")
        if vor >= 9.0:
            ax1.text(jov + vor / 2, yp, f"{vor:.1f}%", ha="center", va="center", color="white", fontsize=8.4, weight="bold")
        else:
            ax1.annotate(
                f"VOR {vor:.1f}%",
                xy=(jov + vor / 2, yp + 0.28),
                xytext=(jov + vor / 2 + 4.0, yp + 0.45),
                fontsize=7.8,
                color=TEAL,
                weight="bold",
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.9),
            )
        ax1.text(jov + vor + evpi / 2, yp, f"EVPI {evpi:.1f}%", ha="center", va="center", color=INK, fontsize=8.2, weight="bold")
        ax1.text(101.8, yp, f"${wk_tot:.1f}/wk", va="center", fontsize=8.2, color=MUTE, parse_math=False)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([b[0] for b in bars], fontsize=8.8)
    ax1.set_xlim(0, 117)
    ax1.set_ylim(-0.6, 3.95)
    ax1.set_xlabel("Share of total gap (B6 - B1-Flexible+R1) (%)   [right label: total gap $/week]")
    ax1.set_title("A. Value decomposition share (JOV + VOR + EVPI = 100%)", loc="left", fontsize=10.6, weight="bold", pad=10)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.45, -0.26), ncol=3, frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.9)

    # Panel B: Paired % of B6 profit comparison (Validation 26w vs Testing 52w)
    ax2 = fig.add_axes([0.575, 0.205, 0.380, 0.565])
    ax2.grid(True, axis="y", color=GRID, lw=0.8)

    ls_val = df_val[df_val.fulfillment_mode == "lost_sales"].set_index("policy_label")
    ls_tst = df_sum[df_sum.fulfillment_mode == "lost_sales"].set_index("policy_label")
    bo_val = df_val[df_val.fulfillment_mode == "backorder"].set_index("policy_label")
    bo_tst = df_sum[df_sum.fulfillment_mode == "backorder"].set_index("policy_label")

    b6_v_ls = float(ls_val.loc["B6_Oracle", "terminal_adjusted_economic_profit"])
    b6_v_bo = float(bo_val.loc["B6_Oracle", "terminal_adjusted_economic_profit"])

    items = [
        ("B0+R1\n(LS)", 100.0 * float(ls_val.loc["B0+R1", "terminal_adjusted_economic_profit"]) / b6_v_ls, float(ls_tst.loc["B0+R1", "pct_of_b6_profit"])),
        ("B1-Flex\n(LS)", 100.0 * float(ls_val.loc["B1-Flexible+R1", "terminal_adjusted_economic_profit"]) / b6_v_ls, float(ls_tst.loc["B1-Flexible+R1", "pct_of_b6_profit"])),
        ("B4\n(LS)", 100.0 * float(ls_val.loc["B4", "terminal_adjusted_economic_profit"]) / b6_v_ls, float(ls_tst.loc["B4", "pct_of_b6_profit"])),
        ("B5(1,1)\n(LS)", 100.0 * float(ls_val.loc["B5_G1.0_K1.0", "terminal_adjusted_economic_profit"]) / b6_v_ls, float(ls_tst.loc["B5_G1.0_K1.0", "pct_of_b6_profit"])),
        ("B5(5,1)\n(LS)", 100.0 * float(ls_val.loc["B5_G5.0_K1.0", "terminal_adjusted_economic_profit"]) / b6_v_ls, float(ls_tst.loc["B5_G5.0_K1.0", "pct_of_b6_profit"])),
        ("B4\n(BO)", 100.0 * float(bo_val.loc["B4", "terminal_adjusted_economic_profit"]) / b6_v_bo, float(bo_tst.loc["B4", "pct_of_b6_profit"])),
        ("B5(1,1)\n(BO)", 100.0 * float(bo_val.loc["B5_G1.0_K1.0", "terminal_adjusted_economic_profit"]) / b6_v_bo, float(bo_tst.loc["B5_G1.0_K1.0", "pct_of_b6_profit"])),
    ]

    x = np.arange(len(items))
    w = 0.36
    vals_v = [it[1] for it in items]
    vals_t = [it[2] for it in items]
    ax2.bar(x - w / 2, vals_v, width=w, color=SLATE, alpha=0.85, label="Validation (26w, Periods 200-225)")
    ax2.bar(x + w / 2, vals_t, width=w, color=TEAL, label="Testing (52w, Periods 226-277)")
    ax2.axhline(100.0, color=PLUM, ls=":", lw=1.2, label="B6 Oracle (100%)")

    for xi, (vv, vt) in enumerate(zip(vals_v, vals_t)):
        ax2.text(xi - w / 2, vv + 0.55, f"{vv:.1f}", ha="center", va="bottom", fontsize=7.4, color=MUTE)
        ax2.text(xi + w / 2, vt + 0.55, f"{vt:.1f}", ha="center", va="bottom", fontsize=7.4, color=TEAL, weight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels([it[0] for it in items], fontsize=8.3)
    ax2.set_ylim(64, 102.5)
    ax2.set_ylabel("Share of B6 Oracle profit (%)")
    ax2.set_title("B. Profit efficiency (% of B6) across Validation & Testing", loc="left", fontsize=10.6, weight="bold", pad=10)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.50, -0.26), ncol=3, frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.8)

    save_fig(fig, "02_validation_vs_testing_generalization")


def fig3_testing_trajectories(df_traj: pd.DataFrame) -> None:
    """Figure 3: 52-Week Cumulative Economic Profit & Rolling Service Trajectory (Periods 226-277)."""
    picks = ["B6_Oracle", "B5_G5.0_K1.0", "B5_G1.0_K1.0", "B4", "B1-Flexible+R1", "B0+R1"]
    sub = df_traj[(df_traj.fulfillment_mode == "lost_sales") & (df_traj.policy_label.isin(picks))].copy()
    save(sub, F / "03_testing_52w_trajectories.csv")

    fig = page(
        3,
        "52-week Testing trajectory evolution: Cumulative profit & fill-rate resilience",
        "Periods 226-277 (2015-05-23 to 2016-05-20, Lost Sales)    /    Weekly demand swings from 1,121 to 2,766 units (+32.4% higher std vs Validation)",
        "MILP policies smoothly track B6 through seasonal spikes (Weeks 245-262); B1-Flex+R1 suffers mid-year stockout drops and B0+R1 loses ~$10k to weekly fixed-order friction.",
    )

    specs = [
        ("B6_Oracle", PLUM, "--", 2.0, "B6 Oracle ($37,473)"),
        ("B5_G5.0_K1.0", GREEN_DARK, "-", 2.3, "B5 (G=5.0, k=1.0) ($35,710)"),
        ("B5_G1.0_K1.0", TEAL, "-", 2.1, "B5 (G=1.0, k=1.0) ($35,531)"),
        ("B4", BLUE, "-.", 1.9, "B4 Deterministic ($35,480)"),
        ("B1-Flexible+R1", GOLD, "-", 1.9, "B1-Flexible+R1 ($34,141)"),
        ("B0+R1", SLATE, ":", 1.8, "B0+R1 ($25,660)"),
    ]

    # Panel A: Cumulative economic profit
    ax1 = fig.add_axes([0.072, 0.200, 0.415, 0.570])
    ax1.grid(True, color=GRID, lw=0.8)
    for plbl, col, ls, lw, leg in specs:
        s = sub[sub.policy_label == plbl].sort_values("period_id")
        ax1.plot(s.period_id, s.cumulative_economic_profit, color=col, ls=ls, lw=lw, label=leg)

    ax1.set_xlim(226, 277)
    ax1.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    ax1.set_xlabel("M5 retail week (Period ID: 226 = May 2015, 277 = May 2016)")
    ax1.set_ylabel("Cumulative economic profit (USD)")
    ax1.set_title("A. 52-week cumulative economic profit", loc="left", fontsize=10.8, weight="bold", pad=10)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=GRID, fontsize=8.0)

    # Panel B: Cumulative fill rate (%) + weekly demand bars in background
    ax2 = fig.add_axes([0.555, 0.200, 0.395, 0.570])
    ax2.grid(True, color=GRID, lw=0.8)

    dem_s = sub[sub.policy_label == "B6_Oracle"].sort_values("period_id")
    ax2_bg = ax2.twinx()
    ax2_bg.bar(dem_s.period_id, dem_s.total_demand, width=0.72, color="#E2E8F0", alpha=0.55, zorder=1)
    ax2_bg.set_ylim(0, 6200)
    ax2_bg.set_ylabel("Weekly total demand (units, gray bars)", color=SLATE, fontsize=8.8)
    ax2_bg.tick_params(axis="y", colors=SLATE, labelsize=8.3)
    ax2_bg.spines["top"].set_visible(False)
    ax2_bg.spines["left"].set_visible(False)
    ax2_bg.spines["right"].set_color(GRID)

    ax2.set_zorder(ax2_bg.get_zorder() + 1)
    ax2.patch.set_visible(False)

    for plbl, col, ls, lw, _ in specs:
        s = sub[sub.policy_label == plbl].sort_values("period_id")
        ax2.plot(s.period_id, s.cumulative_fill_rate_pct, color=col, ls=ls, lw=lw, zorder=4)

    ax2.annotate(
        "Peak demand week\n(P275: 2,766 units)",
        xy=(275, 97.6),
        xytext=(261.0, 96.15),
        fontsize=7.9,
        color=RED,
        weight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=GRID, alpha=0.92),
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.0),
    )

    ax2.set_xlim(226, 277)
    ax2.set_ylim(94.2, 100.4)
    ax2.set_xlabel("M5 retail week (Period ID)")
    ax2.set_ylabel("Cumulative micro fill rate (%)")
    ax2.set_title("B. Cumulative fill-rate trajectory vs. weekly demand", loc="left", fontsize=10.8, weight="bold", pad=10)

    save_fig(fig, "03_testing_52w_trajectories")


def fig4_project_rq123_overview(
    df_sum: pd.DataFrame,
    df_mgr: pd.DataFrame,
    df_p7_b5: pd.DataFrame,
    df_p8_prem: pd.DataFrame,
) -> None:
    """Figure 4: One-Page Executive Overview of RQ1 (Quality), RQ2 (Scalability), RQ3 (Economics)."""
    # Build compact underlying summary CSV for Figure 4
    ls = df_sum[df_sum.fulfillment_mode == "lost_sales"].set_index("policy_label")
    bo = df_sum[df_sum.fulfillment_mode == "backorder"].set_index("policy_label")
    ov_rows = [
        dict(rq="RQ1", metric="Testing 52w B0+R1 (% B6 LS)", value=float(ls.loc["B0+R1", "pct_of_b6_profit"]), unit="%"),
        dict(rq="RQ1", metric="Testing 52w B1-Flex+R1 (% B6 LS)", value=float(ls.loc["B1-Flexible+R1", "pct_of_b6_profit"]), unit="%"),
        dict(rq="RQ1", metric="Testing 52w B4 (% B6 LS)", value=float(ls.loc["B4", "pct_of_b6_profit"]), unit="%"),
        dict(rq="RQ1", metric="Testing 52w B5 G=1.0 (% B6 LS)", value=float(ls.loc["B5_G1.0_K1.0", "pct_of_b6_profit"]), unit="%"),
        dict(rq="RQ1", metric="Testing 52w B5 G=5.0 (% B6 LS)", value=float(ls.loc["B5_G5.0_K1.0", "pct_of_b6_profit"]), unit="%"),
        dict(rq="RQ1", metric="Testing 52w B5 G=1.0 (% B6 BO)", value=float(bo.loc["B5_G1.0_K1.0", "pct_of_b6_profit"]), unit="%"),
        dict(rq="RQ2", metric="B5 N=100 Parallel LR vs Gurobi Speedup", value=37.96 / 23.07, unit="x"),
        dict(rq="RQ2", metric="B5 N=500 Parallel LR LB Gain vs Gurobi", value=2274.3, unit="USD"),
        dict(rq="RQ2", metric="B4/B5 N=500 W=4 Strong Speedup", value=3.34, unit="x"),
        dict(rq="RQ3", metric="Testing 52w B5 +20% Capacity Gain", value=float(df_mgr[(df_mgr.policy_label == "B5_G1.0_K1.0") & (df_mgr.variant_label == "Capacity_1.20x")].profit_delta_vs_baseline_usd.iloc[0]), unit="USD"),
        dict(rq="RQ3", metric="Testing 52w B5 +20% Budget Gain", value=float(df_mgr[(df_mgr.policy_label == "B5_G1.0_K1.0") & (df_mgr.variant_label == "Budget_1.20x")].profit_delta_vs_baseline_usd.iloc[0]), unit="USD"),
        dict(rq="RQ3", metric="Val 26w B5 LeadTime 2w->1w Breakeven", value=float(df_p8_prem[(df_p8_prem.offer_id == "LeadTime_2w_to_1w") & (df_p8_prem.policy_label == "B5_G1.0_K1.0")].bisection_breakeven_premium_pct.iloc[0]), unit="%"),
    ]
    save(pd.DataFrame(ov_rows), F / "04_project_rq123_overview.csv")

    fig = page(
        4,
        "Project executive synthesis: RQ1 decision quality, RQ2 parallel scale & RQ3 economics",
        "Three-pillar summary integrating Phase 5-9 evidence across CA_1 52-week Testing & 12-1,000 SKU scaling",
        "Takeaway: Robust joint MILP captures 94.8%-95.9% of Oracle profit; parallel decomposition scales B5 to 500+ SKUs; capacity & lead time dominate cash & MOQ.",
        figsize=(15.4, 8.6),
    )

    # Panel A: RQ1 — 52w Testing Efficiency Ladder
    ax1 = fig.add_axes([0.055, 0.210, 0.265, 0.555])
    ax1.grid(True, axis="y", color=GRID, lw=0.8)
    rq1_lbls = ["B0+R1\n(LS)", "B1-Flex\n(LS)", "B4\n(LS)", "B5(1,1)\n(LS)", "B5(5,1)\n(LS)", "B5(1,1)\n(BO)"]
    rq1_vals = [
        float(ls.loc["B0+R1", "pct_of_b6_profit"]),
        float(ls.loc["B1-Flexible+R1", "pct_of_b6_profit"]),
        float(ls.loc["B4", "pct_of_b6_profit"]),
        float(ls.loc["B5_G1.0_K1.0", "pct_of_b6_profit"]),
        float(ls.loc["B5_G5.0_K1.0", "pct_of_b6_profit"]),
        float(bo.loc["B5_G1.0_K1.0", "pct_of_b6_profit"]),
    ]
    rq1_cols = [SLATE, GOLD, BLUE, TEAL, GREEN_DARK, PLUM]
    x1 = np.arange(len(rq1_lbls))
    ax1.bar(x1, rq1_vals, width=0.62, color=rq1_cols, edgecolor="white")
    ax1.axhline(100.0, color=PLUM, ls=":", lw=1.1)
    for xi, v in enumerate(rq1_vals):
        ax1.text(xi, v + 0.65, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.6, weight="bold", color=INK)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(rq1_lbls, fontsize=7.8)
    ax1.set_ylim(64, 102.5)
    ax1.set_ylabel("52-week profit (% of B6 Oracle)")
    ax1.set_title("RQ1. Out-of-time 52w decision quality", loc="left", fontsize=10.3, weight="bold", pad=10)

    # Panel B: RQ2 — B5 12-1,000 SKU Wall Time (Monolithic vs Serial vs Parallel W=4)
    ax2 = fig.add_axes([0.382, 0.210, 0.265, 0.555])
    ax2.grid(True, color=GRID, lw=0.8)
    for solver_name, col, mk, ls_s, leg in (
        ("Monolithic_Gurobi", GOLD, "o", "--", "Monolithic Gurobi (4T)"),
        ("Lagrangian_Serial", SLATE, "^", ":", "Serial LR (1T)"),
        ("Lagrangian_Parallel", TEAL, "s", "-", "Parallel LR (W=4 x 1T)"),
    ):
        s = df_p7_b5[df_p7_b5.method == solver_name].sort_values("n_skus")
        ax2.plot(s.n_skus, s.total_wall_seconds, color=col, marker=mk, ls=ls_s, lw=2.0, ms=5.5, label=leg)
    ax2.axhline(60.0, color=RED, ls="--", lw=1.1, alpha=0.8)
    ax2.text(14, 61.8, "60s TimeLimit", fontsize=7.6, color=RED, weight="bold")
    ax2.annotate(
        "N=500: Parallel LR LB\n+$2,274 tighter vs Gurobi",
        xy=(500, 62.5),
        xytext=(13.5, 48.0),
        fontsize=7.5,
        color=TEAL,
        weight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=TEAL, alpha=0.94),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.95),
        parse_math=False,
    )
    ax2.set_xscale("log")
    ax2.set_xticks([12, 50, 100, 250, 500, 1000])
    ax2.get_xaxis().set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax2.set_ylim(0, 76)
    ax2.set_xlabel("Number of SKUs (log scale, synthetic)")
    ax2.set_ylabel("Wall-clock time (s)")
    ax2.set_title("RQ2. Robust B5 parallel scalability", loc="left", fontsize=10.3, weight="bold", pad=10)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.3)

    # Panel C: RQ3 — 52w Testing Resource Expansion Check (+20% Cap vs +20% Budget)
    ax3 = fig.add_axes([0.708, 0.210, 0.252, 0.555])
    ax3.grid(True, axis="y", color=GRID, lw=0.8)
    ax3.axhline(0.0, color=INK, lw=0.9)

    res_m = df_mgr[df_mgr.check_group == "resource_expansion"].set_index(["policy_label", "variant_label"])
    rq3_lbls = ["B4\n+20% Bud", "B4\n+20% Cap", "B5\n+20% Bud", "B5\n+20% Cap"]
    rq3_vals = [
        float(res_m.loc[("B4", "Budget_1.20x"), "profit_delta_vs_baseline_usd"]),
        float(res_m.loc[("B4", "Capacity_1.20x"), "profit_delta_vs_baseline_usd"]),
        float(res_m.loc[("B5_G1.0_K1.0", "Budget_1.20x"), "profit_delta_vs_baseline_usd"]),
        float(res_m.loc[("B5_G1.0_K1.0", "Capacity_1.20x"), "profit_delta_vs_baseline_usd"]),
    ]
    rq3_cols = [SLATE, BLUE, RED, TEAL]
    x3 = np.arange(len(rq3_lbls))
    ax3.bar(x3, rq3_vals, width=0.56, color=rq3_cols, edgecolor="white")
    for xi, v in enumerate(rq3_vals):
        va = "bottom" if v >= 0 else "top"
        dy = 16 if v >= 0 else -16
        ax3.text(xi, v + dy, f"${v:+,.0f}", ha="center", va=va, fontsize=8.0, weight="bold", color=rq3_cols[xi] if v < 0 else INK, parse_math=False)

    ax3.text(
        0.04,
        0.92,
        "Phase 8 Supplier Premiums (Val):\n• Lead Time 2w->1w: +0.75% max\n• Agile (L=1, M10): +1.08%-1.62%\n• MOQ cut alone: <=0.25% max",
        transform=ax3.transAxes,
        va="top",
        fontsize=7.5,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#F8FAFC", edgecolor=GRID),
        parse_math=False,
    )
    ax3.set_xticks(x3)
    ax3.set_xticklabels(rq3_lbls, fontsize=8.0)
    ax3.set_ylim(-230, 820)
    ax3.yaxis.set_major_formatter(StrMethodFormatter("${x:+,.0f}"))
    ax3.set_ylabel("52-week profit delta vs. 1.00x baseline (USD)")
    ax3.set_title("RQ3. Capacity vs. budget & supplier value", loc="left", fontsize=10.3, weight="bold", pad=10)

    save_fig(fig, "04_project_rq123_overview")


def main() -> None:
    F.mkdir(parents=True, exist_ok=True)
    df_sum = pd.read_csv(OUT / "testing_52w_summary.csv", float_precision="round_trip")
    df_decomp = pd.read_csv(OUT / "testing_value_decomposition.csv", float_precision="round_trip")
    df_traj = pd.read_csv(OUT / "testing_weekly_trajectories.csv", float_precision="round_trip")
    df_mgr = pd.read_csv(OUT / "testing_managerial_verification.csv", float_precision="round_trip")
    df_val = pd.read_csv(ROOT / "phase5/validation_26w_summary.csv", float_precision="round_trip")
    df_p7_b5 = pd.read_csv(ROOT / "phase7/scaling_benchmark_b5.csv", float_precision="round_trip")
    df_p8_prem = pd.read_csv(ROOT / "phase8/supplier_premium_breakeven.csv", float_precision="round_trip")

    fig1_testing_panorama(df_sum)
    fig2_validation_vs_testing(df_decomp, df_sum, df_val)
    fig3_testing_trajectories(df_traj)
    fig4_project_rq123_overview(df_sum, df_mgr, df_p7_b5, df_p8_prem)
    print("Generated 4 Phase 9 final research figures (PNG + SVG + CSV) in phase9/figures/")


if __name__ == "__main__":
    main()
