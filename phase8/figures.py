"""Task 5: Generate 4 publication-grade static research figures (PNG + SVG + CSV) for Phase 8."""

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
        "svg.hashsalt": "ieor-phase-8",
        "axes.labelpad": 6,
    }
)


def page(no: int, title: str, sub: str, note: str, figsize=(14.6, 8.6)):
    fig = plt.figure(figsize=figsize, facecolor="white")
    fig.text(
        0.048,
        0.952,
        f"ECONOMIC VALUE, RESOURCE PRICING & SUPPLIER VALUATION     /     PHASE 8 (RQ3)        FIG.  {no:02d}",
        color=TEAL,
        fontsize=9.8,
        weight="bold",
    )
    fig.text(0.048, 0.892, title, fontsize=19.0, weight="bold")
    fig.text(0.048, 0.852, sub, fontsize=10.1, color=MUTE, parse_math=False)
    fig.add_artist(Line2D([0.048, 0.958], [0.062, 0.062], color=GRID, lw=1))
    fig.text(0.048, 0.026, note, color=MUTE, fontsize=9.0, parse_math=False)
    return fig


def save_fig(fig, stem: str) -> None:
    fig.savefig(F / f"{stem}.png", dpi=180)
    fig.savefig(F / f"{stem}.svg", metadata={"Date": None})
    plt.close(fig)


def fig1_resource_pricing(df_res: pd.DataFrame, df_shadow: pd.DataFrame) -> None:
    """Figure 1: 26-week Budget & Capacity Profit Curves + Shadow Price vs. Finite Difference."""
    save(df_res, F / "01_resource_pricing_curves.csv")
    sh_plot = df_shadow[df_shadow.perturbation.isin(["uniform_8w_budget", "uniform_8w_capacity"])].copy()
    save(sh_plot, F / "01_shadow_vs_fd_comparison.csv")

    fig = page(
        1,
        "Shared resource pricing: 26-week profit response & shadow price vs. finite difference",
        "Left: 26-week CA_1 Validation economic profit across Budget (0.7x-1.5x) & Capacity (0.6x-1.5x)    /    Right: Period 200 Lagrangian shadow price vs. exact MILP FD",
        "Below 1.0x, budget yields up to +$2.02/($/wk) over 26w; above 1.0x, budget saturates while +20%-50% warehouse capacity still adds +$222 to +$530 by cutting shock deferrals.",
    )

    # Left panel: 26-week profit vs resource multiplier (Budget vs Capacity, B4 & B5)
    ax1 = fig.add_axes([0.068, 0.215, 0.415, 0.535])
    ax1.grid(True, color=GRID, lw=0.8)
    ax1.axvline(1.0, color=SLATE, ls=":", lw=1.4, label="Frozen 1.0x baseline ($3,470/wk; 7,789 slots)")

    specs = [
        ("budget", "B5_G1.0_K1.0", TEAL, "s", "-", "B5 Budget sweep"),
        ("capacity", "B5_G1.0_K1.0", BLUE, "o", "-", "B5 Capacity sweep"),
        ("budget", "B4", GOLD, "^", "--", "B4 Budget sweep"),
        ("capacity", "B4", PLUM, "d", "--", "B4 Capacity sweep"),
    ]
    for rtype, plbl, col, mk, ls, leg in specs:
        sub = df_res[(df_res.resource_type == rtype) & (df_res.policy_label == plbl)].sort_values("multiplier")
        ax1.plot(
            sub.multiplier,
            sub.terminal_adjusted_economic_profit,
            color=col,
            lw=2.2,
            ls=ls,
            marker=mk,
            ms=6.0,
            markeredgecolor="white",
            label=leg,
        )

    ax1.annotate(
        "Tight budget (0.7x->0.8x):\nB5 +$700 (+$2.02 per $/wk)",
        xy=(0.70, 17250.5),
        xytext=(0.74, 16560),
        fontsize=7.9,
        color=TEAL,
        weight="bold",
        arrowprops=dict(arrowstyle="->", color=TEAL),
    )
    ax1.annotate(
        "Tight capacity (0.6x):\nFIFO deferral 12%-15%\n(B4 -$1,341 vs base)",
        xy=(0.60, 16502.2),
        xytext=(0.62, 16080),
        fontsize=7.8,
        color=PLUM,
        weight="bold",
        arrowprops=dict(arrowstyle="->", color=PLUM),
    )
    ax1.annotate(
        "Budget saturates >1.0x;\nCapacity +50% lifts B5 to $18,420",
        xy=(1.50, 18420.2),
        xytext=(1.03, 18520),
        fontsize=7.8,
        color=BLUE,
        weight="bold",
        arrowprops=dict(arrowstyle="->", color=BLUE),
    )

    ax1.set_xlim(0.55, 1.56)
    ax1.set_ylim(15900, 18820)
    ax1.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    ax1.set_xlabel("Resource scaling multiplier  (relative to frozen CA_1 baseline)")
    ax1.set_ylabel("26-week economic profit  /  USD")
    ax1.set_title("A. 26-week rolling profit vs. Budget & Capacity scale", loc="left", fontsize=10.6, weight="bold", pad=10)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.175), ncol=2, frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.5)

    # Right panel: Period 200 Shadow Price vs. Exact MILP Finite Difference (6 active regime-model pairs)
    ax2 = fig.add_axes([0.558, 0.215, 0.398, 0.535])
    ax2.grid(axis="y", color=GRID, lw=0.8)

    bar_specs = [
        ("P200_Baseline_1.0B_1.0C", "B4", "uniform_8w_budget", "Base\nBud (B4)"),
        ("P200_Baseline_1.0B_1.0C", "B5_G1.0_K1.0", "uniform_8w_budget", "Base\nBud (B5)"),
        ("P200_TightBudget_0.8B_1.0C", "B4", "uniform_8w_budget", "0.8B\nBud (B4)"),
        ("P200_TightBudget_0.8B_1.0C", "B5_G1.0_K1.0", "uniform_8w_budget", "0.8B\nBud (B5)"),
        ("P200_TightCapacity_1.0B_0.6C", "B4", "uniform_8w_capacity", "0.6C\nCap (B4)"),
        ("P200_TightCapacity_1.0B_0.6C", "B5_G1.0_K1.0", "uniform_8w_capacity", "0.6C\nCap (B5)"),
    ]
    sidx = df_shadow.set_index(["regime", "policy_label", "perturbation"])
    sh_vals = [float(sidx.loc[(r, p, pt), "lagrangian_shadow_price"]) for r, p, pt, _ in bar_specs]
    fd_vals = [float(sidx.loc[(r, p, pt), "finite_diff_marginal_value"]) for r, p, pt, _ in bar_specs]
    x = np.arange(len(bar_specs))
    w = 0.35

    b1 = ax2.bar(x - w / 2, sh_vals, width=w, color=TEAL, label="Lagrangian shadow price  sum(lambda)  [8w dual]")
    b2 = ax2.bar(x + w / 2, fd_vals, width=w, color=BLUE, label="Exact MILP finite difference  -dJ*/dR  [8w primal]")
    ax2.bar_label(b1, labels=[f"{v:.2f}" for v in sh_vals], padding=3, fontsize=7.6, color=TEAL, weight="bold")
    ax2.bar_label(b2, labels=[f"{v:.2f}" for v in fd_vals], padding=3, fontsize=7.6, color=BLUE, weight="bold")

    ax2.axvline(3.5, color=INK, ls="--", lw=1.0, alpha=0.55)
    ax2.text(1.5, 1.24, "Budget marginal value ($/USD-wk)", ha="center", fontsize=8.3, color=INK, weight="bold")
    ax2.text(4.5, 1.24, "Capacity ($/slot)", ha="center", fontsize=8.3, color=INK, weight="bold")
    ax2.annotate(
        "B5 shadow price within\n6.8%-9.1% of exact FD\nin tight regimes",
        xy=(2.90, 1.13),
        xytext=(0.10, 0.90),
        fontsize=7.9,
        color=INK,
        weight="bold",
        arrowprops=dict(arrowstyle="->", color=TEAL),
    )

    ax2.set_xticks(x, [s[3] for s in bar_specs], fontsize=8.2)
    ax2.set_ylim(0, 1.34)
    ax2.yaxis.set_major_formatter(StrMethodFormatter("${x:.2f}"))
    ax2.set_xlabel("Period 200 regime & binding resource  (non-binding regimes = $0.00)")
    ax2.set_ylabel("8-week marginal loss reduction  /  USD per unit")
    ax2.set_title("B. Lagrangian shadow price vs. exact MILP finite diff", loc="left", fontsize=10.6, weight="bold", pad=10)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.175), ncol=1, frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.6)

    save_fig(fig, "01_resource_pricing_marginal_value")


def fig2_supplier_valuation(
    df_moq: pd.DataFrame,
    df_lt: pd.DataFrame,
    df_prem: pd.DataFrame,
) -> None:
    """Figure 2: MOQ vs. Lead-Time Profit Impact + Breakeven Unit Price Premium (%)."""
    save(df_moq, F / "02_moq_sensitivity_chart.csv")
    save(df_lt, F / "02_lead_time_sensitivity_chart.csv")
    save(df_prem, F / "02_supplier_breakeven_chart.csv")

    fig = page(
        2,
        "Supplier negotiation value: MOQ vs. Lead-Time impact and breakeven price premium",
        "Left: 26-week profit gain vs. frozen baseline (MOQ=25%, L=1w)    /    Right: Maximum acceptable unit cost premium (%) — analytical dilution vs. exact 26w bisection",
        "Lead-time compression (L=3w->2w->1w) yields strictly monotonic +$423 to +$1,471 profit gains (up to 0.75%-1.62% premium); MOQ reduction is largely non-binding (<0.30% premium).",
    )

    # Left panel: Dual sub-series showing Lead Time (top-axis/solid) vs MOQ (bottom-axis/dashed) via clean side-by-side layout
    # Even cleaner: Top-Left = Lead Time sensitivity, Bottom-Left = MOQ sensitivity, Right = Breakeven Price Premium!
    ax_lt = fig.add_axes([0.068, 0.495, 0.395, 0.275])
    ax_moq = fig.add_axes([0.068, 0.145, 0.395, 0.265])

    ax_lt.grid(True, color=GRID, lw=0.8)
    ax_lt.axhline(0.0, color=SLATE, ls=":", lw=1.2)
    for plbl, col, mk, ls, leg in (
        ("B5_G1.0_K1.0", TEAL, "s", "-", "B5 (G=1.0, k=1.0)"),
        ("B4", BLUE, "o", "--", "B4 (Deterministic)"),
    ):
        sub = df_lt[df_lt.policy_label == plbl].sort_values("lead_time_weeks")
        ax_lt.plot(sub.lead_time_weeks, sub.profit_vs_baseline_usd, color=col, lw=2.3, ls=ls, marker=mk, ms=6.2, markeredgecolor="white", label=leg)
    ax_lt.annotate(
        "L=3w -> L=1w:\n+$2,078 (B5) / +$1,692 (B4)",
        xy=(3, -2078.2),
        xytext=(1.35, -1840),
        fontsize=7.9,
        color=RED,
        weight="bold",
        parse_math=False,
        arrowprops=dict(arrowstyle="->", color=RED),
    )
    ax_lt.set_xticks([0, 1, 2, 3], ["L = 0w\n(Instant)", "L = 1w\n(Base)", "L = 2w", "L = 3w"], fontsize=8.4)
    ax_lt.set_ylim(-2450, 520)
    ax_lt.yaxis.set_major_formatter(StrMethodFormatter("${x:+,.0f}"))
    ax_lt.set_ylabel("26w profit vs. L=1w")
    ax_lt.set_title("A1. Lead Time sensitivity (strictly monotonic)", loc="left", fontsize=10.3, weight="bold", pad=7)
    ax_lt.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.6)

    ax_moq.grid(True, color=GRID, lw=0.8)
    ax_moq.axhline(0.0, color=SLATE, ls=":", lw=1.2)
    for plbl, col, mk, ls, leg in (
        ("B5_G1.0_K1.0", TEAL, "s", "-", "B5 (G=1.0, k=1.0)"),
        ("B4", BLUE, "o", "--", "B4 (Deterministic)"),
    ):
        sub = df_moq[df_moq.policy_label == plbl].sort_values("moq_pct")
        ax_moq.plot(sub.moq_pct, sub.profit_vs_baseline_usd, color=col, lw=2.2, ls=ls, marker=mk, ms=5.8, markeredgecolor="white", label=leg)
    ax_moq.annotate("Fixed cost K induces 2-4w lots;\nMOQ <= 100% is largely non-binding\n(small rolling noise +/- $250)", xy=(0, -246.0), xytext=(22, -460), fontsize=7.6, color=MUTE, arrowprops=dict(arrowstyle="->", color=MUTE))
    ax_moq.set_xticks([0, 10, 25, 50, 100], ["0%\n(No MOQ)", "10%", "25%\n(Base)", "50%", "100%"], fontsize=8.3)
    ax_moq.set_ylim(-580, 560)
    ax_moq.yaxis.set_major_formatter(StrMethodFormatter("${x:+,.0f}"))
    ax_moq.set_xlabel("MOQ threshold  (% of reference weekly demand)")
    ax_moq.set_ylabel("26w profit vs. 25% MOQ")
    ax_moq.set_title("A2. MOQ sensitivity (fixed-cost dominated)", loc="left", fontsize=10.3, weight="bold", pad=7)

    # Right panel: Breakeven Price Premium (%) across 5 offers (B5 & B4 exact bisection + dilution marker)
    ax_r = fig.add_axes([0.588, 0.195, 0.368, 0.575])
    ax_r.grid(axis="x", color=GRID, lw=0.8)

    offers_order = [
        ("Combined_L2M50_to_L1M10", "Combined:\nL=2w,M50 -> L=1w,M10"),
        ("LeadTime_2w_to_1w", "Lead Time:\n2w -> 1w (MOQ=25%)"),
        ("LeadTime_1w_to_0w", "Lead Time:\n1w -> 0w (VMI)"),
        ("MOQ_25_to_0", "MOQ Cut:\n25% -> 0% (L=1w)"),
        ("MOQ_50_to_10", "MOQ Cut:\n50% -> 10% (L=1w)"),
    ]
    pidx = df_prem.set_index(["offer_id", "policy_label"])
    y = np.arange(len(offers_order))
    h = 0.34

    b5_ex = [float(pidx.loc[(oid, "B5_G1.0_K1.0"), "bisection_breakeven_premium_pct"]) for oid, _ in offers_order]
    b4_ex = [float(pidx.loc[(oid, "B4"), "bisection_breakeven_premium_pct"]) for oid, _ in offers_order]
    b5_dil = [max(0.0, float(pidx.loc[(oid, "B5_G1.0_K1.0"), "dilution_premium_pct"])) for oid, _ in offers_order]
    b4_dil = [max(0.0, float(pidx.loc[(oid, "B4"), "dilution_premium_pct"])) for oid, _ in offers_order]

    bars_b5 = ax_r.barh(y - h / 2, b5_ex, height=h, color=TEAL, label="B5 Exact bisection breakeven (%)")
    bars_b4 = ax_r.barh(y + h / 2, b4_ex, height=h, color=BLUE, label="B4 Exact bisection breakeven (%)")
    ax_r.scatter(b5_dil, y - h / 2, marker="D", s=44, facecolor="white", edgecolor=RED, linewidths=1.6, zorder=5, label="Profit-dilution 1st-order approx.")
    ax_r.scatter(b4_dil, y + h / 2, marker="D", s=44, facecolor="white", edgecolor=RED, linewidths=1.6, zorder=5)

    for bar, v, d_v in zip(bars_b5, b5_ex, b5_dil, strict=True):
        x_txt = max(v, d_v) + 0.06
        ax_r.text(x_txt, bar.get_y() + bar.get_height() / 2, f"{v:.2f}%", va="center", fontsize=8.0, color=TEAL, weight="bold")
    for bar, v, d_v in zip(bars_b4, b4_ex, b4_dil, strict=True):
        x_txt = max(v, d_v) + 0.06
        ax_r.text(x_txt, bar.get_y() + bar.get_height() / 2, f"{v:.2f}%", va="center", fontsize=8.0, color=BLUE, weight="bold")

    ax_r.set_yticks(y, [o[1] for o in offers_order], fontsize=8.2)
    ax_r.invert_yaxis()
    ax_r.set_xlim(0, 2.45)
    ax_r.xaxis.set_major_formatter(StrMethodFormatter("{x:.1f}%"))
    ax_r.set_xlabel("Maximum acceptable procurement unit price premium  (%)")
    ax_r.set_title("B. Breakeven unit price premium (exact backtest vs. dilution)", loc="left", fontsize=10.5, weight="bold", pad=10)
    ax_r.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.6)

    save_fig(fig, "02_supplier_negotiation_value")


def fig3_cost_service_frontier(df_front: pd.DataFrame) -> None:
    """Figure 3: Cost-Service Trade-Off Frontier (Cash Operating Cost & Non-COGS Opex vs Fill Rate)."""
    save(df_front, F / "03_cost_service_frontier_chart.csv")

    fig = page(
        3,
        "Cost-Service trade-off frontier: B4 vs. B5 vs. classical baselines & inflection point",
        "26-week CA_1 Validation (Lost Sales)    /    Left: Total operating cost (Procurement + Fixed + Holding)    /    Right: Non-COGS operating expense (Fixed + Holding)",
        "B5 pushes past B4's 98.68% deterministic ceiling to 99.52% at just $140/pp marginal fixed+holding cost; above 99.5%, marginal cost jumps 9.1x to $1,280/pp (inflection point).",
    )

    b4 = df_front[df_front.policy_id == "B4"].copy()
    b5 = df_front[df_front.policy_id == "B5"].copy()
    cls = df_front[df_front.series_group == "phase5_classical_baseline"].copy()
    orc = df_front[df_front.series_group == "phase5_reference_oracle"].iloc[0]

    # Left panel: Total Operating Cost (Procurement + Fixed + Holding) vs Fill Rate (zoomed 95.5% - 100.1%)
    ax1 = fig.add_axes([0.068, 0.215, 0.410, 0.535])
    ax1.grid(True, color=GRID, lw=0.8)

    # All B4 & B5 scatter points
    ax1.scatter(b4.fill_rate_pct, b4.total_operating_cost_cash, s=46, color=BLUE, alpha=0.45, marker="o", label="B4 sweep (x_extra = 0..16)")
    ax1.scatter(b5.fill_rate_pct, b5.total_operating_cost_cash, s=48, color=TEAL, alpha=0.45, marker="s", label="B5 sweep (Gamma & x_extra)")

    # Pareto lines
    b4_p = b4[b4.is_pareto_cash].sort_values("fill_rate_pct")
    b5_p = b5[b5.is_pareto_cash].sort_values("fill_rate_pct").drop_duplicates(subset=["fill_rate_pct"])
    ax1.plot(b4_p.fill_rate_pct, b4_p.total_operating_cost_cash, color=BLUE, lw=2.4, marker="o", ms=6.5, markeredgecolor="white", label="B4 Pareto frontier")
    ax1.plot(b5_p.fill_rate_pct, b5_p.total_operating_cost_cash, color=TEAL, lw=2.5, marker="s", ms=6.8, markeredgecolor="white", label="B5 Pareto frontier")

    # Classical baselines within [95.5, 100]
    cls_in = cls[cls.fill_rate_pct >= 95.5]
    ax1.scatter(cls_in.fill_rate_pct, cls_in.total_operating_cost_cash, s=62, color=GOLD, marker="^", edgecolor="white", zorder=5, label="Phase 5 Classical (B0-B3)")
    offsets_l = {
        "B0+R1": (-0.65, -430),
        "B3+R1": (-0.32, 310),
        "B1-Flexible+R1": (-0.85, 290),
        "B2+R1": (0.10, -140),
        "B2+R2": (0.12, 180),
    }
    for r in cls_in.itertuples():
        dx, dy = offsets_l.get(r.policy_label, (0.05, 150))
        ax1.text(r.fill_rate_pct + dx, r.total_operating_cost_cash + dy, r.policy_label, fontsize=7.4, color=GOLD, weight="bold")

    ax1.axvline(98.68, color=BLUE, ls=":", lw=1.2, alpha=0.75)
    ax1.annotate("B4 ceiling\n98.68% (x=16)", xy=(98.68, 70556), xytext=(97.15, 71120), fontsize=7.7, color=BLUE, weight="bold", arrowprops=dict(arrowstyle="->", color=BLUE))
    ax1.annotate("B5 Inflection\n99.52% -> 99.79%\n($4,730 / +1 pp)", xy=(99.523, 70180), xytext=(98.85, 67250), fontsize=7.8, color=RED, weight="bold", arrowprops=dict(arrowstyle="->", color=RED))

    ax1.set_xlim(95.6, 100.15)
    ax1.set_ylim(65000, 72200)
    ax1.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    ax1.set_xlabel("Micro immediate fill rate  /  %  (26 weeks)")
    ax1.set_ylabel("Total operating cost (Proc + Fix + Hold)  /  USD")
    ax1.set_title("A. Cash operating cost vs. service level", loc="left", fontsize=10.6, weight="bold", pad=10)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.175), ncol=2, frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.4)

    # Right panel: Non-COGS Operating Expense (Fixed + Holding) vs Fill Rate (shows HUGE separation from B0/B3!)
    ax2 = fig.add_axes([0.558, 0.215, 0.398, 0.535])
    ax2.grid(True, color=GRID, lw=0.8)

    b4_op = b4[b4.is_pareto_non_cogs].sort_values("fill_rate_pct")
    b5_op = b5[b5.is_pareto_non_cogs].sort_values("fill_rate_pct").drop_duplicates(subset=["fill_rate_pct"])

    ax2.scatter(b4.fill_rate_pct, b4.non_cogs_operating_cost, s=42, color=BLUE, alpha=0.35, marker="o")
    ax2.scatter(b5.fill_rate_pct, b5.non_cogs_operating_cost, s=44, color=TEAL, alpha=0.35, marker="s")
    ax2.plot(b4_op.fill_rate_pct, b4_op.non_cogs_operating_cost, color=BLUE, lw=2.4, marker="o", ms=6.5, markeredgecolor="white", label="B4 Non-COGS Pareto (Fix + Hold)")
    ax2.plot(b5_op.fill_rate_pct, b5_op.non_cogs_operating_cost, color=TEAL, lw=2.5, marker="s", ms=6.8, markeredgecolor="white", label="B5 Non-COGS Pareto (Fix + Hold)")

    ax2.scatter(cls_in.fill_rate_pct, cls_in.non_cogs_operating_cost, s=62, color=GOLD, marker="^", edgecolor="white", zorder=5, label="Classical B0-B3 (high fixed fees)")
    ax2.scatter([orc.fill_rate_pct], [orc.non_cogs_operating_cost], s=90, color=PLUM, marker="*", edgecolor="white", zorder=6, label="B6 Perfect Info Oracle ($1,914)")

    offsets_r = {
        "B0+R1": (-0.95, -420),
        "B3+R1": (-0.75, 220),
        "B1-Flexible+R1": (-1.35, 360),
        "B2+R1": (0.10, 260),
        "B2+R2": (0.12, 160),
    }
    for r in cls_in.itertuples():
        dx, dy = offsets_r.get(r.policy_label, (0.05, 200))
        ax2.text(r.fill_rate_pct + dx, r.non_cogs_operating_cost + dy, r.policy_label, fontsize=7.4, color=GOLD, weight="bold")

    ax2.annotate(
        "98.4%->99.5%: $140 / +1 pp\n99.5%->99.8%: $1,280 / +1 pp (9.1x!)",
        xy=(99.523, 3009),
        xytext=(96.15, 4450),
        fontsize=7.9,
        color=RED,
        weight="bold",
        arrowprops=dict(arrowstyle="->", color=RED),
    )
    ax2.annotate(
        "B5 saves -$4,638 Fix+Hold\nvs B3+R1 at higher fill rate!",
        xy=(99.18, 7647),
        xytext=(96.05, 6500),
        fontsize=7.8,
        color=TEAL,
        weight="bold",
        arrowprops=dict(arrowstyle="->", color=TEAL),
    )

    ax2.set_xlim(95.6, 100.15)
    ax2.set_ylim(1500, 8450)
    ax2.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    ax2.set_xlabel("Micro immediate fill rate  /  %  (26 weeks)")
    ax2.set_ylabel("Non-COGS operating expense (Fix + Hold)  /  USD")
    ax2.set_title("B. Fixed + Holding expense vs. service level", loc="left", fontsize=10.6, weight="bold", pad=10)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.175), ncol=2, frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.3)

    save_fig(fig, "03_cost_service_frontier")


def fig4_tight_budget_sku_priority(df_sku: pd.DataFrame) -> None:
    """Figure 4: 80% Tight Budget SKU-Level Funding Priority (grouped by CV tier & unit margin)."""
    save(df_sku, F / "04_tight_budget_sku_priority_chart.csv")

    fig = page(
        4,
        "SKU capital allocation priority under 80% tight budget rationing (26-week Validation)",
        "Left: Budget share shift (80% vs. 100% baseline) across 12 SKUs grouped by CV tier    /    Right: 80% tight-budget fill rate vs. unit margin & historical CV (B5)",
        "Under uniform 25% gross margin rate, MILP protects high absolute unit-margin SKUs ($0.62-$0.82/u: 100% fill) & low-CV anchors (+4.1 pp share), rationing small/high-CV/low-price items.",
    )

    b5 = df_sku[df_sku.policy_label == "B5_G1.0_K1.0"].copy()
    b4 = df_sku[df_sku.policy_label == "B4"].copy()

    # Order SKUs cleanly by CV tier (Low_CV -> Mid_CV -> High_CV) then descending weekly mean
    tier_rank = {"Low_CV": 0, "Mid_CV": 1, "High_CV": 2}
    b5["tr"] = b5.cv_tier.map(tier_rank)
    b5 = b5.sort_values(["tr", "hist_weekly_mean"], ascending=[True, False]).reset_index(drop=True)
    order_skus = b5.sku_id.tolist()
    b4_ord = b4.set_index("sku_id").loc[order_skus].reset_index()

    # Left panel: Budget share shift (80% - 100%) in percentage points for B5 and B4
    ax1 = fig.add_axes([0.092, 0.185, 0.415, 0.565])
    ax1.grid(axis="x", color=GRID, lw=0.8)
    ax1.axvline(0.0, color=INK, lw=1.1)

    y = np.arange(len(order_skus))
    h = 0.36
    ax1.barh(y - h / 2, b5.share_shift_80_vs_100_pp, height=h, color=TEAL, label="B5 (G=1.0): 80% vs. 100% budget share shift")
    ax1.barh(y + h / 2, b4_ord.share_shift_80_vs_100_pp, height=h, color=BLUE, alpha=0.82, label="B4 (Det.): 80% vs. 100% budget share shift")

    # Tier separators
    ax1.axhline(3.5, color=SLATE, ls="--", lw=1.0)
    ax1.axhline(7.5, color=SLATE, ls="--", lw=1.0)
    ax1.text(3.72, 2.45, "Low CV\n(0.11-0.16)", ha="right", va="center", fontsize=7.9, color=TEAL, weight="bold")
    ax1.text(3.72, 6.25, "Mid CV\n(0.19-0.58)", ha="right", va="center", fontsize=7.9, color=BLUE, weight="bold")
    ax1.text(3.72, 9.5, "High CV\n(0.72-0.92)", ha="right", va="center", fontsize=7.9, color=GOLD, weight="bold")

    short_names = [
        f"{r.sku_id.replace('FOODS_', 'F_')} (${r.unit_margin:.2f})"
        for r in b5.itertuples()
    ]
    ax1.set_yticks(y, short_names, fontsize=8.1)
    ax1.invert_yaxis()
    ax1.set_xlim(-3.2, 3.85)
    ax1.xaxis.set_major_formatter(StrMethodFormatter("{x:+.1f} pp"))
    ax1.set_xlabel("Procurement budget share shift  (80% budget minus 100% baseline)")
    ax1.set_title("A. SKU budget share shift under 80% cash rationing", loc="left", fontsize=10.5, weight="bold", pad=10)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.4)

    # Right panel: 80% Tight-Budget Fill Rate vs Unit Margin (colored by CV tier, sized by weekly demand)
    ax2 = fig.add_axes([0.568, 0.185, 0.390, 0.565])
    ax2.grid(True, color=GRID, lw=0.8)

    tier_colors = {"Low_CV": TEAL, "Mid_CV": BLUE, "High_CV": GOLD}
    for tier in ("Low_CV", "Mid_CV", "High_CV"):
        sub = b5[b5.cv_tier == tier]
        sizes = 60.0 + 0.55 * sub.hist_weekly_mean.to_numpy(dtype=float)
        ax2.scatter(
            sub.unit_margin,
            sub.fill_rate_80_pct,
            s=sizes,
            color=tier_colors[tier],
            alpha=0.85,
            edgecolor="white",
            linewidths=1.2,
            label=f"{tier.replace('_', ' ')} (size = demand)",
            zorder=4,
        )

    label_offsets = {
        "FOODS_2_197": (-0.08, -1.05),
        "FOODS_3_587": (-0.07, -1.05),
        "FOODS_3_586": (0.025, 0.35),
        "FOODS_3_090": (-0.02, 0.65),
        "FOODS_3_555": (0.025, -0.35),
        "FOODS_3_252": (0.025, -0.45),
        "FOODS_3_080": (0.025, -0.80),
        "FOODS_3_714": (0.025, -0.35),
        "FOODS_3_318": (0.025, -0.30),
        "FOODS_3_635": (-0.04, 0.58),
        "FOODS_3_541": (0.025, -0.55),
        "FOODS_3_808": (0.025, -0.35),
    }
    for r in b5.itertuples():
        dx, dy = label_offsets.get(r.sku_id, (0.02, 0.2))
        ax2.text(
            r.unit_margin + dx,
            r.fill_rate_80_pct + dy,
            r.sku_id.replace("FOODS_", "F_"),
            fontsize=7.5,
            color=INK,
            weight="bold" if r.unit_margin >= 0.60 or r.fill_rate_80_pct < 93.0 else "normal",
        )

    ax2.axhline(97.85, color=SLATE, ls=":", lw=1.3, label="Pool micro fill rate at 80% budget (97.85%)")
    ax2.annotate(
        "High-margin SKUs ($0.62-$0.82):\n100.0% fill even at 80% cash",
        xy=(0.72, 100.0),
        xytext=(0.48, 94.0),
        fontsize=7.9,
        color=TEAL,
        weight="bold",
        parse_math=False,
        arrowprops=dict(arrowstyle="->", color=TEAL),
    )
    ax2.annotate(
        "Rationed SKUs:\nsmall/high-CV/low-price",
        xy=(0.25, 89.94),
        xytext=(0.45, 90.2),
        fontsize=7.9,
        color=RED,
        weight="bold",
        arrowprops=dict(arrowstyle="->", color=RED),
    )

    ax2.set_xlim(0.20, 0.90)
    ax2.set_ylim(88.2, 101.6)
    ax2.xaxis.set_major_formatter(StrMethodFormatter("${x:.2f}"))
    ax2.yaxis.set_major_formatter(StrMethodFormatter("{x:.0f}%"))
    ax2.set_xlabel("Absolute unit gross margin  (p_i - c_i)  /  USD per item")
    ax2.set_ylabel("80% tight-budget fill rate  /  %  (B5)")
    ax2.set_title("B. Protection by unit margin, demand & CV (B5, 80% budget)", loc="left", fontsize=10.4, weight="bold", pad=10)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.4)

    save_fig(fig, "04_tight_budget_sku_priority")


def run_all() -> None:
    F.mkdir(exist_ok=True)
    df_res = pd.read_csv(OUT / "resource_pricing_sweep.csv", float_precision="round_trip")
    df_shadow = pd.read_csv(OUT / "shadow_vs_finite_diff.csv", float_precision="round_trip")
    df_sku = pd.read_csv(OUT / "tight_budget_sku_priority.csv", float_precision="round_trip")
    df_moq = pd.read_csv(OUT / "moq_sensitivity.csv", float_precision="round_trip")
    df_lt = pd.read_csv(OUT / "lead_time_sensitivity.csv", float_precision="round_trip")
    df_prem = pd.read_csv(OUT / "supplier_premium_breakeven.csv", float_precision="round_trip")
    df_front = pd.read_csv(OUT / "cost_service_frontier.csv", float_precision="round_trip")

    fig1_resource_pricing(df_res, df_shadow)
    fig2_supplier_valuation(df_moq, df_lt, df_prem)
    fig3_cost_service_frontier(df_front)
    fig4_tight_budget_sku_priority(df_sku)
    print("Generated 4 Phase 8 research figures (PNG + SVG + CSV) in phase8/figures/")


if __name__ == "__main__":
    run_all()
