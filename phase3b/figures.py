"""Task 10: Generate 4 static research figures (PNG + SVG) and underlying CSVs."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter
import numpy as np
import pandas as pd
from pathlib import Path
from src.io import save
from src.policies import propose
from src.allocation import AllocationConfig, evaluate_value_curve
from src.allocation.contracts import canonical_inputs
from phase3a.study import config as policy_cfg, context_at, setup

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
SLATE = "#90A4AE"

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
        "font.size": 10,
        "svg.hashsalt": "ieor-phase-3b",
        "axes.labelpad": 7,
    }
)


def page(no: int, title: str, sub: str, note: str):
    fig = plt.figure(figsize=(13.6, 8.3), facecolor="white")
    fig.text(
        0.058,
        0.944,
        f"RESOURCE ALLOCATION     /     PHASE 3B                                     FIG.  {no:02d}",
        color=TEAL,
        fontsize=10,
        weight="bold",
    )
    fig.text(0.058, 0.878, title, fontsize=22, weight="bold")
    fig.text(0.058, 0.835, sub, fontsize=11.5, color=MUTE, parse_math=False)
    fig.add_artist(Line2D([0.058, 0.95], [0.075, 0.075], color=GRID, lw=1))
    fig.text(0.058, 0.038, note, color=MUTE, fontsize=9.8)
    return fig


def save_fig(fig, stem: str):
    fig.savefig(F / (stem + ".png"), dpi=180)
    fig.savefig(F / (stem + ".svg"), metadata={"Date": None})
    plt.close(fig)


def fig1_requested_vs_allocated(summary_df: pd.DataFrame):
    """Figure 1: Period 200 Requested vs R1/R2 Allocated Spending against Budget Ceiling."""
    p200 = summary_df[(summary_df.period == 200) & (summary_df.allocation_mode == "budget_only")].copy()
    order = ["B0", "B3", "B1-Strict", "B1-Flexible", "B2"]
    rows = []
    budget = float(p200.purchasing_budget.iloc[0])
    for lbl in order:
        sub = p200[p200.policy_label == lbl].set_index("allocation_rule")
        r1 = sub.loc["R1"]
        r2 = sub.loc["R2"]
        rows.append(
            dict(
                policy_label=lbl,
                requested_spending=float(r1.requested_spending),
                r1_allocated_spending=float(r1.allocated_spending),
                r2_allocated_spending=float(r2.allocated_spending),
                purchasing_budget=budget,
                r1_utilization=float(r1.budget_utilization),
                r2_utilization=float(r2.budget_utilization),
            )
        )
    df = pd.DataFrame(rows)
    save(df, F / "01_requested_vs_allocated.csv")

    fig = page(
        1,
        "Requested vs. allocated procurement spending (Period 200)",
        f"CA_1 (12 SKUs)    /    Weekly variable purchasing budget = ${budget:,.2f}    /    Budget-only allocation mode",
        "Left panel compares requested demand against budget (log-free full scale). Right panel zooms into executable spending within the $3,470.12 ceiling.",
    )
    # Left panel: full-scale requested vs allocated
    ax1 = fig.add_axes([0.078, 0.165, 0.39, 0.525])
    y_pos = np.arange(len(df))
    ax1.grid(axis="x", color=GRID, lw=0.8)
    ax1.barh(y_pos - 0.24, df.requested_spending, height=0.22, color=SLATE, label="Requested")
    ax1.barh(y_pos, df.r1_allocated_spending, height=0.22, color=BLUE, label="R1 Proportional")
    ax1.barh(y_pos + 0.24, df.r2_allocated_spending, height=0.22, color=TEAL, label="R2 Marginal Value")
    ax1.axvline(budget, color=RED, ls="--", lw=1.6, label=f"Budget (${budget:,.0f})")
    ax1.set_yticks(y_pos, df.policy_label)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 26000)
    ax1.xaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    ax1.set_xlabel("Variable procurement spending  /  USD")
    ax1.set_title("Full scale (highlighting B1/B2 conflict)", loc="left", fontsize=11.5, weight="bold", pad=42)
    ax1.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.005), ncol=2, frameon=False, fontsize=8.8)

    # Right panel: zoom within budget [0, 5050]
    ax2 = fig.add_axes([0.555, 0.165, 0.39, 0.525])
    ax2.grid(axis="x", color=GRID, lw=0.8)
    b1 = ax2.barh(y_pos - 0.17, df.r1_allocated_spending, height=0.30, color=BLUE, label="R1 Allocated")
    b2 = ax2.barh(y_pos + 0.17, df.r2_allocated_spending, height=0.30, color=TEAL, label="R2 Allocated")
    ax2.axvline(budget, color=RED, ls="--", lw=1.8, label=f"Budget = ${budget:,.2f}")
    ax2.bar_label(b1, labels=[f"${v:,.0f} ({100*u:.1f}%)" for v, u in zip(df.r1_allocated_spending, df.r1_utilization)], padding=4, fontsize=8.5, color=INK)
    ax2.bar_label(b2, labels=[f"${v:,.0f} ({100*u:.1f}%)" for v, u in zip(df.r2_allocated_spending, df.r2_utilization)], padding=4, fontsize=8.5, color=INK)
    ax2.set_yticks(y_pos, [""] * len(df))
    ax2.invert_yaxis()
    ax2.set_xlim(0, 5050)
    ax2.xaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    ax2.set_xlabel("Executable spending within budget ceiling  /  USD")
    ax2.set_title("Zoomed view (executable spending & utilization)", loc="left", fontsize=11.5, weight="bold", pad=42)
    ax2.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.005), ncol=2, frameon=False, fontsize=8.8)

    save_fig(fig, "01_requested_vs_allocated")


def fig2_sku_level_allocation(p200_df: pd.DataFrame):
    """Figure 2: SKU-level Resource Allocation comparing R1 and R2 under B2 at Period 200."""
    b2 = p200_df[p200_df.policy_label == "B2"].copy()
    r1 = b2[b2.allocation_rule == "R1"].set_index("sku_id")
    r2 = b2[b2.allocation_rule == "R2"].set_index("sku_id")
    p3a = pd.read_csv(OUT.parent / "phase3a/order_proposals_period200.csv")
    cv_map = p3a[p3a.policy_id == "B2"].set_index("sku_id")["coefficient_of_variation"]

    rows = []
    for sku in r1.index:
        rows.append(
            dict(
                sku_id=sku,
                cv=float(cv_map.loc[sku]),
                requested_spending=float(r1.loc[sku, "requested_spending"]),
                r1_allocated_spending=float(r1.loc[sku, "allocated_spending"]),
                r2_allocated_spending=float(r2.loc[sku, "allocated_spending"]),
                r1_allocated_qty=int(r1.loc[sku, "allocated_quantity"]),
                r2_allocated_qty=int(r2.loc[sku, "allocated_quantity"]),
                r2_reason=str(r2.loc[sku, "allocation_reason"]),
            )
        )
    df = pd.DataFrame(rows)
    save(df, F / "02_sku_level_allocation.csv")

    fig = page(
        2,
        "SKU-level budget allocation: R1 proportional vs. R2 marginal value",
        "Period 200 B2 proposals ($22,698.98 requested vs. $3,470.12 budget)    /    Same requests, distinct allocation logic",
        "R1 spreads 99.99% of budget across all 12 SKUs proportionally (~15.3%). R2 funds 5 high-CV SKUs ($1,483.14) and stops when 1-cycle marginal value turns non-positive.",
    )
    ax = fig.add_axes([0.165, 0.155, 0.76, 0.60])
    y_pos = np.arange(len(df))
    ax.grid(axis="x", color=GRID, lw=0.8)
    for i in range(0, len(df), 2):
        ax.axhspan(i - 0.5, i + 0.5, color="#F3F7FA", zorder=-3)
    b1 = ax.barh(y_pos - 0.18, df.r1_allocated_spending, height=0.32, color=BLUE, label="R1 Proportional (12/12 SKUs funded)")
    b2_bars = ax.barh(y_pos + 0.18, df.r2_allocated_spending, height=0.32, color=TEAL, label="R2 Marginal Value (5/12 SKUs funded)")
    ax.bar_label(b1, labels=[f"${v:,.1f} ({q:,})" for v, q in zip(df.r1_allocated_spending, df.r1_allocated_qty)], padding=4, fontsize=8.3, color=INK)
    ax.bar_label(
        b2_bars,
        labels=[f"${v:,.1f} ({q:,})" if q > 0 else "$0 (K > 1-wk gain)" for v, q in zip(df.r2_allocated_spending, df.r2_allocated_qty)],
        padding=4,
        fontsize=8.3,
        color=INK,
    )
    ax.set_yticks(y_pos, [f"{s}  (CV={cv:.2f})" for s, cv in zip(df.sku_id, df.cv)])
    ax.invert_yaxis()
    ax.set_xlim(0, 820)
    ax.xaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    ax.set_xlabel("Allocated variable procurement spending  /  USD  (units in parentheses)")
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=10)
    save_fig(fig, "02_sku_level_allocation")


def fig3_marginal_value_curve(ctx):
    """Figure 3: Total & Marginal Economic Value Curve showing fixed-order-cost non-convexity."""
    props = propose(ctx, policy_cfg("B2"))
    cfg_r2 = AllocationConfig("R2", fulfillment_mode="lost_sales")
    _, _, aligned = canonical_inputs(ctx, props, cfg_r2)

    sku_hi = "FOODS_3_541"  # high CV=0.72, activated by R2
    sku_lo = "FOODS_2_197"  # low CV=0.26, rejected by R2 under 1-cycle K
    qs_hi = list(range(0, 501, 5))
    qs_lo = list(range(0, 301, 5))
    # Include q=1 explicitly to show immediate -K discontinuity!
    qs_hi = sorted(set(qs_hi + [1, 2, 3, 4]))
    qs_lo = sorted(set(qs_lo + [1, 2, 3, 4]))

    rows_hi = evaluate_value_curve(ctx, aligned, sku_hi, qs_hi, cfg_r2)
    rows_lo = evaluate_value_curve(ctx, aligned, sku_lo, qs_lo, cfg_r2)
    df = pd.DataFrame(rows_hi + rows_lo)
    save(df, F / "03_marginal_value_curve.csv")

    d_hi = pd.DataFrame(rows_hi)
    d_lo = pd.DataFrame(rows_lo)
    k_hi = d_hi.loc[d_hi.quantity > 0, "fixed_order_cost"].iloc[0]
    k_lo = d_lo.loc[d_lo.quantity > 0, "fixed_order_cost"].iloc[0]

    # Find exact peak average score/dollar and peak total net value for FOODS_3_541
    pos_hi = d_hi[d_hi.quantity >= 45]  # >= MOQ=45
    best_score_row = pos_hi.loc[pos_hi.average_value_per_dollar.idxmax()]
    peak_val_row = pos_hi.loc[pos_hi.net_value_vs_zero.idxmax()]

    fig = page(
        3,
        "Economic value curve and fixed-order-cost non-convexity",
        f"Period 200 Lost-Sales valuation (24-wk empirical paths)    /    {sku_hi} (K=${k_hi:.2f}, CV=0.72) vs. {sku_lo} (K=${k_lo:.2f}, CV=0.26)",
        "Discontinuity at q = 0+ reflects fixed order cost K. Small orders have negative net value; R2 evaluates multi-unit activation batches rather than q=1 alone.",
    )

    # Left panel: Total net economic value V(q) - V(0)
    ax1 = fig.add_axes([0.08, 0.175, 0.40, 0.56])
    ax1.grid(True, color=GRID, lw=0.8)
    ax1.axhline(0, color=INK, lw=1.0, ls=":")
    ax1.plot(d_hi.quantity[1:], d_hi.net_value_vs_zero[1:], color=TEAL, lw=2.6, label=f"{sku_hi} (CV=0.72, K=${k_hi:.2f})")
    ax1.plot(d_lo.quantity[1:], d_lo.net_value_vs_zero[1:], color=GOLD, lw=2.2, ls="--", label=f"{sku_lo} (CV=0.26, K=${k_lo:.2f})")
    ax1.scatter([0], [0], color=INK, s=55, zorder=6, label="Zero order (V=0)")
    ax1.scatter([1], [d_hi.loc[d_hi.quantity == 1, "net_value_vs_zero"].iloc[0]], color=RED, s=55, zorder=6)
    ax1.scatter([peak_val_row.quantity], [peak_val_row.net_value_vs_zero], color=TEAL, s=65, edgecolor="white", zorder=6)
    ax1.annotate(
        f"Fixed-cost drop\nat q=1 (-${k_hi:.1f})",
        xy=(1, -k_hi),
        xytext=(85, -35),
        fontsize=9,
        color=RED,
        weight="bold",
        arrowprops=dict(arrowstyle="->", color=RED),
    )
    ax1.annotate(
        f"Peak net value\nq={int(peak_val_row.quantity)}, +${peak_val_row.net_value_vs_zero:.2f}",
        xy=(peak_val_row.quantity, peak_val_row.net_value_vs_zero),
        xytext=(240, peak_val_row.net_value_vs_zero + 8),
        fontsize=9,
        color=TEAL,
        weight="bold",
        arrowprops=dict(arrowstyle="->", color=TEAL),
    )
    ax1.set_xlim(-10, 510)
    ax1.set_ylim(-50, 40)
    ax1.set_xlabel("Order quantity q  /  units")
    ax1.set_ylabel("Net 1-cycle value  V(q) - V(0)  /  USD")
    ax1.set_title("Total net economic value (non-convex jump at 0+)", loc="left", fontsize=11.5, weight="bold", pad=12)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=9)

    # Right panel: Marginal value per dollar vs Average activation value per dollar for FOODS_3_541
    ax2 = fig.add_axes([0.565, 0.175, 0.385, 0.56])
    ax2.grid(True, color=GRID, lw=0.8)
    ax2.axhline(0, color=INK, lw=1.0, ls=":")
    # Incremental step marginal value per dollar (for q >= 5, excluding fixed-cost jump at q=1)
    d_step = d_hi[d_hi.quantity >= 10].copy()
    d_avg = d_hi[d_hi.quantity >= 10].copy()
    ax2.plot(d_step.quantity, d_step.marginal_value_per_dollar, color=BLUE, lw=2.3, label="Incremental marginal value / $ (post-activation)")
    ax2.plot(d_avg.quantity, d_avg.average_value_per_dollar, color=PLUM, lw=2.5, ls="--", label="Average activation score [V(q)-V(0)] / (c·q)")
    ax2.scatter([best_score_row.quantity], [best_score_row.average_value_per_dollar], color=PLUM, s=70, edgecolor="white", zorder=6)
    ax2.annotate(
        f"Best activation lot\nq={int(best_score_row.quantity)}, score={best_score_row.average_value_per_dollar:.3f}",
        xy=(best_score_row.quantity, best_score_row.average_value_per_dollar),
        xytext=(240, best_score_row.average_value_per_dollar + 0.08),
        fontsize=9,
        color=PLUM,
        weight="bold",
        arrowprops=dict(arrowstyle="->", color=PLUM),
    )
    ax2.set_xlim(0, 510)
    ax2.set_ylim(-0.35, 0.35)
    ax2.set_xlabel("Order quantity q  /  units")
    ax2.set_ylabel("Economic return per procurement dollar  /  USD per USD")
    ax2.set_title(f"{sku_hi}: incremental vs. activation score", loc="left", fontsize=11.5, weight="bold", pad=12)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=8.8)

    save_fig(fig, "03_marginal_value_curve")


def fig4_strict_vs_flexible_eoq(p200_df: pd.DataFrame):
    """Figure 4: B1 Strict vs Flexible EOQ Allocation across all 12 SKUs at Period 200."""
    b1s = p200_df[p200_df.policy_label == "B1-Strict"]
    b1f = p200_df[p200_df.policy_label == "B1-Flexible"]
    s_r1 = b1s[b1s.allocation_rule == "R1"].set_index("sku_id")
    s_r2 = b1s[b1s.allocation_rule == "R2"].set_index("sku_id")
    f_r1 = b1f[b1f.allocation_rule == "R1"].set_index("sku_id")
    f_r2 = b1f[b1f.allocation_rule == "R2"].set_index("sku_id")

    rows = []
    for sku in s_r1.index:
        rows.append(
            dict(
                sku_id=sku,
                eoq_requested_qty=int(s_r1.loc[sku, "requested_quantity"]),
                eoq_requested_spend=float(s_r1.loc[sku, "requested_spending"]),
                strict_r1_qty=int(s_r1.loc[sku, "allocated_quantity"]),
                strict_r2_qty=int(s_r2.loc[sku, "allocated_quantity"]),
                flexible_r1_qty=int(f_r1.loc[sku, "allocated_quantity"]),
                flexible_r2_qty=int(f_r2.loc[sku, "allocated_quantity"]),
                exceeds_total_budget=bool(s_r1.loc[sku, "single_batch_exceeds_budget"]),
            )
        )
    df = pd.DataFrame(rows)
    save(df, F / "04_strict_vs_flexible_eoq.csv")

    fig = page(
        4,
        "B1 Strict (all-or-nothing EOQ) vs. B1 Flexible (splittable) allocation",
        "Period 200 B1 proposals (16,750 units / $20,352.29 vs. $3,470.12 budget)    /    FOODS_3_090 single batch ($3,983.79) exceeds entire budget",
        "Left: B1-Strict preserves intact EOQ lots (R1 funds 1 SKU, R2 funds 3 SKUs). Right: B1-Flexible splits lots legally (R1 funds all 12 SKUs, R2 funds 5 high-CV SKUs).",
    )
    y_pos = np.arange(len(df))

    # Left panel: B1-Strict
    ax1 = fig.add_axes([0.165, 0.155, 0.34, 0.59])
    ax1.grid(axis="x", color=GRID, lw=0.8)
    for i in range(0, len(df), 2):
        ax1.axhspan(i - 0.5, i + 0.5, color="#F3F7FA", zorder=-3)
    ax1.barh(y_pos - 0.24, df.eoq_requested_qty, height=0.22, color=SLATE, alpha=0.55, label="Full EOQ request")
    b1 = ax1.barh(y_pos, df.strict_r1_qty, height=0.24, color=BLUE, label="B1-Strict R1 (1 SKU)")
    b2 = ax1.barh(y_pos + 0.24, df.strict_r2_qty, height=0.24, color=TEAL, label="B1-Strict R2 (3 SKUs)")
    ax1.bar_label(b1, labels=[f"{v:,}" if v > 0 else "" for v in df.strict_r1_qty], padding=3, fontsize=8.3, color=BLUE)
    ax1.bar_label(b2, labels=[f"{v:,}" if v > 0 else "" for v in df.strict_r2_qty], padding=3, fontsize=8.3, color=TEAL)
    ylabels = [f"{s} *" if ex else s for s, ex in zip(df.sku_id, df.exceeds_total_budget)]
    ax1.set_yticks(y_pos, ylabels)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 4200)
    ax1.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax1.set_xlabel("Units (* single EOQ > entire budget)")
    ax1.set_title("B1-Strict (0 or full EOQ lot)", loc="left", fontsize=11.5, weight="bold", pad=12)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=8.8)

    # Right panel: B1-Flexible
    ax2 = fig.add_axes([0.57, 0.155, 0.37, 0.59])
    ax2.grid(axis="x", color=GRID, lw=0.8)
    for i in range(0, len(df), 2):
        ax2.axhspan(i - 0.5, i + 0.5, color="#F3F7FA", zorder=-3)
    fb1 = ax2.barh(y_pos - 0.18, df.flexible_r1_qty, height=0.32, color=BLUE, label="B1-Flexible R1 (12/12 split)")
    fb2 = ax2.barh(y_pos + 0.18, df.flexible_r2_qty, height=0.32, color=TEAL, label="B1-Flexible R2 (5/12 split)")
    ax2.bar_label(fb1, labels=[f"{v:,}" for v in df.flexible_r1_qty], padding=3, fontsize=8.3, color=INK)
    ax2.bar_label(fb2, labels=[f"{v:,}" if v > 0 else "0" for v in df.flexible_r2_qty], padding=3, fontsize=8.3, color=INK)
    ax2.set_yticks(y_pos, [""] * len(df))
    ax2.invert_yaxis()
    ax2.set_xlim(0, 750)
    ax2.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax2.set_xlabel("Allocated units (split legally within MOQ & pack)")
    ax2.set_title("B1-Flexible (splittable up to EOQ)", loc="left", fontsize=11.5, weight="bold", pad=12)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=8.8)

    save_fig(fig, "04_strict_vs_flexible_eoq")


def run_all():
    F.mkdir(exist_ok=True)
    case, history, initial = setup()
    ctx = context_at(case, history, initial, 200)
    summary_df = pd.read_csv(OUT / "allocation_summary.csv", float_precision="round_trip")
    p200_df = pd.read_csv(OUT / "allocation_period200.csv", float_precision="round_trip")
    fig1_requested_vs_allocated(summary_df)
    fig2_sku_level_allocation(p200_df)
    fig3_marginal_value_curve(ctx)
    fig4_strict_vs_flexible_eoq(p200_df)
    print("Generated 4 figures (PNG + SVG) and underlying CSVs in phase3b/figures/")


if __name__ == "__main__":
    run_all()
