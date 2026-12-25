"""Task 6: Generate 3 static research figures (PNG + SVG) and underlying CSVs for Phase 4."""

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
from src.simulation.state import LOST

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
        "svg.hashsalt": "ieor-phase-4",
        "axes.labelpad": 7,
    }
)


def page(no: int, title: str, sub: str, note: str):
    fig = plt.figure(figsize=(14.0, 8.4), facecolor="white")
    fig.text(
        0.052,
        0.946,
        f"DETERMINISTIC & ROBUST MILP     /     PHASE 4                                      FIG.  {no:02d}",
        color=TEAL,
        fontsize=10,
        weight="bold",
    )
    fig.text(0.052, 0.882, title, fontsize=20.5, weight="bold")
    fig.text(0.052, 0.840, sub, fontsize=10.8, color=MUTE, parse_math=False)
    fig.add_artist(Line2D([0.052, 0.955], [0.070, 0.070], color=GRID, lw=1))
    fig.text(0.052, 0.034, note, color=MUTE, fontsize=9.3, parse_math=False)
    return fig


def save_fig(fig, stem: str) -> None:
    fig.savefig(F / f"{stem}.png", dpi=180)
    fig.savefig(F / f"{stem}.svg", metadata={"Date": None})
    plt.close(fig)


def fig1_rolling_comparison(p4_roll: pd.DataFrame) -> None:
    """Figure 1: 8-week rolling Economic Profit, Fixed Order Cost, and Fill Rate (Phase 3B vs Phase 4)."""
    p3b = pd.read_csv(ROOT / "phase3b/rolling_integration.csv", float_precision="round_trip")
    p3b_ls = p3b[(p3b.fulfillment_mode == LOST) & (p3b.allocation_mode == "budget_only")].copy()

    # Select distinct representative Phase 3B baselines (avoid duplicate B0/B3 R1=R2 rows)
    p3b_picks = [
        ("B0", "R1", "B0 (R1/R2)"),
        ("B3", "R1", "B3 (R1/R2)"),
        ("B1-Strict", "R1", "B1-Strict + R1"),
        ("B1-Flexible", "R1", "B1-Flex + R1"),
        ("B2", "R1", "B2 + R1"),
        ("B2", "R2", "B2 / B1-Flex + R2"),
    ]
    rows = []
    for plbl, rule, disp in p3b_picks:
        r = p3b_ls[(p3b_ls.policy_label == plbl) & (p3b_ls.allocation_rule == rule)].iloc[0]
        rows.append(
            dict(
                group="Phase 3B (Classical)",
                display_label=disp,
                economic_profit=float(r.terminal_adjusted_economic_profit),
                fixed_order_cost=float(r.fixed_order_cost),
                holding_cost=float(r.holding_cost),
                fill_rate_pct=100.0 * float(r.micro_immediate_fill_rate),
                lost_sales_qty=int(r.lost_sales_quantity),
            )
        )

    p4_ls = p4_roll[p4_roll.fulfillment_mode == LOST].set_index("policy_label")
    p4_picks = [
        ("B4", "B4 Det. MILP (G=0)"),
        ("B5_G1.0", "B5 Robust (G=1.0)"),
        ("B5_G2.0", "B5 Robust (G=2.0)"),
        ("B5_G3.0", "B5 Robust (G=3.0)"),
        ("B5_G7.0", "B5 Robust (G=7.0)"),
    ]
    for key, disp in p4_picks:
        r = p4_ls.loc[key]
        rows.append(
            dict(
                group="Phase 4 (B4/B5 MILP)",
                display_label=disp,
                economic_profit=float(r.terminal_adjusted_economic_profit),
                fixed_order_cost=float(r.fixed_order_cost),
                holding_cost=float(r.holding_cost),
                fill_rate_pct=100.0 * float(r.micro_immediate_fill_rate),
                lost_sales_qty=int(r.lost_sales_quantity),
            )
        )

    df = pd.DataFrame(rows)
    save(df, F / "01_rolling_profit_fixed_fill_comparison.csv")

    fig = page(
        1,
        "8-week rolling validation: Phase 3B classical policies vs. Phase 4 MILP",
        "CA_1 (12 SKUs, Periods 200-207, Lost Sales mode)    /    Same Phase 2 Engine, identical [t-24, t-1] history & $3,470.12 budget",
        "Multi-period MILP consolidation cuts fixed ordering costs by 45-67% vs. myopic policies. Moderate robust protection (B5 G=1.0) raises profit by +$427 over best Phase 3B.",
    )

    y_pos = np.arange(len(df))
    colors = [
        SLATE if g.startswith("Phase 3B") else (BLUE if "B4" in lbl else TEAL)
        for g, lbl in zip(df.group, df.display_label)
    ]

    # Panel 1: Economic Profit
    ax1 = fig.add_axes([0.165, 0.135, 0.255, 0.595])
    ax1.grid(axis="x", color=GRID, lw=0.8)
    for i in range(0, len(df), 2):
        ax1.axhspan(i - 0.5, i + 0.5, color="#F3F7FA", zorder=-3)
    ax1.axhline(5.5, color=INK, lw=0.9, ls=":")
    b1 = ax1.barh(y_pos, df.economic_profit, height=0.62, color=colors)
    ax1.bar_label(b1, labels=[f"${v:,.0f}" for v in df.economic_profit], padding=4, fontsize=8.3, color=INK)
    ax1.set_yticks(y_pos, df.display_label)
    ax1.invert_yaxis()
    ax1.set_xlim(3800, 6150)
    ax1.xaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    ax1.set_xlabel("Economic profit  /  USD")
    ax1.set_title("8-week economic profit", loc="left", fontsize=11.0, weight="bold", pad=12)

    # Panel 2: Fixed Order Cost
    ax2 = fig.add_axes([0.455, 0.135, 0.235, 0.595])
    ax2.grid(axis="x", color=GRID, lw=0.8)
    for i in range(0, len(df), 2):
        ax2.axhspan(i - 0.5, i + 0.5, color="#F3F7FA", zorder=-3)
    ax2.axhline(5.5, color=INK, lw=0.9, ls=":")
    b2 = ax2.barh(y_pos, df.fixed_order_cost, height=0.62, color=colors)
    ax2.bar_label(b2, labels=[f"${v:,.0f}" for v in df.fixed_order_cost], padding=4, fontsize=8.3, color=INK)
    ax2.set_yticks(y_pos, [""] * len(df))
    ax2.invert_yaxis()
    ax2.set_xlim(0, 2750)
    ax2.xaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    ax2.set_xlabel("Total fixed ordering cost  /  USD")
    ax2.set_title("Fixed ordering cost (consolidation)", loc="left", fontsize=11.0, weight="bold", pad=12)

    # Panel 3: Micro Immediate Fill Rate
    ax3 = fig.add_axes([0.725, 0.135, 0.225, 0.595])
    ax3.grid(axis="x", color=GRID, lw=0.8)
    for i in range(0, len(df), 2):
        ax3.axhspan(i - 0.5, i + 0.5, color="#F3F7FA", zorder=-3)
    ax3.axhline(5.5, color=INK, lw=0.9, ls=":")
    b3 = ax3.barh(y_pos, df.fill_rate_pct, height=0.62, color=colors)
    ax3.bar_label(b3, labels=[f"{v:.2f}%" for v in df.fill_rate_pct], padding=4, fontsize=8.3, color=INK)
    ax3.set_yticks(y_pos, [""] * len(df))
    ax3.invert_yaxis()
    ax3.set_xlim(75, 105.5)
    ax3.set_xticks([75, 80, 85, 90, 95, 100])
    ax3.xaxis.set_major_formatter(StrMethodFormatter("{x:.0f}%"))
    ax3.set_xlabel("Micro immediate fill rate  /  %")
    ax3.set_title("Immediate fill rate", loc="left", fontsize=11.0, weight="bold", pad=12)

    legend_handles = [
        Line2D([0], [0], color=SLATE, lw=8, label="Phase 3B Classical (B0-B3 + R1/R2)"),
        Line2D([0], [0], color=BLUE, lw=8, label="Phase 4 B4 Deterministic MILP"),
        Line2D([0], [0], color=TEAL, lw=8, label="Phase 4 B5 Robust MILP"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper right",
        bbox_to_anchor=(0.955, 0.822),
        ncol=3,
        frameon=False,
        fontsize=9.2,
    )

    save_fig(fig, "01_rolling_profit_fixed_fill_comparison")


def fig2_gamma_sensitivity(p200_df: pd.DataFrame, p4_roll: pd.DataFrame) -> None:
    """Figure 2: Gamma sensitivity curves for Period 200 spending/fixed cost and 8-week profit/fill."""
    p200_milp = p200_df[(p200_df.source == "phase4_milp") & (p200_df.policy_label != "B5_G0.0")].copy()
    p4_ls = p4_roll[p4_roll.fulfillment_mode == LOST].copy()

    merged = p4_ls.merge(
        p200_milp[
            [
                "policy_label",
                "procurement_spending",
                "fixed_order_cost",
                "active_order_skus",
                "internal_objective",
            ]
        ].rename(
            columns={
                "procurement_spending": "p200_spending",
                "fixed_order_cost": "p200_fixed_cost",
                "active_order_skus": "p200_active_skus",
                "internal_objective": "p200_internal_obj",
            }
        ),
        on="policy_label",
        validate="1:1",
    ).sort_values("gamma")

    out_df = merged[
        [
            "policy_label",
            "gamma",
            "p200_spending",
            "p200_fixed_cost",
            "p200_active_skus",
            "p200_internal_obj",
            "terminal_adjusted_economic_profit",
            "micro_immediate_fill_rate",
            "fixed_order_cost",
            "holding_cost",
            "lost_sales_quantity",
            "total_deferred_quantity",
        ]
    ].reset_index(drop=True)
    save(out_df, F / "02_gamma_sensitivity_tradeoff.csv")

    fig = page(
        2,
        "Bertsimas-Sim robustness budget (Gamma) sensitivity and conservatism curve",
        "Per-SKU temporal budget Gamma in [0, 7] (H=8, L=1)    /    Left: Period 200 decision structure    /    Right: 8-week rolling out-of-sample tradeoff",
        "Moderate protection (Gamma = 1.0-2.0) lifts both profit (+$175 vs. B4) and fill rate (96.0% -> 99.25%). Excessive Gamma >= 5.0 over-buffers volatile SKUs and hurts profit.",
    )

    g = out_df.gamma.to_numpy()

    # Left panel: Period 200 procurement spending (bar) + internal robust obj & fixed cost
    ax1 = fig.add_axes([0.072, 0.165, 0.375, 0.56])
    ax1.grid(True, color=GRID, lw=0.8)
    l1 = ax1.plot(
        g,
        out_df.p200_internal_obj,
        color=BLUE,
        lw=2.5,
        marker="o",
        ms=6.5,
        markeredgecolor="white",
        label="Period 200 internal robust loss ($)",
    )
    ax1.set_xlabel("Per-SKU uncertainty budget  Gamma  /  periods")
    ax1.set_ylabel("Internal 8-wk worst-case loss  /  USD", color=BLUE)
    ax1.tick_params(axis="y", colors=BLUE)
    ax1.set_xticks(g)
    ax1.set_xlim(-0.35, 7.35)
    ax1.set_ylim(700, 2050)
    ax1.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))

    ax1r = ax1.twinx()
    ax1r.spines["top"].set_visible(False)
    ax1r.spines["left"].set_visible(False)
    ax1r.spines["right"].set_visible(True)
    ax1r.spines["right"].set_color(GRID)
    l2 = ax1r.plot(
        g,
        out_df.p200_fixed_cost,
        color=GOLD,
        lw=2.3,
        ls="--",
        marker="s",
        ms=6.0,
        markeredgecolor="white",
        label="Period 200 fixed order cost ($)",
    )
    ax1r.set_ylabel("Period 200 fixed order cost  /  USD", color=GOLD)
    ax1r.tick_params(axis="y", colors=GOLD)
    ax1r.set_ylim(60, 260)
    ax1r.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    for xi, yi, skus in zip(g, out_df.p200_fixed_cost, out_df.p200_active_skus):
        if xi in (0.0, 1.0, 3.0, 7.0):
            dx, dy = (14, 10) if xi == 3.0 else (0, -16)
            ax1r.annotate(
                f"{int(skus)} SKUs",
                xy=(xi, yi),
                xytext=(dx, dy),
                textcoords="offset points",
                ha="center",
                fontsize=8.1,
                color=GOLD,
                weight="bold",
            )
    ax1.set_title("Period 200: monotonic robust loss & lot concentration", loc="left", fontsize=11.0, weight="bold", pad=12)
    lines1 = l1 + l2
    ax1.legend(lines1, [ln.get_label() for ln in lines1], loc="upper left", frameon=True, facecolor="white", edgecolor=GRID, fontsize=8.4)
    ax1.text(
        0.97,
        0.04,
        "Period 200 spend stays at $3,468.9-$3,470.0\n(99.96-100.00% of budget) across all Gamma",
        transform=ax1.transAxes,
        ha="right",
        fontsize=8.1,
        color=MUTE,
        parse_math=False,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F6F9FB", edgecolor=GRID),
    )

    # Right panel: 8-week rolling Economic Profit vs Fill Rate (inverted-U conservatism curve)
    ax2 = fig.add_axes([0.555, 0.165, 0.375, 0.56])
    ax2.grid(True, color=GRID, lw=0.8)
    ax2.axvspan(0.8, 2.2, color="#E6F4F1", alpha=0.65, zorder=0, label="Sweet-spot zone (G=1-2)")
    ax2.plot(
        g,
        out_df.terminal_adjusted_economic_profit,
        color=TEAL,
        lw=2.6,
        marker="o",
        ms=7.0,
        markeredgecolor="white",
        label="8-wk economic profit (USD)",
        zorder=5,
    )
    ax2.axhline(5137.67, color=SLATE, ls=":", lw=1.6, label="Best Phase 3B (B1-Flex+R1: $5,138)")
    ax2.set_xlabel("Per-SKU uncertainty budget  Gamma  /  periods")
    ax2.set_ylabel("8-week economic profit  /  USD", color=TEAL)
    ax2.tick_params(axis="y", colors=TEAL)
    ax2.set_xticks(g)
    ax2.set_xlim(-0.35, 7.35)
    ax2.set_ylim(5050, 5680)
    ax2.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))

    peak_p = out_df.loc[out_df.terminal_adjusted_economic_profit.idxmax()]
    ax2.annotate(
        f"Peak profit\nG={peak_p.gamma:.1f}: ${peak_p.terminal_adjusted_economic_profit:,.0f}",
        xy=(peak_p.gamma, peak_p.terminal_adjusted_economic_profit),
        xytext=(peak_p.gamma + 1.15, peak_p.terminal_adjusted_economic_profit + 45),
        fontsize=8.4,
        weight="bold",
        color=TEAL,
        arrowprops=dict(arrowstyle="->", color=TEAL),
    )

    ax2r = ax2.twinx()
    ax2r.spines["top"].set_visible(False)
    ax2r.spines["left"].set_visible(False)
    ax2r.spines["right"].set_visible(True)
    ax2r.spines["right"].set_color(GRID)
    ax2r.plot(
        g,
        100.0 * out_df.micro_immediate_fill_rate,
        color=PLUM,
        lw=2.3,
        ls="--",
        marker="D",
        ms=5.8,
        markeredgecolor="white",
        label="8-wk immediate fill rate (%)",
        zorder=4,
    )
    ax2r.set_ylabel("Micro immediate fill rate  /  %", color=PLUM)
    ax2r.tick_params(axis="y", colors=PLUM)
    ax2r.set_ylim(93.5, 100.5)
    ax2r.yaxis.set_major_formatter(StrMethodFormatter("{x:.1f}%"))

    ax2.set_title("8-week rolling: profit vs. fill-rate tradeoff", loc="left", fontsize=11.0, weight="bold", pad=12)
    h1, lb1 = ax2.get_legend_handles_labels()
    h2, lb2 = ax2r.get_legend_handles_labels()
    ax2.legend(h1 + h2, lb1 + lb2, loc="lower left", frameon=True, facecolor="white", edgecolor=GRID, fontsize=8.0)

    save_fig(fig, "02_gamma_sensitivity_tradeoff")


def fig3_runtime_and_scale(p4_roll: pd.DataFrame, steps_df: pd.DataFrame) -> None:
    """Figure 3: B4 vs B5 single-step Gurobi runtime distribution and model scale diagnostics."""
    rt_rows = []
    for (mode, lbl), grp in steps_df.groupby(["fulfillment_mode", "policy_label"], sort=False):
        rt_rows.append(
            dict(
                display_label=f"{lbl} ({'LS' if mode == LOST else 'BO'})",
                policy_label=lbl,
                fulfillment_mode=mode,
                gamma=float(grp.gamma.iloc[0]),
                mean_ms=1000.0 * float(grp.solve_time_seconds.mean()),
                median_ms=1000.0 * float(grp.solve_time_seconds.median()),
                min_ms=1000.0 * float(grp.solve_time_seconds.min()),
                max_ms=1000.0 * float(grp.solve_time_seconds.max()),
                max_gap_pct=100.0 * float(grp.mip_gap.max()),
                all_optimal=bool((grp.solver_status == "OPTIMAL").all()),
                num_vars=int(grp.num_vars.iloc[0]),
                num_bin_vars=int(grp.num_bin_vars.iloc[0]),
                num_constrs=int(grp.num_constrs.iloc[0]),
            )
        )
    rt_df = pd.DataFrame(rt_rows)
    save(rt_df, F / "03_milp_runtime_and_scale.csv")

    scale_df = pd.DataFrame(
        [
            dict(
                model="B4 Det. MILP\n(LS / BO)",
                binary_vars=96,
                other_vars=392 - 96,
                total_vars=392,
                constrs=287,
            ),
            dict(
                model="B5 Robust MILP\n(Lost Sales)",
                binary_vars=96,
                other_vars=932 - 96,
                total_vars=932,
                constrs=827,
            ),
            dict(
                model="B5 Robust MILP\n(Backorder)",
                binary_vars=96,
                other_vars=1016 - 96,
                total_vars=1016,
                constrs=911,
            ),
        ]
    )
    save(scale_df, F / "03_model_scale_summary.csv")

    fig = page(
        3,
        "Gurobi single-step solve time and MILP model scale diagnostics",
        "88 rolling MILP solves (12 SKUs, H=8, MIPGap=1%, Threads=4, TimeLimit=20s)    /    88 / 88 proven OPTIMAL",
        "Strong-duality robustification adds only continuous variables (p, pi) and linear constraints while keeping binary count fixed at 96; mean B4=0.66s, B5=1.7-3.7s.",
    )

    # Left panel: Solve time per rolling step (mean bars + min/max range + weekly dots)
    ax1 = fig.add_axes([0.155, 0.145, 0.425, 0.61])
    ax1.grid(axis="x", color=GRID, lw=0.8)
    y_pos = np.arange(len(rt_df))
    for i in range(0, len(rt_df), 2):
        ax1.axhspan(i - 0.5, i + 0.5, color="#F3F7FA", zorder=-3)
    bar_colors = [
        BLUE if r.policy_label == "B4" else (TEAL if r.fulfillment_mode == LOST else PLUM)
        for r in rt_df.itertuples()
    ]
    ax1.barh(y_pos, rt_df.mean_ms / 1000.0, height=0.58, color=bar_colors, alpha=0.82, zorder=3)
    ax1.hlines(y_pos, rt_df.min_ms / 1000.0, rt_df.max_ms / 1000.0, color=INK, lw=1.6, zorder=4)
    ax1.scatter(rt_df.max_ms / 1000.0, y_pos, color=INK, s=22, zorder=5)

    for idx, r in enumerate(rt_df.itertuples()):
        max_s = r.max_ms / 1000.0
        if max_s > 13.0:
            ax1.text(
                max_s - 0.15,
                idx - 0.36,
                f"avg {r.mean_ms/1000.0:.2f}s (max {max_s:.2f}s)",
                va="bottom",
                ha="right",
                fontsize=8.0,
                color=INK,
            )
        else:
            ax1.text(
                max_s + 0.25,
                idx,
                f"avg {r.mean_ms/1000.0:.2f}s (max {max_s:.2f}s)",
                va="center",
                fontsize=8.0,
                color=INK,
            )

    ax1.set_yticks(y_pos, rt_df.display_label)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 21.8)
    ax1.axvline(20.0, color=RED, ls="--", lw=1.3, label="Time limit (20s)")
    ax1.set_xlabel("Single-step solve time  /  seconds (bar = mean, whisker = min-max)")
    ax1.set_title("Single-step Gurobi solve time (88/88 OPTIMAL)", loc="left", fontsize=11.0, weight="bold", pad=12)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=8.5)

    # Right panel: Model scale (Vars stacked into Binary + Continuous/Int vs Constraints)
    ax2 = fig.add_axes([0.655, 0.175, 0.295, 0.55])
    ax2.grid(axis="y", color=GRID, lw=0.8)
    x = np.arange(len(scale_df))
    w = 0.34
    ax2.bar(x - w / 2, scale_df.binary_vars, width=w, color=RED, label="Binary vars (y)")
    b_top = ax2.bar(
        x - w / 2,
        scale_df.other_vars,
        bottom=scale_df.binary_vars,
        width=w,
        color=BLUE,
        label="Int/Cont & Dual vars",
    )
    b_con = ax2.bar(x + w / 2, scale_df.constrs, width=w, color=TEAL, label="Linear constraints")

    ax2.bar_label(b_top, labels=[f"{v:,}" for v in scale_df.total_vars], padding=4, fontsize=8.5, weight="bold", color=INK)
    ax2.bar_label(b_con, labels=[f"{v:,}" for v in scale_df.constrs], padding=4, fontsize=8.5, weight="bold", color=INK)

    ax2.set_xticks(x, scale_df.model)
    ax2.set_ylim(0, 1220)
    ax2.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax2.set_ylabel("Count per rolling MILP step")
    ax2.set_title("Model scale (12 SKUs, H=8 weeks)", loc="left", fontsize=11.0, weight="bold", pad=12)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=GRID, fontsize=8.4)

    save_fig(fig, "03_milp_runtime_and_scale")


def run_all() -> None:
    F.mkdir(exist_ok=True)
    p200_df = pd.read_csv(OUT / "period200_milp_comparison.csv", float_precision="round_trip")
    p4_roll = pd.read_csv(OUT / "rolling_integration.csv", float_precision="round_trip")
    steps_df = pd.read_csv(OUT / "rolling_weekly_diagnostics.csv", float_precision="round_trip")

    fig1_rolling_comparison(p4_roll)
    fig2_gamma_sensitivity(p200_df, p4_roll)
    fig3_runtime_and_scale(p4_roll, steps_df)
    print("Generated 3 figures (PNG + SVG) and underlying CSVs in phase4/figures/")


if __name__ == "__main__":
    run_all()
