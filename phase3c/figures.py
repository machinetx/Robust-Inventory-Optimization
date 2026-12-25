"""Task 5 Figures: Generate 2 static research figures (PNG + SVG) and underlying CSVs."""

from __future__ import annotations

import json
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
SLATE = "#A5B5C0"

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
        "svg.hashsalt": "ieor-phase-3c",
        "axes.labelpad": 7,
    }
)


def page(no: int, title: str, sub: str, note: str):
    fig = plt.figure(figsize=(13.8, 8.3), facecolor="white")
    fig.text(
        0.055,
        0.945,
        f"WAGNER-WHITIN VERIFICATION ORACLE     /     PHASE 3C                                 FIG.  {no:02d}",
        color=TEAL,
        fontsize=10,
        weight="bold",
    )
    fig.text(0.055, 0.880, title, fontsize=21, weight="bold")
    fig.text(0.055, 0.838, sub, fontsize=11.0, color=MUTE, parse_math=False)
    fig.add_artist(Line2D([0.055, 0.955], [0.072, 0.072], color=GRID, lw=1))
    fig.text(0.055, 0.036, note, color=MUTE, fontsize=9.4)
    return fig


def save_fig(fig, stem: str) -> None:
    fig.savefig(F / f"{stem}.png", dpi=180)
    fig.savefig(F / f"{stem}.svg", metadata={"Date": None})
    plt.close(fig)


def fig1_sawtooth_trajectories(bench_df: pd.DataFrame) -> None:
    """Figure 1: Representative SKU WW optimal replenishment timing & sawtooth inventory trajectory."""
    skus = ["FOODS_3_587", "FOODS_3_318"]
    bmap = bench_df.set_index("sku_id")

    csv_rows = []
    for sku in skus:
        row = bmap.loc[sku]
        periods = list(range(int(row.period_start), int(row.period_end) + 1))
        demands = json.loads(row.demand_series)
        orders = json.loads(row.order_plan)
        invs = json.loads(row.inventory_trajectory)
        for p, d, q, inv in zip(periods, demands, orders, invs):
            csv_rows.append(
                dict(
                    sku_id=sku,
                    period_id=p,
                    demand=float(d),
                    order_qty=float(q),
                    end_inventory=float(inv),
                    is_regeneration=bool(q > 0),
                    fixed_cost_unit=float(row.fixed_order_cost_unit),
                    holding_cost_unit=float(row.holding_cost_unit),
                    total_fixed_cost=float(row.total_fixed_cost),
                    total_holding_cost=float(row.total_holding_cost),
                )
            )
    traj_df = pd.DataFrame(csv_rows)
    save(traj_df, F / "01_ww_sawtooth_trajectories.csv")

    fig = page(
        1,
        "Wagner-Whitin optimal replenishment timing and sawtooth inventory",
        "CA_1 Validation slice (Periods 200-223, L=0, I_0=I_T=0)    /    Offline Phase 4 MILP benchmark (not an online policy)",
        "Zero-Inventory Ordering (ZIO): every replenishment arrives strictly when prior end-of-period inventory hits zero; idle zero-demand weeks trigger zero fixed costs.",
    )

    specs = [
        (
            "FOODS_3_587",
            [0.068, 0.165, 0.405, 0.545],
            "Steady demand: FOODS_3_587 (4 orders, 0 zero-demand weeks)",
            1680,
        ),
        (
            "FOODS_3_318",
            [0.545, 0.165, 0.405, 0.545],
            "Intermittent demand: FOODS_3_318 (2 orders, 11 zero-demand weeks)",
            1150,
        ),
    ]

    for sku, rect, panel_title, y_max in specs:
        sub = traj_df[traj_df.sku_id == sku].copy()
        row = bmap.loc[sku]
        ax = fig.add_axes(rect)
        ax.grid(axis="y", color=GRID, lw=0.8)

        periods = sub.period_id.to_numpy()
        demands = sub.demand.to_numpy()
        orders = sub.order_qty.to_numpy()
        invs = sub.end_inventory.to_numpy()

        # Weekly demand bars
        ax.bar(periods, demands, width=0.62, color=SLATE, alpha=0.55, label="Weekly demand d_t", zorder=2)

        # End-of-period sawtooth inventory trajectory
        ax.fill_between(periods, 0, invs, color=BLUE, alpha=0.12, zorder=3)
        ax.plot(periods, invs, color=BLUE, lw=2.3, marker="o", ms=4.0, label="End inventory I_t*", zorder=4)

        # Order trigger spikes (vertical stems + diamond markers)
        reg_mask = orders > 0
        reg_p = periods[reg_mask]
        reg_q = orders[reg_mask]
        ax.vlines(reg_p, 0, reg_q, color=TEAL, lw=2.2, ls="-", zorder=5)
        ax.scatter(reg_p, reg_q, color=TEAL, s=68, marker="D", edgecolor="white", lw=0.8, label="Optimal order q_t*", zorder=6)

        for p, q in zip(reg_p, reg_q):
            x_off = 14 if p == periods[0] else 0
            ax.annotate(
                f"q={int(q):,}\n(t={int(p)})",
                xy=(p, q),
                xytext=(x_off, 8),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.3,
                weight="bold",
                color=TEAL,
            )

        # Mark zero-inventory touchpoints immediately preceding orders
        zio_p = [p - 1 for p in reg_p if p - 1 >= periods[0]]
        if zio_p:
            ax.scatter(zio_p, [0.0] * len(zio_p), color=RED, s=36, zorder=7, label="ZIO touch (I_{t-1}=0)")

        # Fixed vs Holding tradeoff callout box
        k_tot = float(row.total_fixed_cost)
        h_tot = float(row.total_holding_cost)
        non_p = float(row.optimal_cost_excl_purchase)
        box_txt = (
            f"K = ${row.fixed_order_cost_unit:.2f}  |  h = ${row.holding_cost_unit:.4f}/wk\n"
            f"Fixed = ${k_tot:.2f} ({100*k_tot/non_p:.1f}%)\n"
            f"Holding = ${h_tot:.2f} ({100*h_tot/non_p:.1f}%)\n"
            f"J* (excl. c) = ${non_p:.2f}"
        )
        ax.text(
            0.98,
            0.96,
            box_txt,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8.5,
            color=INK,
            parse_math=False,
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#F6F9FB", edgecolor=GRID, lw=1.0),
        )

        ax.set_xlim(periods[0] - 0.8, periods[-1] + 0.8)
        ax.set_ylim(0, y_max)
        ax.set_xticks(periods[::2])
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.set_xlabel("Validation period t  /  week")
        ax.set_ylabel("Units")
        ax.set_title(panel_title, loc="left", fontsize=11.2, weight="bold", pad=36)
        ax.legend(
            loc="lower left",
            bbox_to_anchor=(-0.01, 1.005),
            ncol=2,
            frameon=False,
            fontsize=8.4,
        )

    save_fig(fig, "01_ww_sawtooth_trajectories")


def fig2_complexity_and_cost_breakdown(scale_df: pd.DataFrame, bench_df: pd.DataFrame) -> None:
    """Figure 2: WW O(T^2) runtime scaling (T=12..104) & 12-SKU cost structure breakdown."""
    # Fit quadratic model t(T) = a*T^2 + b*T + c to verify O(T^2) complexity
    t_vals = scale_df.horizon.to_numpy(dtype=float)
    y_mean = scale_df.mean_ms.to_numpy(dtype=float)
    coeffs = np.polyfit(t_vals, y_mean, 2)
    y_fit = np.polyval(coeffs, t_vals)
    ss_res = float(np.sum((y_mean - y_fit) ** 2))
    ss_tot = float(np.sum((y_mean - np.mean(y_mean)) ** 2))
    r2 = 1.0 - ss_res / ss_tot

    scale_out = scale_df.copy()
    scale_out["quadratic_fit_ms"] = y_fit
    scale_out["quadratic_r2"] = r2
    save(scale_out, F / "02_complexity_scaling.csv")

    cost_out = bench_df[
        [
            "sku_id",
            "total_demand",
            "order_count",
            "total_purchase_cost",
            "total_fixed_cost",
            "total_holding_cost",
            "optimal_cost_excl_purchase",
            "optimal_total_cost",
            "fixed_share_of_non_purchase",
            "holding_share_of_non_purchase",
            "solve_time_ms_median",
        ]
    ].sort_values("optimal_cost_excl_purchase", ascending=False).reset_index(drop=True)
    save(cost_out, F / "02_m5_sku_cost_breakdown.csv")

    fig = page(
        2,
        "Runtime O(T^2) complexity scaling and 12-SKU cost structure",
        "Left: Pure-Python DP runtime across T = 12 to 104 weeks (40 runs/horizon)    /    Right: CA_1 12-SKU fixed vs. holding cost split (Periods 200-223)",
        "Right panel omits constant variable purchase cost ($59,428.89 total across 12 SKUs) to highlight the operational K vs. h balance ($982.18 fixed vs. $869.50 holding).",
    )

    # Left panel: O(T^2) runtime scaling
    ax1 = fig.add_axes([0.072, 0.165, 0.375, 0.56])
    ax1.grid(True, color=GRID, lw=0.8)
    t_dense = np.linspace(12, 104, 200)
    y_dense = np.polyval(coeffs, t_dense)

    ax1.fill_between(
        t_vals,
        scale_df.min_ms,
        scale_df.p95_ms,
        color=BLUE,
        alpha=0.14,
        label="Min to P95 range (40 runs)",
    )
    ax1.plot(
        t_dense,
        y_dense,
        color=GOLD,
        lw=2.0,
        ls="--",
        label=f"Quadratic fit (R^2 = {r2:.5f})",
    )
    ax1.plot(
        t_vals,
        y_mean,
        color=BLUE,
        lw=2.5,
        marker="o",
        ms=6.5,
        markeredgecolor="white",
        label="Measured mean solve time",
    )

    for row in scale_df.itertuples():
        if row.horizon in (12, 24, 52, 104):
            if row.horizon == 104:
                dx, dy, ha = -6, 10, "right"
            elif row.horizon == 52:
                dx, dy, ha = -8, 12, "right"
            else:
                dx, dy, ha = 0, 10, "center"
            ax1.annotate(
                f"T={row.horizon}\n{row.mean_ms:.2f} ms",
                xy=(row.horizon, row.mean_ms),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                va="bottom",
                fontsize=8.5,
                weight="bold",
                color=INK,
            )

    ax1.set_xlim(6, 112)
    ax1.set_ylim(0, 4.7)
    ax1.set_xticks([12, 24, 36, 52, 78, 104])
    ax1.set_xlabel("Planning horizon T  /  weeks")
    ax1.set_ylabel("Solve time per SKU  /  milliseconds")
    ax1.set_title("Empirical O(T^2) runtime scaling (T = 12..104)", loc="left", fontsize=11.3, weight="bold", pad=12)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=GRID, fontsize=8.8)

    # Right panel: 12-SKU Fixed vs Holding cost stacked bars
    ax2 = fig.add_axes([0.565, 0.165, 0.385, 0.56])
    ax2.grid(axis="x", color=GRID, lw=0.8)
    y_pos = np.arange(len(cost_out))
    for i in range(0, len(cost_out), 2):
        ax2.axhspan(i - 0.5, i + 0.5, color="#F3F7FA", zorder=-3)

    ax2.barh(y_pos, cost_out.total_fixed_cost, height=0.62, color=TEAL, label="Fixed ordering cost (sum K)")
    b_hold = ax2.barh(
        y_pos,
        cost_out.total_holding_cost,
        left=cost_out.total_fixed_cost,
        height=0.62,
        color=PLUM,
        label="Holding cost (sum h·I_t)",
    )
    labels = [
        f"${tot:.1f}  (m={int(m)}, {100*fs:.0f}%K)"
        for tot, m, fs in zip(
            cost_out.optimal_cost_excl_purchase,
            cost_out.order_count,
            cost_out.fixed_share_of_non_purchase,
        )
    ]
    ax2.bar_label(b_hold, labels=labels, padding=5, fontsize=8.2, color=INK)
    ax2.set_yticks(y_pos, cost_out.sku_id)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 445)
    ax2.xaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    ax2.set_xlabel("Optimal non-purchase operational cost (K + h)  /  USD")
    ax2.set_title("12-SKU optimal K vs. h breakdown (24-wk validation slice)", loc="left", fontsize=11.3, weight="bold", pad=12)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=8.8)

    save_fig(fig, "02_complexity_and_cost_breakdown")


def run_all() -> None:
    F.mkdir(exist_ok=True)
    bench_df = pd.read_csv(OUT / "m5_simplified_oracle_benchmarks.csv", float_precision="round_trip")
    scale_df = pd.read_csv(OUT / "complexity_benchmark.csv", float_precision="round_trip")
    fig1_sawtooth_trajectories(bench_df)
    fig2_complexity_and_cost_breakdown(scale_df, bench_df)
    print("Generated 2 figures (PNG + SVG) and underlying CSVs in phase3c/figures/")


if __name__ == "__main__":
    run_all()
