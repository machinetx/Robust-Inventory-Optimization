"""Task 6: Generate 4 static high-resolution research figures (PNG + SVG + CSV) for Phase 5."""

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
        "font.size": 10,
        "svg.hashsalt": "ieor-phase-5",
        "axes.labelpad": 7,
    }
)


def page(no: int, title: str, sub: str, note: str):
    fig = plt.figure(figsize=(14.4, 8.6), facecolor="white")
    fig.text(
        0.052,
        0.946,
        f"ROBUST OPTIMIZATION THEORY & 26-WEEK VALIDATION     /     PHASE 5                                FIG.  {no:02d}",
        color=TEAL,
        fontsize=10,
        weight="bold",
    )
    fig.text(0.052, 0.882, title, fontsize=20.0, weight="bold")
    fig.text(0.052, 0.840, sub, fontsize=10.6, color=MUTE, parse_math=False)
    fig.add_artist(Line2D([0.052, 0.955], [0.068, 0.068], color=GRID, lw=1))
    fig.text(0.052, 0.032, note, color=MUTE, fontsize=9.2, parse_math=False)
    return fig


def save_fig(fig, stem: str) -> None:
    fig.savefig(F / f"{stem}.png", dpi=180)
    fig.savefig(F / f"{stem}.svg", metadata={"Date": None})
    plt.close(fig)


def fig1_validation_panorama(summary_df: pd.DataFrame) -> None:
    """Figure 1: 26-week Validation full-policy panorama (B0-B3 vs B4 vs B5 vs B6)."""
    ls = summary_df[summary_df.fulfillment_mode == LOST].set_index("policy_label")
    picks = [
        ("B0+R1", "B0 (R1/R2)", "Classical"),
        ("B3+R1", "B3 (R1/R2)", "Classical"),
        ("B1-Strict+R1", "B1-Strict + R1", "Classical"),
        ("B2+R2", "B2 / B1-Flex + R2", "Classical"),
        ("B2+R1", "B2 + R1", "Classical"),
        ("B1-Flexible+R1", "B1-Flex + R1 (Best Cls)", "Classical"),
        ("B4", "B4 Det. MILP (G=0)", "DetMILP"),
        ("B5_G1.0_K1.0", "B5 Robust (G=1.0, k=1.0)", "RobMILP"),
        ("B5_G1.5_K0.5", "B5 Robust (G=1.5, k=0.5)", "RobMILP"),
        ("B5_G7.0_K0.5", "B5 Robust (G=7.0, k=0.5)*", "RobMILP"),
        ("B5_G7.0_K1.0", "B5 Robust (G=7.0, k=1.0)", "RobMILP"),
        ("B6_Oracle", "B6 Perfect Info (Bound)", "Oracle"),
    ]
    rows = []
    for key, disp, grp in picks:
        r = ls.loc[key]
        rows.append(
            dict(
                policy_label=key,
                display_label=disp,
                group=grp,
                economic_profit=float(r.terminal_adjusted_economic_profit),
                efficiency_vs_b6_pct=float(r.efficiency_vs_b6_pct),
                fixed_order_cost=float(r.fixed_order_cost),
                holding_cost=float(r.holding_cost),
                fill_rate_pct=100.0 * float(r.micro_immediate_fill_rate),
                lost_sales_qty=int(r.lost_sales_quantity),
            )
        )
    df = pd.DataFrame(rows)
    save(df, F / "01_validation_26w_panorama.csv")

    b6_val = float(df[df.group == "Oracle"].economic_profit.iloc[0])

    fig = page(
        1,
        "26-week Validation panorama: classical heuristics vs. B4, B5, and B6 Oracle",
        "CA_1 (12 SKUs, Periods 200-225, Lost Sales mode)    /    Same Phase 2 Engine, identical history & $3,470.12 weekly budget",
        "JOV (B4 vs B1-Flex+R1) adds +$250 (-$618 fixed cost); VOR (best B5* vs B4) adds +$436 (94.3% of B6); B6=$19,385 is an ex-post hindsight upper bound only.",
    )

    color_map = {"Classical": SLATE, "DetMILP": BLUE, "RobMILP": TEAL, "Oracle": GOLD}
    colors = [color_map[g] for g in df.group]
    y_pos = np.arange(len(df))

    # Panel 1: Economic Profit
    ax1 = fig.add_axes([0.185, 0.13, 0.255, 0.60])
    ax1.grid(axis="x", color=GRID, lw=0.8)
    for i in range(0, len(df), 2):
        ax1.axhspan(i - 0.5, i + 0.5, color="#F3F7FA", zorder=-3)
    ax1.axhline(5.5, color=INK, lw=0.9, ls=":")
    ax1.axhline(10.5, color=GOLD, lw=0.9, ls="--")
    ax1.axvline(b6_val, color=GOLD, lw=1.1, ls="--", alpha=0.7)
    b1 = ax1.barh(y_pos, df.economic_profit, height=0.62, color=colors)
    ax1.bar_label(
        b1,
        labels=[f"${v:,.0f} ({e:.1f}%)" for v, e in zip(df.economic_profit, df.efficiency_vs_b6_pct)],
        padding=4,
        fontsize=7.9,
        color=INK,
    )
    ax1.set_yticks(y_pos, df.display_label, fontsize=9.0)
    ax1.invert_yaxis()
    ax1.set_xlim(11500, 22400)
    ax1.xaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    ax1.set_xlabel("26-week economic profit  /  USD (% of B6)")
    ax1.set_title("Economic profit & B6 efficiency", loc="left", fontsize=10.8, weight="bold", pad=11)

    # Panel 2: Fixed Order Cost
    ax2 = fig.add_axes([0.475, 0.13, 0.225, 0.60])
    ax2.grid(axis="x", color=GRID, lw=0.8)
    for i in range(0, len(df), 2):
        ax2.axhspan(i - 0.5, i + 0.5, color="#F3F7FA", zorder=-3)
    ax2.axhline(5.5, color=INK, lw=0.9, ls=":")
    ax2.axhline(10.5, color=GOLD, lw=0.9, ls="--")
    b2 = ax2.barh(y_pos, df.fixed_order_cost, height=0.62, color=colors)
    ax2.bar_label(b2, labels=[f"${v:,.0f}" for v in df.fixed_order_cost], padding=4, fontsize=8.0, color=INK)
    ax2.set_yticks(y_pos, [""] * len(df))
    ax2.invert_yaxis()
    ax2.set_xlim(0, 8800)
    ax2.xaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    ax2.set_xlabel("Total fixed ordering cost  /  USD")
    ax2.set_title("Fixed ordering cost (26w)", loc="left", fontsize=10.8, weight="bold", pad=11)

    # Panel 3: Micro Immediate Fill Rate
    ax3 = fig.add_axes([0.735, 0.13, 0.22, 0.60])
    ax3.grid(axis="x", color=GRID, lw=0.8)
    for i in range(0, len(df), 2):
        ax3.axhspan(i - 0.5, i + 0.5, color="#F3F7FA", zorder=-3)
    ax3.axhline(5.5, color=INK, lw=0.9, ls=":")
    ax3.axhline(10.5, color=GOLD, lw=0.9, ls="--")
    b3 = ax3.barh(y_pos, df.fill_rate_pct, height=0.62, color=colors)
    ax3.bar_label(b3, labels=[f"{v:.2f}%" for v in df.fill_rate_pct], padding=4, fontsize=8.0, color=INK)
    ax3.set_yticks(y_pos, [""] * len(df))
    ax3.invert_yaxis()
    ax3.set_xlim(80, 105.5)
    ax3.set_xticks([80, 85, 90, 95, 100])
    ax3.xaxis.set_major_formatter(StrMethodFormatter("{x:.0f}%"))
    ax3.set_xlabel("Micro immediate fill rate  /  %")
    ax3.set_title("Immediate fill rate (26w)", loc="left", fontsize=10.8, weight="bold", pad=11)

    legend_handles = [
        Line2D([0], [0], color=SLATE, lw=8, label="Classical (B0-B3 + R1/R2)"),
        Line2D([0], [0], color=BLUE, lw=8, label="B4 Deterministic MILP"),
        Line2D([0], [0], color=TEAL, lw=8, label="B5 Robust MILP"),
        Line2D([0], [0], color=GOLD, lw=8, label="B6 Hindsight Oracle (Upper Bound)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper right",
        bbox_to_anchor=(0.955, 0.822),
        ncol=4,
        frameon=False,
        fontsize=8.9,
    )
    save_fig(fig, "01_validation_26w_panorama")


def fig2_gamma_kappa_sensitivity(summary_df: pd.DataFrame) -> None:
    """Figure 2: 26-week (Gamma, kappa) heatmap + dual-axis sensitivity curves."""
    ls = summary_df[summary_df.fulfillment_mode == LOST].copy()
    b4_row = ls[ls.policy_id == "B4"].iloc[0]
    b5_df = ls[ls.policy_id == "B5"].copy()

    gammas = sorted(b5_df.gamma.unique())
    kappas = sorted(b5_df.kappa.unique())

    grid_rows = []
    for k in kappas:
        grid_rows.append(
            dict(
                kappa=k,
                gamma=0.0,
                policy_label="B4",
                economic_profit=float(b4_row.terminal_adjusted_economic_profit),
                efficiency_vs_b6_pct=float(b4_row.efficiency_vs_b6_pct),
                fill_rate_pct=100.0 * float(b4_row.micro_immediate_fill_rate),
                lost_sales_qty=int(b4_row.lost_sales_quantity),
                fixed_order_cost=float(b4_row.fixed_order_cost),
            )
        )
        for g in gammas:
            r = b5_df[np.isclose(b5_df.kappa, k) & np.isclose(b5_df.gamma, g)].iloc[0]
            grid_rows.append(
                dict(
                    kappa=k,
                    gamma=g,
                    policy_label=r.policy_label,
                    economic_profit=float(r.terminal_adjusted_economic_profit),
                    efficiency_vs_b6_pct=float(r.efficiency_vs_b6_pct),
                    fill_rate_pct=100.0 * float(r.micro_immediate_fill_rate),
                    lost_sales_qty=int(r.lost_sales_quantity),
                    fixed_order_cost=float(r.fixed_order_cost),
                )
            )
    gdf = pd.DataFrame(grid_rows)
    save(gdf, F / "02_gamma_kappa_sensitivity.csv")

    fig = page(
        2,
        "26-week (Gamma, kappa) sensitivity: robust sweet spot vs. over-conservatism zone",
        "CA_1 Lost Sales (Periods 200-225, 21 B5 configs + B4)    /    Left: 2D Profit Heatmap    /    Right: Profit & Fill-Rate Curves by kappa",
        "Sweet-spot protection (k=0.5 G=1.5-7.0 or k=1.0 G=0.5-3.0) lifts profit by +$295 to +$436 over B4 ($17,843). Large k*Gamma (k=1.0 G>=5 or k=1.5 G>=1.0) degrades profit.",
    )

    # Left Panel: 2D Heatmap (rows=kappa, cols=gamma in B5 grid)
    ax1 = fig.add_axes([0.072, 0.19, 0.41, 0.53])
    mat = np.zeros((len(kappas), len(gammas)))
    fill_mat = np.zeros_like(mat)
    for r_i, k in enumerate(kappas):
        for c_i, g in enumerate(gammas):
            row = b5_df[np.isclose(b5_df.kappa, k) & np.isclose(b5_df.gamma, g)].iloc[0]
            mat[r_i, c_i] = float(row.terminal_adjusted_economic_profit)
            fill_mat[r_i, c_i] = 100.0 * float(row.micro_immediate_fill_rate)

    im = ax1.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=17800, vmax=18300)
    ax1.set_xticks(range(len(gammas)), [f"{g:.1f}" for g in gammas])
    ax1.set_yticks(range(len(kappas)), [f"k = {k:.1f}" for k in kappas])
    ax1.set_xlabel("Per-SKU temporal budget  Gamma  /  periods")
    ax1.set_ylabel("Volatility half-width scale  kappa")
    ax1.set_title("26-week profit heatmap (USD & fill rate)", loc="left", fontsize=11.0, weight="bold", pad=12)

    for r_i in range(len(kappas)):
        for c_i in range(len(gammas)):
            val = mat[r_i, c_i]
            fl = fill_mat[r_i, c_i]
            txt_color = "white" if val >= 18130 else INK
            marker = "*" if val >= 18275 else ""
            ax1.text(
                c_i,
                r_i,
                f"${val:,.0f}{marker}\n{fl:.1f}%",
                ha="center",
                va="center",
                fontsize=7.8,
                color=txt_color,
                weight="bold" if val >= 18180 else "normal",
            )

    cbar = fig.colorbar(im, ax=ax1, orientation="horizontal", pad=0.18, aspect=32)
    cbar.ax.xaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    cbar.set_label("26-week economic profit (USD)   [B4 baseline = $17,843]", fontsize=8.8)

    # Right Panel: Profit (solid) & Fill Rate (dashed for k=1.0) vs Gamma
    ax2 = fig.add_axes([0.56, 0.255, 0.37, 0.495])
    ax2.grid(True, color=GRID, lw=0.8)
    ax2.axvspan(0.5, 2.0, color="#E6F4F1", alpha=0.60, zorder=0, label="Sweet-spot zone (k=1.0: G=0.5-2.0)")
    ax2.axvspan(5.0, 7.2, color="#FDECEC", alpha=0.55, zorder=0, label="High-Gamma degradation (k>=1.0)")

    k_styles = {
        0.5: (BLUE, "o", "k = 0.5 (half std)"),
        1.0: (TEAL, "s", "k = 1.0 (1.0x std, baseline)"),
        1.5: (RED, "^", "k = 1.5 (1.5x std)"),
    }
    for k, (col, mk, lbl) in k_styles.items():
        sub = gdf[np.isclose(gdf.kappa, k)].sort_values("gamma")
        ax2.plot(
            sub.gamma,
            sub.economic_profit,
            color=col,
            lw=2.3,
            marker=mk,
            ms=6.2,
            markeredgecolor="white",
            label=lbl,
            zorder=4,
        )

    ax2.axhline(float(b4_row.terminal_adjusted_economic_profit), color=INK, ls=":", lw=1.4, label="B4 Det. MILP ($17,843)")
    ax2.set_xlabel("Per-SKU temporal budget  Gamma  /  periods")
    ax2.set_ylabel("26-week economic profit  /  USD")
    ax2.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 7.0])
    ax2.set_xlim(-0.3, 7.3)
    ax2.set_ylim(17740, 18410)
    ax2.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))

    ax2r = ax2.twinx()
    ax2r.spines["top"].set_visible(False)
    ax2r.spines["left"].set_visible(False)
    ax2r.spines["right"].set_visible(True)
    ax2r.spines["right"].set_color(GRID)
    sub_k1 = gdf[np.isclose(gdf.kappa, 1.0)].sort_values("gamma")
    ax2r.plot(
        sub_k1.gamma,
        sub_k1.fill_rate_pct,
        color=PLUM,
        lw=1.9,
        ls="--",
        marker="D",
        ms=4.8,
        markeredgecolor="white",
        label="Fill rate % (k=1.0)",
        zorder=3,
    )
    ax2r.set_ylabel("Immediate fill rate (k=1.0)  /  %", color=PLUM)
    ax2r.tick_params(axis="y", colors=PLUM)
    ax2r.set_ylim(95.5, 100.3)
    ax2r.yaxis.set_major_formatter(StrMethodFormatter("{x:.1f}%"))

    ax2.set_title("Profit curves across kappa & baseline fill rate", loc="left", fontsize=11.0, weight="bold", pad=12)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.48, -0.175), ncol=2, frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.6)

    save_fig(fig, "02_gamma_kappa_sensitivity")


def fig3_conservatism_gap(gap_df: pd.DataFrame) -> None:
    """Figure 3: Conservatism Gap decomposition (Nominal vs Joint Worst vs Independent Bound)."""
    m5_sku = gap_df[
        (gap_df.study_group == "m5_period200_cross_section") & np.isclose(gap_df.kappa, 1.0)
    ].sort_values("gamma").copy()
    m5_cross = gap_df[gap_df.study_group == "m5_period200_cross_sku_global"].sort_values("gamma").copy()

    out_csv = pd.concat(
        [
            m5_sku.assign(panel="per_sku_temporal"),
            m5_cross.assign(panel="cross_sku_global"),
        ],
        ignore_index=True,
    )
    save(out_csv, F / "03_conservatism_gap_decomposition.csv")

    fig = page(
        3,
        "Conservatism Gap decomposition: sum_it max_z f_it(z) vs. max_z sum_it f_it(z)",
        "12-SKU M5 Period 200 cross-section (H=8 weeks, k=1.0)    /    Left: Per-SKU temporal U_i(Gamma)    /    Right: Cross-SKU global U_global(Gamma_tot)",
        "Strict inequality C_indep >= C_joint >= C_nom holds on 124/124 instances. Per-SKU gap peaks at +$414 (+22.9%); cross-SKU risk pooling enlarges gap to +$2,218 (+193.6%).",
    )

    # Left panel: Per-SKU Temporal Budget
    ax1 = fig.add_axes([0.072, 0.175, 0.395, 0.56])
    ax1.grid(True, color=GRID, lw=0.8)
    g = m5_sku.gamma.to_numpy()
    ax1.fill_between(
        g,
        m5_sku.joint_worst_total_cost,
        m5_sku.independent_worst_total_cost,
        color="#FDECEC",
        alpha=0.85,
        label="Conservatism Gap (sum max - max sum)",
    )
    ax1.plot(g, m5_sku.independent_worst_total_cost, color=RED, lw=2.4, marker="^", ms=6, label="Independent worst bound (sum max)")
    ax1.plot(g, m5_sku.joint_worst_total_cost, color=BLUE, lw=2.5, marker="o", ms=6.2, label="Joint worst-case cost (max sum)")
    ax1.plot(g, m5_sku.b5_dual_objective, color=TEAL, lw=2.1, ls="--", marker="s", ms=5.2, label="B5 cumulative dual objective")
    ax1.plot(g, m5_sku.nominal_total_cost, color=SLATE, lw=2.0, ls=":", marker="d", ms=5, label="Nominal cost (z = 0)")
    ax1.plot(g, m5_sku.realized_cost, color=GOLD, lw=2.0, ls="-.", marker="x", ms=6, label="Realized 8-wk open-loop cost")

    peak_idx = m5_sku.conservatism_gap.idxmax()
    pk = m5_sku.loc[peak_idx]
    ax1.annotate(
        f"Peak gap @ G={pk.gamma:.0f}\n+${pk.conservatism_gap:,.0f} (+{pk.conservatism_gap_pct:.1f}%)",
        xy=(pk.gamma, 0.5 * (pk.joint_worst_total_cost + pk.independent_worst_total_cost)),
        xytext=(pk.gamma + 0.15, pk.independent_worst_total_cost + 145),
        ha="center",
        fontsize=8.2,
        weight="bold",
        color=RED,
        arrowprops=dict(arrowstyle="->", color=RED),
    )

    ax1.set_xlabel("Per-SKU temporal budget  Gamma  /  periods")
    ax1.set_ylabel("8-week horizon operating loss  /  USD")
    ax1.set_xticks(g)
    ax1.set_xlim(-0.3, 7.3)
    ax1.set_ylim(650, 2750)
    ax1.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    ax1.set_title("Per-SKU temporal uncertainty set (B5 decisions)", loc="left", fontsize=10.8, weight="bold", pad=11)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.7)

    # Right panel: Cross-SKU Global Budget (fixed B5 G=1.0 decision)
    ax2 = fig.add_axes([0.55, 0.175, 0.395, 0.56])
    ax2.grid(True, color=GRID, lw=0.8)
    gc = m5_cross.gamma.to_numpy()
    ax2.fill_between(
        gc,
        m5_cross.joint_worst_total_cost,
        m5_cross.independent_worst_total_cost,
        color="#FEF3C7",
        alpha=0.85,
        label="Cross-SKU Conservatism Gap",
    )
    ax2.plot(gc, m5_cross.independent_worst_total_cost, color=RED, lw=2.5, marker="^", ms=6.2, label="Row-wise independent bound (sum max)")
    ax2.plot(gc, m5_cross.joint_worst_total_cost, color=BLUE, lw=2.5, marker="o", ms=6.2, label="Cross-SKU joint worst-case (max sum)")
    ax2.plot(gc, m5_cross.nominal_total_cost, color=SLATE, lw=2.0, ls=":", marker="d", ms=5, label="Nominal cost (z = 0)")
    ax2.axhline(float(m5_cross.realized_cost.iloc[0]), color=GOLD, lw=1.8, ls="-.", label="Realized 8-wk open-loop cost ($1,330)")

    pkc = m5_cross.loc[m5_cross.conservatism_gap.idxmax()]
    ax2.annotate(
        f"Max cross-SKU gap @ G_tot={pkc.gamma:.0f}\n+${pkc.conservatism_gap:,.0f} (+{pkc.conservatism_gap_pct:.1f}%)",
        xy=(pkc.gamma, 0.5 * (pkc.joint_worst_total_cost + pkc.independent_worst_total_cost)),
        xytext=(pkc.gamma + 1.4, pkc.independent_worst_total_cost - 460),
        fontsize=8.3,
        weight="bold",
        color=GOLD,
        arrowprops=dict(arrowstyle="->", color=GOLD),
    )

    ax2.set_xlabel("Cross-SKU global budget  Gamma_tot  /  SKU-periods")
    ax2.set_ylabel("8-week horizon operating loss  /  USD")
    ax2.set_xticks(gc)
    ax2.set_xlim(-0.5, 12.6)
    ax2.set_ylim(650, 3850)
    ax2.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    ax2.set_title("Cross-SKU global budget (B5 G=1.0 plan)", loc="left", fontsize=10.8, weight="bold", pad=11)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.9)

    save_fig(fig, "03_conservatism_gap_decomposition")


def fig4_crowding_out(crowd_df: pd.DataFrame) -> None:
    """Figure 4: Tight-budget high-Gamma crowding-out (High CV vs Mid CV vs Low CV budget share & lost sales)."""
    k1 = crowd_df[np.isclose(crowd_df.kappa, 1.0)].copy()
    agg = (
        k1.groupby(["gamma", "policy_label", "cv_tier"], as_index=False)
        .agg(
            budget_share_pct=("budget_share", lambda x: 100.0 * x.sum()),
            lost_sales_qty=("lost_sales_qty", "sum"),
            lost_sales_margin=("lost_sales_margin", "sum"),
            avg_closing_on_hand=("avg_closing_on_hand", "sum"),
        )
        .sort_values(["gamma", "cv_tier"])
    )
    save(agg, F / "04_crowding_out_by_cv_tier.csv")

    gammas = sorted(agg.gamma.unique())
    x_labels = ["B4\n(G=0)"] + [f"G={g:.1f}" for g in gammas[1:]]
    x = np.arange(len(gammas))

    piv_bud = agg.pivot(index="gamma", columns="cv_tier", values="budget_share_pct").loc[gammas]
    piv_lost = agg.pivot(index="gamma", columns="cv_tier", values="lost_sales_qty").loc[gammas]

    fig = page(
        4,
        "Tight-budget crowding-out diagnostics: budget share & lost sales by SKU CV tier",
        "CA_1 26-week Validation (Lost Sales, k=1.0, weekly budget = $3,470.12)    /    High_CV (top 4), Mid_CV (mid 4), Low_CV (bottom 4)",
        "Sweet-spot Gamma=1.0-2.0 reallocates budget from Low_CV to High_CV/Mid_CV and cuts lost sales 86% (1,644 -> 233). High Gamma>=5 saturates budget and rebounds lost sales to 1,084-1,232.",
    )

    # Left panel: Budget share (%) & High-CV Avg On-Hand across Gamma
    ax1 = fig.add_axes([0.072, 0.17, 0.39, 0.56])
    ax1.grid(True, color=GRID, lw=0.8)
    ax1.axvspan(1.6, 4.4, color="#E6F4F1", alpha=0.55, zorder=0, label="Sweet-spot reallocation (G=1-2)")
    ax1.axvspan(5.6, 7.4, color="#FDECEC", alpha=0.55, zorder=0, label="Budget saturation zone (G=5-7)")

    ax1.plot(x, piv_bud["High_CV"], color=RED, lw=2.5, marker="o", ms=6.2, label="High_CV budget share (%)")
    ax1.plot(x, piv_bud["Mid_CV"], color=AMBER, lw=2.3, marker="s", ms=5.8, label="Mid_CV budget share (%)")
    ax1.plot(x, piv_bud["Low_CV"], color=BLUE, lw=2.5, marker="^", ms=6.2, label="Low_CV budget share (%)")

    for xi in (0, 2, 4, 7):
        ax1.annotate(
            f"{piv_bud['High_CV'].iloc[xi]:.1f}%",
            xy=(xi, piv_bud["High_CV"].iloc[xi]),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=7.8,
            color=RED,
            weight="bold",
        )
        ax1.annotate(
            f"{piv_bud['Low_CV'].iloc[xi]:.1f}%",
            xy=(xi, piv_bud["Low_CV"].iloc[xi]),
            xytext=(0, 9 if xi in (4, 7) else -14),
            textcoords="offset points",
            ha="center",
            fontsize=7.8,
            color=BLUE,
            weight="bold",
        )

    ax1.set_xticks(x, x_labels, fontsize=8.8)
    ax1.set_ylim(14, 48)
    ax1.yaxis.set_major_formatter(StrMethodFormatter("{x:.0f}%"))
    ax1.set_xlabel("Per-SKU robustness budget  Gamma  (k = 1.0)")
    ax1.set_ylabel("26-week procurement budget share  /  %")
    ax1.set_title("Procurement budget share by SKU volatility tier", loc="left", fontsize=10.8, weight="bold", pad=11)
    ax1.legend(loc="center right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.7)

    # Right panel: Stacked Lost Sales by CV Tier across Gamma
    ax2 = fig.add_axes([0.545, 0.17, 0.40, 0.56])
    ax2.grid(axis="y", color=GRID, lw=0.8)
    ax2.axvspan(1.6, 4.4, color="#E6F4F1", alpha=0.55, zorder=0)
    ax2.axvspan(5.6, 7.4, color="#FDECEC", alpha=0.55, zorder=0)

    w = 0.58
    ax2.bar(x, piv_lost["High_CV"], width=w, color=RED, label="High_CV lost sales (CV 0.72-0.92)")
    ax2.bar(x, piv_lost["Mid_CV"], bottom=piv_lost["High_CV"], width=w, color=AMBER, label="Mid_CV lost sales (CV 0.19-0.58)")
    ax2.bar(
        x,
        piv_lost["Low_CV"],
        bottom=piv_lost["High_CV"] + piv_lost["Mid_CV"],
        width=w,
        color=BLUE,
        label="Low_CV lost sales (CV 0.11-0.16)",
    )

    totals = piv_lost["High_CV"] + piv_lost["Mid_CV"] + piv_lost["Low_CV"]
    for xi, tot in enumerate(totals):
        ax2.text(
            xi,
            tot + 28,
            f"{int(round(tot)):,}",
            ha="center",
            va="bottom",
            fontsize=8.3,
            weight="bold",
            color=INK,
        )

    ax2.annotate(
        "Sweet-spot min:\n233 lost (-85.8%)",
        xy=(2, totals.iloc[2] + 95),
        xytext=(2.3, 1280),
        fontsize=8.3,
        weight="bold",
        color=TEAL,
        arrowprops=dict(arrowstyle="->", color=TEAL),
    )
    ax2.annotate(
        "Crowding-out surge:\nLow_CV jumps 3.7x\n(118 -> 435)",
        xy=(6, totals.iloc[6] + 105),
        xytext=(4.1, 1520),
        fontsize=8.0,
        weight="bold",
        color=RED,
        arrowprops=dict(arrowstyle="->", color=RED),
    )

    ax2.set_xticks(x, x_labels, fontsize=8.8)
    ax2.set_ylim(0, 1920)
    ax2.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax2.set_xlabel("Per-SKU robustness budget  Gamma  (k = 1.0)")
    ax2.set_ylabel("26-week cumulative lost sales  /  units")
    ax2.set_title("Lost sales attribution across CV tiers", loc="left", fontsize=10.8, weight="bold", pad=11)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.9)

    save_fig(fig, "04_crowding_out_and_deferral")


def run_all() -> None:
    F.mkdir(exist_ok=True)
    summary_df = pd.read_csv(OUT / "validation_26w_summary.csv", float_precision="round_trip")
    gap_df = pd.read_csv(OUT / "conservatism_gap.csv", float_precision="round_trip")
    crowd_df = pd.read_csv(OUT / "crowding_out_diagnostics.csv", float_precision="round_trip")

    fig1_validation_panorama(summary_df)
    fig2_gamma_kappa_sensitivity(summary_df)
    fig3_conservatism_gap(gap_df)
    fig4_crowding_out(crowd_df)
    print("Generated 4 Phase 5 research figures (PNG + SVG + CSV) in phase5/figures/")


if __name__ == "__main__":
    run_all()
