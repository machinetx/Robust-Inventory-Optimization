"""Task 6: Generate 3 static high-resolution research figures (PNG + SVG + CSV) for Phase 6."""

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
        "svg.hashsalt": "ieor-phase-6",
        "axes.labelpad": 7,
    }
)


def page(no: int, title: str, sub: str, note: str):
    fig = plt.figure(figsize=(14.4, 8.4), facecolor="white")
    fig.text(
        0.052,
        0.946,
        f"LAGRANGIAN RELAXATION & SKU DECOMPOSITION     /     PHASE 6                                    FIG.  {no:02d}",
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


def fig1_convergence(trace_df: pd.DataFrame) -> None:
    """Figure 1: Lagrangian subgradient convergence curves for B4 and B5 (Period 200 Lost Sales)."""
    ls = trace_df[trace_df.fulfillment_mode == LOST].copy()
    b4 = ls[ls.policy_label == "B4"].sort_values("iteration")
    b5 = ls[ls.policy_label == "B5_G1.0_K1.0"].sort_values("iteration")

    fig = page(
        1,
        "Lagrangian subgradient convergence: Dual LB, Primal UB, and Monolithic Z*",
        "CA_1 Period 200 (12 SKUs, H=8 weeks, Lost Sales, Loss Minimization)    /    Zero weak-duality violations across all 60 iterations",
        "Polyak ascent lifts Dual LB within 1.4%-2.6% of Monolithic Z*; pure-heuristic primal recovery stays strictly above Z* (true gap 5.2%-5.4%, zero MILP fallback).",
    )

    panels = [
        (fig.add_axes([0.072, 0.165, 0.395, 0.565]), b4, "B4 Deterministic MILP (Gamma = 0.0)", (710, 910)),
        (fig.add_axes([0.555, 0.165, 0.395, 0.565]), b5, "B5 Robust MILP (Gamma = 1.0, kappa = 1.0)", (830, 1080)),
    ]

    for ax, df, ptitle, ylim in panels:
        ax.grid(True, color=GRID, lw=0.8)
        it = df.iteration.to_numpy()
        z_star = float(df.mono_z_star.iloc[0])

        ax.fill_between(
            it,
            df.best_dual_lb,
            df.best_primal_ub,
            color="#E8F4F8",
            alpha=0.75,
            label="Lagrangian optimality gap (UB - LB)",
        )
        ax.plot(it, df.dual_lb, color=SLATE, lw=1.2, alpha=0.7, label="Instant Dual LB  L(lambda^(k))")
        ax.plot(it, df.best_dual_lb, color=BLUE, lw=2.5, label="Best Dual LB  (valid lower bound)")
        ax.plot(it, df.best_primal_ub, color=TEAL, lw=2.5, drawstyle="steps-post", label="Best Primal UB  (heuristic recovery)")
        ax.axhline(z_star, color=RED, lw=1.9, ls="--", label=f"Monolithic Z* (${z_star:,.2f})")

        final_lb = float(df.best_dual_lb.iloc[-1])
        final_ub = float(df.best_primal_ub.iloc[-1])
        lr_gap = 100.0 * (final_ub - final_lb) / final_ub
        true_gap = 100.0 * (final_ub - z_star) / z_star

        ax.annotate(
            f"Final UB: ${final_ub:,.2f}\n(true gap {true_gap:.2f}%)",
            xy=(it[-1], final_ub),
            xytext=(it[-1] - 24, final_ub + (ylim[1] - ylim[0]) * 0.08),
            fontsize=8.2,
            weight="bold",
            color=TEAL,
            arrowprops=dict(arrowstyle="->", color=TEAL),
        )
        ax.annotate(
            f"Best LB: ${final_lb:,.2f}\n(LR gap {lr_gap:.2f}%)",
            xy=(it[-1], final_lb),
            xytext=(it[-1] - 25, final_lb - (ylim[1] - ylim[0]) * 0.17),
            fontsize=8.2,
            weight="bold",
            color=BLUE,
            arrowprops=dict(arrowstyle="->", color=BLUE),
        )

        ax.set_xlabel("Subgradient iteration  k")
        ax.set_ylabel("8-week operating loss  /  USD  (minimization)")
        ax.set_xlim(1, int(it[-1]) + 1)
        ax.set_ylim(*ylim)
        ax.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
        ax.set_title(ptitle, loc="left", fontsize=11.0, weight="bold", pad=12)
        ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.8)

    save_fig(fig, "01_subgradient_convergence")


def fig2_shadow_prices(shadow_df: pd.DataFrame, duality_df: pd.DataFrame) -> None:
    """Figure 2: 8-week shadow price trajectories (budget vs closing/peak capacity)."""
    sls = shadow_df[shadow_df.fulfillment_mode == LOST].copy()

    # Build right-panel economic regime comparison CSV
    regime_rows = []
    picks = [
        ("SYN_LooseBudget_LS_B4", "Loose\n(Syn)"),
        ("SYN_TightBudget_LS_B4", "Tight Bud\n(Syn B4)"),
        ("SYN_TightCapacity_LS_B4", "Tight Cap\n(Syn B4)"),
        ("SYN_TightCapacity_LS_B5", "Tight Cap\n(Syn B5)"),
        ("M5_P200_B4_lost_sales", "M5 P200\n(B4)"),
        ("M5_P200_B5_G1.0_K1.0_lost_sales", "M5 P200\n(B5 G1)"),
    ]
    dmap = duality_df.set_index("instance_id")
    for iid, disp in picks:
        r = dmap.loc[iid]
        regime_rows.append(
            dict(
                instance_id=iid,
                display_label=disp,
                max_lambda_budget=float(r.max_lambda_budget),
                max_lambda_cap_end=float(r.max_lambda_cap_end),
                max_lambda_cap_peak=float(r.max_lambda_cap_peak),
            )
        )
    rdf = pd.DataFrame(regime_rows)
    save(rdf, F / "02_shadow_price_regime_comparison.csv")

    fig = page(
        2,
        "Lagrangian shadow prices across the 8-week horizon & resource scarcity regimes",
        "Left: M5 Period 200 budget shadow prices lambda_bud_tau ($/USD)    /    Right: Peak shadow prices across loose vs. tight budget/capacity regimes",
        "In CA_1, budget scarcity concentrates in Weeks 0-4 ($0.04-$0.09/$; 2.2x higher under B5 protection) and drops to $0 in Weeks 5-7; capacity is non-binding (~$0.0002/slot).",
    )

    # Left panel: 8-week horizon trajectory of lambda_bud (and near-zero lambda_peak)
    ax1 = fig.add_axes([0.072, 0.165, 0.415, 0.565])
    ax1.grid(True, color=GRID, lw=0.8)
    styles = [
        ("B4", BLUE, "o", "B4 (G=0.0): lambda_bud"),
        ("B5_G1.0_K1.0", RED, "s", "B5 (G=1.0, k=1.0): lambda_bud"),
        ("B5_G1.5_K0.5", TEAL, "^", "B5 (G=1.5, k=0.5): lambda_bud"),
    ]
    steps = np.arange(8)
    for lbl, col, mk, leg in styles:
        sub = sls[sls.policy_label == lbl].sort_values("horizon_step")
        ax1.plot(
            steps,
            sub.lambda_budget,
            color=col,
            lw=2.4,
            marker=mk,
            ms=6.5,
            markeredgecolor="white",
            label=leg,
        )
    # Plot peak & closing capacity multipliers for B5_G1.0_K1.0 on same axis to show near-zero magnitude
    sub_b5 = sls[sls.policy_label == "B5_G1.0_K1.0"].sort_values("horizon_step")
    ax1.plot(
        steps,
        sub_b5.lambda_cap_peak,
        color=PLUM,
        lw=1.8,
        ls="--",
        marker="d",
        ms=4.5,
        label="M5 lambda_cap_peak (<= $0.0002/slot)",
    )
    ax1.plot(
        steps,
        sub_b5.lambda_cap_end,
        color=SLATE,
        lw=1.5,
        ls=":",
        label="M5 lambda_cap_end (<= $0.00005/slot)",
    )

    ax1.annotate(
        "Peak budget shadow price:\n$0.0882 / USD (B5 G=1.0)\n2.2x higher than B4",
        xy=(0, float(sub_b5.lambda_budget.iloc[0])),
        xytext=(0.95, 0.088),
        fontsize=8.1,
        weight="bold",
        color=RED,
        parse_math=False,
        arrowprops=dict(arrowstyle="->", color=RED),
    )
    ax1.annotate(
        "Budget slack in\nWeeks 5-7 (lambda = 0)",
        xy=(5.5, 0.002),
        xytext=(4.3, 0.025),
        fontsize=8.1,
        color=MUTE,
        arrowprops=dict(arrowstyle="->", color=MUTE),
    )

    ax1.set_xticks(steps, [f"tau={t}\n(P{200+t})" for t in steps], fontsize=8.5)
    ax1.set_ylim(-0.005, 0.106)
    ax1.yaxis.set_major_formatter(StrMethodFormatter("${x:.2f}"))
    ax1.set_xlabel("Planning horizon step  tau  (calendar week)")
    ax1.set_ylabel("Shadow price  lambda  /  USD per unit resource")
    ax1.set_title("M5 Period 200: 8-week shadow price trajectories", loc="left", fontsize=10.8, weight="bold", pad=12)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.6)

    # Right panel: Peak Budget vs Capacity Shadow Prices across Regimes (economic consistency proof)
    ax2 = fig.add_axes([0.555, 0.165, 0.395, 0.565])
    ax2.grid(axis="y", color=GRID, lw=0.8)
    x = np.arange(len(rdf))
    w = 0.35
    b1 = ax2.bar(x - w / 2, rdf.max_lambda_budget, width=w, color=BLUE, label="Peak budget multiplier  max(lambda_bud)  [$/USD]")
    b2 = ax2.bar(x + w / 2, rdf.max_lambda_cap_peak, width=w, color=GOLD, label="Peak capacity multiplier  max(lambda_peak)  [$/slot]")

    ax2.bar_label(b1, labels=[f"${v:.2f}" if v >= 0.005 else "0" for v in rdf.max_lambda_budget], padding=3, fontsize=7.8, color=BLUE)
    ax2.bar_label(b2, labels=[f"${v:.2f}" if v >= 0.005 else "0" for v in rdf.max_lambda_cap_peak], padding=3, fontsize=7.8, color=GOLD)

    ax2.set_xticks(x, rdf.display_label, fontsize=8.4)
    ax2.set_ylim(0, 0.74)
    ax2.yaxis.set_major_formatter(StrMethodFormatter("${x:.2f}"))
    ax2.set_xlabel("Resource binding regime")
    ax2.set_ylabel("Peak shadow price  /  USD per unit")
    ax2.set_title("Economic consistency: binding vs. slack multipliers", loc="left", fontsize=10.8, weight="bold", pad=12)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.9)

    save_fig(fig, "02_shadow_price_trajectories")


def fig3_benchmark_and_rolling(bench_df: pd.DataFrame, roll_df: pd.DataFrame) -> None:
    """Figure 3: Monolithic Gurobi vs Serial Lagrangian on Period 200 (Time & Gap) and 8-Week Rolling."""
    # Save clean figure CSVs
    b_p200 = bench_df.copy()
    save(b_p200, F / "03_period200_benchmark_chart.csv")
    save(roll_df, F / "03_rolling_8w_chart.csv")

    fig = page(
        3,
        "Monolithic Gurobi vs. serial Lagrangian decomposition: Period 200 & 8-week rollout",
        "Honest 12-SKU comparison (same model, constraints & Engine)    /    Left: Period 200 runtime & gap    /    Right: 8-week realized economic profit",
        "On 12 SKUs, 4-thread Monolithic (1% gap) is faster than 1-thread serial LR, while LR already beats 0.01% Monolithic on 3/6 cases; 78-83% of LR time is parallelizable.",
    )

    # Left panel: Period 200 Wall Time grouped bars (3 LS + 3 BO scenarios x 3 methods)
    ax1 = fig.add_axes([0.072, 0.265, 0.42, 0.485])
    ax1.grid(axis="y", color=GRID, lw=0.8)

    scenarios = [
        ("lost_sales", "B4", "B4\n(LS)"),
        ("lost_sales", "B5_G1.0_K1.0", "B5 G1\n(LS)"),
        ("lost_sales", "B5_G1.5_K0.5", "B5 G1.5\n(LS)"),
        ("backorder", "B4", "B4\n(BO)"),
        ("backorder", "B5_G1.0_K1.0", "B5 G1\n(BO)"),
        ("backorder", "B5_G1.5_K0.5", "B5 G1.5\n(BO)"),
    ]
    x = np.arange(len(scenarios))
    w = 0.25

    t_m1, t_m001, t_lr, g_lr = [], [], [], []
    for mode, lbl, _ in scenarios:
        sub = bench_df[(bench_df.fulfillment_mode == mode) & (bench_df.policy_label == lbl)].set_index("method")
        t_m1.append(float(sub.loc["Monolithic_Gurobi_1pct", "wall_seconds"]))
        t_m001.append(float(sub.loc["Monolithic_Gurobi_0.01pct", "wall_seconds"]))
        t_lr.append(float(sub.loc["Lagrangian_Serial", "wall_seconds"]))
        g_lr.append(float(sub.loc["Lagrangian_Serial", "true_gap_vs_best_mono_pct"]))

    ax1.bar(x - w, t_m1, width=w, color=BLUE, label="Monolithic Gurobi (1% gap, 4 threads)")
    ax1.bar(x, t_m001, width=w, color=SLATE, label="Monolithic Gurobi (0.01% gap, 30s cap)")
    b_lr = ax1.bar(x + w, t_lr, width=w, color=TEAL, label="Lagrangian Serial (60 iters, 1 thread)")

    for idx, (bar, gv) in enumerate(zip(b_lr, g_lr)):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.65,
            f"{gv:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color=TEAL,
            weight="bold",
        )
    ax1.axhline(30.0, color=RED, ls=":", lw=1.2, label="30s time limit (hit by 0.01% Mono)")
    ax1.set_xticks(x, [s[2] for s in scenarios], fontsize=8.5)
    ax1.set_ylim(0, 36.5)
    ax1.set_xlabel("Period 200 scenario  (teal label = LR true gap vs. Z*)")
    ax1.set_ylabel("Single-step solve time  /  seconds")
    ax1.set_title("Period 200 solve time & true optimality gap", loc="left", fontsize=10.8, weight="bold", pad=12)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.21), ncol=2, frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.5)

    # Right panel: 8-week rolling realized economic profit (Monolithic vs Lagrangian)
    ax2 = fig.add_axes([0.565, 0.265, 0.385, 0.485])
    ax2.grid(axis="x", color=GRID, lw=0.8)

    roll_cases = [
        ("lost_sales", "B4", "B4 (Lost Sales)"),
        ("lost_sales", "B5_G1.0_K1.0", "B5 G1.0 k1.0 (LS)"),
        ("lost_sales", "B5_G1.5_K0.5", "B5 G1.5 k0.5 (LS)"),
        ("backorder", "B4", "B4 (Backorder)"),
        ("backorder", "B5_G1.0_K1.0", "B5 G1.0 k1.0 (BO)"),
    ]
    y = np.arange(len(roll_cases))
    h_bar = 0.34
    p_m, p_l = [], []
    for mode, lbl, _ in roll_cases:
        sub = roll_df[(roll_df.fulfillment_mode == mode) & (roll_df.policy_label == lbl)].set_index("solver")
        p_m.append(float(sub.loc["Monolithic_Gurobi_1pct", "terminal_adjusted_economic_profit"]))
        p_l.append(float(sub.loc["Lagrangian_Serial", "terminal_adjusted_economic_profit"]))

    bm = ax2.barh(y - h_bar / 2, p_m, height=h_bar, color=BLUE, label="Monolithic Gurobi (1% gap)")
    bl = ax2.barh(y + h_bar / 2, p_l, height=h_bar, color=TEAL, label="Lagrangian Serial (pure heuristic recovery)")
    ax2.axvline(5137.67, color=GOLD, ls="--", lw=1.3, label="Best Phase 3B Classical (B1-Flex+R1: $5,138)")

    ax2.bar_label(bm, labels=[f"${v:,.0f}" for v in p_m], padding=4, fontsize=8.0, color=BLUE)
    ax2.bar_label(bl, labels=[f"${v:,.0f}" for v in p_l], padding=4, fontsize=8.0, color=TEAL)

    ax2.set_yticks(y, [c[2] for c in roll_cases], fontsize=8.7)
    ax2.invert_yaxis()
    ax2.set_xlim(4750, 5920)
    ax2.xaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    ax2.set_xlabel("8-week terminal-adjusted economic profit  /  USD")
    ax2.set_title("8-week Engine rollout: realized economic profit", loc="left", fontsize=10.8, weight="bold", pad=12)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.45, -0.21), ncol=1, frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.6)

    save_fig(fig, "03_monolithic_vs_lagrangian_benchmark")


def run_all() -> None:
    F.mkdir(exist_ok=True)
    trace_df = pd.read_csv(F / "01_convergence_traces.csv", float_precision="round_trip")
    shadow_df = pd.read_csv(F / "02_shadow_price_trajectories.csv", float_precision="round_trip")
    duality_df = pd.read_csv(OUT / "duality_and_convergence.csv", float_precision="round_trip")
    bench_df = pd.read_csv(OUT / "period200_decomposition_benchmark.csv", float_precision="round_trip")
    roll_df = pd.read_csv(OUT / "rolling_8w_comparison.csv", float_precision="round_trip")

    fig1_convergence(trace_df)
    fig2_shadow_prices(shadow_df, duality_df)
    fig3_benchmark_and_rolling(bench_df, roll_df)
    print("Generated 3 Phase 6 research figures (PNG + SVG + CSV) in phase6/figures/")


if __name__ == "__main__":
    run_all()
