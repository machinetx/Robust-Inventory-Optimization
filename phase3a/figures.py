"""Rebuild static research figures directly from analytical and frozen inputs."""

from dataclasses import replace
from statistics import NormalDist
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter, PercentFormatter
import pandas as pd
import numpy as np
from src.policies import propose
from src.policies.statistics import reference_batch, protection_samples
from .study import setup, context_at, config, OUT, SPEC, NAMES, table

F = OUT / "figures"
INK = "#142F46"
MUTE = "#52697B"
GRID = "#DAE4E9"
BLUE = "#155FBC"
GOLD = "#BC5A13"
TEAL = "#00816F"
PLUM = "#854697"
COLORS = [BLUE, GOLD, PLUM, TEAL]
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
        "svg.hashsalt": "ieor-phase-3a",
        "axes.labelpad": 7,
    }
)


def page(no, title, sub, note):
    fig = plt.figure(figsize=(13.6, 8.3), facecolor="white")
    fig.text(
        0.058,
        0.944,
        f"INVENTORY CONTROL     /     PHASE 3A                                     FIG.  {no:02d}",
        color=TEAL,
        fontsize=10,
        weight="bold",
    )
    fig.text(0.058, 0.878, title, fontsize=23, weight="bold")
    fig.text(0.058, 0.835, sub, fontsize=12, color=MUTE, parse_math=False)
    fig.add_artist(Line2D([0.058, 0.95], [0.075, 0.075], color=GRID, lw=1))
    fig.text(0.058, 0.038, note, color=MUTE, fontsize=10)
    return fig


def out(fig, stem):
    fig.savefig(F / (stem + ".png"), dpi=180)
    fig.savefig(F / (stem + ".svg"), metadata={"Date": None})
    plt.close(fig)


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.tick_params(pad=6)


def response(ctx):
    k = ctx.sku_ids[0]
    c = replace(
        ctx,
        **{
            f: getattr(ctx, f)[:1]
            for f in (
                "sku_ids",
                "historical_observed_sales",
                "historical_known_prices",
                "historical_mean",
                "historical_std",
                "historical_quantiles",
                "product_parameters",
                "current_inventory",
                "current_backorders",
                "inventory_position",
            )
        },
    )
    data = []
    for ip in range(-80, 551):
        state = replace(
            c,
            current_inventory=(max(ip, 0),),
            current_backorders=(max(-ip, 0),),
            inventory_position=(ip,),
        )
        for name in NAMES:
            x = propose(state, config(name))[0]
            data.append(
                dict(
                    sku_id=k,
                    policy=name,
                    ip=ip,
                    raw=x.raw_order_quantity,
                    legal=x.proposed_quantity,
                    moq=x.minimum_order_quantity,
                    trigger=x.reorder_point,
                    target=x.target_inventory,
                    fixed_batch=x.fixed_legal_batch,
                )
            )
    table("figures/01_response", data)
    df = pd.DataFrame(data)
    fig = page(
        1,
        "How inventory position changes an order",
        f"{k}    /    period {ctx.period} inputs    /    95% target quantile    /    MOQ {data[0]['moq']} units    /    pack of 1",
        "Solid lines show SKU-level quantities. Dashes show theoretical orders. The shaded ranges identify MOQ increases. Axes vary by policy.",
    )
    labels = [
        "Normal base-stock",
        "Periodic (s, Q)",
        "Periodic (s, S)",
        "Empirical base-stock",
    ]
    for i, name in enumerate(NAMES):
        y = df[df.policy == name]
        row = y.iloc[0]
        ax = fig.add_axes(
            [0.08 + 0.473 * (i % 2), 0.174 + 0.35 * (1 - i // 2), 0.39, 0.225]
        )
        style(ax)
        color = COLORS[i]
        ax.set_title(
            name + "    " + labels[i],
            color=color,
            fontsize=12,
            loc="left",
            weight="bold",
            pad=12,
        )
        marker = row.trigger if i in (1, 2) else row.target
        label = [
            f"S = {marker:.1f}",
            f"s = {marker:.1f}    Q = {row.fixed_batch:,.0f}",
            f"s = {marker:.1f}    S = {row.target:,.1f}",
            f"S = {marker:.0f}",
        ][i]
        ax.set_title(label, color=INK, loc="right", fontsize=10, pad=12)
        ax.axvline(marker, ls=(0, (2, 3)), color=MUTE, lw=1.1)
        ax.plot(y.ip, y.legal, color=color, lw=3, drawstyle="steps-post")
        ax.plot(y.ip, y.raw, color=INK, lw=1.1, ls=(0, (4, 4)))
        if i in (0, 3):
            ax.axvspan(marker - row.moq, marker, color="#F6D583", alpha=0.43)
            ax.annotate(
                "MOQ",
                xy=(marker - 18, 38),
                xytext=(marker + 42, 160),
                color=INK,
                weight="bold",
                ha="center",
                arrowprops=dict(arrowstyle="->", color=INK),
            )
        ax.set_xlim(-80, 550)
        ax.set_xticks([-50, 0, 100, 200, 300, 400, 500])
        ax.set_ylim(-0.025 * y.legal.max(), 1.12 * y.legal.max())
        if i >= 2:
            ax.set_xlabel("Inventory position  /  units")
        if i % 2 == 0:
            ax.set_ylabel("Order  /  units")
    out(fig, "01_response")


def eoq():
    fixed, d, h = 50, 100, 1
    q = reference_batch(fixed, d, h, 1)[0]
    xs = np.arange(25, 301)
    order = fixed * d / xs
    holding = h * xs / 2
    total = order + holding
    table(
        "figures/02_eoq",
        dict(quantity=xs, ordering=order, holding=holding, total=total, optimum=q),
    )
    fig = page(
        2,
        "The cost trade-off behind EOQ",
        "Analytical case 2    /    100 units per week    /    $50 per order    /    $1 per unit per week in holding cost",
        "Steady deterministic demand, instantaneous replenishment and no shortages. Unit procurement cost is constant and excluded.",
    )
    ax = fig.add_axes([0.095, 0.18, 0.575, 0.55])
    style(ax)
    ax.plot(xs, total, color=INK, lw=3.1, label="Total relevant cost")
    ax.plot(xs, order, color=GOLD, lw=2.6, label="Ordering cost")
    ax.plot(xs, holding, color=TEAL, lw=2.6, label="Holding cost")
    ax.axvline(q, color=MUTE, ls="--", lw=1)
    ax.scatter([q, q], [100, 50], s=70, c=[INK, TEAL], edgecolors="white", zorder=5)
    ax.annotate(
        "Minimum",
        xy=(q, 100),
        xytext=(125, 150),
        weight="bold",
        arrowprops=dict(arrowstyle="->", color=INK),
    )
    ax.legend(
        loc="lower left",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(-0.015, 1.015),
        borderaxespad=0,
    )
    ax.set(
        xlim=(25, 300),
        ylim=(0, 225),
        xlabel="Lot size Q  /  units per order",
        ylabel="Relevant cost  /  USD per week",
    )
    ax.set_xticks([25, 50, 100, 150, 200, 250, 300])
    ax.set_yticks([0, 50, 100, 150, 200])
    fig.text(0.73, 0.685, "CONTINUOUS OPTIMUM", fontsize=11, color=MUTE, weight="bold")
    fig.text(0.73, 0.59, f"{q:.0f} units", fontsize=29, weight="bold")
    fig.text(0.73, 0.52, r"$Q^*=\sqrt{2K\mu/h}$", fontsize=18)
    for yy, key, val, color in [
        (0.4, "Ordering", "$50", GOLD),
        (0.34, "Holding", "$50", TEAL),
        (0.25, "Total per week", "$100", INK),
    ]:
        fig.text(0.73, yy, key, fontsize=12, color=color)
        fig.text(0.94, yy, val, fontsize=14, color=color, ha="right", weight="bold")
    fig.add_artist(Line2D([0.73, 0.94], [0.305, 0.305], color=GRID))
    out(fig, "02_eoq")


def distributions(c):
    sku = c.sku_ids[0]
    path = OUT / "empirical_quantile_diagnostics.csv"
    df = pd.read_csv(path, float_precision="round_trip")
    grid = df[(df.sku_id == sku) & (df.period == c.period)]
    chosen = grid.loc[grid.alpha == SPEC["alpha"]].iloc[0]
    y = protection_samples(
        c.historical_observed_sales[0], int(chosen.protection_period)
    )
    table(
        "figures/03_samples",
        [
            dict(
                start=c.history_window_start + j,
                end=c.history_window_start + j + 1,
                total=n,
            )
            for j, n in enumerate(y)
        ],
    )
    table("figures/03_targets", grid)
    xs = np.unique(np.r_[np.arange(80, 501), y])
    dx = {"demand": xs, "empirical": [sum(a <= v for a in y) / len(y) for v in xs]}
    for name, m, s in [
        ("iid_normal", chosen.iid_mean, chosen.iid_std),
        ("aggregate_normal", chosen.aggregate_mean, chosen.aggregate_std),
    ]:
        normal = NormalDist(m, s)
        dx[name] = [normal.cdf(v) for v in xs]
    table("figures/03_cdf", dx)
    fig = page(
        3,
        "Two-week sales and the upper tail",
        f"{sku}    /    training weeks {c.history_window_start}–{c.history_window_end}    /    23 overlapping two-week totals",
        "The empirical CDF uses observed sales. Each pair of adjacent windows shares one week. Nearest-rank targets at 97.5% and 99% coincide.",
    )
    ax = fig.add_axes([0.095, 0.18, 0.497, 0.545])
    style(ax)
    ax.step(xs, dx["empirical"], where="post", color=TEAL, lw=2.6, label="Empirical")
    ax.plot(xs, dx["iid_normal"], lw=2.1, color=BLUE, label="Weekly IID")
    ax.plot(
        xs,
        dx["aggregate_normal"],
        lw=2.1,
        ls="--",
        color=PLUM,
        label="Normal on totals",
    )
    ax.axhline(0.95, color=MUTE, lw=1, linestyle=":")
    for x, color in [
        (chosen.iid_normal, BLUE),
        (chosen.aggregate_normal, PLUM),
        (chosen.empirical_target, TEAL),
    ]:
        ax.scatter(x, 0.95, s=48, color=color, edgecolor="white", zorder=5)
    ax.plot(y, [0.012] * len(y), "|", color=TEAL, ms=9)
    ax.set(
        ylabel="Cumulative probability",
        xlabel="Two-week observed sales  /  units",
        xlim=(80, 500),
        ylim=(0, 1.035),
    )
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.legend(
        ncol=3,
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.015),
        columnspacing=1.45,
    )
    a = fig.add_axes([0.628, 0.164, 0.33, 0.602])
    a.set(xlim=(0, 1), ylim=(0, 1))
    a.axis("off")
    a.text(0.01, 0.956, "TARGET INVENTORY   /   UNITS", weight="bold", fontsize=11)
    col = [0.01, 0.295, 0.525, 0.765, 0.98]
    for i, (txt, color) in enumerate(
        zip(
            ["Level", "Rank", "IID", "Totals", "Empirical"],
            [MUTE, MUTE, BLUE, PLUM, TEAL],
        )
    ):
        a.text(
            col[i], 0.83, txt, color=color, weight="bold", ha="right" if i else "left"
        )
    for j, r in enumerate(grid.itertuples()):
        yy = 0.725 - 0.103 * j
        if r.alpha == SPEC["alpha"]:
            a.axhspan(yy - 0.03, yy + 0.061, color="#DFF3EE", zorder=0)
        for i, txt in enumerate(
            [
                f"{100 * r.alpha:g}%",
                str(r.quantile_rank),
                f"{r.iid_normal:.1f}",
                f"{r.aggregate_normal:.1f}",
                f"{r.empirical_target:.0f}",
            ]
        ):
            a.text(
                col[i],
                yy,
                txt,
                ha="right" if i else "left",
                fontsize=11,
                weight="bold" if j == 3 else "normal",
            )
    a.text(
        0.01,
        0.04,
        "IID uses weekly moments. Totals uses the same\n23 observations as the empirical target.",
        color=MUTE,
        linespacing=1.55,
    )
    out(fig, "03_cdf")


def sku_chart(c):
    df = (
        pd.read_csv(OUT / "policy_comparison.csv")
        .query("period==@c.period")
        .reset_index(drop=True)
    )
    table("figures/04_proposals", df[["sku_id", *NAMES]])
    fig = page(
        4,
        "Proposed orders across the 12 frozen SKUs",
        "Period 200    /    common post-receipt stock    /    95% target quantile    /    units after SKU-level rounding",
        "Each panel has its own scale. Orders are requests before shared-resource allocation. The chart does not show fulfilled sales or profits.",
    )
    for j, (left, width, pair, xmax, step) in enumerate(
        [
            (0.152, 0.347, ("B0", "B3"), 450, 100),
            (0.59, 0.353, ("B1", "B2"), 4600, 1000),
        ]
    ):
        ax = fig.add_axes([left, 0.148, width, 0.586])
        ax.set_xlim(0, xmax)
        ax.set_ylim(-0.5, len(df) - 0.5)
        ax.invert_yaxis()
        ax.grid(axis="x", color=GRID)
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.set_xticks(np.arange(0, xmax, step))
        ax.tick_params(pad=8)
        ax.set_yticks(range(len(df)), df.sku_id if not j else [""] * len(df))
        for i in range(0, len(df), 2):
            ax.axhspan(i - 0.5, i + 0.5, color="#F3F7FA", zorder=-3)
        for dx, name in zip((-0.17, 0.17), pair):
            color = COLORS[NAMES.index(name)]
            bars = ax.barh(
                np.arange(len(df)) + dx,
                df[name],
                height=0.27,
                color=color,
                label={
                    "B0": "B0  Normal",
                    "B1": "B1  Fixed batch",
                    "B2": "B2  Dual threshold",
                    "B3": "B3  Empirical",
                }[name],
            )
            ax.bar_label(
                bars,
                labels=[f"{int(v):,}" for v in df[name]],
                padding=4,
                color=INK,
                fontsize=8.7,
            )
        ax.legend(
            loc="lower left",
            bbox_to_anchor=(-0.02, 1.02),
            ncol=2,
            frameon=False,
            fontsize=11,
        )
    out(fig, "04_proposals")


if __name__ == "__main__":
    F.mkdir(exist_ok=True)
    case, history, initial = setup()
    c = context_at(case, history, initial, initial.period)
    response(c)
    eoq()
    distributions(c)
    sku_chart(c)
