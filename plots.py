"""Render study results using a headless Matplotlib backend."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save_plots(out, fits, summaries, margins, prices, rankings):
    gammas = [r["gamma"] for r in fits]
    x = list(range(len(gammas)))
    scenarios = list(dict.fromkeys(r["scenario"] for r in summaries))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for ax, (metric, title) in zip(axes.flat, [
        ("total_cost", "Realized test cost"),
        ("shortage_rate", "Immediate shortage rate (%)"),
        ("final_inventory", "Final inventory (units)"),
        ("final_backlog", "Final backlog (units)"),
    ]):
        for scenario in scenarios:
            values = [r[metric] for r in summaries if r["scenario"] == scenario]
            ax.plot(x, [100*v for v in values] if metric == "shortage_rate" else values,
                    marker="o", label=scenario)
        ax.set(title=title, xlabel="Global Gamma", xticks=x, xticklabels=[f"{g:g}" for g in gammas])
        ax.grid(alpha=0.25)
    axes[0, 0].legend()
    fig.savefig(out / "test_performance.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), layout="constrained")
    for key, label in (("objective", "Robust objective"), ("pretest_investment", "Pretest order cost")):
        axes[0].plot(x, [r[key] for r in fits], marker="o", label=label)
    axes[0].set(xlabel="Global Gamma", xticks=x, xticklabels=[f"{g:g}" for g in gammas])
    axes[0].legend()
    axes[1].bar(range(len(margins)), [r["mean_unmet_reduction"] for r in margins], alpha=0.65)
    axes[1].set(ylabel="Mean unmet units saved", xlabel="Adjacent Gamma interval",
                xticks=range(len(margins)),
                xticklabels=[f"{r['gamma_from']:g}–{r['gamma_to']:g}" for r in margins])
    efficiency_ax = axes[1].twinx()
    observed = [(i, r["units_saved_per_objective_cost"]) for i, r in enumerate(margins)
                if r["units_saved_per_objective_cost"] is not None]
    efficiency_ax.plot([i for i, _ in observed], [v for _, v in observed], "o-", color="tab:red")
    efficiency_ax.set_ylabel("Units saved per added objective cost", color="tab:red")
    fig.savefig(out / "gamma_tradeoff.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for resource in ("warehouse", "budget"):
        rows = [r for r in prices if r["resource"] == resource]
        axes[0].plot([r["week"] for r in rows], [r["marginal_saving"] for r in rows],
                     marker=".", label=resource)
    axes[0].set(xlabel="Week", ylabel="Marginal objective saving per resource unit",
                title=f"Fixed-switch prices at Gamma {prices[0]['gamma']:g}")
    axes[0].legend()
    axes[1].barh([r["sku"] for r in rankings[::-1]], [r["score"] for r in rankings[::-1]])
    axes[1].set(xlabel="Priority score", title="SKU service priority")
    fig.savefig(out / "resource_priority.png", dpi=160)
    plt.close(fig)


def save_diagnostic_plots(out, utilization, shortage_totals, sensitivity):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, layout="constrained")
    for col, resource in enumerate(("budget", "warehouse")):
        top, bottom = axes[:, col]
        for gamma, color in [(0, "tab:blue"), (1, "tab:orange")]:
            rows = [r for r in utilization if r["resource"] == resource and r["gamma"] == gamma]
            weeks = [r["week"] for r in rows]
            top.plot(weeks, [100*r["nominal_utilization"] for r in rows], color=color,
                     label=f"Γ={gamma} planned")
            if resource == "warehouse":
                top.plot(weeks, [100*r["actual_utilization"] for r in rows], "--", color=color,
                         label=f"Γ={gamma} realized")
            bottom.plot(weeks, [r["marginal_saving"] for r in rows], ".-", color=color,
                        label=f"Γ={gamma}")
        top.axhline(100, color="0.4", linestyle=":", label="Limit")
        top.set(title=resource.capitalize(), ylabel="Utilization (%)")
        bottom.set(xlabel="Week", ylabel="Marginal saving (−Pi)")
        top.legend(ncol=2, fontsize=8)
        bottom.legend()
        test_week = next(r["week"] for r in rows if r["phase"] == "test")
        for ax in (top, bottom):
            ax.axvline(test_week - 0.5, color="0.55", linestyle=":")
            ax.grid(alpha=0.2)
    fig.savefig(out / "resource_utilization.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    actual = [r for r in sensitivity if r["scenario"] == "actual"]
    for ax, (metric, title, scale) in zip(axes.flat, [
        ("shortage_rate", "Realized shortage rate (%)", 100),
        ("total_cost", "Realized test cost", 1),
        ("budget_mean_marginal_saving", "Budget mean marginal saving (−Pi)", 1),
        ("warehouse_mean_marginal_saving", "Warehouse mean marginal saving (−Pi)", 1),
    ]):
        for gamma in (0, 1):
            rows = [r for r in actual if r["gamma"] == gamma]
            multiples = [r["budget_multiplier"] for r in rows]
            ax.plot(multiples, [scale*r[metric] for r in rows], marker="o", label=f"Γ={gamma}")
        ax.set(title=title, xlabel="Weekly budget multiplier", xticks=multiples,
               xticklabels=[f"{m:g}×" for m in multiples])
        ax.grid(alpha=0.2)
    axes[0, 0].legend()
    fig.savefig(out / "budget_sensitivity.png", dpi=160)
    plt.close(fig)

    actual = [r for r in shortage_totals if r["scenario"] == "actual" and r["segment"] != "all"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, (metric, title) in zip(axes, [
        ("unmet", "New unmet units"), ("final_backlog", "Backlog at segment close"),
    ]):
        for gamma, offset in [(0, -0.18), (1, 0.18)]:
            ax.bar([i + offset for i in range(len(actual))],
                   [r[f"gamma{gamma}_{metric}"] for r in actual], width=0.34, label=f"Γ={gamma}")
        ax.set(title=title, ylabel="Units", xticks=range(len(actual)),
               xticklabels=[f"Weeks {r['start_week']}–{r['end_week']}" for r in actual])
        ax.legend()
    fig.savefig(out / "shortage_structure.png", dpi=160)
    plt.close(fig)
