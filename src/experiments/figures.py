import json
import sys

import numpy as np
import pandas as pd
from matplotlib.legend_handler import HandlerTuple
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from tailfactor.common import RESULTS
from tailfactor.limit import LimitCurve
from tailfactor.style import COLORS, LABELS, MARKERS, SIZE_COLORS, WIDTH, apply_style, finish, letter, plt, reference_line


def table(name):
    return pd.read_csv(RESULTS / f"{name}.csv")


def summary(name):
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def plain_log_axis(ax, ticks, axis="x"):
    getattr(ax, f"set_{axis}scale")("log")
    target = getattr(ax, f"{axis}axis")
    target.set_major_locator(FixedLocator(ticks))
    target.set_minor_locator(NullLocator())
    target.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))


def interval(ax, x, low, high, color, horizontal=False):
    draw = ax.hlines if horizontal else ax.vlines
    draw(x, low, high, color=color, lw=1.3, zorder=2)


COLLAPSE_DFS = (3, 5)


def collapse(method, name, dfs=COLLAPSE_DFS):
    data = table("e1_collapse").query("method == @method")
    fig, axes = plt.subplots(len(dfs), 2, figsize=(WIDTH, 2.3 * len(dfs)), sharey=True, squeeze=False)
    for row, df in zip(axes, dfs):
        block = data[data.df == df]
        for p, rows in block.groupby("p"):
            color = SIZE_COLORS[p]
            rows = rows.sort_values("ratio")
            for ax, x in zip(row, (1 - rows.level, rows.ratio)):
                ax.errorbar(x, rows.psi, yerr=1.96 * rows.se, color=color, marker="o", label=f"{p}")
        grid = np.geomspace(0.08, 10, 120)
        row[1].plot(grid, LimitCurve(df)(grid), color=COLORS["limit"], lw=1.4, zorder=5, label="Limit")
        row[0].set_xscale("log")
        row[0].xaxis.set_minor_locator(NullLocator())
        row[0].invert_xaxis()
        plain_log_axis(row[1], [0.1, 0.25, 0.5, 1, 2, 4, 8])
        row[0].set_ylabel(r"Two-sided coefficient $\Psi$")
        row[0].set_title(f"df = {df:g}: separate curves")
        row[1].set_title(f"df = {df:g}: curves by scaling ratio")
        for ax in row:
            ax.set_ylim(0.48, 1.02)
    axes[-1, 0].set_xlabel(r"Tail probability $1-u$ (more extreme $\rightarrow$)")
    axes[-1, 1].set_xlabel(r"Scaling ratio $\lambda=q(u)/p$")
    letter(axes.ravel())
    handles, labels = axes[0, 1].get_legend_handles_labels()
    order = [i for i, l in enumerate(labels) if l != "Limit"] + [labels.index("Limit")]
    fig.legend([handles[i] for i in order], [f"p = {labels[i]}" if labels[i] != "Limit" else "Limit G(λ)" for i in order],
               ncol=7, loc="upper center", columnspacing=1.2, handlelength=1.5)
    finish(fig, name, (0, 0, 1, 0.94))


def heterogeneous():
    pairs = table("e2_pairs").query("n == 2103")
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 6.2), sharex=True, sharey=True)
    palette, markers = {p: SIZE_COLORS[p] for p in (5, 10, 20, 60)}, {5: "o", 10: "^", 20: "s", 60: "D"}
    for row, df in zip(axes, (3, 5)):
        for ax, vector, title in zip(row, ("known", "estimated"), ("known loadings", "PCA-estimated loadings")):
            ax.plot([0.5, 1], [0.5, 1], color=COLORS["reference"], lw=0.9, zorder=0)
            for p, color in palette.items():
                block = pairs[(pairs.df == df) & (pairs.vector == vector) & (pairs.p == p)]
                ax.scatter(block.predicted, block.observed, s=18 if p <= 10 else 11, color=color, lw=0, marker=markers[p],
                           alpha=0.9 if p < 60 else 0.35, label=f"p = {p}")
            ax.set_title(f"df = {df}, {title}")
    for ax in axes[-1]:
        ax.set_xlabel(r"Predicted $G(\lambda_{ij})$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"Observed $\Psi_{ij}$ (mean of 300 replicates)")
    letter(axes.ravel())
    handles, labels = axes[0, 0].get_legend_handles_labels()
    legend = fig.legend(handles, labels, ncol=4, loc="upper center", markerscale=1.8)
    for handle in legend.legend_handles:
        handle.set_alpha(1)
    finish(fig, "figure_2_heterogeneous", (0, 0, 1, 0.965))


TAILS = ((0.01, "1%"), (0.001, "0.1%"), (0.0001, "0.01%"))


SHIFT = {"raw": 0.93, "oracle": 0.96, "pca_external": 1.04}


def direction_axis(ax, data, value):
    for method in ("raw", "oracle", "pca_external", "loo_internal", "pca_internal"):
        rows = data[data.method == method].sort_values("p")
        ax.errorbar(rows.p * SHIFT.get(method, 1), rows[value], yerr=1.96 * rows[f"{value}_se"], color=COLORS[method],
                    marker=MARKERS[method], label=LABELS[method])


def direction():
    data = table("e3_direction").query("df == 3 and effect == 0.6 and structure == 'dag'")
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 4.9), sharex=True, sharey="row")
    for column, (tail, label) in enumerate(TAILS):
        block = data[np.isclose(data["tail"], tail)]
        direction_axis(axes[0, column], block, "asymmetry")
        direction_axis(axes[1, column], block, "reversal")
        axes[0, column].set_title(f"{label} in each tail")
        axes[1, column].set_title(f"{label} in each tail")
        reference_line(axes[0, column], 0, "No direction" if column == 0 else None, 0.99, False)
        reference_line(axes[1, column], 0.5, "Random order" if column == 0 else None)
        axes[1, column].set_xlabel("Number of assets p")
        plain_log_axis(axes[1, column], [5, 10, 20, 60])
    axes[0, 0].set_ylabel(r"Mean $D_{ij}$ on true edges")
    axes[1, 0].set_ylabel("Fraction reversed by EASE")
    axes[1, 0].set_ylim(-0.03, 1)
    fig.align_ylabels(axes[:, 0])
    letter(axes.ravel())
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=5, loc="upper center", columnspacing=1.2)
    finish(fig, "figure_3_direction", (0, 0, 1, 0.95))


def direction_grid(structure, value, name):
    data = table("e3_direction").query("structure == @structure")
    cells = [(effect, df) for effect in (0.3, 0.6) for df in (3, 5)]
    reference, limits = (0, (-0.45, 0.55)) if value == "asymmetry" else (0.5, (-0.05, 1.05))
    fig, axes = plt.subplots(3, 4, figsize=(WIDTH, 5.4), sharex=True, sharey=True)
    for row, (tail, label) in enumerate(TAILS):
        for column, (effect, df) in enumerate(cells):
            chosen = data[(data.effect == effect) & (data.df == df) & np.isclose(data["tail"], tail)]
            direction_axis(axes[row, column], chosen, value)
            reference_line(axes[row, column], reference)
            axes[row, column].set_ylim(limits)
        axes[row, 0].set_ylabel((r"Mean $D_{ij}$" if value == "asymmetry" else "Fraction reversed") + f"\n{label} tail")
    for column, (effect, df) in enumerate(cells):
        axes[0, column].set_title(f"β = {effect}, df = {df}")
        plain_log_axis(axes[2, column], [5, 10, 20, 60])
        axes[2, column].set_xlabel("Number of assets p")
    fig.align_ylabels(axes[:, 0])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=5, loc="upper center", columnspacing=1.2)
    finish(fig, name, (0, 0, 1, 0.945))


def real_references():
    """Largest delta among the references with Gaussian shocks, without and with the 7 percent limit."""
    keys, volatility = ["p", "pair"], ["gaussian_garch", "gaussian_garch_common"]
    kinds = ("gaussian", "gaussian_correlated", "gaussian_correlated_volatility")
    free = table("e13_references").query("statistic == 'psi'")
    matched = table("e17_references").query("statistic == 'psi' and treatment == 'clipped'")
    factor = table("e18_heavy_factor").query("statistic == 'psi'").set_index(keys)
    names = ["factor", "factor_common", "factor_correlated", "factor_correlated_common"]
    return {"filtered": (free[free.kind.isin(kinds)].groupby(keys).delta.max(), matched.groupby(keys).delta.max()),
            "unfiltered": (factor[volatility + [f"{n}_free" for n in names]].max(axis=1),
                           factor[[f"{n}_clipped" for n in names]].max(axis=1))}


def real_factor():
    prediction, references = table("e4_prediction"), real_references()
    filtered = table("e4_delta").query("variant == 'main' and exponent == 0.35")
    simulation = table("e4_simulation").query("kind == 'student'").set_index(["p", "pair"]).delta
    unfiltered = table("e16_returns").query("statistic == 'psi'")
    panels = (("filtered", filtered, simulation), ("unfiltered", unfiltered, unfiltered.set_index(["p", "pair"]).student_garch))
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 5.6), sharex=True, sharey=True)
    for line, (name, data, student) in zip(axes, panels):
        for ax, pair, method in zip(line, ("pca", "loo"), ("pca_internal", "loo_internal")):
            rows = data[data["pair"] == pair].sort_values("p")
            if name == "filtered":
                limit = prediction.g_quantile if pair == "pca" else prediction.g_loo_quantile
                ax.plot(prediction.p, limit, color=COLORS["limit"], lw=1.2, label=r"Limit $G(\lambda)-1/2$")
            curve = student.xs(pair, level="pair").sort_index()
            ax.plot(curve.index, curve, color=COLORS["oracle"], marker="D", ms=3.5, lw=1, label="Student-t shocks")
            for values, color, marker, label in zip(references[name], ("accent", "accent_light"), ("^", "v"),
                                                    ("unrestricted", "with price limits")):
                curve = values.xs(pair, level="pair").sort_index()
                ax.plot(curve.index, curve, color=COLORS[color], marker=marker, ms=4, lw=1.1,
                        label=f"Largest Gaussian reference, {label}")
            ax.errorbar(rows.p, rows.delta, yerr=(rows.delta - rows.low, rows.high - rows.delta), color=COLORS[method],
                        marker=MARKERS[method], ms=5, ls="", elinewidth=1.5, capsize=3, zorder=5, label="HOSE stocks, 95% interval")
            plain_log_axis(ax, [3, 5, 10, 20, 30])
            plain_log_axis(ax, [0.001, 0.003, 0.01, 0.03, 0.1, 0.3], "y")
            ax.set(xlim=(2.6, 35), ylim=(0.0009, 0.5), title=f"{pair.upper()}, {name} returns")
        line[0].set_ylabel(r"Increase $\Delta(p)$")
    for ax in axes[-1]:
        ax.set_xlabel("Number of stocks p in the group")
    letter(axes.ravel())
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles[-1] = (handles[-1], axes[0, 1].get_legend_handles_labels()[0][-1])
    fig.legend(handles, labels, ncol=2, loc="upper center", columnspacing=1.5, handlelength=3,
               handler_map={tuple: HandlerTuple(ndivide=None)})
    finish(fig, "figure_4_real_factor", (0, 0, 1, 0.89))


def real_sensitivity():
    data = table("e4_delta").query("pair == 'pca'")
    cases = [("main", 0.35, "Main analysis"), ("main", 0.30, "ν = 0.30"), ("main", 0.40, "ν = 0.40"),
             ("returns", 0.35, "Returns, no GARCH"), ("drop_PNJ_DGC", 0.35, "Without PNJ, DGC"),
             ("drop_DGC_POW", 0.35, "Without DGC, POW"),
             ("drop_limit_days", 0.35, "Without limit days")]
    sizes = sorted(data.p.unique())
    fig, axes = plt.subplots(1, len(sizes), figsize=(WIDTH, 2.6), sharey=True)
    for ax, p in zip(axes, sizes):
        for position, (variant, exponent, _) in enumerate(cases):
            row = data[(data.variant == variant) & (data.exponent == exponent) & (data.p == p)].iloc[0]
            color = COLORS["pca_internal"] if position == 0 else COLORS["reference"]
            interval(ax, position, row.low, row.high, color, True)
            ax.plot(row.delta, position, marker="o", color=color)
        ax.axvline(0, color=COLORS["reference"], lw=0.8)
        ax.set_title(f"p = {p}")
        ax.set_xlabel(r"$\Delta(p)$")
    axes[0].set_yticks(range(len(cases)), [label for *_, label in cases])
    axes[0].invert_yaxis()
    finish(fig, "figure_S3_real_sensitivity")


def common_volatility():
    simulation, real = table("e5_simulation"), table("e5_real").query("statistic == 'psi'").set_index("stage")
    null = table("e5_null").set_index("kind")
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.2))
    for form, method, label in (("independent", "accent", "Independent days"), ("persistent", "limit", "AR(1), 0.95")):
        rows = simulation[(simulation.form == form) & (simulation.method == "loo")]
        axes[0].errorbar(rows.strength + (0.004 if form == "persistent" else -0.004), rows.psi, yerr=1.96 * rows.se, color=COLORS[method], marker="s" if form == "independent" else "o",
                         label=label)
    reference_line(axes[0], real.value["before"], f"HOSE residuals: {real.value['before']:.3f}", 0.01)
    reference_line(axes[0], 0.5, "Independence: 0.5", 0.99, False)
    axes[0].set(ylim=(0.49, 0.645), xlabel="Common log-volatility s", ylabel=r"Mean two-sided coefficient $\bar{\Psi}$",
                title="No network, only volatility", xticks=[0, 0.1, 0.2, 0.3, 0.4])
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, 0.95))
    base = simulation[(simulation.method == "loo_adjusted") & (simulation.form == "independent")].set_index("strength")
    entries = [("HOSE, before", real.loc["before"], "data"), ("No network,\nmatched volatility", null.loc["shrunk"], "reference"),
               ("HOSE, after\nadjustment", real.loc["after"], "data")]
    for position, (_, row, color) in enumerate(entries):
        value = row["value"] if "value" in row else row["psi"]
        axes[1].errorbar(value, position, xerr=[[value - row["low"]], [row["high"] - value]], marker="s", capsize=3,
                         color=COLORS[color])
        axes[1].annotate(f"{value:.3f}", (value, position), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)
    value, spread = base.loc[0.0, "psi"], 1.96 * base.loc[0.0, "sd"]
    axes[1].errorbar(value, 3, xerr=spread, marker="s", capsize=3, color=COLORS["reference"])
    axes[1].annotate(f"{value:.3f}", (value, 3), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)
    axes[1].set_yticks(range(4), [label for label, *_ in entries] + ["No network,\nafter adjustment"])
    axes[1].set(ylim=(3.5, -0.6), xlabel=r"Mean two-sided coefficient $\bar{\Psi}$", title="Real level versus no-network level")
    letter(axes)
    finish(fig, "figure_5_common_volatility")


def direction_power():
    data, real = table("e6_calibration"), table("e6_real").query("method == 'loo'")
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 3.0))
    axes[1].sharey(axes[0])
    for ax, strength, title in zip(axes, (0.0, 0.2), ("Power, s = 0", "Power, s = 0.2")):
        for method, key in (("oracle", "oracle"), ("loo", "loo_internal")):
            rows = data[(data.method == method) & (data.strength == strength) & (data.effect > 0)]
            ax.errorbar(rows.effect, rows.power, yerr=1.96 * rows.power_se, color=COLORS[key], marker=MARKERS[key],
                        label=LABELS[key])
        reference_line(ax, 0.8, "80% power")
        ax.set(ylim=(0, 1), xlim=(0.25, 0.85), xticks=[0.3, 0.5, 0.8], xlabel="Edge strength β", title=title)
    axes[0].set_ylabel("Power per true edge")
    axes[1].tick_params(labelleft=False)
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, 0.75))
    beta = np.linspace(0, 1.2, 200)
    axes[2].plot(beta, 0.5 / (1 + beta ** 5), color=COLORS["limit"], label="Limit, df = 5")
    rows = data[(data.method == "oracle") & (data.strength == 0) & (data.effect > 0)]
    axes[2].plot(rows.effect, rows.mean_d, color=COLORS["accent"], marker="^", label="Mean, n = 2,103")
    reference_line(axes[2], real.half_width.median(), f"Median half-width: {real.half_width.median():.2f}", 0.01, False)
    reference_line(axes[2], real.d.abs().max(), f"Largest |D|, HOSE: {real.d.abs().max():.2f}", 0.01, False)
    axes[2].set(ylim=(0, 0.55), xlabel="Edge strength β", ylabel=r"Asymmetry $D_{ij}$", title="Signal and required size")
    axes[2].legend(loc="lower left")
    letter(axes)
    finish(fig, "figure_6_direction_power")


def sector():
    data, expected = table("e7_counts"), summary("e7_summary")["expected_same_sector"]
    measures = (("psi", "Two-sided Ψ", "accent", "s"), ("pearson", "|Pearson|", "limit", "o"),
                ("spearman", "|Spearman|", "data", "^"))
    residuals = (("one_factor", "One factor"), ("volatility_adjusted", "Volatility adjusted"), ("sector_factor", "Sector factor removed"))
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.3), sharey=True)
    for ax, period in zip(axes, ("2018_2023", "2024_2026")):
        for offset, (measure, label, color, marker) in zip((-0.2, 0, 0.2), measures):
            rows = data[(data.period == period) & (data.measure == measure)].set_index("residual").loc[[r for r, _ in residuals]]
            ax.vlines(np.arange(3) + offset, rows.low, rows.high, color=COLORS[color], lw=1.2)
            ax.plot(np.arange(3) + offset, rows["count"], color=COLORS[color], marker=marker, ls="", label=label)
        reference_line(ax, expected, f"Expected by chance: {expected:.1f}", 0.01, False)
        ax.set_xticks(range(3), [label.replace(" ", "\n", 1) for _, label in residuals])
        ax.set(ylim=(0, 52), title=period.replace("_", "–"))
    axes[0].set_ylabel("Within-sector pairs in the top 50")
    letter(axes)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="upper center")
    finish(fig, "figure_S4_sector", (0, 0, 1, 0.94))


def dimension():
    data = table("e8_dimension")
    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    for offset, (method, key) in zip((-1, 0, 1), (("raw", "raw"), ("pca", "pca_internal"), ("loo", "loo_internal"))):
        rows = data[data.method == method]
        ax.vlines(rows.p + offset, rows.low, rows.high, color=COLORS[key], lw=1.2)
        ax.plot(rows.p + offset, rows.spearman, color=COLORS[key], marker=MARKERS[key], label=LABELS[key])
    reference_line(ax, 0)
    ax.set(xticks=[20, 40, 60, 80], ylim=(-0.2, 1), xlabel="Number of stocks p", ylabel="Spearman, EASE position vs loading")
    ax.legend(loc="upper left", ncol=3, columnspacing=0.9)
    finish(fig, "figure_S5_dimension")


FIGURES = {"1": lambda: collapse("pca", "figure_1_collapse"), "S1": lambda: collapse("loo", "figure_S1_collapse_loo"),
           "2": heterogeneous, "3": direction, "S2a": lambda: direction_grid("edge", "asymmetry", "figure_S2a_edge_asymmetry"),
           "S2b": lambda: direction_grid("edge", "reversal", "figure_S2b_edge_reversal"),
           "S6a": lambda: direction_grid("dag", "asymmetry", "figure_S6a_dag_asymmetry"),
           "S6b": lambda: direction_grid("dag", "reversal", "figure_S6b_dag_reversal"), "4": real_factor, "S3": real_sensitivity,
           "5": common_volatility, "6": direction_power, "S4": sector, "S5": dimension}


def main(names):
    apply_style()
    for name in names or FIGURES:
        FIGURES[name]()


if __name__ == "__main__":
    main(sys.argv[1:])
