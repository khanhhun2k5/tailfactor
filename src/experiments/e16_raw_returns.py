"""Every stock analysis repeated on returns that are not filtered by GARCH."""
import numpy as np
import pandas as pd

from experiments import e4_real_factor as e4
from experiments import e5_common_volatility as e5
from experiments import e6_direction_power as e6
from experiments import e7_sector as e7
from experiments import e8_dimension as e8
from experiments import e12_sector_factor as e12
from experiments import e13_reference_checks as e13
from tailfactor import kernels as K
from tailfactor.common import (BLOCK, PROCESSED, SMOKE, Timer, generator, percentile_interval, run_parallel, save_summary,
                          save_table, tail_count)
from tailfactor.data import add_returns, load_panels, read_metadata, read_prices

SEED = 20261216
KINDS = ("gaussian", "gaussian_garch", "gaussian_garch_common", "student_garch")


def fitted_volatility(returns, innovations, means):
    """GARCH volatility of every stock and date, in percentage points."""
    return (100 * returns - means) / innovations


def simulate(kind, calibration, volatility, groups, draw):
    """Panels whose innovations have no volatility of their own, multiplied by the fitted volatility paths."""
    rng = generator(SEED, 1, KINDS.index(kind), draw)
    n, p = volatility.shape
    if kind == "student_garch":
        factor = rng.standard_t(calibration["factor_df"], n)[:, None] * calibration["factor_scale"]
        shocks = rng.standard_t(calibration["df"], (n, p)) * calibration["scale"]
        data = factor * calibration["loadings"] + shocks * calibration["scales"]
    else:
        data = rng.standard_normal((n, p)) @ calibration["root"].T
    if kind == "gaussian_garch_common":
        data = data * np.exp(calibration["strength"] * rng.standard_normal(n))[:, None]
    if kind != "gaussian":
        data = data * volatility
    ones = np.ones(n, dtype=np.int64)
    level = K.off_diagonal_mean(K.psi_matrix(K.loo_residual(data, ones), tail_count(n)))
    return e13.panel_statistics(data, groups, ones), level


def bootstrap(raw, groups, draw):
    n = len(raw)
    return e13.panel_statistics(raw, groups, K.block_weights(n, BLOCK, generator(SEED, 2, draw).random(n // BLOCK + 1)))


def concentration(data, k, share=0.05):
    """Share of all marginal extremes that fall on the busiest dates, and dates with at least one extreme."""
    order = np.argsort(data, axis=0)
    counts = np.bincount(np.r_[order[:k], order[-k:]].ravel(), minlength=len(data))
    busiest = np.sort(counts)[::-1][:int(share * len(data))]
    return dict(busiest_dates_share=busiest.sum() / counts.sum(), dates_with_extremes=int((counts > 0).sum()))


def square_autocorrelation(data, lags=20):
    square = (data - data.mean(axis=0)) ** 2
    square = square - square.mean(axis=0)
    return float(np.mean([(square[l:] * square[:-l]).mean(axis=0) / square.var(axis=0) for l in range(1, lags + 1)]))


def wide_returns(archive):
    metadata = read_metadata()
    main = add_returns(read_prices("hose_ohlcv_long.csv"), metadata.set_index("symbol")["listing_date"])
    extended = add_returns(read_prices("extended_ohlcv_long.csv"))
    added = [s for s in archive["wide_symbols"] if s not in set(archive["symbols"])]
    joint = pd.concat([main, extended[extended["symbol"].isin(added)]])
    wide = joint.pivot(index="time", columns="symbol", values="log_return")
    return 100 * wide.loc[pd.to_datetime(archive["wide_dates"]), archive["wide_symbols"]].to_numpy()


def finite_size(data, archive, calibration, volatility, draws, panels, count, per_size):
    groups = e4.draw_subsets(archive["sectors"], count)
    reduced = {size: members[:per_size] for size, members in groups.items()}
    point = e13.panel_statistics(data, groups, np.ones(len(data), dtype=np.int64))
    boot = e13.differences(np.array(run_parallel(bootstrap, [(data, groups, b) for b in range(draws)], 1)))
    low, high = percentile_interval(boot)
    estimate, rows, levels = e13.differences(point), [], {}
    simulated = {}
    for kind in KINDS:
        results = run_parallel(simulate, [(kind, calibration, volatility, reduced, d) for d in range(panels)], 1)
        simulated[kind] = np.array([r[0] for r in results])
        levels[kind] = float(np.mean([r[1] for r in results]))
    for s, d, q in np.ndindex(estimate.shape):
        row = dict(p=e4.SIZES[s], pair=("pca", "loo")[d], statistic=e13.STATISTICS[q], delta=estimate[s, d, q],
                   low=low[s, d, q], high=high[s, d, q], internal=point[s, 2 * d, q], external=point[s, 2 * d + 1, q])
        for kind, values in simulated.items():
            row[kind] = e13.differences(values)[:, s, d, q].mean()
            row[f"{kind}_external"] = values[:, s, 2 * d + 1, q].mean()
        rows.append(row)
    return pd.DataFrame(rows), levels


def average_level(data, sectors, draws, panels):
    """The analysis of e5.main on another panel."""
    ones = np.ones(len(data), dtype=np.int64)
    residual = K.loo_residual(data, ones)
    shrunk, _, _ = e5.shrunk_dispersion(residual)
    unit = (residual / residual.std(axis=0) / e5.dispersion(residual)[:, None]).ravel()
    df = float(np.clip(e5.stats.t.fit(unit, floc=0)[0], 2.1, 30))
    null = np.array(run_parallel(e5.null_panel, [(residual, shrunk, df, "shrunk", r) for r in range(panels)]))
    point = e5.real_statistics(data, sectors, ones)
    boot = np.array(run_parallel(e5.real_bootstrap, [(data, sectors, b) for b in range(draws)]))
    low, high = percentile_interval(boot)
    return {**{f"{stage}_{name}": [point[s, m], low[s, m], high[s, m]] for s, stage in enumerate(("before", "after"))
               for m, name in enumerate(e5.STATISTICS[:3])},
            "shock_df": df, "reference": [null.mean(), np.quantile(null, 0.025), np.quantile(null, 0.975)]}


def sector_counts(data, archive):
    upper = np.triu_indices(data.shape[1], 1)
    same = archive["sectors"][upper[0]] == archive["sectors"][upper[1]]
    out, dates, tops = {}, archive["dates"], []
    for period, (start, stop) in e7.PERIODS.items():
        window = data[(dates >= start) & (dates <= stop)]
        values = e7.strengths(window, archive["sectors"], np.ones(len(window), dtype=np.int64))
        counts = e7.same_sector_counts(values, same)
        tops.append(e7.top_pairs(values))
        out[period] = {r: dict(zip(e7.MEASURES[:3], counts[i, :3].tolist())) for i, r in enumerate(e7.RESIDUALS)}
    out["shared_one_factor"] = [len(np.intersect1d(tops[0][0, m], tops[1][0, m])) for m in range(3)]
    return out


def sector_factor(data, sectors, draws):
    plan = e12.draw_groups(sectors, 100)
    point = e12.panel_statistics(data, plan, np.ones(len(data), dtype=np.int64)).mean(axis=0)
    boot = np.array(run_parallel(e12.bootstrap, [(data, plan, b) for b in range(draws)], 1)).mean(axis=1)
    low, high = percentile_interval(e12.differences(boot))
    gap = e12.differences(point)
    return pd.DataFrame([dict(design=e12.DESIGNS[d], statistic=e12.STATISTICS[q], before=point[d, 0, q],
                              internal=point[d, 1, q], external=point[d, 2, q], difference=gap[d, 0, q],
                              low=low[d, 0, q], high=high[d, 0, q])
                         for d in range(len(e12.DESIGNS)) for q in (1, 3, 4)])


def main(draws=999, sensitivity_draws=299, panels=200, count=e4.N_SUBSETS, per_size=100, chunks=10, subsets=200):
    archive = load_panels()
    innovations, sectors, symbols = archive["innovations"], archive["sectors"], archive["symbols"]
    data = 100 * archive["returns"]
    means = pd.read_csv(PROCESSED / "garch_main.csv").set_index("symbol").loc[symbols, "mu"].to_numpy()
    volatility = fitted_volatility(archive["returns"], innovations, means)
    k = tail_count(len(data))
    with Timer() as timer:
        summary = {"diagnostics": {name: {**concentration(x, k), "square_autocorrelation": square_autocorrelation(x)}
                                   for name, x in (("returns", data), ("innovations", innovations))}}
        summary["sector_counts"] = sector_counts(data, archive)
        summary["average_level"] = average_level(data, sectors, sensitivity_draws, panels)
        save_summary("e16_summary", summary)
        table, summary["reference_levels"] = finite_size(data, archive, e13.calibrate(innovations), volatility, draws,
                                                         panels, count, per_size)
        save_table(table, "e16_returns")
        save_table(sector_factor(data, sectors, sensitivity_draws), "e16_sector_factor")
        summary["directions"] = {}
        for method in ("raw", "loo"):
            pairs, result = e6.real_family(data, symbols, method, chunks, 1000)
            best = pairs.nsmallest(5, "p_max")[["stock_i", "stock_j", "d", "p_max"]].to_dict("records")
            summary["directions"][method] = {**result, "smallest": best}
        save_summary("e16_summary", summary)
        ordering, summary["ordering"] = e8.analyse(wide_returns(archive), subsets, sensitivity_draws)
        save_table(ordering, "e16_ordering")
    save_summary("e16_summary", {**summary, "seconds": timer.seconds, "draws": draws,
                                 "sensitivity_draws": sensitivity_draws, "panels": panels})


if __name__ == "__main__":
    main(4, 4, 2, 10, 5, 2, 4) if SMOKE else main()
