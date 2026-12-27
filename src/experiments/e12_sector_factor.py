from itertools import combinations

import numpy as np
import pandas as pd
from numba import njit, prange

from experiments import e4_real_factor as e4
from tailfactor import fast
from tailfactor import kernels as K
from tailfactor.common import (BLOCK, SMOKE, Timer, generator, percentile_interval, run_parallel, save_summary, save_table)
from tailfactor.data import load_panels, sector_counts

SEED = 20261212
MINIMUM_SECTOR = 8
SIZES = (3, 4, 5)
DESIGNS = (*(f"group_{p}" for p in SIZES), "whole_sector")
METHODS = ("none", "loo_internal", "mean_external", "pca_internal", "pca_external", "true_factor")
STATISTICS = ("psi_030", "psi_035", "psi_040", "pearson", "share_negative")
PAIRS = {"loo": ("loo_internal", "mean_external"), "pca": ("pca_internal", "pca_external")}


@njit(cache=True)
def regression_row(moment, target, proxy):
    """Weights of the residual of one asset regressed on the combination `proxy` of the rows."""
    image = moment @ proxy
    row = -(image[target] / (proxy @ image)) * proxy
    row[target] += 1.0
    return row


@njit(cache=True)
def member_mean(size, members):
    proxy = np.zeros(size)
    proxy[members] = 1 / members.size
    return proxy


@njit(cache=True)
def leading_combination(moment, members):
    proxy = np.zeros(moment.shape[0])
    proxy[members] = fast.leading_vector(fast.submatrix(moment, members))
    return proxy


@njit(cache=True)
def residual_maps(moment, stocks, members, whole_sector, has_truth):
    """One linear map per method. Rows 0..stocks-1 are the sector; an optional last row is the true factor."""
    p, size = members.size, moment.shape[0]
    maps = np.full((len(METHODS), p, size), np.nan)
    outside = np.ones(stocks, np.bool_)
    outside[members] = False
    others, everyone = np.flatnonzero(outside), np.arange(stocks)
    truth = np.zeros(size)
    truth[-1] = 1.0
    if not whole_sector:
        inner, outer = leading_combination(moment, members), leading_combination(moment, others)
    for a in range(p):
        maps[0, a] = 0.0
        maps[0, a, members[a]] = 1.0
        peers = everyone if whole_sector else members
        maps[1, a] = regression_row(moment, members[a], member_mean(size, peers[peers != members[a]]))
        maps[2, a] = regression_row(moment, members[a], member_mean(size, others))
        if not whole_sector:
            maps[3, a] = regression_row(moment, members[a], inner)
            maps[4, a] = regression_row(moment, members[a], outer)
        if has_truth:
            maps[5, a] = regression_row(moment, members[a], truth)
    return maps


@njit(cache=True)
def map_statistics(data, moment, weights, mapping, ks, out):
    fast.mean_coefficient(mapping @ data, weights, ks, out[:ks.size])
    covariance, p = mapping @ moment @ mapping.T, mapping.shape[0]
    total, negative = 0.0, 0
    for a in range(p):
        for b in range(a + 1, p):
            value = covariance[a, b] / np.sqrt(covariance[a, a] * covariance[b, b])
            total += value
            negative += value < 0
    out[ks.size] = 2 * total / (p * (p - 1))
    out[ks.size + 1] = 2 * negative / (p * (p - 1))


@njit(cache=True, parallel=True)
def design_statistics(data, moment, weights, stocks, groups, whole_sector, has_truth, ks):
    out = np.full((groups.shape[0], len(METHODS), len(STATISTICS)), np.nan)
    for g in prange(groups.shape[0]):
        maps = residual_maps(moment, stocks, groups[g], whole_sector, has_truth)
        for m in range(len(METHODS)):
            if not np.isnan(maps[m, 0, 0]):
                map_statistics(data, moment, weights, maps[m], ks, out[g, m])
    return out


@njit(cache=True)
def sector_rows(data, moment, weights, inside, outside):
    """Standardized sector returns after removing the first principal component of all other sectors."""
    vector = fast.leading_vector(fast.submatrix(moment, outside))
    score, total = fast.combine(data, outside, vector), weights.sum()
    variance, rows = (weights * score * score).sum(), np.empty((inside.size, data.shape[1]))
    for a in range(inside.size):
        rows[a] = data[inside[a]] - (weights * score * data[inside[a]]).sum() / variance * score
        rows[a] /= np.sqrt((weights * rows[a] ** 2).sum() / total)
    return rows


def large_sectors(sectors):
    names, counts = sector_counts(sectors)
    return [name for name in names[np.argsort(-counts, kind="stable")] if (sectors == name).sum() >= MINIMUM_SECTOR]


def draw_groups(sectors, count):
    """For each large sector: its stocks and, for each design, groups of positions within the sector."""
    plan = {}
    for s, name in enumerate(large_sectors(sectors)):
        inside, groups = np.flatnonzero(sectors == name), {}
        for design, size in zip(DESIGNS, SIZES):
            every = np.array(list(combinations(range(len(inside)), size)))
            chosen = generator(SEED, 1, s, size).permutation(len(every))[:count]
            groups[design] = every[np.sort(chosen)]
        groups["whole_sector"] = np.array(list(combinations(range(len(inside)), 2)))
        plan[name] = (inside, groups)
    return plan


def panel_statistics(raw, plan, weights, truth=None):
    """Array of sectors x designs x methods x statistics, averaged over groups."""
    data, moment, active = fast.prepare(np.ascontiguousarray(raw.T), weights)
    ks = np.floor(weights.sum() ** np.array(e4.EXPONENTS)).astype(np.int64)
    out = np.empty((len(plan), len(DESIGNS), len(METHODS), len(STATISTICS)))
    for s, (inside, groups) in enumerate(plan.values()):
        rows = sector_rows(data, moment, active, inside, np.setdiff1d(np.arange(raw.shape[1]), inside))
        if truth is not None:
            rows = np.vstack([rows, truth[weights > 0, s]])
        rows = rows - (rows @ active / active.sum())[:, None]
        local = rows * active @ rows.T / active.sum()
        for d, (design, members) in enumerate(groups.items()):
            out[s, d] = design_statistics(rows, local, active, len(inside), members, design == "whole_sector",
                                          truth is not None, ks).mean(axis=0)
    return out


def bootstrap(raw, plan, draw):
    n = len(raw)
    return panel_statistics(raw, plan, K.block_weights(n, BLOCK, generator(SEED, 2, draw).random(n // BLOCK + 1)))


def one_factor_loadings(correlation, iterations=2000):
    """Principal-axis estimate of a one-factor model for a correlation matrix."""
    communality = np.full(len(correlation), 0.5)
    for _ in range(iterations):
        reduced = correlation.copy()
        np.fill_diagonal(reduced, communality)
        values, vectors = np.linalg.eigh(reduced)
        loading = vectors[:, -1] * np.sqrt(values[-1])
        updated = np.clip(loading ** 2, 0, 0.98)
        if np.abs(updated - communality).max() < 1e-10:
            break
        communality = updated
    return loading * np.sign(loading.sum())


def calibrate(raw, plan):
    base = e4.calibrate(raw)
    weights = np.ones(len(raw), dtype=np.int64)
    data, moment, active = fast.prepare(np.ascontiguousarray(raw.T), weights)
    exposure = np.zeros((raw.shape[1], len(plan)))
    for s, (inside, _) in enumerate(plan.values()):
        rows = sector_rows(data, moment, active, inside, np.setdiff1d(np.arange(raw.shape[1]), inside))
        exposure[inside, s] = one_factor_loadings(rows @ rows.T / len(raw))
    return {**{key: base[key] for key in ("df", "factor_df", "factor_scale", "loadings", "scales")}, "exposure": exposure}


def unit_student(rng, df, shape):
    return rng.standard_t(df, shape) * np.sqrt((df - 2) / df)


def simulate(kind, calibration, plan, n, draw):
    """Market and sector factors are Student-t in both kinds; only the idiosyncratic shocks change."""
    rng = generator(SEED, 3, draw)
    exposure, scales = calibration["exposure"], calibration["scales"]
    market = rng.standard_t(calibration["factor_df"], n) * calibration["factor_scale"]
    truth = unit_student(rng, calibration["df"], (n, exposure.shape[1]))
    shape = (n, len(scales))
    shocks = unit_student(rng, calibration["df"], shape) if kind == "student" else rng.standard_normal(shape)
    own = np.sqrt(1 - (exposure ** 2).sum(axis=1))
    raw = market[:, None] * calibration["loadings"] + (truth @ exposure.T + shocks * own) * scales
    return panel_statistics(raw, plan, np.ones(n, dtype=np.int64), truth)


def differences(values):
    return np.stack([values[..., METHODS.index(a), :] - values[..., METHODS.index(b), :] for a, b in PAIRS.values()], axis=-2)


def tabulate(point, boot, simulated, labels, first):
    """Rows for every design, method (or pair) and statistic; the last sector entry is the equal-weight average."""
    low, high = percentile_interval(boot)
    rows = []
    for index in np.ndindex(point.shape):
        s, d, m, q = index
        if np.isnan(point[index]) and np.isnan(simulated["student"][(0, *index)]):
            continue
        rows.append({"sector": labels[s], "design": DESIGNS[d], first[0]: first[1][m], "statistic": STATISTICS[q],
                     "value": point[index], "low": low[index], "high": high[index],
                     **{kind: values[(slice(None), *index)].mean() for kind, values in simulated.items()},
                     **{f"{kind}_se": values[(slice(None), *index)].std(ddof=1) / np.sqrt(len(values))
                        for kind, values in simulated.items()}})
    return pd.DataFrame(rows)


def with_average(values, axis):
    return np.concatenate([values, values.mean(axis=axis, keepdims=True)], axis=axis)


def main(count=100, draws=999, panels=200):
    archive = load_panels()
    raw, sectors = archive["innovations"], archive["sectors"]
    n = len(raw)
    with Timer() as timer:
        plan = draw_groups(sectors, count)
        point = with_average(panel_statistics(raw, plan, np.ones(n, dtype=np.int64)), 0)
        calibration = calibrate(raw, plan)
        simulated = {kind: with_average(np.array(run_parallel(simulate, [(kind, calibration, plan, n, d)
                                                                         for d in range(panels)], 1)), 1)
                     for kind in ("student", "gaussian")}
        boot = with_average(np.array(run_parallel(bootstrap, [(raw, plan, b) for b in range(draws)], 1)), 1)
        labels = [*plan, "average"]
        save_table(tabulate(point, boot, simulated, labels, ("method", METHODS)), "e12_levels")
        save_table(tabulate(differences(point), differences(boot), {k: differences(v) for k, v in simulated.items()},
                            labels, ("pair", tuple(PAIRS))), "e12_differences")
    exposure = calibration["exposure"]
    save_summary("e12_summary", {
        "seconds": timer.seconds, "draws": draws, "panels": panels,
        "sectors": {name: {"stocks": len(inside), "groups": {d: len(g) for d, g in groups.items()},
                           "mean_loading": exposure[inside, s].mean(), "loading_range": [exposure[inside, s].min(),
                                                                                        exposure[inside, s].max()]}
                    for s, (name, (inside, groups)) in enumerate(plan.items())}})


if __name__ == "__main__":
    main(4, 6, 3) if SMOKE else main()
