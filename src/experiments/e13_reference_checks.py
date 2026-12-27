import json
import sys

import numpy as np
import pandas as pd
from numba import njit, prange

from experiments import e4_real_factor as e4
from experiments.e12_sector_factor import unit_student
from tailfactor import fast
from tailfactor import kernels as K
from tailfactor.common import (BLOCK, ROOT, Timer, generator, percentile_interval, run_parallel, save_summary,
                          save_table, tail_count)
from tailfactor.data import load_panels

SEED = 20261213
KINDS = ("gaussian", "gaussian_correlated", "gaussian_correlated_volatility", "student", "student_volatility",
         "student_correlated")
STATISTICS = ("psi", "overlap")


@njit(cache=True)
def tail_overlap(residual, weights, k):
    """Average over ordered pairs of the share of one asset's 2k extremes that are extremes of the other."""
    p, n = residual.shape
    order, ordered = np.empty(n, np.int32), np.empty(n)
    keys, starts = np.empty(n, np.int32), np.empty(2 * n + 1, np.int32)
    total, square = np.zeros(n), np.zeros(n)
    for j in range(p):
        fast.sort_values(residual[j], order, ordered, keys, starts)
        for side in range(2):
            remaining, position = k, 0
            while remaining > 0:
                row = order[position] if side == 0 else order[n - 1 - position]
                share = min(weights[row], remaining) / weights[row]
                total[row] += share
                square[row] += share * share
                remaining -= min(weights[row], remaining)
                position += 1
    return (weights * (total * total - square)).sum() / (2 * k * p * (p - 1))


@njit(cache=True)
def regression_slopes(moment, members, others, combination):
    outer, slopes = fast.submatrix(moment, others), np.zeros(members.size)
    variance = 0.0
    for a in range(others.size):
        for b in range(others.size):
            variance += combination[a] * outer[a, b] * combination[b]
    for a in range(members.size):
        for b in range(others.size):
            slopes[a] += moment[members[a], others[b]] * combination[b] / variance
    return slopes


@njit(cache=True, parallel=True)
def group_statistics(data, moment, weights, groups, k):
    """Groups x methods x statistics; methods follow e4.METHODS and residuals follow fast.group_means."""
    out, ks, p = np.empty((groups.shape[0], 4, 2)), np.array([k]), groups.shape[1]
    for g in prange(groups.shape[0]):
        members = groups[g]
        outside = np.ones(data.shape[0], np.bool_)
        outside[members] = False
        others, unit = np.flatnonzero(outside), np.ones(p)
        inner, residual = fast.submatrix(moment, members), np.empty((p, data.shape[1]))
        rows = inner.sum(axis=1)
        for m in range(4):
            scale = unit
            if m == 0:
                slopes = fast.leading_vector(inner)
                score = fast.combine(data, members, slopes)
            elif m == 2:
                own = np.diag(inner)
                slopes = (rows - own) / (rows.sum() - 2 * rows + own)
                scale, score = 1 + slopes, fast.combine(data, members, unit)
            else:
                combination = np.full(others.size, 1 / others.size)
                if m == 1:
                    combination = fast.leading_vector(fast.submatrix(moment, others))
                slopes = regression_slopes(moment, members, others, combination)
                score = fast.combine(data, others, combination)
            fast.subtract(data, members, scale, slopes, score, residual)
            fast.mean_coefficient(residual, weights, ks, out[g, m, :1])
            out[g, m, 1] = tail_overlap(residual, weights, k)
    return out


def panel_statistics(raw, groups, weights):
    data, moment, active = fast.prepare(np.ascontiguousarray(raw.T), weights)
    k = tail_count(weights.sum())
    return np.stack([group_statistics(data, moment, active, members, k).mean(axis=0) for members in groups.values()])


def bootstrap(raw, groups, draw):
    n = len(raw)
    return panel_statistics(raw, groups, K.block_weights(n, BLOCK, generator(SEED, 1, draw).random(n // BLOCK + 1)))


def simulate(kind, calibration, groups, n, draw):
    rng = generator(SEED, 2, KINDS.index(kind), draw)
    scales, loadings, strength = calibration["scales"], calibration["loadings"], calibration["strength"]
    shape = (n, len(scales))
    volatility = np.exp(strength * rng.standard_normal(n))[:, None]
    normal = rng.standard_normal(shape) if kind.startswith("gaussian") else None
    if kind == "gaussian_correlated":
        data = normal @ calibration["root"].T
    elif kind == "gaussian_correlated_volatility":
        data = volatility * (normal @ calibration["root"].T)
    elif kind == "student_correlated":
        data = unit_student(rng, calibration["df"], shape) @ calibration["root"].T
    else:
        factor = rng.standard_t(calibration["factor_df"], n)[:, None] * calibration["factor_scale"]
        if kind == "gaussian":
            shocks = normal
        elif kind == "student":
            shocks = rng.standard_t(calibration["df"], shape) * calibration["scale"]
        else:
            shocks = unit_student(rng, calibration["pure_df"], shape) * volatility / np.exp(strength ** 2)
        data = factor * loadings + shocks * scales
    return panel_statistics(data, groups, np.ones(n, dtype=np.int64))


def differences(values):
    return np.stack([values[..., 0, :] - values[..., 1, :], values[..., 2, :] - values[..., 3, :]], axis=-2)


def calibrate(raw):
    volatility = json.loads((ROOT / "report" / "table" / "e5_summary.json").read_text(encoding="utf-8"))
    return {**e4.calibrate(raw), "pure_df": volatility["shock_df"], "strength": volatility["signal_log_sd"],
            "root": np.linalg.cholesky(np.corrcoef(raw.T))}


def main(draws=999, panels=200, count=e4.N_SUBSETS, per_size=100):
    archive = load_panels()
    raw = archive["innovations"]
    n = len(raw)
    with Timer() as timer:
        groups = e4.draw_subsets(archive["sectors"], count)
        reduced = {size: members[:per_size] for size, members in groups.items()}
        calibration, rows = calibrate(raw), []
        for kind in KINDS:
            levels = np.array(run_parallel(simulate, [(kind, calibration, reduced, n, d) for d in range(panels)], 1))
            values = differences(levels)
            for s, d, q in np.ndindex(values.shape[1:]):
                size, pair, name = e4.SIZES[s], ("pca", "loo")[d], STATISTICS[q]
                sample = values[:, s, d, q]
                rows.append(dict(kind=kind, p=size, pair=pair, statistic=name, delta=sample.mean(),
                                 se=sample.std(ddof=1) / np.sqrt(panels), low=np.quantile(sample, 0.025),
                                 high=np.quantile(sample, 0.975), internal=levels[:, s, 2 * d, q].mean(),
                                 external=levels[:, s, 2 * d + 1, q].mean()))
        references = pd.DataFrame(rows)
        save_table(references, "e13_references")
        point = panel_statistics(raw, groups, np.ones(n, dtype=np.int64))
        boot = differences(np.array(run_parallel(bootstrap, [(raw, groups, b) for b in range(draws)], 1)))
        low, high = percentile_interval(boot)
        estimate = differences(point)
        table = pd.DataFrame([dict(p=size, pair=pair, statistic=name, delta=estimate[s, d, q], low=low[s, d, q],
                                   high=high[s, d, q], internal=point[s, 2 * d, q], external=point[s, 2 * d + 1, q])
                              for s, size in enumerate(groups) for d, pair in enumerate(("pca", "loo"))
                              for q, name in enumerate(STATISTICS)])
        save_table(table, "e13_stocks")
    merged = references.merge(table, on=["p", "pair", "statistic"], suffixes=("", "_stocks"))
    merged["above"] = merged.low_stocks > merged.delta
    merged["inside"] = (merged.delta >= merged.low_stocks) & (merged.delta <= merged.high_stocks)
    counts = merged.groupby(["statistic", "pair", "kind"])[["above", "inside"]].sum()
    save_summary("e13_summary", {"seconds": timer.seconds, "draws": draws, "panels": panels,
                                 "pure_df": calibration["pure_df"], "strength": calibration["strength"],
                                 "sizes_of_five": {"/".join(key): row.to_dict() for key, row in counts.iterrows()}})


if __name__ == "__main__":
    main(4, 3, 10, 5) if "--smoke" in sys.argv else main()
