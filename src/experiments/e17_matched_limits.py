"""E4 comparison with the Gaussian references given the same price-limit treatment as the stocks."""
import json

import numpy as np
import pandas as pd

from experiments import e13_reference_checks as e13
from experiments import e14_price_limits as e14
from experiments import e4_real_factor as e4
from tailfactor import fast
from tailfactor import kernels as K
from tailfactor.common import (BLOCK, PROCESSED, ROOT, SMOKE, Timer, generator, percentile_interval, run_parallel,
                          save_summary, save_table, tail_count)
from tailfactor.data import load_panels

SEED = 20261217
KINDS = ("gaussian", "gaussian_correlated", "gaussian_correlated_volatility", "student_factor_correlated")
TREATMENTS = ("free", "clipped", "drop_threshold", "drop_matched")
NEAR = 0.065


def calibrate(raw):
    """Adds the correlation of the residuals left by an external factor, one regression per stock."""
    calibration = e13.calibrate(raw)
    correlation = np.corrcoef(calibration["unit"].T)
    values, vectors = np.linalg.eigh(correlation)
    root = vectors * np.sqrt(np.clip(values, 0, None))
    return {**calibration, "shock_root": root / np.sqrt((root ** 2).sum(axis=1, keepdims=True))}


def reference_panel(rng, kind, calibration, n):
    """Innovations with Gaussian shocks; the first three kinds follow e13."""
    normal = rng.standard_normal((n, len(calibration["scales"])))
    if kind.startswith("gaussian_correlated"):
        data = normal @ calibration["root"].T
        if kind.endswith("volatility"):
            data = data * np.exp(calibration["strength"] * rng.standard_normal(n))[:, None]
        return data
    if kind == "student_factor_correlated":
        normal = normal @ calibration["shock_root"].T
    factor = rng.standard_t(calibration["factor_df"], n)[:, None] * calibration["factor_scale"]
    return factor * calibration["loadings"] + normal * calibration["scales"]


def matched_mask(returns, limit_up, limit_down):
    """Flags as many of the largest gains and losses of every stock as the data have near-limit days."""
    order = np.argsort(returns, axis=0)
    mask = np.zeros(returns.shape, dtype=bool)
    for j in range(returns.shape[1]):
        mask[order[:limit_down[j], j], j] = True
        mask[order[len(order) - limit_up[j]:, j], j] = True
    return mask


def dropped_statistics(raw, groups, weights, blocked):
    """e13.panel_statistics where each group loses the dates on which one of its members is flagged."""
    columns, out = np.ascontiguousarray(raw.T), []
    for members in groups.values():
        values = []
        for group in members:
            local = np.where(blocked[:, group].any(axis=1), 0, weights)
            data, moment, active = fast.prepare(columns, local)
            values.append(e13.group_statistics(data, moment, active, group[None], tail_count(active.sum()))[0])
        out.append(np.mean(values, axis=0))
    return np.stack(out)


def simulate(kind, calibration, path, counts, groups, draw):
    mean, volatility, bounds = path
    n = len(volatility)
    panel = reference_panel(generator(SEED, 1, KINDS.index(kind), draw), kind, calibration, n)
    clipped = np.clip(panel, *bounds)
    returns = mean + volatility * panel
    simple = np.expm1(returns / 100)
    masks = (np.abs(simple) >= NEAR, matched_mask(returns, *counts))
    ones = np.ones(n, dtype=np.int64)
    values = [e13.panel_statistics(x, groups, ones) for x in (panel, clipped)]
    values += [dropped_statistics(clipped, groups, ones, mask) for mask in masks]
    return np.array(values), [mask.mean() for mask in masks]


def bootstrap(raw, groups, blocked, draw):
    n = len(raw)
    weights = K.block_weights(n, BLOCK, generator(SEED, 2, draw).random(n // BLOCK + 1))
    return dropped_statistics(raw, groups, weights, blocked)


def main(panels=200, draws=299, per_size=100):
    archive = load_panels()
    raw, blocked = archive["innovations"], archive["near_limit"]
    parameters = pd.read_csv(PROCESSED / "garch_main.csv").set_index("symbol").loc[archive["symbols"]].reset_index()
    mean = parameters["mu"].to_numpy()
    path = (mean, (100 * archive["returns"] - mean) / raw, e14.clipping_bounds(archive["returns"], raw, parameters))
    gains = archive["returns"] > 0
    counts = ((blocked & gains).sum(axis=0), (blocked & ~gains).sum(axis=0))
    with Timer() as timer:
        groups = {size: members[:per_size] for size, members in e4.draw_subsets(archive["sectors"]).items()}
        calibration, rows, shares, means = calibrate(raw), [], {}, {}
        for kind in KINDS:
            results = run_parallel(simulate, [(kind, calibration, path, counts, groups, d) for d in range(panels)])
            values = e13.differences(np.array([r[0] for r in results]))
            shares[kind] = dict(zip(TREATMENTS[2:], np.mean([r[1] for r in results], axis=0).tolist()))
            means[kind] = values.mean(axis=0)
            for t, s, d, q in np.ndindex(means[kind].shape):
                sample = values[:, t, s, d, q]
                rows.append(dict(kind=kind, treatment=TREATMENTS[t], p=e4.SIZES[s], pair=("pca", "loo")[d],
                                 statistic=e13.STATISTICS[q], delta=sample.mean(),
                                 se=sample.std(ddof=1) / np.sqrt(panels)))
        save_table(pd.DataFrame(rows), "e17_references")
        ones = np.ones(len(raw), dtype=np.int64)
        estimate = e13.differences(dropped_statistics(raw, groups, ones, blocked))
        boot = e13.differences(np.array(run_parallel(bootstrap, [(raw, groups, blocked, b) for b in range(draws)])))
        low, high = percentile_interval(boot)
    full = pd.read_csv(ROOT / "report" / "table" / "e13_stocks.csv").set_index(["p", "pair", "statistic"])
    table = []
    for t, treatment in enumerate(TREATMENTS):
        for s, d, q in np.ndindex(estimate.shape):
            key = (e4.SIZES[s], ("pca", "loo")[d], e13.STATISTICS[q])
            stock = (estimate[s, d, q], low[s, d, q], high[s, d, q]) if t > 1 else tuple(
                full.loc[key, ["delta", "low", "high"]])
            references = {kind: means[kind][t, s, d, q] for kind in KINDS}
            table.append(dict(treatment=treatment, p=key[0], pair=key[1], statistic=key[2],
                              **dict(zip(("delta", "low", "high"), stock)), **references,
                              above_three=stock[1] > max(references[k] for k in KINDS[:3]),
                              above_all=stock[1] > max(references.values())))
    table = pd.DataFrame(table)
    save_table(table, "e17_matched_limits")
    verdict = table.groupby(["treatment", "statistic", "pair"])[["above_three", "above_all"]].sum()
    save_summary("e17_summary", {"seconds": timer.seconds, "panels": panels, "draws": draws, "flagged_share": shares,
                                 "observed_flagged_share": float(blocked.mean()),
                                 "sizes_of_five": {"/".join(k): json.loads(v.to_json()) for k, v in verdict.iterrows()}})


if __name__ == "__main__":
    main(12, 12, 4) if SMOKE else main()
