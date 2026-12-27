"""Descriptive checks for the revision: single networks, low slopes, one rare-event cell and predicted excesses."""
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import linregress, spearmanr, t

from experiments import e2_heterogeneous as e2
from experiments import e4_real_factor as e4
from tailfactor import fast
from tailfactor import kernels as K
from tailfactor.common import SMOKE, Timer, generator, run_parallel, save_summary, save_table, tail_count
from tailfactor.data import load_panels
from tailfactor.limit import LimitCurve

SEED = 20261220
SIZES = (10, 20, 30)
PAIRS = {"pca": (0, 1), "loo": (2, 3), "external_methods": (1, 3)}


def compare_networks(data, moment, members, repeat):
    """Strongest pairs, signs of asymmetry and EASE positions of one group under two removals."""
    n, p = len(data), len(members)
    ones = np.ones(n, dtype=np.int64)
    others = np.setdiff1d(np.arange(data.shape[1]), members)
    residuals = e4.subset_residuals(data, moment, members, others, ones)[:4]
    jitter, upper, out = generator(SEED, 1, p, repeat).random((p, p)), np.triu_indices(p, 1), []
    psi = [K.psi_matrix(r, tail_count(n)) for r in residuals]
    for first, second in PAIRS.values():
        strength = [(m + m.T)[upper] for m in (psi[first], psi[second])]
        gap = [(m - m.T)[upper] for m in (psi[first], psi[second])]
        top = max(1, round(0.1 * len(upper[0])))
        best = [set(np.argsort(-s, kind="stable")[:top]) for s in strength]
        place = []
        for m in (psi[first], psi[second]):
            position = np.empty(p)
            position[K.ease_order(np.where(np.eye(p, dtype=bool), np.nan, m), jitter)] = np.arange(p)
            place.append(position)
        out.append([len(best[0] & best[1]) / top, (np.sign(gap[0]) == np.sign(gap[1])).mean(),
                    spearmanr(*place).statistic])
    return out


def networks(groups_per_size):
    archive = load_panels()
    raw, ones = archive["innovations"], np.ones(len(archive["innovations"]), dtype=np.int64)
    data = K.standardize(raw, ones)
    moment, rows = K.second_moment(data, ones), []
    subsets = e4.draw_subsets(archive["sectors"])
    for p in SIZES:
        values = np.array(run_parallel(compare_networks, [(data, moment, g, r) for r, g
                                                          in enumerate(subsets[p][:groups_per_size])]))
        for i, pair in enumerate(PAIRS):
            rows.append(dict(p=p, pair=pair, **dict(zip(("shared_top", "same_sign", "order_correlation"),
                                                        values[:, i].mean(axis=0)))))
    save_table(pd.DataFrame(rows), "e20_networks")


def mixture_prediction(curve, scales, thresholds, full_scale=False):
    """Finite-p response when an extreme of asset i may come from any shock, not only its own.

    full_scale measures the target by its whole residual standard deviation instead of its own shock only.
    """
    p = len(scales)
    weights = np.abs((np.eye(p) - 1 / p) * scales)
    share = t.sf(thresholds[:, None] / weights, curve.df)
    share /= share.sum(axis=1, keepdims=True)
    target = np.sqrt((weights ** 2).sum(axis=1)) if full_scale else np.diag(weights)
    ratio = thresholds[:, None, None] * weights[None] / (weights[:, None, :] * target[None, :, None])
    return (share[:, None, :] * curve(ratio)).sum(axis=2)


def slope_block(df, scales, n, block):
    rng = generator(SEED, 2, df, block)
    data = rng.standard_t(df, (n, len(scales))) * scales
    data -= data.mean(axis=1, keepdims=True)
    reference = np.ascontiguousarray(np.sort(data[:200000], axis=0).T)
    k = int(round(n * tail_count(2103) / 2103))
    return fast.large_sample_psi(data, k, reference), np.sort(data, axis=0)[-k]


def slopes(blocks, n):
    rows, mask = [], ~np.eye(20, dtype=bool)
    scales = e2.design(20, "equal", "varied")[1]
    for df in (3, 5):
        results = run_parallel(slope_block, [(df, scales, n, b) for b in range(blocks)], 5)
        observed = np.mean([r[0] for r in results], axis=0)[mask]
        thresholds = np.mean([r[1] for r in results], axis=0)
        own = t.isf(tail_count(2103) / 2103, df) * np.outer(scales, 1 / scales) / 20
        curve = LimitCurve(df)
        predictions = {"pair_ratio": curve(own)[mask], "all_shocks": mixture_prediction(curve, scales, thresholds)[mask],
                       "all_shocks_full_scale": mixture_prediction(curve, scales, thresholds, True)[mask]}
        for name, predicted in predictions.items():
            fit = linregress(predicted, observed)
            rows.append(dict(df=df, prediction=name, slope=fit.slope, correlation=fit.rvalue,
                             mae=np.abs(predicted - observed).mean()))
    save_table(pd.DataFrame(rows), "e20_slopes")


def rare_event_block(df, p, ratio, size, block):
    """PCA coefficient with the threshold solved by conditioning on the other shocks, not by weighted sampling."""
    rng, own = generator(SEED, 3, block), 1 - 1 / p
    tail, others = t.sf(ratio * p, df), np.zeros(size)
    for _ in range(p - 2):
        others += rng.standard_t(df, size)
    second = rng.standard_t(df, size)
    shift = (others + second) / p
    threshold = brentq(lambda x: t.sf((x + shift) / own, df).mean() / tail - 1, 0.5 * ratio * p, 1.5 * ratio * p)
    chance = t.sf((threshold + shift) / own, df)
    marginal = np.sort(own * second - (others + rng.standard_t(df, size)) / p)
    first = t.isf(chance * rng.random(size), df)
    level = np.searchsorted(marginal, own * second - (first + others) / p) / size
    return (chance * np.abs(2 * level - 1)).sum() / chance.sum()


def predicted_excess():
    calibration = e4.calibrate(load_panels()["innovations"])
    df, sd = calibration["df"], np.sqrt(calibration["df"] / (calibration["df"] - 2))
    curve = LimitCurve(df)
    quantile = t.isf(1 - calibration["level"], df)
    rows = [dict(kind="ratio", value=r, excess=float(curve(r * sd)) - 0.5) for r in (0.05, 0.1, 0.2, 0.5, 1.0, 2.0)]
    rows += [dict(kind="size", value=p, excess=float(curve(quantile / p)) - 0.5) for p in e4.SIZES]
    save_table(pd.DataFrame(rows), "e20_predicted_excess")
    grid = np.arange(2, 400)
    excess = curve(quantile / grid) - 0.5
    return dict(df=df, standardized_quantile=quantile / sd,
                size_below={str(e): int(grid[np.argmax(excess < e)]) for e in (0.05, 0.02, 0.01)})


def main(groups=500, blocks=20, n=1000000, cells=20, size=400000):
    with Timer() as timer:
        summary = {"predicted": predicted_excess()}
        networks(groups)
        slopes(blocks, n)
        values = np.array(run_parallel(rare_event_block, [(5, 80, 1.0, size, b) for b in range(cells)], 8))
        summary["rare_event"] = dict(value=values.mean(), se=values.std(ddof=1) / np.sqrt(cells),
                                     limit=LimitCurve(5).exact(1.0))
    save_summary("e20_summary", {**summary, "seconds": timer.seconds})


if __name__ == "__main__":
    main(12, 2, 100000, 3, 20000) if SMOKE else main()
