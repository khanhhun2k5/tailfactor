"""Why the pair ratio overstates differences between pairs: two finite-size effects switched on one after the other.

pair_ratio  limit curve at the pair ratio
residual    the source shock is large, all other shocks keep their law, the target is ranked within its own residual law
full        in addition, the other shocks follow their law given that the source residual exceeds its threshold
"""
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import linregress, t

from experiments import e2_heterogeneous as e2
from tailfactor import fast
from tailfactor import kernels as K
from tailfactor.common import SMOKE, Timer, generator, run_parallel, save_summary, save_table, tail_count
from tailfactor.limit import LimitCurve

SEED, P, DFS = 20261223, 20, (3, 5)
DESIGNS = (("equal", "varied"), ("varied", "equal"), ("varied", "varied"))
TAILS = (tail_count(2103) / 2103, 1e-3, 1e-4)
STEPS = ("pair_ratio", "residual", "full")


def simulated(df, design, n, draw):
    rng = generator(SEED, 1, df, design, draw)
    loadings, scales = e2.design(P, *DESIGNS[design])
    data = K.project_out(rng.standard_t(df, (n, P)) * scales, loadings)
    reference = np.ascontiguousarray(np.sort(data[:200000], axis=0).T)
    return np.array([fast.large_sample_psi(data, int(round(n * tail)), reference) for tail in TAILS])


def conditional(df, design, n, draw):
    """Coefficients by conditioning on the shocks other than the source, without and with their selection."""
    rng = generator(SEED, 2, df, design, draw)
    loadings, scales = e2.design(P, *DESIGNS[design])
    weights = (np.eye(P) - np.outer(loadings, loadings) / (loadings @ loadings)) * scales
    shocks, uniform = rng.standard_t(df, (n, P)), rng.random(n)
    residual = shocks @ weights.T
    ordered = np.sort(residual, axis=0)
    out = np.full((len(TAILS), 2, P, P), np.nan)
    for i in range(P):
        own, rest = weights[i, i], residual - np.outer(shocks[:, i], weights[:, i])
        for c, tail in enumerate(TAILS):
            start = own * t.isf(tail, df)
            threshold = brentq(lambda x: t.sf((x - rest[:, i]) / own, df).mean() / tail - 1, 0.5 * start, 2 * start)
            for m, chance in enumerate((np.full(n, t.sf(threshold / own, df)), t.sf((threshold - rest[:, i]) / own, df))):
                source = t.isf(chance * uniform, df)
                for j in range(P):
                    if j != i:
                        rank = np.searchsorted(ordered[:, j], rest[:, j] + weights[j, i] * source) / n
                        out[c, m, i, j] = chance @ np.abs(2 * rank - 1) / chance.sum()
    return out


def main(blocks=40, n=1000000, cells=5, size=100000):
    mask, rows = ~np.eye(P, dtype=bool), []
    shape = (len(DFS), len(DESIGNS))
    with Timer() as timer:
        parts = np.array(run_parallel(conditional, [(df, d, size, b) for df in DFS for d in range(len(DESIGNS))
                                                    for b in range(cells)], 8)).reshape(*shape, cells, len(TAILS), 2, P, P)
        draws = np.array(run_parallel(simulated, [(df, d, n, b) for df in DFS for d in range(len(DESIGNS))
                                                  for b in range(blocks)], 5)).reshape(*shape, blocks, len(TAILS), P, P)
        for a, df in enumerate(DFS):
            curve = LimitCurve(df)
            for d, design in enumerate(DESIGNS):
                loadings, scales = e2.design(P, *design)
                ratio = np.outer(scales * loadings, loadings / scales) / (loadings @ loadings)
                for c, tail in enumerate(TAILS):
                    samples = draws[a, d, :, c][:, mask]
                    observed, exact = samples.mean(axis=0), parts[a, d, :, c].mean(axis=0)
                    for name, values in zip(STEPS, (curve(ratio * t.isf(tail, df)), *exact)):
                        predicted = values[mask]
                        slopes = [linregress(predicted, s).slope for s in samples]
                        rows.append(dict(df=df, loadings=design[0], scales=design[1], tail=tail, prediction=name,
                                         slope=np.mean(slopes), slope_se=np.std(slopes, ddof=1) / np.sqrt(blocks),
                                         correlation=np.corrcoef(predicted, observed)[0, 1],
                                         mae=np.abs(predicted - observed).mean(), excess=observed.mean() - 0.5,
                                         predicted_excess=predicted.mean() - 0.5))
        save_table(pd.DataFrame(rows), "e23_slope_correction")
    save_summary("e23_summary", {"blocks": blocks, "n": n, "cells": cells, "size": size, "seconds": timer.seconds})


if __name__ == "__main__":
    main(3, 200000, 2, 20000) if SMOKE else main()
