import sys

import numpy as np
import pandas as pd

from experiments import e4_real_factor as e4
from experiments import e6_direction_power as e6
from tailfactor import kernels as K
from tailfactor.common import (BLOCK, SMOKE, Timer, generator, percentile_interval, run_parallel, save_summary, save_table)
from tailfactor.data import load_panels, sector_counts

SEED = 20261209
COMPOSITION_SIZES = (5, 10)
BLOCKS = (10, 40)
PAIRS = ("pca", "loo")


def draw_proportional(rng, sectors, size):
    names, counts = sector_counts(sectors)
    ideal = size * counts / counts.sum()
    quota = np.floor(ideal).astype(int)
    remainder = ideal - quota
    quota[rng.choice(len(names), size - quota.sum(), replace=False, p=remainder / remainder.sum())] += 1
    return np.sort(np.concatenate([rng.choice(np.flatnonzero(sectors == name), q, replace=False)
                                   for name, q in zip(names, quota) if q]))


def composition_groups(sectors, count):
    distinct = e4.draw_subsets(sectors, count)
    groups = {}
    for size in COMPOSITION_SIZES:
        rng = generator(SEED, 1, size)
        groups[size, "distinct"] = distinct[size]
        groups[size, "proportional"] = np.array([draw_proportional(rng, sectors, size) for _ in range(count)])
    return groups


def same_sector_share(groups, sectors):
    labels = sectors[groups]
    upper = np.triu_indices(groups.shape[1], 1)
    return float((labels[:, upper[0]] == labels[:, upper[1]]).mean())


def bootstrap_delta(raw, groups, block, draw):
    n = len(raw)
    weights = K.block_weights(n, block, generator(SEED, 2, block, draw).random(n // block + 1))
    return e4.deltas(e4.panel_means(raw, groups, weights))[..., e4.MAIN]


def real_delta(raw, groups):
    return e4.deltas(e4.panel_means(raw, groups, np.ones(len(raw), dtype=np.int64)))[..., e4.MAIN]


def composition(raw, sectors, count, draws, panels):
    groups = composition_groups(sectors, count)
    point = real_delta(raw, groups)
    boot = np.array(run_parallel(bootstrap_delta, [(raw, groups, BLOCK, b) for b in range(draws)], 1))
    calibration = e4.calibrate(raw)
    reduced = {key: members[:100] for key, members in groups.items()}
    simulated = e4.deltas(np.array(run_parallel(e4.simulate_task, [("student", calibration, reduced, len(raw), d)
                                                                   for d in range(panels)], 1)))[..., e4.MAIN]
    keys, rows, changes = list(groups), [], []
    low, high = percentile_interval(boot)
    for g, (size, design) in enumerate(keys):
        for m, pair in enumerate(PAIRS):
            rows.append(dict(p=size, design=design, pair=pair, delta=point[g, m], low=low[g, m], high=high[g, m],
                             simulation=simulated[:, g, m].mean(), draws=draws,
                             same_sector_share=same_sector_share(groups[size, design], sectors)))
    for size in COMPOSITION_SIZES:
        first, second = keys.index((size, "distinct")), keys.index((size, "proportional"))
        gap = boot[:, second] - boot[:, first]
        bounds = percentile_interval(gap)
        for m, pair in enumerate(PAIRS):
            changes.append(dict(p=size, pair=pair, change=point[second, m] - point[first, m], low=bounds[0][m],
                                high=bounds[1][m]))
    save_table(pd.DataFrame(rows), "e9_composition")
    save_table(pd.DataFrame(changes), "e9_composition_change")


def delta_blocks(raw, sectors, count, draws):
    groups = e4.draw_subsets(sectors, count)
    point, rows = real_delta(raw, groups), []
    for block in BLOCKS:
        boot = np.array(run_parallel(bootstrap_delta, [(raw, groups, block, b) for b in range(draws)], 1))
        low, high = percentile_interval(boot)
        rows += [dict(block=block, p=size, pair=pair, delta=point[s, m], low=low[s, m], high=high[s, m], draws=draws)
                 for s, size in enumerate(groups) for m, pair in enumerate(PAIRS)]
    save_table(pd.DataFrame(rows), "e9_delta_blocks")


def direction_chunk(data, refit, block, chunk, draws):
    uniforms = generator(SEED, 3, int(refit), block, chunk).random((draws, len(data) // block + 1))
    return e6.bootstrap_asymmetry(data, refit, block, uniforms)


def direction_blocks(data, symbols, chunks, size):
    upper, rows = np.triu_indices(len(symbols), 1), []
    for method in ("raw", "loo"):
        for block in BLOCKS:
            parts = run_parallel(direction_chunk, [(data, method == "loo", block, c, size) for c in range(chunks)], 6)
            estimate, draws = parts[0][0], np.concatenate([part[1] for part in parts])
            error, maxima = e6.max_statistics(estimate, draws)
            ratio = np.abs(estimate) / error
            exceed = (np.abs(draws - estimate.astype(np.float32)) >= np.abs(estimate).astype(np.float32)).sum(axis=0)
            values = (1 + exceed) / (len(draws) + 1)
            p_max = (1 + (maxima[None, :] >= ratio[:, None]).sum(axis=1)) / (len(draws) + 1)
            best = int(p_max.argmin())
            rows.append(dict(method=method, block=block, draws=len(draws), critical=np.quantile(maxima, 0.95),
                             median_half_width=np.quantile(maxima, 0.95) * np.median(error),
                             rejected_max=int((p_max <= 0.05).sum()),
                             rejected_holm=int((e6.adjusted_holm(values) <= 0.05).sum()),
                             rejected_bh=int((e6.adjusted_bh(values) <= 0.05).sum()), smallest_p_max=p_max.min(),
                             smallest_holm=e6.adjusted_holm(values).min(),
                             pair=f"{symbols[upper[0][best]]}-{symbols[upper[1][best]]}", d=estimate[best]))
    save_table(pd.DataFrame(rows), "e9_direction_blocks")


def main(count=e4.N_SUBSETS, draws=999, block_draws=299, panels=200, chunks=40, chunk_size=1000):
    panels_data = load_panels()
    raw, sectors, symbols = (panels_data[key] for key in ("innovations", "sectors", "symbols"))
    with Timer() as timer:
        direction_blocks(raw, symbols, chunks, chunk_size)
        composition(raw, sectors, count, draws, panels)
        delta_blocks(raw, sectors, count, block_draws)
    save_summary("e9_summary", {"seconds": timer.seconds})


if __name__ == "__main__":
    if SMOKE:
        main(4, 4, 4, 2, 2, 50)
    else:
        main()
