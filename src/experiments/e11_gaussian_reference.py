import numpy as np
import pandas as pd
from scipy.stats import norm

from experiments import e4_real_factor as e4
from tailfactor.common import SMOKE, generator, run_parallel, save_table, tail_count
from tailfactor.data import load_panels

SEED = 20261211


def simulate_gaussian(calibration, groups, n, draw):
    rng = generator(SEED, draw)
    scales, loadings = calibration["scales"], calibration["loadings"]
    factor = rng.standard_t(calibration["factor_df"], n) * calibration["factor_scale"]
    data = factor[:, None] * loadings + rng.standard_normal((n, len(scales))) * scales
    return e4.deltas(e4.panel_means(data, groups, np.ones(n, dtype=np.int64)))[..., e4.MAIN]


def projection_only(p, tail, nodes=400):
    points, weights = np.polynomial.legendre.leggauss(nodes)
    uniforms, weights = (points + 1) / 2, weights / 2
    correlation = -1 / (p - 1)
    target = correlation * norm.isf(tail * uniforms)[:, None] + np.sqrt(1 - correlation ** 2) * norm.ppf(uniforms)
    return weights @ np.abs(2 * norm.cdf(target) - 1) @ weights - 0.5


def main(panels=200, per_size=100):
    data = load_panels()
    raw = data["innovations"]
    n = len(raw)
    groups = {size: members[:per_size] for size, members in e4.draw_subsets(data["sectors"]).items()}
    calibration = e4.calibrate(raw)
    values = np.array(run_parallel(simulate_gaussian, [(calibration, groups, n, d) for d in range(panels)], 1))
    rows = [dict(p=size, pair=pair, delta=values[:, s, m].mean(), se=values[:, s, m].std(ddof=1) / np.sqrt(panels),
                 projection_only=projection_only(size, tail_count(n) / n) if pair == "pca" else np.nan)
            for s, size in enumerate(groups) for m, pair in enumerate(("pca", "loo"))]
    save_table(pd.DataFrame(rows), "e11_gaussian")


if __name__ == "__main__":
    main(3, 4) if SMOKE else main()
