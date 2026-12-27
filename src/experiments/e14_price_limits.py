import sys

import numpy as np
import pandas as pd

from experiments import e4_real_factor as e4
from experiments.e12_sector_factor import unit_student
from tailfactor.common import PROCESSED, Timer, generator, run_parallel, save_summary, save_table
from tailfactor.data import load_panels

SEED = 20261214
LIMIT = 0.07
SHOCK_DFS = {"fitted": None, "heavier": 3.0}


def clipping_bounds(returns, innovations, parameters):
    """Bounds on each standardized innovation that correspond to a simple daily return of plus or minus 7 percent."""
    mean = parameters["mu"].to_numpy()
    volatility = (100 * returns - mean) / innovations
    return (100 * np.log(1 - LIMIT) - mean) / volatility, (100 * np.log(1 + LIMIT) - mean) / volatility


def simulate(df, calibration, bounds, groups, n, draw):
    """Mean differences without and with clipping of the same panel, and the share of clipped values."""
    rng = generator(SEED, int(100 * df), draw)
    shape = (n, len(calibration["scales"]))
    factor = rng.standard_t(calibration["factor_df"], n)[:, None] * calibration["factor_scale"]
    panel = factor * calibration["loadings"] + unit_student(rng, df, shape) * calibration["scales"]
    clipped = np.clip(panel, *bounds)
    ones = np.ones(n, dtype=np.int64)
    values = [e4.deltas(e4.panel_means(data, groups, ones))[..., e4.MAIN] for data in (panel, clipped)]
    return np.array(values), (clipped != panel).mean()


def main(panels=200, per_size=100):
    archive = load_panels()
    raw = archive["innovations"]
    with Timer() as timer:
        groups = {size: members[:per_size] for size, members in e4.draw_subsets(archive["sectors"]).items()}
        calibration = e4.calibrate(raw)
        bounds = clipping_bounds(archive["returns"], raw, pd.read_csv(PROCESSED / "garch_main.csv"))
        rows, shares = [], {}
        for name, df in SHOCK_DFS.items():
            results = run_parallel(simulate, [(df or calibration["df"], calibration, bounds, groups, len(raw), d)
                                              for d in range(panels)], 1)
            values, shares[name] = np.array([r[0] for r in results]), float(np.mean([r[1] for r in results]))
            for s, size in enumerate(groups):
                for d, pair in enumerate(("pca", "loo")):
                    free, clipped = values[:, 0, s, d], values[:, 1, s, d]
                    change = clipped - free
                    rows.append(dict(shocks=name, p=size, pair=pair, unrestricted=free.mean(), clipped=clipped.mean(),
                                     change=change.mean(), change_se=change.std(ddof=1) / np.sqrt(panels)))
        save_table(pd.DataFrame(rows), "e14_price_limits")
    save_summary("e14_summary", {"seconds": timer.seconds, "panels": panels, "clipped_share": shares,
                                 "observed_near_limit_share": float(archive["near_limit"].mean())})


if __name__ == "__main__":
    main(3, 5) if "--smoke" in sys.argv else main()
