"""Unfiltered returns against references with Gaussian shocks, a Student-t market factor and GARCH volatility."""
import numpy as np
import pandas as pd

from experiments import e13_reference_checks as e13
from experiments import e14_price_limits as e14
from experiments import e16_raw_returns as e16
from experiments import e17_matched_limits as e17
from experiments import e4_real_factor as e4
from tailfactor.common import PROCESSED, ROOT, SMOKE, Timer, generator, run_parallel, save_summary, save_table
from tailfactor.data import load_panels

SEED = 20261218
KINDS = ("factor", "factor_common", "factor_correlated", "factor_correlated_common")
TREATMENTS = ("free", "clipped")


def simulate(kind, calibration, volatility, bounds, groups, draw):
    """Panels of e17 multiplied by the fitted volatility paths, without and with the daily limit."""
    rng = generator(SEED, 1, KINDS.index(kind), draw)
    base = "student_factor_correlated" if "correlated" in kind else "gaussian"
    data = e17.reference_panel(rng, base, calibration, len(volatility))
    if kind.endswith("common"):
        data = data * np.exp(calibration["strength"] * rng.standard_normal(len(data)))[:, None]
    ones = np.ones(len(data), dtype=np.int64)
    return np.array([e13.panel_statistics(x * volatility, groups, ones) for x in (data, np.clip(data, *bounds))])


def main(panels=200, per_size=100):
    archive = load_panels()
    raw = archive["innovations"]
    parameters = pd.read_csv(PROCESSED / "garch_main.csv").set_index("symbol").loc[archive["symbols"]].reset_index()
    volatility = e16.fitted_volatility(archive["returns"], raw, parameters["mu"].to_numpy())
    bounds = e14.clipping_bounds(archive["returns"], raw, parameters)
    with Timer() as timer:
        groups = {size: members[:per_size] for size, members in e4.draw_subsets(archive["sectors"]).items()}
        calibration = e17.calibrate(raw)
        table = pd.read_csv(ROOT / "report" / "table" / "e16_returns.csv")
        table = table[["p", "pair", "statistic", "delta", "low", "high", "external", "gaussian_garch",
                       "gaussian_garch_common"]].set_index(["p", "pair", "statistic"])
        for kind in KINDS:
            levels = np.array(run_parallel(simulate, [(kind, calibration, volatility, bounds, groups, d)
                                                      for d in range(panels)]))
            values = e13.differences(levels)
            for t, s, d, q in np.ndindex(values.shape[1:]):
                key = (e4.SIZES[s], ("pca", "loo")[d], e13.STATISTICS[q])
                name = f"{kind}_{TREATMENTS[t]}"
                table.loc[key, name] = values[:, t, s, d, q].mean()
                table.loc[key, f"{name}_se"] = values[:, t, s, d, q].std(ddof=1) / np.sqrt(panels)
                table.loc[key, f"{name}_external"] = levels[:, t, s, 2 * d + 1, q].mean()
    for t in TREATMENTS:
        table[f"above_{t}"] = table["low"] > table[[f"{kind}_{t}" for kind in KINDS]].max(axis=1)
    table = table.reset_index()
    save_table(table, "e18_heavy_factor")
    verdict = table.groupby(["statistic", "pair"])[[f"above_{t}" for t in TREATMENTS]].sum()
    save_summary("e18_summary", {"seconds": timer.seconds, "panels": panels,
                                 "sizes_of_five": {"/".join(k): v.astype(int).to_dict() for k, v in verdict.iterrows()}})


if __name__ == "__main__":
    main(12, 4) if SMOKE else main()
