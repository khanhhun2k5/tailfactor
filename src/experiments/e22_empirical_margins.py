"""References that keep the empirical distribution of every residual and remove or keep dependence between stocks."""
import numpy as np
import pandas as pd

from experiments import e4_real_factor as e4
from experiments.e13_reference_checks import STATISTICS, differences, panel_statistics
from tailfactor import kernels as K
from tailfactor.common import RESULTS, SMOKE, Timer, generator, run_parallel, save_summary, save_table
from tailfactor.data import load_panels, sector_counts

SEED = 20261222
KINDS = ("permuted", "signs", "copula", "sector", "pseudo_sector", "factor_shuffled")


def decompose(raw):
    """Market part and residual of every stock; the residual uses the principal component of the other stocks."""
    calibration, ones = e4.calibrate(raw), np.ones(len(raw), dtype=np.int64)
    data = K.standardize(raw, ones)
    market = data @ K.leading_eigenvector(K.second_moment(data, ones))
    residual = calibration["unit"] * calibration["scales"]
    return (market - market.mean()) / market.std(), calibration["loadings"], residual


def shuffle_blocks(rng, residual, labels):
    out = np.empty_like(residual)
    for label in sector_counts(labels)[0]:
        out[:, labels == label] = residual[rng.permutation(len(residual))][:, labels == label]
    return out


def simulate(kind, market, loadings, residual, root, sectors, groups, draw):
    rng = generator(SEED, KINDS.index(kind), draw)
    if kind == "permuted":
        residual = rng.permuted(residual, axis=0)
    elif kind == "signs":
        residual = residual * rng.choice([-1.0, 1.0], residual.shape)
    elif kind == "copula":
        ranks = (rng.standard_normal(residual.shape) @ root.T).argsort(axis=0).argsort(axis=0)
        residual = np.take_along_axis(np.sort(residual, axis=0), ranks, axis=0)
    elif kind in ("sector", "pseudo_sector"):
        residual = shuffle_blocks(rng, residual, sectors if kind == "sector" else rng.permutation(sectors))
    else:
        market = rng.permutation(market)
    return panel_statistics(market[:, None] * loadings + residual, groups, np.ones(len(residual), dtype=np.int64))


def main(panels=200, per_size=100):
    archive = load_panels()
    raw, sectors = archive["innovations"], archive["sectors"]
    ones = np.ones(len(raw), dtype=np.int64)
    with Timer() as timer:
        groups = {p: g[:per_size] for p, g in e4.draw_subsets(archive["sectors"]).items()}
        market, loadings, residual = decompose(raw)
        root = np.linalg.cholesky(np.corrcoef(residual.T))
        cases = {"observed": [panel_statistics(raw, groups, ones)],
                 "rebuilt": [panel_statistics(market[:, None] * loadings + residual, groups, ones)]}
        for kind in KINDS:
            cases[kind] = run_parallel(simulate, [(kind, market, loadings, residual, root, sectors, groups, d)
                                                  for d in range(panels)], 1)
        rows = []
        for kind, levels in cases.items():
            values = differences(np.array(levels))
            for s, d, q in np.ndindex(values.shape[1:]):
                sample = values[:, s, d, q]
                error = sample.std(ddof=1) / np.sqrt(len(sample)) if len(sample) > 1 else np.nan
                rows.append(dict(kind=kind, p=e4.SIZES[s], pair=("pca", "loo")[d], statistic=STATISTICS[q],
                                 delta=sample.mean(), se=error))
        table = pd.DataFrame(rows)
        save_table(table, "e22_empirical_margins")
    stocks = pd.read_csv(RESULTS / "e13_stocks.csv") if not SMOKE else None
    verdict = {}
    if stocks is not None:
        merged = table.merge(stocks, on=["p", "pair", "statistic"], suffixes=("", "_stocks"))
        merged["place"] = np.where(merged.delta < merged.low, "interval above", np.where(merged.delta > merged.high, "interval below", "inside"))
        verdict = {f"{s}/{k}/{q}": dict(zip(g.p.astype(str), g.place)) for (s, k, q), g in merged.groupby(["statistic", "kind", "pair"])}
    save_summary("e22_summary", {"panels": panels, "verdict": verdict, "seconds": timer.seconds})


if __name__ == "__main__":
    main(3, 10) if SMOKE else main()
