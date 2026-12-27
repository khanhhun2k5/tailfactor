"""Direction recovery when the group has a factor of its own or transmits shocks to outside assets."""
import itertools

import numpy as np
import pandas as pd

from experiments import e15_unequal_direction as e15
from experiments import e3_direction as e3
from tailfactor.common import SMOKE, Timer, generator, run_parallel, save_summary, save_table

SEED = 20261219
SIZES, TAILS = (5, 10, 20), (1e-2, 1e-3)
PEERS = 10
SCENARIOS = {"base": (0.0, 0), "group_0.25": (0.25, 0), "group_0.5": (0.5, 0), "group_1": (1.0, 0),
             "spill_10": (0.0, 10), "spill_20": (0.0, 20), "spill_40": (0.0, 40)}
METHODS = ("raw", "true_both", "true_market", "pca_internal", "loo_internal", "pca_external", "external_and_peers")


def residual_panels(rng, coefficients, df, n, strength, linked):
    """Panels of e15 plus a factor shared by the group and ten peers, or one member that moves outside assets."""
    p = len(coefficients)
    draw = lambda bounds, size: rng.uniform(*bounds, size).astype(np.float32)
    loadings, scales, own = draw(e15.LOADINGS, p), draw(e15.SCALES, p), draw(e15.LOADINGS, p)
    outside, peers, peers_own = draw(e15.LOADINGS, e3.OUTSIDE), draw(e15.LOADINGS, PEERS), draw(e15.LOADINGS, PEERS)
    hub = rng.integers(p)
    market, sector = e3.student(rng, df, (n, 1)), np.float32(strength) * e3.student(rng, df, (n, 1))
    system = (e3.student(rng, df, (n, p)) * scales) @ np.linalg.inv(np.eye(p) - coefficients).astype(np.float32)
    without_market = system + sector * own
    data = without_market + market * loadings
    others = e3.student(rng, df, (n, e3.OUTSIDE)) + market * outside
    others[:, :linked] += np.float32(coefficients.max()) * without_market[:, [hub]]
    yield data
    yield system
    yield without_market
    centered, score, vector = e3.leading_score(data)
    yield centered - np.outer(score, vector)
    yield e3.regress_out(data, (data.sum(axis=1, keepdims=True) - data) / np.float32(p - 1))
    score = e3.leading_score(others)[1][:, None]
    external = e3.regress_out(data, score)
    yield external
    same_sector = e3.student(rng, df, (n, PEERS)) + market * peers + sector * peers_own
    peer_score = e3.leading_score(e3.regress_out(same_sector, score))[1][:, None]
    yield e3.regress_out(external, peer_score)


def replicate(scenario, effect, df, p, tail, repeat):
    """The seed omits the scenario, so scenarios share graphs, loadings and shocks."""
    rng = generator(SEED, int(10 * effect), df, p, int(-np.log10(tail)), repeat)
    coefficients = e3.draw_graph(rng, "dag", p, effect)
    jitter, n = rng.random((p, p)), int(round(e3.EXCEEDANCES / tail))
    return [e3.score_psi(e3.large_sample_psi(np.ascontiguousarray(panel), e3.EXCEEDANCES), coefficients, jitter)[:2]
            for panel in residual_panels(rng, coefficients, df, n, *SCENARIOS[scenario])]


def main(repeats=e3.REPEATS, sizes=SIZES, tails=TAILS):
    rows = []
    position = {m: i for i, m in enumerate(METHODS)}
    with Timer() as timer:
        for tail in tails:
            grid = list(itertools.product(SCENARIOS, e3.EFFECTS, e3.DFS, sizes))
            tasks = [(*cell, tail, r) for cell in grid for r in range(repeats)]
            values = np.array(run_parallel(replicate, tasks, 8)).reshape(len(grid), repeats, len(METHODS), 2)
            for cell, block in zip(grid, values):
                reversal = block[..., 1]
                gap = reversal[:, position["pca_external"]] - reversal[:, position["pca_internal"]]
                for m, method in enumerate(METHODS):
                    rows.append(dict(zip(("scenario", "effect", "df", "p"), cell), tail=tail, method=method,
                                     asymmetry=block[:, m, 0].mean(), reversal=reversal[:, m].mean(),
                                     reversal_se=reversal[:, m].std(ddof=1) / np.sqrt(repeats),
                                     external_minus_internal=gap.mean(),
                                     gap_se=gap.std(ddof=1) / np.sqrt(repeats)))
            save_table(pd.DataFrame(rows), "e19_factor_conditions")
    table = pd.DataFrame(rows)
    external = table[table.method == "pca_external"]
    verdict = {}
    for scenario, cells in external.groupby("scenario", sort=False):
        verdict[scenario] = dict(cells=len(cells), max_external_reversal=cells.reversal.max(),
                                 within_five_points=int((cells.reversal <= 0.05).sum()),
                                 external_better=int((cells.external_minus_internal + 2 * cells.gap_se < 0).sum()),
                                 external_worse=int((cells.external_minus_internal - 2 * cells.gap_se > 0).sum()))
    save_summary("e19_summary", {"verdict": verdict, "seconds": timer.seconds, "repeats": repeats})


if __name__ == "__main__":
    main(4, (5, 20), (1e-2,)) if SMOKE else main()
