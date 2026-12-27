import itertools
import sys

import numpy as np
import pandas as pd

from experiments import e3_direction as e3
from tailfactor.common import Timer, generator, run_parallel, save_summary, save_table

SEED = 20261215
LOADINGS, SCALES = (0.5, 1.5), (0.7, 1.3)
CELLS = {1e-2: (5, 10, 20, 60), 1e-3: (5, 10, 20, 60), 1e-4: (20,)}


def residual_panels(rng, coefficients, df, n):
    """The panels of e3 with unequal factor loadings and unequal idiosyncratic scales."""
    p = len(coefficients)
    loadings, scales = (rng.uniform(*bounds, p).astype(np.float32) for bounds in (LOADINGS, SCALES))
    outside = rng.uniform(*LOADINGS, e3.OUTSIDE).astype(np.float32)
    factor = e3.student(rng, df, (n, 1))
    system = (e3.student(rng, df, (n, p)) * scales) @ np.linalg.inv(np.eye(p) - coefficients).astype(np.float32)
    data = system + factor * loadings
    yield data
    yield system
    centered, score, vector = e3.leading_score(data)
    yield centered - np.outer(score, vector)
    yield e3.regress_out(data, (data.sum(axis=1, keepdims=True) - data) / np.float32(p - 1))
    _, score, _ = e3.leading_score(factor * outside + e3.student(rng, df, (n, e3.OUTSIDE)))
    yield e3.regress_out(data, score[:, None])


def replicate(effect, df, p, tail, repeat):
    rng = generator(SEED, int(10 * effect), df, p, int(-np.log10(tail)), repeat)
    coefficients = e3.draw_graph(rng, "dag", p, effect)
    jitter = rng.random((p, p))
    return [e3.score_psi(e3.large_sample_psi(panel, e3.EXCEEDANCES), coefficients, jitter)
            for panel in residual_panels(rng, coefficients, df, int(round(e3.EXCEEDANCES / tail)))]


def main(repeats=e3.REPEATS, cells=CELLS):
    rows = []
    with Timer() as timer:
        for tail, sizes in cells.items():
            grid = list(itertools.product(e3.EFFECTS, e3.DFS, sizes))
            tasks = [(*cell, tail, r) for cell in grid for r in range(repeats)]
            values = np.array(run_parallel(replicate, tasks, 4 if tail < 5e-4 else 8))
            for cell, block in zip(grid, values.reshape(len(grid), repeats, len(e3.METHODS), 4)):
                mean, error = block.mean(axis=0), block.std(axis=0, ddof=1) / np.sqrt(repeats)
                rows += [dict(zip(("effect", "df", "p"), cell), tail=tail, method=method, asymmetry=mean[m, 0],
                              asymmetry_se=error[m, 0], reversal=mean[m, 1], reversal_se=error[m, 1])
                         for m, method in enumerate(e3.METHODS)]
            save_table(pd.DataFrame(rows), "e15_unequal_direction")
    save_summary("e15_summary", {"seconds": timer.seconds, "repeats": repeats})


if __name__ == "__main__":
    main(3, {1e-2: (5, 20)}) if "--smoke" in sys.argv else main()
