from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.special import stdtr
from scipy.stats import t


class LimitCurve:
    def __init__(self, df, nodes=600):
        self.df = df
        points, weights = np.polynomial.legendre.leggauss(nodes)
        probabilities = (points + 1) / 2
        self.weights = weights / 2
        self.shocks = t.ppf(probabilities, df)
        self.overshoots = (1 - probabilities) ** (-1 / df)
        grid = np.concatenate([[0.0], np.geomspace(1e-4, 1e4, 500)])
        with ThreadPoolExecutor() as pool:
            self.interpolator = PchipInterpolator(np.log1p(grid * 100), list(pool.map(self.exact, grid)))

    def exact(self, ratio):
        shifted = self.shocks[:, None] - ratio * self.overshoots[None, :]
        response = np.abs(2 * stdtr(self.df, shifted) - 1)
        return float(self.weights @ response @ self.weights)

    def __call__(self, ratio):
        ratio = np.clip(np.asarray(ratio, dtype=float), 0, 1e4)
        return self.interpolator(np.log1p(ratio * 100))
