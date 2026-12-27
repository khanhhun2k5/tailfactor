"""The new reference statistics must agree with E4 and with a direct count."""
import numpy as np

from experiments import e4_real_factor as e4
from experiments import e13_reference_checks as e13
from experiments import e14_price_limits as e14
from fease import kernels as K
from fease.common import tail_count


def example():
    rng = np.random.default_rng(3)
    raw = rng.standard_t(4, (900, 1)) + rng.standard_t(4, (900, 14))
    groups = {3: np.array([[0, 4, 9], [2, 3, 13]]), 5: np.array([[1, 2, 5, 8, 11]])}
    return raw, groups, K.block_weights(900, 20, rng.random(46))


def test_coefficient_equals_e4():
    raw, groups, weights = example()
    expected = e4.panel_means(raw, groups, weights)[..., e4.MAIN]
    assert np.allclose(e13.panel_statistics(raw, groups, weights)[..., 0], expected, atol=1e-9)


def test_overlap_equals_repeated_rows():
    raw, _, weights = example()
    k = tail_count(weights.sum())
    rows = np.repeat(raw, weights, axis=0)
    order = np.argsort(rows, axis=0, kind="stable")
    count = np.zeros((len(rows), raw.shape[1]))
    np.put_along_axis(count, np.r_[order[:k], order[-k:]], 1.0, axis=0)
    # Copies of one date share their exceedances equally.
    day = np.repeat(np.arange(len(raw)), weights)
    totals = np.zeros(raw.shape)
    np.add.at(totals, day, count)
    share = totals / np.maximum(weights, 1)[:, None]
    p = raw.shape[1]
    expected = np.mean([(weights * share[:, i] * share[:, j]).sum() / (2 * k)
                        for i in range(p) for j in range(p) if i != j])
    kept = weights > 0
    value = e13.tail_overlap(np.ascontiguousarray(raw[kept].T), weights[kept], k)
    assert np.isclose(value, expected, atol=1e-12)


def test_clipping_bounds_recover_limits():
    import pandas as pd
    volatility = np.array([[1.5, 2.0], [3.0, 0.8]])
    mean, innovations = np.array([0.1, -0.05]), np.array([[0.4, -1.2], [2.0, 0.3]])
    returns = (mean + volatility * innovations) / 100
    low, high = e14.clipping_bounds(returns, innovations, pd.DataFrame({"mu": mean}))
    assert np.allclose(np.expm1((mean + volatility * low) / 100), -0.07)
    assert np.allclose(np.expm1((mean + volatility * high) / 100), 0.07)
