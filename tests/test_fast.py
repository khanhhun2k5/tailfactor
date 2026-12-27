"""The fast group averages must equal a direct computation with the original kernels."""
import numpy as np
import pytest
from numba import njit

from experiments.e3_direction import REFERENCE_ROWS, large_sample_psi
from experiments.e4_real_factor import EXPONENTS, METHODS, subset_residuals
from tailfactor import fast
from tailfactor import kernels as K
from tailfactor.common import tail_count


@njit(cache=True)
def residual_means(residual, orders, weights, ks):
    scores = K.extremeness(residual, orders, weights)
    out = np.empty(ks.size)
    for m in range(ks.size):
        out[m] = K.off_diagonal_mean(K.psi_from_orders(scores, orders, weights, ks[m]))
    return out


@njit(cache=True)
def subset_block(data, moment, start_orders, members, others, weights, ks):
    out = np.zeros((4, ks.size))
    parts = subset_residuals(data, moment, members, others, weights)
    initial = np.empty((members.size, data.shape[0]), dtype=np.int64)
    for a in range(members.size):
        initial[a] = start_orders[members[a]]
    out[0] = residual_means(parts[0], K.column_orders(parts[0]), weights, ks)
    out[1] = residual_means(parts[1], K.refined_orders(parts[1], initial), weights, ks)
    out[2] = residual_means(parts[2], K.column_orders(parts[2]), weights, ks)
    out[3] = residual_means(parts[3], K.refined_orders(parts[3], initial), weights, ks)
    return out


def prepare(raw, weights):
    used = weights > 0
    weights = weights[used]
    data = K.standardize(raw[used], weights)
    moment = K.second_moment(data, weights)
    start_orders = K.column_orders(K.pca_residual(data, weights)[0])
    return data, moment, start_orders, weights, np.array([tail_count(weights.sum(), e) for e in EXPONENTS])


def reference_means(raw, subsets, weights, blocked=None):
    out = np.empty((len(subsets), len(METHODS), len(EXPONENTS)))
    everyone = np.arange(raw.shape[1])
    shared = prepare(raw, weights) if blocked is None else None
    for s, members_list in enumerate(subsets.values()):
        total = np.zeros((len(METHODS), len(EXPONENTS)))
        for members in members_list:
            others = np.setdiff1d(everyone, members)
            local = shared
            if local is None:
                local = prepare(raw, np.where(blocked[:, members].any(axis=1), 0, weights))
            data, moment, start_orders, active, ks = local
            total += subset_block(data, moment, start_orders, members, others, active, ks)
        out[s] = total / len(members_list)
    return out


def panel(rng, n, assets, decimals=None):
    data = rng.standard_t(4, n)[:, None] * rng.uniform(0.3, 1, assets) + rng.standard_t(4, (n, assets))
    return data if decimals is None else np.round(data, decimals)


@pytest.mark.parametrize("decimals", [None, 1])
@pytest.mark.parametrize("bootstrap", [False, True])
@pytest.mark.parametrize("block_rows", [False, True])
def test_fast_means_equal_reference(decimals, bootstrap, block_rows):
    rng = np.random.default_rng(7)
    n, assets = 700, 20
    raw = panel(rng, n, assets, decimals)
    groups = {p: np.array([np.sort(rng.choice(assets, p, replace=False)) for _ in range(4)]) for p in (3, 6, 12)}
    weights = K.block_weights(n, 20, rng.random(n // 20 + 1)) if bootstrap else np.ones(n, dtype=np.int64)
    blocked = rng.random((n, assets)) < 0.02 if block_rows else None
    expected = reference_means(raw, groups, weights, blocked)
    np.testing.assert_allclose(fast.panel_means(raw, groups, weights, EXPONENTS, blocked), expected, atol=1e-12)


@pytest.mark.parametrize("values", [np.zeros(50), np.r_[1e12, np.arange(40.0), -1e12, np.full(9, 3.0)],
                                    np.random.default_rng(1).standard_cauchy(3000)])
def test_sort_is_exact_and_stable(values):
    n = values.size
    order, ordered = np.empty(n, np.int32), np.empty(n)
    K.sort_values(values, order, ordered, np.empty(n, np.int32), np.empty(2 * n + 1, np.int32))
    np.testing.assert_array_equal(order, np.argsort(values, kind="stable"))
    np.testing.assert_array_equal(ordered, np.sort(values))


def test_loo_bootstrap_equals_reference():
    rng = np.random.default_rng(3)
    data, uniforms = panel(rng, 900, 15), rng.random((12, 900 // 20 + 1))
    expected = K.bootstrap_asymmetry(data, True, 11, 20, uniforms)
    for value, reference in zip(fast.bootstrap_loo_asymmetry(data, 11, 20, uniforms), expected):
        np.testing.assert_allclose(value, reference, atol=1e-6)


def reference_large_sample_psi(residual, k):
    p = residual.shape[1]
    reference = np.sort(residual[:REFERENCE_ROWS], axis=0)
    psi = np.empty((p, p))
    for i in range(p):
        partition = np.argpartition(residual[:, i], (k, len(residual) - k - 1))
        rows = np.r_[partition[:k], partition[-k:]]
        for j in range(p):
            rank = np.searchsorted(reference[:, j], residual[rows, j], side="right") / len(reference)
            psi[i, j] = np.abs(2 * rank - 1).mean()
    np.fill_diagonal(psi, np.nan)
    return psi


@pytest.mark.parametrize("k", [1, 100])
def test_large_sample_psi_equals_reference(k):
    data = panel(np.random.default_rng(5), 30000, 8).astype(np.float32)
    np.testing.assert_allclose(large_sample_psi(data, k), reference_large_sample_psi(data, k), atol=1e-12)
