"""The sector statistics must equal a direct weighted-regression computation."""
import numpy as np

from experiments import e12_sector_factor as e12
from tailfactor import kernels as K
from tailfactor.common import tail_count


def fit_out(target, proxy, weights):
    centered = proxy - np.average(proxy, weights=weights)
    slope = np.average(centered * target, weights=weights) / np.average(centered ** 2, weights=weights)
    return target - np.average(target, weights=weights) - slope * centered


def first_component(rows, weights):
    centered = rows - np.average(rows, axis=1, weights=weights)[:, None]
    values, vectors = np.linalg.eigh(centered * weights @ centered.T)
    return vectors[:, -1] @ centered


def summary(residuals, weights):
    psi = K.weighted_psi(np.ascontiguousarray(residuals.T), weights, tail_count(weights.sum()))
    pearson = np.cov(residuals, aweights=weights)
    pearson = pearson / np.sqrt(np.outer(np.diag(pearson), np.diag(pearson)))
    upper = np.triu_indices(len(residuals), 1)
    return np.nanmean(psi), pearson[upper].mean(), (pearson[upper] < 0).mean()


def test_statistics_equal_direct_computation():
    rng = np.random.default_rng(11)
    n, sectors = 800, np.array(["a"] * 9 + ["b"] * 8 + ["c"] * 5)
    truth = rng.standard_t(5, (n, 2))
    raw = rng.standard_t(4, n)[:, None] + rng.standard_t(5, (n, 22))
    raw[:, :9] += truth[:, :1]
    raw[:, 9:17] += truth[:, 1:]
    weights = K.block_weights(n, 20, rng.random(n // 20 + 1))
    plan = e12.draw_groups(sectors, 5)
    assert list(plan) == ["a", "b"]
    result = e12.panel_statistics(raw, plan, weights, truth)

    used = weights > 0
    active, data = weights[used], raw[used].T
    mean = np.average(data, axis=1, weights=active)[:, None]
    data = (data - mean) / np.sqrt(np.average((data - mean) ** 2, axis=1, weights=active))[:, None]
    for s, (inside, groups) in enumerate(plan.values()):
        market = first_component(np.delete(data, inside, axis=0), active)
        rows = np.array([fit_out(row, market, active) for row in data[inside]])
        rows /= np.sqrt(np.average(rows ** 2, axis=1, weights=active))[:, None]
        for d, (design, members_list) in enumerate(groups.items()):
            expected = []
            for members in members_list:
                others = np.setdiff1d(np.arange(len(inside)), members)
                peers = np.arange(len(inside)) if design == "whole_sector" else members
                proxies = [[rows[peers[peers != i]].mean(axis=0) for i in members], [rows[others].mean(axis=0)] * len(members)]
                if design != "whole_sector":
                    proxies += [[first_component(rows[members], active)] * len(members),
                                [first_component(rows[others], active)] * len(members)]
                proxies.append([truth[used, s]] * len(members))
                cases = [rows[members]] + [np.array([fit_out(rows[i], x, active) for i, x in zip(members, column)])
                                           for column in proxies]
                expected.append([summary(case, active) for case in cases])
            found = result[s, d][~np.isnan(result[s, d, :, 0])][:, [1, 3, 4]]
            np.testing.assert_allclose(found, np.mean(expected, axis=0), atol=1e-7)


def test_one_factor_loadings_are_recovered():
    loading = np.linspace(0.3, 0.8, 9)
    correlation = np.outer(loading, loading)
    np.fill_diagonal(correlation, 1)
    np.testing.assert_allclose(e12.one_factor_loadings(correlation), loading, atol=1e-6)
