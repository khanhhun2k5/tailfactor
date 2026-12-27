"""E17-E19: the deletion rule must match E4, and the new panels must have the intended structure."""
import numpy as np

from experiments import e13_reference_checks as e13
from experiments import e17_matched_limits as e17
from experiments import e19_factor_conditions as e19
from experiments import e3_direction as e3
from experiments import e4_real_factor as e4
from tailfactor import kernels as K
from tailfactor.data import load_panels


def test_dropped_statistics_match_e4():
    rng = np.random.default_rng(5)
    raw = rng.standard_t(4, (900, 1)) + rng.standard_t(4, (900, 14))
    blocked = rng.random(raw.shape) < 0.04
    groups = {3: np.array([[0, 4, 9], [2, 3, 13]]), 5: np.array([[1, 2, 5, 8, 11]])}
    weights = K.block_weights(900, 20, rng.random(46))
    expected = e4.panel_means(raw, groups, weights, blocked)[..., e4.MAIN]
    assert np.allclose(e17.dropped_statistics(raw, groups, weights, blocked)[..., 0], expected, atol=1e-9)
    nothing = np.zeros_like(blocked)
    assert np.allclose(e17.dropped_statistics(raw, groups, weights, nothing), e13.panel_statistics(raw, groups, weights))


def test_matched_mask_counts():
    returns = np.random.default_rng(1).standard_normal((50, 2))
    mask = e17.matched_mask(returns, np.array([3, 0]), np.array([2, 4]))
    assert mask.sum(axis=0).tolist() == [5, 4]
    assert returns[mask[:, 1], 1].max() <= np.sort(returns[:, 1])[3]


def test_factor_reference_keeps_sample_correlation(market_data):
    raw = load_panels()["innovations"]
    calibration = e17.calibrate(raw)
    panel = e17.reference_panel(np.random.default_rng(2), "student_factor_correlated", calibration, 200000)
    upper = np.triu_indices(raw.shape[1], 1)
    assert np.abs(np.corrcoef(panel.T)[upper] - np.corrcoef(raw.T)[upper]).mean() < 0.03


def test_base_scenario_has_no_group_factor_or_links():
    coefficients = np.zeros((5, 5))
    coefficients[0, 1] = 0.3
    panels = list(e19.residual_panels(np.random.default_rng(3), coefficients, 5, 2000, 0.0, 0))
    assert len(panels) == len(e19.METHODS)
    assert np.allclose(panels[1], panels[2])


def test_mixture_prediction_is_half_plus_shared_response_for_equal_scales():
    """With equal scales every off-diagonal value is the same and lies between one half and one."""
    from tailfactor.limit import LimitCurve
    from experiments.e20_descriptive_checks import mixture_prediction
    values = mixture_prediction(LimitCurve(3), np.ones(20), np.full(20, 5.0))
    off = values[~np.eye(20, dtype=bool)]
    assert np.ptp(off) < 1e-9 and 0.5 < off[0] < 1
