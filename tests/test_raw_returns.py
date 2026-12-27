"""Raw-return analysis: the volatility paths, the wide panel and the extreme-date counts must match direct calculations."""
import numpy as np
import pandas as pd

from experiments import e16_raw_returns as e16
from tailfactor.common import PROCESSED
from tailfactor.data import load_panels


def test_fitted_volatility_follows_the_garch_recursion(market_data):
    archive = load_panels()
    parameters = pd.read_csv(PROCESSED / "garch_main.csv").set_index("symbol").loc[archive["symbols"]]
    volatility = e16.fitted_volatility(archive["returns"], archive["innovations"], parameters["mu"].to_numpy())
    shock = 100 * archive["returns"] - parameters["mu"].to_numpy()
    expected = (parameters["omega"].to_numpy() + parameters["alpha[1]"].to_numpy() * shock[:-1] ** 2
                + parameters["beta[1]"].to_numpy() * volatility[:-1] ** 2)
    assert np.allclose(volatility[1:] ** 2, expected, rtol=1e-6)


def test_wide_returns_agree_with_the_main_panel(market_data):
    archive = load_panels()
    wide = e16.wide_returns(archive)
    columns = [list(archive["wide_symbols"]).index(s) for s in archive["symbols"]]
    shared = np.isin(archive["wide_dates"], archive["dates"])
    rows = np.isin(archive["dates"], archive["wide_dates"])
    assert not np.isnan(wide).any()
    assert np.allclose(wide[shared][:, columns], 100 * archive["returns"][rows])


def test_concentration_of_extremes():
    same_dates = np.tile(np.arange(100.0)[:, None], (1, 5))
    assert e16.concentration(same_dates, 2)["dates_with_extremes"] == 4
    assert np.isclose(e16.concentration(same_dates, 2)["busiest_dates_share"], 1.0)
