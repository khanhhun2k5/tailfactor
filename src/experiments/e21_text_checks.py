"""Two counts quoted in the manuscript: which near-limit days become extremes, and how weak the MAE criterion is."""
import numpy as np
import pandas as pd

from tailfactor.common import PROCESSED, RESULTS, save_json


def limit_selection(k=14):
    with np.load(PROCESSED / "panels.npz") as archive:
        returns, innovations = 100 * archive["returns"], archive["innovations"]
        near_limit, symbols = archive["near_limit"], archive["symbols"]
    mean = pd.read_csv(PROCESSED / "garch_main.csv").set_index("symbol").loc[symbols, "mu"].to_numpy()
    volatility = (returns - mean) / innovations
    calm = volatility < np.median(volatility, axis=0)
    ranks = innovations.argsort(axis=0).argsort(axis=0)
    extreme = (ranks < k) | (ranks >= len(ranks) - k)
    return {
        "extremes_near_limit": float(near_limit[extreme].mean()),
        "near_limit_selected_calm": float(extreme[near_limit & calm].mean()),
        "near_limit_selected_volatile": float(extreme[near_limit & ~calm].mean()),
    }


def constant_prediction(tolerance=0.02):
    """Mean observed excess is a lower bound for the error of a constant 0.5, exact when every pair exceeds 0.5."""
    summary = pd.read_csv(RESULTS / "e2_summary.csv").query("p >= 20")
    error = (summary["observed"] - 0.5).abs()
    return {"configurations": len(summary), "constant_half_inside": int((error <= tolerance).sum())}


if __name__ == "__main__":
    save_json(RESULTS / "e21_summary.json", {**limit_selection(), **constant_prediction()})
