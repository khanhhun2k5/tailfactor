"""Within-sector pairs among the strongest residual pairs, with and without the pairs that involve one stock."""
import numpy as np
import pandas as pd

from experiments import e7_sector as e7
from tailfactor.common import save_table
from tailfactor.data import load_panels

STOCK = "PNJ"
PERIODS = {"full": ("2018-01-01", "2026-12-31"), **e7.PERIODS}


def leading_counts(strength, same, keep, sizes=(50, 12)):
    """Same-sector counts for the largest size with all pairs, then for every size with the kept pairs only."""
    order = np.argsort(-strength, kind="stable")
    kept = order[keep[order]]
    return int(same[order[:sizes[0]]].sum()), [int(same[kept[:size]].sum()) for size in sizes]


def main():
    panels = load_panels()
    data, sectors, symbols, dates = (panels[key] for key in ("innovations", "sectors", "symbols", "dates"))
    first, second = np.triu_indices(len(symbols), 1)
    same = sectors[first] == sectors[second]
    keep = (symbols[first] != STOCK) & (symbols[second] != STOCK)
    rows = []
    for period, (start, stop) in PERIODS.items():
        window = data[(dates >= start) & (dates <= stop)]
        strength = e7.strengths(window, sectors, np.ones(len(window), dtype=np.int64))[0, 0]
        everything, (top_50, top_12) = leading_counts(strength, same, keep)
        rows.append({"period": period, "top50_full": everything, "top50_without_stock": top_50,
                     "top12_without_stock": top_12, "remaining_pairs": int(keep.sum())})
    save_table(pd.DataFrame(rows), "e24_single_stock")


if __name__ == "__main__":
    main()
