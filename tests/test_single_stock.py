"""Table S1: the exclusion must drop only the pairs of the stock and refill the list from the remaining pairs."""
import numpy as np

from experiments import e24_single_stock as e24


def test_excluded_pairs_are_replaced_by_the_next_strongest():
    strength = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    same = np.array([True, False, True, True, False])
    keep = np.array([False, True, True, True, True])
    assert e24.leading_counts(strength, same, keep, (3, 1)) == (2, [2, 0])
