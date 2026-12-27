import numpy as np
import pandas as pd
from scipy.stats import t

from tailfactor.common import RESULTS, SMOKE, generator, run_parallel, save_summary, save_table
from tailfactor.data import load_panels
from tailfactor.limit import LimitCurve

SEED = 20261210
TOP = 50


def realized_limits(df, sizes, ratios, tail_ratios):
    curve = LimitCurve(df)
    realized = t.isf(t.sf(ratios * sizes, df) * tail_ratios, df) / sizes
    return [(ratio, curve.exact(ratio)) for ratio in realized]


def threshold_correction():
    table = pd.read_csv(RESULTS / "e1_collapse.csv").sort_values(["df", "method", "p", "ratio"]).reset_index(drop=True)
    tasks = [(df, rows.p.to_numpy(), rows.ratio.to_numpy(), rows.tail_ratio.to_numpy()) for df, rows in table.groupby("df")]
    values = np.concatenate(run_parallel(realized_limits, tasks, 4))
    table["realized_ratio"], table["realized_limit"] = values.T
    table["corrected_gap"] = table.psi - table.realized_limit
    save_table(table[["method", "df", "p", "ratio", "tail_ratio", "realized_ratio", "gap", "corrected_gap", "se"]],
               "e10_threshold")
    large = table[table.p >= 80]
    worst = large.loc[large.abs_gap.idxmax()]
    return {"largest": worst[["method", "df", "p", "ratio", "tail_ratio", "gap", "corrected_gap"]].to_dict(),
            "max_corrected_gap_large_p": large.corrected_gap.abs().max()}


def strongest(rows, measure):
    return np.argsort(-rows[measure].to_numpy(), kind="stable")[:TOP]


def sector_permutation(pairs, sectors, permutations):
    upper, rows = np.triu_indices(len(sectors), 1), []
    for code, (period, block) in enumerate(pairs[pairs.residual == "one_factor"].groupby("period")):
        top, rng = strongest(block, "psi"), generator(SEED, code)
        first, second = upper[0][top], upper[1][top]
        counts = np.array([(labels[first] == labels[second]).sum()
                           for labels in (rng.permutation(sectors) for _ in range(permutations))])
        observed = int(block.same_sector.to_numpy()[top].sum())
        rows.append(dict(period=period, observed=observed, mean=counts.mean(), maximum=counts.max(),
                         p_value=(1 + (counts >= observed).sum()) / (permutations + 1), permutations=permutations))
    save_table(pd.DataFrame(rows), "e10_permutation")


def negative_pairs(pairs):
    rows = []
    for (period, residual), block in pairs.groupby(["period", "residual"]):
        for measure in ("psi", "pearson", "spearman"):
            top = block.iloc[strongest(block, measure)]
            inside = top[top.same_sector]
            rows.append(dict(period=period, residual=residual, measure=measure, same_sector=len(inside),
                             negative=int((inside.pearson_signed < 0).sum())))
    save_table(pd.DataFrame(rows), "e10_negative_pairs")


def main(permutations=9999):
    sectors, pairs = load_panels()["sectors"], pd.read_csv(RESULTS / "e7_pairs.csv")
    sector_permutation(pairs, sectors, permutations)
    negative_pairs(pairs)
    save_summary("e10_summary", threshold_correction())


if __name__ == "__main__":
    main(99 if SMOKE else 9999)
