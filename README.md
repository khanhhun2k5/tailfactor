# TailFactor

**Finite-size effects of factor removal on extremal dependence.**

[![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Tests: pytest](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](tests)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

TailFactor measures how removing an estimated common factor changes the dependence between extreme returns. It contains the estimators, the simulations and the stock analysis behind the paper *Finite-Size Effects of Factor Removal on Extremal Dependence in Stock Returns*.

A factor estimated from a group of assets contains the shocks of those assets. Subtracting it passes each shock on to the other members of the group, so assets with independent shocks can look dependent in their extremes. The size of this effect depends on the ratio of the shock quantile to the number of assets, λ = q(u)/p.

![Coefficients for different group sizes fall on one curve when plotted against the scaling ratio](report/figure/figure_1_collapse.png)

*Two-sided coefficient of independent Student-t shocks after principal component removal. Left: one curve per group size. Right: the same estimates against λ, with the theoretical limit.*

## Key findings

- **Small groups are affected most.** On 60 Vietnamese stocks, a factor estimated inside the group raises the mean two-sided coefficient, relative to a factor from outside the group, by 0.297 in groups of three and by 0.007 in groups of 30.
- **Leaving out the target asset does not solve the problem.** Leave-one-out removal still raises the coefficient, by 0.136 in groups of three.
- **A high coefficient is not evidence of heavy tails.** Gaussian shocks follow the same scaling ratio.
- **Causal orderings can reverse.** In simulations with five assets, removing an internal principal component reverses 38 to 99.5 percent of ancestral relations.

## Installation

TailFactor was developed and tested with Python 3.13.

```bash
git clone https://github.com/khanhhun2k5/tailfactor.git
cd tailfactor
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

`requirements.txt` pins the versions used for the published results.

## Quick start

This example needs no market data. It removes a principal component from five assets with independent shocks and compares the result with the theoretical limit.

```python
import numpy as np
from scipy.stats import t

from tailfactor import kernels
from tailfactor.common import tail_count
from tailfactor.limit import LimitCurve

n, p, df = 20_000, 5, 3
rng = np.random.default_rng(1)
factor = rng.standard_t(df, (n, 1))
shocks = rng.standard_t(df, (n, p))
returns = factor + shocks

k = tail_count(n)
weights = np.ones(n, dtype=np.int64)
residuals, _ = kernels.pca_residual(returns - returns.mean(axis=0), weights)

before = kernels.off_diagonal_mean(kernels.psi_matrix(shocks, k))
after = kernels.off_diagonal_mean(kernels.psi_matrix(residuals, k))
limit = LimitCurve(df)(t.ppf(1 - k / n, df) / p)

print(f"Independent shocks:     {before:.3f}")
print(f"After internal removal: {after:.3f}")
print(f"Theoretical limit:      {limit:.3f}")
```

```text
Independent shocks:     0.508
After internal removal: 0.845
Theoretical limit:      0.828
```

The coefficient equals 0.5 under independence and is at most 1.

## Reproducing the paper

The result tables are included, so the figures can be redrawn without the price data:

```bash
python run_all.py figures
```

To run a single experiment, or all of them followed by the figures:

```bash
python run_all.py e1_collapse
python run_all.py
```

The full run takes more than 15 hours; `e3_direction` and `e4_real_factor` account for most of it. Finished parts are saved, so an interrupted run resumes where it stopped. Every experiment has a fixed random seed.

| Module | Question | Paper |
|---|---|---|
| `e1_collapse` | Do the coefficients follow one curve in λ? | Figures 1, S1 |
| `e2_heterogeneous` | Does the prediction hold for unequal loadings and estimated factors? | Figure 2, Table S20 |
| `e3_direction` | When does factor removal reverse a true direction? | Figures 3, S2–S5 |
| `e4_real_factor` | How much does internal removal raise the coefficient on stocks? | Table 1, Figures 4, S6 |
| `e5_common_volatility` | Can common volatility explain the mean coefficient? | Figure 5 |
| `e6_direction_power` | Can the sample reveal individual directions? | Figure S9 |
| `e7_sector` | Do the strongest pairs share a sector? | Figure S7, Table S15 |
| `e8_dimension` | Does the ordering follow the market loadings? | Figure S8, Table S17 |
| `e9_robustness` | Do group composition and block length matter? | Table S2 |
| `e10_diagnostics` | Is the sector concentration larger than chance? | Section S4 |
| `e11_gaussian_reference` | How much of the increase do Gaussian shocks produce? | Table 1 |
| `e12_sector_factor` | Does a sector factor behave like the market factor? | Tables S3, S16 |
| `e13_reference_checks` | Do correlation and common volatility explain the increase? | Tables S4, S5 |
| `e14_price_limits` | What do daily price limits change? | Table S7 |
| `e15_unequal_direction` | Are directions recovered with unequal loadings? | Table S6 |
| `e16_raw_returns` | Do the results hold without the GARCH filter? | Figure 4, Table S8 |
| `e17_matched_limits` | Do the references match under the same price limits? | Table S10 |
| `e18_heavy_factor` | What does a heavy-tailed market factor change? | Table S9 |
| `e19_factor_conditions` | When is an external factor reliable? | Table S11 |
| `e20_descriptive_checks` | How much do single networks change? | Table S14 |
| `e21_text_checks` | Counts quoted in the text | Sections 3 and 4 |
| `e22_empirical_margins` | Are the heavy tails of single stocks sufficient? | Tables 2, S18 |
| `e23_slope_correction` | Why does λ overstate differences between pairs? | Table S19 |
| `e24_single_stock` | Does a single stock drive the sector concentration? | Table S1 |

## Data

The stock analysis uses daily prices from the Ho Chi Minh Stock Exchange, ending on 25 November 2026. The prices were downloaded through [vnstock](https://github.com/thinh-vu/vnstock) and are subject to the provider's terms, so **they are not included**. The simulations `e1`, `e2`, `e3`, `e15`, `e19` and `e23` do not require them.

To run the stock analysis, place these files in `data/raw/`:

```text
hose_ohlcv_long.csv   extended_ohlcv_long.csv   hose_close_wide.csv   vnindex_ohlcv.csv
```

The code checks each file against a SHA-256 hash and stops if it differs from the version used in the paper. A new download may therefore be rejected, because providers revise adjusted prices.

The repository includes the stock lists and sector groups (`data/reference/`), the fitted GARCH parameters and the data manifest (`data/processed/`).

## Project structure

```text
├── run_all.py            Runs the experiments and draws the figures
├── src/
│   ├── tailfactor/       Library: estimators, factor removal, limit curve, data preparation
│   └── experiments/      One module per experiment, plus figures.py
├── tests/                Unit tests and comparisons with direct calculations
├── data/                 Stock lists, model parameters and manifest
└── report/
    ├── table/            Result tables (CSV) and summaries (JSON)
    └── figure/           Figures (PDF and PNG)
```

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `TAILFACTOR_RAW` | `data/raw` | Folder with the price files |
| `TAILFACTOR_REFERENCE` | `data/reference` | Folder with the stock lists |
| `TAILFACTOR_WORKERS` | CPU count minus 2 | Number of worker processes |
| `TAILFACTOR_CHECKPOINTS` | `~/.cache/tailfactor` | Folder for saved partial results |

## Tests

```bash
python -m pytest
```

Tests that need the price data are skipped when the files are missing.

## Citation

If you use this code, please cite the paper:

```bibtex
@unpublished{PhamTran2026,
  author = {Pham, Khanh Huong and Tran, Anh Tu},
  title  = {Finite-Size Effects of Factor Removal on Extremal Dependence in Stock Returns},
  year   = {2026},
  note   = {Manuscript, Hanoi University of Science and Technology},
  url    = {https://github.com/khanhhun2k5/tailfactor}
}
```

The two-sided coefficient and the EASE algorithm were introduced by Gnecco, Meinshausen, Peters and Engelke in [*Causal discovery in heavy-tailed models*](https://doi.org/10.1214/20-AOS2021) (Annals of Statistics, 2021).

## License

The code is released under the [MIT License](LICENSE). The market data are not covered by this license and remain subject to the provider's terms.
