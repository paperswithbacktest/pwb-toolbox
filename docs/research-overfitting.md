# Probability of backtest overfitting (CSCV)

`pwb.research_overfitting.probability_of_backtest_overfitting` applies
combinatorially symmetric cross-validation to a matrix of **fixed
candidate net excess returns**, not prices, NAV levels or fitted scores.
Rows must be aligned on the same chronological valuation grid; columns
must cover the actual set of variants considered for selection.

```python
import numpy as np
from pwb.research_overfitting import probability_of_backtest_overfitting

rng = np.random.default_rng(42)
# Synthetic random strategies, not empirical trading results.
returns = rng.normal(0, .01, size=(240, 20))
result = probability_of_backtest_overfitting(returns, n_blocks=8)
print(result.pbo, result.strict_below_median, len(result.splits))
# 70 symmetric partitions; no prediction of future returns.
```

For each symmetric partition, select the candidate with the best Sharpe
in sample and evaluate its rank among all candidates on the complementary
half. Relative rank = ascending rank/(number of candidates + 1).
PBO is the fraction of logits at or below zero, including exact median
ties. Also report the strictly-below-median fraction; for tied in-sample
winners, average each winner's contribution uniformly per partition.
Ties are not resolved by column ordering.

For Tradewind, record each complete candidate return series, including
unsuccessful candidates with valid results. Use the same frequency, dates,
cost assumptions and cash-flow treatment. Do not select only the winners.
The function rejects nonfinite inputs, incomplete blocks, and undefined
Sharpe ratios (including all-zero candidates). Document failed runs and
choose a defensible alternative evaluation protocol when valid returns
are unavailable; do not silently remove failed variants.

CSCV complements purged CV/CPCV and DSR; it does not refit models or
detect all look-ahead bias. The symmetric halves are not forward-only;
the partitions are dependent, and the estimated PBO is conditional on
the trial matrix and metric. It is not a calibrated probability that a
new strategy will lose money. Keep an independent prospective holdout.
Eight blocks is a configurable starting point, not a universal rule;
report block sensitivity and avoid excessive combinations.

Reference: Bailey, Borwein, López de Prado and Zhu (2017),
[The Probability of Backtest Overfitting](https://doi.org/10.21314/JCF.2016.322).
This implementation uses the published mathematical definitions; no
mlfinlab source imported or copied.
