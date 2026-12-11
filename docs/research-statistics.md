# Research statistics

Research diagnostics in `pwb.research_statistics` are independent of data access
and the backtesting engine. Feed them equally spaced **excess returns**, not NAV
levels or annualized Sharpe ratios.

```python
import numpy as np
from pwb.research_statistics import (
    estimate_sharpe, probabilistic_sharpe_ratio, deflated_sharpe_ratio,
)

# Synthetic example: independent daily excess returns, not a trading strategy.
rng = np.random.default_rng(42)
returns = rng.normal(0.0004, 0.01, 1000)
estimate = estimate_sharpe(returns)
print(probabilistic_sharpe_ratio(estimate))
# Illustrative inputs, not inferred from the winning strategy:
print(deflated_sharpe_ratio(estimate, trial_sharpe_std=0.03,
                           independent_trials=20))
```

For Tradewind backtests, construct an aligned periodic excess-return series
from observed NAV (simple returns and a matching risk-free series). Account for
cash flows, missing dates, and consistent valuation timing before computing.
Never drop periods solely because a strategy had no exposure.

PSR uses the native-frequency Sharpe, sample size, skewness and Pearson
kurtosis. DSR uses the same formula against an extreme-value approximation
of the best Sharpe under a zero-mean normal selection null. Supply a
cross-trial dispersion and a defensible number of independent trials; retain
all tried variants and document dependencies. A single trial uses a zero
threshold. No automated effective-trial estimator is supplied.

These asymptotic diagnostics do not adjust for serial correlation, do not
replace chronological validation, and do not predict future profitability.
The approximation of the expected maximum is particularly coarse for few
trials. Four observations is an input validity floor, not a reliable sample
size. Use independent validation and sensitivity to the selection assumptions.

References: Bailey and López de Prado (2012), *The Sharpe Ratio Efficient
Frontier*; Bailey and López de Prado (2014), [The Deflated Sharpe Ratio](https://doi.org/10.3905/jpm.2014.40.5.094).
Independent implementation from the published mathematical definitions; no
mlfinlab source imported or copied.
