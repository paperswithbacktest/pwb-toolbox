# Structural breaks and time decay

`pwb.research_breaks.chow_test(X, y, split)` tests a fixed regression
break with a classical F statistic. The input design includes any
intercept/trend, and split is the first row of the second regime.
The p-value assumes a predetermined breakpoint and independent,
normal, homoskedastic errors; it is not valid for a scan over breaks
or for arbitrary financial serial dependence. Use robust inference or a
calibrated search procedure separately when those assumptions fail.

`adf_t_statistic` computes the level-coefficient t-statistic from an
ADF regression with fixed lag count and intercept (optional trend).
`bsadf_series` takes the maximum of these statistics over permitted
start dates for each endpoint. Inputs are ordered, consistently spaced
levels; warmup returns NaN; an optional max_window bounds the search and
changes the statistic. Complexity is high; set the regression budget.
The function uses only each endpoint's prefix; critical values and a
date-stamping rule are not supplied. Calibrate right-tail thresholds
for the exact monitoring protocol on independent null simulations.
Conventional ADF p-values are not valid for the supremum. These
statistics alone do not prove a bubble, regime, or tradable edge.

```python
from pwb.research_breaks import bsadf_series
stat = bsadf_series(log_price_levels, min_window=60, lags=1,
                    max_window=250, max_regressions=20_000)
```

`pwb.research_sampling.time_decay_factors(uniqueness, decay=.5)`
assigns piecewise-linear weights using cumulative positive event
uniqueness (oldest first), evaluated at each cumulative endpoint. For
nonnegative decay, the extrapolated value at cumulative zero is decay
and the final value is one. Negative decay removes an initial fraction
of cumulative uniqueness, then increases linearly. Apply only to
training-fold weights; re-normalize if required by the estimator.
Do not use the full sample's future uniqueness to build features.

References: Chow (1960), [Tests of Equality Between Sets of Coefficients
in Two Linear Regressions](https://doi.org/10.2307/1910133); Phillips,
Shi and Yu (2015), [Testing for Multiple Bubbles: Limit Theory of
Real-Time Detectors](https://doi.org/10.1111/iere.12131);
López de Prado, *Advances in Financial Machine Learning*, chapters 4
and 17. Independently implemented from mathematical definitions.
