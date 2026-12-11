# Financial ML research methods

Original implementations based on Marcos López de Prado, *Advances in
Financial Machine Learning* (Wiley, 2018), chapters 3, 4, 5 and 16.
No mlfinlab code copied or imported.

- `pwb.research_labeling.triple_barrier(close, events)`: first observed
  close-to-close barrier touch, or expiry. Input target and side must be
  available at the start; output includes exit timestamp for purging.
  This explicit labeling convention is not a fill simulator. Floating-point
  threshold comparison is literal. Incomplete event windows are rejected.
  `meta_labels` produces binary positive-net-return labels from signed
  returns and supplied costs. Never use these outcomes as features.
- `pwb.research_features.fractional_difference(values, d)`: causal
  fixed-width binomial convolution, initial warmup NaNs. Select d,
  tolerance and all preprocessing inside training folds; test stationarity
  and memory retention separately. Does not fit a stationarity test.
- `pwb.research_sampling.average_uniqueness(indicator)` and
  `sequential_bootstrap(indicator, seed=42)`: dense reference functions
  for a binary bar-by-event matrix. Construct the matrix from training
  events only; bootstrap indices apply to that training fold.
- `pwb.research_allocation.hierarchical_risk_parity(covariance)`:
  long-only unit weights, single linkage and recursive bisection. Estimate
  covariance on data available at rebalance time; map weights back to
  the input asset order. Test turnover, fees, and portfolio constraints
  separately in Tradewind; weights are not executable orders.

These are numerical primitives, not complete strategies or guarantees of
robustness. No dataset credentials or internet access are necessary for
the synthetic unit tests.
