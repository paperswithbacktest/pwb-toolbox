# Financial event data and conviction sizing

Based on López de Prado, *Advances in Financial Machine Learning* (2018),
chapters 2, 3, 4 and 10; independent implementations of the mathematical
methods. No mlfinlab code redistributed.

- `pwb.research_events.activity_bars(trades, threshold, kind="dollar")`:
  standard tick, volume and quote-notional bars on ordered executions of
  one instrument. Overshooting trades are indivisible; no threshold carry.
  The final partial bar is omitted unless requested. This is not an
  imbalance/run bar implementation. Select thresholds on training history,
  validate timestamp ordering and use actual trade data; do not pretend
  minute OHLCV rows are individual executions. PWB data availability and
  rights depend on the dataset and account.
- `cusum_events(close, threshold)`: symmetric cumulative log-return filter
  with independently reset accumulators. A time-varying threshold must be
  predetermined at the decision timestamp; estimate it causally outside
  the function. Output is an event timestamp, not a trading signal.
- `pwb.research_sampling.event_indicator(bars, starts, ends)`: dense
  bar-by-event matrix of **return** endpoints in (start, end], on a shared
  calendar. Use only a training fold and one return series; bound memory.
  Do not combine independent assets' return attribution in a single matrix.
  `return_attribution_weights` takes aligned log returns, apportions each
  return across concurrent events and returns absolute event contributions
  normalized to mean one. Zero total attribution is rejected.
- `pwb.research_sizing.probability_bet_size(p, side=1)`: normal-CDF
  conviction transform relative to chance class probability. Use calibrated
  out-of-sample probabilities; default prohibits reversal below chance.
  Apply caps, financing, risk budgets and actual order execution separately
  in Tradewind; this is not a Kelly-optimal allocation.

All methods are deterministic except explicitly seeded sampling in the
existing sequential bootstrap. They do not prove an economic edge.
