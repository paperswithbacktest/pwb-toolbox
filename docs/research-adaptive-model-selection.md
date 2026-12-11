# Adaptive activity bars and nested model selection

The AFML research pipeline uses event-driven sampling, label information
intervals, selection isolation and calibrated probabilities (chapters 2,
7–10). These original reference implementations make the conventions explicit.

`pwb.research_adaptive_bars.adaptive_bars` takes ordered executions of one
instrument. Initial expected tick count and unconditional buy/sell activity
per tick must come from earlier calibration, never full-sample fitting.
The threshold for a bar is fixed at its open; tick and completed-bar EWMA
updates affect only later bars. Imbalance uses the absolute signed sum;
runs uses the larger cumulative side, not longest uninterrupted streak.
Optional length bounds and a positive threshold floor are stabilization
choices, not part of an exact unbounded estimator. Report cap closures,
warmup, units, and prefix invariance. Trade sides may be observed or
tick-rule proxies. No streaming state persistence or trade data access is
included.

`pwb.research_model_selection.purged_walk_forward` groups equal start dates,
keeps all training information ends strictly before each test start and
does not mechanically add an embargo after a test (future rows are never
eligible). Initial block is warmup. `nested_walk_forward` selects a grid
using inner trailing purged folds and reports outer predictions, scores and
all inner scores. Put scalers, encoders and feature selection inside the
estimator pipeline. Explicitly reserve a final prospective holdout outside
this function. Fix the grid before running and count candidates.

`calibrate_binary` fits sigmoid calibration on base-model out-of-fold
probabilities from trailing purged folds, then refits the base on the
supplied training set. Pass only outer-training data; evaluate Brier score,
log loss, reliability and sizing sensitivity on an independent period.
Use a fixed estimator, not a model already chosen on calibration outcomes.
The reference supports classes 0/1 and does not infer economic value from
calibration. Compare uncalibrated and constant-size baselines.

No new dependencies. References: Lopez de Prado, *Advances in Financial
Machine Learning* (Wiley, 2018), chapters 2, 7–10. No mlfinlab code copied.
