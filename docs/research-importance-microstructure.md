# Feature importance and microstructure diagnostics

`pwb.research_importance.purged_feature_importance` supports held-out
permutation score drop (MDA-style), single feature scores (SFI), and
fold-local impurity importance (MDI). Supply a PurgedCombinatorialCV with
actual information intervals, explicit scorer and cloneable sklearn model
or pipeline. Every fit is fresh; preprocess only inside each fit. Report
per-split values, not iid error bars on correlated CPCV paths. For SFI,
the raw score is not a score drop. For MDI, the estimator must expose one
importance per input feature; transformed-feature mappings need a separate
implementation. Ordinary permutation can break time dependence and
feature relationships: do not infer causal or statistically significant
effects. Keep the final holdout outside feature selection.

```python
from sklearn.ensemble import RandomForestClassifier
from pwb.research_importance import purged_feature_importance
result = purged_feature_importance(
    RandomForestClassifier(n_estimators=100, random_state=42),
    X, y, cv, scoring="balanced_accuracy", method="permutation", seed=42)
```

`pwb.research_microstructure` exposes tick-rule aggressor proxies, Roll
spread (price units, undefined if covariance positive), Amihud illiquidity
(absolute returns per quote-currency notional), discrete Shannon entropy
and conditional plug-in entropy. Use observed trades/returns of a single
asset and only trailing observations at the decision point. Price changes
are not exchange aggressor labels. Spread/illiquidity estimators are not
a complete fee or market-impact model. Encode symbols and fit bin edges
on training data only; finite-sample and alphabet/order choices matter.
For cross-asset comparisons, align currency, units and frequency. No
adaptive estimators, structural-break tests or Kontoyiannis estimator
are implemented here.

References: López de Prado, *Advances in Financial Machine Learning*
(2018), chapters 8, 18 and 19; Roll (1984); Amihud (2002).
Original implementations based on mathematical definitions. No source
code from the restrictive mlfinlab fork is redistributed.
