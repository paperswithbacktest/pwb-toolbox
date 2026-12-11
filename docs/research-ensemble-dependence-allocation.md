# Ensembles, dependence and clustered allocation

- `pwb.research_ensemble.orthogonal_features`: unfitted standardized PCA
  pipeline. Place it inside the model pipeline fitted on training only.
  `fit_sequential_bagging` draws training-fold event rows with the existing
  sequential bootstrap, fits fresh classifiers and averages probabilities
  aligned by class. Stores sampled indices, does not claim naive OOB validity.
  Avoid test labels in the indicator and bound the dense matrix.
- `pwb.research_dependence`: empirical discrete mutual information,
  variation of information (optional normalization by joint entropy),
  and biased sample distance correlation. Use training-only discretization
  and aligned observations. No p-values or independence test, no unbiased
  U-centering. Distance correlation is quadratic memory with a size guard.
- `pwb.research_cluster_allocation.nested_minimum_variance`:
  covariance-only two-level NCO-style optimization, long-only, using a fixed
  number of Ward clusters. Inner and outer minimum variance are solved with
  SLSQP; the outer covariance is compressed from the same training
  covariance, not an OOS cluster-return estimate. No automatic cluster-count
  or denoising. `herc_volatility` uses inverse standalone volatility in
  terminal clusters and splits dendrogram capital by terminal cluster
  risks; this is a fixed-cut volatility HERC-style variant, not a guarantee
  of exact equal marginal contributions. Both return weights, cluster IDs
  and cluster capital weights. Choose cluster count on training data only,
  compare with HRP/equal weight and stress covariance estimation. Use actual
  execution and costs in Tradewind; no implicit risk caps or order placement.

References: López de Prado, AFML chapters 4, 6, 8, 16, 18; Raffinot (2018),
*The Hierarchical Equal Risk Contribution Portfolio*; López de Prado (2019),
*A Robust Estimator of the Efficient Frontier*; Székely et al. (2007),
doi:10.1214/009053607000000505. Original implementations, no mlfinlab code.
