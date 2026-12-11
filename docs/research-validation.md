# Financial ML research validation

`pwb.research_validation.PurgedCombinatorialCV` provides positional split
indices for purged K-fold (one test group) and combinatorial purged
cross-validation (CPCV). It accepts datetime-like closed information
intervals. Equal start timestamps are grouped together, including asset
panels. Groups are contiguous in chronological order and balanced by
distinct start timestamps rather than row count.

```python
import pandas as pd
from pwb.research_validation import PurgedCombinatorialCV

starts = pd.date_range("2020-01-01", periods=300, freq="D")
ends = starts + pd.Timedelta(days=5)
cv = PurgedCombinatorialCV(starts, ends, n_groups=6, n_test_groups=2,
                           embargo_periods=2)
splits = list(cv.split())  # 15 splits
paths = cv.path_assignment()  # 5 paths x 6 groups
```

For each split fit a **fresh** model and preprocessing pipeline only on
`train` and predict on `test`. Keep actual information availability and
label completion times, not nominal period dates. Use closed interval
overlap; touching endpoints are purged. Embargo counts distinct observed
start timestamps strictly after the latest test interval end of each
contiguous test block. This explicit conservative convention is not the
only possible embargo convention.

For each path, stitch the group predictions from the indicated split ID,
using `group_indices(group)`. Fit once per split, not once per path. Run
each chronological prediction path through the documented Tradewind
execution interface with continuous positions and realistic transaction
costs. Do not concatenate independently reset equity curves. There is no
automatic model training, path backtester or performance estimator here.

CPCV paths are dependent and may train on dates later than their test
groups. Use a separate untouched chronological holdout and forward-only
simulation for deployment claims. Do not tune on the final holdout.
Purging cannot compensate for globally fitted features or unavailable
data. If all training observations are purged, redesign the experiment.

Reference: Marcos López de Prado, *Advances in Financial Machine
Learning* (2018), chapters 7 and 12. Original implementation of the
mathematical interval rule, no mlfinlab code imported or copied.
