# Trial-count sensitivity and active bet aggregation

`pwb.research_diagnostics.effective_trial_count` accepts aligned candidate
returns, with NaN for missing observations. It uses average linkage on
absolute pairwise correlations, participation ratios within clusters and
a floor of two for multiple trials (the existing PWB website convention).
Unobserved trials count independently; short or constant series cannot
be presumed redundant. The result is a sensitivity heuristic, not an
exact effective number for the maximum Sharpe distribution.

```python
from pwb.research_statistics import estimate_sharpe
from pwb.research_diagnostics import effective_trial_count, dsr_sensitivity
d = effective_trial_count(candidate_returns, unobserved_trials=failed_count)
result = dsr_sensitivity(estimate_sharpe(winner_returns), trial_sharpe_std, d)
```

Supply the cross-trial Sharpe standard deviation in the same native
frequency. Report full raw and discounted counts, thresholds, overlap and
sensitivity; never invent missing trial returns or dispersion. The website
uses date-keyed NAV and may have different eligibility and trial-accounting
rules; these functions do not promise exact parity with those readings.

`minimum_track_record_length` inverts the PSR formula for a specified
one-sided confidence and benchmark, assuming unchanged observed moments.
It reports observation count, not calendar days, and cannot correct
autocorrelation or guarantee future significance.

`average_active_bets` averages simultaneous signed targets over half-open
active intervals. Event end must be a scheduled expiry or closure already
known at decision time; never use future triple-barrier outcomes to decide
past active exposures. Risk and portfolio limits and actual Tradewind
execution remain separate. References: Bailey and López de Prado,
The Sharpe Ratio Efficient Frontier (2012), The Deflated Sharpe Ratio
(2014), and AFML chapter 10.
