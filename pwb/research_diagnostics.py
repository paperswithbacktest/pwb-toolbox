"""Selection sensitivity, track record length and concurrent signal sizing.

References: Bailey and Lopez de Prado (2012, 2014); AFML chapters 10, 14.
Trial clustering follows the documented PWB website convention: average
linkage on absolute return correlations and within-cluster participation
ratios, with a conservative floor. It is a heuristic, not a derivation of
the distribution of the maximum Sharpe of correlated strategies.
"""
from dataclasses import dataclass
from math import ceil, isfinite
from numbers import Integral

import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from scipy.stats import norm

from .research_statistics import (
    SharpeEstimate, probabilistic_sharpe_ratio, deflated_sharpe_ratio,
)


@dataclass(frozen=True)
class TrialDependence:
    raw_trials: int
    effective_trials: float
    rounded_trials: int
    clusters: tuple
    unmeasured: tuple


def effective_trial_count(candidate_returns, *, threshold=.9, min_overlap=30,
                          unobserved_trials=0):
    """Estimate a sensitivity count from aligned candidate return columns.

    NaN denotes unmeasured dates; infinities are invalid. Pairwise Pearson
    uses shared finite observations and requires min_overlap; otherwise
    the pair has zero similarity (not proof of independence). All
    candidates count, including all-missing or constant columns. Missing
    pairs cannot enter the same cluster via transitive linkage unless the
    average meets the threshold. Unobserved trials add one each.
    Group by average linkage of 1-|rho|, then sum k^2 / sum(rho^2)
    per cluster. Floor at two for multiple trials. Round up for the DSR
    API; also report full raw count as a sensitivity case.
    """
    r=np.asarray(candidate_returns,dtype=float)
    if r.ndim!=2 or not r.shape[0] or not r.shape[1] or np.isinf(r).any():
        raise ValueError("need aligned 2D returns; NaN is the only missing marker")
    if not isfinite(threshold) or not 0<threshold<=1:
        raise ValueError("threshold must be in (0,1]")
    if (isinstance(min_overlap,bool) or not isinstance(min_overlap,Integral) or min_overlap<3
            or isinstance(unobserved_trials,bool) or not isinstance(unobserved_trials,Integral)
            or unobserved_trials<0):
        raise ValueError("invalid overlap or unobserved trial count")
    n=r.shape[1]
    rho=np.eye(n)
    measured=np.zeros(n,dtype=bool)
    for i in range(n):
        x=r[np.isfinite(r[:,i]),i]
        measured[i]=len(x)>=min_overlap and np.ptp(x)>0
        for j in range(i):
            keep=np.isfinite(r[:,i])&np.isfinite(r[:,j])
            if keep.sum()<min_overlap:
                continue
            x,y=r[keep,i],r[keep,j]
            # Standardize scale before covariance to avoid units overflow.
            sx,sy=np.max(np.abs(x)),np.max(np.abs(y))
            if sx==0 or sy==0:
                continue
            x,y=x/sx,y/sy
            x,y=x-x.mean(),y-y.mean()
            den=np.linalg.norm(x)*np.linalg.norm(y)
            if den>0:
                rho[i,j]=rho[j,i]=np.clip(x@y/den,-1,1)
    if n==1:
        labels=np.ones(1,dtype=int)
    else:
        d=1-np.abs(rho)
        np.fill_diagonal(d,0.)
        labels=fcluster(linkage(squareform(d,checks=False),method="average"),
                        t=1-threshold,criterion="distance")
    groups=tuple(sorted((tuple(map(int,np.flatnonzero(labels==g)))
                         for g in np.unique(labels)),key=lambda a:(-len(a),a)))
    count=float(unobserved_trials)
    for group in groups:
        a=rho[np.ix_(group,group)]
        count+=len(group)**2/float(np.sum(a*a))
    raw=n+int(unobserved_trials)
    count=float(np.clip(count,min(2,raw),raw))
    return TrialDependence(raw,count,min(raw,ceil(count-1e-12)),groups,
                           tuple(map(int,np.flatnonzero(~measured))))


def dsr_sensitivity(estimate, trial_sharpe_std, dependence):
    """Report DSR using heuristic rounded and undiscounted trial counts.

    Both use the same explicitly supplied cross-trial Sharpe dispersion;
    never estimate missing Sharpe ratios from the winning variant.
    """
    return {"effective_count_dsr":deflated_sharpe_ratio(
                estimate,trial_sharpe_std,dependence.rounded_trials),
            "raw_count_dsr":deflated_sharpe_ratio(
                estimate,trial_sharpe_std,dependence.raw_trials)}


def minimum_track_record_length(estimate: SharpeEstimate, *, benchmark_sharpe=0.,
                                confidence=.95):
    """Invert the same one-sided PSR approximation for observation count.

    Uses native-frequency Sharpe and Pearson kurtosis, and assumes moments
    remain stable. Returns infinity when observed Sharpe does not exceed
    the benchmark. This is not a forecast or serial-dependence correction.
    """
    # Reuse the published PSR input validation and variance convention.
    probabilistic_sharpe_ratio(estimate,benchmark_sharpe)
    if not isfinite(confidence) or not .5<confidence<1:
        raise ValueError("confidence must be in (0.5,1)")
    s=estimate.sharpe
    if s<=benchmark_sharpe:
        return float("inf")
    v=1-estimate.skewness*s+(estimate.kurtosis-1)*s*s/4
    n=1+v*(norm.ppf(confidence)/(s-benchmark_sharpe))**2
    return max(4,ceil(n)) if isfinite(n) else float("inf")


def average_active_bets(decisions, starts, ends, sizes):
    """Average signed active signals at decision times, [start, end).

    All times are explicit datetimes and sizes are in [-1,1]. End is the
    actual expiry/closure known at the decision, not a future realized
    label end imported from a backtest. The caller must enforce availability
    and use an event-driven update if closures are only known later.
    No active bet gives zero. Does not size across assets or place orders.
    """
    from .research_validation import _timestamps
    t,a,b=(_timestamps(v) for v in (decisions,starts,ends))
    m=np.asarray(sizes,dtype=float)
    if (len(a)!=len(b) or m.shape!=(len(a),) or np.any(b<=a)
            or not np.isfinite(m).all() or np.any(np.abs(m)>1)
            or np.any(t[1:]<t[:-1])):
        raise ValueError("invalid decision times, active intervals or sizes")
    # Sweep start and end events; aggregate all events at a timestamp
    # before computing exposure there. O((n+m) log n) sorting.
    order_a=np.argsort(a,kind="stable")
    order_b=np.argsort(b,kind="stable")
    i=j=0
    count=0
    total=0.
    result=np.zeros(len(t))
    for k,now in enumerate(t):
        while i<len(a) and a[order_a[i]]<=now:
            total+=m[order_a[i]]
            count+=1
            i+=1
        while j<len(b) and b[order_b[j]]<=now:
            total-=m[order_b[j]]
            count-=1
            j+=1
        if count:
            result[k]=np.clip(total/count,-1,1)
        else:
            total=0.
    return result
