"""Long-only nested minimum variance and volatility HERC-style allocation.

References: Lopez de Prado, A Robust Estimator of the Efficient Frontier
(2019); Raffinot, The Hierarchical Equal Risk Contribution Portfolio (2018).
Explicit cluster count and variance-based objectives: no automatic selection
or claim of equivalence to every NCO/HERC implementation.
"""
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from scipy.cluster.hierarchy import linkage, cut_tree, to_tree
from scipy.optimize import minimize
from scipy.spatial.distance import squareform


def _covariance(covariance):
    c = np.asarray(covariance,dtype=float)
    if (c.ndim!=2 or not c.shape[0] or c.shape[0]!=c.shape[1]
            or not np.isfinite(c).all() or np.any(np.diag(c)<=0)):
        raise ValueError("need finite square covariance with positive diagonal")
    c = c/np.max(np.diag(c))
    if not np.allclose(c,c.T,rtol=1e-8,atol=1e-12):
        raise ValueError("covariance must be symmetric")
    c = (c+c.T)/2
    if np.linalg.eigvalsh(c).min() < -1e-10:
        raise ValueError("covariance must be positive semidefinite")
    return c


def _partition(c, n_clusters):
    n=len(c)
    if isinstance(n_clusters,bool) or not isinstance(n_clusters,Integral) or not 1<=n_clusters<=n:
        raise ValueError("n_clusters must be between 1 and number of assets")
    if n==1:
        return np.zeros(1,dtype=int),None
    std=np.sqrt(np.diag(c))
    corr=np.clip(c/np.outer(std,std),-1,1)
    dist=np.sqrt((1-corr)/2)
    np.fill_diagonal(dist,0)
    tree=linkage(squareform(dist,checks=False),method="ward")
    return cut_tree(tree,n_clusters=[n_clusters]).ravel(),to_tree(tree)


def _minvar(c):
    if len(c)==1:
        return np.ones(1)
    scale=np.max(np.diag(c))
    if scale<=0:
        raise ValueError("cluster has zero variance")
    c=c/scale
    n=len(c)
    result=minimize(lambda w:float(w@c@w),np.full(n,1/n),
                    jac=lambda w:2*c@w,method="SLSQP",
                    bounds=[(0.,1.)]*n,
                    constraints=[{"type":"eq","fun":lambda w:w.sum()-1,
                                  "jac":lambda w:np.ones(n)}],
                    options={"ftol":1e-12,"maxiter":1000})
    w=result.x
    if (not result.success or not np.isfinite(w).all() or
            abs(w.sum()-1)>1e-7 or np.min(w)<-1e-7):
        raise ValueError("minimum-variance optimizer did not converge")
    w=np.maximum(w,0)
    return w/w.sum()


@dataclass(frozen=True)
class ClusterAllocation:
    weights: np.ndarray
    clusters: np.ndarray
    cluster_weights: np.ndarray


def nested_minimum_variance(covariance, *, n_clusters):
    """NCO-style two-level long-only minimum-variance allocation.

    Fit min-variance within each fixed Ward cluster; compress covariance
    using those inner weights; fit outer min-variance; multiply back.
    This is the covariance-only in-sample formulation, not an outer
    OOS-return estimator. Use only covariance estimated before rebalancing.
    No forecasts, cost constraints, denoising or cluster-count fitting.
    """
    c=_covariance(covariance)
    labels,_=_partition(c,n_clusters)
    groups=np.unique(labels)
    inner=np.zeros((len(c),len(groups)))
    for j,g in enumerate(groups):
        ix=np.flatnonzero(labels==g)
        inner[ix,j]=_minvar(c[np.ix_(ix,ix)])
    outer=_minvar(inner.T@c@inner)
    return ClusterAllocation(inner@outer,labels,outer)


def herc_volatility(covariance, *, n_clusters):
    """Volatility HERC-style allocation on a fixed cut of a Ward tree.

    Allocate inverse standalone volatility within terminal clusters,
    compute each cluster's portfolio volatility, then split top-down
    tree capital inversely to sums of terminal cluster volatilities
    on either branch. No automatic gap-statistic cluster count or other
    risk measure. This heuristic does not guarantee exact equal
    marginal risk contributions for correlated clusters.
    """
    c=_covariance(covariance)
    labels,root=_partition(c,n_clusters)
    groups=np.unique(labels)
    inner=np.zeros((len(c),len(groups)))
    risk=np.empty(len(groups))
    for j,g in enumerate(groups):
        ix=np.flatnonzero(labels==g)
        vol=np.sqrt(np.diag(c)[ix])
        w=vol.min()/vol
        w=w/w.sum()
        inner[ix,j]=w
        risk[j]=np.sqrt(max(0.,float(w@c[np.ix_(ix,ix)]@w)))
    if np.any(risk<=0) or not np.isfinite(risk).all():
        raise ValueError("terminal cluster risk must be positive")
    outer=np.zeros(len(groups))
    if root is None:
        outer[0]=1.
    else:
        def members(node):
            return np.unique(labels[np.asarray(node.pre_order(),dtype=int)])

        def allocate(node, capital):
            ids=members(node)
            if len(ids)==1:
                outer[ids[0]]=capital
                return
            left,right=members(node.left),members(node.right)
            if np.intersect1d(left,right).size:
                raise ValueError("cluster cut is inconsistent with dendrogram")
            rl,rr=risk[left].sum(),risk[right].sum()
            allocate(node.left,capital*rr/(rl+rr))
            allocate(node.right,capital*rl/(rl+rr))
        allocate(root,1.)
    return ClusterAllocation(inner@outer,labels,outer)
