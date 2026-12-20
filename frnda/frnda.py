"""FRNDA estimator for supervised feature extraction from vector data."""
from __future__ import annotations

from typing import Optional, Union

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from .choquet import AdditiveMeasure, FuzzyMeasure, TwoAdditiveMeasure
from .fuzzy_membership import fuzzy_knn_membership
from .graph import build_multi_scale_graphs
from .objective import trace_ratio_objective
from .optimize import frnda_optimize
from .scatter import fuzzy_scatter_matrices


class FRNDA(BaseEstimator, TransformerMixin):
    """Scikit-learn-compatible estimator for supervised feature extraction.

    The estimator combines fuzzy class memberships, within-/between-class
    scatter matrices, multi-scale neighborhood graph regularization, and
    Choquet-integral fusion into a learned linear projection.

    Parameters
    ----------
    n_components : int, default=4
        Requested output dimension.
    K_f : int, default=5
        Number of neighbors used to estimate fuzzy class memberships.
    m_f : float, default=2.0
        Fuzzy membership exponent; must be greater than one.
    scales : sequence of int
        Neighborhood sizes used to construct graph regularizers.
    lam, gamma : float
        Row-sparsity and graph-regularization weights.
    ridge : float, default=1e-6
        Diagonal regularization and smoothing value.
    measure : {'two-additive', 'additive'} or FuzzyMeasure
        Measure used to combine graph regularizers.
    mu_pairwise_scale : float, default=0.5
        Upper bound for generated pairwise interactions.
    max_iter : int, default=50
        Maximum number of optimization iterations.
    tol : float, default=1e-6
        Objective-change stopping tolerance.
    random_state : int or None
        Random seed for generated measure parameters.

    Attributes
    ----------
    W_ : ndarray
        Learned projection matrix.
    classes_ : ndarray
        Class labels corresponding to membership columns.
    U_ : ndarray
        Fuzzy class-membership matrix calculated during fitting.
    history_ : list of float
        Objective values recorded during optimization.
    n_iter_ : int
        Number of optimization iterations.
    converged_ : bool
        Whether the stopping tolerance was reached."""

    def __init__(self, n_components: int = 4, K_f: int = 5, m_f: float = 2.0,
                 scales=(3, 5, 7, 9, 11), lam: float = 1e-2, gamma: float = 1e-2,
                 ridge: float = 1e-6, measure: Union[str, FuzzyMeasure] = "two-additive",
                 mu_pairwise_scale: float = 0.5, max_iter: int = 50, tol: float = 1e-6,
                 random_state: Optional[int] = None):
        self.n_components = n_components
        self.K_f = K_f
        self.m_f = m_f
        self.scales = scales
        self.lam = lam
        self.gamma = gamma
        self.ridge = ridge
        self.measure = measure
        self.mu_pairwise_scale = mu_pairwise_scale
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    # -- internals -----------------------------------------------------
    def _resolve_measure(self, M: int) -> FuzzyMeasure:
        if isinstance(self.measure, FuzzyMeasure):
            if self.measure.n_scales != M:
                raise ValueError("Provided fuzzy measure is defined over "
                                  f"{self.measure.n_scales} scales but {M} "
                                  "scales were requested via `scales`.")
            return self.measure
        if self.measure == "additive":
            return AdditiveMeasure.uniform(M)
        if self.measure == "two-additive":
            rng = np.random.default_rng(self.random_state)
            return TwoAdditiveMeasure.random_supermodular(
                M, rng=rng, pairwise_scale=self.mu_pairwise_scale)
        raise ValueError(f"Unknown measure spec: {self.measure!r}")

    # -- public API ------------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray) -> "FRNDA":
        """fit functionality."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        n, d = X.shape
        p = min(self.n_components, d)

        U, classes = fuzzy_knn_membership(X, y, self.K_f, self.m_f)             # Membership calculation
        Sw, Sb, means, gmean = fuzzy_scatter_matrices(X, U, self.m_f,
                                                        ridge=self.ridge)         # Scatter calculation
        graphs = build_multi_scale_graphs(X, self.scales)                        # Graph calculation
        measure = self._resolve_measure(len(graphs.scales))                      # Scale measure

        result = frnda_optimize(Sw, Sb, graphs.B, measure, p=p,
                                 lam=self.lam, gamma=self.gamma, eps=self.ridge,
                                 max_iter=self.max_iter, tol=self.tol)            # Projection optimization

        self.W_ = result.W
        self.U_ = U
        self.classes_ = classes
        self.Sw_ = Sw
        self.Sb_ = Sb
        self.class_means_ = means
        self.global_mean_ = gmean
        self.graphs_ = graphs
        self.measure_ = measure
        self.history_ = result.history
        self.n_iter_ = result.n_iter
        self.converged_ = result.converged
        self.n_features_in_ = d
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Project X onto the learned subspace: Y = X @ W_."""
        check_is_fitted(self, "W_")
        X = np.asarray(X, dtype=float)
        return X @ self.W_

    def fit_transform(self, X: np.ndarray, y: Optional[np.ndarray] = None, **kwargs) -> np.ndarray:
        return self.fit(X, y).transform(X)

    def objective(self, W: Optional[np.ndarray] = None) -> float:
        """Re-evaluate J(W) at the given W (defaults to the fitted W_) --
        mostly useful for diagnostics and tests."""
        check_is_fitted(self, "W_")
        W = self.W_ if W is None else W
        return trace_ratio_objective(W, self.Sw_, self.Sb_, self.graphs_.B,
                                      self.measure_, self.lam, self.gamma, self.ridge)
