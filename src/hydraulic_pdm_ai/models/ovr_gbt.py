"""Pure NumPy One-vs-Rest histogram-binned gradient boosted stumps."""

from __future__ import annotations

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


class _BinaryHistBoostedStumps:
    def __init__(
        self,
        n_estimators: int = 45,
        learning_rate: float = 0.22,
        n_bins: int = 16,
        l2_reg: float = 2.0,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.n_bins = int(n_bins)
        self.l2_reg = float(l2_reg)
        self.base_score_: float = 0.0
        self.stumps_: list[tuple[int, float, float, float]] = []

    def fit(self, X: np.ndarray, y: np.ndarray, bin_edges: list[np.ndarray], X_binned: np.ndarray) -> "_BinaryHistBoostedStumps":
        n, d = X.shape
        pos_rate = float(np.clip(np.mean(y), 1e-4, 1.0 - 1e-4))
        self.base_score_ = float(np.log(pos_rate / (1.0 - pos_rate)))
        raw = np.full(n, self.base_score_, dtype=np.float64)
        self.stumps_ = []
        b = self.n_bins

        for _ in range(self.n_estimators):
            p = _sigmoid(raw)
            g = p - y
            h = np.maximum(p * (1.0 - p), 1e-6)
            G_tot = float(np.sum(g))
            H_tot = float(np.sum(h))

            best_gain = -1.0
            best_feat = 0
            best_bin = 0
            best_wl = 0.0
            best_wr = 0.0

            for j in range(d):
                bins = X_binned[:, j]
                G_bin = np.bincount(bins, weights=g, minlength=b)
                H_bin = np.bincount(bins, weights=h, minlength=b)
                G_left = np.cumsum(G_bin)[:-1]
                H_left = np.cumsum(H_bin)[:-1]
                G_right = G_tot - G_left
                H_right = H_tot - H_left
                score = (
                    (G_left * G_left) / (H_left + self.l2_reg)
                    + (G_right * G_right) / (H_right + self.l2_reg)
                )
                k = int(np.argmax(score))
                gain = float(score[k])
                if gain > best_gain:
                    best_gain = gain
                    best_feat = j
                    best_bin = k
                    best_wl = float(-G_left[k] / (H_left[k] + self.l2_reg))
                    best_wr = float(-G_right[k] / (H_right[k] + self.l2_reg))

            thresh = float(bin_edges[best_feat][min(best_bin, len(bin_edges[best_feat]) - 1)])
            raw += self.learning_rate * np.where(X_binned[:, best_feat] <= best_bin, best_wl, best_wr)
            self.stumps_.append((best_feat, thresh, self.learning_rate * best_wl, self.learning_rate * best_wr))
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        raw = np.full(X.shape[0], self.base_score_, dtype=np.float64)
        for feat, thresh, wl, wr in self.stumps_:
            raw += np.where(X[:, feat] <= thresh, wl, wr)
        return raw


class OvRHistGBT:
    def __init__(
        self,
        n_classes: int = 4,
        n_estimators: int = 45,
        learning_rate: float = 0.22,
        n_bins: int = 16,
        l2_reg: float = 2.0,
    ) -> None:
        self.n_classes = int(n_classes)
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.n_bins = int(n_bins)
        self.l2_reg = float(l2_reg)
        self.estimators_: list[_BinaryHistBoostedStumps] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "OvRHistGBT":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        n, d = X.shape
        qs = np.linspace(0.0, 1.0, self.n_bins + 1)[1:-1]
        bin_edges: list[np.ndarray] = []
        X_binned = np.empty((n, d), dtype=np.int32)
        for j in range(d):
            edges = np.quantile(X[:, j], qs)
            bin_edges.append(edges)
            X_binned[:, j] = np.searchsorted(edges, X[:, j], side="left")

        self.estimators_ = []
        for c in range(self.n_classes):
            est = _BinaryHistBoostedStumps(
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                n_bins=self.n_bins,
                l2_reg=self.l2_reg,
            )
            est.fit(X, (y == c).astype(np.float64), bin_edges, X_binned)
            self.estimators_.append(est)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        logits = np.column_stack([est.decision_function(X) for est in self.estimators_])
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp = np.exp(np.clip(shifted, -40.0, 40.0))
        return exp / np.sum(exp, axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)
