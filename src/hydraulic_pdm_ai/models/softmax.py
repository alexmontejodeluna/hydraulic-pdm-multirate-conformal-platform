"""Pure NumPy Nesterov-accelerated L2 multinomial softmax classifier."""

from __future__ import annotations

from typing import Any

import numpy as np


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(np.clip(shifted, -40.0, 40.0))
    return exp / np.sum(exp, axis=1, keepdims=True)


def compute_balanced_weights(y: np.ndarray, n_classes: int) -> np.ndarray:
    n = len(y)
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    present = counts > 0
    k_present = float(np.sum(present))
    w_cls = np.zeros(n_classes, dtype=np.float64)
    w_cls[present] = n / (k_present * counts[present])
    weights = w_cls[y]
    return weights / np.mean(weights)


class MulticlassSoftmax:
    def __init__(
        self,
        n_classes: int = 4,
        l2: float = 1e-2,
        lr: float = 0.35,
        max_iter: int = 350,
        class_balanced: bool = True,
        tol: float = 1e-6,
    ) -> None:
        self.n_classes = int(n_classes)
        self.l2 = float(l2)
        self.lr = float(lr)
        self.max_iter = int(max_iter)
        self.class_balanced = bool(class_balanced)
        self.tol = float(tol)
        self.W_: np.ndarray | None = None
        self.b_: np.ndarray | None = None
        self.n_iter_: int = 0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MulticlassSoftmax":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        n, d = X.shape
        k = self.n_classes

        Y = np.zeros((n, k), dtype=np.float64)
        Y[np.arange(n), y] = 1.0
        sw = compute_balanced_weights(y, k) if self.class_balanced else np.ones(n, dtype=np.float64)
        sw = sw[:, None] / float(n)

        W = np.zeros((d, k), dtype=np.float64)
        b = np.zeros(k, dtype=np.float64)
        W_prev = W.copy()
        b_prev = b.copy()
        prev_loss = float("inf")

        for it in range(1, self.max_iter + 1):
            beta = (it - 1.0) / (it + 2.0)
            W_y = W + beta * (W - W_prev)
            b_y = b + beta * (b - b_prev)

            probs = _softmax(X @ W_y + b_y)
            diff = (probs - Y) * sw
            grad_W = X.T @ diff + self.l2 * W_y
            grad_b = np.sum(diff, axis=0)

            W_next = W_y - self.lr * grad_W
            b_next = b_y - self.lr * grad_b

            probs_next = _softmax(X @ W_next + b_next)
            logp = np.log(np.clip(probs_next[np.arange(n), y], 1e-12, 1.0))
            loss = float(-np.sum(sw[:, 0] * logp) + 0.5 * self.l2 * np.sum(W_next * W_next))

            if loss > prev_loss + 1e-9:
                probs_cur = _softmax(X @ W + b)
                diff_cur = (probs_cur - Y) * sw
                W_next = W - (self.lr * 0.5) * (X.T @ diff_cur + self.l2 * W)
                b_next = b - (self.lr * 0.5) * np.sum(diff_cur, axis=0)
                W_prev, b_prev = W.copy(), b.copy()
                W, b = W_next, b_next
                probs_cur = _softmax(X @ W + b)
                logp_cur = np.log(np.clip(probs_cur[np.arange(n), y], 1e-12, 1.0))
                loss = float(-np.sum(sw[:, 0] * logp_cur) + 0.5 * self.l2 * np.sum(W * W))
            else:
                W_prev, b_prev = W, b
                W, b = W_next, b_next

            if abs(prev_loss - loss) < self.tol and it > 25:
                self.n_iter_ = it
                break
            prev_loss = loss
            self.n_iter_ = it

        self.W_ = W
        self.b_ = b
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.W_ is None or self.b_ is None:
            raise RuntimeError("MulticlassSoftmax must be fitted before prediction")
        return _softmax(np.asarray(X, dtype=np.float64) @ self.W_ + self.b_)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

    def to_dict(self) -> dict[str, Any]:
        if self.W_ is None or self.b_ is None:
            raise RuntimeError("Cannot serialize unfitted model")
        return {
            "n_classes": self.n_classes,
            "l2": self.l2,
            "class_balanced": self.class_balanced,
            "W": [[round(float(v), 8) for v in row] for row in self.W_],
            "b": [round(float(v), 8) for v in self.b_],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MulticlassSoftmax":
        m = cls(
            n_classes=int(data["n_classes"]),
            l2=float(data["l2"]),
            class_balanced=bool(data.get("class_balanced", True)),
        )
        m.W_ = np.asarray(data["W"], dtype=np.float64)
        m.b_ = np.asarray(data["b"], dtype=np.float64)
        return m
