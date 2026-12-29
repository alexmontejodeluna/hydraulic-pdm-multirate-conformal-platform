"""Static LAC, Class-Conditional Mondrian LAC, and Online ACI conformal predictors."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from hydraulic_pdm_ai.config import (
    ACI_GAMMA,
    ACI_WINDOW,
    CONFORMAL_ALPHA,
    RECALIBRATION_SET_SIZE_THRESHOLD,
)


def finite_sample_quantile(scores: np.ndarray, alpha: float) -> float:
    arr = np.asarray(scores, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return 1.0
    level = min(1.0, max(0.0, np.ceil((n + 1) * (1.0 - alpha)) / n))
    return float(np.quantile(arr, level, method="higher"))


class StaticConformalLAC:
    def __init__(self, alpha: float = CONFORMAL_ALPHA) -> None:
        self.alpha = float(alpha)
        self.q_hat_: float = 1.0

    def fit(self, probs_cal: np.ndarray, y_cal: np.ndarray) -> "StaticConformalLAC":
        scores = 1.0 - probs_cal[np.arange(len(y_cal)), y_cal]
        self.q_hat_ = finite_sample_quantile(scores, self.alpha)
        return self

    def predict_sets(self, probs: np.ndarray) -> np.ndarray:
        sets = (1.0 - probs) <= self.q_hat_
        # Ensure non-empty fallback to argmax
        empty = ~np.any(sets, axis=1)
        if np.any(empty):
            sets[empty, np.argmax(probs[empty], axis=1)] = True
        return sets


class MondrianConformalLAC:
    """Class-conditional conformal prediction (separate q_hat per fault severity class)."""

    def __init__(self, n_classes: int, alpha: float = CONFORMAL_ALPHA) -> None:
        self.n_classes = int(n_classes)
        self.alpha = float(alpha)
        self.q_hats_: np.ndarray = np.ones(self.n_classes, dtype=np.float64)

    def fit(self, probs_cal: np.ndarray, y_cal: np.ndarray) -> "MondrianConformalLAC":
        fallback = finite_sample_quantile(1.0 - probs_cal[np.arange(len(y_cal)), y_cal], self.alpha)
        q_hats = np.full(self.n_classes, fallback, dtype=np.float64)
        for c in range(self.n_classes):
            m = y_cal == c
            if np.sum(m) >= 10:
                q_hats[c] = finite_sample_quantile(1.0 - probs_cal[m, c], self.alpha)
        self.q_hats_ = q_hats
        return self

    def predict_sets(self, probs: np.ndarray) -> np.ndarray:
        sets = (1.0 - probs) <= self.q_hats_[None, :]
        empty = ~np.any(sets, axis=1)
        if np.any(empty):
            sets[empty, np.argmax(probs[empty], axis=1)] = True
        return sets


@dataclass
class OnlineACIResult:
    pred_sets: np.ndarray
    covered: np.ndarray
    set_sizes: np.ndarray
    alpha_t_trace: np.ndarray
    final_alpha_t: float
    final_q_hat: float


class OnlineACIConformal:
    """Causal 1-step-ahead Adaptive Conformal Inference (Gibbs & Candès, 2021)."""

    def __init__(
        self,
        alpha: float = CONFORMAL_ALPHA,
        gamma: float = ACI_GAMMA,
        window: int = ACI_WINDOW,
        set_size_alert_threshold: float = RECALIBRATION_SET_SIZE_THRESHOLD,
    ) -> None:
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.window = int(window)
        self.set_size_alert_threshold = float(set_size_alert_threshold)

    def run_stream(
        self,
        init_probs: np.ndarray,
        init_y: np.ndarray,
        stream_probs: np.ndarray,
        stream_y: np.ndarray,
    ) -> OnlineACIResult:
        history: deque[float] = deque(maxlen=self.window)
        init_scores = 1.0 - init_probs[np.arange(len(init_y)), init_y]
        for s in init_scores[-self.window :]:
            history.append(float(s))

        alpha_t = self.alpha
        n, k = stream_probs.shape
        pred_sets = np.zeros((n, k), dtype=bool)
        covered = np.zeros(n, dtype=bool)
        set_sizes = np.zeros(n, dtype=np.int64)
        alpha_trace = np.zeros(n, dtype=np.float64)

        for t in range(n):
            q_hat = finite_sample_quantile(np.fromiter(history, dtype=np.float64), alpha_t)
            p_t = stream_probs[t]
            c_t = (1.0 - p_t) <= q_hat
            if not np.any(c_t):
                c_t[int(np.argmax(p_t))] = True

            y_t = int(stream_y[t])
            is_cov = bool(c_t[y_t])
            err_t = 0.0 if is_cov else 1.0

            pred_sets[t] = c_t
            covered[t] = is_cov
            set_sizes[t] = int(np.sum(c_t))
            alpha_trace[t] = alpha_t

            history.append(float(1.0 - p_t[y_t]))
            alpha_t = float(np.clip(alpha_t + self.gamma * (self.alpha - err_t), 0.001, 0.999))

        return OnlineACIResult(
            pred_sets=pred_sets,
            covered=covered,
            set_sizes=set_sizes,
            alpha_t_trace=alpha_trace,
            final_alpha_t=float(alpha_t),
            final_q_hat=float(finite_sample_quantile(np.fromiter(history, dtype=np.float64), alpha_t)),
        )
