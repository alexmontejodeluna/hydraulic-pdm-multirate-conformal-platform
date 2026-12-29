"""Signed log1p + z-score standardization (leak-free)."""

from __future__ import annotations

from typing import Any

import numpy as np


def signed_log1p(X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    return np.sign(arr) * np.log1p(np.abs(arr))


class SignedLogStandardScaler:
    def __init__(self, clip_z: float = 12.0) -> None:
        self.clip_z = float(clip_z)
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "SignedLogStandardScaler":
        Z = signed_log1p(X)
        self.mean_ = np.mean(Z, axis=0)
        std = np.std(Z, axis=0)
        self.std_ = np.where(std < 1e-8, 1.0, std)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Scaler must be fitted before transform")
        Z = signed_log1p(X)
        return np.clip((Z - self.mean_) / self.std_, -self.clip_z, self.clip_z)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def to_dict(self) -> dict[str, Any]:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Cannot serialize unfitted scaler")
        return {
            "clip_z": self.clip_z,
            "mean": [round(float(v), 8) for v in self.mean_],
            "std": [round(float(v), 8) for v in self.std_],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SignedLogStandardScaler":
        sc = cls(clip_z=float(data.get("clip_z", 12.0)))
        sc.mean_ = np.asarray(data["mean"], dtype=np.float64)
        sc.std_ = np.asarray(data["std"], dtype=np.float64)
        return sc
