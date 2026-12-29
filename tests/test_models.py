"""Offline unit tests for preprocessing, softmax, HistGBT, and conformal predictors."""

from __future__ import annotations

import numpy as np

from hydraulic_pdm_ai.models.conformal import (
    MondrianConformalLAC,
    OnlineACIConformal,
    StaticConformalLAC,
)
from hydraulic_pdm_ai.models.ovr_gbt import OvRHistGBT
from hydraulic_pdm_ai.models.preprocessing import SignedLogStandardScaler
from hydraulic_pdm_ai.models.softmax import MulticlassSoftmax


def test_scaler_roundtrip_and_negative_stability() -> None:
    X = np.array([[-500.0, 0.0, 10.0], [-1.0, 3.0, -25.0], [20.0, -2.0, 100.0]])
    sc = SignedLogStandardScaler().fit(X)
    Z1 = sc.transform(X)
    assert np.all(np.isfinite(Z1))
    Z2 = SignedLogStandardScaler.from_dict(sc.to_dict()).transform(X)
    assert np.allclose(Z1, Z2, atol=1e-6)


def test_softmax_learns_and_roundtrips() -> None:
    rng = np.random.default_rng(1)
    X = np.vstack([rng.normal(-2, 0.4, (40, 4)), rng.normal(0, 0.4, (40, 4)), rng.normal(2, 0.4, (15, 4))])
    y = np.array([0] * 40 + [1] * 40 + [2] * 15)
    m = MulticlassSoftmax(n_classes=3, l2=1e-2, lr=0.4, max_iter=200, class_balanced=True).fit(X, y)
    assert np.mean(m.predict(X) == y) > 0.95
    m2 = MulticlassSoftmax.from_dict(m.to_dict())
    assert np.allclose(m.predict_proba(X), m2.predict_proba(X), atol=1e-6)


def test_ovr_hist_gbt_valid_probabilities() -> None:
    rng = np.random.default_rng(3)
    X = rng.normal(size=(90, 6))
    y = (X[:, 0] > 0).astype(int) + (X[:, 1] > 0.5).astype(int)
    g = OvRHistGBT(n_classes=3, n_estimators=15, learning_rate=0.25, n_bins=8).fit(X, y)
    p = g.predict_proba(X)
    assert p.shape == (90, 3)
    assert np.allclose(np.sum(p, axis=1), 1.0, atol=1e-6)


def test_static_mondrian_and_online_aci_under_shift() -> None:
    rng = np.random.default_rng(9)
    iy = rng.integers(0, 3, size=100)
    ip = np.full((100, 3), 0.05)
    ip[np.arange(100), iy] = 0.90

    sy = rng.integers(0, 3, size=300)
    sp = np.full((300, 3), 0.25)
    sp[np.arange(300), (sy + 1) % 3] = 0.50

    st = StaticConformalLAC(0.05).fit(ip, iy)
    mo = MondrianConformalLAC(3, 0.05).fit(ip, iy)
    assert np.all(np.sum(mo.predict_sets(sp), axis=1) >= 1)
    s_cov = float(np.mean(st.predict_sets(sp)[np.arange(300), sy]))
    aci = OnlineACIConformal(0.05, gamma=0.03, window=80).run_stream(ip, iy, sp, sy)
    assert float(np.mean(aci.covered)) > s_cov + 0.50
