"""
Module 2 — Stage 3: XGBoost risk classifier + ensemble (paper Section III.B, step 3).

XGBoost aggregates:
  - crypto_valid (binary)
  - lstm_anomaly_score (float)
  - isolation_forest_score (float)
  - contextual features: product_category, market_region, hotspot_proximity

Ensemble: weighted average w=[0.5, 0.25, 0.25] over
  [xgboost_score, lstm_score, isolation_forest_score].

Config (paper Table II): 500 trees, depth 6, lr=0.05 → val AUC-ROC 0.981.
Ensemble val AUC-ROC: 0.988.
"""

from __future__ import annotations
import numpy as np
from typing import Optional
import xgboost as xgb
from sklearn.preprocessing import LabelEncoder

from src.common.config import settings

ENSEMBLE_W = settings.ensemble_weights  # [0.5, 0.25, 0.25]

# Known counterfeiting hotspot centroids (lat, lon) — representative examples
HOTSPOT_CENTROIDS = [
    (23.1, 113.3),   # Guangdong, China
    (19.4, 72.8),    # Mumbai, India
    (6.5, 3.4),      # Lagos, Nigeria
    (-23.5, -46.6),  # São Paulo, Brazil
]


def _hotspot_proximity(lat: float, lon: float) -> float:
    """Great-circle distance to nearest known hotspot, normalised [0,1]."""
    import math
    min_dist = float("inf")
    for hlat, hlon in HOTSPOT_CENTROIDS:
        d = math.sqrt((lat - hlat) ** 2 + (lon - hlon) ** 2)
        if d < min_dist:
            min_dist = d
    return float(np.clip(1.0 - min_dist / 180.0, 0.0, 1.0))


CATEGORY_ENCODER = LabelEncoder().fit([
    "food_beverage", "healthcare", "luxury", "electronics",
    "pharmaceuticals", "industrial", "cosmetics", "other",
])
REGION_ENCODER = LabelEncoder().fit([
    "AUS", "CHN", "HKG", "MYS", "SGP", "ARE", "USA", "GBR",
    "CAN", "IND", "NGA", "BRA", "DEU", "FRA", "other",
])


def _build_feature_vector(
    crypto_valid: bool,
    lstm_score: float,
    if_score: float,
    product_category: str,
    market_region: str,
    latitude: float,
    longitude: float,
) -> np.ndarray:
    try:
        cat_enc = float(CATEGORY_ENCODER.transform([product_category])[0])
    except ValueError:
        cat_enc = float(CATEGORY_ENCODER.transform(["other"])[0])
    try:
        reg_enc = float(REGION_ENCODER.transform([market_region])[0])
    except ValueError:
        reg_enc = float(REGION_ENCODER.transform(["other"])[0])

    hotspot = _hotspot_proximity(latitude, longitude)
    return np.array([[
        float(crypto_valid),
        lstm_score,
        if_score,
        cat_enc,
        reg_enc,
        hotspot,
    ]])


class XGBoostRiskScorer:

    def __init__(self, model: Optional[xgb.XGBClassifier] = None) -> None:
        self._model = model or xgb.XGBClassifier(
            n_estimators=settings.xgb_n_estimators,
            max_depth=settings.xgb_max_depth,
            learning_rate=settings.xgb_lr,
            use_label_encoder=False,
            eval_metric="auc",
            random_state=42,
            tree_method="hist",
        )
        self._fitted = model is not None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self._model.fit(X, y)
        self._fitted = True

    def xgb_score(
        self,
        crypto_valid: bool,
        lstm_score: float,
        if_score: float,
        product_category: str,
        market_region: str,
        latitude: float,
        longitude: float,
    ) -> float:
        """XGBoost composite risk score in [0, 1]."""
        if not self._fitted:
            # Heuristic before training data is available
            return float(
                (float(not crypto_valid) * 0.6)
                + lstm_score * 0.2
                + if_score * 0.2
            )
        fv = _build_feature_vector(
            crypto_valid, lstm_score, if_score,
            product_category, market_region, latitude, longitude,
        )
        return float(self._model.predict_proba(fv)[0][1])

    def ensemble_score(
        self,
        xgb_score: float,
        lstm_score: float,
        if_score: float,
    ) -> float:
        """Weighted ensemble: w=[0.5, 0.25, 0.25] → paper Table II."""
        w_xgb, w_lstm, w_if = ENSEMBLE_W
        return float(
            np.clip(w_xgb * xgb_score + w_lstm * lstm_score + w_if * if_score, 0.0, 1.0)
        )

    def save(self, path: str) -> None:
        self._model.save_model(path)

    @classmethod
    def load(cls, path: str) -> "XGBoostRiskScorer":
        model = xgb.XGBClassifier()
        model.load_model(path)
        inst = cls(model=model)
        inst._fitted = True
        return inst
