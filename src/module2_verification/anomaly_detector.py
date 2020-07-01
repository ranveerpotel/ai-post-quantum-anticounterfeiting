"""
Module 2 — Stage 2b: Isolation Forest anomaly detector (paper Section IV.B).

Config: 100 estimators, max_samples=256, contamination≈1/2400.
Input: same 7-dim feature vector as LSTM but flattened over the sequence.
Output: anomaly score in [0, 1] (higher = more anomalous).

Validation AUC-ROC: 0.943 (Table II).
"""

from __future__ import annotations
import numpy as np
from typing import Optional
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from src.common.config import settings
from src.common.models import ScanEvent
from src.module2_verification.behavioral_lstm import _events_to_tensor


CONTAMINATION = 1 / 2400.0  # authentic:counterfeit ≈ 2400:1 (paper Section IV.B)


class IsolationForestDetector:
    """
    Isolation Forest over the scan-event feature vector.
    Trained on healthy (authentic) scan sequences; anomalies score high.
    """

    def __init__(self, model: Optional[IsolationForest] = None) -> None:
        self._model = model or IsolationForest(
            n_estimators=settings.isolation_forest_estimators,
            max_samples=settings.isolation_forest_max_samples,
            contamination=CONTAMINATION,
            random_state=42,
        )
        self._scaler = StandardScaler()
        self._fitted = model is not None

    def fit(self, events_list: list[list[ScanEvent]]) -> None:
        """Train on a list of scan histories (one list per product)."""
        features = np.vstack([_extract_features(evts) for evts in events_list])
        features = self._scaler.fit_transform(features)
        self._model.fit(features)
        self._fitted = True

    def score(self, events: list[ScanEvent]) -> float:
        """
        Returns anomaly score in [0, 1].
        IsolationForest.score_samples() returns negative raw scores;
        we normalise: higher → more anomalous.
        """
        if not self._fitted:
            return 0.5  # neutral when untrained
        features = _extract_features(events)
        features = self._scaler.transform(features)
        raw = self._model.score_samples(features)[0]   # typically in [-0.5, 0]
        # Map: most anomalous raw ≈ -0.5 → score 1.0; normal raw ≈ 0 → score 0.0
        normalised = float(np.clip(-raw * 2.0, 0.0, 1.0))
        return normalised

    def predict(self, events: list[ScanEvent]) -> int:
        """Returns -1 (anomaly) or 1 (inlier)."""
        if not self._fitted:
            return 1
        features = self._scaler.transform(_extract_features(events))
        return int(self._model.predict(features)[0])

    def save(self, path: str) -> None:
        import joblib
        joblib.dump({"model": self._model, "scaler": self._scaler}, path)

    @classmethod
    def load(cls, path: str) -> "IsolationForestDetector":
        import joblib
        obj = joblib.load(path)
        inst = cls(model=obj["model"])
        inst._scaler = obj["scaler"]
        return inst


def _extract_features(events: list[ScanEvent]) -> np.ndarray:
    """
    Derive a fixed-length aggregate feature vector from a variable-length
    event sequence (for IsolationForest which needs fixed-dim input).

    Features:
      - Mean and std of each of the 7 per-event dimensions over the sequence.
      - Total scan count (log-normalised).
      - Max scan-to-scan time delta.
    → 7*2 + 2 = 16 features.
    """
    tensor = _events_to_tensor(events)  # (1, SEQ_LEN, 7)
    seq = tensor.squeeze(0).numpy()     # (SEQ_LEN, 7)
    mean_feats = seq.mean(axis=0)       # (7,)
    std_feats = seq.std(axis=0)         # (7,)
    log_count = np.log1p(len(events)) / 10.0
    max_dt = float(seq[:, 3].max())
    feature_vec = np.concatenate([mean_feats, std_feats, [log_count, max_dt]])
    return feature_vec.reshape(1, -1)
