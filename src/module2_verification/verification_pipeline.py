"""
Module 2 — Full 3-stage verification pipeline (paper Section III.B).

Stage 1 → CryptoValidator  (deterministic, AUC=1.0)
Stage 2 → BehavioralLSTM + IsolationForest (AUC 0.974 / 0.943)
Stage 3 → XGBoostRiskScorer + ensemble    (AUC 0.988)

Mean authentication latency target: ≤ 340 ms (paper Table III).
"""

from __future__ import annotations
import time
from typing import Optional

from src.common.config import settings
from src.common.models import QSPI, ScanEvent, VerificationResult
from src.module1_identity.qspi_generator import QSPIGenerator
from src.module2_verification.crypto_validator import CryptoValidator
from src.module2_verification.behavioral_lstm import BehavioralAnomalyDetector
from src.module2_verification.anomaly_detector import IsolationForestDetector
from src.module2_verification.risk_scorer import XGBoostRiskScorer, _build_feature_vector


class VerificationPipeline:

    def __init__(
        self,
        generator: QSPIGenerator,
        lstm_model_path: Optional[str] = None,
        if_model_path: Optional[str] = None,
        xgb_model_path: Optional[str] = None,
    ) -> None:
        self._crypto = CryptoValidator(generator)
        self._lstm = BehavioralAnomalyDetector(lstm_model_path)
        self._iforest = (
            IsolationForestDetector.load(if_model_path)
            if if_model_path
            else IsolationForestDetector()
        )
        self._xgb = (
            XGBoostRiskScorer.load(xgb_model_path)
            if xgb_model_path
            else XGBoostRiskScorer()
        )

    def run(
        self,
        qspi: QSPI,
        scan_event: ScanEvent,
        scan_history: list[ScanEvent],
    ) -> VerificationResult:
        """
        Execute the full 3-stage pipeline for one scan event.

        Args:
            qspi: The QSPI retrieved from the identity store for scan_event.qspi_id.
            scan_event: The incoming scan to be verified.
            scan_history: Prior scan events for this product (for behavioral models).
        """
        # Stage 1: Cryptographic validation
        history_with_current = scan_history + [scan_event]
        crypto_valid = self._crypto.full_validate(qspi, scan_event)

        # Immediate reject: failed crypto → high-confidence counterfeit
        if not crypto_valid:
            return VerificationResult(
                event_id=scan_event.event_id,
                qspi_id=qspi.qspi_id,
                crypto_valid=False,
                lstm_anomaly_score=1.0,
                isolation_forest_score=1.0,
                xgboost_risk_score=1.0,
                ensemble_risk_score=1.0,
                is_counterfeit=True,
            )

        # Stage 2: Behavioural anomaly detection
        lstm_score = self._lstm.score(history_with_current)
        if_score = self._iforest.score(history_with_current)

        # Stage 3: XGBoost + ensemble
        xgb_score = self._xgb.xgb_score(
            crypto_valid=crypto_valid,
            lstm_score=lstm_score,
            if_score=if_score,
            product_category=qspi.descriptor.product_category,
            market_region=qspi.descriptor.market_region,
            latitude=scan_event.latitude,
            longitude=scan_event.longitude,
        )
        ensemble = self._xgb.ensemble_score(xgb_score, lstm_score, if_score)

        return VerificationResult(
            event_id=scan_event.event_id,
            qspi_id=qspi.qspi_id,
            crypto_valid=crypto_valid,
            lstm_anomaly_score=lstm_score,
            isolation_forest_score=if_score,
            xgboost_risk_score=xgb_score,
            ensemble_risk_score=ensemble,
            is_counterfeit=ensemble >= settings.risk_threshold,
        )
