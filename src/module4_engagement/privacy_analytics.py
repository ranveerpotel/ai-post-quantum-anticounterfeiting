"""
Module 4 — Privacy-preserving analytics (paper Section III.D / VI.D).

Architecture:
  - Individual scan events aggregated into cohort-level statistics.
  - Differential privacy (ε=1.0, δ=1e-5) via diffprivlib on device counts.
  - No PII retained beyond session; device IDs hashed before storage.
  - Federated learning hooks for on-device model fine-tuning (stub).

Compliance: GDPR (EU), PDPA (Thailand/Singapore), PIPL (China).
"""

from __future__ import annotations
import hashlib
from collections import defaultdict
from datetime import datetime
from typing import Optional

import numpy as np

try:
    import diffprivlib as dp
    HAS_DIFFPRIVLIB = True
except ImportError:
    HAS_DIFFPRIVLIB = False

from src.common.config import settings
from src.common.models import ScanEvent, VerificationResult, CohortStats


class PrivacyAnalytics:
    """
    Aggregates scan events into cohort statistics with differential privacy.
    Internal buffers are keyed by (product_category, market_region, period).
    No individual device identifier or location coordinate is stored.
    """

    def __init__(self) -> None:
        # {cohort_key → [risk_scores]}
        self._risk_buffer: dict[str, list[float]] = defaultdict(list)
        # {cohort_key → device_count (noisy)}
        self._device_sets: dict[str, set[str]] = defaultdict(set)
        self._scan_counts: dict[str, int] = defaultdict(int)
        self._counterfeit_counts: dict[str, int] = defaultdict(int)

    def ingest(
        self,
        scan_event: ScanEvent,
        result: VerificationResult,
        product_category: str,
        market_region: str,
    ) -> None:
        """
        Ingest a scan event. Only aggregate stats are retained;
        the raw event is not stored.
        """
        period = scan_event.timestamp.strftime("%Y-%m")
        key = f"{product_category}::{market_region}::{period}"

        # Device identifier → one-way hash before counting
        device_hash = hashlib.sha3_256(scan_event.device_fingerprint.encode()).hexdigest()[:16]
        self._device_sets[key].add(device_hash)
        self._scan_counts[key] += 1
        self._risk_buffer[key].append(result.ensemble_risk_score)
        if result.is_counterfeit:
            self._counterfeit_counts[key] += 1

    def get_cohort_stats(
        self,
        product_category: str,
        market_region: str,
        period: str,
    ) -> Optional[CohortStats]:
        key = f"{product_category}::{market_region}::{period}"
        n = self._scan_counts.get(key, 0)
        if n == 0:
            return None

        true_device_count = len(self._device_sets[key])
        dp_device_count = self._apply_dp_count(true_device_count)

        risks = self._risk_buffer[key]
        true_cf_rate = self._counterfeit_counts[key] / n
        dp_cf_rate = self._apply_dp_rate(true_cf_rate, n)

        return CohortStats(
            product_category=product_category,
            market_region=market_region,
            period=period,
            total_scans=n,
            unique_devices_dp=dp_device_count,
            counterfeit_rate_dp=dp_cf_rate,
            avg_risk_score=float(np.mean(risks)),
        )

    def _apply_dp_count(self, true_count: int) -> float:
        if HAS_DIFFPRIVLIB:
            mech = dp.mechanisms.Laplace(
                epsilon=settings.dp_epsilon,
                sensitivity=1.0,
            )
            return max(0.0, float(mech.randomise(true_count)))
        # Laplace mechanism manually
        scale = 1.0 / settings.dp_epsilon
        noise = np.random.laplace(0, scale)
        return max(0.0, float(true_count + noise))

    def _apply_dp_rate(self, true_rate: float, n: int) -> float:
        sensitivity = 1.0 / n if n > 0 else 1.0
        if HAS_DIFFPRIVLIB:
            mech = dp.mechanisms.Laplace(
                epsilon=settings.dp_epsilon,
                sensitivity=sensitivity,
            )
            return float(np.clip(mech.randomise(true_rate), 0.0, 1.0))
        scale = sensitivity / settings.dp_epsilon
        noise = np.random.laplace(0, scale)
        return float(np.clip(true_rate + noise, 0.0, 1.0))

    def consumer_report(self, qspi_id: str, device_fingerprint: str, description: str) -> str:
        """
        Crowd-sourced counterfeit report from consumer (paper Section III.D).
        Returns a report token; raw identifiers discarded.
        """
        token = hashlib.sha3_256(
            f"{qspi_id}:{device_fingerprint}:{description}".encode()
        ).hexdigest()[:16]
        # In production: push to investigation queue (e.g., Kafka topic)
        return token

    def all_cohort_stats(self) -> list[CohortStats]:
        stats = []
        for key in self._scan_counts:
            parts = key.split("::")
            if len(parts) == 3:
                s = self.get_cohort_stats(*parts)
                if s:
                    stats.append(s)
        return stats
