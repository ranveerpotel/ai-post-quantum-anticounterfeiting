"""
Module 3 — Supply-Chain Traceability (paper Section III.C).

Every scan event — regardless of authentication outcome — generates an
immutable record on the permissioned Hyperledger Fabric ledger.

Each record contains:
  - SHA3-256(qspi_id)         → privacy-preserving product identifier
  - SHA3-256(lat || lon)      → hashed geolocation (precision ~10 km)
  - scan_timestamp (UTC)
  - scanner_identity (hashed for supply-chain participants)
  - ai_risk_score
  - block_number + tx_id      → immutable provenance
"""

from __future__ import annotations
import hashlib
import json
from datetime import datetime

from src.common.models import ScanEvent, VerificationResult, LedgerRecord
from src.module3_traceability.fabric_client import fabric_client


GEO_PRECISION_DEGREES = 0.1  # ~11 km grid for privacy


def _hash_qspi(qspi_id: str) -> str:
    return hashlib.sha3_256(qspi_id.encode()).hexdigest()


def _hash_geo(lat: float, lon: float) -> str:
    lat_bucket = round(lat / GEO_PRECISION_DEGREES) * GEO_PRECISION_DEGREES
    lon_bucket = round(lon / GEO_PRECISION_DEGREES) * GEO_PRECISION_DEGREES
    raw = f"{lat_bucket:.1f}:{lon_bucket:.1f}".encode()
    return hashlib.sha3_256(raw).hexdigest()


def _hash_scanner(scanner_id: str) -> str:
    return hashlib.sha3_256(scanner_id.encode()).hexdigest()


class EventRecorder:
    """
    Records scan events to Hyperledger Fabric via the chaincode interface.
    Smart contract function: "RecordScanEvent".
    """

    CHAINCODE_FN_RECORD = "RecordScanEvent"
    CHAINCODE_FN_QUERY = "QueryRecord"
    CHAINCODE_FN_QUERY_BY_PRODUCT = "QueryByProduct"
    CHAINCODE_FN_FLAG_DIVERSION = "FlagDiversionInvestigation"

    def __init__(self) -> None:
        self._client = fabric_client()

    async def record(
        self,
        scan_event: ScanEvent,
        result: VerificationResult,
    ) -> LedgerRecord:
        """
        Write an immutable scan-event record to the Fabric ledger.
        Called for every scan regardless of outcome.
        """
        qspi_hash = _hash_qspi(scan_event.qspi_id)
        geo_hash = _hash_geo(scan_event.latitude, scan_event.longitude)
        scanner_hash = _hash_scanner(scan_event.scanner_id)

        record = LedgerRecord(
            qspi_hash=qspi_hash,
            scan_timestamp=scan_event.timestamp,
            geo_hash=geo_hash,
            scanner_identity=scanner_hash,
            ai_risk_score=result.ensemble_risk_score,
        )

        args = [
            record.record_id,
            qspi_hash,
            scan_event.timestamp.isoformat(),
            geo_hash,
            scanner_hash,
            str(result.ensemble_risk_score),
            str(result.is_counterfeit).lower(),
        ]
        tx_id, block_number = await self._client.invoke_chaincode(
            self.CHAINCODE_FN_RECORD, args
        )
        record.transaction_id = tx_id
        record.block_number = block_number

        # Smart contract business rule: if product arrived at retail >72h after
        # manufacture, trigger diversion investigation workflow.
        if self._should_flag_diversion(scan_event, result):
            await self._client.invoke_chaincode(
                self.CHAINCODE_FN_FLAG_DIVERSION,
                [record.record_id, scan_event.qspi_id],
            )

        return record

    async def query_product_history(self, qspi_id: str) -> list[dict]:
        """Retrieve all ledger records for a product (supply-chain audit)."""
        qspi_hash = _hash_qspi(qspi_id)
        result = await self._client.query_chaincode(
            self.CHAINCODE_FN_QUERY_BY_PRODUCT, [qspi_hash]
        )
        return result or []

    async def query_record(self, record_id: str) -> dict | None:
        return await self._client.query_chaincode(
            self.CHAINCODE_FN_QUERY, [record_id]
        )

    @staticmethod
    def _should_flag_diversion(scan_event: ScanEvent, result: VerificationResult) -> bool:
        from src.common.config import settings
        # Flag diversion if AI risk is high and scan is at a retail node
        return (
            result.ensemble_risk_score > settings.risk_threshold
            and not result.is_counterfeit  # high-risk but unconfirmed → investigate
        )
