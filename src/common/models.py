from __future__ import annotations
from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field
import uuid


class ProductDescriptor(BaseModel):
    sku: str
    batch_id: str
    manufacture_date: datetime
    origin_facility: str
    product_category: str
    market_region: str
    unit_serial: str = Field(default_factory=lambda: str(uuid.uuid4()))


class QSPI(BaseModel):
    """Quantum-Secure Product Identifier — paper Section III.A"""
    qspi_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    descriptor: ProductDescriptor
    # Dilithium-3 public key (hex-encoded, 1952 bytes raw)
    public_key_hex: str
    # Serialised descriptor signed with manufacturer root private key
    descriptor_bytes_hex: str
    signature_hex: str
    # SHA3-256(nonce) commitment for challenge-response
    nonce_commitment_hex: str
    created_at: datetime = Field(default_factory=datetime.utcnow)


class ScanEvent(BaseModel):
    event_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    qspi_id: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    latitude: float
    longitude: float
    scanner_id: str
    device_fingerprint: str
    scan_sequence_num: int = 0
    # nonce issued by server for challenge-response session
    challenge_nonce: Optional[str] = None
    # signed response from product's HSM-bound key
    challenge_response: Optional[str] = None


class ScanHistory(BaseModel):
    qspi_id: str
    events: list[ScanEvent]


class VerificationResult(BaseModel):
    event_id: str
    qspi_id: str
    # Stage 1
    crypto_valid: bool
    # Stage 2
    lstm_anomaly_score: float  # 0=normal, 1=anomalous
    isolation_forest_score: float
    # Stage 3
    xgboost_risk_score: float
    # Ensemble: w=[0.5, 0.25, 0.25]
    ensemble_risk_score: float
    is_counterfeit: bool
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class LedgerRecord(BaseModel):
    """Immutable record written to Hyperledger Fabric — paper Section III.C"""
    record_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    qspi_hash: str       # SHA3-256(qspi_id)
    scan_timestamp: datetime
    geo_hash: str        # SHA3-256(lat||lon) — privacy
    scanner_identity: str
    ai_risk_score: float
    block_number: Optional[int] = None
    transaction_id: Optional[str] = None


class ConsumerSession(BaseModel):
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    qspi_id: str
    # Kyber-1024 encapsulated session key (ciphertext, hex)
    kem_ciphertext_hex: str
    created_at: datetime = Field(default_factory=datetime.utcnow)


class EngagementPayload(BaseModel):
    qspi_id: str
    product_origin_story: str
    warranty_url: str
    loyalty_points_earned: int
    ingredient_transparency: Optional[dict] = None
    consumer_report_channel: str


class CohortStats(BaseModel):
    """Privacy-preserving aggregate — no PII retained"""
    product_category: str
    market_region: str
    period: str          # YYYY-MM
    total_scans: int
    unique_devices_dp: float   # differentially private count
    counterfeit_rate_dp: float
    avg_risk_score: float


class VerifyRequest(BaseModel):
    scan_event: ScanEvent
    # If consumer scanned via mobile: encrypted session key
    kem_ciphertext_hex: Optional[str] = None


class VerifyResponse(BaseModel):
    result: VerificationResult
    ledger_record: LedgerRecord
    engagement: Optional[EngagementPayload] = None
