"""
Smoke tests — exercise the full 4-module pipeline end-to-end
without requiring any external services (Fabric mock, software HSM, no GPU).
Run: pytest tests/test_smoke.py -v
"""

import pytest
from datetime import datetime

from src.common.models import ProductDescriptor, ScanEvent
from src.module1_identity.qspi_generator import QSPIGenerator, DilithiumPQC
from src.module1_identity.carrier_encoder import CarrierPayload, NFCEncoder
from src.module2_verification.crypto_validator import CryptoValidator
from src.module2_verification.behavioral_lstm import BehavioralLSTM, _events_to_tensor
from src.module2_verification.anomaly_detector import IsolationForestDetector
from src.module2_verification.risk_scorer import XGBoostRiskScorer
from src.module2_verification.verification_pipeline import VerificationPipeline
from src.module3_traceability.event_recorder import EventRecorder
from src.module4_engagement.session_crypto import KyberKEM, SessionCryptoManager
from src.module4_engagement.privacy_analytics import PrivacyAnalytics


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def descriptor():
    return ProductDescriptor(
        sku="SKU-001",
        batch_id="BATCH-2024-A",
        manufacture_date=datetime(2024, 1, 15),
        origin_facility="Plant-Sydney-AU",
        product_category="food_beverage",
        market_region="AUS",
    )


@pytest.fixture
def generator():
    return QSPIGenerator()


@pytest.fixture
def qspi_and_sk(generator, descriptor):
    return generator.generate(descriptor)


@pytest.fixture
def scan_event(qspi_and_sk):
    qspi, _ = qspi_and_sk
    return ScanEvent(
        qspi_id=qspi.qspi_id,
        latitude=-33.87,
        longitude=151.21,
        scanner_id="scanner-sydney-001",
        device_fingerprint="consumer-device-abc123",
        scan_sequence_num=1,
    )


# ── Module 1: Identity ────────────────────────────────────────────────────────

def test_dilithium_keygen_sign_verify():
    pk, sk = DilithiumPQC.keygen()
    assert len(pk) > 0 and len(sk) > 0
    msg = b"test message"
    sig = DilithiumPQC.sign(sk, msg)
    assert DilithiumPQC.verify(pk, msg, sig)
    assert not DilithiumPQC.verify(pk, b"tampered", sig)


def test_qspi_generation(generator, descriptor):
    qspi, product_sk = generator.generate(descriptor)
    assert qspi.qspi_id
    assert qspi.public_key_hex
    assert qspi.signature_hex
    assert qspi.nonce_commitment_hex
    assert qspi.descriptor.sku == descriptor.sku
    assert len(product_sk) > 0


def test_carrier_nfc_encode_decode(qspi_and_sk):
    qspi, _ = qspi_and_sk
    payload = CarrierPayload.from_qspi(qspi)
    encoded = NFCEncoder.encode(payload)
    decoded = NFCEncoder.decode(encoded)
    assert decoded.qspi_id == qspi.qspi_id
    assert decoded.public_key_b64 == payload.public_key_b64


# ── Module 2: Verification ────────────────────────────────────────────────────

def test_crypto_validator_valid(generator, qspi_and_sk, scan_event):
    qspi, _ = qspi_and_sk
    validator = CryptoValidator(generator)
    assert validator.validate_qspi(qspi)


def test_crypto_validator_tampered(generator, qspi_and_sk):
    qspi, _ = qspi_and_sk
    # Tamper with descriptor bytes
    tampered = qspi.model_copy(update={"descriptor_bytes_hex": "deadbeef" * 100})
    validator = CryptoValidator(generator)
    assert not validator.validate_qspi(tampered)


def test_lstm_forward_pass(scan_event):
    model = BehavioralLSTM()
    tensor = _events_to_tensor([scan_event])
    assert tensor.shape == (1, 20, 7)
    import torch
    with torch.no_grad():
        score = model(tensor)
    assert 0.0 <= float(score.item()) <= 1.0


def test_isolation_forest_untrained(scan_event):
    detector = IsolationForestDetector()
    score = detector.score([scan_event])
    assert score == 0.5  # neutral default when untrained


def test_xgboost_scorer_untrained():
    scorer = XGBoostRiskScorer()
    score = scorer.xgb_score(
        crypto_valid=False,
        lstm_score=0.8,
        if_score=0.7,
        product_category="food_beverage",
        market_region="AUS",
        latitude=-33.87,
        longitude=151.21,
    )
    assert 0.0 <= score <= 1.0


def test_ensemble_weights():
    scorer = XGBoostRiskScorer()
    ensemble = scorer.ensemble_score(xgb_score=1.0, lstm_score=1.0, if_score=1.0)
    assert abs(ensemble - 1.0) < 1e-6


def test_full_pipeline_genuine(generator, qspi_and_sk, scan_event):
    qspi, _ = qspi_and_sk
    pipeline = VerificationPipeline(generator)
    result = pipeline.run(qspi, scan_event, [])
    assert result.crypto_valid
    assert result.event_id == scan_event.event_id
    assert 0.0 <= result.ensemble_risk_score <= 1.0


def test_full_pipeline_tampered(generator, qspi_and_sk, scan_event):
    qspi, _ = qspi_and_sk
    tampered_qspi = qspi.model_copy(update={"signature_hex": "00" * 100})
    pipeline = VerificationPipeline(generator)
    result = pipeline.run(tampered_qspi, scan_event, [])
    assert not result.crypto_valid
    assert result.is_counterfeit
    assert result.ensemble_risk_score == 1.0


# ── Module 3: Traceability ────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_event_recorder(qspi_and_sk, scan_event):
    from src.module2_verification.verification_pipeline import VerificationPipeline
    from src.module1_identity.qspi_generator import QSPIGenerator
    gen = QSPIGenerator()
    qspi, _ = qspi_and_sk
    pipeline = VerificationPipeline(gen)
    result = pipeline.run(qspi, scan_event, [])
    recorder = EventRecorder()
    ledger_rec = await recorder.record(scan_event, result)
    assert ledger_rec.qspi_hash
    assert ledger_rec.transaction_id
    assert ledger_rec.block_number is not None


# ── Module 4: Engagement ──────────────────────────────────────────────────────

def test_kyber_kem_roundtrip():
    pk, sk = KyberKEM.keygen()
    shared_secret, ct = KyberKEM.encapsulate(pk)
    recovered = KyberKEM.decapsulate(sk, ct)
    assert shared_secret == recovered


def test_session_crypto_roundtrip():
    mgr = SessionCryptoManager()
    session_id = "test-session-001"
    server_pk_hex = mgr.create_session(session_id)

    # Mobile-side: encapsulate session key
    pk = bytes.fromhex(server_pk_hex)
    _, ct = KyberKEM.encapsulate(pk)
    mgr.establish_session(session_id, ct.hex())

    plaintext = b"engagement payload"
    encrypted = mgr.encrypt(session_id, plaintext)
    decrypted = mgr.decrypt(session_id, encrypted)
    assert decrypted == plaintext


def test_privacy_analytics(qspi_and_sk, scan_event):
    from src.module2_verification.verification_pipeline import VerificationPipeline
    from src.module1_identity.qspi_generator import QSPIGenerator
    gen = QSPIGenerator()
    qspi, _ = qspi_and_sk
    pipeline = VerificationPipeline(gen)
    result = pipeline.run(qspi, scan_event, [])
    analytics = PrivacyAnalytics()
    analytics.ingest(scan_event, result, "food_beverage", "AUS")
    period = scan_event.timestamp.strftime("%Y-%m")
    stats = analytics.get_cohort_stats("food_beverage", "AUS", period)
    assert stats is not None
    assert stats.total_scans == 1
    assert 0.0 <= stats.counterfeit_rate_dp <= 1.0
