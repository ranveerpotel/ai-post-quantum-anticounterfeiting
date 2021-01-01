"""
Core CI tests — cover all modules except the torch-dependent LSTM.
No GPU, no external services required.
Run: pytest tests/test_core.py -v
"""
from __future__ import annotations
import pytest
from datetime import datetime

from src.common.models import ProductDescriptor, ScanEvent
from src.module1_identity.qspi_generator import QSPIGenerator, DilithiumPQC
from src.module1_identity.carrier_encoder import CarrierPayload, NFCEncoder
from src.module2_verification.crypto_validator import CryptoValidator
from src.module2_verification.anomaly_detector import IsolationForestDetector
from src.module2_verification.risk_scorer import XGBoostRiskScorer
from src.module4_engagement.session_crypto import KyberKEM, SessionCryptoManager


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def descriptor():
    return ProductDescriptor(
        sku="SKU-CI-001",
        batch_id="BATCH-2020-CI",
        manufacture_date=datetime(2020, 6, 1),
        origin_facility="Plant-CI",
        product_category="food_beverage",
        market_region="AUS",
    )


@pytest.fixture(scope="module")
def generator():
    return QSPIGenerator()


@pytest.fixture(scope="module")
def qspi_and_sk(generator, descriptor):
    return generator.generate(descriptor)


@pytest.fixture(scope="module")
def scan_event(qspi_and_sk):
    qspi, _ = qspi_and_sk
    return ScanEvent(
        qspi_id=qspi.qspi_id,
        latitude=-33.87,
        longitude=151.21,
        scanner_id="scanner-ci-001",
        device_fingerprint="ci-device-abc",
        scan_sequence_num=1,
    )


# ── Module 1: Identity ────────────────────────────────────────────────────────

class TestDilithiumPQC:
    def test_keygen_produces_non_empty_keys(self):
        pk, sk = DilithiumPQC.keygen()
        assert len(pk) > 0
        assert len(sk) > 0

    def test_sign_and_verify(self):
        pk, sk = DilithiumPQC.keygen()
        msg = b"quantum-safe test payload"
        sig = DilithiumPQC.sign(sk, msg)
        assert DilithiumPQC.verify(pk, msg, sig)

    def test_tampered_message_fails_verify(self):
        pk, sk = DilithiumPQC.keygen()
        sig = DilithiumPQC.sign(sk, b"original")
        assert not DilithiumPQC.verify(pk, b"tampered", sig)

    def test_wrong_key_fails_verify(self):
        pk1, sk1 = DilithiumPQC.keygen()
        pk2, _   = DilithiumPQC.keygen()
        sig = DilithiumPQC.sign(sk1, b"msg")
        assert not DilithiumPQC.verify(pk2, b"msg", sig)


class TestQSPIGenerator:
    def test_generates_all_fields(self, generator, descriptor):
        qspi, sk = generator.generate(descriptor)
        assert qspi.qspi_id
        assert qspi.public_key_hex
        assert qspi.signature_hex
        assert qspi.nonce_commitment_hex
        assert len(sk) > 0

    def test_sku_preserved_in_descriptor(self, generator, descriptor):
        qspi, _ = generator.generate(descriptor)
        assert qspi.descriptor.sku == descriptor.sku

    def test_two_generations_produce_unique_ids(self, generator, descriptor):
        q1, _ = generator.generate(descriptor)
        q2, _ = generator.generate(descriptor)
        assert q1.qspi_id != q2.qspi_id


class TestNFCCarrierEncoder:
    def test_encode_decode_roundtrip(self, qspi_and_sk):
        qspi, _ = qspi_and_sk
        payload = CarrierPayload.from_qspi(qspi)
        encoded = NFCEncoder.encode(payload)
        decoded = NFCEncoder.decode(encoded)
        assert decoded.qspi_id == qspi.qspi_id
        assert decoded.public_key_b64 == payload.public_key_b64

    def test_encoded_is_bytes(self, qspi_and_sk):
        qspi, _ = qspi_and_sk
        payload = CarrierPayload.from_qspi(qspi)
        assert isinstance(NFCEncoder.encode(payload), bytes)


# ── Module 2: Verification (non-LSTM) ────────────────────────────────────────

class TestCryptoValidator:
    def test_valid_qspi_passes(self, generator, qspi_and_sk):
        qspi, _ = qspi_and_sk
        assert CryptoValidator(generator).validate_qspi(qspi)

    def test_tampered_descriptor_fails(self, generator, qspi_and_sk):
        qspi, _ = qspi_and_sk
        tampered = qspi.model_copy(update={"descriptor_bytes_hex": "deadbeef" * 100})
        assert not CryptoValidator(generator).validate_qspi(tampered)

    def test_tampered_signature_fails(self, generator, qspi_and_sk):
        qspi, _ = qspi_and_sk
        tampered = qspi.model_copy(update={"signature_hex": "00" * 100})
        assert not CryptoValidator(generator).validate_qspi(tampered)


class TestIsolationForest:
    def test_untrained_returns_neutral(self, scan_event):
        detector = IsolationForestDetector()
        score = detector.score([scan_event])
        assert score == pytest.approx(0.5)

    def test_score_is_float(self, scan_event):
        detector = IsolationForestDetector()
        assert isinstance(detector.score([scan_event]), float)


class TestXGBoostRiskScorer:
    def test_untrained_score_in_range(self):
        scorer = XGBoostRiskScorer()
        score = scorer.xgb_score(
            crypto_valid=True,
            lstm_score=0.1,
            if_score=0.1,
            product_category="food_beverage",
            market_region="AUS",
            latitude=-33.87,
            longitude=151.21,
        )
        assert 0.0 <= score <= 1.0

    def test_ensemble_perfect_scores(self):
        scorer = XGBoostRiskScorer()
        assert abs(scorer.ensemble_score(1.0, 1.0, 1.0) - 1.0) < 1e-6

    def test_ensemble_zero_scores(self):
        scorer = XGBoostRiskScorer()
        assert abs(scorer.ensemble_score(0.0, 0.0, 0.0)) < 1e-6

    def test_ensemble_weights_sum(self):
        scorer = XGBoostRiskScorer()
        result = scorer.ensemble_score(xgb_score=1.0, lstm_score=0.0, if_score=0.0)
        assert 0.0 <= result <= 1.0


# ── Module 4: Engagement ──────────────────────────────────────────────────────

class TestKyberKEM:
    def test_keygen_non_empty(self):
        pk, sk = KyberKEM.keygen()
        assert len(pk) > 0 and len(sk) > 0

    def test_encapsulate_decapsulate_roundtrip(self):
        pk, sk = KyberKEM.keygen()
        shared_secret, ct = KyberKEM.encapsulate(pk)
        recovered = KyberKEM.decapsulate(sk, ct)
        assert shared_secret == recovered

    def test_wrong_sk_fails(self):
        pk, _  = KyberKEM.keygen()
        _, sk2 = KyberKEM.keygen()
        shared, ct = KyberKEM.encapsulate(pk)
        recovered = KyberKEM.decapsulate(sk2, ct)
        assert recovered != shared


class TestSessionCrypto:
    def test_full_roundtrip(self):
        mgr = SessionCryptoManager()
        session_id = "ci-session-001"
        server_pk_hex = mgr.create_session(session_id)
        pk = bytes.fromhex(server_pk_hex)
        _, ct = KyberKEM.encapsulate(pk)
        mgr.establish_session(session_id, ct.hex())
        plaintext = b"anti-counterfeiting payload"
        encrypted = mgr.encrypt(session_id, plaintext)
        assert mgr.decrypt(session_id, encrypted) == plaintext

    def test_encrypt_produces_different_ciphertext_each_time(self):
        mgr = SessionCryptoManager()
        sid = "ci-session-002"
        pk_hex = mgr.create_session(sid)
        _, ct = KyberKEM.encapsulate(bytes.fromhex(pk_hex))
        mgr.establish_session(sid, ct.hex())
        msg = b"same plaintext"
        c1 = mgr.encrypt(sid, msg)
        c2 = mgr.encrypt(sid, msg)
        assert c1 != c2  # AES-GCM nonce must differ each call
