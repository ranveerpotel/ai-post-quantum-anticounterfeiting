"""
FastAPI dashboard — unified REST interface for all four modules.

Endpoints:
  POST /identity/generate         — create QSPI for a new product unit
  POST /verify                    — full 3-stage verification pipeline
  GET  /product/{qspi_id}/history — supply-chain audit trail
  POST /session/create            — initiate consumer KEM session
  POST /session/establish         — mobile sends KEM ciphertext
  POST /consumer/report           — crowd-sourced counterfeit report
  GET  /analytics/cohort          — privacy-preserving cohort stats
  GET  /health                    — liveness probe
"""

from __future__ import annotations
import uuid
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from src.common.config import settings
from src.common.models import (
    ProductDescriptor, QSPI, ScanEvent, VerifyRequest, VerifyResponse,
    CohortStats, EngagementPayload,
)
from src.module1_identity.qspi_generator import QSPIGenerator
from src.module2_verification.verification_pipeline import VerificationPipeline
from src.module3_traceability.event_recorder import EventRecorder
from src.module4_engagement.session_crypto import SessionCryptoManager
from src.module4_engagement.engagement_api import EngagementService
from src.module4_engagement.privacy_analytics import PrivacyAnalytics

app = FastAPI(
    title="QSC — AI-Enabled Post-Quantum Anti-Counterfeiting",
    description=(
        "Implementation of: Potel, R. 'AI-Enabled Post-Quantum Solutions for "
        "Anti-Counterfeiting and Digital Trust in Global Supply Chains.' "
        "IJCTEC Vol.3, No.6, 2020."
    ),
    version="1.0.0",
)

# Singletons
_generator: Optional[QSPIGenerator] = None
_pipeline: Optional[VerificationPipeline] = None
_recorder: Optional[EventRecorder] = None
_session_mgr: Optional[SessionCryptoManager] = None
_engagement: Optional[EngagementService] = None
_analytics: Optional[PrivacyAnalytics] = None

# In-memory QSPI store (replace with PostgreSQL in production)
_qspi_store: dict[str, QSPI] = {}
# In-memory scan history store
_scan_history: dict[str, list[ScanEvent]] = {}


@app.on_event("startup")
async def startup():
    global _generator, _pipeline, _recorder, _session_mgr, _engagement, _analytics
    _generator = QSPIGenerator()
    _pipeline = VerificationPipeline(_generator)
    _recorder = EventRecorder()
    _session_mgr = SessionCryptoManager()
    _engagement = EngagementService()
    _analytics = PrivacyAnalytics()


# ── Module 1: Identity Generation ────────────────────────────────────────────

class GenerateRequest(BaseModel):
    descriptor: ProductDescriptor


class GenerateResponse(BaseModel):
    qspi: QSPI
    data_matrix_url: str   # endpoint to fetch the Data Matrix PNG


@app.post("/identity/generate", response_model=GenerateResponse, tags=["Identity"])
async def generate_identity(req: GenerateRequest):
    """
    Generate a QSPI for a newly manufactured product unit.
    The product private key is stored in the server-side HSM.
    The QSPI (public components) should be encoded into the physical carrier.
    """
    qspi, product_sk = _generator.generate(req.descriptor)
    # Store product private key in HSM
    from src.module1_identity.hsm_interface import hsm
    hsm().store_key(qspi.qspi_id, product_sk, bytes.fromhex(qspi.public_key_hex))
    _qspi_store[qspi.qspi_id] = qspi
    _scan_history[qspi.qspi_id] = []
    return GenerateResponse(
        qspi=qspi,
        data_matrix_url=f"/identity/{qspi.qspi_id}/datamatrix",
    )


@app.get("/identity/{qspi_id}/datamatrix", tags=["Identity"])
async def get_data_matrix(qspi_id: str):
    """Return the Data Matrix ECC 200 PNG for carrier printing."""
    from fastapi.responses import Response
    qspi = _qspi_store.get(qspi_id)
    if not qspi:
        raise HTTPException(status_code=404, detail="QSPI not found")
    from src.module1_identity.carrier_encoder import DataMatrixEncoder, CarrierPayload
    payload = CarrierPayload.from_qspi(qspi)
    png_bytes = DataMatrixEncoder.encode(payload)
    return Response(content=png_bytes, media_type="image/png")


# ── Module 2: Verification ────────────────────────────────────────────────────

@app.post("/verify", response_model=VerifyResponse, tags=["Verification"])
async def verify_scan(req: VerifyRequest):
    """
    Full 3-stage verification pipeline.
    Called by mobile SDK or supply-chain scanner on every product scan.
    Target latency: ≤ 340 ms (paper Table III).
    """
    scan_event = req.scan_event
    qspi = _qspi_store.get(scan_event.qspi_id)
    if not qspi:
        raise HTTPException(status_code=404, detail="QSPI not registered")

    history = _scan_history.get(scan_event.qspi_id, [])
    result = _pipeline.run(qspi, scan_event, history)

    # Append to scan history
    _scan_history.setdefault(scan_event.qspi_id, []).append(scan_event)

    # Record on ledger (Module 3)
    ledger_rec = await _recorder.record(scan_event, result)

    # Analytics ingestion (Module 4)
    _analytics.ingest(
        scan_event, result,
        qspi.descriptor.product_category,
        qspi.descriptor.market_region,
    )

    # Consumer engagement payload for successful authentications
    engagement = None
    if not result.is_counterfeit:
        scan_count = len(_scan_history[scan_event.qspi_id])
        engagement = _engagement.build_payload(qspi, scan_count)

        # If session KEM provided, encrypt the engagement payload
        if req.kem_ciphertext_hex:
            session_id = scan_event.event_id
            _session_mgr.establish_session(session_id, req.kem_ciphertext_hex)
            # Payload returned unencrypted here; mobile SDK decrypts
            # In production: encrypt with _session_mgr.encrypt(session_id, ...)

    return VerifyResponse(result=result, ledger_record=ledger_rec, engagement=engagement)


# ── Module 3: Traceability ────────────────────────────────────────────────────

@app.get("/product/{qspi_id}/history", tags=["Traceability"])
async def product_history(qspi_id: str):
    """Return supply-chain audit trail for a product (regulator/auditor endpoint)."""
    records = await _recorder.query_product_history(qspi_id)
    return {"qspi_id": qspi_id, "records": records}


# ── Module 4: Consumer Engagement ────────────────────────────────────────────

class SessionCreateResponse(BaseModel):
    session_id: str
    server_public_key_hex: str   # Kyber-1024 pk — mobile uses this to encapsulate


@app.post("/session/create", response_model=SessionCreateResponse, tags=["Engagement"])
async def create_session():
    """
    Initiate a Kyber-1024 consumer session.
    Mobile SDK receives the server public key and performs KEM encapsulation.
    """
    session_id = str(uuid.uuid4())
    server_pk_hex = _session_mgr.create_session(session_id)
    return SessionCreateResponse(session_id=session_id, server_public_key_hex=server_pk_hex)


class EstablishSessionRequest(BaseModel):
    session_id: str
    kem_ciphertext_hex: str


@app.post("/session/establish", tags=["Engagement"])
async def establish_session(req: EstablishSessionRequest):
    """Mobile sends KEM ciphertext; server derives shared session key."""
    try:
        _session_mgr.establish_session(req.session_id, req.kem_ciphertext_hex)
    except KeyError:
        raise HTTPException(status_code=404, detail="Unknown session")
    return {"status": "session_established"}


class ConsumerReportRequest(BaseModel):
    qspi_id: str
    device_fingerprint: str
    description: str


@app.post("/consumer/report", tags=["Engagement"])
async def consumer_report(req: ConsumerReportRequest):
    """
    Crowd-sourced counterfeit report from consumer.
    Raw identifiers discarded; only a report token returned.
    """
    token = _analytics.consumer_report(
        req.qspi_id, req.device_fingerprint, req.description
    )
    return {"report_token": token, "status": "received"}


@app.get("/analytics/cohort", response_model=list[CohortStats], tags=["Analytics"])
async def cohort_analytics(
    product_category: Optional[str] = Query(None),
    market_region: Optional[str] = Query(None),
    period: Optional[str] = Query(None),
):
    """
    Privacy-preserving cohort-level analytics.
    Differentially private device counts (ε=1.0). No PII returned.
    """
    if product_category and market_region and period:
        s = _analytics.get_cohort_stats(product_category, market_region, period)
        return [s] if s else []
    return _analytics.all_cohort_stats()


# ── Health ────────────────────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
async def health():
    return {"status": "ok", "registered_products": len(_qspi_store)}
