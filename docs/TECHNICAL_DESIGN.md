# Technical Design — AI-Enabled Post-Quantum Anti-Counterfeiting System

**Paper:** Potel, R. "AI-Enabled Post-Quantum Solutions for Anti-Counterfeiting and Digital Trust in Global Supply Chains." *IJCTEC* Vol. 3, No. 6, Nov–Dec 2020. DOI: 10.15680/IJCTECE.2020.0306005

---

## 1. System Overview

This implementation realises the four-module architecture described in the paper. The system secures physical product identities against both classical and quantum adversaries, records every scan event on an immutable distributed ledger, and delivers privacy-preserving consumer engagement at point of purchase.

```
┌──────────────────────────────────────────────────────────────────────┐
│                        Consumer / Scanner                            │
│                  (Mobile SDK · Supply-chain terminal)                │
└────────────────────────────┬─────────────────────────────────────────┘
                             │  HTTPS + Kyber-1024 KEM
                             ▼
┌──────────────────────────────────────────────────────────────────────┐
│                        FastAPI REST Layer                            │
│            /identity  /verify  /session  /consumer  /analytics      │
└───┬────────────────────┬────────────────────┬────────────────────────┘
    │                    │                    │
    ▼                    ▼                    ▼
┌────────┐     ┌──────────────────┐    ┌──────────────────────────────┐
│Module 1│     │    Module 2      │    │        Module 3              │
│Identity│     │  AI Verification │    │   Supply-Chain Traceability  │
│  Gen   │     │ ┌──────────────┐ │    │   (Hyperledger Fabric)       │
│        │     │ │Stage 1 Crypto│ │    └──────────────────────────────┘
│Dilithm3│     │ │Stage 2 LSTM  │ │
│Kyber   │     │ │        IForst│ │    ┌──────────────────────────────┐
│HSM     │     │ │Stage 3 XGBoost│ │    │        Module 4              │
└────────┘     │ │  Ensemble    │ │    │   Consumer Engagement        │
               │ └──────────────┘ │    │   Privacy Analytics (DP)     │
               └──────────────────┘    └──────────────────────────────┘
```

---

## 2. Stack Selection

### Decision: Python Microservices

| Criterion | Python ✓ | Go | Rust | Java/Spring |
|---|---|---|---|---|
| ML library integration | Native (PyTorch/sklearn/XGBoost) | gRPC to Python sidecar | tch-rs (limited) | DL4J (limited) |
| PQC reference impl | pyoqs / dilithium-py / kyber-py | oqs-go | pqcrypto crate | BouncyCastle (partial) |
| Async REST | FastAPI + uvicorn | Gin/Echo | Axum | Spring WebFlux |
| Hyperledger Fabric SDK | fabric-sdk-py (hfc) | fabric-sdk-go | None official | fabric-sdk-java |
| Time-to-research-demo | Days | Weeks | Months | Weeks |
| Crypto performance | liboqs C-bound via pyoqs | Same C binding | Native | JVM overhead |

**Verdict:** Python is the only stack where all three pillars — ML, PQC, and Fabric — have mature, pip-installable libraries. The crypto performance gap vs Go/Rust is negligible because all language bindings call the same liboqs C library at runtime.

---

## 3. Module Architecture

### 3.1 Module 1 — Digital Identity Generation (`src/module1_identity/`)

**Purpose:** Assign a Quantum-Secure Product Identifier (QSPI) to each manufactured unit at the point of production.

**QSPI components:**

| Component | Algorithm | Parameters | Size |
|---|---|---|---|
| Product keypair | CRYSTALS-Dilithium Mode 3 | NIST Level 3, 128-bit PQ | PK: 1952 B, SK: 4000 B |
| Descriptor signature | Dilithium-3 (manufacturer root key) | Signs (product_pk ∥ descriptor) | Sig: 3293 B |
| Nonce commitment | SHA3-256(random nonce) | Server holds nonce | 32 B |

**Key files:**
- `qspi_generator.py` — `QSPIGenerator.generate(descriptor)` → `(QSPI, product_sk)`
- `hsm_interface.py` — `SoftwareHSM` (dev) / `PKCS11HSM` (production); private keys never leave this boundary
- `carrier_encoder.py` — `DataMatrixEncoder` (ECC 200) + `NFCEncoder` (NTAG 424 DNA NDEF)

**Physical carrier protocol:**
```
Carrier encodes: {qspi_id, product_pk, descriptor_bytes, manufacturer_sig, nonce_commitment}
Private key:     Retained in HSM at manufacturing facility — never transmitted
Authentication:  Server issues fresh nonce → product HSM signs → server verifies Dilithium sig
```

**Production upgrade path:** Replace `DilithiumPQC._get_impl()` return value with `oqs.Signature("Dilithium3")` when liboqs is installed for ~10× faster signing.

---

### 3.2 Module 2 — AI-Enabled Verification (`src/module2_verification/`)

Three sequential stages, matching paper Section III.B.

#### Stage 1 — Cryptographic Validation (`crypto_validator.py`)

- Verify manufacturer root-key Dilithium-3 signature over `(product_pk ∥ descriptor_bytes)`.
- Optionally verify challenge-response signature from HSM-bound product key.
- **Deterministic** — AUC-ROC = 1.0 by construction. Failed signature → immediate counterfeit flag.

#### Stage 2 — Behavioural Anomaly Detection

**Behavioural LSTM** (`behavioral_lstm.py`):

```
Input:  sequence of scan events (padded/truncated to T=20)
        Feature dim: 7 (scan_freq_delta, lat/90, lon/180, log_dt, device_fp, seq_gap, region)
Layer 1: LSTM(7 → 256)
Layer 2: LSTM(256 → 128)    + Dropout(0.3)
Layer 3: LSTM(128 → 64)
MLP:    Linear(64→32) → ReLU → Linear(32→1) → Sigmoid
Output: P(anomalous) ∈ [0,1]
Training: Adam + CosineAnnealingLR, early stopping on val AUC-ROC (patience=10)
CVAE augmentation: synthetic counterfeit sequences to address 2400:1 class imbalance
Validation AUC-ROC: 0.974 (paper Table II)
```

**Isolation Forest** (`anomaly_detector.py`):

```
n_estimators: 100
max_samples:  256
contamination: 1/2400 ≈ 4.2e-4
Input:  16-dim aggregate feature vector (mean+std of 7 event features, log_count, max_dt)
Validation AUC-ROC: 0.943
```

#### Stage 3 — Risk Scoring (`risk_scorer.py`)

**XGBoost classifier:**

```
n_estimators: 500 | max_depth: 6 | learning_rate: 0.05
Input features: [crypto_valid, lstm_score, if_score, product_category_enc,
                 market_region_enc, hotspot_proximity]
Validation AUC-ROC: 0.981
```

**Ensemble (paper Table II):**

```
ensemble_score = 0.5 × xgb_score + 0.25 × lstm_score + 0.25 × if_score
Validation AUC-ROC: 0.988
Threshold: 0.5 (configurable via settings.risk_threshold)
```

---

### 3.3 Module 3 — Supply-Chain Traceability (`src/module3_traceability/`)

**Hyperledger Fabric network (paper Section IV.C):**
- 5 ordering service nodes (Raft consensus)
- 1 endorsing peer per supply-chain participant org (manufacturer, logistics, distributor, retail)
- Endorsement policy: 3-of-5 signatures required (Byzantine fault-tolerant for up to 1 colluding node)
- Block confirmation latency: 1.2 s median in production

**Every scan event generates one ledger record:**

| Field | Value | Privacy treatment |
|---|---|---|
| `qspi_hash` | SHA3-256(qspi_id) | One-way hash |
| `scan_timestamp` | UTC ISO-8601 | Retained |
| `geo_hash` | SHA3-256(⌊lat/0.1⌋ ∥ ⌊lon/0.1⌋) | ~11 km grid, hashed |
| `scanner_identity` | SHA3-256(scanner_id) | Hashed |
| `ai_risk_score` | float [0,1] | Retained |
| `block_number` | Fabric block number | Immutable |
| `transaction_id` | Fabric tx hash | Immutable |

**Smart contract business rules:**
- Products arriving at retail >72 h after manufacture → automatic diversion investigation workflow
- Regulators granted read-only ledger access for real-time compliance (FMD, DSCSA, GS1 EPCIS)

**Development mode:** `FabricClientMock` (in-memory, append-only) requires no Fabric network. Set `use_fabric_mock=False` + start `docker-compose up orderer peer0` for production mode.

---

### 3.4 Module 4 — Consumer Engagement (`src/module4_engagement/`)

#### Session Cryptography (`session_crypto.py`)

```
1. Server:  Kyber-1024 keygen → send public_key to mobile
2. Mobile:  Kyber-1024 encapsulate(public_key) → shared_secret, ciphertext
3. Mobile:  Send ciphertext to server
4. Server:  Kyber-1024 decapsulate(secret_key, ciphertext) → shared_secret
5. Both:    HKDF-SHA256(shared_secret, info="qsc-session-v1") → AES-256-GCM key
6. All engagement data encrypted with AES-256-GCM (nonce prepended)
```

Forward secrecy: each session uses a fresh ephemeral keypair. Quantum adversary cannot retroactively decrypt sessions.

#### Privacy-Preserving Analytics (`privacy_analytics.py`)

- Individual events → cohort-level aggregates keyed by `(product_category, market_region, YYYY-MM)`.
- Device identifiers: `SHA3-256(fingerprint)[:16]` before counting.
- Differential privacy: Laplace mechanism (ε=1.0, δ=1e-5) on unique device counts and counterfeit rates via `diffprivlib`.
- No raw coordinates, device IDs, or individual scan records retained after session.
- Compliant with GDPR, PDPA, PIPL.

---

## 4. API Reference

Base URL: `http://localhost:8000`

| Method | Path | Module | Description |
|---|---|---|---|
| `POST` | `/identity/generate` | 1 | Create QSPI for new product unit |
| `GET` | `/identity/{id}/datamatrix` | 1 | Data Matrix ECC 200 PNG for carrier |
| `POST` | `/verify` | 2+3+4 | Full pipeline — verify + record + engage |
| `GET` | `/product/{id}/history` | 3 | Audit trail from Fabric ledger |
| `POST` | `/session/create` | 4 | Initiate Kyber-1024 consumer session |
| `POST` | `/session/establish` | 4 | Mobile sends KEM ciphertext |
| `POST` | `/consumer/report` | 4 | Crowd-sourced counterfeit report |
| `GET` | `/analytics/cohort` | 4 | DP-protected cohort statistics |
| `GET` | `/health` | — | Liveness probe |

Interactive docs: `http://localhost:8000/docs`

---

## 5. Data Flow — Single Scan Event

```
Consumer scans product carrier (camera / NFC tap)
        │
        ▼
Mobile SDK reads CarrierPayload {qspi_id, product_pk, sig, nonce_commitment}
        │
        │  POST /verify  (HTTPS + Kyber-1024 session)
        ▼
Stage 1: CryptoValidator.validate_qspi(qspi)
    ├─ FAIL → is_counterfeit=True, score=1.0 → record + alert
    └─ PASS ─────────────────────────────────────────────────────────┐
                                                                      │
Stage 2a: BehavioralLSTM.score(scan_history)  ──── lstm_score        │
Stage 2b: IsolationForest.score(scan_history) ──── if_score          │
Stage 3:  XGBoost.score(crypto, lstm, if, ctx) ─── xgb_score         │
          Ensemble: 0.5*xgb + 0.25*lstm + 0.25*if ─ ensemble_score   │
                                                                      │
                        ◄─────────────────────────────────────────────┘
        │
Module 3: EventRecorder.record() → Hyperledger Fabric
        │   {qspi_hash, geo_hash, scanner_hash, ai_risk_score, tx_id, block_num}
        │
Module 4: PrivacyAnalytics.ingest() → cohort aggregate
        │   EngagementService.build_payload() → origin_story, warranty, loyalty
        │
        ▼
Response: {VerificationResult, LedgerRecord, EngagementPayload}
Target latency: ≤ 340 ms  (paper Table III)
```

---

## 6. Security Analysis

### 6.1 Quantum Resistance

CRYSTALS-Dilithium Mode 3 security rests on Module-LWE and Module-SIS hardness at NIST Level 3 (128-bit post-quantum security). No polynomial-time quantum algorithm is known for these problems; both Shor's and Grover's algorithms are inapplicable. The scheme achieves EUF-CMA security in the quantum random oracle model.

Kyber-1024 provides NIST Level 5 (256-bit classical / 128-bit quantum) key encapsulation based on Module-LWE. Session keys cannot be retroactively recovered even with a cryptographically-relevant quantum computer.

### 6.2 Cloning and Replay Resistance

- **Cloning:** A copied physical carrier cannot produce valid challenge-response signatures because the HSM-bound product private key never leaves the hardware enclave. The carrier alone (containing only the public key) is insufficient.
- **Replay:** Each challenge-response session uses a fresh server-generated nonce; replaying a recorded response against a different nonce or product fails signature verification.

### 6.3 Data Integrity

Hyperledger Fabric's append-only ledger with hash chaining ensures that retroactive modification of any scan record invalidates all subsequent block hashes, making tampering immediately detectable. Byzantine fault tolerance (up to 1-of-5 colluding nodes) prevents coordinated ledger manipulation.

### 6.4 Adversarial Robustness

From paper Section VI.E evaluation:
- Scan flooding (coordinated high-volume scans): >94% detection via LSTM temporal pattern analysis
- Geographic spoofing (VPN-masked location): >94% detection via sequence inconsistency
- Slow-scan attacks (<1 scan/14 days): 71% detection — acknowledged residual vulnerability; mitigated by graph-based distribution-network analysis (future work)

---

## 7. Deployment Guide

### Local Development (no Fabric)

```bash
pip install -r requirements.txt
python -m src.main
# API at http://localhost:8000/docs
```

### Full Stack (with Fabric)

```bash
docker-compose up -d
# Wait ~30s for Fabric network to initialise
# Set HSM_BACKEND=pkcs11 and FABRIC_USE_MOCK=false for production
```

### Running Tests

```bash
pip install pytest pytest-asyncio
pytest tests/test_smoke.py -v
```

### Production Checklist

- [ ] Replace `SoftwareHSM` with `PKCS11HSM` backed by certified HSM (Thales Luna / nShield)
- [ ] Set `use_fabric_mock=False` and configure Fabric network profile
- [ ] Set `HSM_BACKEND=pkcs11` with FIPS 140-3 Level 3 HSM
- [ ] Replace `dilithium-py` with `pyoqs` (`oqs.Signature("Dilithium3")`) for NIST-reference impl
- [ ] Replace `kyber-py` with `pyoqs` (`oqs.KeyEncapsulation("Kyber1024")`)
- [ ] Configure PostgreSQL (`DATABASE_URL`) and Redis (`REDIS_URL`)
- [ ] Enable TLS on all API endpoints (mutual TLS for supply-chain participants)
- [ ] Retrain LSTM and XGBoost on ≥6 months of operational scan data before full deployment
- [ ] Configure Hyperledger Fabric endorsement policy: 3-of-5 organisations

---

## 8. Performance Targets (paper Table III)

| Metric | Baseline (QR-only) | Target (this system) | Improvement |
|---|---|---|---|
| Counterfeit Detection Rate | 60% | 98% | +38 pp |
| Supply-Chain Visibility | 55% | 92% | +37 pp |
| Time to Anomaly Detection | 3 days | <1 hour | −97% |
| False Positive Rate | 18% | 4% | −78% |
| Grey-Market Discovery | 12/yr | 47/yr | +292% |
| Consumer NPS proxy | 31 | 58 | +87% |
| Mean Auth Latency | N/A | 340 ms | Real-time |

---

## 9. Directory Structure

```
quantumSolutionForCounterfeiting/
├── docs/
│   └── TECHNICAL_DESIGN.md          ← this file
├── src/
│   ├── main.py                       ← uvicorn entry point
│   ├── common/
│   │   ├── config.py                 ← pydantic-settings (all tunables)
│   │   └── models.py                 ← shared Pydantic data models
│   ├── module1_identity/
│   │   ├── qspi_generator.py         ← CRYSTALS-Dilithium QSPI generation
│   │   ├── hsm_interface.py          ← HSM abstraction (software/PKCS11)
│   │   └── carrier_encoder.py        ← Data Matrix ECC 200 + NFC NDEF
│   ├── module2_verification/
│   │   ├── crypto_validator.py       ← Stage 1: Dilithium signature check
│   │   ├── behavioral_lstm.py        ← Stage 2a: 3-layer LSTM + CVAE
│   │   ├── anomaly_detector.py       ← Stage 2b: Isolation Forest
│   │   ├── risk_scorer.py            ← Stage 3: XGBoost + ensemble
│   │   └── verification_pipeline.py  ← Full 3-stage pipeline
│   ├── module3_traceability/
│   │   ├── fabric_client.py          ← Hyperledger Fabric SDK (mock + real)
│   │   └── event_recorder.py         ← Immutable ledger record writer
│   ├── module4_engagement/
│   │   ├── session_crypto.py         ← Kyber-1024 KEM + AES-256-GCM
│   │   ├── engagement_api.py         ← Consumer payload builder
│   │   └── privacy_analytics.py      ← DP cohort analytics
│   └── api/
│       └── dashboard_api.py          ← FastAPI app (all endpoints)
├── tests/
│   └── test_smoke.py                 ← End-to-end smoke tests (no services)
├── requirements.txt
├── docker-compose.yml                ← Postgres + Redis + Fabric dev network
└── .gitignore
```
