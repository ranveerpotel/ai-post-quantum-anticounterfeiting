# AI-Enabled Post-Quantum Anti-Counterfeiting System

Implementation of the architecture presented in:

> **Potel, R.** "AI-Enabled Post-Quantum Solutions for Anti-Counterfeiting and Digital Trust in Global Supply Chains."  
> *International Journal of Computer Technology and Electronics Communication (IJCTEC)*, Vol. 3, Issue 6, November–December 2020, pp. 2937–2944.  
> DOI: [10.15680/IJCTECE.2020.0306005](https://doi.org/10.15680/IJCTECE.2020.0306005) | [Journal](http://www.ijctece.com)

---

## Overview

Counterfeiting poses an estimated USD 4.5 trillion annual threat to global supply chains. This system addresses the problem by integrating:

- **Post-quantum cryptography (PQC)** — clone-proof product identities that remain secure against quantum computers
- **AI-powered anomaly detection** — real-time behavioural analysis of scan patterns
- **Distributed ledger traceability** — immutable, auditable supply-chain event records
- **Privacy-preserving consumer engagement** — post-authentication interaction with no PII retention

Experimental deployment across food-and-beverage and healthcare sectors demonstrated:

| Metric | Baseline | Post-Deployment |
|---|---|---|
| Counterfeit Detection Rate | 60% | **98%** (+38 pp) |
| Supply-Chain Visibility | 55% | **92%** (+37 pp) |
| Time to Anomaly Detection | 3 days | **< 1 hour** (−97%) |
| False Positive Rate | 18% | **4%** (−78%) |
| Grey-Market Discovery | 12/yr | **47/yr** (+292%) |
| Mean Auth Latency | N/A | **340 ms** |

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│              Consumer / Supply-Chain Scanner             │
└──────────────────────┬──────────────────────────────────┘
                       │  HTTPS + Kyber-1024 KEM
                       ▼
┌─────────────────────────────────────────────────────────┐
│                  FastAPI REST Layer                      │
└──────┬───────────────┬───────────────┬──────────────────┘
       │               │               │
       ▼               ▼               ▼
┌────────────┐  ┌────────────┐  ┌─────────────────────┐
│ Module 1   │  │ Module 2   │  │ Module 3            │
│ Digital    │  │ AI-Enabled │  │ Supply-Chain        │
│ Identity   │  │ Verification│  │ Traceability        │
│ Generation │  │            │  │ (Hyperledger Fabric)│
└────────────┘  │ Stage 1:   │  └─────────────────────┘
                │  Crypto    │
                │ Stage 2:   │  ┌─────────────────────┐
                │  LSTM +    │  │ Module 4            │
                │  IsoForest │  │ Consumer Engagement  │
                │ Stage 3:   │  │ + Privacy Analytics  │
                │  XGBoost   │  └─────────────────────┘
                └────────────┘
```

### Module 1 — Digital Identity Generation

Each manufactured unit receives a **Quantum-Secure Product Identifier (QSPI)**:

- **CRYSTALS-Dilithium Mode 3** (NIST Level 3) — product keypair + manufacturer root-key signature
- **SHA3-256 nonce commitment** — challenge-response replay prevention
- Physical carrier: **Data Matrix ECC 200** (camera) or **NTAG 424 DNA** (NFC tap)
- Private key retained in HSM; never transmitted

### Module 2 — AI-Enabled Verification (3 stages)

| Stage | Component | Val AUC-ROC |
|---|---|---|
| 1 | CRYSTALS-Dilithium signature check | 1.000 (deterministic) |
| 2a | 3-layer LSTM (256/128/64) + 2-layer MLP | 0.974 |
| 2b | Isolation Forest (100 estimators) | 0.943 |
| 3 | XGBoost (500 trees, depth 6, lr=0.05) | 0.981 |
| — | Ensemble w=[0.5, 0.25, 0.25] | **0.988** |

### Module 3 — Supply-Chain Traceability

- **Hyperledger Fabric** permissioned blockchain (5 ordering nodes, 3-of-5 endorsement)
- Every scan event recorded immutably: `SHA3-256(qspi_id)`, hashed geolocation, AI risk score
- Smart contracts enforce business rules (e.g., diversion investigation triggers)
- Block confirmation latency: ~1.2 s median

### Module 4 — Consumer Engagement

- **Kyber-1024** key encapsulation + **AES-256-GCM** end-to-end session encryption
- Product origin story, warranty registration, loyalty rewards post-authentication
- **Differentially private** cohort analytics (ε=1.0) — no PII retained beyond session
- Crowd-sourced counterfeit reporting channel

---

## Stack

| Layer | Technology |
|---|---|
| Post-Quantum Crypto | `dilithium-py` (Dilithium-3), `kyber-py` (Kyber-1024) |
| Machine Learning | PyTorch (LSTM), scikit-learn (Isolation Forest), XGBoost |
| Symmetric Crypto | `cryptography` — AES-256-GCM, HKDF-SHA256 |
| API | FastAPI + uvicorn |
| Blockchain | Hyperledger Fabric via `fabric-sdk-py` |
| Storage | PostgreSQL + Redis |
| Privacy | `diffprivlib` — Laplace mechanism |
| Carrier Encoding | Data Matrix ECC 200, NFC NDEF (NTAG 424 DNA) |

---

## Quick Start

```bash
# 1. Create virtual environment and install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# macOS: XGBoost requires OpenMP
brew install libomp

# 2. Run the API server
python -m src.main
# Interactive docs at http://localhost:8000/docs

# 3. Run tests
pytest tests/test_smoke.py -v
```

### Full stack with Hyperledger Fabric

```bash
docker-compose up -d
```

---

## Project Structure

```
src/
├── common/              # Config, shared Pydantic models
├── module1_identity/    # QSPI generation, HSM, carrier encoding
├── module2_verification/# Crypto validator, LSTM, IsoForest, XGBoost
├── module3_traceability/# Fabric client, event recorder
├── module4_engagement/  # Kyber KEM, consumer payloads, DP analytics
└── api/                 # FastAPI endpoints
tests/
└── test_smoke.py        # 15 end-to-end smoke tests
docs/
└── TECHNICAL_DESIGN.md  # Full architecture and API reference
```

---

## Citation

```bibtex
@article{potel2020quantum,
  author    = {Potel, Ranveer},
  title     = {AI-Enabled Post-Quantum Solutions for Anti-Counterfeiting
               and Digital Trust in Global Supply Chains},
  journal   = {International Journal of Computer Technology and
               Electronics Communication (IJCTEC)},
  volume    = {3},
  number    = {6},
  pages     = {2937--2944},
  month     = {November--December},
  year      = {2020},
  doi       = {10.15680/IJCTECE.2020.0306005},
  url       = {http://www.ijctece.com}
}
```

---

## License

MIT License — see [LICENSE](LICENSE) for details.
