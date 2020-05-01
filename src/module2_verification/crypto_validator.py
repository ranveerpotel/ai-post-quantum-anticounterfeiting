"""
Module 2 — Stage 1: Cryptographic Validation (paper Section III.B, step 1).

Validates:
  1. Manufacturer root-key signature over (product_pk || descriptor_bytes).
  2. Optionally: challenge-response signature from the product's HSM-bound key.

Validation is deterministic — AUC-ROC = 1.0 by construction (Table II).
"""

from __future__ import annotations
from src.common.models import QSPI, ScanEvent
from src.module1_identity.qspi_generator import DilithiumPQC, QSPIGenerator


class CryptoValidator:

    def __init__(self, generator: QSPIGenerator) -> None:
        self._generator = generator
        self._manufacturer_pk = generator.get_manufacturer_public_key()

    def validate_qspi(self, qspi: QSPI) -> bool:
        """
        Verify the manufacturer root-key signature on (product_pk || descriptor_bytes).
        Returns False immediately if signature check fails → counterfeit with high confidence.
        """
        product_pk = bytes.fromhex(qspi.public_key_hex)
        descriptor_bytes = bytes.fromhex(qspi.descriptor_bytes_hex)
        signature = bytes.fromhex(qspi.signature_hex)
        payload = product_pk + descriptor_bytes
        return DilithiumPQC.verify(self._manufacturer_pk, payload, signature)

    def validate_challenge_response(
        self,
        qspi: QSPI,
        challenge: bytes,
        response: bytes,
    ) -> bool:
        """
        Verify that the physical carrier's HSM-bound private key signed
        the server-issued challenge. Prevents replay attacks via session nonce.
        """
        return self._generator.verify_challenge_response(qspi, challenge, response)

    def full_validate(self, qspi: QSPI, scan_event: ScanEvent) -> bool:
        """
        Combined validation: descriptor signature + optional challenge-response.
        If challenge_response is absent (consumer scan without NFC), only the
        descriptor signature is checked.
        """
        if not self.validate_qspi(qspi):
            return False
        if scan_event.challenge_nonce and scan_event.challenge_response:
            challenge = bytes.fromhex(scan_event.challenge_nonce)
            response = bytes.fromhex(scan_event.challenge_response)
            return self.validate_challenge_response(qspi, challenge, response)
        return True
