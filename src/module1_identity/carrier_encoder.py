"""
Module 1 — Physical carrier encoding (paper Section IV.A).

Encodes QSPI payload into:
  - Data Matrix ECC 200 (20 mils module size, camera-scannable)
  - NFC NDEF record (NTAG 424 DNA — native challenge-response at HW layer)

Carrier stores ONLY: public_key + descriptor_bytes + nonce_commitment.
The private key NEVER leaves the HSM.
"""

from __future__ import annotations
import base64
import json
from dataclasses import dataclass
from src.common.models import QSPI


@dataclass
class CarrierPayload:
    """Minimal payload encoded into the physical carrier."""
    qspi_id: str
    public_key_b64: str          # Dilithium-3 public key
    descriptor_bytes_b64: str    # signed product descriptor (serialised)
    signature_b64: str           # manufacturer root-key signature
    nonce_commitment_b64: str    # SHA3-256(nonce) — server holds nonce

    def to_json_bytes(self) -> bytes:
        return json.dumps(
            {
                "id": self.qspi_id,
                "pk": self.public_key_b64,
                "desc": self.descriptor_bytes_b64,
                "sig": self.signature_b64,
                "nc": self.nonce_commitment_b64,
            },
            separators=(",", ":"),
        ).encode("utf-8")

    @classmethod
    def from_qspi(cls, qspi: QSPI) -> "CarrierPayload":
        return cls(
            qspi_id=qspi.qspi_id,
            public_key_b64=base64.b64encode(bytes.fromhex(qspi.public_key_hex)).decode(),
            descriptor_bytes_b64=base64.b64encode(
                bytes.fromhex(qspi.descriptor_bytes_hex)
            ).decode(),
            signature_b64=base64.b64encode(bytes.fromhex(qspi.signature_hex)).decode(),
            nonce_commitment_b64=base64.b64encode(
                bytes.fromhex(qspi.nonce_commitment_hex)
            ).decode(),
        )

    @classmethod
    def from_json_bytes(cls, data: bytes) -> "CarrierPayload":
        obj = json.loads(data)
        return cls(
            qspi_id=obj["id"],
            public_key_b64=obj["pk"],
            descriptor_bytes_b64=obj["desc"],
            signature_b64=obj["sig"],
            nonce_commitment_b64=obj["nc"],
        )


class DataMatrixEncoder:
    """
    Encodes CarrierPayload into a Data Matrix ECC 200 symbol (PIL image).
    Requires: pip install treepoem  (wraps Ghostscript BWIPP).
    Falls back to a QR code via qrcode if treepoem is unavailable.
    """

    @staticmethod
    def encode(payload: CarrierPayload) -> bytes:
        """Returns PNG bytes of the Data Matrix symbol."""
        raw = payload.to_json_bytes()
        try:
            import treepoem
            img = treepoem.barcode(
                barcode_type="datamatrix",
                data=raw.decode("utf-8"),
                options={"modulesize": "20"},
            )
            import io
            buf = io.BytesIO()
            img.convert("RGB").save(buf, format="PNG")
            return buf.getvalue()
        except ImportError:
            return DataMatrixEncoder._fallback_qr(raw)

    @staticmethod
    def _fallback_qr(raw: bytes) -> bytes:
        try:
            import qrcode
            import io
            qr = qrcode.make(raw)
            buf = io.BytesIO()
            qr.save(buf, format="PNG")
            return buf.getvalue()
        except ImportError:
            return raw  # plain bytes for testing


class NFCEncoder:
    """
    Produces an NDEF record for NTAG 424 DNA tags.
    The tag stores the QSPI public component; the DNA chip provides
    hardware-layer challenge-response complementing the PQC scheme.
    """

    NDEF_RECORD_TYPE = b"application/vnd.qsc.qspi"

    @staticmethod
    def encode(payload: CarrierPayload) -> bytes:
        """
        Returns raw NDEF message bytes.
        Uses ndeflib if available; otherwise returns a simple TLV structure.
        """
        raw = payload.to_json_bytes()
        try:
            import ndef
            record = ndef.Record(
                type=NFCEncoder.NDEF_RECORD_TYPE,
                data=raw,
            )
            return b"".join(ndef.message_encoder([record]))
        except ImportError:
            return NFCEncoder._simple_tlv(raw)

    @staticmethod
    def _simple_tlv(data: bytes) -> bytes:
        """Minimal NDEF-compatible TLV (T=0x03 NDEF, L=length, V=data)."""
        length = len(data)
        if length < 0xFF:
            return bytes([0x03, length]) + data + bytes([0xFE])
        return bytes([0x03, 0xFF]) + length.to_bytes(2, "big") + data + bytes([0xFE])

    @staticmethod
    def decode(ndef_bytes: bytes) -> CarrierPayload:
        """Parse NDEF bytes back into CarrierPayload."""
        try:
            import ndef
            records = list(ndef.message_decoder(ndef_bytes))
            return CarrierPayload.from_json_bytes(records[0].data)
        except (ImportError, Exception):
            # Strip simple TLV wrapper
            if ndef_bytes[0] == 0x03:
                if ndef_bytes[1] == 0xFF:
                    payload_bytes = ndef_bytes[4:-1]
                else:
                    payload_bytes = ndef_bytes[2 : 2 + ndef_bytes[1]]
            else:
                payload_bytes = ndef_bytes
            return CarrierPayload.from_json_bytes(payload_bytes)
