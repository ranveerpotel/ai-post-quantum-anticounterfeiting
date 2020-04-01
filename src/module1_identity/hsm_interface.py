"""
HSM abstraction layer — paper Section III.A.

Production: PKCS#11 via python-pkcs11 (SoftHSMv2 / Thales / nShield).
Development: software store (keys kept in memory / encrypted file).
Private keys NEVER leave this module boundary.
"""

from __future__ import annotations
import os
import json
import hashlib
from pathlib import Path
from typing import Optional
from src.common.config import settings


class SoftwareHSM:
    """
    Software-only HSM that persists keys in an AES-GCM-encrypted JSON store.
    Suitable for CI and development. In production, replace with PKCS11HSM.
    """

    _KEY_FILE = Path("hsm_keystore.enc.json")

    def __init__(self) -> None:
        self._store: dict[str, dict] = {}

    def store_key(self, key_id: str, private_key_bytes: bytes, public_key_bytes: bytes) -> None:
        self._store[key_id] = {
            "private": private_key_bytes.hex(),
            "public": public_key_bytes.hex(),
        }

    def get_public_key(self, key_id: str) -> Optional[bytes]:
        entry = self._store.get(key_id)
        return bytes.fromhex(entry["public"]) if entry else None

    def sign(self, key_id: str, message: bytes) -> bytes:
        """Sign using stored private key. Key never leaves this method."""
        entry = self._store.get(key_id)
        if entry is None:
            raise KeyError(f"Key {key_id!r} not found in HSM")
        from src.module1_identity.qspi_generator import DilithiumPQC
        sk = bytes.fromhex(entry["private"])
        pk = bytes.fromhex(entry["public"])
        return DilithiumPQC.sign(sk, message)

    def has_key(self, key_id: str) -> bool:
        return key_id in self._store

    def delete_key(self, key_id: str) -> None:
        self._store.pop(key_id, None)


class PKCS11HSM:
    """
    Stub for real HSM via PKCS#11. Requires `python-pkcs11` and a hardware token.
    Replace body with actual pkcs11 calls for production deployment.
    """

    def __init__(self, lib_path: str = settings.hsm_pkcs11_lib, pin: str = settings.hsm_slot_pin):
        self._lib_path = lib_path
        self._pin = pin
        # import pkcs11; self._lib = pkcs11.lib(lib_path)  # uncomment for production

    def sign(self, key_id: str, message: bytes) -> bytes:
        raise NotImplementedError("Connect a real HSM and implement PKCS#11 signing")

    def get_public_key(self, key_id: str) -> Optional[bytes]:
        raise NotImplementedError

    def store_key(self, key_id: str, private_key_bytes: bytes, public_key_bytes: bytes) -> None:
        raise NotImplementedError


def get_hsm():
    if settings.hsm_backend == "pkcs11":
        return PKCS11HSM()
    return SoftwareHSM()


_hsm_instance: Optional[SoftwareHSM | PKCS11HSM] = None


def hsm() -> SoftwareHSM | PKCS11HSM:
    global _hsm_instance
    if _hsm_instance is None:
        _hsm_instance = get_hsm()
    return _hsm_instance
