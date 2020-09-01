"""
Module 3 — Hyperledger Fabric client (paper Section III.C / IV.C).

Network config (paper):
  - 5 ordering service nodes (Raft consensus)
  - 1 endorsing peer per supply-chain participant organisation
  - Endorsement policy: 3-of-5 signatures required (Byzantine fault-tolerant)
  - Block confirmation latency: ~1.2 s median

Uses fabric-sdk-py (hfc) when available. Falls back to an in-memory mock
suitable for development and testing without a running Fabric network.
"""

from __future__ import annotations
import asyncio
import hashlib
import json
import time
import uuid
from datetime import datetime
from typing import Optional

from src.common.config import settings


class FabricRecord:
    def __init__(self, record_id: str, payload: dict, block_number: int, tx_id: str) -> None:
        self.record_id = record_id
        self.payload = payload
        self.block_number = block_number
        self.tx_id = tx_id
        self.timestamp = datetime.utcnow()


class FabricClientMock:
    """
    In-memory Fabric mock. Append-only ledger, no deletion, simulated
    confirmation latency. Suitable for local development and testing.
    """

    def __init__(self) -> None:
        self._ledger: list[FabricRecord] = []
        self._block_counter = 0

    async def invoke_chaincode(
        self,
        function: str,
        args: list[str],
    ) -> tuple[str, int]:
        """Submit a transaction. Returns (tx_id, block_number)."""
        await asyncio.sleep(0.01)  # simulate ~1.2s latency in production
        self._block_counter += 1
        tx_id = hashlib.sha256(
            (function + json.dumps(args) + str(time.time())).encode()
        ).hexdigest()
        record = FabricRecord(
            record_id=args[0] if args else str(uuid.uuid4()),
            payload={"function": function, "args": args},
            block_number=self._block_counter,
            tx_id=tx_id,
        )
        self._ledger.append(record)
        return tx_id, self._block_counter

    async def query_chaincode(
        self,
        function: str,
        args: list[str],
    ) -> Optional[dict]:
        """Query the ledger (read-only)."""
        if not args:
            return None
        record_id = args[0]
        for rec in reversed(self._ledger):
            if rec.record_id == record_id:
                return rec.payload
        return None

    async def get_block(self, block_number: int) -> Optional[dict]:
        matching = [r for r in self._ledger if r.block_number == block_number]
        return {"block": block_number, "records": len(matching)} if matching else None

    async def get_all_records(self) -> list[dict]:
        return [{"record_id": r.record_id, **r.payload} for r in self._ledger]


class FabricClientReal:
    """
    Production client using fabric-sdk-py (hfc).
    Activate by setting use_fabric_mock=False in config.
    """

    def __init__(self) -> None:
        try:
            from hfc.fabric import Client
            self._client = Client(net_profile=settings.fabric_network_profile)
        except ImportError:
            raise RuntimeError(
                "fabric-sdk-py (hfc) is not installed. "
                "Run: pip install fabric-sdk-py  or set use_fabric_mock=True"
            )

    async def invoke_chaincode(self, function: str, args: list[str]) -> tuple[str, int]:
        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(
            None,
            self._invoke_sync,
            function,
            args,
        )
        return response["tx_id"], response["block_number"]

    def _invoke_sync(self, function: str, args: list[str]) -> dict:
        # fabric-sdk-py invoke pattern
        org = settings.fabric_org_msp
        requestor = self._client.get_user(org, "Admin")
        channel = self._client.new_channel(settings.fabric_channel)
        peers = self._client.get_peers_by_org(org)
        response = self._client.chaincode_invoke(
            requestor=requestor,
            channel_name=settings.fabric_channel,
            peers=peers,
            args=args,
            cc_name=settings.fabric_chaincode,
            fcn=function,
            wait_for_event=True,
        )
        return {"tx_id": str(response), "block_number": -1}

    async def query_chaincode(self, function: str, args: list[str]) -> Optional[dict]:
        raise NotImplementedError("Implement hfc query in production deployment")

    async def get_all_records(self) -> list[dict]:
        raise NotImplementedError


def get_fabric_client() -> FabricClientMock | FabricClientReal:
    if settings.use_fabric_mock:
        return FabricClientMock()
    return FabricClientReal()


_fabric_instance: Optional[FabricClientMock | FabricClientReal] = None


def fabric_client() -> FabricClientMock | FabricClientReal:
    global _fabric_instance
    if _fabric_instance is None:
        _fabric_instance = get_fabric_client()
    return _fabric_instance
