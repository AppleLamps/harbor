"""Ed25519 cryptographic signing for action receipts."""

from __future__ import annotations

import json
from pathlib import Path

import asyncpg
import structlog
from nacl.encoding import URLSafeBase64Encoder
from nacl.signing import SigningKey

from harbor.models import ActionReceipt

logger = structlog.get_logger()

def _default_key_dir() -> Path:
    return Path.home() / ".harbor" / "keys"

ENSURE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS action_receipts (
    receipt_id  TEXT PRIMARY KEY,
    agent_id    TEXT NOT NULL,
    step        INT NOT NULL,
    action      TEXT NOT NULL,
    result      TEXT NOT NULL,
    timestamp   TIMESTAMPTZ NOT NULL,
    signature   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_receipts_agent_id ON action_receipts (agent_id);
"""


class ActionSigner:
    """Ed25519 signer — file-backed with auto-key-generation."""

    def __init__(self, key_path: str | None = None):
        if key_path is None:
            key_path = str(_default_key_dir() / "agent.key")

        key_file = Path(key_path)
        pub_file = key_file.with_suffix(".pub")

        if key_file.exists():
            raw = key_file.read_bytes()
            self._signing_key = SigningKey(raw)
            logger.info("signer.loaded_key", path=key_path)
        else:
            self._signing_key = SigningKey.generate()
            key_file.parent.mkdir(parents=True, exist_ok=True)
            key_file.write_bytes(bytes(self._signing_key))
            pub_file.write_bytes(self._signing_key.verify_key.encode(encoder=URLSafeBase64Encoder))
            logger.info("signer.generated_key", path=key_path)

    def _canonical_payload(self, receipt: ActionReceipt) -> bytes:
        """Build canonical JSON payload from receipt fields (excluding signature)."""
        data = {
            "receipt_id": receipt.receipt_id,
            "agent_id": receipt.agent_id,
            "step": receipt.step,
            "action": receipt.action,
            "result": receipt.result,
            "timestamp": receipt.timestamp.isoformat(),
        }
        return json.dumps(data, sort_keys=True).encode()

    def sign(self, receipt: ActionReceipt) -> str:
        """Sign a receipt and return the base64url signature."""
        data = self._canonical_payload(receipt)
        signed = self._signing_key.sign(data, encoder=URLSafeBase64Encoder)
        return signed.signature.decode()

    def verify(self, receipt: ActionReceipt, signature: str) -> bool:
        """Verify a signature against a receipt. Returns True if valid."""
        vk = self._signing_key.verify_key
        data = self._canonical_payload(receipt)
        try:
            sig_bytes = URLSafeBase64Encoder.decode(signature.encode())
            vk.verify(data, sig_bytes)
            return True
        except Exception:
            return False

    def export_public_key(self) -> str:
        """Return the base64url-encoded public verification key."""
        return self._signing_key.verify_key.encode(encoder=URLSafeBase64Encoder).decode()

    @classmethod
    async def ensure_table(cls, pool: asyncpg.Pool) -> None:
        """Create the action_receipts table if it doesn't exist."""
        async with pool.acquire() as conn:
            await conn.execute(ENSURE_TABLE_SQL)
            logger.info("signer.table_ensured")


# Backward-compat alias
Signer = ActionSigner
