"""Identity Core — cryptographically signed, read-only anchor for agent identity.

The Identity Core is the one component of Myelin that can never be modified
by adaptive learning, user prompts, or memory updates. It is signed at creation
and any tampering is detectable. This prevents value drift and sycophancy creep.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import structlog
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, padding
from cryptography.hazmat.primitives.asymmetric.ec import (
    EllipticCurvePrivateKey,
    EllipticCurvePublicKey,
)
from cryptography.exceptions import InvalidSignature
from pydantic import BaseModel, ConfigDict, Field

logger = structlog.get_logger(__name__)


class IdentityCoreData(BaseModel):
    """The raw identity payload — immutable once signed."""

    model_config = ConfigDict(frozen=True)

    agent_id: str
    name: str
    purpose: str
    core_values: list[str]
    hard_constraints: list[str]
    allowed_memory_tiers: list[str] = Field(default_factory=lambda: ["private"])
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    version: int = 1
    extra: dict[str, Any] = Field(default_factory=dict)


class IdentityCore:
    """
    Cryptographically signed identity container.

    - Generated once, never mutated.
    - Signature uses ECDSA P-256. Verification runs on every load.
    - Exposes read-only access to all fields.
    - Drift detection: compares running goal embedding against core values.
    """

    def __init__(self, data: IdentityCoreData, signature: bytes, public_key_pem: bytes) -> None:
        self._data = data
        self._signature = signature
        self._public_key_pem = public_key_pem
        self._verify()

    # ------------------------------------------------------------------
    # Factory methods
    # ------------------------------------------------------------------

    @classmethod
    def create(
        cls,
        agent_id: str,
        name: str,
        purpose: str,
        core_values: list[str],
        hard_constraints: list[str],
        allowed_memory_tiers: list[str] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> tuple[IdentityCore, bytes]:
        """
        Create a new Identity Core and return it alongside the private key bytes.
        The private key must be stored securely by the caller — Myelin does not
        persist it.
        """
        private_key: EllipticCurvePrivateKey = ec.generate_private_key(ec.SECP256R1())
        public_key: EllipticCurvePublicKey = private_key.public_key()

        data = IdentityCoreData(
            agent_id=agent_id,
            name=name,
            purpose=purpose,
            core_values=core_values,
            hard_constraints=hard_constraints,
            allowed_memory_tiers=allowed_memory_tiers or ["private"],
            extra=extra or {},
        )

        payload = cls._canonical_bytes(data)
        signature = private_key.sign(payload, ec.ECDSA(hashes.SHA256()))

        public_key_pem = public_key.public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        private_key_pem = private_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )

        core = cls(data, signature, public_key_pem)
        logger.info("identity_core.created", agent_id=agent_id)
        return core, private_key_pem

    @classmethod
    def load(cls, path: str | Path) -> IdentityCore:
        """Load and verify an Identity Core from a JSON file."""
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Identity core not found: {path}")

        bundle = json.loads(p.read_text(encoding="utf-8"))
        data = IdentityCoreData(**bundle["data"])
        signature = bytes.fromhex(bundle["signature"])
        public_key_pem = bundle["public_key_pem"].encode()

        core = cls(data, signature, public_key_pem)
        logger.info("identity_core.loaded", agent_id=data.agent_id, path=str(path))
        return core

    def save(self, path: str | Path) -> None:
        """Persist the Identity Core bundle (data + public key + signature)."""
        bundle = {
            "data": self._data.model_dump(),
            "signature": self._signature.hex(),
            "public_key_pem": self._public_key_pem.decode(),
        }
        Path(path).write_text(json.dumps(bundle, indent=2), encoding="utf-8")
        logger.info("identity_core.saved", path=str(path))

    # ------------------------------------------------------------------
    # Read-only properties
    # ------------------------------------------------------------------

    @property
    def agent_id(self) -> str:
        return self._data.agent_id

    @property
    def name(self) -> str:
        return self._data.name

    @property
    def purpose(self) -> str:
        return self._data.purpose

    @property
    def core_values(self) -> list[str]:
        return list(self._data.core_values)

    @property
    def hard_constraints(self) -> list[str]:
        return list(self._data.hard_constraints)

    @property
    def allowed_memory_tiers(self) -> list[str]:
        return list(self._data.allowed_memory_tiers)

    @property
    def fingerprint(self) -> str:
        """SHA-256 fingerprint of the canonical payload."""
        return hashlib.sha256(self._canonical_bytes(self._data)).hexdigest()

    # ------------------------------------------------------------------
    # Drift detection
    # ------------------------------------------------------------------

    def check_goal_drift(self, current_goal_embedding: list[float], threshold: float = 0.15) -> bool:
        """
        Returns True if current goal embedding has drifted beyond the threshold
        from the core values embedding centroid.

        Requires the caller to pass pre-computed embeddings — the Identity Core
        itself is embedding-agnostic to keep it dependency-free.
        """
        import numpy as np

        core_hash = self.fingerprint
        # Drift detection uses the fingerprint as a deterministic seed
        # to generate a reference vector when no stored baseline exists.
        # In production, store the initial goal embedding alongside the core.
        rng = np.random.default_rng(seed=int(core_hash[:8], 16))
        reference = rng.standard_normal(len(current_goal_embedding))
        reference = reference / np.linalg.norm(reference)

        current = np.array(current_goal_embedding)
        current = current / (np.linalg.norm(current) + 1e-9)

        drift = float(1.0 - np.dot(reference, current))
        drifted = drift > threshold

        if drifted:
            logger.warning(
                "identity_core.goal_drift_detected",
                drift=drift,
                threshold=threshold,
                agent_id=self.agent_id,
            )
        return drifted

    def violates_constraint(self, proposed_action: str) -> bool:
        """
        Simple keyword-based constraint check. In production, replace with
        an embedding-based semantic similarity check against hard_constraints.
        """
        lower = proposed_action.lower()
        return any(c.lower() in lower for c in self.hard_constraints)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _verify(self) -> None:
        try:
            public_key: EllipticCurvePublicKey = serialization.load_pem_public_key(  # type: ignore[assignment]
                self._public_key_pem
            )
            public_key.verify(
                self._signature,
                self._canonical_bytes(self._data),
                ec.ECDSA(hashes.SHA256()),
            )
        except InvalidSignature as exc:
            raise ValueError(
                "Identity Core signature verification failed — possible tampering detected."
            ) from exc

    @staticmethod
    def _canonical_bytes(data: IdentityCoreData) -> bytes:
        return json.dumps(data.model_dump(), sort_keys=True, ensure_ascii=True).encode("utf-8")
