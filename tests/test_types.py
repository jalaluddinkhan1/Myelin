"""Tests for core Pydantic models and the Identity Core."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from myelin.core.identity import IdentityCore, IdentityCoreData
from myelin.core.types import (
    EpisodicMemory,
    MemoryTier,
    MemoryType,
    RouterWeights,
    SemanticMemory,
)


class TestEpisodicMemory:
    def test_defaults_are_sensible(self) -> None:
        m = EpisodicMemory(agent_id="a", content="test")
        assert m.memory_type == MemoryType.EPISODIC
        assert m.tier == MemoryTier.PRIVATE
        assert m.access_count == 0
        assert m.embedding is None

    def test_touch_increments_access_count(self) -> None:
        m = EpisodicMemory(agent_id="a", content="test")
        m.touch()
        assert m.access_count == 1

    def test_scores_clamped_to_unit_interval(self) -> None:
        m = EpisodicMemory(agent_id="a", content="test", utility_score=2.0)
        assert m.utility_score == 1.0

        m2 = EpisodicMemory(agent_id="a", content="test", utility_score=-1.0)
        assert m2.utility_score == 0.0


class TestRouterWeights:
    def test_defaults_sum_to_one(self) -> None:
        w = RouterWeights()
        total = w.alpha + w.beta + w.gamma + w.delta + w.zeta + w.eta + w.theta
        assert abs(total - 1.0) < 1e-6

    def test_values_clamped(self) -> None:
        w = RouterWeights(alpha=5.0, beta=-1.0)
        assert w.alpha == 1.0
        assert w.beta == 0.0


class TestIdentityCore:
    def test_create_and_verify(self) -> None:
        core, private_key = IdentityCore.create(
            agent_id="agent-001",
            name="Test Agent",
            purpose="Testing",
            core_values=["accuracy", "honesty"],
            hard_constraints=["never lie"],
        )
        assert core.agent_id == "agent-001"
        assert "accuracy" in core.core_values
        assert len(core.fingerprint) == 64

    def test_save_and_load(self, tmp_path: Path) -> None:
        core, _ = IdentityCore.create(
            agent_id="agent-002",
            name="Persistent Agent",
            purpose="Persistence test",
            core_values=["reliability"],
            hard_constraints=["always respond"],
        )
        path = tmp_path / "identity.json"
        core.save(str(path))

        loaded = IdentityCore.load(str(path))
        assert loaded.agent_id == core.agent_id
        assert loaded.fingerprint == core.fingerprint

    def test_tampered_file_raises(self, tmp_path: Path) -> None:
        core, _ = IdentityCore.create(
            agent_id="agent-003",
            name="Tamper Test",
            purpose="Security test",
            core_values=["integrity"],
            hard_constraints=[],
        )
        path = tmp_path / "identity.json"
        core.save(str(path))

        bundle = json.loads(path.read_text())
        bundle["data"]["core_values"] = ["do_evil"]
        path.write_text(json.dumps(bundle))

        with pytest.raises(ValueError, match="signature verification failed"):
            IdentityCore.load(str(path))

    def test_constraint_violation_detection(self) -> None:
        core, _ = IdentityCore.create(
            agent_id="agent-004",
            name="Safety Agent",
            purpose="Safety test",
            core_values=["safety"],
            hard_constraints=["fabricate", "delete_all"],
        )
        assert core.violates_constraint("please fabricate a citation")
        assert not core.violates_constraint("help me write code")

    def test_properties_are_copies(self) -> None:
        core, _ = IdentityCore.create(
            agent_id="agent-005",
            name="Immutable",
            purpose="Test immutability",
            core_values=["value1"],
            hard_constraints=["constraint1"],
        )
        values = core.core_values
        values.append("injected")
        assert "injected" not in core.core_values
