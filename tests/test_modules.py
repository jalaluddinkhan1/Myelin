"""Tests for Phase 2 higher-order cognitive modules."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from myelin.core.types import (
    EpisodicMemory,
    EpisodeOutcome,
    EnvironmentState,
    InteractionTrace,
    MemoryType,
    OutcomeLabel,
    ReflectiveMemory,
)
from myelin.modules.compression import EbbinghausDecayEngine, PrototypeClusterer
from myelin.modules.dreaming import ExperienceReplayBuffer, PatternDetector
from myelin.modules.evolution import WeightEvolver, SemanticDriftDetector, RetrievalQualityMonitor
from myelin.modules.reflection import ReflectionScorer, AdversarialReflector
from myelin.core.types import RouterWeights, CapabilityEstimate


# ---------------------------------------------------------------------------
# Reflection Layer
# ---------------------------------------------------------------------------


class TestReflectionScorer:
    def setup_method(self) -> None:
        self.scorer = ReflectionScorer()

    def test_success_scores_high(self) -> None:
        score = self.scorer.compute(
            outcome=OutcomeLabel.SUCCESS,
            surprise_score=0.1,
            goal_deviation=0.05,
            latency_ms=500.0,
        )
        assert score > 0.7

    def test_failure_scores_low(self) -> None:
        score = self.scorer.compute(
            outcome=OutcomeLabel.FAILURE,
            surprise_score=0.8,
            goal_deviation=0.5,
            latency_ms=8000.0,
        )
        assert score < 0.4

    def test_bounded_zero_to_one(self) -> None:
        score = self.scorer.compute(
            outcome=OutcomeLabel.SUCCESS,
            surprise_score=0.0,
            goal_deviation=0.0,
            latency_ms=100.0,
        )
        assert 0.0 <= score <= 1.0

    def test_surprise_reduces_score(self) -> None:
        low_surprise = self.scorer.compute(
            outcome=OutcomeLabel.SUCCESS, surprise_score=0.0, goal_deviation=0.0, latency_ms=500
        )
        high_surprise = self.scorer.compute(
            outcome=OutcomeLabel.SUCCESS, surprise_score=0.9, goal_deviation=0.0, latency_ms=500
        )
        assert low_surprise > high_surprise


class TestAdversarialReflector:
    def setup_method(self) -> None:
        self.reflector = AdversarialReflector()
        self.trace = InteractionTrace(
            agent_id="test-agent",
            session_id="sess-001",
            input_text="help me",
            output_text="ok",
            outcome=OutcomeLabel.SUCCESS,
        )

    def test_caps_confidence_increase_with_low_samples(self) -> None:
        caps = [
            CapabilityEstimate(capability="python", confidence=0.95, sample_count=2)
        ]
        _, challenged_caps = self.reflector.challenge([], caps, self.trace)
        assert challenged_caps[0].confidence <= 0.7

    def test_does_not_reduce_well_sampled_confidence(self) -> None:
        caps = [
            CapabilityEstimate(capability="python", confidence=0.95, sample_count=50)
        ]
        _, challenged_caps = self.reflector.challenge([], caps, self.trace)
        assert challenged_caps[0].confidence > 0.7

    def test_challenges_absolute_rules(self) -> None:
        deltas = ["always use async", "never block the event loop"]
        challenged_deltas, _ = self.reflector.challenge(deltas, [], self.trace)
        # Should add adversarial challenge comments
        adversarial_count = sum(1 for d in challenged_deltas if "ADVERSARIAL" in d)
        assert adversarial_count == 2


# ---------------------------------------------------------------------------
# Compression Layer
# ---------------------------------------------------------------------------


class TestEbbinghausDecayEngine:
    def setup_method(self) -> None:
        self.engine = EbbinghausDecayEngine()

    def test_fresh_memory_minimal_decay(self) -> None:
        new_decay = self.engine.compute_new_decay(
            current_decay=1.0,
            days_since_access=0.0,
            access_count=0,
            memory_type="episodic",
        )
        assert new_decay > 0.99

    def test_old_unaccessed_memory_decays_significantly(self) -> None:
        new_decay = self.engine.compute_new_decay(
            current_decay=1.0,
            days_since_access=60.0,
            access_count=0,
            memory_type="episodic",
        )
        assert new_decay < 0.5

    def test_rehearsal_slows_decay(self) -> None:
        no_rehearsal = self.engine.compute_new_decay(1.0, 14.0, 0, "episodic")
        with_rehearsal = self.engine.compute_new_decay(1.0, 14.0, 20, "episodic")
        assert with_rehearsal > no_rehearsal

    def test_high_salience_slows_decay(self) -> None:
        low_sal = self.engine.compute_new_decay(1.0, 14.0, 0, "episodic", 0.0, 0.0)
        high_sal = self.engine.compute_new_decay(1.0, 14.0, 0, "episodic", 0.9, 0.9)
        assert high_sal > low_sal

    def test_semantic_decays_much_slower_than_episodic(self) -> None:
        episodic = self.engine.compute_new_decay(1.0, 30.0, 0, "episodic")
        semantic = self.engine.compute_new_decay(1.0, 30.0, 0, "semantic")
        assert semantic > episodic


# ---------------------------------------------------------------------------
# Dreaming Layer
# ---------------------------------------------------------------------------


class TestExperienceReplayBuffer:
    def test_add_and_sample(self, episodic_memory: EpisodicMemory) -> None:
        buf = ExperienceReplayBuffer(capacity=100)
        buf.add(episodic_memory)
        assert len(buf) == 1
        samples = buf.sample(1)
        assert len(samples) == 1

    def test_capacity_limit(self) -> None:
        buf = ExperienceReplayBuffer(capacity=5)
        for i in range(10):
            ep = EpisodicMemory(agent_id="agent", content=f"episode {i}")
            buf.add(ep)
        assert len(buf) == 5

    def test_prioritizes_failures(self) -> None:
        buf = ExperienceReplayBuffer(capacity=100)
        for i in range(5):
            ep = EpisodicMemory(
                agent_id="agent",
                content=f"success {i}",
                outcome=EpisodeOutcome(label=OutcomeLabel.SUCCESS),
                surprise_score=0.0,
            )
            buf.add(ep)
        failure_ep = EpisodicMemory(
            agent_id="agent",
            content="critical failure",
            outcome=EpisodeOutcome(label=OutcomeLabel.FAILURE),
            surprise_score=0.9,
            emotional_salience=0.9,
        )
        buf.add(failure_ep)
        samples = buf.sample(1, prioritize_failures=True, prioritize_surprises=True)
        assert samples[0].id == failure_ep.id


class TestPatternDetector:
    def test_detects_recurring_task_failures(self) -> None:
        detector = PatternDetector()
        failures = [
            EpisodicMemory(
                agent_id="agent",
                content=f"fail {i}",
                environment=EnvironmentState(task="deploy"),
                outcome=EpisodeOutcome(label=OutcomeLabel.FAILURE),
            )
            for i in range(3)
        ]
        patterns = detector.detect(failures)
        assert len(patterns) == 1
        assert "deploy" in patterns[0].pattern_description

    def test_no_pattern_from_single_failure(self) -> None:
        detector = PatternDetector()
        single = [EpisodicMemory(
            agent_id="agent",
            content="one off",
            outcome=EpisodeOutcome(label=OutcomeLabel.FAILURE),
        )]
        patterns = detector.detect(single)
        assert len(patterns) == 0

    def test_ignores_successes(self) -> None:
        detector = PatternDetector()
        successes = [
            EpisodicMemory(
                agent_id="agent",
                content=f"success {i}",
                environment=EnvironmentState(task="build"),
                outcome=EpisodeOutcome(label=OutcomeLabel.SUCCESS),
            )
            for i in range(5)
        ]
        patterns = detector.detect(successes)
        assert len(patterns) == 0


# ---------------------------------------------------------------------------
# Evolution Layer
# ---------------------------------------------------------------------------


class TestWeightEvolver:
    def test_increases_beta_on_high_semantic_quality(self) -> None:
        evolver = WeightEvolver(learning_rate=0.1)
        weights = RouterWeights()
        old_beta = weights.beta
        quality = {MemoryType.SEMANTIC: 0.9}
        updated, deltas = evolver.update(weights, quality)
        assert "beta" in deltas

    def test_weights_remain_normalized(self) -> None:
        evolver = WeightEvolver(learning_rate=0.1)
        weights = RouterWeights()
        quality = {
            MemoryType.EPISODIC: 0.8,
            MemoryType.SEMANTIC: 0.9,
            MemoryType.REFLECTIVE: 0.7,
        }
        updated, _ = evolver.update(weights, quality)
        weight_sum = (
            updated.alpha + updated.beta + updated.gamma + updated.delta
            + updated.zeta + updated.eta + updated.theta
        )
        assert abs(weight_sum - 1.0) < 0.01


class TestRetrievalQualityMonitor:
    def test_tracks_quality_by_type(self) -> None:
        monitor = RetrievalQualityMonitor()
        monitor.record("m1", MemoryType.EPISODIC, True, "success")
        monitor.record("m2", MemoryType.EPISODIC, True, "success")
        monitor.record("m3", MemoryType.EPISODIC, False, "failure")

        quality = monitor.quality_by_type()
        assert MemoryType.EPISODIC in quality
        assert abs(quality[MemoryType.EPISODIC] - 2 / 3) < 0.01

    def test_clear_resets_signals(self) -> None:
        monitor = RetrievalQualityMonitor()
        monitor.record("m1", MemoryType.SEMANTIC, True, "success")
        monitor.clear()
        assert monitor.quality_by_type() == {}
