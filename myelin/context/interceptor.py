"""
Context Interceptor — extracts structured intent, state, and temporal markers
from raw LLM inputs before they are augmented with memory.
"""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone
from typing import Any

import structlog
from pydantic import BaseModel, ConfigDict

logger = structlog.get_logger(__name__)


class ParsedContext(BaseModel):
    model_config = ConfigDict(frozen=True)

    raw_input: str
    intent_summary: str
    active_goal: str | None = None
    session_id: str
    agent_id: str
    timestamp: datetime
    is_question: bool = False
    is_task: bool = False
    is_correction: bool = False
    keywords: list[str]
    temporal_references: list[str]
    entity_mentions: list[str]
    estimated_complexity: float  # 0.0 to 1.0


_QUESTION_PATTERNS = re.compile(r"^(what|how|why|when|where|who|is|are|can|could|should|do|did)\b", re.I)
_CORRECTION_PATTERNS = re.compile(r"\b(no[,\s]|wrong|incorrect|that'?s not|you said|actually)\b", re.I)
_TASK_PATTERNS = re.compile(r"\b(create|build|write|generate|fix|refactor|implement|add|delete|update|run|deploy)\b", re.I)
_TEMPORAL_PATTERNS = re.compile(
    r"\b(yesterday|today|last\s+\w+|this\s+week|before|after|previously|earlier|recent|ago)\b", re.I
)


class ContextInterceptor:
    """
    Parses raw LLM input into a structured ParsedContext.

    This is intentionally lightweight — it uses fast regex heuristics,
    not a full NLP pipeline, to stay on the critical path (<5ms target).
    Semantic analysis happens in the Memory Router, not here.
    """

    def __init__(self, agent_id: str, session_id: str | None = None) -> None:
        self._agent_id = agent_id
        self._default_session = session_id or str(uuid.uuid4())

    def parse(
        self,
        text: str,
        session_id: str | None = None,
        active_goal: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> ParsedContext:
        stripped = text.strip()
        words = stripped.lower().split()

        is_question = bool(_QUESTION_PATTERNS.match(stripped)) or stripped.endswith("?")
        is_correction = bool(_CORRECTION_PATTERNS.search(stripped))
        is_task = bool(_TASK_PATTERNS.search(stripped))

        temporal_refs = _TEMPORAL_PATTERNS.findall(stripped)
        keywords = self._extract_keywords(words)
        entities = self._extract_entities(stripped)

        complexity = self._estimate_complexity(stripped, words, is_task)

        return ParsedContext(
            raw_input=stripped,
            intent_summary=self._summarize_intent(stripped, is_question, is_task, is_correction),
            active_goal=active_goal,
            session_id=session_id or self._default_session,
            agent_id=self._agent_id,
            timestamp=datetime.now(timezone.utc),
            is_question=is_question,
            is_task=is_task,
            is_correction=is_correction,
            keywords=keywords[:20],
            temporal_references=[t.strip() for t in temporal_refs],
            entity_mentions=entities[:10],
            estimated_complexity=complexity,
        )

    # ------------------------------------------------------------------
    # Heuristic helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_keywords(words: list[str]) -> list[str]:
        stopwords = {
            "i", "me", "my", "you", "your", "the", "a", "an", "is", "it",
            "to", "in", "on", "of", "and", "or", "but", "this", "that",
            "with", "for", "be", "have", "has", "was", "are", "can", "do",
        }
        return [w for w in words if len(w) > 3 and w not in stopwords]

    @staticmethod
    def _extract_entities(text: str) -> list[str]:
        # Capitalized words as naive entity heuristic
        return list({
            word.rstrip(".,!?;:")
            for word in text.split()
            if word and word[0].isupper() and len(word) > 2
        })

    @staticmethod
    def _estimate_complexity(text: str, words: list[str], is_task: bool) -> float:
        length_score = min(1.0, len(words) / 50.0)
        task_score = 0.3 if is_task else 0.0
        clause_count = text.count(",") + text.count(";") + text.count(" and ")
        clause_score = min(0.4, clause_count * 0.1)
        return min(1.0, length_score * 0.3 + task_score + clause_score)

    @staticmethod
    def _summarize_intent(text: str, is_question: bool, is_task: bool, is_correction: bool) -> str:
        if is_correction:
            return f"correction: {text[:80]}"
        if is_question:
            return f"question: {text[:80]}"
        if is_task:
            return f"task: {text[:80]}"
        return f"statement: {text[:80]}"
