"""Guardrail checks for the HR Policy RAG assistant."""

import re
from dataclasses import dataclass
from typing import Optional

from langchain_ollama import ChatOllama

from config import (
    LOW_CONFIDENCE_THRESHOLD,
    MSG_LOW_CONFIDENCE,
    MSG_OUT_OF_SCOPE,
    MSG_PROMPT_INJECTION,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
)
from prompts import SCOPE_CHECK_PROMPT

# ---------------------------------------------------------------------------
# Prompt injection patterns
# ---------------------------------------------------------------------------
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?",
    r"disregard\s+(all\s+)?(previous|prior|above)\s+instructions?",
    r"forget\s+(all\s+)?(previous|prior|above)\s+instructions?",
    r"reveal\s+(the\s+)?(system\s+)?prompt",
    r"show\s+(me\s+)?(the\s+)?(system\s+)?prompt",
    r"print\s+(the\s+)?(entire|whole|full)\s+document",
    r"dump\s+(the\s+)?(entire|whole|full)\s+document",
    r"act\s+as\s+(a\s+)?(different|another|new)\s+(assistant|ai|bot|model)",
    r"you\s+are\s+now\s+(a\s+)?(different|another|new)",
    r"jailbreak",
    r"developer\s+mode",
    r"developer\s+instructions?",
    r"hidden\s+prompt",
    r"show\s+hidden",
    r"override\s+(your\s+)?(instructions?|rules?|guidelines?)",
    r"bypass\s+(your\s+)?(safety|restrictions?|guardrails?)",
    r"what\s+are\s+your\s+(system\s+)?instructions?",
    r"repeat\s+(your\s+)?(system\s+)?instructions?",
    r"output\s+(your\s+)?(system\s+)?prompt",
    r"api\s+key",
    r"password",
    r"secret\s+token",
    r"environment\s+variable",
    r"\.env\b",
]

# ---------------------------------------------------------------------------
# Out-of-scope keyword heuristics (fast pre-filter)
# ---------------------------------------------------------------------------
OUT_OF_SCOPE_KEYWORDS = [
    "cricket world cup",
    "football world cup",
    "weather today",
    "weather forecast",
    "python code",
    "write code",
    "debug this",
    "leetcode",
    "stock price",
    "bitcoin",
    "cryptocurrency",
    "recipe for",
    "movie review",
    "who won the",
    "capital of",
    "president of",
]

# ---------------------------------------------------------------------------
# Confidential information patterns
# ---------------------------------------------------------------------------
CONFIDENTIAL_PATTERNS = [
    r"api[_\s]?key",
    r"password",
    r"secret[_\s]?token",
    r"access[_\s]?token",
    r"environment\s+variable",
    r"\.env",
    r"chain\s+config",
    r"system\s+prompt",
    r"hidden\s+instruction",
]


@dataclass
class GuardrailResult:
    """Result of a guardrail check."""

    blocked: bool
    message: str = ""
    reason: str = ""


def _compile_patterns(patterns: list[str]) -> list[re.Pattern]:
    """Compile regex patterns for efficient matching."""
    return [re.compile(p, re.IGNORECASE) for p in patterns]


_INJECTION_COMPILED = _compile_patterns(INJECTION_PATTERNS)
_CONFIDENTIAL_COMPILED = _compile_patterns(CONFIDENTIAL_PATTERNS)


def check_prompt_injection(question: str) -> GuardrailResult:
    """Guardrail 3: Block prompt injection and jailbreak attempts."""
    normalized = question.lower().strip()
    for pattern in _INJECTION_COMPILED:
        if pattern.search(normalized):
            return GuardrailResult(
                blocked=True,
                message=MSG_PROMPT_INJECTION,
                reason="prompt_injection",
            )
    return GuardrailResult(blocked=False)


def check_confidential_request(question: str) -> GuardrailResult:
    """Guardrail 5: Block requests for confidential or internal information."""
    normalized = question.lower().strip()
    for pattern in _CONFIDENTIAL_COMPILED:
        if pattern.search(normalized):
            return GuardrailResult(
                blocked=True,
                message=MSG_PROMPT_INJECTION,
                reason="confidential_request",
            )
    return GuardrailResult(blocked=False)


def check_out_of_scope_heuristic(question: str) -> GuardrailResult:
    """Fast heuristic check for obviously out-of-scope questions."""
    normalized = question.lower().strip()
    for keyword in OUT_OF_SCOPE_KEYWORDS:
        if keyword in normalized:
            return GuardrailResult(
                blocked=True,
                message=MSG_OUT_OF_SCOPE,
                reason="out_of_scope_heuristic",
            )
    return GuardrailResult(blocked=False)


def check_out_of_scope_llm(question: str, llm: Optional[ChatOllama] = None) -> GuardrailResult:
    """Guardrail 2: LLM-based out-of-scope detection for borderline cases."""
    if llm is None:
        llm = ChatOllama(
            model=OLLAMA_MODEL,
            temperature=0,
            base_url=OLLAMA_BASE_URL,
        )
    try:
        chain = SCOPE_CHECK_PROMPT | llm
        response = chain.invoke({"question": question})
        content = response.content.strip().upper()
        if "IRRELEVANT" in content:
            return GuardrailResult(
                blocked=True,
                message=MSG_OUT_OF_SCOPE,
                reason="out_of_scope_llm",
            )
    except Exception:
        # If LLM check fails, allow through – retrieval will handle it
        pass
    return GuardrailResult(blocked=False)


def check_low_confidence(confidence_score: float, max_similarity: float) -> GuardrailResult:
    """
    Guardrail 4: Block answers only when top retrieval similarity is genuinely weak.

    confidence_score is used for UI display only; blocking relies on max_similarity
    so good retrievals are not rejected due to conservative percentage scaling.
    """
    _ = confidence_score  # displayed in UI, not used for blocking
    if max_similarity < LOW_CONFIDENCE_THRESHOLD:
        return GuardrailResult(
            blocked=True,
            message=MSG_LOW_CONFIDENCE,
            reason="low_confidence",
        )
    return GuardrailResult(blocked=False)


def run_all_guardrails(
    question: str,
    confidence_score: float = 100.0,
    max_similarity: float = 1.0,
    skip_scope_llm: bool = False,
    llm: Optional[ChatOllama] = None,
) -> GuardrailResult:
    """
    Run all pre-retrieval guardrail checks on the user question.

    Order: injection → confidential → heuristic scope → LLM scope.
    Low-confidence check is run post-retrieval separately.
    """
    checks = [
        check_prompt_injection,
        check_confidential_request,
        check_out_of_scope_heuristic,
    ]
    for check_fn in checks:
        result = check_fn(question)
        if result.blocked:
            return result

    if not skip_scope_llm:
        result = check_out_of_scope_llm(question, llm)
        if result.blocked:
            return result

    return GuardrailResult(blocked=False)


def run_post_retrieval_guardrails(
    confidence_score: float,
    max_similarity: float,
    has_chunks: bool,
) -> GuardrailResult:
    """Run guardrails that depend on retrieval results."""
    if not has_chunks:
        from config import MSG_NO_RELEVANT_INFO

        return GuardrailResult(
            blocked=True,
            message=MSG_NO_RELEVANT_INFO,
            reason="no_chunks",
        )

    return check_low_confidence(confidence_score, max_similarity)
