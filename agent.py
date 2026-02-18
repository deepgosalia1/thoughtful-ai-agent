"""
Thoughtful AI Customer Support Agent

Core matching logic using TF-IDF cosine similarity with keyword boosting.
Falls back to an optional LLM (OpenAI) when no knowledge-base match is found,
or to a static fallback when no API key is configured.
"""

from __future__ import annotations

import json
import logging
import os
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import (
    EMPTY_INPUT_RESPONSE,
    FAREWELL_RESPONSE,
    FAREWELLS,
    GREETING_RESPONSE,
    GREETINGS,
    KB_PATH,
    KEYWORD_BONUS_WEIGHT,
    LLM_MAX_TOKENS,
    LLM_MODEL,
    LLM_SYSTEM_PROMPT,
    LLM_TEMPERATURE,
    MAX_GREETING_WORDS,
    SIMILARITY_THRESHOLD,
    STATIC_FALLBACK_RESPONSE,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Knowledge base — loaded from the external JSON file
# ---------------------------------------------------------------------------


def _load_knowledge_base() -> list[dict]:
    """Load and validate the knowledge-base JSON file."""
    try:
        data = json.loads(KB_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError:
        logger.error("Knowledge base file not found at %s", KB_PATH)
        raise
    except json.JSONDecodeError as exc:
        logger.error("Invalid JSON in knowledge base: %s", exc)
        raise

    entries = data.get("questions", [])
    if not entries:
        logger.warning("Knowledge base is empty — agent will always use the fallback.")
    return entries


KNOWLEDGE_BASE: list[dict] = _load_knowledge_base()

# ---------------------------------------------------------------------------
# Optional LLM fallback (OpenAI)
# ---------------------------------------------------------------------------

_openai_client = None

try:
    import openai

    _api_key = os.environ.get("OPENAI_API_KEY", "")
    if _api_key:
        _openai_client = openai.OpenAI(api_key=_api_key)
        logger.info("OpenAI LLM fallback enabled.")
    else:
        logger.info("OPENAI_API_KEY not set — LLM fallback disabled.")
except ImportError:
    logger.info("openai package not installed — LLM fallback disabled.")


def _llm_fallback(user_message: str) -> str | None:
    """Ask an LLM for a generic response.  Returns *None* on failure."""
    if _openai_client is None:
        return None
    try:
        response = _openai_client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": LLM_SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            max_tokens=LLM_MAX_TOKENS,
            temperature=LLM_TEMPERATURE,
        )
        return response.choices[0].message.content
    except Exception:
        logger.exception("LLM fallback call failed")
        return None


# ============================================================================
# Agent
# ============================================================================


class ThoughtfulAgent:
    """Customer support agent backed by TF-IDF similarity search over a
    knowledge base, with an optional OpenAI LLM fallback."""

    def __init__(self, knowledge_base: list[dict] | None = None) -> None:
        kb = knowledge_base if knowledge_base is not None else KNOWLEDGE_BASE
        self.questions: list[str] = [e["question"] for e in kb]
        self.answers: list[str] = [e["answer"] for e in kb]
        self.keywords: list[list[str]] = [e.get("keywords", []) for e in kb]

        self._vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            lowercase=True,
        )
        self._tfidf_matrix = self._vectorizer.fit_transform(self.questions)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize(text: str) -> str:
        """Lower-case, strip punctuation, collapse whitespace."""
        text = text.lower().strip()
        text = re.sub(r"[^\w\s]", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    def _tfidf_score(self, query: str) -> tuple[int, float]:
        """Return *(best_index, cosine_similarity)* for *query* against the KB."""
        vec = self._vectorizer.transform([query])
        scores = cosine_similarity(vec, self._tfidf_matrix).flatten()
        best_idx = int(np.argmax(scores))
        return best_idx, float(scores[best_idx])

    def _keyword_bonus(self, query: str, idx: int) -> float:
        """Fraction of the entry's keywords that appear in the query (0 -- 1)."""
        words = set(self._normalize(query).split())
        kws = set(self.keywords[idx])
        if not kws:
            return 0.0
        return len(words & kws) / len(kws)

    def _is_greeting(self, text: str) -> bool:
        """Only match greetings when the message is short, preventing compound
        inputs like ``'hi, what does EVA do?'`` from being swallowed."""
        norm = self._normalize(text)
        if len(norm.split()) > MAX_GREETING_WORDS:
            return False
        return norm in GREETINGS or any(norm.startswith(g + " ") for g in GREETINGS)

    def _is_farewell(self, text: str) -> bool:
        """Only match farewells when the message is short."""
        norm = self._normalize(text)
        if len(norm.split()) > MAX_GREETING_WORDS:
            return False
        return norm in FAREWELLS or any(norm.startswith(f) for f in FAREWELLS)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_response(self, user_message: str) -> str:
        """Return the best response for *user_message*.

        Resolution order:
        1. Empty-input guard
        2. Greeting / farewell (short messages only)
        3. TF-IDF similarity match against the knowledge base
        4. LLM fallback (if an OpenAI key is configured)
        5. Static fallback listing available topics
        """
        if not user_message or not user_message.strip():
            return EMPTY_INPUT_RESPONSE

        if self._is_greeting(user_message):
            return GREETING_RESPONSE

        if self._is_farewell(user_message):
            return FAREWELL_RESPONSE

        try:
            best_idx, tfidf = self._tfidf_score(user_message)
            bonus = self._keyword_bonus(user_message, best_idx)
            score = tfidf + bonus * KEYWORD_BONUS_WEIGHT

            logger.info(
                "query=%r  best_match=%r  tfidf=%.3f  kw_bonus=%.3f  combined=%.3f  threshold=%.2f",
                user_message,
                self.questions[best_idx],
                tfidf,
                bonus,
                score,
                SIMILARITY_THRESHOLD,
            )

            if score >= SIMILARITY_THRESHOLD:
                return self.answers[best_idx]
        except Exception:
            logger.exception("Error during similarity matching")

        llm_response = _llm_fallback(user_message)
        if llm_response:
            return llm_response

        return STATIC_FALLBACK_RESPONSE
