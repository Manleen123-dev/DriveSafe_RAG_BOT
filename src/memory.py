"""Conversational memory (sliding window) and follow-up query rewriting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional


@dataclass
class ChatTurn:
    """Single message turn in the conversation."""

    role: str  # "user" or "assistant"
    content: str


class ConversationMemory:
    """Maintains a bounded sliding window of recent conversation turns."""

    def __init__(self, max_messages: int = 6) -> None:
        if max_messages < 2:
            raise ValueError("max_messages must be at least 2")
        self.max_messages = max_messages
        self._history: List[ChatTurn] = []

    def add_user_message(self, content: str) -> None:
        self._history.append(ChatTurn(role="user", content=content.strip()))
        self._trim()

    def add_assistant_message(self, content: str) -> None:
        self._history.append(ChatTurn(role="assistant", content=content.strip()))
        self._trim()

    def _trim(self) -> None:
        if len(self._history) > self.max_messages:
            self._history = self._history[-self.max_messages :]

    def get_history(self) -> List[ChatTurn]:
        return list(self._history)

    def format_history(self) -> str:
        """Render recent turns as plain text for prompt injection."""
        if not self._history:
            return ""
        return "\n".join(f"{t.role.capitalize()}: {t.content}" for t in self._history)

    def clear(self) -> None:
        self._history.clear()


def rewrite_query(
    user_query: str,
    memory: ConversationMemory,
    llm_rewriter: Optional[Callable[[str, str], str]] = None,
) -> str:
    """Convert an ambiguous follow-up question into a standalone retrieval query.

    If no conversation history exists, returns the original query unchanged.
    If an llm_rewriter callback is provided, delegates rewriting to it; otherwise
    falls back to appending the most recent user turn for context.
    """
    history_text = memory.format_history()
    if not history_text:
        return user_query.strip()

    if llm_rewriter is not None:
        rewritten = llm_rewriter(user_query, history_text).strip()
        return rewritten if rewritten else user_query.strip()

    # Lightweight deterministic fallback when no LLM rewriter is supplied
    last_user_turns = [t.content for t in memory.get_history() if t.role == "user"]
    if last_user_turns:
        return f"{last_user_turns[-1]} {user_query.strip()}"
    return user_query.strip()
