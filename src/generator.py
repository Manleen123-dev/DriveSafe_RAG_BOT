"""Grounded LLM generation, Pydantic validation, and source-quote verification."""

from __future__ import annotations

import os
import re
import time
from typing import List, Optional

import groq
from groq import Groq
from pydantic import BaseModel, Field, ValidationError

from src.retriever import RetrievedChunk

UNSUPPORTED_REPLY = "The supplied policy documents do not provide information about this."
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"


class ServiceRateLimitError(RuntimeError):
    """Raised when the Groq API rate limit or daily quota is temporarily exhausted."""


class PolicyResponse(BaseModel):
    """Structured output schema enforced for every chatbot response."""

    reply: str = Field(..., min_length=1, description="Customer-friendly answer")
    source_quote: str = Field(
        default="", description="Exact verbatim extract from the policy document"
    )
    is_supported: bool = Field(
        ..., description="Whether the answer is supported by the retrieved policy text"
    )


def _normalize_for_match(text: str, strip_pipes: bool = False) -> str:
    """Normalize whitespace, unicode punctuation, and optional Markdown pipes."""
    cleaned = (
        text.replace("\u00a0", " ")
        .replace("\u202f", " ")
        .replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2013", "-")
        .replace("\u2014", "-")
    )
    if strip_pipes:
        cleaned = re.sub(r"[|`•◦]+", " ", cleaned)
        cleaned = re.sub(r"\s*-{2,}\s*", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip().lower()


def verify_source_quote(
    source_quote: str, retrieved_chunks: List[RetrievedChunk]
) -> bool:
    """Verify that source_quote (single or multi-snippet) exists verbatim in retrieved chunks."""
    quote = source_quote.strip()
    if not quote or len(quote) < 8:
        return False

    # Support multi-line or '...' separated verbatim snippets across policies/sections
    segments = [
        seg.strip()
        for seg in re.split(r"\n+|\s*\.\.\.\s*", quote)
        if len(seg.strip()) >= 8
    ]
    if not segments:
        segments = [quote]

    for seg in segments:
        norm_seg = _normalize_for_match(seg, strip_pipes=False)
        norm_seg_no_pipes = _normalize_for_match(seg, strip_pipes=True)
        matched = False
        for item in retrieved_chunks:
            raw = item.chunk.raw_text
            if norm_seg in _normalize_for_match(raw, strip_pipes=False):
                matched = True
                break
            if norm_seg_no_pipes and norm_seg_no_pipes in _normalize_for_match(
                raw, strip_pipes=True
            ):
                matched = True
                break
        if not matched:
            return False
    return True


class GroqPolicyGenerator:
    """Groq-backed query rewriter and strictly grounded policy answer generator."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = DEFAULT_GROQ_MODEL,
    ) -> None:
        resolved_key = api_key or os.getenv("GROQ_API_KEY")
        if not resolved_key:
            raise ValueError(
                "GROQ_API_KEY is not set. Add it to your .env file or environment."
            )
        self.client = Groq(api_key=resolved_key)
        self.model = model

    def _create_completion(self, **kwargs):
        """Call Groq chat completions with a single brief retry on transient rate limits."""
        for attempt in range(2):
            try:
                return self.client.chat.completions.create(**kwargs)
            except groq.RateLimitError as exc:
                if attempt == 1:
                    raise ServiceRateLimitError(
                        "The AI service has temporarily reached its request limit."
                    ) from exc
                time.sleep(2)

    def rewrite_query(self, user_query: str, history_text: str) -> str:
        """Rewrite a follow-up question into a standalone policy search query."""
        if not history_text.strip():
            return user_query.strip()

        prompt = (
            "Given the conversation history and the latest user question, rewrite the "
            "latest question into a concise, standalone search query for retrieving motor "
            "insurance policy sections. Always resolve implicit references (such as 'in total', "
            "'that', 'what about', or omitted subjects) by pulling in the relevant car cc, "
            "deductible types, and amounts from the conversation history.\n"
            "Example:\n"
            "History: User has 2200cc car and asked about ₹2,500 voluntary deductible.\n"
            "Latest: 'So, how much would I have to pay per claim in total?'\n"
            "Rewritten: 'What is the total deductible per claim for a 2200cc car with compulsory deductible and ₹2,500 voluntary deductible?'\n\n"
            "Only include a policy name (Drive-Safe Essential or Drive-Safe Comprehensive) if "
            "the user or recent turn specifically referred to that policy; otherwise omit policy names. "
            "Return ONLY the rewritten query."
        )
        completion = self._create_completion(
            model=self.model,
            temperature=0.0,
            max_tokens=300,
            messages=[
                {"role": "system", "content": prompt},
                {
                    "role": "user",
                    "content": f"Conversation History:\n{history_text}\n\nLatest Question: {user_query}",
                },
            ],
        )
        rewritten = (completion.choices[0].message.content or "").strip()
        return rewritten or user_query.strip()

    def generate_answer(
        self,
        user_query: str,
        retrieved_chunks: List[RetrievedChunk],
        history_text: str = "",
    ) -> PolicyResponse:
        """Generate a grounded PolicyResponse JSON and verify its source_quote."""
        if not retrieved_chunks:
            return PolicyResponse(
                reply=UNSUPPORTED_REPLY, source_quote="", is_supported=False
            )

        context_blocks = []
        for idx, item in enumerate(retrieved_chunks, start=1):
            c = item.chunk
            context_blocks.append(
                f"--- Extract {idx} (Policy: {c.policy_name} | Page {c.page_number} | {c.section}) ---\n"
                f"{c.raw_text}"
            )
        context_str = "\n\n".join(context_blocks)

        system_prompt = (
            "You are a helpful, accurate customer support assistant for Drive-Safe General Insurance Ltd.\n"
            "Answer the user's question STRICTLY using ONLY the provided Policy Extracts.\n\n"
            "Rules:\n"
            "1. Never invent, guess, or assume coverage conditions, prices, deductibles, or limits. "
            "(Simple arithmetic over explicitly retrieved figures, such as summing compulsory and voluntary deductibles, is allowed when both figures appear in the extracts.)\n"
            "2. Always clearly distinguish between Drive-Safe Essential and Drive-Safe Comprehensive.\n"
            "3. If the answer is NOT present in the Policy Extracts, respond with:\n"
            f'   {{"reply": "{UNSUPPORTED_REPLY}", "source_quote": "", "is_supported": false}}\n'
            "4. If the customer asks multiple questions in one message, answer each question clearly "
            "in 'reply' (stating if any individual sub-question is not covered in the extracts), "
            "set 'is_supported' to true if at least one sub-question is supported, and include "
            "verbatim quotes for the supported parts separated by newlines in 'source_quote'.\n"
            "5. If the answer IS supported, set is_supported to true, write a clear customer-friendly reply, "
            "and copy an EXACT verbatim substring from one of the Policy Extracts into source_quote "
            "(if quoting from a Markdown table, copy the exact table row text including | pipes, without reformatting).\n"
            "6. Output ONLY valid JSON with keys: reply (string), source_quote (string), is_supported (boolean)."
        )

        user_prompt_parts = []
        if history_text.strip():
            user_prompt_parts.append(f"Conversation History:\n{history_text}")
        user_prompt_parts.append(f"Policy Extracts:\n{context_str}")
        user_prompt_parts.append(f"Customer Question: {user_query}")

        completion = self._create_completion(
            model=self.model,
            temperature=0.0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "\n\n".join(user_prompt_parts)},
            ],
        )
        raw_json = (completion.choices[0].message.content or "").strip()

        try:
            parsed = PolicyResponse.model_validate_json(raw_json)
        except ValidationError:
            return PolicyResponse(
                reply=UNSUPPORTED_REPLY, source_quote="", is_supported=False
            )

        if not parsed.is_supported:
            return PolicyResponse(
                reply=parsed.reply or UNSUPPORTED_REPLY,
                source_quote="",
                is_supported=False,
            )

        # Programmatic hallucination guard: verify the quote actually exists in retrieved text
        if not verify_source_quote(parsed.source_quote, retrieved_chunks):
            return PolicyResponse(
                reply=UNSUPPORTED_REPLY,
                source_quote="",
                is_supported=False,
            )

        return parsed
