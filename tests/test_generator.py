"""Unit tests for Pydantic validation, source-quote verification, and GroqPolicyGenerator."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import groq
import httpx
import pytest

from src.chunker import Chunk
from src.generator import (
    UNSUPPORTED_REPLY,
    GroqPolicyGenerator,
    PolicyResponse,
    ServiceRateLimitError,
    verify_source_quote,
)
from src.retriever import RetrievedChunk


def _make_retrieved():
    return [
        RetrievedChunk(
            score=0.88,
            chunk=Chunk(
                chunk_id="ess_s2",
                policy_name="Drive-Safe Essential",
                policy_code="DS-ESS-2026",
                section="SECTION 2: DEDUCTIBLES & DISCOUNTS",
                page_number=1,
                raw_text=(
                    "| Deductible Type | Vehicle Category / Option | Deductible Amount | Premium Impact |\n"
                    "| --- | --- | --- | --- |\n"
                    "| Compulsory Deductible | Private cars with engine capacity above 1500cc | ₹2,000 per claim | Mandatory (No discount) |"
                ),
                text="...",
            ),
        )
    ]


def test_verify_source_quote_exact_and_table_match():
    retrieved = _make_retrieved()
    assert verify_source_quote(
        "Private cars with engine capacity above 1500cc | ₹2,000 per claim", retrieved
    )
    assert verify_source_quote(
        "Compulsory Deductible Private cars with engine capacity above 1500cc ₹2,000 per claim",
        retrieved,
    )
    # Multi-line cross-chunk quote must pass when each segment is present
    assert verify_source_quote(
        "Private cars with engine capacity above 1500cc | ₹2,000 per claim\n"
        "Compulsory Deductible | Private cars with engine capacity above 1500cc",
        retrieved,
    )
    # Fabricated quote must fail
    assert not verify_source_quote("₹5,000 compulsory deductible for SUVs", retrieved)
    assert not verify_source_quote("", retrieved)


def test_generator_rejects_hallucinated_quote(monkeypatch):
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=(
                        '{"reply": "Your deductible is ₹5,000.", '
                        '"source_quote": "Fabricated quote not in PDF", '
                        '"is_supported": true}'
                    )
                )
            )
        ]
    )
    monkeypatch.setattr("src.generator.Groq", lambda api_key: mock_client)

    gen = GroqPolicyGenerator(api_key="test-key")
    res = gen.generate_answer("What is my deductible?", _make_retrieved())
    assert res.is_supported is False
    assert res.source_quote == ""
    assert res.reply == UNSUPPORTED_REPLY


def test_generator_accepts_verified_supported_response(monkeypatch):
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=(
                        '{"reply": "Your compulsory deductible is ₹2,000 per claim.", '
                        '"source_quote": "Private cars with engine capacity above 1500cc | ₹2,000 per claim", '
                        '"is_supported": true}'
                    )
                )
            )
        ]
    )
    monkeypatch.setattr("src.generator.Groq", lambda api_key: mock_client)

    gen = GroqPolicyGenerator(api_key="test-key")
    res = gen.generate_answer("What is my deductible for 1600cc?", _make_retrieved())
    assert isinstance(res, PolicyResponse)
    assert res.is_supported is True
    assert "₹2,000" in res.reply


def test_generator_raises_clean_rate_limit_error(monkeypatch):
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp = httpx.Response(429, request=req)
    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = groq.RateLimitError(
        "Rate limit reached", response=resp, body=None
    )
    monkeypatch.setattr("src.generator.Groq", lambda api_key: mock_client)
    monkeypatch.setattr("src.generator.time.sleep", lambda _: None)

    gen = GroqPolicyGenerator(api_key="test-key")
    with pytest.raises(ServiceRateLimitError):
        gen.generate_answer("What is my deductible?", _make_retrieved())
