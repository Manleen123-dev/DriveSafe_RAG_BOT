"""Unit tests for PDF ingestion and chunking modules."""

from pathlib import Path

import pytest

from src.chunker import chunk_fixed_size, chunk_structure_aware
from src.ingest import PageDocument, _format_table_as_markdown, load_all_policies


def test_format_table_as_markdown():
    rows = [
        ["Deductible Type", "Vehicle Category / Option", "Deductible\nAmount", "Premium Impact"],
        ["Compulsory\nDeductible", "Private cars with engine\ncapacity above 1500cc", "₹2,000 per claim", "Mandatory (No discount)"],
    ]
    md = _format_table_as_markdown(rows)
    assert "| Deductible Type | Vehicle Category / Option | Deductible Amount | Premium Impact |" in md
    assert "| Compulsory Deductible | Private cars with engine capacity above 1500cc | ₹2,000 per claim | Mandatory (No discount) |" in md


def test_structure_aware_chunking_preserves_table_and_metadata():
    sample_page = PageDocument(
        policy_name="Drive-Safe Essential",
        policy_code="DS-ESS-2026",
        page_number=1,
        source_file="Drive-Safe-Essential.pdf",
        text=(
            "SECTION 1: SCOPE OF COVERAGE\n"
            "• Third-Party Liability Cover: Up to ₹7,50,000.\n"
            "• Limited Own-Damage Perils: Fire, explosion, theft.\n\n"
            "SECTION 2: DEDUCTIBLES & DISCOUNTS\n"
            "| Deductible Type | Vehicle Category / Option | Deductible Amount | Premium Impact |\n"
            "| --- | --- | --- | --- |\n"
            "| Compulsory Deductible | Private cars with engine capacity above 1500cc | ₹2,000 per claim | Mandatory (No discount) |"
        ),
    )
    chunks = chunk_structure_aware([sample_page])
    assert len(chunks) == 2
    assert chunks[0].section == "SECTION 1: SCOPE OF COVERAGE"
    assert chunks[1].section == "SECTION 2: DEDUCTIBLES & DISCOUNTS"
    assert "₹2,000 per claim" in chunks[1].raw_text
    assert chunks[1].policy_name == "Drive-Safe Essential"
    assert chunks[1].page_number == 1


def test_fixed_size_chunking_baseline():
    sample_page = PageDocument(
        policy_name="Drive-Safe Comprehensive",
        policy_code="DS-CMP-2026",
        page_number=2,
        source_file="Drive-Safe-Comprehensive.pdf",
        text="A" * 1100,
    )
    chunks = chunk_fixed_size([sample_page], chunk_size=500, overlap=100)
    assert len(chunks) == 3
    assert chunks[0].policy_name == "Drive-Safe Comprehensive"
    assert chunks[0].page_number == 2


def test_load_real_pdfs_if_present():
    data_dir = Path("data")
    if not data_dir.exists() or not list(data_dir.glob("*.pdf")):
        pytest.skip("Policy PDFs not yet placed in data/ directory")
    pages = load_all_policies(data_dir)
    assert len(pages) == 4
    chunks = chunk_structure_aware(pages)
    assert len(chunks) >= 8
    # Ensure no stray bullet-only chunks or near-duplicate chunks
    seen = set()
    for c in chunks:
        alnum_len = sum(ch.isalnum() for ch in c.raw_text)
        assert alnum_len >= 30, f"Chunk too short / noisy: {c.chunk_id} -> {c.raw_text!r}"
        key = (c.policy_code, c.section, c.raw_text[:100])
        assert key not in seen, f"Duplicate chunk detected: {c.chunk_id}"
        seen.add(key)
