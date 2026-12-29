"""Chunking strategies for Drive-Safe policy documents."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List

from src.ingest import PageDocument

SECTION_PATTERN = re.compile(r"(?=^SECTION\s+\d+:)", re.MULTILINE)


@dataclass
class Chunk:
    """Represents a single text chunk with retrieval metadata."""

    chunk_id: str
    policy_name: str
    policy_code: str
    section: str
    page_number: int
    raw_text: str
    text: str  # Includes context header for embedding and LLM grounding


def _split_long_section(
    body: str, max_chars: int = 650, overlap_bullets: int = 1
) -> List[str]:
    """Split a long section at bullet/paragraph boundaries with optional bullet overlap."""
    if len(body) <= max_chars:
        return [body.strip()]

    # Split into paragraphs or bullet blocks
    blocks = [b.strip() for b in re.split(r"\n(?=[•◦])|\n{2,}", body) if b.strip()]
    if len(blocks) <= 1:
        return [body.strip()]

    sub_chunks: List[str] = []
    current: List[str] = []
    current_len = 0
    has_new_content = False

    for block in blocks:
        block_len = len(block)
        if current and (current_len + block_len + 1) > max_chars and has_new_content:
            sub_chunks.append("\n".join(current))
            # Keep overlap_bullets from the end of the previous sub-chunk
            overlap = current[-overlap_bullets:] if overlap_bullets > 0 else []
            current = list(overlap)
            current_len = sum(len(b) + 1 for b in current)
            has_new_content = False

        current.append(block)
        current_len += block_len + 1
        has_new_content = True

    if current and has_new_content:
        sub_chunks.append("\n".join(current))

    return [c for c in sub_chunks if len(re.sub(r"[^A-Za-z0-9]", "", c)) >= 30]


def chunk_structure_aware(
    pages: List[PageDocument],
    max_chars: int = 650,
    overlap_bullets: int = 1,
) -> List[Chunk]:
    """Split policy pages by SECTION headings while keeping tables/short sections atomic."""
    chunks: List[Chunk] = []

    # Group pages by policy_code while preserving page boundaries
    by_policy: Dict[str, List[PageDocument]] = {}
    for page in pages:
        by_policy.setdefault(page.policy_code, []).append(page)

    for policy_code, policy_pages in by_policy.items():
        policy_pages.sort(key=lambda p: p.page_number)
        policy_name = policy_pages[0].policy_name

        for page in policy_pages:
            sections = [s.strip() for s in SECTION_PATTERN.split(page.text) if s.strip()]
            for sec_idx, sec_text in enumerate(sections):
                lines = sec_text.splitlines()
                first_line = lines[0].strip() if lines else "GENERAL"
                if first_line.upper().startswith("SECTION"):
                    section_title = first_line
                else:
                    section_title = "HEADER / OVERVIEW"

                # Keep tables atomic even if slightly above max_chars
                has_table = "| --- |" in sec_text
                if has_table or len(sec_text) <= max_chars:
                    parts = [sec_text]
                else:
                    parts = _split_long_section(
                        sec_text, max_chars=max_chars, overlap_bullets=overlap_bullets
                    )

                for part_idx, part in enumerate(parts):
                    chunk_id = f"{policy_code}_p{page.page_number}_s{sec_idx}_{part_idx}"
                    header = f"[Policy: {policy_name} | Page {page.page_number} | {section_title}]"
                    chunks.append(
                        Chunk(
                            chunk_id=chunk_id,
                            policy_name=policy_name,
                            policy_code=policy_code,
                            section=section_title,
                            page_number=page.page_number,
                            raw_text=part,
                            text=f"{header}\n{part}",
                        )
                    )

    return chunks


def chunk_fixed_size(
    pages: List[PageDocument],
    chunk_size: int = 500,
    overlap: int = 100,
) -> List[Chunk]:
    """Fixed-size character chunking baseline for evaluation comparison."""
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks: List[Chunk] = []
    step = chunk_size - overlap

    for page in pages:
        text = page.text.strip()
        start = 0
        idx = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            part = text[start:end].strip()
            if part:
                chunk_id = f"{page.policy_code}_p{page.page_number}_fixed_{idx}"
                header = f"[Policy: {page.policy_name} | Page {page.page_number}]"
                chunks.append(
                    Chunk(
                        chunk_id=chunk_id,
                        policy_name=page.policy_name,
                        policy_code=page.policy_code,
                        section=f"Fixed Chunk {idx}",
                        page_number=page.page_number,
                        raw_text=part,
                        text=f"{header}\n{part}",
                    )
                )
            if end == len(text):
                break
            start += step
            idx += 1

    return chunks
