"""PDF ingestion module using pdfplumber for Drive-Safe policy documents."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import pdfplumber


@dataclass
class PageDocument:
    """Represents extracted text and metadata for a single PDF page."""

    policy_name: str
    policy_code: str
    page_number: int
    text: str
    source_file: str


def _clean_cell(cell: str | None) -> str:
    """Normalize whitespace inside a table cell."""
    if not cell:
        return ""
    return re.sub(r"\s+", " ", cell).strip()


def _format_table_as_markdown(rows: List[List[str | None]]) -> str:
    """Convert extracted pdfplumber table rows into a clean Markdown table."""
    cleaned_rows = [[_clean_cell(cell) for cell in row] for row in rows]
    cleaned_rows = [row for row in cleaned_rows if any(cell for cell in row)]
    if not cleaned_rows:
        return ""

    header = cleaned_rows[0]
    separator = ["---"] * len(header)
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(separator) + " |",
    ]
    for row in cleaned_rows[1:]:
        padded = row + [""] * (len(header) - len(row))
        lines.append("| " + " | ".join(padded[: len(header)]) + " |")
    return "\n".join(lines)


def _obj_in_any_bbox(
    obj: dict, bboxes: List[Tuple[float, float, float, float]], margin: float = 2.0
) -> bool:
    """Return True if a pdfplumber page object's center falls inside any table bbox."""
    x0 = obj.get("x0", 0.0)
    x1 = obj.get("x1", 0.0)
    top = obj.get("top", 0.0)
    bottom = obj.get("bottom", 0.0)
    cx = (x0 + x1) / 2.0
    cy = (top + bottom) / 2.0
    for bx0, btop, bx1, bbottom in bboxes:
        if (bx0 - margin) <= cx <= (bx1 + margin) and (btop - margin) <= cy <= (
            bbottom + margin
        ):
            return True
    return False


def _infer_policy_metadata(first_page_text: str, filename: str) -> Tuple[str, str]:
    """Infer policy_name and policy_code from title/code/filename (avoiding body-text false matches)."""
    code_match = re.search(r"Policy Code:\s*([A-Z0-9-]+)", first_page_text, re.IGNORECASE)
    policy_code = code_match.group(1).strip() if code_match else Path(filename).stem

    # Inspect only the document header/title area and filename so cross-references in body text don't mislabel
    title_area = first_page_text[:200].upper()
    fname_lower = filename.lower()

    if "CMP" in policy_code.upper() or "DRIVE-SAFE COMPREHENSIVE" in title_area or "comprehensive" in fname_lower:
        policy_name = "Drive-Safe Comprehensive"
    elif "ESS" in policy_code.upper() or "DRIVE-SAFE ESSENTIAL" in title_area or "essential" in fname_lower:
        policy_name = "Drive-Safe Essential"
    else:
        policy_name = Path(filename).stem

    return policy_name, policy_code


def _extract_page_with_tables(page: pdfplumber.page.Page) -> str:
    """Extract body text and tables in top-to-bottom reading order without duplication."""
    found_tables = page.find_tables()
    table_bboxes = [t.bbox for t in found_tables]

    # Collect (top_y, text_block) items for ordered assembly
    elements: List[Tuple[float, str]] = []

    for table in found_tables:
        md_table = _format_table_as_markdown(table.extract())
        if md_table:
            elements.append((table.bbox[1], md_table))

    if table_bboxes:
        non_table_page = page.filter(lambda obj: not _obj_in_any_bbox(obj, table_bboxes))
    else:
        non_table_page = page

    words = non_table_page.extract_words(keep_blank_chars=False, use_text_flow=True)
    if words:
        # Group words into visual lines by vertical 'top' coordinate (tolerance 3pt)
        lines: List[Tuple[float, List[dict]]] = []
        for word in words:
            if not lines or abs(word["top"] - lines[-1][0]) > 3.5:
                lines.append((word["top"], [word]))
            else:
                lines[-1][1].append(word)

        # Group consecutive lines into blocks separated by table y-positions
        table_tops = sorted(t.bbox[1] for t in found_tables)
        current_block_lines: List[str] = []
        current_block_top: float | None = None
        next_table_idx = 0

        for line_top, line_words in lines:
            line_words_sorted = sorted(line_words, key=lambda w: w["x0"])
            line_text = " ".join(w["text"] for w in line_words_sorted)

            # Flush block if we crossed a table's vertical position
            while next_table_idx < len(table_tops) and line_top > table_tops[next_table_idx]:
                if current_block_lines and current_block_top is not None:
                    elements.append((current_block_top, "\n".join(current_block_lines)))
                    current_block_lines = []
                    current_block_top = None
                next_table_idx += 1

            if current_block_top is None:
                current_block_top = line_top
            current_block_lines.append(line_text)

        if current_block_lines and current_block_top is not None:
            elements.append((current_block_top, "\n".join(current_block_lines)))

    elements.sort(key=lambda item: item[0])
    combined = "\n\n".join(block for _, block in elements)
    # Remove lines that are solely stray bullet glyphs extracted out-of-order
    combined = re.sub(r"(?m)^\s*[•◦]+\s*$\n?", "", combined)
    # Clean stray footer line if present
    combined = re.sub(
        r"Drive-Safe General Insurance Ltd\.\s*\|\s*Sample Policy Document[^\n]*",
        "",
        combined,
    )
    return re.sub(r"\n{3,}", "\n\n", combined).strip()


def extract_policy_pdf(pdf_path: str | Path) -> List[PageDocument]:
    """Extract all pages from a single policy PDF with metadata."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    pages: List[PageDocument] = []
    with pdfplumber.open(path) as pdf:
        if not pdf.pages:
            return pages
        first_text = _extract_page_with_tables(pdf.pages[0])
        policy_name, policy_code = _infer_policy_metadata(first_text, path.name)

        for idx, page in enumerate(pdf.pages, start=1):
            text = first_text if idx == 1 else _extract_page_with_tables(page)
            pages.append(
                PageDocument(
                    policy_name=policy_name,
                    policy_code=policy_code,
                    page_number=idx,
                    text=text,
                    source_file=path.name,
                )
            )
    return pages


def load_all_policies(data_dir: str | Path = "data") -> List[PageDocument]:
    """Load and extract all PDF files from the given data directory."""
    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"Data directory not found: {data_path}")

    pdf_files = sorted(data_path.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {data_path}")

    all_pages: List[PageDocument] = []
    for pdf_file in pdf_files:
        all_pages.extend(extract_policy_pdf(pdf_file))
    return all_pages
