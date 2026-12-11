"""Step 2: Clean — strictly implements the 5 required cleaning operations:
1. Whitespace
2. Header & Footer
3. Page Number
4. Duplicate Text
5. Text Normalization
"""

from collections import Counter
from dataclasses import dataclass
import re
import unicodedata
from typing import Dict, List, Set

from src.step1_ocr import PageOCRResult


@dataclass
class CleanedPage:
    """Cleaned text for a single page while retaining page_number metadata."""

    page_number: int
    cleaned_text: str
    raw_chars: int
    cleaned_chars: int


@dataclass
class CleaningReport:
    """Summary statistics across the 5 cleaning operations."""

    pages: List[CleanedPage]
    headers_footers_removed: int
    page_numbers_removed: int
    duplicate_lines_removed: int
    whitespace_lines_collapsed: int
    normalized_pages: int


_PAGE_NUMBER_PATTERNS = [
    re.compile(r"^\s*page\s+\d+(?:\s+of\s+\d+)?\s*$", re.IGNORECASE),
    re.compile(r"^\s*[-–—]?\s*\d+\s*[-–—]?\s*$"),
    re.compile(r"\s*\bpage\s+\d+\s+of\s+\d+\b\s*", re.IGNORECASE),
]


def _normalize_text(text: str) -> str:
    """5. Text Normalization: NFKC, smart quotes/dashes, ligatures, hyphenated breaks."""
    text = unicodedata.normalize("NFKC", text)
    replacements = {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\u00a0": " ",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    # Rejoin hyphenated words split across OCR line breaks
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)
    return text


def _detect_repeated_headers_footers(pages: List[PageOCRResult]) -> Set[str]:
    """Identify lines that repeat near top/bottom across >=40% of pages."""
    if len(pages) < 2:
        return set()
    threshold = max(2, int(len(pages) * 0.4))
    boundary_counter: Counter[str] = Counter()

    for p in pages:
        lines = []
        for ln in _normalize_text(p.raw_text).splitlines():
            cleaned = _PAGE_NUMBER_PATTERNS[2].sub(" ", ln).strip()
            cleaned = re.sub(r"[ \t]+", " ", cleaned).strip()
            if cleaned:
                lines.append(cleaned)
        if not lines:
            continue
        candidates = set(lines[:2] + lines[-2:])
        for cand in candidates:
            if len(cand) >= 8:
                boundary_counter[cand.lower()] += 1

    return {line for line, count in boundary_counter.items() if count >= threshold}


def clean_pages(ocr_pages: List[PageOCRResult]) -> CleaningReport:
    """Run the 5 cleaning steps only, preserving page_number on every page."""
    repeated_hf = _detect_repeated_headers_footers(ocr_pages)
    seen_lines_global: Set[str] = set()

    headers_footers_removed = 0
    page_numbers_removed = 0
    duplicate_lines_removed = 0
    whitespace_lines_collapsed = 0
    normalized_pages = 0

    cleaned_pages: List[CleanedPage] = []

    for page in ocr_pages:
        raw_len = len(page.raw_text)

        # 5. Text Normalization (applied early so downstream checks see canonical characters)
        text = _normalize_text(page.raw_text)
        normalized_pages += 1

        kept_lines: List[str] = []
        for raw_line in text.splitlines():
            # 1. Whitespace (per-line trim, blank-line removal, & internal space collapse)
            collapsed_line = re.sub(r"[ \t]+", " ", raw_line).strip()
            if not collapsed_line or collapsed_line != raw_line:
                whitespace_lines_collapsed += 1
            if not collapsed_line:
                continue

            # 3. Page Number removal (from body text; page_number stays in metadata)
            is_page_num = False
            for pat in _PAGE_NUMBER_PATTERNS[:2]:
                if pat.match(collapsed_line):
                    is_page_num = True
                    break
            if is_page_num:
                page_numbers_removed += 1
                continue
            cleaned_line = _PAGE_NUMBER_PATTERNS[2].sub(" ", collapsed_line).strip()
            if cleaned_line != collapsed_line:
                page_numbers_removed += 1
            if not cleaned_line:
                continue

            # 2. Header & Footer removal
            if cleaned_line.lower() in repeated_hf:
                headers_footers_removed += 1
                continue

            # 4. Duplicate Text removal (repeated notices/lines >= 25 chars across pages or within page)
            dedup_key = cleaned_line.lower()
            if len(dedup_key) >= 25 and dedup_key in seen_lines_global:
                duplicate_lines_removed += 1
                continue
            if len(dedup_key) >= 25:
                seen_lines_global.add(dedup_key)

            kept_lines.append(cleaned_line)

        # 1. Whitespace (re-join lines cleanly)
        final_text = re.sub(r"\n{3,}", "\n\n", "\n".join(kept_lines)).strip()
        cleaned_pages.append(
            CleanedPage(
                page_number=page.page_number,
                cleaned_text=final_text,
                raw_chars=raw_len,
                cleaned_chars=len(final_text),
            )
        )

    return CleaningReport(
        pages=cleaned_pages,
        headers_footers_removed=headers_footers_removed,
        page_numbers_removed=page_numbers_removed,
        duplicate_lines_removed=duplicate_lines_removed,
        whitespace_lines_collapsed=whitespace_lines_collapsed,
        normalized_pages=normalized_pages,
    )
