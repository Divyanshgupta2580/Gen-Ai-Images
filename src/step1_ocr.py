"""Step 1: Load & Extract — Image -> text (OCR) keeping the page number."""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple
import io

import pymupdf
from PIL import Image
import pytesseract


@dataclass
class PageOCRResult:
    """Raw OCR output for a single PDF page."""

    page_number: int
    raw_text: str
    image_size: Tuple[int, int]
    embedded_text_chars: int


def extract_text_from_pdf_images(pdf_path: Path, dpi: int = 200) -> List[PageOCRResult]:
    """Render every PDF page as an image and extract text using Tesseract OCR."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found at {pdf_path}")

    results: List[PageOCRResult] = []
    doc = pymupdf.open(pdf_path)
    zoom = dpi / 72.0
    matrix = pymupdf.Matrix(zoom, zoom)

    try:
        for idx, page in enumerate(doc, start=1):
            embedded_chars = len(page.get_text("text").strip())
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
            ocr_text = pytesseract.image_to_string(img, lang="eng")
            results.append(
                PageOCRResult(
                    page_number=idx,
                    raw_text=ocr_text,
                    image_size=img.size,
                    embedded_text_chars=embedded_chars,
                )
            )
    finally:
        doc.close()

    return results
