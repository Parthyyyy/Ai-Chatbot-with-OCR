"""Turns an uploaded file into text. Scans and photos are read with OCR."""

from __future__ import annotations

from pathlib import Path

import pytesseract
from docx import Document as WordFile
from PIL import Image, UnidentifiedImageError
from pypdf import PdfReader

IMAGES = {".jpg", ".jpeg", ".png"}
SUPPORTED = {".pdf", ".docx", ".txt", *IMAGES}
MAX_SCANNED_PAGES = 30
Image.MAX_IMAGE_PIXELS = 50_000_000


class UnreadableFile(ValueError):
    """The message is shown to the user."""


def read_image(image: Image.Image) -> str:
    try:
        return pytesseract.image_to_string(image.convert("RGB"))
    except pytesseract.TesseractNotFoundError as error:
        raise UnreadableFile("Reading pictures needs Tesseract OCR, which isn't installed. See the README.") from error


def read_pdf(path: Path) -> str:
    parts, scanned = [], 0
    for page in PdfReader(path).pages:
        text = page.extract_text() or ""
        if not text.strip() and scanned < MAX_SCANNED_PAGES:  # a scanned page is a picture of text
            scanned += 1
            text = "\n".join(read_image(picture.image) for picture in page.images if picture.image)
        parts.append(text)
    return "\n\n".join(parts)


def read_word(path: Path) -> str:
    file = WordFile(str(path))
    rows = [" | ".join(cell.text for cell in row.cells) for table in file.tables for row in table.rows]
    return "\n".join([*(p.text for p in file.paragraphs), *rows])


def read_file(path: Path) -> str:
    kind = path.suffix.lower()
    try:
        if kind == ".pdf":
            text = read_pdf(path)
        elif kind == ".docx":
            text = read_word(path)
        elif kind in IMAGES:
            with Image.open(path) as image:
                text = read_image(image)
        elif kind == ".txt":
            text = path.read_text(encoding="utf-8", errors="replace")
        else:
            raise UnreadableFile("This type of file isn't supported.")
    except UnreadableFile:
        raise
    except UnidentifiedImageError as error:
        raise UnreadableFile("This picture can't be opened.") from error
    except Exception as error:  # the readers raise many kinds of errors on damaged files
        raise UnreadableFile("This file is damaged or protected.") from error
    if not text.strip():
        raise UnreadableFile("No text was found in this file.")
    return text
