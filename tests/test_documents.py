import shutil

import pytest
from docx import Document
from PIL import Image, ImageDraw, ImageFont

from documents import UnreadableFile, read_file

needs_ocr = pytest.mark.skipif(shutil.which("tesseract") is None, reason="Tesseract is not installed")


def page(text):
    image = Image.new("RGB", (900, 200), "white")
    ImageDraw.Draw(image).text((40, 60), text, fill="black", font=ImageFont.load_default(56))
    return image


def test_word_text_and_tables(tmp_path):
    file = Document()
    file.add_paragraph("Leave policy")
    table = file.add_table(1, 2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Sick days", "12"
    file.save(tmp_path / "a.docx")
    assert read_file(tmp_path / "a.docx") == "Leave policy\nSick days | 12"


@needs_ocr
def test_photo_is_read_with_ocr(tmp_path):
    page("INVOICE 4821").save(tmp_path / "scan.png")
    assert "4821" in read_file(tmp_path / "scan.png")


@needs_ocr
def test_scanned_pdf_is_read_with_ocr(tmp_path):
    page("INVOICE 4821").save(tmp_path / "scan.pdf")
    assert "4821" in read_file(tmp_path / "scan.pdf")


def test_picture_without_tesseract_explains_what_to_do(tmp_path, monkeypatch):
    monkeypatch.setattr("pytesseract.pytesseract.tesseract_cmd", "no-such-program")
    page("x").save(tmp_path / "a.png")
    with pytest.raises(UnreadableFile, match="Tesseract"):
        read_file(tmp_path / "a.png")


BAD_FILES = [("a.pdf", b"junk"), ("a.docx", b"junk"), ("a.png", b"junk"), ("a.txt", b"  "), ("a.exe", b"MZ")]


@pytest.mark.parametrize(("name", "data"), BAD_FILES)
def test_unreadable_files(tmp_path, name, data):
    (tmp_path / name).write_bytes(data)
    with pytest.raises(UnreadableFile):
        read_file(tmp_path / name)
