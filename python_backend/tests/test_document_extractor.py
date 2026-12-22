"""Focused unit tests for app.document_extractor."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.document_extractor import (  # noqa: E402
    DocumentExtractionError,
    UnsupportedFileTypeError,
    extract_text,
)

HAS_PYPDF = importlib.util.find_spec("pypdf") is not None
HAS_DOCX = importlib.util.find_spec("docx") is not None


def _escape_pdf_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _build_minimal_pdf(text: str | None) -> bytes:
    """Build a valid single-page PDF 1.4 document with optional text."""
    if text:
        escaped = _escape_pdf_text(text)
        stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
    else:
        stream = b""

    objects: list[bytes] = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n"
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\n"
            b"endobj\n"
        ),
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        (
            f"5 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("ascii")
            + stream
            + b"\nendstream\nendobj\n"
        ),
    ]

    output = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(len(output))
        output.extend(obj)

    xref_offset = len(output)
    output.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    output.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode("ascii"))

    output.extend(
        (
            f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(output)


class TestDocumentExtractor(unittest.TestCase):
    def setUp(self) -> None:
        self._temp_dir = tempfile.TemporaryDirectory()
        self.temp_path = Path(self._temp_dir.name)

    def tearDown(self) -> None:
        self._temp_dir.cleanup()

    def test_txt_extraction_utf8_and_bom(self) -> None:
        sample = self.temp_path / "sample.txt"
        content = "Hello DupDetect AI!\nResume with Unicode: café — naïve."
        sample.write_text(content, encoding="utf-8")
        self.assertEqual(extract_text(str(sample)), content)

        bom_file = self.temp_path / "bom.TXT"
        bom_file.write_text("UTF-8 BOM text", encoding="utf-8-sig")
        self.assertEqual(extract_text(str(bom_file)), "UTF-8 BOM text")

    def test_txt_invalid_utf8_raises(self) -> None:
        bad_txt = self.temp_path / "invalid_utf8.txt"
        bad_txt.write_bytes(b"\xff\xfe\x80\x81")
        with self.assertRaises(DocumentExtractionError):
            extract_text(str(bad_txt))

    def test_empty_txt_returns_empty_string(self) -> None:
        empty_txt = self.temp_path / "empty.txt"
        empty_txt.write_text("", encoding="utf-8")
        self.assertEqual(extract_text(str(empty_txt)), "")

    @unittest.skipUnless(HAS_PYPDF, "pypdf is not installed in the current environment")
    def test_pdf_extraction(self) -> None:
        pdf_file = self.temp_path / "sample.pdf"
        pdf_file.write_bytes(_build_minimal_pdf("Hello DupDetect PDF"))
        extracted = extract_text(str(pdf_file))
        self.assertIn("Hello DupDetect PDF", extracted)

    @unittest.skipUnless(HAS_PYPDF, "pypdf is not installed in the current environment")
    def test_empty_pdf_returns_empty_string(self) -> None:
        empty_pdf = self.temp_path / "empty.pdf"
        empty_pdf.write_bytes(_build_minimal_pdf(None))
        self.assertEqual(extract_text(str(empty_pdf)), "")

    @unittest.skipUnless(HAS_DOCX, "python-docx is not installed in the current environment")
    def test_docx_extraction_paragraphs_and_tables(self) -> None:
        from docx import Document

        docx_file = self.temp_path / "sample.docx"
        document = Document()
        document.add_paragraph("First paragraph text.")
        document.add_paragraph("Second paragraph text.")
        table = document.add_table(rows=2, cols=2)
        table.cell(0, 0).text = "Header A"
        table.cell(0, 1).text = "Header B"
        table.cell(1, 0).text = "Value 1"
        table.cell(1, 1).text = "Value 2"
        document.save(str(docx_file))

        extracted = extract_text(str(docx_file))
        self.assertIn("First paragraph text.", extracted)
        self.assertIn("Second paragraph text.", extracted)
        self.assertIn("Header A | Header B", extracted)
        self.assertIn("Value 1 | Value 2", extracted)

    @unittest.skipUnless(HAS_DOCX, "python-docx is not installed in the current environment")
    def test_empty_docx_returns_empty_string(self) -> None:
        from docx import Document

        empty_docx = self.temp_path / "empty.docx"
        Document().save(str(empty_docx))
        self.assertEqual(extract_text(str(empty_docx)), "")

    def test_unsupported_extension_raises(self) -> None:
        csv_file = self.temp_path / "data.csv"
        csv_file.write_text("a,b\n1,2\n", encoding="utf-8")
        with self.assertRaises(UnsupportedFileTypeError):
            extract_text(str(csv_file))

        with self.assertRaises(UnsupportedFileTypeError):
            extract_text(str(self.temp_path / "no_extension"))

    def test_missing_file_raises(self) -> None:
        for ext in (".txt", ".pdf", ".docx"):
            missing = self.temp_path / f"missing{ext}"
            with self.assertRaises(FileNotFoundError):
                extract_text(str(missing))

    def test_directory_path_raises(self) -> None:
        fake_dir = self.temp_path / "folder.txt"
        fake_dir.mkdir()
        with self.assertRaises(DocumentExtractionError):
            extract_text(str(fake_dir))

    def test_empty_file_path_raises(self) -> None:
        with self.assertRaises(ValueError):
            extract_text("   ")


if __name__ == "__main__":
    unittest.main()
