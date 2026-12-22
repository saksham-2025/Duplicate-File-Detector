"""Standalone document text extraction for PDF, TXT, and DOCX files."""

from __future__ import annotations

from pathlib import Path

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".txt", ".docx"})


class DocumentExtractionError(Exception):
    """Raised when text cannot be extracted from a document."""


class UnsupportedFileTypeError(DocumentExtractionError, ValueError):
    """Raised when a file extension is not supported for text extraction."""


def extract_text(file_path: str) -> str:
    """Extract text content from a PDF, TXT, or DOCX file without modifying it.

    Args:
        file_path: Path to the document to extract text from.

    Returns:
        Extracted text as a string (empty string if the document contains no text).

    Raises:
        ValueError: If file_path is empty or not a string.
        UnsupportedFileTypeError: If the file extension is not .pdf, .txt, or .docx.
        FileNotFoundError: If the file does not exist.
        DocumentExtractionError: If the path is not a file, cannot be read,
            cannot be decoded as UTF-8 (for TXT), lacks a required parser library,
            or fails during parsing.
    """
    if not isinstance(file_path, str) or not file_path.strip():
        raise ValueError("file_path must be a non-empty string.")

    path = Path(file_path)
    extension = path.suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise UnsupportedFileTypeError(
            f"Unsupported file extension '{extension or '<none>'}'. "
            f"Supported formats: {supported}."
        )

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if not path.is_file():
        raise DocumentExtractionError(f"Path is not a regular file: {path}")

    if extension == ".txt":
        return _extract_txt(path)
    if extension == ".pdf":
        return _extract_pdf(path)
    return _extract_docx(path)


def _extract_txt(path: Path) -> str:
    """Read a TXT file using UTF-8 (stripping an optional UTF-8 BOM)."""
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DocumentExtractionError(
            f"Failed to decode TXT file as UTF-8: {path}"
        ) from exc
    except OSError as exc:
        raise DocumentExtractionError(
            f"Failed to read TXT file: {path} ({exc})"
        ) from exc


def _extract_pdf(path: Path) -> str:
    """Extract text page by page from a PDF file using pypdf."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise DocumentExtractionError(
            "pypdf is not installed. Run: pip install -r python_backend/requirements.txt"
        ) from exc

    try:
        with path.open("rb") as pdf_file:
            reader = PdfReader(pdf_file)
            if reader.is_encrypted:
                if reader.decrypt("") == 0:
                    raise DocumentExtractionError(
                        f"PDF file is password-protected and cannot be read: {path}"
                    )

            page_texts: list[str] = []
            for page in reader.pages:
                extracted = (page.extract_text() or "").strip()
                if extracted:
                    page_texts.append(extracted)
            return "\n\n".join(page_texts)
    except DocumentExtractionError:
        raise
    except OSError as exc:
        raise DocumentExtractionError(
            f"Failed to read PDF file: {path} ({exc})"
        ) from exc
    except Exception as exc:
        raise DocumentExtractionError(
            f"Failed to extract text from PDF file: {path} ({exc})"
        ) from exc


def _extract_docx(path: Path) -> str:
    """Extract paragraph and table text from a DOCX file using python-docx."""
    try:
        from docx import Document
    except ImportError as exc:
        raise DocumentExtractionError(
            "python-docx is not installed. Run: pip install -r python_backend/requirements.txt"
        ) from exc

    try:
        with path.open("rb") as docx_file:
            document = Document(docx_file)

            blocks: list[str] = []
            for paragraph in document.paragraphs:
                text = paragraph.text.strip()
                if text:
                    blocks.append(text)

            for table in document.tables:
                for row in table.rows:
                    cell_values = [
                        cell.text.strip()
                        for cell in row.cells
                        if cell.text.strip()
                    ]
                    if cell_values:
                        blocks.append(" | ".join(cell_values))

            return "\n".join(blocks)
    except DocumentExtractionError:
        raise
    except OSError as exc:
        raise DocumentExtractionError(
            f"Failed to read DOCX file: {path} ({exc})"
        ) from exc
    except Exception as exc:
        raise DocumentExtractionError(
            f"Failed to extract text from DOCX file: {path} ({exc})"
        ) from exc
