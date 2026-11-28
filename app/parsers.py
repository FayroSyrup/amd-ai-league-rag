from __future__ import annotations
import csv
import io
import re
import tempfile
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

@dataclass
class ParsedDocument:
    source: str
    text: str
    kind: str
    superseded: bool = False
    metadata: dict | None = None

class ParseError(Exception):
    """A per-file parse error; callers should record it and continue."""

_TEXT_EXTS = {".txt", ".log", ".py", ".md", ".rst", ".ini", ".yaml", ".yml", ".json"}
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
_TICKET_RE = re.compile(r"\b[A-Z][A-Z0-9]{1,7}-\d{2,8}\b")


def _is_superseded(source: str, text: str) -> bool:
    """Identify the status of this document, not references to older revisions.

    Current revision histories commonly say that a prior revision is withdrawn.
    Only the filename or the document's own title/status block may mark this
    document as withdrawn, obsolete, deprecated or superseded.
    """
    path_name = Path(source).name.lower()
    markers = ("withdrawn", "obsolete", "deprecated", "superseded")
    if any(marker in path_name for marker in markers):
        return True

    # Limit content-based status detection to the document's opening title block.
    # Do not inspect revision-history sections farther down the document.
    opening_lines = [line.strip() for line in text.splitlines() if line.strip()][:6]
    opening = "\n".join(opening_lines)
    status_line = re.compile(
        r"(?im)^\s*(?:status\s*[:=]\s*)?(?:"
        r"withdrawn|obsolete|deprecated|superseded)\b"
    )
    title_status = re.compile(
        r"(?im)^\s*(?:datasheet|document|specification)\b[^\n]{0,120}\b(?:"
        r"withdrawn|obsolete|deprecated|superseded)\b"
    )
    return bool(status_line.search(opening) or title_status.search(opening))


def _text_document(source: str, text: str, kind: str, metadata: dict | None = None) -> ParsedDocument:
    cleaned = text.replace("\x00", " ").strip()
    if not cleaned:
        raise ParseError("no extractable text")
    return ParsedDocument(source, cleaned, kind, _is_superseded(source, cleaned), metadata or {})


def parse_pdf(path: Path, source: str, image_extractor: Callable[[Path], str] | None = None) -> ParsedDocument:
    try:
        import fitz
    except ImportError as exc:
        raise ParseError("PyMuPDF is not installed") from exc
    try:
        doc = fitz.open(path)
    except Exception as exc:
        raise ParseError(f"PDF open failed: {type(exc).__name__}: {exc}") from exc
    if doc.is_encrypted or doc.needs_pass:
        doc.close()
        raise ParseError("encrypted PDF intentionally skipped; no password supplied")
    pages: list[str] = []
    try:
        for page_no, page in enumerate(doc, start=1):
            page_text = page.get_text("text", sort=True).strip()
            if len(page_text) < 80 and image_extractor is not None:
                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                fd, temp_name = tempfile.mkstemp(prefix="mc3-pdf-", suffix=".png")
                os.close(fd)
                temp = Path(temp_name)
                try:
                    pix.save(temp)
                    page_text = image_extractor(temp)
                finally:
                    try: temp.unlink(missing_ok=True)
                    except OSError: pass
            if page_text:
                pages.append(f"[PDF page {page_no}]\n{page_text}")
    finally:
        doc.close()
    return _text_document(source, "\n\n".join(pages), "pdf", {"pages": len(pages)})


def parse_docx(path: Path, source: str) -> ParsedDocument:
    try:
        from docx import Document
        doc = Document(path)
    except Exception as exc:
        raise ParseError(f"DOCX parse failed: {type(exc).__name__}: {exc}") from exc
    parts: list[str] = []
    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            parts.append(text)
    for table_no, table in enumerate(doc.tables, start=1):
        for row_no, row in enumerate(table.rows, start=1):
            cells = [cell.text.strip().replace("\n", " / ") for cell in row.cells]
            if any(cells):
                parts.append(f"[Table {table_no}, row {row_no}] " + " | ".join(cells))
    return _text_document(source, "\n\n".join(parts), "docx", {"tables": len(doc.tables)})


def parse_xlsx(path: Path, source: str) -> ParsedDocument:
    try:
        from openpyxl import load_workbook
        book = load_workbook(path, read_only=True, data_only=True)
    except Exception as exc:
        raise ParseError(f"XLSX parse failed: {type(exc).__name__}: {exc}") from exc
    parts: list[str] = []
    try:
        for sheet in book.worksheets:
            iterator = sheet.iter_rows(values_only=True)
            first = next(iterator, None)
            if first is None:
                continue
            headers = [str(v).strip() if v is not None and str(v).strip() else f"column_{i + 1}"
                       for i, v in enumerate(first)]
            while headers and headers[-1].startswith("column_") and len(headers) > len(first):
                headers.pop()
            for row_no, row in enumerate(iterator, start=2):
                values = list(row)
                pairs = []
                for i, value in enumerate(values):
                    if value is None or not str(value).strip():
                        continue
                    key = headers[i] if i < len(headers) else f"column_{i + 1}"
                    pairs.append(f"{key}={str(value).strip()}")
                if pairs:
                    # Each spreadsheet record is its own paragraph/chunk, keeping
                    # near-miss rows from contaminating retrieval for another item.
                    parts.append(f"[Worksheet: {sheet.title}] row {row_no}: " + "; ".join(pairs))
    finally:
        book.close()
    return _text_document(source, "\n\n".join(parts), "xlsx")


def parse_csv(path: Path, source: str) -> ParsedDocument:
    try:
        with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                raise ParseError("CSV has no header row")
            parts = ["Columns: " + ", ".join(reader.fieldnames)]
            for row_no, row in enumerate(reader, start=2):
                pairs = [f"{k}={v}" for k, v in row.items() if k and v not in (None, "")]
                if pairs:
                    parts.append(f"row {row_no}: " + "; ".join(pairs))
    except ParseError:
        raise
    except Exception as exc:
        raise ParseError(f"CSV parse failed: {type(exc).__name__}: {exc}") from exc
    return _text_document(source, "\n\n".join(parts), "csv")


def parse_plain(path: Path, source: str) -> ParsedDocument:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise ParseError(f"text read failed: {type(exc).__name__}: {exc}") from exc
    return _text_document(source, text, path.suffix.lower().lstrip("."))


def parse_image(path: Path, source: str, image_extractor: Callable[[Path], str] | None) -> ParsedDocument:
    if image_extractor is None:
        raise ParseError("image requires the resident vision-language worker")
    try:
        text = image_extractor(path)
    except Exception as exc:
        raise ParseError(f"image OCR failed: {type(exc).__name__}: {exc}") from exc
    return _text_document(source, text, "image", {"image_ocr": True})


def parse_file(path: Path, corpus_root: Path, image_extractor: Callable[[Path], str] | None = None) -> ParsedDocument:
    """Parse one supported file. Raises ParseError; never lets a caller abort its corpus walk."""
    source = path.relative_to(corpus_root).as_posix()
    suffix = path.suffix.lower()
    try:
        if suffix == ".pdf": return parse_pdf(path, source, image_extractor)
        if suffix == ".docx": return parse_docx(path, source)
        if suffix == ".xlsx": return parse_xlsx(path, source)
        if suffix == ".csv": return parse_csv(path, source)
        if suffix in _TEXT_EXTS: return parse_plain(path, source)
        if suffix in _IMAGE_EXTS: return parse_image(path, source, image_extractor)
        raise ParseError(f"unsupported file type: {suffix or '[no extension]'}")
    except PermissionError as exc:
        raise ParseError(f"permission denied: {exc}") from exc
