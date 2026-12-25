"""Turn source files into a list of Sections (heading, text, page).

Supported: .md .txt .html/.htm .pdf .docx . Tables in HTML/DOCX are flattened to
pipe-separated rows so they stay retrievable as text. Scanned PDF pages fall back to
OCR when pytesseract is installed.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

from .models import Section

log = logging.getLogger(__name__)

_MD_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


def parse_markdown(text: str) -> list[Section]:
    sections, heading, buf = [], "", []
    for line in text.splitlines():
        m = _MD_HEADING.match(line)
        if m:
            if "".join(buf).strip():
                sections.append(Section(heading, "\n".join(buf).strip()))
            heading, buf = m.group(2).strip(), []
        else:
            buf.append(line)
    if "".join(buf).strip():
        sections.append(Section(heading, "\n".join(buf).strip()))
    return sections


def _table_rows(rows) -> str:
    return "\n".join(" | ".join(c.strip() for c in row) for row in rows if any(c.strip() for c in row))


def parse_html(html: str) -> list[Section]:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()
    sections, heading, buf = [], "", []
    body = soup.body or soup
    for el in body.find_all(["h1", "h2", "h3", "h4", "p", "li", "table", "pre"]):
        if el.find_parent("table") and el.name != "table":
            continue
        if el.name in ("li", "p") and el.find_parent("li") and el.name != "li":
            continue
        if el.name in ("h1", "h2", "h3", "h4"):
            if buf:
                sections.append(Section(heading, "\n".join(buf)))
            heading, buf = el.get_text(" ", strip=True), []
        elif el.name == "table":
            rows = [[c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])] for tr in el.find_all("tr")]
            buf.append(_table_rows(rows))
        else:
            t = el.get_text(" ", strip=True)
            if t:
                buf.append(("- " if el.name == "li" else "") + t)
    if buf:
        sections.append(Section(heading, "\n".join(buf)))
    return sections


def parse_docx(path: Path) -> list[Section]:
    import docx

    d = docx.Document(str(path))
    sections, heading, buf = [], "", []
    # iterate body elements in order so tables stay next to their heading
    for block in d.element.body.iterchildren():
        tag = block.tag.rsplit("}", 1)[-1]
        if tag == "p":
            p = docx.text.paragraph.Paragraph(block, d)
            if p.style is not None and p.style.name.lower().startswith("heading"):
                if buf:
                    sections.append(Section(heading, "\n".join(buf)))
                heading, buf = p.text.strip(), []
            elif p.text.strip():
                buf.append(p.text.strip())
        elif tag == "tbl":
            t = docx.table.Table(block, d)
            buf.append(_table_rows([[c.text for c in r.cells] for r in t.rows]))
    if buf:
        sections.append(Section(heading, "\n".join(buf)))
    return sections


def _ocr_page(page) -> str:
    try:
        import io

        import pytesseract
        from PIL import Image
    except ImportError:
        return ""
    texts = []
    for img in page.images:
        texts.append(pytesseract.image_to_string(Image.open(io.BytesIO(img.data))))
    return "\n".join(texts)


def parse_pdf(path: Path) -> list[Section]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    sections = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if len(text) < 20:
            ocr = _ocr_page(page).strip()
            if ocr:
                text = ocr
            elif not text:
                log.warning("%s page %d has no text layer and OCR is unavailable", path, i)
                continue
        sections.append(Section(f"Page {i}", text, page=i))
    return sections


SUPPORTED = {".md", ".markdown", ".txt", ".html", ".htm", ".pdf", ".docx"}


def parse_file(path: Path) -> list[Section]:
    ext = path.suffix.lower()
    if ext in (".md", ".markdown"):
        return parse_markdown(path.read_text(encoding="utf-8", errors="replace"))
    if ext == ".txt":
        return [Section("", path.read_text(encoding="utf-8", errors="replace"))]
    if ext in (".html", ".htm"):
        return parse_html(path.read_text(encoding="utf-8", errors="replace"))
    if ext == ".pdf":
        return parse_pdf(path)
    if ext == ".docx":
        return parse_docx(path)
    raise ValueError(f"Unsupported file type: {path}")


def doc_title(path: Path, sections: list[Section]) -> str:
    for s in sections:
        if s.heading and not s.heading.startswith("Page "):
            return s.heading
    return path.stem.replace("_", " ").replace("-", " ").title()
