"""Load SOP PDFs into page-level chunks that keep their document and page number (for citations)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc: str        # e.g. "SOP-01"
    title: str      # e.g. "SOP-01: Incident Response"
    page: int       # 1-based
    section: str    # heading the text sits under
    text: str
    file: str = ""  # PDF file name, so the UI can open the cited page

    @property
    def citation(self) -> str:
        return f"{self.doc}, p.{self.page}"


HEADING = re.compile(r"^\d+\.\s+[A-Z][^.]{2,60}$")


def load_chunks(sops_dir: Path) -> list[Chunk]:
    """One chunk per numbered section. Sections never cross a page boundary in these SOPs, so every
    chunk has exactly one page number."""
    chunks: list[Chunk] = []
    for pdf in sorted(Path(sops_dir).glob("*.pdf")):
        reader = PdfReader(str(pdf))
        doc = pdf.stem.split("_")[0]
        title = (reader.metadata.title if reader.metadata and reader.metadata.title else pdf.stem)
        for page_no, page in enumerate(reader.pages, 1):
            lines = [l.strip() for l in (page.extract_text() or "").splitlines() if l.strip()]
            section, buf = "", []

            def flush() -> None:
                if section and buf:
                    text = " ".join(buf)
                    chunks.append(Chunk(f"{doc}-p{page_no}-{len(chunks)}", doc, title, page_no, section, text, pdf.name))

            for line in lines:
                if HEADING.match(line):
                    flush()
                    section, buf = line, []
                elif section:
                    buf.append(line)
            flush()
    return chunks
