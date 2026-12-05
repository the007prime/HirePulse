import hashlib
import html
import os
import re
import tempfile
from pathlib import Path
from typing import List, Optional

from langchain_community.document_loaders import CSVLoader, PyPDFLoader, TextLoader
from langchain_core.documents import Document


def _load_docx(path: Path) -> List[Document]:
    """Extract paragraphs and table rows from a Microsoft Word (.docx) file."""
    from docx import Document as DocxDocument

    doc = DocxDocument(str(path))
    parts: List[str] = []

    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            parts.append(text)

    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))

    full_text = "\n".join(parts).strip()
    return [Document(page_content=full_text, metadata={"source": path.name, "filename": path.name})] if full_text else []


def _compute_file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_file(file_path: str, thread_id: Optional[str] = None) -> List[Document]:
    """Parse PDF, DOCX, CSV, HTML, or text/markdown into standard Documents with thread metadata."""
    path = Path(file_path)
    ext = path.suffix.lower()
    content_hash = _compute_file_hash(path)

    if ext == ".pdf":
        loader = PyPDFLoader(str(path))
        docs = loader.load()
    elif ext == ".docx":
        docs = _load_docx(path)
    elif ext == ".csv":
        try:
            loader = CSVLoader(str(path), encoding="utf-8")
            docs = loader.load()
        except UnicodeDecodeError:
            loader = CSVLoader(str(path), encoding="latin-1")
            docs = loader.load()
    elif ext in {".md", ".markdown", ".rst", ".txt", ".json", ".yaml", ".yml", ".py", ".log"}:
        try:
            loader = TextLoader(str(path), encoding="utf-8")
            docs = loader.load()
        except UnicodeDecodeError:
            loader = TextLoader(str(path), encoding="latin-1")
            docs = loader.load()
    elif ext in {".html", ".htm"}:
        try:
            with open(str(path), "r", encoding="utf-8", errors="replace") as f:
                raw_html = f.read()
        except Exception:
            with open(str(path), "r", encoding="latin-1", errors="replace") as f:
                raw_html = f.read()
        cleaned = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw_html, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r"<[^>]+>", " ", cleaned)
        cleaned = re.sub(r"\s+([.,!?;:])", r"\1", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        text_content = html.unescape(cleaned)
        docs = [Document(page_content=text_content, metadata={"source": path.name, "filename": path.name})]
    else:
        raise ValueError(f"Unsupported file format: {ext}")

    # Tag every document with source filename, format, hash, order, and thread owner
    is_readme = "readme" in path.name.lower()
    for idx, doc in enumerate(docs):
        doc.metadata["source"] = path.name
        doc.metadata["filename"] = path.name
        doc.metadata["format"] = ext.lstrip(".")
        doc.metadata["content_hash"] = content_hash
        doc.metadata["doc_order"] = idx
        if is_readme:
            doc.metadata["is_readme"] = True
        if thread_id:
            doc.metadata["thread_id"] = str(thread_id)

    return docs


def load_bytes(content: bytes, filename: str, thread_id: Optional[str] = None) -> List[Document]:
    """Parse document bytes using a temporary file that is automatically cleaned up."""
    ext = Path(filename).suffix.lower()
    content_hash = hashlib.sha256(content).hexdigest()
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    try:
        docs = load_file(tmp_path, thread_id=thread_id)
        is_readme = "readme" in filename.lower()
        for idx, doc in enumerate(docs):
            doc.metadata["source"] = filename
            doc.metadata["filename"] = filename
            doc.metadata["format"] = ext.lstrip(".")
            doc.metadata["content_hash"] = content_hash
            doc.metadata["doc_order"] = idx
            if is_readme:
                doc.metadata["is_readme"] = True
        return docs
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
