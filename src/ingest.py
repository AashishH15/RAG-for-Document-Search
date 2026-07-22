"""Loading documents and splitting them into chunks."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import config


@dataclass
class Chunk:
    text: str
    source: str
    index: int
    metadata: dict = field(default_factory=dict)


def load_document(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".txt" or ext == ".md":
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(path)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if ext == ".docx":
        from docx import Document

        doc = Document(path)
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    raise ValueError(f"unsupported file type: {ext}")


def load_documents(folder):
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"no such folder: {folder}")
    supported = (".txt", ".md", ".pdf", ".docx")
    files = sorted(f for f in os.listdir(folder) if f.endswith(supported))
    return [(name, load_document(os.path.join(folder, name))) for name in files]


def recursive_split(text, chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP, source=""):
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    pieces = _split(text, chunk_size)
    chunks = []
    for piece in pieces:
        piece = piece.strip()
        if not piece:
            continue
        for sub in _windows(piece, chunk_size, chunk_overlap):
            sub = sub.strip()
            if sub:
                chunks.append(Chunk(text=sub, source=source, index=len(chunks)))

    for i, c in enumerate(chunks):
        c.index = i
    return chunks


def _split(text, chunk_size, _depth=0):
    if len(text) <= chunk_size:
        return [text]
    if _depth > 20:
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    for sep in ["\n\n", "\n", ". ", " "]:
        if sep in text:
            parts = text.split(sep)
            if sep != " ":
                parts = [p + sep for p in parts[:-1]] + [parts[-1]]
            out = []
            for p in parts:
                if len(p) > chunk_size:
                    out.extend(_split(p, chunk_size, _depth + 1))
                else:
                    out.append(p)
            return out

    return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]


def _windows(text, size, overlap):
    if len(text) <= size:
        return [text]
    step = size - overlap
    return [text[i : i + size] for i in range(0, len(text), step)]
