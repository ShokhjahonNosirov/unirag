"""Build the search index from data/raw: python -m unirag.ingest"""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from . import config

CHAPTER = re.compile(r"^(?:chapter|rozdział)\s+[\dIVXLC]+\b.{0,90}$", re.IGNORECASE)
PARAGRAPH = re.compile(r"^§\s*\d+[a-z]?\.?$")
CONTENTS_LINE = re.compile(r"\.{5,}")   # "Chapter I ........ 3"
PAGE_NUMBER = re.compile(r"^(?:page\s*|strona\s*)?\d{1,3}(?:\s*(?:/|of|z)\s*\d{1,3})?$", re.IGNORECASE)


def title_from(path: Path) -> str:
    """study_regulations_2026_en.pdf -> Study regulations 2026 (EN)"""
    words = path.stem.split("_")
    lang = words.pop().upper() if words[-1] in ("en", "pl") else ""
    title = " ".join(words).capitalize()
    return f"{title} ({lang})" if lang else title


def clean_pages(pages: list[list[str]]) -> list[list[str]]:
    """Drop page numbers and lines repeated at the top or bottom of most pages."""
    edges = Counter()
    for lines in pages:
        edges.update(set(lines[:3] + lines[-3:]))
    repeated = {line for line, n in edges.items() if len(pages) >= 4 and n > len(pages) / 2}
    return [[line for line in lines if line not in repeated and not PAGE_NUMBER.match(line)
             and not CONTENTS_LINE.search(line)]
            for lines in pages]


def read_pdf(path: Path) -> list[list[str]]:
    import pymupdf
    with pymupdf.open(path) as doc:
        pages = [[re.sub(r"\s+", " ", line).strip() for line in page.get_text(sort=True).splitlines()]
                 for page in doc]
    return clean_pages([[line for line in lines if line] for lines in pages])


def read_html(path: Path) -> list[list[str]]:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(path.read_bytes(), "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "header", "footer", "form", "svg"]):
        tag.decompose()
    body = soup.find("main") or soup.body or soup
    lines = [re.sub(r"\s+", " ", line).strip() for line in body.get_text("\n").splitlines()]
    return [[line for line in lines if line]]   # no page breaks in HTML


def chunk_pages(pages: list[list[str]], max_words: int, overlap: int) -> list[dict]:
    """Split by section first, then by length. Each chunk remembers its pages."""
    sections: list[tuple[str, list[tuple[str, int]]]] = [("Introduction", [])]
    chapter, title_lines = "", 0
    for page_no, lines in enumerate(pages, start=1):
        for line in lines:
            if CHAPTER.match(line):
                chapter, title_lines = line, 2   # titles can wrap onto the next lines
                sections.append((chapter, []))
            elif PARAGRAPH.match(line):
                title_lines = 0
                sections.append((f"{chapter}, {line}" if chapter else line, []))
            elif title_lines and len(line) < 80 and not line.endswith((".", ";", ",")):
                chapter, title_lines = f"{chapter} {line}", title_lines - 1
                sections[-1] = (chapter, [])
            else:
                title_lines = 0
                sections[-1][1].extend((word, page_no) for word in line.split())
    chunks = []
    for heading, words in sections:
        start = 0
        while start < len(words):
            part = words[start:start + max_words]
            chunks.append({"section": heading, "text": " ".join(w for w, _ in part),
                           "page": part[0][1], "page_end": part[-1][1]})
            if start + max_words >= len(words):
                break
            start += max_words - overlap
    return chunks


def load_manifest() -> dict:
    path = config.PROCESSED_DIR / "manifest.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def ingest() -> None:
    """Index new and changed files, and drop the ones that were deleted."""
    from .retrieve import chroma_client, embed_passages
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in config.RAW_DIR.iterdir() if p.suffix.lower() in (".pdf", ".html"))
    if not files:
        raise SystemExit(f"No PDF or HTML files in {config.RAW_DIR}")
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    old = load_manifest()
    changed = [p for p in files if old.get(p.name) != hashes[p.name]]
    stale = [name for name in old if name not in hashes] + [p.name for p in changed]
    pages = {p: read_pdf(p) if p.suffix.lower() == ".pdf" else read_html(p) for p in changed}

    for name, (max_words, overlap) in config.CHUNK_SIZES.items():
        out = config.PROCESSED_DIR / f"chunks_{name}.jsonl"
        kept = []
        if out.exists():
            with out.open(encoding="utf-8") as f:
                kept = [c for c in map(json.loads, f) if c["source"] not in stale]
        new = [{"id": f"{p.name}#{i}", "source": p.name, "title": title_from(p), **c}
               for p in changed for i, c in enumerate(chunk_pages(pages[p], max_words, overlap))]
        collection = chroma_client().get_or_create_collection(
            f"chunks_{name}", metadata={"hnsw:space": "cosine"})
        for source in stale:
            collection.delete(where={"source": source})
        if new:
            collection.add(ids=[c["id"] for c in new],
                           embeddings=embed_passages([f'{c["section"]}\n{c["text"]}' for c in new]),
                           metadatas=[{"source": c["source"], "page": c["page"]} for c in new])
        with out.open("w", encoding="utf-8") as f:
            for c in kept + new:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        print(f"{name}: {len(new)} new chunks, {len(kept) + len(new)} in total")

    (config.PROCESSED_DIR / "manifest.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    print(f"{len(changed)} of {len(files)} files processed")


if __name__ == "__main__":
    ingest()
