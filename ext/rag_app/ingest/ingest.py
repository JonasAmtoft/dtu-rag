"""Ingest pipeline: collect markdown files → chunk → embed → store in Qdrant."""

from pathlib import Path
import hashlib
import json
import os
import re
import uuid

from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointIdsList, VectorParams

from ingest.chunker import chunk_markdown
from ingest.embed import get_embeddings_model
from ingest.pdf import add_positions, convert_pdf_to_markdown
from config import Config


# each subdirectory is a course, e.g. <course>/week1.pdf
COURSES_DIR = Path("/app/data/courses")

# "# Chapter 3: Title" or "# 3 Title"; front matter and lettered appendices have no number and are left out
_CHAPTER_RE = re.compile(r"^# ([^\W\d_]+ \d+: .+|\d+ \S.*)$", re.MULTILINE)


# the topic list is plain text, so math in a title is written with these characters where it can be
_DOUBLE_STRUCK = {"R": "ℝ", "C": "ℂ", "N": "ℕ", "Z": "ℤ", "Q": "ℚ"}
_SUPERSCRIPT = str.maketrans("0123456789n+-", "⁰¹²³⁴⁵⁶⁷⁸⁹ⁿ⁺⁻")


def _plain_math(m: re.Match) -> str:
    """A title's $...$ as plain characters ("$\\mathbb{R}^n$" -> " ℝⁿ"); a footnote mark or other math is dropped."""
    tex = m[1].strip()
    if tex.startswith("^"):
        return ""
    tex = re.sub(r"\\mathbb\{(\w)\}", lambda b: _DOUBLE_STRUCK.get(b[1], b[1]), tex)
    tex = re.sub(r"\^\{?([0-9n+-]+)\}?", lambda p: p[1].translate(_SUPERSCRIPT), tex)
    return "" if not tex or re.search(r"[\\{}^_]", tex) else " " + tex


def _chapters(text: str) -> list[str]:
    """Return the book's numbered chapters in order, for the exercise page's topic list."""
    return [re.sub(r"\s*\$([^$]*)\$", _plain_math, c).strip() for c in _CHAPTER_RE.findall(text)]


def _course_for(f: Path) -> str | None:
    """Return course name inferred from file location, or None."""
    try:
        parts = f.relative_to(COURSES_DIR).parts
        return parts[0] if len(parts) > 1 else None
    except ValueError:
        return None


def _rel_source(f: Path) -> str:
    """Return the file's path relative to the courses directory, else its name."""
    try:
        return str(f.relative_to(COURSES_DIR))
    except ValueError:
        return f.name


def collect_files() -> list[Path]:
    """Return all files to ingest from the courses directory."""
    files: list[Path] = []

    if COURSES_DIR.exists():
        files.extend(sorted(COURSES_DIR.rglob("*.pdf")))
        files.extend(sorted(COURSES_DIR.rglob("*.md")))
        files.extend(sorted(COURSES_DIR.rglob("*.qmd")))

    return [f for f in files if not (f.suffix.lower() == ".pdf" and f.with_suffix(".md").exists())]


def list_courses() -> list[str]:
    """Return the sorted courses from the upload folders and the ingest manifest."""
    courses: set[str] = set()
    if COURSES_DIR.exists():
        courses.update(p.name for p in COURSES_DIR.iterdir() if p.is_dir())
    manifest = _load_manifest()
    if manifest:
        for meta in manifest.get("sources", {}).values():
            course = meta.get("course")
            if course:
                courses.add(course)
    return sorted(courses)


def list_chapters(course: str | None = None) -> list[str]:
    """Return the course's book chapters in book order from the manifest; all courses if none given."""
    manifest = _load_manifest() or {}
    chapters: list[str] = []
    for meta in manifest.get("sources", {}).values():
        if not course or meta.get("course") == course:
            chapters.extend(c for c in meta.get("chapters", []) if c not in chapters)
    return chapters


def _manifest_path() -> Path:
    """Return the path of the ingest manifest."""
    return Path(Config.VECTOR_DB_PATH) / "manifest.json"


def _load_manifest() -> dict | None:
    """Return the ingest manifest, or None if it is missing or unreadable."""
    path = _manifest_path()
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def _save_manifest(manifest: dict) -> None:
    """Write the ingest manifest as JSON."""
    path = _manifest_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)


def _chunk_id(source: str, index: int) -> str:
    """Return a Qdrant point ID derived only from source path and position.

    Unrelated files' chunks thus keep their IDs across ingest runs.
    """
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{source}::{index}"))


def main(force_full: bool = False):
    """Ingest changed files into Qdrant incrementally, or rebuild the collection when needed."""
    Config.validate()

    files = collect_files()
    if not files:
        raise RuntimeError(
            f"No files found under {COURSES_DIR}. Check repo layout / paths."
        )

    embeddings = get_embeddings_model()
    embedding_dim = len(embeddings.embed_query("dimension probe"))

    client = QdrantClient(
        url=Config.QDRANT_URL,
        api_key=Config.QDRANT_API_KEY,
    )

    manifest = _load_manifest()
    collection_exists = Config.QDRANT_COLLECTION in [
        c.name for c in client.get_collections().collections
    ]
    force_full = force_full or os.getenv("FORCE_FULL_REINGEST", "false").lower() == "true"

    full_rebuild = (
        not collection_exists
        or manifest is None
        or manifest.get("embedding_dim") != embedding_dim
        or force_full
    )

    if full_rebuild:
        if collection_exists:
            client.delete_collection(Config.QDRANT_COLLECTION)
            print(f"[ingest] full rebuild: deleted existing collection {Config.QDRANT_COLLECTION}")
        client.create_collection(
            collection_name=Config.QDRANT_COLLECTION,
            vectors_config=VectorParams(size=embedding_dim, distance=Distance.COSINE),
        )
        print(f"[ingest] created collection: {Config.QDRANT_COLLECTION} (dim={embedding_dim})")
        sources: dict = {}
    else:
        sources = dict(manifest.get("sources", {}))

    vector_store = QdrantVectorStore(
        client=client,
        collection_name=Config.QDRANT_COLLECTION,
        embedding=embeddings,
    )

    to_delete_ids: list[str] = []
    to_upsert_docs: list[Document] = []
    to_upsert_ids: list[str] = []
    seen_sources: set[str] = set()
    skipped = 0
    changed = 0

    for f in files:
        rel = _rel_source(f)
        seen_sources.add(rel)
        raw_bytes = f.read_bytes()
        content_hash = hashlib.sha256(raw_bytes).hexdigest()
        chapters = [] if f.suffix.lower() == ".pdf" else _chapters(raw_bytes.decode("utf-8", errors="replace"))

        prior = sources.get(rel)
        if prior and prior.get("hash") == content_hash:
            if chapters:
                sources[rel] = {**prior, "chapters": chapters}
            skipped += 1
            continue

        changed += 1
        if f.suffix.lower() == ".pdf":
            print(f"[ingest] converting PDF via marker: {rel}")
            text = convert_pdf_to_markdown(f)
        else:
            try:
                text = raw_bytes.decode("utf-8")
            except UnicodeDecodeError:
                text = raw_bytes.decode("utf-8", errors="replace")

        chunks = chunk_markdown(text, source_path=rel)
        chunks = [c for c in chunks if len(c["text"].strip()) >= 50]
        if f.suffix.lower() == ".md" and f.with_suffix(".pdf").exists():
            add_positions(f.with_suffix(".pdf"), chunks)

        if prior:
            to_delete_ids.extend(prior.get("chunk_ids", []))

        new_ids = [_chunk_id(rel, i) for i in range(len(chunks))]
        course = _course_for(f)
        for i, c in enumerate(chunks):
            meta: dict = {
                "source": c.get("source", rel),
                "heading": c.get("title", ""),
                "chunk_index": i,
            }
            if course:
                meta["course"] = course
            if c.get("page"):
                meta["page"] = c["page"]
            if c.get("y"):
                meta["y"] = c["y"]
            if c.get("page_starts"):
                meta["page_starts"] = c["page_starts"]
            to_upsert_docs.append(
                Document(
                    page_content=c["text"],
                    metadata=meta,
                )
            )
            to_upsert_ids.append(new_ids[i])

        entry: dict = {"hash": content_hash, "chunk_ids": new_ids}
        if course:
            entry["course"] = course
        if chapters:
            entry["chapters"] = chapters
        sources[rel] = entry

    removed_sources = set(sources.keys()) - seen_sources
    for rel in removed_sources:
        to_delete_ids.extend(sources[rel].get("chunk_ids", []))
        del sources[rel]

    total_chunks = sum(len(s["chunk_ids"]) for s in sources.values())
    if total_chunks == 0:
        raise RuntimeError("No chunks produced across any source file (after filtering).")

    if to_delete_ids:
        client.delete(
            collection_name=Config.QDRANT_COLLECTION,
            points_selector=PointIdsList(points=to_delete_ids),
        )

    if to_upsert_docs:
        vector_store.add_documents(to_upsert_docs, ids=to_upsert_ids)

    _save_manifest(
        {
            "qdrant_collection": Config.QDRANT_COLLECTION,
            "embedding_dim": embedding_dim,
            "sources": sources,
        }
    )

    print(
        f"[ingest] files: {len(files)} | changed: {changed} | skipped (unchanged): {skipped} "
        f"| removed: {len(removed_sources)} | total chunks: {total_chunks} | dim: {embedding_dim}"
    )
    print(f"[ingest] stored in Qdrant collection: {Config.QDRANT_COLLECTION}")


if __name__ == "__main__":
    main()