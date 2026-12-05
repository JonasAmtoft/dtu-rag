import re
from typing import List, Dict

# marker that scripts/ocr_pdf.py writes before each PDF page
PAGE_MARK = re.compile(r"<!-- page (\d+) -->\n?")


def _last_page(text: str, default):
    """Return the number of the last page marker in text, or default if there is none."""
    marks = PAGE_MARK.findall(text)
    return int(marks[-1]) if marks else default


def _strip_yaml_front_matter(text: str) -> str:
    """Remove a leading Quarto/YAML front-matter block delimited by --- lines."""
    return re.sub(r"(?s)\A---\n.*?\n---\n", "", text, count=1)


def chunk_markdown(text: str, source_path: str, max_chars: int = 4000, overlap_chars: int = 300, min_chars: int = 200) -> List[Dict]:
    """Split .md/.qmd text into chunks by heading, then by size with overlap.

    Returns dicts {title, text, source, page}; page is None without page markers.
    """
    text = _strip_yaml_front_matter(text).strip()
    if not text:
        return []

    parts = re.split(r"(?m)^(#{1,6})\s+(.+?)\s*$", text)
    chunks = []

    preamble = parts[0].strip()
    if preamble:
        chunks.extend(_split_long(
            title="Preamble",
            body=preamble,
            source_path=source_path,
            max_chars=max_chars,
            overlap_chars=overlap_chars,
        ))
    page = _last_page(preamble, None)

    section = None
    i = 1
    while i + 2 < len(parts):
        hlevel = len(parts[i])
        htitle = parts[i + 1].strip()
        body = parts[i + 2].strip()
        i += 3

        if hlevel <= 2:
            section = htitle
        if not body:
            continue

        segments = [(htitle, body)]
        end = body.rfind("□")
        if hlevel > 2 and section and end >= 0 and PAGE_MARK.sub("", body[end + 1:]).strip():
            segments = [(htitle, body[:end + 1]), (section, body[end + 1:])]

        for title, seg in segments:
            chunks.extend(_split_long(
                title=title,
                body=seg,
                source_path=source_path,
                max_chars=max_chars,
                overlap_chars=overlap_chars,
                page=page,
            ))
            page = _last_page(seg, page)

    return _merge_short(chunks, min_chars)


# A numbered block label: a capitalised word and a number, e.g. "Definition 1.3" or "Example 2.1.4"
_BLOCK_LABEL = re.compile(r"^[A-ZÆØÅ][a-zæøå]+ \d+(?:\.\d+)*")


def _merge_short(chunks: List[Dict], min_chars: int) -> List[Dict]:
    """Merge every chunk shorter than min_chars into the next chunk, unless it is a numbered block.

    A short chunk is usually a lead-in that search finds but that has no content on its own.
    The merged chunk keeps the short chunk's start page and the next chunk's title.
    A short numbered block (a one-line definition or example) is whole, and keeps its own label.
    """
    out, carry = [], None
    for c in chunks:
        if carry:
            shift = len(carry["text"]) + 2
            starts = _starts(carry) + [(off + shift, n) for off, n in _starts(c)]
            c = {**c, "text": carry["text"] + "\n\n" + c["text"]}
            _set_starts(c, starts)
            carry = None
        if len(c["text"]) < min_chars and not _BLOCK_LABEL.match(c["title"]):
            carry = c
        else:
            out.append(c)
    if carry:
        out.append(carry)
    return out


def _split_long(title: str, body: str, source_path: str, max_chars: int, overlap_chars: int, page=None) -> List[Dict]:
    """Split body into windows of max_chars that overlap by overlap_chars."""
    out = []
    pieces = PAGE_MARK.split(body.strip())
    body, page_starts = pieces[0], []
    for n, piece in zip(pieces[1::2], pieces[2::2]):
        page_starts.append((len(body), int(n)))
        body += piece
    start = 0
    while start < len(body):
        end = min(len(body), start + max_chars)
        window = body[start:end]
        lead = len(window) - len(window.lstrip())
        window = window.strip()
        if window:
            c = {"title": title, "text": window, "source": source_path}
            _set_starts(c, [(0, page)] + [(off - start - lead, n) for off, n in page_starts])
            out.append(c)
        if end == len(body):
            break
        start = max(0, end - overlap_chars)

    return out


def _starts(c: Dict) -> list:
    """Where each page starts in the chunk's text, as (offset, page) pairs."""
    return c.get("page_starts") or [(0, c["page"])]


def _set_starts(c: Dict, starts: list) -> None:
    """Set c["page"] to the page at the text's start, and c["page_starts"] when the text spans pages."""
    out = []
    for off, n in starts:
        off = max(0, off)
        if off >= len(c["text"]) or n is None:
            continue
        if out and out[-1][0] == off:
            out[-1] = (off, n)
        elif not out or out[-1][1] != n:
            out.append((off, n))
    c["page"] = out[0][1] if out else None
    if len(out) > 1:
        c["page_starts"] = out
    else:
        c.pop("page_starts", None)


if __name__ == "__main__":
    md = "<!-- page 1 -->\nintro\n# A\ntext\n<!-- page 2 -->\nmore\n# B\n" + "x" * 50 + "\n<!-- page 3 -->\n" + "y" * 50
    got = [(c["title"], c["page"]) for c in chunk_markdown(md, "t.md", max_chars=60, overlap_chars=0, min_chars=0)]
    assert got == [("Preamble", 1), ("A", 1), ("B", 2), ("B", 3)], got
    assert "<!--" not in "".join(c["text"] for c in chunk_markdown(md, "t.md"))
    md = "## 2.2 F\n### Lemma 1\nL. *Bevis.* p □\n<!-- page 5 -->\nDef af injektiv.\n### Eksempel 2\ne"
    got = [(c["title"], c["page"], c["text"]) for c in chunk_markdown(md, "t.md", min_chars=0)]
    assert got == [("Lemma 1", None, "L. *Bevis.* p □"), ("2.2 F", 5, "Def af injektiv."), ("Eksempel 2", 5, "e")], got
    # a short lead-in is merged into the next chunk: its page, the next chunk's title
    md = "## 8.2 D\n<!-- page 149 -->\nEn vigtig egenskab:\n### Sætning 8.2.3\n<!-- page 150 -->\n" + "det(AB) = det(A)det(B). " * 10
    got = [(c["title"], c["page"], c["text"][:19]) for c in chunk_markdown(md, "t.md")]
    assert got == [("Sætning 8.2.3", 149, "En vigtig egenskab:")], got
    # a chunk that spans pages knows where each page starts in its text
    c = chunk_markdown(md, "t.md")[0]
    assert c["page_starts"] == [(0, 149), (21, 150)] and c["text"][21:].startswith("det(AB)"), c
    md = "## 2.1 M\n<!-- page 25 -->\nMængder.\n<!-- page 26 -->\n" + "a " * 150 + "\n<!-- page 27 -->\nProdukt."
    c = chunk_markdown(md, "t.md")[0]
    assert [(c["text"][off:off + 3], n) for off, n in c["page_starts"]] == [("Mæn", 25), ("a a", 26), ("Pro", 27)], c
    # a short numbered block stays a chunk of its own
    md = "### Eksempel 5.3 addition\n(1, 2) + (2, 1) = (3, 3).\n### Eksempel 5.4\n" + "5 · (2, 4) = (10, 20). " * 10
    assert [c["title"] for c in chunk_markdown(md, "t.md")] == ["Eksempel 5.3 addition", "Eksempel 5.4"]
    print("ok")
