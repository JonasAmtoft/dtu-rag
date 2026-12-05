"""Book-level cleanup of scripts/ocr_pdf.py output, so the chunker splits on real headings only.

The rules use page layout and numbering, not the book's language or wording.

Usage (from the repo root):  python scripts/clean_ocr.py raw.md book.pdf out.md
"""

import re
import sys
import zlib
from collections import Counter

import pypdfium2 as pdfium

_PAGE_MARK = re.compile(r"<!-- page (\d+) -->\n?")
# numbered section title, with or without heading marks and a dot after the number
_SECTION = re.compile(r"^(#*)[ \t]*((?:[A-Z]|\d+)\.\d+)\.?[ \t]+(\S.*?)[ \t]*$", re.M)
# chapter or appendix opening: a word and a number, or a bare number, then the title as its own heading
_CHAPTER = re.compile(r"^#[ \t]*(?:([^\W\d_]{3,})[ \t]+(\d+|[A-Z])|(\d+))[ \t]*\n\s*#+[ \t]*(.+?)[ \t]*$", re.M)
# numbered block (definition, theorem, example ...): capitalised word + dotted number, as heading or bold;
# a label followed by a colon is a caption, not a block
_BLOCK = re.compile(r"^(?:#+[ \t]*|\*\*)((?=[A-ZÀ-Þ])[^\W\d_]+ (?:\d+|[A-Z])(?:\.\d+)+)(?!\d|\.\d)(?!\.?\**[ \t]*:)"
                    r"\.?\**[ \t]*(.*?)[ \t]*(?:\*\*)?[ \t]*$", re.M)
# a heading or bold label word with a plain number ("Theorem 2"), or with none ("Theorem.", "Lemma (name)")
_LABEL_NUMBERED = re.compile(r"^(?:#{2,}[ \t]*|\*\*)([A-ZÀ-Þ][^\W\d_]+)[ \t]+(\d+)(?!\.?\d)", re.M)
_LABEL_BARE = re.compile(r"^(?:#{2,}[ \t]*|\*\*)([A-ZÀ-Þ][^\W\d_]+)(?:\.\*\*|\*\*\.|[ \t]*\(|[ \t]*$)", re.M)
_LABEL_BOLD = re.compile(r"^\*\*([A-ZÀ-Þ][^\W\d_]+)\.\*\*", re.M)
_PROOF_END = re.compile(r"\$[ \t]*\\(?:blacksquare|square|Box)[ \t]*\$")
# the OCR model's own remarks about the page image, not book text
_MODEL_NOTE = re.compile(r"^Note: The (?:original )?image\b.*\n?", re.M)
# a math token of only bars opening a line is an icon in front of a block label, read as math
_ICON = re.compile(r"^(#*[ \t]*)\$[ \t]*(?:\\parallel|\\\||\\[vV]ert|\|)(?:[ \t]*(?:\\parallel|\\\||\\[vV]ert|\|))*[ \t]*\$[ \t]*", re.M)
_LOOP_RATIO = 0.08  # compressed/raw size; normal pages are well above, a looping page far below


def _split_pages(md: str) -> dict[int, str]:
    """Return {page number: OCR text of that page}."""
    parts = _PAGE_MARK.split(md)[1:]
    return {int(parts[i]): parts[i + 1] for i in range(0, len(parts), 2)}


def _looped(text: str) -> bool:
    """Return True when a long page is mostly one repeated pattern, i.e. the OCR looped."""
    raw = text.encode("utf-8")
    return len(raw) > 3000 and len(zlib.compress(raw)) / len(raw) < _LOOP_RATIO


def _norm(line: str) -> str:
    """Normalise a line so headers and footers compare equal: drop a trailing page number, mask other numbers."""
    return re.sub(r"\d+", "N", re.sub(r"(?:[ \t]+(?:\d+|[ivxlc]{1,6}))+$", "", line.strip()))


def _top(text: str) -> str:
    """Return a page's first non-empty line, stripped; empty when the page has none."""
    return next((l.strip() for l in text.splitlines() if l.strip()), "")


def _drop_headers(pages: dict[int, str]) -> dict[int, str]:
    """Remove running headers and lines that occur on most pages (footers)."""
    headed = Counter(m[2] for text in pages.values() for m in _SECTION.finditer(text) if m[1])
    on_pages = Counter(n for text in pages.values() for n in {_norm(l) for l in text.splitlines()})
    common = {n for n, c in on_pages.items() if c > len(pages) / 2 and re.search(r"[^\W\d_]", n)}
    tops = Counter(_norm(l) for l in map(_top, pages.values()) if re.match(r"\w", l))
    running = {n for n, c in tops.items() if c >= max(5, len(pages) / 50) and re.search(r"[^\W\d_]", n)}
    out, prev, opened = {}, None, set()
    for p, text in sorted(pages.items()):
        lines = [l for l in text.splitlines() if _norm(l) not in common]
        first = next((i for i, l in enumerate(lines) if l.strip()), None)
        if first is not None and _norm(lines[first]) in running:
            del lines[first]
            first = next((i for i, l in enumerate(lines) if l.strip()), None)
        top = lines[first].strip() if first is not None else None
        m = _SECTION.match(top) if top else None
        on_page = [s[2] for s in _SECTION.finditer(text) if s[1]]
        opening = m and m[1] and m[2] not in opened and on_page.count(m[2]) == 1
        repeats = m and headed[m[2]] - (1 if m[1] else 0) >= 1 and not opening
        if repeats or (top and top.startswith("#") and top == prev):
            del lines[first]
        opened.update(on_page)
        prev = top
        out[p] = "\n".join(lines).strip("\n ")
    return out


def _headings(md: str) -> str:
    """Mark chapters as #, sections as ##, numbered blocks as ### and proof ends as □ (where the chunker ends a block)."""
    md = _CHAPTER.sub(lambda m: f"# {_word(m[1])} {m[2]}: {m[4]}" if m[1] else f"# {m[3]} {m[4]}", md)
    md = _SECTION.sub(lambda m: f"## {m[2]} {m[3]}" if m[1] else m[0], md)
    md = _BLOCK.sub(lambda m: f"### {m[1]} {m[2]}".rstrip(), md)
    md = _plain_blocks(md)
    return _PROOF_END.sub("□", md)


def _word(word: str) -> str:
    """Return a chapter word capitalised when it is all capitals ("CHAPTER"), else as the book writes it."""
    return word.capitalize() if word.isupper() else word


def _plain_blocks(md: str) -> str:
    """Mark blocks numbered per section or not at all ("Theorem 2.", "Theorem.") as ### and demote proof headings.

    A block word is one the book uses as a label both with plain numbers (two or more different ones, so a
    contents line "Index 226" does not count) and without one, so numbered captions ("Figure 3") and
    never-numbered labels ("Proof") are not blocks.
    """
    numbers: dict[str, set] = {}
    for word, n in _LABEL_NUMBERED.findall(md):
        numbers.setdefault(word, set()).add(n)
    numbered = set(numbers)
    words = {w for w, ns in numbers.items() if len(ns) > 1} & set(_LABEL_BARE.findall(md))
    inline = set(_LABEL_BOLD.findall(md)) - numbered
    if inline:
        alt = "|".join(map(re.escape, sorted(inline)))
        md = re.sub(rf"^#{{2,}}[ \t]*({alt})\.?[ \t]*$", r"**\1.**", md, flags=re.M)
    if not words:
        return md
    alt = "|".join(map(re.escape, sorted(words)))
    label = re.compile(rf"^(?:#{{2,}}[ \t]*|\*\*)({alt})(?:[ \t]+(\d+)(?!\.?\d))?(?:[ \t]*(\([^)\n]*\)))?"
                       r"(?=[ \t]*(?:\.|\*\*|$))(?![ \t]*\**[ \t]*:)[ \t]*\.?[ \t]*(?:\*\*)?[ \t]*\.?[ \t]*(.*?)[ \t]*$", re.M)

    def block(m):
        """The label as a ### heading; text after the label moves to the block's body."""
        head = " ".join(p for p in m.groups()[:3] if p)
        return f"### {head}\n\n{m[4]}" if m[4] else f"### {head}"

    return label.sub(block, md)


def _cut_loop(text: str) -> str:
    """Return a looped page up to the first line of the repeated pattern (a long line seen ten times or more)."""
    lines = text.splitlines()
    counts = Counter(l.strip() for l in lines if len(l.strip()) >= 20)
    start = next((i for i, l in enumerate(lines) if counts[l.strip()] >= 10), len(lines))
    return "\n".join(lines[:start]).rstrip()


def clean(md: str, pdf_path: str | None = None) -> tuple[str, list[int]]:
    """Return the cleaned book and the pages replaced by the PDF text layer because the OCR looped.

    A looped page keeps its text up to the loop if enough is left; otherwise the text layer replaces it.
    """
    pages = _split_pages(md)
    looped = []
    for p in [p for p, text in pages.items() if _looped(text)]:
        kept = _cut_loop(pages[p])
        if len(kept) >= 500 and not _looped(kept):
            pages[p] = kept
        else:
            looped.append(p)
    if looped and pdf_path:
        pdf = pdfium.PdfDocument(pdf_path)
        for p in looped:
            pages[p] = pdf[p - 1].get_textpage().get_text_range().replace("\r\n", "\n")
    pages = _drop_headers({p: _ICON.sub(r"\1", _MODEL_NOTE.sub("", text)) for p, text in pages.items()})
    body = "".join(f"<!-- page {p} -->\n{text}\n\n" for p, text in sorted(pages.items()))
    return _headings(body), looped


def _self_test() -> None:
    """Check each rule on a small five-page book."""
    pages = [
        "# CHAPTER 2\n\n## Title\n\ntext\n\nfoot 1/2",
        "# 2.1. Section\n\n## 2.1 Section\n\n## Definition 2.1.2 Name\n\nfoot 3/4",
        "2.1. Section\n\n**Theorem 2.1.5** Name\n\n*Proof.* p. $\\blacksquare$\n\nfoot 5/6 xi",
        "# Index\n\n**Figure 2.1:** caption\n\nfoot 7/8",
        "# Index\n\nmore\n\nfoot 9/10",
    ]
    md = "".join(f"<!-- page {i} -->\n{p}\n" for i, p in enumerate(pages, 1))
    got, looped = clean(md)
    assert looped == []
    assert got == ("<!-- page 1 -->\n# Chapter 2: Title\n\ntext\n\n"
                   "<!-- page 2 -->\n## 2.1 Section\n\n### Definition 2.1.2 Name\n\n"
                   "<!-- page 3 -->\n### Theorem 2.1.5 Name\n\n*Proof.* p. □\n\n"
                   "<!-- page 4 -->\n# Index\n\n**Figure 2.1:** caption\n\n<!-- page 5 -->\nmore\n\n"), got
    md = ("# 1\n\n## Linear Systems\n\n## 1.3 Ops\n\n**Theorem.** If x.\n\n### Proof\n\nq □\n\n"
          "### Definition 1 .** A map.\n\n**Figure 1.** cap\n\n## Theorem (Big)\n\nt\n\n**Proof.** r\n\n"
          "**Theorem 2.** y\n\n**Definition.** z\n\n**Theorem 3.** w\n\n## Definition 2\n\n## Index 9\n\n## Index\n")
    assert _headings(md) == ("# 1 Linear Systems\n\n## 1.3 Ops\n\n### Theorem\n\nIf x.\n\n**Proof.**\n\nq □\n\n"
                             "### Definition 1\n\nA map.\n\n**Figure 1.** cap\n\n### Theorem (Big)\n\nt\n\n**Proof.** r\n\n"
                             "### Theorem 2\n\ny\n\n### Definition\n\nz\n\n### Theorem 3\n\nw\n\n### Definition 2\n\n"
                             "## Index 9\n\n## Index\n"), _headings(md)
    assert _MODEL_NOTE.sub("", "a\nNote: The original image contains a dot.\nb") == "a\nb"
    assert _ICON.sub(r"\1", "$\\parallel\\parallel$ **Definition 1.4** x\n### $\\|$ Eksempel 1.5\na $|$ b") == \
        "**Definition 1.4** x\n### Eksempel 1.5\na $|$ b"
    assert _headings("# eNote 13\n\n## Eigenvalues\n") == "# eNote 13: Eigenvalues\n"
    div = '<div style="position: absolute; top: 0; left: 0; width: 100%;">\n'
    assert _cut_loop("text\n" * 3 + div * 2000) == "text\ntext\ntext"
    assert _looped(". " * 5000) and not _looped(" ".join(str(i * 7919 % 10007) for i in range(1000)))


if __name__ == "__main__":
    _self_test()
    src, pdf_path, out = sys.argv[1:4]
    with open(src, encoding="utf-8") as f:
        md, looped = clean(f.read(), pdf_path)
    with open(out, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"wrote {out}; pages from the text layer: {looped or 'none'}")
