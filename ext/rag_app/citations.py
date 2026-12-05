"""
Turn source references in an answer into links to the PDF page.
"""

import re

# A numbered block label: a capitalised word and a number, e.g. "Theorem 12.1.1" or "Algorithm 4"
_LABEL_RE = re.compile(r"^[A-ZÆØÅ][a-zæøå]+ \d+(?:\.\d+)*")

# Display math goes to MathJax untouched, so a markdown link inside it shows as raw text
_DISPLAY_MATH_RE = re.compile(r"\\\[.*?\\\]|\$\$.*?\$\$", re.DOTALL)
_LINK = r"\[[^\]\n]+\]\(/notes/[^)\s]+\)"
_LINKS = rf"{_LINK}(?:;\s*{_LINK})*"
_CITE_IN_MATH_RE = re.compile(rf"\s*(?:\({_LINKS}\)|{_LINK})")
# A label followed by its own source tag becomes the same link twice: "[X](u) ([X](u))"
_REPEATED_LINK_RE = re.compile(rf"({_LINK})\s*\(\1\)")
# Citations side by side: "(A)(B)" or "(A) (B)"
_ADJACENT_RE = re.compile(rf"\(({_LINKS})\)[ \t]*\(({_LINKS})\)")
_GROUP_RE = re.compile(rf"\(({_LINKS})\)")
# Stands in for a dropped citation until the space before it is removed too
_DROP = "\0"

_WORD_RE = re.compile(r"\w{3,}")
_SENTENCE_END_RE = re.compile(r"[.!?](?=\s)|\n")


def pdf_url(source: str, page, y=None, chunk=None) -> str | None:
    """Link to the PDF page of a chunk, or None for sources without pages."""
    if not page or not source.endswith(".md"):
        return None
    url = f"/notes/{source[:-3]}.pdf#page={page}"
    if y:
        url += f"&view=FitH,{max(0, y - 40)}"
    return url + f"&chunk={chunk}" if chunk is not None else url


def cite_headings(answer: str, sources: list[dict], hits: list | None = None) -> str:
    """[S2] or bare S2 -> (heading link); a block label like 'Theorem 12.1.1' -> link, if that block is a source.

    With the hits behind the sources, a tag cited for text on a later page of its chunk links to that page.
    A tag citation already given earlier in the same paragraph is dropped, and citations side by side become one.
    """
    by_tag = {s["tag"].strip("[]"): s for s in sources}
    hit_by_tag = {s["tag"].strip("[]"): h for s, h in zip(sources, hits or [])}
    by_label: dict[str, dict] = {}
    for s in sources:
        m = _LABEL_RE.match(s.get("heading") or "")
        if m and s.get("url"):
            by_label.setdefault(m[0], s)

    pattern = r"\[(S\d+(?:\s*,\s*S\d+)*)\]|\b(S\d+)\b"
    if by_label:
        labels = "|".join(map(re.escape, sorted(by_label, key=len, reverse=True)))
        pattern += rf"|(?<!\[)\b({labels})\b(?!\.?\d)"

    def cite(tag, near):
        """Markdown link for one source tag, to the page that best matches the nearby text."""
        s = by_tag[tag]
        head = re.sub(r"<[^>]+>|\*\*", "", s.get("heading") or "").strip() or s.get("source", "")
        hit = None if _LABEL_RE.match(head) else hit_by_tag.get(tag)
        url = _page_url(hit, near) or s.get("url")
        return f"[{head}]({url})" if url else head

    seen: dict[int, set] = {}

    def sub(m):
        """Replacement for one tag or label match; repeats within a paragraph become _DROP."""
        if by_label and m[3]:
            return f"[{m[3]}]({by_label[m[3]]['url']})"
        tags = [t for t in re.findall(r"S\d+", m[1] or m[2]) if t in by_tag]
        if not tags:
            return _DROP if m[1] else m[0]
        near = _sentence(answer, m.start(), m.end())
        given = seen.setdefault(answer.rfind("\n\n", 0, m.start()), set())
        cites = []
        for t in tags:
            c = cite(t, near)
            if c not in given:
                given.add(c)
                cites.append(c)
        return "(" + "; ".join(cites) + ")" if cites else _DROP

    answer = re.sub(rf"[ \t]*{_DROP}", "", re.sub(pattern, sub, answer))
    return _one_link_per_label(_merge_adjacent(_REPEATED_LINK_RE.sub(r"\1", _lift_from_math(answer))))


def _one_link_per_label(answer: str) -> str:
    """Within one citation group, only the first link with a given label stays.

    Chunks of one section share a heading, so their links read as the same citation repeated.
    """
    def keep_first(m):
        """The group with its repeated labels removed."""
        first: dict[str, str] = {}
        for link in re.findall(_LINK, m[1]):
            first.setdefault(link[:link.index("](")], link)
        return "(" + "; ".join(first.values()) + ")"
    return _GROUP_RE.sub(keep_first, answer)


def _merge_adjacent(answer: str) -> str:
    """Citations side by side, "(A)(B)" or "(A) (B)", become one: "(A; B)"."""
    while True:
        merged = _ADJACENT_RE.sub(r"(\1; \2)", answer)
        if merged == answer:
            return answer
        answer = merged


def _sentence(answer: str, start: int, end: int) -> str:
    """The sentence around a citation at answer[start:end], without the citation."""
    ends = [m.end() for m in _SENTENCE_END_RE.finditer(answer)]
    before = max((e for e in ends if e <= start), default=0)
    after = min((e for e in ends if e > end), default=len(answer))
    return answer[before:start] + answer[end:after]


def _page_url(hit, near: str) -> str | None:
    """Link to a later page of a chunk that spans pages, if the text near the citation matches that page best.

    Each page's part of the chunk scores the words it shares with the sentence; a word found in several
    parts counts less. Ties and the first page give None, so the caller keeps the chunk's own link.
    """
    starts = getattr(hit, "page_starts", None)
    words = set(_WORD_RE.findall(near.lower()))
    if not starts or not words:
        return None
    ends = [off for off, _ in starts[1:]] + [len(hit.text)]
    parts = [words & set(_WORD_RE.findall(hit.text[off:end].lower())) for (off, _), end in zip(starts, ends)]
    seen = {w: sum(w in p for p in parts) for w in words}
    scores = [sum(1 / seen[w] for w in p) for p in parts]
    best = max(range(len(parts)), key=lambda i: (scores[i], -i))
    return pdf_url(hit.source, starts[best][1], chunk=getattr(hit, "idx", None)) if best else None


def _lift_from_math(answer: str) -> str:
    """Move citation links out of display math to right after the block."""
    def lift(m):
        """The math block without its citation links, followed by those links."""
        links = [c.strip() for c in _CITE_IN_MATH_RE.findall(m[0])]
        return _CITE_IN_MATH_RE.sub("", m[0]) + " " + " ".join(links) if links else m[0]
    return _DISPLAY_MATH_RE.sub(lift, answer)


if __name__ == "__main__":
    src = [
        {"tag": "[S1]", "source": "MAT1/b.md", "heading": "Sætning 12.1.1", "url": pdf_url("MAT1/b.md", 230)},
        {"tag": "[S2]", "source": "x.qmd", "heading": "**Intro**", "url": pdf_url("x.qmd", None)},
    ]
    got = cite_headings("Se [S1] og S2 [S7]. Jf. (Sætning 12.1.1). Ikke Sætning 12.1.10.", src)
    assert got == ("Se ([Sætning 12.1.1](/notes/MAT1/b.pdf#page=230)) og (Intro). "
                   "Jf. ([Sætning 12.1.1](/notes/MAT1/b.pdf#page=230)). Ikke Sætning 12.1.10."), got
    assert cite_headings("x [S1, S2].", src) == "x ([Sætning 12.1.1](/notes/MAT1/b.pdf#page=230); Intro)."
    assert cite_headings("Ifølge Sætning 12.1.1 [S1] gælder", src) == (
        "Ifølge [Sætning 12.1.1](/notes/MAT1/b.pdf#page=230) gælder")
    # side by side: one parenthesis; a repeat in the same paragraph is dropped, a new paragraph cites again
    src2 = src[:1] + [{"tag": "[S2]", "source": "MAT1/b.md", "heading": "Sætning 12.1.2", "url": pdf_url("MAT1/b.md", 231)}]
    got = cite_headings("En egenværdi [S1][S2]. Den skalerer [S1].\n\nIgen [S1] [S2].", src2)
    assert got == ("En egenværdi ([Sætning 12.1.1](/notes/MAT1/b.pdf#page=230); [Sætning 12.1.2](/notes/MAT1/b.pdf#page=231)). "
                   "Den skalerer.\n\nIgen ([Sætning 12.1.1](/notes/MAT1/b.pdf#page=230); "
                   "[Sætning 12.1.2](/notes/MAT1/b.pdf#page=231))."), got
    got = cite_headings("Så\n\\[\n\\det(A)=\\det(B) [S1].\n\\]\nog \\[x\\]", src)
    assert got == ("Så\n\\[\n\\det(A)=\\det(B).\n\\] ([Sætning 12.1.1](/notes/MAT1/b.pdf#page=230))\nog \\[x\\]"), got
    # a chunk over pages 25-27: the citing sentence decides the page
    from types import SimpleNamespace
    text = "En mængde har elementer. Mængder skrives med tuborg. Det kartesiske produkt består af ordnede par."
    hit = SimpleNamespace(source="MAT1/b.md", text=text, page_starts=[[0, 25], [25, 26], [52, 27]])
    src = [{"tag": "[S1]", "source": "MAT1/b.md", "heading": "2.1 Mængder", "url": pdf_url("MAT1/b.md", 25, 300)}]
    got = cite_headings("Det kartesiske produkt er alle ordnede par [S1]. En mængde har elementer [S1].", src, [hit])
    assert got == ("Det kartesiske produkt er alle ordnede par ([2.1 Mængder](/notes/MAT1/b.pdf#page=27)). "
                   "En mængde har elementer ([2.1 Mængder](/notes/MAT1/b.pdf#page=25&view=FitH,260))."), got
    # the same chunk as a numbered block: always its start page
    src = [{"tag": "[S1]", "source": "MAT1/b.md", "heading": "Sætning 2.1.1", "url": pdf_url("MAT1/b.md", 25, 300)}]
    got = cite_headings("Det kartesiske produkt er alle ordnede par [S1].", src, [hit])
    assert got == "Det kartesiske produkt er alle ordnede par ([Sætning 2.1.1](/notes/MAT1/b.pdf#page=25&view=FitH,260)).", got
    assert pdf_url("MAT1/b.md", 25, 300, 0) == "/notes/MAT1/b.pdf#page=25&view=FitH,260&chunk=0"
    # chunks of one section share a heading: one link per label in a group, also when they are not side by side
    src3 = [
        {"tag": "[S1]", "source": "MAT1/b.md", "heading": "8.3 Ekstra", "url": pdf_url("MAT1/b.md", 150, None, 1)},
        {"tag": "[S2]", "source": "MAT1/b.md", "heading": "Sætning 8.3.7", "url": pdf_url("MAT1/b.md", 151, None, 2)},
        {"tag": "[S3]", "source": "MAT1/b.md", "heading": "8.3 Ekstra", "url": pdf_url("MAT1/b.md", 152, None, 3)},
    ]
    want = ("x ([8.3 Ekstra](/notes/MAT1/b.pdf#page=150&chunk=1); "
            "[Sætning 8.3.7](/notes/MAT1/b.pdf#page=151&chunk=2)).")
    assert cite_headings("x [S1, S2, S3].", src3) == want
    assert cite_headings("x [S1][S2][S3].", src3) == want
    print("ok")
