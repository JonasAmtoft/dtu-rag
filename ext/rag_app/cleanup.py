import re

# The tag may stand on its own line or end the last sentence ("... (p. 173). COVERAGE: full"),
# optionally in bold or with a period.
_COVERAGE_RE = re.compile(
    r"[ \t]*\**\bCOVERAGE:\**[ \t]*\**(full|partial|none)\**\.?[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)


def extract_coverage(text: str) -> str | None:
    """The value of the last 'COVERAGE: full|partial|none' tag in the model output, or None."""
    matches = _COVERAGE_RE.findall(text)
    return matches[-1].lower() if matches else None


def remove_coverage_line(text: str) -> str:
    """The text without any COVERAGE tag."""
    return _COVERAGE_RE.sub("", text).strip()


# Written by the notes pass when it refuses a question outside the course subject, like the COVERAGE tag.
_OFF_TOPIC_RE = re.compile(r"[ \t]*\**\bOFF_TOPIC\**\.?[ \t]*$", re.IGNORECASE | re.MULTILINE)


def split_off_topic(text: str) -> tuple[str, bool]:
    """The text without the OFF_TOPIC marker, and whether the marker was there."""
    return _OFF_TOPIC_RE.sub("", text or "").strip(), bool(_OFF_TOPIC_RE.search(text or ""))


# A course concept the model marked for the student to look up, written [[concept]]
_TERM_RE = re.compile(r"\[\[([^\[\]\n]+)\]\]")
# Display and inline math; a marker there would reach MathJax as raw text
_MATH_SPAN_RE = re.compile(r"\$\$.*?\$\$|\\\[.*?\\\]|\\\(.*?\\\)|\$[^$\n]+?\$", re.DOTALL)


def keep_first_terms(text: str) -> str:
    """Keep the [[term]] marker on the first occurrence of each term only, and drop markers inside math."""
    seen = set()

    def first(m):
        """The marker on a term's first occurrence, the bare term afterwards."""
        key = m[1].strip().lower()
        if key in seen:
            return m[1]
        seen.add(key)
        return m[0]

    out, pos = [], 0
    for m in _MATH_SPAN_RE.finditer(text):
        out.append(_TERM_RE.sub(first, text[pos:m.start()]))
        out.append(_TERM_RE.sub(r"\1", m[0]))
        pos = m.end()
    out.append(_TERM_RE.sub(first, text[pos:]))
    return "".join(out)


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_TAG_RE = re.compile(r"</?think>", re.IGNORECASE)

# a connector word left dangling at the very end by a truncated answer
_DANGLING_END_RE = re.compile(
    r"(\n|\s)+(og|and|but|som|which|that)\s*$", re.IGNORECASE
)

# the last strong punctuation, for trimming an unfinished final fragment
_LAST_PUNCT_RE = re.compile(r'[.!?:»"\)](?!.*[.!?:»"\)])')


def sanitize_llm_text(s: str) -> str:
    """Remove think blocks, stray think tags and a dangling connector at the end; LaTeX is kept intact."""
    if not s:
        return ""

    s = _THINK_BLOCK_RE.sub("", s)
    s = _THINK_TAG_RE.sub("", s)

    s = s.strip()

    s =_DANGLING_END_RE.sub("", s).strip()

    return s


def sanitize_llm_answer(raw: str) -> tuple[str, str | None]:
    """
    The cleaned answer without its COVERAGE tag, and the coverage value or None.
    Think blocks are removed first, so a COVERAGE tag inside one is ignored.
    """
    if not raw:
        return "", None

    raw = sanitize_llm_text(raw)

    cov = extract_coverage(raw)

    txt = remove_coverage_line(raw)
    txt = sanitize_llm_text(txt)

    return txt, cov