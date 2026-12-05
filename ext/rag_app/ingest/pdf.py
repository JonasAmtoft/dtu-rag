"""PDF -> Markdown conversion via the `marker` library.

`marker` is imported only when a PDF is converted, so ingest without PDFs
neither pays its model-loading cost nor requires the dependency.
"""

from pathlib import Path

_converter = None


def _get_converter():
    """Return the shared marker PdfConverter, loading its models on first use."""
    global _converter
    if _converter is None:
        from marker.converters.pdf import PdfConverter
        from marker.models import create_model_dict

        _converter = PdfConverter(artifact_dict=create_model_dict())
    return _converter


def add_positions(pdf_path: Path, chunks: list[dict]) -> None:
    """Set chunk["y"], the top of the chunk's first words on its PDF page, for citation links."""
    import re
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(pdf_path))
    for c in chunks:
        if not c.get("page") or c["page"] > len(pdf):
            continue
        m = re.search(r"[^\W\d_][^\W\d_ ,]*(?: [^\W\d_,]+){3}", re.sub(r"\$[^$]*\$|[*#]", " ", c["text"]))
        if not m:
            continue
        page = pdf[c["page"] - 1]
        tp = page.get_textpage()
        words = m[0].split()
        for phrase in (" ".join(words), " ".join(words[:2])):
            hit = tp.search(phrase).get_next()
            if hit:
                c["y"] = round(page.get_height() - tp.get_charbox(hit[0])[3])
                break
        tp.close()
    pdf.close()


def convert_pdf_to_markdown(path: Path) -> str:
    """Convert a PDF to Markdown text with marker."""
    from marker.output import text_from_rendered

    rendered = _get_converter()(str(path))
    text, _, _ = text_from_rendered(rendered)
    return text
