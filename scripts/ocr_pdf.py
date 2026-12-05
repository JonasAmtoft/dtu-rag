"""OCR a PDF page by page with LightOnOCR and write a .md file.

Usage: python scripts/ocr_pdf.py book.pdf out.md [start_page]
"""

import base64, io, os, re, sys
import pypdfium2 as pdfium
import requests

from run_exercises import _read_env

_ENV = _read_env()
URL = _ENV["OCR_URL"]
# the server requires mTLS: a client cert and key, and its own CA
CERT = (_ENV["OCR_CERT"], _ENV["OCR_KEY"])
CA = _ENV["OCR_CA"]

def page_jpeg(page, longest=1540):
    """Render a PDF page to a base64 JPEG whose longest side is `longest` pixels."""
    w, h = page.get_size()
    img = page.render(scale=longest / max(w, h)).to_pil().convert("RGB")
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()

def ocr(b64):
    """Return the OCR model's Markdown for a base64 JPEG page."""
    r = requests.post(URL, timeout=300, cert=CERT, verify=CA, json={
        "model": "lightonocr",
        "temperature": 0,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}]}],
    })
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]

# running header (chapter openings always have a #), page number (arabic or roman)
HEADER = re.compile(r"^Kapitel [\dA-Z]+\b.*\n?|^(?:\d{1,3}|[ivx]{1,5})[ \t]*$\n?", re.M)
BLOCK = re.compile(r"^(?:> *)?(?:#+ *|\*\*)((?:Definition|Eksempel|Sætning|Lemma|Korollar|Proposition|Algoritme|Bemærkning)"
                   r" \d+(?:\.\d+)*)\**[ \t]*(.*?)[ \t]*(?:\*\*)?[ \t]*$", re.M)
LEFTSUB = re.compile(r"(^|[^_{}\w\\])\\(beta|gamma|delta|epsilon|varepsilon)('?)\s*\[", re.M)  # \gamma[L]_\beta -> {}_{\gamma}[L]_\beta

def clean(md):
    """Drop running headers and page numbers, fix left subscripts and turn numbered blocks into ### headings."""
    md = HEADER.sub("", md)
    md = LEFTSUB.sub(r"\1{}_{\\\2\3}[", md)
    return BLOCK.sub(lambda m: f"### {m[1]} {m[2]}".rstrip(), md)

assert clean("Kapitel 4 $\\|$ 4.3 MODULUS 63\n\n63\n\n**Eksempel 4.3.1**\n\n## Lemma 4.2.1\n\nx = 12") == \
    "\n\n### Eksempel 4.3.1\n\n### Lemma 4.2.1\n\nx = 12"
assert clean("Kapitel A STIKORDSLISTE\nvi\n**Algoritme 2** for $f$\n> **Bemærkning 7.1.1**  \n$\\gamma[L]_\\beta$") == \
    "### Algoritme 2 for $f$\n### Bemærkning 7.1.1\n${}_{\\gamma}[L]_\\beta$"

src, out = sys.argv[1], sys.argv[2]
start = int(sys.argv[3]) if len(sys.argv) > 3 else 1  # resume: append from this page
pdf = pdfium.PdfDocument(src)
with open(out, "a" if start > 1 else "w", encoding="utf-8") as f:
    for i, page in enumerate(pdf, 1):
        if i < start:
            continue
        print(f"page {i}/{len(pdf)}", flush=True)
        f.write(f"<!-- page {i} -->\n{clean(ocr(page_jpeg(page)))}\n\n")
