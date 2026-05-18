import fitz


def extract_text_from_bytes(data: bytes) -> str:
    """Extract plain text from PDF bytes using PyMuPDF (fitz)."""
    doc = fitz.open(stream=data, filetype="pdf")
    out = []
    for page in doc:
        out.append(page.get_text())
    return "\n".join(out)
