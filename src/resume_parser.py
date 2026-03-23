import io

from pdfminer.high_level import extract_text
from PyPDF2 import PdfReader


def parse_resume_pdf(uploaded_file) -> str:
    """
    Extract plain text from an uploaded PDF.

    Strategy:
    1) Try pdfminer.six (higher-quality for many PDFs)
    2) Fallback to PyPDF2 (quick extraction for simpler PDFs)
    """
    pdf_bytes = uploaded_file.getvalue()

    # 1) pdfminer.six
    try:
        text = extract_text(io.BytesIO(pdf_bytes)) or ""
        text = text.strip()
        if text:
            return text
    except Exception:
        # Fall back to PyPDF2
        pass

    # 2) PyPDF2 fallback
    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
        pages_text = []
        for page in reader.pages:
            pages_text.append(page.extract_text() or "")
        return "\n".join(pages_text).strip()
    except Exception as e:
        raise RuntimeError(f"PDF parsing failed: {e}") from e

