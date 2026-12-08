from typing import BinaryIO

import pdfplumber
import docx


def extract_text_from_pdf(file_path: str | BinaryIO):
    """Return text extracted from every page in a PDF file or stream."""
    text = ""
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            text += page.extract_text() or ""
    return text

def extract_text_from_docx(file_path: str | BinaryIO):
    """Return paragraph text extracted from a DOCX file or stream."""
    doc = docx.Document(file_path)
    return " ".join([p.text for p in doc.paragraphs])
