"""Shared resume screening operations used by the API and UI."""

from io import BytesIO
from typing import Sequence

from src.extractor import extract_text_from_docx, extract_text_from_pdf
from src.processor import clean_text
from src.scorer import score_resumes


def screen_uploaded_resumes(
    job_description: str,
    uploaded_resumes: Sequence[tuple[str, bytes]],
    threshold: float = 0.6,
) -> list[dict]:
    """Extract uploaded resumes in memory and return their ranked results."""
    names: list[str] = []
    texts: list[str] = []

    for filename, content in uploaded_resumes:
        suffix = filename.split(".")[-1]
        stream = BytesIO(content)

        if suffix == "pdf":
            text = extract_text_from_pdf(stream)
        else:
            text = extract_text_from_docx(stream)

        names.append(filename)
        texts.append(clean_text(text))

    return score_resumes(names, texts, job_description.lower(), threshold)
