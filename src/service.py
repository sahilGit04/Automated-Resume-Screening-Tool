"""Shared resume screening operations used by the API and UI."""

from io import BytesIO
from typing import Sequence

from src.extractor import extract_text_from_docx, extract_text_from_pdf
from src.llm import LLMClient
from src.processor import clean_text
from src.prompts import jd_requirements_prompt
from src.scorer import SHORTLIST_SIZE, score_resumes
from src.schemas import JDRequirements


def screen_uploaded_resumes(
    job_description: str,
    uploaded_resumes: Sequence[tuple[str, bytes]],
    use_llm: bool = True,
    top_k: int = SHORTLIST_SIZE,
) -> list[dict]:
    """Understand the job description, then rank uploaded resumes."""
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

    requirements = None
    understanding_warning = None
    if use_llm:
        try:
            requirements = LLMClient().generate_json(
                jd_requirements_prompt(job_description), JDRequirements
            )
        except Exception:
            requirements = None
        if requirements is None:
            understanding_warning = (
                "AI job-description analysis is unavailable; baseline skill "
                "matching is being used."
            )

    results = score_resumes(
        names,
        texts,
        job_description.lower(),
        top_n=top_k,
        jd_requirements=requirements,
    )
    if understanding_warning:
        for result in results:
            result["JD Understanding Warning"] = understanding_warning
    return results
