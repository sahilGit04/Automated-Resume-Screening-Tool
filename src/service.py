"""Shared resume screening operations used by the API and UI."""

from io import BytesIO
from typing import Sequence

from src.extractor import extract_text_from_docx, extract_text_from_pdf
from src.llm import LLMClient
from src.processor import clean_text
from src.prompts import (
    candidate_analysis_prompt,
    interview_questions_prompt,
    jd_requirements_prompt,
)
from src.redact import redact_resume, verify_evidence_snippets
from src.scorer import SHORTLIST_SIZE, score_resumes
from src.schemas import CandidateAnalysis, InterviewQuestions, JDRequirements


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
        texts.append(text)

    requirements = None
    understanding_warning = None
    llm_client = LLMClient() if use_llm else None
    if use_llm:
        try:
            requirements = llm_client.generate_json(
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
        [clean_text(text) for text in texts],
        job_description.lower(),
        top_n=top_k,
        jd_requirements=requirements,
    )
    for result in results:
        if understanding_warning:
            result["JD Understanding Warning"] = understanding_warning
        if result.get("Decision") != "Shortlisted":
            continue
        if llm_client is None:
            result["AI Explanation Warning"] = "AI explanation unavailable."
            result["Interview Questions Warning"] = "Interview questions unavailable."
            continue

        resume_index = names.index(result["Resume"])
        redacted_text = redact_resume(texts[resume_index])
        must_haves = requirements.must_have_skills if requirements else []
        try:
            analysis = llm_client.generate_json(
                candidate_analysis_prompt(job_description, redacted_text, must_haves),
                CandidateAnalysis,
            )
        except Exception:
            analysis = None
        if analysis is None:
            result["AI Explanation Warning"] = "AI explanation unavailable."
        else:
            insights = analysis.model_dump()
            insights["evidence_snippets"] = verify_evidence_snippets(
                analysis.evidence_snippets, redacted_text
            )
            result["AI Analysis"] = insights

        gaps = (
            analysis.gaps_vs_must_haves
            if analysis is not None
            else [skill.strip() for skill in result.get("Missing Skills", "").split(",") if skill.strip()]
        )
        if not gaps:
            gaps = ["No specific must-have gap was detected; clarify depth of experience in a relevant skill."]
        try:
            questions = llm_client.generate_json(
                interview_questions_prompt(job_description, redacted_text, gaps),
                InterviewQuestions,
            )
        except Exception:
            questions = None
        if questions is None:
            result["Interview Questions Warning"] = "Interview questions unavailable."
        else:
            result["Interview Questions"] = questions.model_dump()
    return results
