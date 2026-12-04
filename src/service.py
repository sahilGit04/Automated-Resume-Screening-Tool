"""Shared resume screening operations used by the API and UI."""

import hashlib
import json
from io import BytesIO
from pathlib import Path
from typing import Sequence

from src.extractor import extract_text_from_docx, extract_text_from_pdf
from src.config import get_setting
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
    demo_mode: bool = False,
) -> list[dict]:
    """Understand the job description, then rank uploaded resumes."""
    validate_uploads(uploaded_resumes)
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

    demo_bundle = _load_demo_bundle()
    resume_hashes = {
        filename: hashlib.sha256(content).hexdigest()
        for filename, content in uploaded_resumes
    }
    demo_candidates_by_hash = {
        candidate["resume_sha256"]: candidate
        for candidate in (demo_bundle or {}).get("candidates", {}).values()
    }
    demo_jd_hash = (demo_bundle or {}).get("job_description_sha256")
    current_jd_hash = hashlib.sha256(job_description.strip().encode("utf-8")).hexdigest()
    is_demo_set = bool(
        demo_bundle
        and current_jd_hash == demo_jd_hash
        and uploaded_resumes
        and all(digest in demo_candidates_by_hash for digest in resume_hashes.values())
    )
    if demo_mode and not is_demo_set:
        raise ValueError("Demo mode requires the bundled demo job description and resumes.")

    requirements = None
    understanding_warning = None
    requirements_source = None
    demo_fallback_all_candidates = False
    llm_client = LLMClient() if use_llm else None
    if use_llm:
        if demo_mode:
            requirements = JDRequirements.model_validate(demo_bundle["jd_requirements"])
            requirements_source = "Pre-generated demo analysis"
        else:
            try:
                requirements = llm_client.generate_json(
                    jd_requirements_prompt(job_description), JDRequirements
                )
            except Exception:
                requirements = None
            if requirements is None and is_demo_set:
                requirements = JDRequirements.model_validate(demo_bundle["jd_requirements"])
                requirements_source = "Pre-generated demo fallback"
                demo_fallback_all_candidates = True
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
        if requirements_source:
            result["JD Understanding Source"] = requirements_source
        if result.get("Decision") != "Shortlisted":
            continue
        if llm_client is None:
            result["AI Explanation Warning"] = "AI explanation unavailable."
            result["Interview Questions Warning"] = "Interview questions unavailable."
            continue

        resume_index = names.index(result["Resume"])
        redacted_text = redact_resume(texts[resume_index])
        resume_hash = resume_hashes[result["Resume"]]
        pregenerated = demo_candidates_by_hash.get(resume_hash)
        must_haves = requirements.must_have_skills if requirements else []
        used_pregenerated_analysis = demo_mode or demo_fallback_all_candidates
        if used_pregenerated_analysis:
            analysis = _demo_candidate_analysis(pregenerated, redacted_text)
            if analysis is not None:
                result["AI Analysis Source"] = (
                    "Pre-generated demo analysis"
                    if demo_mode
                    else "Pre-generated demo fallback"
                )
        else:
            try:
                analysis = llm_client.generate_json(
                    candidate_analysis_prompt(job_description, redacted_text, must_haves),
                    CandidateAnalysis,
                )
            except Exception:
                analysis = None
            if analysis is None and pregenerated is not None and is_demo_set:
                analysis = _demo_candidate_analysis(pregenerated, redacted_text)
                if analysis is not None:
                    result["AI Analysis Source"] = "Pre-generated demo fallback"
                    used_pregenerated_analysis = True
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
        if used_pregenerated_analysis:
            questions = _demo_interview_questions(pregenerated)
            if questions is not None:
                result["Interview Questions Source"] = (
                    "Pre-generated demo analysis"
                    if demo_mode
                    else "Pre-generated demo fallback"
                )
        else:
            try:
                questions = llm_client.generate_json(
                    interview_questions_prompt(job_description, redacted_text, gaps),
                    InterviewQuestions,
                )
            except Exception:
                questions = None
            if questions is None and pregenerated is not None and is_demo_set:
                questions = _demo_interview_questions(pregenerated)
                if questions is not None:
                    result["Interview Questions Source"] = "Pre-generated demo fallback"
        if questions is None:
            result["Interview Questions Warning"] = "Interview questions unavailable."
        else:
            result["Interview Questions"] = questions.model_dump()
    return results


def _load_demo_bundle() -> dict | None:
    """Load the checked-in offline analysis bundle when it is available."""
    bundle_path = Path(__file__).resolve().parents[1] / "sample_resumes" / "demo_analysis.json"
    try:
        return json.loads(bundle_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _demo_candidate_analysis(payload: dict | None, resume_text: str):
    """Validate pre-generated analysis and verify its evidence before use."""
    if not payload:
        return None
    try:
        analysis = CandidateAnalysis.model_validate(payload["analysis"])
    except (KeyError, ValueError):
        return None
    analysis.evidence_snippets = verify_evidence_snippets(
        analysis.evidence_snippets, resume_text
    )
    return analysis


def _demo_interview_questions(payload: dict | None):
    """Validate stored interview questions before displaying them."""
    if not payload:
        return None
    try:
        return InterviewQuestions.model_validate(payload["interview_questions"])
    except (KeyError, ValueError):
        return None


def validate_uploads(uploaded_resumes: Sequence[tuple[str, bytes]]) -> None:
    """Enforce configurable file count, size, and extension limits."""
    max_files, max_bytes = upload_limits()
    if len(uploaded_resumes) > max_files:
        raise ValueError(f"Upload at most {max_files} resumes per screening run.")

    for filename, content in uploaded_resumes:
        if filename.rsplit(".", 1)[-1].lower() not in {"pdf", "docx"}:
            raise ValueError(f"Unsupported resume format: {filename}. Upload PDF or DOCX files.")
        if len(content) > max_bytes:
            max_file_mb = max_bytes // (1024 * 1024)
            raise ValueError(f"{filename} exceeds the {max_file_mb} MB per-file limit.")


def upload_limits() -> tuple[int, int]:
    """Return the configured maximum count and per-file size in bytes."""
    max_files = _positive_int_setting("MAX_FILES_PER_RUN", 20)
    max_bytes = _positive_int_setting("MAX_FILE_MB", 5) * 1024 * 1024
    return max_files, max_bytes


def _positive_int_setting(name: str, default: int) -> int:
    """Read a positive integer setting with a safe default."""
    try:
        return max(1, int(get_setting(name, default)))
    except (TypeError, ValueError):
        return default
