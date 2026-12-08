"""Mocked coverage for the optional AI screening paths."""

import os
from unittest.mock import Mock, patch

import numpy as np
import pytest
from pydantic import ValidationError

from src.client import run_screening
from src.redact import redact_resume, verify_evidence_snippets
from src.scorer import score_resumes
from src.schemas import CandidateAnalysis, JDRequirements


def test_schemas_accept_valid_data_and_reject_invalid_data():
    """Accept valid requirement data and reject malformed candidate output."""
    requirements = JDRequirements(
        role_title="Data Analyst",
        must_have_skills=["Python"],
        nice_to_have_skills=[],
        minimum_experience_years=2,
        key_responsibilities=["Analyze data"],
    )
    assert requirements.role_title == "Data Analyst"

    with pytest.raises(ValidationError):
        CandidateAnalysis(
            summary="Too little evidence.",
            strengths=[],
            gaps_vs_must_haves=[],
            fit="Excellent",
            evidence_snippets=["only one"],
        )


def test_service_returns_baseline_results_when_llm_fails():
    """Keep numeric screening available when structured LLM calls fail."""
    failed_llm = Mock()
    failed_llm.generate_json.return_value = None
    baseline = [{
        "Resume": "candidate.pdf",
        "Score": 0.72,
        "Decision": "Shortlisted",
        "Missing Skills": "SQL",
    }]
    with (
        patch("src.service.LLMClient", return_value=failed_llm),
        patch("src.service.extract_text_from_pdf", return_value="Python data analysis experience"),
        patch("src.service.score_resumes", return_value=baseline),
    ):
        from src.service import screen_uploaded_resumes

        results = screen_uploaded_resumes(
            "Data analyst Python SQL", [("candidate.pdf", b"not a real PDF")]
        )

    assert results[0]["Score"] == 0.72
    assert results[0]["JD Understanding Warning"]
    assert results[0]["AI Explanation Warning"] == "AI explanation unavailable."
    assert results[0]["Interview Questions Warning"] == "Interview questions unavailable."


def test_embedding_api_failure_falls_back_to_tfidf():
    """Use TF-IDF semantic similarity when the embedding API is rate-limited."""
    class QuotaError(Exception):
        status_code = 429

    settings = {"EMBEDDING_BACKEND": "api", "EMBEDDING_MODEL": "test-model"}
    fallback = np.array([[0.4], [0.8]])
    with (
        patch("src.semantic.get_setting", side_effect=lambda key, default=None: settings.get(key, default)),
        patch("src.semantic._api_similarity", side_effect=QuotaError("quota")),
        patch("src.semantic._tfidf_fallback", return_value=fallback) as tfidf,
    ):
        from src.semantic import embedding_similarity, get_embedding_warning

        actual = embedding_similarity(["Python analyst", "SQL analyst"], "Python SQL")

    np.testing.assert_array_equal(actual, fallback)
    tfidf.assert_called_once()
    assert "quota or rate limit" in get_embedding_warning()


def test_redaction_removes_email_and_phone():
    """Remove common contact details before candidate text reaches an LLM."""
    redacted = redact_resume(
        "Alex Example\nEmail: alex@example.com\nPhone: +1 (415) 555-0199\nPython analyst"
    )
    assert "alex@example.com" not in redacted
    assert "415) 555-0199" not in redacted
    assert "[REDACTED EMAIL]" in redacted
    assert "[REDACTED PHONE]" in redacted


def test_evidence_verification_keeps_only_exact_resume_quotes():
    """Keep unique evidence excerpts only when they occur in the resume."""
    resume = "Built Python reports for weekly sales."
    assert verify_evidence_snippets(
        ["Built Python reports", "invented project", "Built Python reports"], resume
    ) == ["Built Python reports"]


def test_backend_url_routes_over_mocked_http():
    """Send inline candidate content to the configured HTTP backend."""
    response = Mock()
    response.json.return_value = {"results": [{"Resume": "remote.pdf"}]}
    with (
        patch.dict(os.environ, {"BACKEND_URL": "http://screening.test/"}),
        patch("src.client.requests.post", return_value=response) as post,
        patch("src.service.screen_uploaded_resumes") as local_service,
    ):
        results = run_screening(
            "Data role", [("candidate.pdf", b"inline PDF bytes")], use_llm=False
        )

    assert results == [{"Resume": "remote.pdf"}]
    local_service.assert_not_called()
    args, kwargs = post.call_args
    assert args[0] == "http://screening.test/analyze"
    assert kwargs["data"]["analyze_jd"] is False
    response.raise_for_status.assert_called_once()


def test_empty_backend_url_uses_in_process_service():
    """Use the shared local service when no HTTP backend is configured."""
    expected = [{"Resume": "local.pdf"}]
    with (
        patch.dict(os.environ, {"BACKEND_URL": ""}),
        patch("src.client.requests.post") as post,
        patch("src.service.screen_uploaded_resumes", return_value=expected) as local_service,
    ):
        results = run_screening("Data role", [("candidate.pdf", b"pdf")])

    assert results == expected
    post.assert_not_called()
    local_service.assert_called_once_with(
        "Data role",
        [("candidate.pdf", b"pdf")],
        use_llm=True,
        top_k=5,
    )


def test_weak_best_of_four_stays_below_cutoff_and_keeps_same_score_alone():
    """Keep a weak top-ranked profile out and preserve its score across batch sizes."""
    jd = "Python SQL pandas machine learning statistics"
    resumes = [
        "Five years experience. Python support projects and education."
        " Customer service, troubleshooting, and documentation.",
        "Retail sales and customer service.",
        "Warehouse operations and inventory.",
        "Office administration and scheduling.",
    ]

    def embedding_scores(candidate_texts, _job_description):
        """Return stable test vectors, with the weak profile most similar."""
        return np.array([[0.1 if "Python" in text else 0.02] for text in candidate_texts])

    with (
        patch("src.scorer.MIN_SCORE", 0.35),
        patch("src.scorer.embedding_similarity", side_effect=embedding_scores),
    ):
        alone = score_resumes(["weak.pdf"], [resumes[0]], jd)
        batch = score_resumes([f"resume_{i}.pdf" for i in range(4)], resumes, jd)

    weak_result = next(result for result in batch if result["Resume"] == "resume_0.pdf")
    assert batch[0]["Resume"] == "resume_0.pdf"
    assert weak_result["Score"] < 0.35
    assert weak_result["Decision"] == "Below minimum score"
    assert weak_result["Score"] == alone[0]["Score"]


def test_strong_resume_above_cutoff_is_shortlisted():
    """Shortlist a profile with strong skill, experience, and section evidence."""
    resume = (
        "Five years experience with Python, SQL, pandas, machine learning, and "
        "statistics. Projects and education include analytics work."
    )
    with (
        patch("src.scorer.MIN_SCORE", 0.35),
        patch("src.scorer.embedding_similarity", return_value=np.array([[0.5]])),
    ):
        results = score_resumes(
            ["strong.pdf"], [resume],
            "Python SQL pandas machine learning statistics",
        )

    assert results[0]["Score"] >= 0.35
    assert results[0]["Decision"] == "Shortlisted"


def test_no_qualifying_resumes_produces_empty_shortlist():
    """Return no shortlisted candidate when every fixed score misses the cutoff."""
    resumes = ["Retail sales." for _ in range(4)]
    with (
        patch("src.scorer.MIN_SCORE", 0.35),
        patch("src.scorer.embedding_similarity", return_value=np.zeros((4, 1))),
    ):
        results = score_resumes(
            [f"weak_{index}.pdf" for index in range(4)],
            resumes,
            "Python SQL pandas machine learning statistics",
        )

    assert not [result for result in results if result["Decision"] == "Shortlisted"]
    assert all(result["Decision"] == "Below minimum score" for result in results)
