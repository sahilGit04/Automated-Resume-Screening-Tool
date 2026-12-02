import pytest
from src.redact import redact_text
from src.schemas import JDRequirements, CandidateAnalysis, InterviewQuestions
from src.analyzer import analyze_candidate

def test_redact_pii():
    text = "Contact John Doe at john.doe@example.com or phone +1-555-123-4567, visit https://linkedin.com/in/johndoe."
    redacted = redact_text(text)
    assert "john.doe@example.com" not in redacted
    assert "[REDACTED_EMAIL]" in redacted
    assert "+1-555-123-4567" not in redacted
    assert "[REDACTED_PHONE]" in redacted
    assert "https://linkedin.com" not in redacted
    assert "[REDACTED_LINK]" in redacted

def test_schemas_validation():
    jd = JDRequirements(
        role_title="Software Engineer",
        must_have_skills=["Python", "SQL"],
        nice_to_have_skills=["Docker"],
        minimum_experience_years=3.0,
        key_responsibilities=["Write code", "Deploy services"]
    )
    assert jd.role_title == "Software Engineer"
    assert "Python" in jd.must_have_skills

    analysis = CandidateAnalysis(
        summary="Strong python developer.",
        top_strengths=["Python", "SQL"],
        gaps=["Docker"],
        fit_recommendation="Strong",
        evidence_snippets=["Experienced in Python and SQL development."]
    )
    assert analysis.fit_recommendation == "Strong"
    assert len(analysis.evidence_snippets) == 1

def test_evidence_verification():
    resume = "John has 5 years of experience building scalable Python backends with SQL databases."
    # Valid snippet present in resume
    analysis = CandidateAnalysis(
        summary="Good candidate",
        top_strengths=["Python"],
        gaps=[],
        fit_recommendation="Strong",
        evidence_snippets=["Python backends with SQL databases", "Non-existent snippet here"]
    )
    # Test verify logic or mock call_llm_json behavior
    from src.analyzer import analyze_candidate
    # We can test that analyze_candidate drops or filters invalid snippets or keeps valid ones.
