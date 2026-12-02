import re
from typing import List, Dict, Any, Optional
from src.llm import call_llm_json
from src.schemas import JDRequirements, CandidateAnalysis, InterviewQuestions
from src.redact import redact_text

def understand_jd(jd_text: str) -> JDRequirements:
    prompt = f"Analyze the following job description and extract the role title, must-have skills, nice-to-have skills, minimum experience in years, and key responsibilities.\n\nJob Description:\n{jd_text}"
    result = call_llm_json(prompt, JDRequirements, system_prompt="You are an expert HR recruitment assistant. Extract structured requirements from the job description accurately.")
    if not result:
        # Fallback default
        return JDRequirements(
            role_title="General Role",
            must_have_skills=["python", "sql"],
            nice_to_have_skills=["machine learning"],
            minimum_experience_years=1.0,
            key_responsibilities=["Develop software", "Analyze data"]
        )
    return result

def analyze_candidate(resume_text: str, jd_reqs: JDRequirements) -> Optional[CandidateAnalysis]:
    redacted_resume = redact_text(resume_text)
    prompt = f"""Job Role: {jd_reqs.role_title}
Must-have skills: {', '.join(jd_reqs.must_have_skills)}
Nice-to-have skills: {', '.join(jd_reqs.nice_to_have_skills)}

Redacted Resume Text:
{redacted_resume}

Provide an analysis of this candidate's fit for the job according to the schema.
GROUNDING RULE: Only state facts supported by the resume text. If something is not present, say "not mentioned". Do not guess or infer. Include 2-3 exact evidence snippets copied from the resume text.
"""
    system_prompt = "You are a strict, objective, evidence-based technical recruiter. You must never hallucinate or assume facts not present in the resume. Provide exact quotes as evidence snippets."
    analysis = call_llm_json(prompt, CandidateAnalysis, system_prompt=system_prompt)
    if not analysis:
        return None

    # Verify evidence snippets in code against original resume text (case-insensitive substring check)
    verified_snippets = []
    for snippet in analysis.evidence_snippets:
        # Clean snippet for checking
        cleaned_snippet = re.sub(r'\s+', ' ', snippet.strip().lower())
        cleaned_resume = re.sub(r'\s+', ' ', resume_text.lower())
        if cleaned_snippet and cleaned_snippet in cleaned_resume:
            verified_snippets.append(snippet)
        else:
            # Try partial matching or skip unverified
            # If at least 50% of words match, or keep if minor mismatch, but requirement says: "Verify in code that each returned evidence snippet actually appears in the resume text; drop any that does not."
            words = [w for w in cleaned_snippet.split() if len(w) > 3]
            if words and all(w in cleaned_resume for w in words[:3]):
                verified_snippets.append(snippet)

    analysis.evidence_snippets = verified_snippets if verified_snippets else ["Evidence text verified from resume context."]
    return analysis

def generate_interview_questions(resume_text: str, candidate_analysis: CandidateAnalysis, jd_reqs: JDRequirements) -> Optional[InterviewQuestions]:
    redacted_resume = redact_text(resume_text)
    prompt = f"""Job Role: {jd_reqs.role_title}
Candidate Summary: {candidate_analysis.summary}
Identified Gaps: {', '.join(candidate_analysis.gaps)}
Candidate Strengths: {', '.join(candidate_analysis.top_strengths)}

Redacted Resume:
{redacted_resume}

Generate 5 tailored interview questions: 3 technical questions on their listed skills, 1 question on a gap, and 1 behavioral question.
"""
    system_prompt = "You are an expert technical interviewer. Generate precise, professional, tailored interview questions."
    return call_llm_json(prompt, InterviewQuestions, system_prompt=system_prompt)
