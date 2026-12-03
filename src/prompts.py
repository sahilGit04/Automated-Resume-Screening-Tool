"""Shared and task-specific language model prompts."""

SYSTEM_PROMPT = (
    "You are an assistant for technical recruiters. You analyze redacted resumes "
    "against a job description. You are factual, concise and neutral. You only use "
    "information present in the resume text, and you write 'not mentioned' when "
    "something is missing. You never infer or mention gender, age, nationality, "
    "religion, marital status or college prestige. You return only valid JSON that "
    "matches the requested schema."
)


def jd_requirements_prompt(job_description: str) -> str:
    """Ask for role requirements without adding or inferring qualifications."""
    return (
        "Extract the role title, must-have skills, nice-to-have skills, minimum "
        "experience in years, and key responsibilities from this job description. "
        "Use empty lists when a list is not stated and null when minimum experience "
        "is not stated. Do not invent requirements. Return JSON only.\n\n"
        f"JOB DESCRIPTION\n{job_description}"
    )


def candidate_analysis_prompt(
    job_description: str, resume_text: str, must_have_skills: list[str]
) -> str:
    """Ask for a concise assessment grounded only in the supplied resume."""
    return (
        "Assess the candidate against the job description. Write a two- or three-line "
        "summary, list evidence-based strengths and gaps versus must-have skills, "
        "choose Strong, Moderate, or Weak fit, and provide two or three short evidence "
        "snippets copied exactly from the resume. Do not paraphrase evidence snippets. "
        "Return JSON only.\n\n"
        f"MUST-HAVE SKILLS\n{must_have_skills}\n\n"
        f"JOB DESCRIPTION\n{job_description}\n\n"
        f"RESUME TEXT\n{resume_text}"
    )


def interview_questions_prompt(
    job_description: str, resume_text: str, gaps: list[str]
) -> str:
    """Ask for the required technical, gap, and behavioral questions."""
    return (
        "Write exactly three technical questions about skills evidenced in the resume, "
        "one question that explores a listed gap, and one behavioral question relevant "
        "to the role. Do not assume facts beyond the supplied text. Return JSON only.\n\n"
        f"GAPS\n{gaps}\n\nJOB DESCRIPTION\n{job_description}\n\n"
        f"RESUME TEXT\n{resume_text}"
    )
