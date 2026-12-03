"""Validated structures returned by the language model."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    """Reject fields that are outside the requested response shape."""

    model_config = ConfigDict(extra="forbid")


class JDRequirements(StrictModel):
    """Structured hiring requirements extracted from a job description."""

    role_title: str
    must_have_skills: list[str]
    nice_to_have_skills: list[str]
    minimum_experience_years: float | None
    key_responsibilities: list[str]


class CandidateAnalysis(StrictModel):
    """Evidence-based summary of one candidate against a role."""

    summary: str = Field(description="A concise summary of two or three lines.")
    strengths: list[str]
    gaps_vs_must_haves: list[str]
    fit: Literal["Strong", "Moderate", "Weak"]
    evidence_snippets: list[str] = Field(min_length=2, max_length=3)


class InterviewQuestions(StrictModel):
    """Interview questions tailored to one candidate and role."""

    technical_questions: list[str] = Field(min_length=3, max_length=3)
    gap_question: str
    behavioral_question: str
