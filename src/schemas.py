from typing import List
from pydantic import BaseModel, Field

class JDRequirements(BaseModel):
    role_title: str = Field(..., description="Job role title")
    must_have_skills: List[str] = Field(..., description="List of essential/must-have skills")
    nice_to_have_skills: List[str] = Field(default=[], description="List of secondary/nice-to-have skills")
    minimum_experience_years: float = Field(0.0, description="Minimum years of experience required")
    key_responsibilities: List[str] = Field(default=[], description="Key job responsibilities")

class CandidateAnalysis(BaseModel):
    summary: str = Field(..., description="2-3 sentence summary of candidate fit")
    top_strengths: List[str] = Field(..., description="Top 3 candidate strengths")
    gaps: List[str] = Field(..., description="Identified gaps vs must-have skills")
    fit_recommendation: str = Field(..., description="Strong, Moderate, or Weak")
    evidence_snippets: List[str] = Field(..., description="Exact quotes from resume supporting the claims")

class InterviewQuestions(BaseModel):
    technical_questions: List[str] = Field(..., description="3 technical questions on listed skills")
    gap_question: str = Field(..., description="1 question addressing a skill gap")
    behavioral_question: str = Field(..., description="1 behavioral question")
