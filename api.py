from fastapi import FastAPI, UploadFile, File, Form, HTTPException, status
from typing import List, Optional
import tempfile
import os

from src.extractor import extract_text_from_pdf, extract_text_from_docx
from src.processor import clean_text
from src.scorer import score_resumes
from src.analyzer import understand_jd, analyze_candidate, generate_interview_questions

app = FastAPI(title="GenAI Automated Resume Screening API", version="2.0.0")

MAX_FILE_SIZE = 5 * 1024 * 1024  # 5 MB
MAX_FILES = 20

def process_file(file: UploadFile) -> str:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Invalid file name")

    suffix = file.filename.split(".")[-1].lower()
    if suffix not in ["pdf", "docx"]:
        raise HTTPException(status_code=400, detail=f"Unsupported file format .{suffix}. Only PDF and DOCX are allowed.")

    content = file.file.read()
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(status_code=400, detail=f"File {file.filename} exceeds 5MB size limit.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{suffix}") as tmp:
        tmp.write(content)
        path = tmp.name

    try:
        if suffix == "pdf":
            text = extract_text_from_pdf(path)
        else:
            text = extract_text_from_docx(path)
    finally:
        if os.path.exists(path):
            os.remove(path)

    return text

@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "GenAI Resume Screening API"}

@app.post("/rank")
async def rank_resumes_endpoint(
    jd: str = Form(...),
    threshold: float = Form(0.5),
    use_ai_jd: bool = Form(True),
    files: List[UploadFile] = File(...)
):
    if len(files) > MAX_FILES:
        raise HTTPException(status_code=400, detail=f"Too many files. Maximum allowed is {MAX_FILES}.")

    names = []
    texts = []

    for file in files:
        text = process_file(file)
        names.append(file.filename)
        texts.append(text)

    try:
        results = score_resumes(names, texts, jd, threshold=threshold, use_ai_jd=use_ai_jd)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Scoring error: {str(e)}")

    return {"results": results}

@app.post("/analyze")
async def analyze_resumes_endpoint(
    jd: str = Form(...),
    threshold: float = Form(0.5),
    top_k: int = Form(5),
    files: List[UploadFile] = File(...)
):
    if len(files) > MAX_FILES:
        raise HTTPException(status_code=400, detail=f"Too many files. Maximum allowed is {MAX_FILES}.")

    names = []
    texts = []

    for file in files:
        text = process_file(file)
        names.append(file.filename)
        texts.append(text)

    try:
        # 1. Run baseline ranking with JD understanding
        results = score_resumes(names, texts, jd, threshold=threshold, use_ai_jd=True)
        jd_reqs = understand_jd(jd)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Baseline processing error: {str(e)}")

    # 2. Run LLM analysis for top-K candidates
    enriched_results = []
    for i, res in enumerate(results):
        candidate_data = res.copy()
        if i < top_k:
            # Find matching original text
            orig_text = texts[names.index(res["Resume"])]
            analysis = analyze_candidate(orig_text, jd_reqs)
            if analysis:
                candidate_data["AI_Analysis"] = analysis.model_dump()
                questions = generate_interview_questions(orig_text, analysis, jd_reqs)
                if questions:
                    candidate_data["Interview_Questions"] = questions.model_dump()
                else:
                    candidate_data["Interview_Questions"] = None
            else:
                candidate_data["AI_Analysis"] = {"summary": "AI analysis unavailable", "top_strengths": [], "gaps": [], "fit_recommendation": "Moderate", "evidence_snippets": []}
                candidate_data["Interview_Questions"] = None
        else:
            candidate_data["AI_Analysis"] = None
            candidate_data["Interview_Questions"] = None

        enriched_results.append(candidate_data)

    return {"results": enriched_results, "jd_requirements": jd_reqs.model_dump()}
