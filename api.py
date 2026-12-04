from fastapi import FastAPI, UploadFile, File, Form
from typing import List

from src.service import screen_uploaded_resumes
from src.scorer import SHORTLIST_SIZE

app = FastAPI()

@app.post("/rank")
async def rank_resumes(
    jd: str = Form(...),
    top_k: int = Form(SHORTLIST_SIZE),
    analyze_jd: bool = Form(True),
    files: List[UploadFile] = File(...)
):
    try:
        uploaded_resumes = [
            (file.filename or "resume", await file.read()) for file in files
        ]
        results = screen_uploaded_resumes(
            jd, uploaded_resumes, use_llm=analyze_jd, top_k=top_k
        )
        return {"results": results}
    except Exception as e:
        return {"error": str(e)}
