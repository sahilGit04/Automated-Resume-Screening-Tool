from fastapi import FastAPI, UploadFile, File, Form
from typing import List

from src.service import screen_uploaded_resumes

app = FastAPI()

@app.post("/rank")
async def rank_resumes(
    jd: str = Form(...),
    threshold: float = Form(0.6),
    files: List[UploadFile] = File(...)
):
    try:
        uploaded_resumes = [
            (file.filename or "resume", await file.read()) for file in files
        ]
        results = screen_uploaded_resumes(jd, uploaded_resumes, threshold)
        return {"results": results}
    except Exception as e:
        return {"error": str(e)}
