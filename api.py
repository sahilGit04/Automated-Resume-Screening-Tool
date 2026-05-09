from fastapi import FastAPI, UploadFile, File, Form
from typing import List
import tempfile
import os

from src.extractor import extract_text_from_pdf, extract_text_from_docx
from src.processor import clean_text
from src.scorer import score_resumes

app = FastAPI()

def process_file(file):
    suffix = file.filename.split(".")[-1]

    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{suffix}") as tmp:
        tmp.write(file.file.read())
        path = tmp.name

    if suffix == "pdf":
        text = extract_text_from_pdf(path)
    else:
        text = extract_text_from_docx(path)

    os.remove(path)
    return clean_text(text)

@app.post("/rank")
async def rank_resumes(
    jd: str = Form(...),
    threshold: float = Form(0.6),
    files: List[UploadFile] = File(...)
):
    names = []
    texts = []

    for file in files:
        try:
            text = process_file(file)
            names.append(file.filename)
            texts.append(text)
        except Exception as e:
            return {"error": str(e)}

    results = score_resumes(names, texts, jd.lower(), threshold)

    return {"results": results}