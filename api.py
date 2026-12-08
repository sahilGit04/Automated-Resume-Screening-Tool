from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from src.scorer import SHORTLIST_SIZE
from src.schemas import HealthResponse, ScreeningRequest, ScreeningResponse
from src.service import screen_uploaded_resumes, upload_limits, validate_uploads

app = FastAPI(
    title="AI-Powered Resume Screening System",
    description="API for AI-powered resume screening with NLP and GenAI analysis.",
)

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Return a small response confirming the API process is running."""
    return HealthResponse(status="ok")


@app.post("/rank", response_model=ScreeningResponse)
@app.post("/analyze", response_model=ScreeningResponse)
async def rank_resumes(
    jd: str = Form(...),
    top_k: int = Form(SHORTLIST_SIZE),
    analyze_jd: bool = Form(True),
    files: list[UploadFile] = File(...),
):
    """Validate uploaded resumes, run screening, and return ranked results."""
    try:
        request = ScreeningRequest(jd=jd, top_k=top_k, analyze_jd=analyze_jd)
        max_files, max_file_bytes = upload_limits()
        if len(files) > max_files:
            raise ValueError(f"Upload at most {max_files} resumes per screening run.")
        filenames = [(file.filename or "resume") for file in files]
        validate_uploads([(filename, b"") for filename in filenames])
        uploaded_resumes = []
        for filename, file in zip(filenames, files):
            content = await file.read(max_file_bytes + 1)
            uploaded_resumes.append((filename, content))
        validate_uploads(uploaded_resumes)
        results = screen_uploaded_resumes(
            request.jd,
            uploaded_resumes,
            use_llm=request.analyze_jd,
            top_k=request.top_k,
        )
        return ScreeningResponse(results=results)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=500, detail="Resume screening failed.") from error
