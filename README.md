# Automated Resume Screening System

A local recruiter-assistance app that ranks PDF and DOCX resumes against a job description. It combines text similarity, skill matches, experience signals, and optional structured LLM analysis.

## Features

- Hybrid resume ranking with TF-IDF, semantic embeddings, skills, experience, and resume sections.
- Optional structured job-description understanding and candidate analysis.
- Top-five candidate summaries, skill gaps, evidence excerpts, and tailored interview questions.
- Shortlisting requires a minimum score and is capped at five; lower-scoring candidates remain visible.
- Common resume identifiers are redacted before shortlisted resumes are sent to the configured LLM.
- Streamlit dashboard, FastAPI endpoints, and CSV export.
- Ranking continues with warnings if embeddings or LLM calls are unavailable.

See [How it works](docs/HOW_IT_WORKS.md) for the pipeline, score formula, and interview-prep questions.

## Architecture

```mermaid
flowchart TD
    UI[Streamlit UI] -->|BACKEND_URL empty| Service[Shared screening service]
    UI -->|BACKEND_URL set| API[FastAPI /analyze or /rank]
    API --> Service
    Service --> JDLLM[LLM: structured JD requirements]
    JDLLM -->|must-have and nice-to-have skills| Scorer[Hybrid baseline scorer]
    Service --> Scorer
    Scorer --> Ranked[Ranked candidates]
    Ranked -->|top five only| Redact[Resume PII redaction]
    Redact --> CandidateLLM[LLM: candidate analysis and interview questions]
    CandidateLLM --> Results[Validated results and CSV]
    Scorer --> Results
```

## Setup

Use Python 3.11 and PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `LLM_BASE_URL`, `LLM_API_KEY`, and `LLM_MODEL` in `.env` to enable live LLM analysis. `MIN_SCORE` defaults to `0.35` and controls the fixed minimum score for shortlisting. For local embeddings, use `EMBEDDING_BACKEND=local` and set `EMBEDDING_MODEL=all-MiniLM-L6-v2`; the model downloads on first use. Alternatively set `EMBEDDING_BACKEND=api` and configure an available embedding model. If an embedding backend fails, the app falls back to TF-IDF similarity.

Keep `.env` private; it is ignored by Git. Configuration can also be provided through Streamlit secrets.

## How to run

For in-process screening, leave `BACKEND_URL` empty:

```powershell
streamlit run app.py
```

For the FastAPI backend, set `BACKEND_URL=http://127.0.0.1:8000`, then run these commands in separate terminals:

```powershell
uvicorn api:app --reload
streamlit run app.py
```

The API exposes `GET /health`, `POST /analyze`, and the compatible `POST /rank` route. Upload PDF/DOCX resumes, enter a job description, and click **Run Screening**. The defaults allow up to 20 files per run and 5 MB per file; change `MAX_FILES_PER_RUN` and `MAX_FILE_MB` to adjust them.

## Tests

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest tests -q
```

Tests use inline text and mocked LLM, embedding, and HTTP calls; they need no resume bundle or API quota.

## Limitations and bias

- Resume parsing and skill detection use extracted text and simple matching. Columns, tables, unusual formatting, abbreviations, or missing skill wording can reduce accuracy.
- PII redaction uses regex and simple rules. It can miss unusual formats; review privacy requirements before sending real resumes to a third party.
- LLM summaries can be incomplete or wrong. Exact-text evidence checking does not prove that an interpretation is correct.
- The score reflects configured signals and the job description, not a validated measure of job performance. Resume writing style and access to opportunities can affect the signals.
- Skills and experience criteria may disadvantage nontraditional career paths. Do not use ranking as an automatic rejection or hiring decision; a person should review candidates consistently and fairly.
- Do not use protected characteristics or proxy criteria to make hiring decisions. Prompt instructions are not a complete bias safeguard.

## Screenshots

### Dashboard

![Dashboard](images/dashboard.png)

### Candidate insights

![Candidate insights](images/cand_insights.png)

### Score distribution

![Score distribution](images/distribution.png)

## Live demo

**Live demo:** [Add the live demo URL here](#live-demo)
