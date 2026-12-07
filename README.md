# Automated Resume Screening System

A local recruiter-assistance app that ranks PDF/DOCX resumes against a job description. It combines TF-IDF, semantic embeddings, skill matching, experience signals, and optional structured LLM analysis. The existing hybrid scorer remains the ranking engine; AI output is advisory and should be reviewed by a person.

## Features

- Hybrid ranking: TF-IDF, sentence-transformer embeddings, weighted skill matching, experience, and section signals.
- JD understanding: structured role, must-have and nice-to-have skills, experience, and responsibilities; must-have skills receive higher score weight.
- Top-five candidate summaries with fit, strengths, gaps, and evidence snippets verified against the redacted resume text.
- Five tailored interview questions per shortlisted candidate: three technical, one gap-focused, and one behavioral.
- Name, email, phone, address, and link redaction before candidate resume text is sent to a live LLM.
- Baseline ranking continues when the LLM or embedding API is unavailable; the UI displays a warning.
- **Try demo data** runs eight fictional resumes with pre-generated, schema-validated AI insights and interview questions. Demo analysis works offline and is labeled in the UI.
- Streamlit dashboard, FastAPI backend, CSV download with AI results, and configurable upload validation.

## Architecture

```mermaid
flowchart TD
    UI[Streamlit UI] -->|BACKEND_URL empty| Service[Shared screening service]
    UI -->|BACKEND_URL set| API[FastAPI /analyze or /rank]
    API --> Service
    Demo[Bundled demo data] --> Service
    Service --> JDLLM[LLM: structured JD requirements]
    JDLLM -->|must-have and nice-to-have skills| Scorer[Hybrid baseline scorer]
    Service --> Scorer
    Scorer --> Ranked[Ranked candidates]
    Ranked -->|top five only| Redact[Resume PII redaction]
    Redact --> CandidateLLM[LLM: candidate analysis and interview questions]
    CandidateLLM --> Results[Validated results and CSV]
    Scorer --> Results
```

When demo data is selected, the service uses checked-in pre-generated JSON instead of sending resumes to an LLM. The local embedding model stays on the machine when `EMBEDDING_BACKEND=local`.

## Repository layout

```text
app.py                       Streamlit UI
api.py                       FastAPI API
src/service.py               Shared screening flow
src/scorer.py                Hybrid ranking and top-five decisions
src/llm.py                   Provider-neutral structured LLM client
src/redact.py                PII redaction and evidence verification
src/semantic.py              Local/API embeddings with TF-IDF fallback
sample_resumes/              Eight fictional resumes, one JD, pre-generated demo JSON
eval/run_eval.py             Local ranking and LLM evaluation runner
tests/                       Mocked pytest coverage
images/                       Dashboard screenshots
```

## Windows setup

Use Python 3.11 and PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` to configure the optional live LLM and embedding backend. Keep `.env` private; it is ignored by Git. Configuration can also be provided through Streamlit secrets.

### Live LLM

Set these values in `.env` to a provider’s OpenAI-compatible endpoint and model. Choose a provider/model that fits your free-tier requirements; the application does not require a paid service.

```dotenv
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
LLM_API_KEY=your_key_here
LLM_MODEL=your_available_model_id
```

The model name is intentionally configured through `LLM_MODEL`; availability and free-tier limits depend on the provider. If these values are empty or a call fails, baseline ranking still works. Demo data uses pre-generated results and does not need an LLM key.

### Embedding modes

**Local (recommended, free):**

```dotenv
EMBEDDING_BACKEND=local
EMBEDDING_MODEL=all-MiniLM-L6-v2
```

The sentence-transformer model is downloaded on first use if it is not already cached, then inference runs locally. If it cannot be loaded, the app falls back and shows an embedding warning.

**Gemini API:**

```dotenv
EMBEDDING_BACKEND=api
EMBEDDING_MODEL=your_available_embedding_model_id
LLM_API_KEY=your_key_here
```

This sends text to the configured Gemini embeddings service. The app batches and caches vectors in memory. If the API fails or reaches quota, TF-IDF remains available and the UI shows a warning. Provider model identifiers and free quotas can change; use a currently supported embedding model from your provider.

### Run the app

For in-process screening, leave `BACKEND_URL` empty and run:

```powershell
streamlit run app.py
```

To use the FastAPI backend, set `BACKEND_URL=http://127.0.0.1:8000` in `.env`, then start these in separate terminals:

```powershell
uvicorn api:app --reload
```

```powershell
streamlit run app.py
```

The API exposes `GET /health`, `POST /analyze`, and the compatible `POST /rank` route. Uploads accept PDF/DOCX, with defaults of 5 MB per file and 20 files per run. Configure `MAX_FILE_MB` and `MAX_FILES_PER_RUN` in `.env` to change those limits.

In Streamlit, enter a job description, upload resumes, and click **Run Screening**. The default-on **Use AI analysis** toggle controls live AI calls. **Try demo data** loads the bundled Data Analyst role and eight fictional resumes. Demo output is marked as pre-generated.

## Evaluation

The runner compares TF-IDF-only, hybrid, and hybrid plus JD-aware skill rankings. `eval/` contains 20 fictional resumes, three job descriptions, an offline JD requirements file, and 60 provisional relevance ratings. The ratings were generated by the assistant at the user's request using the rubric in [eval/README.md](eval/README.md); treat the results as an initial consistency check, not independent human validation. Replace the ratings with your own if you need human-labeled ground truth.

```powershell
python eval/run_eval.py --requirements-json eval\jd_requirements.json
```

To also collect LLM JSON-validity, evidence-verification, and average candidate-analysis latency metrics, configure the live LLM and opt in:

```powershell
python eval/run_eval.py --requirements-json eval\jd_requirements.json --with-llm
```

With the supplied requirements file, this makes analysis calls for up to five candidates per JD and can consume free-tier quota. The JD requirement fields are supplied locally, so they do not use the LLM in this command. To test live JD extraction too, omit `--requirements-json`; the runner then requests structured requirements from the LLM for each JD. The runner prints a Markdown table for the README.

LLM JSON-validity is the fraction of attempted structured responses passing Pydantic validation. Evidence verification is the fraction of generated evidence snippets found verbatim in the redacted resume. Average latency includes candidate-analysis attempts, including failures, and excludes JD parsing. In the recorded run, none of the 15 candidate-analysis attempts returned valid output; a separate diagnostic call reported `provider_error`, and no evidence snippets were available to verify.

| System | Spearman (macro) | NDCG@5 (macro) | LLM JSON-validity | Evidence verification | Avg candidate latency |
|---|---:|---:|---:|---:|---:|
| TF-IDF only | 0.589 | 0.861 | Shared, see JD-aware row | Shared, see JD-aware row | Shared, see JD-aware row |
| Hybrid | 0.473 | 0.738 | Shared, see JD-aware row | Shared, see JD-aware row | Shared, see JD-aware row |
| Hybrid + JD-aware skills | 0.603 | 0.802 | 0.0% (0/15) | Not measured: no valid outputs | 3.22s |

## Tests

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest tests -q
```

The test suite mocks LLM, embedding, and HTTP calls; it does not consume API quota.

## Limitations and bias

- Resume parsing and skill detection use text extraction and simple matching. Columns, tables, unusual formatting, abbreviations, or missing skill wording can reduce accuracy.
- PII redaction uses regex and simple rules. It can miss unusual formats; review privacy requirements before sending real resumes to a third party.
- LLM summaries can be incomplete or wrong. Evidence snippets are checked for exact text, but that check does not prove the interpretation is correct.
- The score reflects the configured signals and job description, not a validated measure of job performance. Resume writing style and access to opportunities can affect the signals.
- Skills and experience criteria may disadvantage nontraditional career paths. Do not use the ranking as an automatic rejection or hiring decision; a human must review candidates consistently and fairly.
- Do not use protected characteristics or proxy criteria to make hiring decisions. The model prompt instructs the LLM not to infer or mention sensitive traits, but prompt instructions are not a complete bias safeguard.
- Demo analyses are fictional examples and are pre-generated; they do not demonstrate live LLM availability or guarantee hiring quality.

## Screenshots

Screenshots live in `images/` (the repository folder is `images`, not `screenshots`).

### Dashboard

![Dashboard](images/dashboard.png)

### Candidate insights

![Candidate insights](images/cand_insights.png)

### Score distribution

![Score distribution](images/distribution.png)

## Live demo

**Live demo:** [Add the live demo URL here](#live-demo)

## Author

Sahil
