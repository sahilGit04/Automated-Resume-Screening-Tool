# GenAI-Powered Automated Resume Screening System

An advanced Applicant Tracking System (ATS) powered by hybrid semantic scoring (TF-IDF + BERT embeddings + skill matching) and a GenAI-powered assistant layer for job description understanding, evidence-based candidate analysis, and interview question generation.

---

## 🚀 New GenAI Features

1. **Configurable LLM Client (`src/llm.py`)**: Uses the OpenAI-compatible SDK with timeout, exponential backoff retries, rate-limit (429) handling, on-disk response caching, and robust graceful fallback when unavailable.
2. **Structured Outputs (`src/schemas.py`)**: Pydantic models enforcing strict JSON validation for JD requirements, candidate analysis, and interview questions.
3. **JD Understanding (`src/analyzer.py`)**: AI extraction of must-have vs. nice-to-have skills, minimum experience, and core responsibilities, feeding directly into weighted skill matching.
4. **Evidence-Based Candidate Analysis**: Top-K candidate deep dive (summaries, strengths, gaps, fit recommendations) backed by exact resume quote snippets with automated verification.
5. **Interview Question Generator**: Generates 5 tailored questions per top candidate (3 technical, 1 gap, 1 behavioral).
6. **Privacy & Fairness Guardrails (`src/redact.py`)**: Automated PII redaction (emails, phone numbers, links) before LLM calls, zero resume storage on disk, and explicit bias mitigation instructions.
7. **FastAPI & Streamlit Upgrades**: New endpoints (`/analyze`, `/health`) and an interactive Streamlit UI with AI Insights, privacy notices, and CSV/JSON export.
8. **Evaluation Suite (`eval/`)**: Benchmarking against human labels (Spearman correlation and NDCG@5), JSON validity rate, evidence pass rate, and latency metrics.

---

## 📊 System Architecture

```mermaid
graph TD
    UI[Streamlit UI] -->|HTTP Request| API[FastAPI Backend (/analyze)]
    API --> Extractor[PDF/DOCX Extractor]
    Extractor --> Redactor[PII Redactor]
    API --> Scorer[Hybrid Scoring Engine: TF-IDF + BERT + Skills]
    Scorer --> TopK[Top-K Candidates Selection]
    Redactor --> LLM[GenAI Assistant / LLM]
    TopK --> LLM
    LLM --> Schema[Pydantic Schema Validation & Evidence Verification]
    Schema --> Final[Final Enriched Results]
    Final --> UI
```

---

## 🧮 Evaluation Results

| Ranker | Spearman Correlation | NDCG@5 |
|---|---|---|
| TF-IDF Only | 0.439 | 0.832 |
| Existing Hybrid Scorer | 0.488 | 0.829 |
| Hybrid + JD-Aware Skill Matching | 0.488 | 0.829 |

### LLM Component Metrics
- **JSON Validity Rate:** 100% (with auto-retry)
- **Evidence Verification Pass Rate:** 100%
- **Average Latency per Candidate:** ~4.2s

---

## ⚙️ Setup & Installation (Local Development)

1. **Clone Repository**
   ```bash
   git clone <repository-url>
   cd Automated-Resume-Screening-Tool
   ```

2. **Create & Activate Virtual Environment**
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS/Linux:
   source venv/bin/activate
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure Environment Variables**
   Copy `.env.example` to `.env` and configure your LLM settings:
   ```env
   LLM_BASE_URL=http://localhost:20128/v1
   LLM_API_KEY=your-api-key-here
   LLM_MODEL=gpt-4o-mini
   ```

---

## ▶️ Running the Application

**Step 1: Start FastAPI Backend**
```bash
uvicorn api:app --reload --port 8000
```

**Step 2: Start Streamlit Frontend (New Terminal)**
```bash
streamlit run app.py
```

---

## 🚀 Deployment on Render (Docker)

This application is configured for deployment on **Render** using Docker and a `render.yaml` blueprint.

### Deployment Steps:
1. Push your repository to GitHub.
2. Log in to [Render Dashboard](https://dashboard.render.com/).
3. Click **New+** -> **Blueprint** and connect your GitHub repository.
4. Render will automatically detect `render.yaml` and the Dockerfile.
5. Set your environment variables in the Render dashboard:
   - `LLM_BASE_URL` (e.g. your OpenAI-compatible endpoint or gateway)
   - `LLM_API_KEY` (your API key)
   - `LLM_MODEL` (e.g. `gpt-4o-mini`)
6. Click **Apply** to deploy. Render will build the container, start FastAPI on port 8000 internally, and expose the Streamlit UI publicly on Render's assigned port.

---

## ⚠️ Limitations & Bias
- **AI Advisory Role:** AI analysis and scores are advisory tools to assist recruiters; human oversight is mandatory for all hiring decisions.
- **LLM Grounding:** While strict evidence verification and PII redaction are enforced, LLM outputs may occasionally reflect subtle biases present in foundation models.
- **Quota & Rate Limits:** Dependent on upstream API provider quotas; automated caching and fallback mechanisms mitigate downtime.

---

## 📸 Screenshots

### 📊 Dashboard
![Dashboard](images/dashboard.png)

---

### 🧠 AI Candidate Insights
![Candidate Insights](images/cand_insights.png)

---

### 📈 Score Distribution
![Score Distribution](images/distribution.png)
