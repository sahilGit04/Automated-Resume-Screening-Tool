Automated Resume Screening System

An AI-powered Applicant Tracking System (ATS) that automates resume screening and candidate ranking using Natural Language Processing (NLP), semantic similarity, and skill-based matching.

🚀 Features
Resume ranking using:
TF-IDF similarity
BERT semantic embeddings
Skill matching
Experience scoring
Recruiter-focused dashboard
Candidate insights & explainability
Skill gap analysis
Confidence scoring
Resume upload support (PDF/DOCX)
FastAPI backend integration
Interactive Streamlit UI
Downloadable screening results
Offline demo mode with eight synthetic resumes and pre-generated AI analysis

🧠 Tech Stack
Python
Streamlit
FastAPI
Scikit-learn
Sentence Transformers (BERT)
Pandas
NumPy
PDFPlumber
python-docx

📂 Project Structure
Automated-Resume-Screening-Tool/
│
├── app.py
├── api.py
├── main.py
├── requirements.txt
├── README.md
│
├── src/
│   ├── extractor.py
│   ├── processor.py
│   ├── scorer.py
│   ├── semantic.py
│
├── screenshots/
├── sample_resumes/
└── data/

⚙️ Installation
1. Clone Repository
git clone 
cd Automated-Resume-Screening-Tool
2. Create Virtual Environment
Windows
python -m venv venv
venv\Scripts\activate
3. Install Dependencies
pip install -r requirements.txt

▶️ Running the Project
Step 1: Start FastAPI Backend
uvicorn api:app --reload

Backend runs at:

http://127.0.0.1:8000
Step 2: Start Streamlit Frontend

Open another terminal:

streamlit run app.py

Frontend runs at:

http://localhost:8501

Use **Try demo data** in the sidebar to screen the bundled fictional candidates. Their pre-generated AI insights and interview questions work offline without sending resumes to the LLM.

## Tests

Install the pinned test dependency and run the mocked AI/API tests:

```powershell
pip install -r requirements-dev.txt
python -m pytest tests -q
```

📊 System Workflow
Streamlit UI
      ↓
FastAPI Backend
      ↓
Resume Parsing & NLP Processing
      ↓
Hybrid Scoring Engine
      ↓
Candidate Ranking & Insights

🧮 Scoring Methodology
The system uses a hybrid ranking approach combining:

TF-IDF keyword similarity
BERT semantic similarity
Weighted skill matching
Experience analysis
Section-aware scoring
Confidence calibration

Candidates are ranked and shortlisted based on overall relevance to the job description.

## 📸 Screenshots

### 📊 Dashboard

![Dashboard](images/dashboard.png)

---

### 🧠 Candidate Insights

![Candidate Insights](images/cand_insights.png)

---

### 📈 Score Distribution

![Score Distribution](images/distribution.png)

🎯 Key Highlights
Explainable AI-based hiring assistance
Multi-signal candidate evaluation
Recruiter-friendly analytics dashboard
Modular backend architecture
Real-world ATS simulation

🔮 Future Improvements
Resume preview inside dashboard
Authentication system
Database integration
Cloud deployment
Advanced recruiter analytics

## Local evaluation

The evaluation runner compares TF-IDF-only ranking, the existing hybrid ranker, and hybrid ranking with JD-aware skills. It expects a manually labeled `eval/labels.csv` with these columns:

```csv
job_description_file,resume_file,relevance
data/job_description.txt,resumes/candidate_01.pdf,3
```

Paths are relative to the repository root. Relevance labels must be integers from 0 to 3. The runner extracts text from PDF, DOCX, TXT, or Markdown files. It reports macro Spearman correlation and NDCG@5 across job descriptions. The JD-aware row requires `--with-llm` or a supplied requirements JSON. No evaluation corpus or relevance labels are bundled; fill in your own labels before interpreting ranking metrics.

Run ranking metrics locally:

```powershell
python eval/run_eval.py
```

To also measure schema-valid LLM outputs, verified evidence snippets, and average candidate-analysis latency, configure the free-tier LLM environment variables and opt in explicitly:

```powershell
python eval/run_eval.py --with-llm
```

LLM evaluation makes one JD requirements call per job description and candidate-analysis calls for up to five candidates per job description. It uses the configured LLM cache and may use free-tier quota. You can provide pre-parsed JD requirements instead with `--requirements-json path\to\requirements.json`; the JSON maps each job-description path (or filename) to a `JDRequirements` object.

LLM JSON-validity is the fraction of JD requirements and candidate-analysis responses that pass Pydantic validation. Evidence verification is the fraction of emitted evidence snippets found verbatim in the redacted resume. Average candidate latency covers candidate-analysis calls, including failures, and excludes JD parsing.

The current report is a template because no human relevance labels have been supplied yet:

| System | Spearman (macro) | NDCG@5 (macro) | LLM JSON-validity | Evidence verification | Avg candidate latency |
|---|---:|---:|---:|---:|---:|
| TF-IDF only | Not measured: labels missing | Not measured: labels missing | Not run (--with-llm) | Not run (--with-llm) | Not run (--with-llm) |
| Hybrid | Not measured: labels missing | Not measured: labels missing | Not run (--with-llm) | Not run (--with-llm) | Not run (--with-llm) |
| Hybrid + JD-aware skills | Not measured: labels missing | Not measured: labels missing | Not run (--with-llm) | Not run (--with-llm) | Not run (--with-llm) |


👨‍💻 Author

Sahil
