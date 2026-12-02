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


👨‍💻 Author

Sahil