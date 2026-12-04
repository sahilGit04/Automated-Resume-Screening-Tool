import os
os.environ["TRANSFORMERS_NO_TORCHVISION"] = "1"

import streamlit as st
import pandas as pd
import requests
from src.config import get_setting
from src.cooldown import reserve_ai_run
from src.scorer import SHORTLIST_SIZE

st.set_page_config(page_title="Automated Resume Screening", layout="wide")

# -------- SESSION STATE --------
if "results" not in st.session_state:
    st.session_state.results = None
if "embedding_warning" not in st.session_state:
    st.session_state.embedding_warning = None
if "jd_warning" not in st.session_state:
    st.session_state.jd_warning = None
if "ai_warning" not in st.session_state:
    st.session_state.ai_warning = None

# -------- SIDEBAR --------
st.sidebar.title("⚙️ ATS Control Panel")

page = st.sidebar.radio("Navigation", ["Dashboard", "Insights", "About"])

jd = st.sidebar.text_area("📄 Job Description", height=200)
st.sidebar.caption(f"Top {SHORTLIST_SIZE} candidates will be shortlisted.")

uploaded_files = st.sidebar.file_uploader(
    "📂 Upload Resumes",
    accept_multiple_files=True,
    type=["pdf", "docx"]
)

run = st.sidebar.button("🚀 Run Screening")

# -------- API CALL --------
if run:
    if not jd or not uploaded_files:
        st.sidebar.warning("Provide JD and resumes")
    else:
        try:
            ai_configured = all(
                str(get_setting(key, "")).strip()
                for key in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL")
            )
            use_llm = True
            cooldown_warning = None
            if ai_configured:
                wait_seconds = reserve_ai_run(st.session_state)
                if wait_seconds:
                    use_llm = False
                    cooldown_warning = (
                        f"AI cooldown active for {wait_seconds} more seconds; "
                        "baseline screening still ran."
                    )

            backend_url = get_setting("BACKEND_URL", "").strip().rstrip("/")
            if backend_url:
                files = [
                    ("files", (file.name, file.getvalue(), file.type))
                    for file in uploaded_files
                ]
                response = requests.post(
                    f"{backend_url}/rank",
                    files=files,
                    data={"jd": jd, "top_k": SHORTLIST_SIZE, "analyze_jd": use_llm},
                )
                response.raise_for_status()
                data = response.json()
                if "error" in data:
                    st.sidebar.error(data["error"])
                    st.stop()
                results = data["results"]
            else:
                from src.service import screen_uploaded_resumes

                resumes = [(file.name, file.getvalue()) for file in uploaded_files]
                results = screen_uploaded_resumes(
                    jd, resumes, use_llm=use_llm, top_k=SHORTLIST_SIZE
                )

            st.session_state.results = pd.DataFrame(results)
            warnings = [
                warning
                for warning in st.session_state.results.get(
                    "Embedding Warning", pd.Series(dtype=str)
                ).dropna()
                if warning
            ]
            st.session_state.embedding_warning = warnings[0] if warnings else None
            jd_warnings = [
                warning
                for warning in st.session_state.results.get(
                    "JD Understanding Warning", pd.Series(dtype=str)
                ).dropna()
                if warning
            ]
            st.session_state.jd_warning = (
                cooldown_warning or (jd_warnings[0] if jd_warnings else None)
            )
            ai_warnings = [
                warning
                for warning in st.session_state.results.get(
                    "AI Explanation Warning", pd.Series(dtype=str)
                ).dropna()
                if warning
            ]
            ai_warnings.extend(
                warning
                for warning in st.session_state.results.get(
                    "Interview Questions Warning", pd.Series(dtype=str)
                ).dropna()
                if warning
            )
            st.session_state.ai_warning = ai_warnings[0] if ai_warnings else None

        except Exception as e:
            st.sidebar.error(f"Request failed: {e}")
            st.stop()

# -------- DASHBOARD --------
if st.session_state.embedding_warning:
    st.warning(st.session_state.embedding_warning)
if st.session_state.jd_warning:
    st.warning(st.session_state.jd_warning)
if st.session_state.ai_warning:
    st.warning(st.session_state.ai_warning)

if page == "Dashboard":

    st.title("📊 Automated Resume Screening")

    if st.session_state.results is None:
        st.info("Upload resumes and run screening from sidebar")
        st.stop()

    df = st.session_state.results.copy()

    # -------- KPI CARDS --------
    col1, col2, col3 = st.columns(3)

    col1.metric("Total Candidates", len(df))
    col2.metric("Shortlisted", len(df[df["Decision"] == "Shortlisted"]))
    col3.metric("Avg Score", round(df["Score"].mean(), 2))

    # -------- TABLE --------
    st.subheader("📋 Candidate Ranking")

    st.dataframe(
        df[[
            "Resume", "Score", "Decision",
            "Skill Match %", "Experience",
            "Confidence"
        ]],
        width="stretch"
    )

    # -------- FILTER --------
    st.subheader("🔍 Filter")

    decision_filter = st.selectbox("Decision", ["All", "Shortlisted", "Rejected"])

    filtered_df = df.copy()
    if decision_filter != "All":
        filtered_df = df[df["Decision"] == decision_filter]

    # -------- CHARTS --------
    col1, col2 = st.columns(2)

    col1.subheader("📈 Score Distribution")
    col1.bar_chart(filtered_df.set_index("Resume")["Score"])

    col2.subheader("📊 Skill Match %")
    col2.bar_chart(filtered_df.set_index("Resume")["Skill Match %"])

    # -------- TOP --------
    st.subheader("🏆 Top Candidates")
    st.dataframe(filtered_df.sort_values(by="Score", ascending=False).head(SHORTLIST_SIZE))

# -------- INSIGHTS --------
elif page == "Insights":

    st.title("🧠 Candidate Insights")

    if st.session_state.results is None:
        st.info("Run screening first")
        st.stop()

    df = st.session_state.results.copy()

    selected = st.selectbox("Select Candidate", df["Resume"])
    row = df[df["Resume"] == selected].iloc[0]

    col1, col2 = st.columns([1, 2])

    # -------- LEFT: SCORE CARD --------
    with col1:
        st.metric("Score", row["Score"])
        st.metric("Confidence", row["Confidence"])

        if row["Decision"] == "Shortlisted":
            st.success("✅ Shortlisted")
        else:
            st.error("❌ Rejected")

    # -------- RIGHT: DETAILS --------
    with col2:
        st.subheader("📄 Analysis")

    reason = row.get("Reason", "No explanation available")
    matched = row.get("Matched Skills", "Not detected")
    missing = row.get("Missing Skills", "Not detected")

    st.markdown(f"""
       ### 🧠 Reason
           {reason}

### ✅ Matched Skills
        {matched}

### ❌ Missing Skills
          {missing}
""")

    ai_analysis = row.get("AI Analysis")
    if isinstance(ai_analysis, dict):
        st.subheader("🤖 AI Insights")
        st.caption("AI assessment for shortlisted candidates; evidence is checked against the resume.")
        st.markdown(f"**Fit:** {ai_analysis['fit']}\n\n{ai_analysis['summary']}")
        st.markdown("**Strengths**")
        for strength in ai_analysis["strengths"]:
            st.markdown(f"- {strength}")
        st.markdown("**Gaps vs must-have skills**")
        for gap in ai_analysis["gaps_vs_must_haves"]:
            st.markdown(f"- {gap}")
        st.markdown("**Verified resume evidence**")
        if ai_analysis["evidence_snippets"]:
            for snippet in ai_analysis["evidence_snippets"]:
                st.markdown(f"> {snippet}")
        else:
            st.caption("No evidence snippets passed exact-text verification.")

    interview_questions = row.get("Interview Questions")
    if isinstance(interview_questions, dict):
        st.subheader("🎤 Tailored Interview Questions")
        st.markdown("**Technical questions**")
        for question in interview_questions["technical_questions"]:
            st.markdown(f"- {question}")
        st.markdown(f"**Gap question:** {interview_questions['gap_question']}")
        st.markdown(f"**Behavioral question:** {interview_questions['behavioral_question']}")
    elif row.get("Interview Questions Warning"):
        st.info(row["Interview Questions Warning"])
# -------- ABOUT --------
else:
    st.title("ℹ️ About This System")

    st.markdown("""
### 🚀 AI Resume Screening System

This system uses:
- **TF-IDF + BERT embeddings**
- **Skill-based matching**
- **Experience scoring**
- **Explainable AI layer**

### 🎯 Features
- Candidate ranking
- Skill gap analysis
- Confidence scoring
- Recruiter-friendly dashboard

### 🧠 Built For
- Automated Hiring
- Resume Filtering
- Talent Screening
""")
