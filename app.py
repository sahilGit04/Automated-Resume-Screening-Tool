import os
from pathlib import Path
os.environ["TRANSFORMERS_NO_TORCHVISION"] = "1"

import streamlit as st
import pandas as pd
import requests
from src.config import get_setting
from src.cooldown import reserve_ai_run
from src.scorer import SHORTLIST_SIZE

st.set_page_config(page_title="Automated Resume Screening", layout="wide")


def _export_field(value, key):
    """Flatten one structured AI output field for a CSV download."""
    if not isinstance(value, dict):
        return ""
    field = value.get(key, "")
    if isinstance(field, list):
        return " | ".join(str(item) for item in field)
    return str(field)


# -------- SESSION STATE --------
if "results" not in st.session_state:
    st.session_state.results = None
if "embedding_warning" not in st.session_state:
    st.session_state.embedding_warning = None
if "jd_warning" not in st.session_state:
    st.session_state.jd_warning = None
if "ai_warning" not in st.session_state:
    st.session_state.ai_warning = None
if "demo_mode_active" not in st.session_state:
    st.session_state.demo_mode_active = False

# -------- SIDEBAR --------
st.sidebar.title("⚙️ ATS Control Panel")

page = st.sidebar.radio("Navigation", ["Dashboard", "Insights", "About"])

jd = st.sidebar.text_area("📄 Job Description", height=200)
st.sidebar.caption(f"Top {SHORTLIST_SIZE} candidates will be shortlisted.")
use_ai = st.sidebar.toggle("Use AI analysis", value=True)

uploaded_files = st.sidebar.file_uploader(
    "📂 Upload Resumes",
    accept_multiple_files=True,
    type=["pdf", "docx"]
)

run_demo = st.sidebar.button("✨ Try demo data")
st.sidebar.caption("Loads eight bundled fictional resumes and a sample Data Analyst role.")
run_uploaded = st.sidebar.button("🚀 Run Screening")

# -------- API CALL --------
if run_demo or run_uploaded:
    if run_demo:
        sample_dir = Path(__file__).resolve().parent / "sample_resumes"
        demo_jd_path = sample_dir / "job_description_data_analyst.txt"
        try:
            run_jd = demo_jd_path.read_text(encoding="utf-8")
            run_resumes = [
                (path.name, path.read_bytes())
                for path in sorted(sample_dir.glob("resume_*.pdf"))
            ]
        except OSError as error:
            st.sidebar.error(f"Could not load demo data: {error}")
            st.stop()
        if not run_resumes:
            st.sidebar.error("No bundled demo resumes were found.")
            st.stop()
    elif not jd or not uploaded_files:
        st.sidebar.warning("Provide JD and resumes")
        st.stop()
    else:
        run_jd = jd
        run_resumes = [(file.name, file.getvalue()) for file in uploaded_files]

    if run_demo or run_uploaded:
        try:
            ai_configured = all(
                str(get_setting(key, "")).strip()
                for key in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL")
            )
            use_llm = use_ai
            cooldown_warning = None
            if use_llm and ai_configured and not run_demo:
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
                    ("files", (filename, content, "application/pdf"))
                    for filename, content in run_resumes
                ]
                response = requests.post(
                    f"{backend_url}/analyze",
                    files=files,
                    data={
                        "jd": run_jd,
                        "top_k": SHORTLIST_SIZE,
                        "analyze_jd": use_llm,
                        "demo_mode": run_demo,
                    },
                    timeout=180,
                )
                response.raise_for_status()
                data = response.json()
                if "error" in data:
                    st.sidebar.error(data["error"])
                    st.stop()
                results = data["results"]
            else:
                from src.service import screen_uploaded_resumes

                results = screen_uploaded_resumes(
                    run_jd,
                    run_resumes,
                    use_llm=use_llm,
                    top_k=SHORTLIST_SIZE,
                    demo_mode=run_demo,
                )

            st.session_state.results = pd.DataFrame(results)
            st.session_state.demo_mode_active = bool(run_demo and use_llm)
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
if st.session_state.demo_mode_active:
    st.caption("Demo mode: the candidate AI insights and interview questions are pre-generated.")
if use_ai and st.session_state.demo_mode_active:
    st.info(
        "AI output is advisory. A human must make the final decision. "
        "This demo uses pre-generated AI analysis stored with the sample data; "
        "resume text is not sent to a third-party LLM."
    )
elif use_ai:
    st.info(
        "AI output is advisory. A human must make the final decision. "
        "Resume text is sent to a third-party LLM with personal details redacted."
    )
else:
    st.caption("AI analysis is off; only the baseline ranking is being used.")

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

    # -------- DOWNLOAD --------
    export_df = df.copy()
    analysis_column = export_df.pop("AI Analysis") if "AI Analysis" in export_df else None
    questions_column = export_df.pop("Interview Questions") if "Interview Questions" in export_df else None
    if analysis_column is not None:
        export_df["AI Fit"] = analysis_column.map(lambda item: _export_field(item, "fit"))
        export_df["AI Summary"] = analysis_column.map(lambda item: _export_field(item, "summary"))
        export_df["AI Strengths"] = analysis_column.map(lambda item: _export_field(item, "strengths"))
        export_df["AI Gaps"] = analysis_column.map(lambda item: _export_field(item, "gaps_vs_must_haves"))
        export_df["Verified Evidence"] = analysis_column.map(lambda item: _export_field(item, "evidence_snippets"))
    if questions_column is not None:
        export_df["Technical Interview Questions"] = questions_column.map(
            lambda item: _export_field(item, "technical_questions")
        )
        export_df["Gap Interview Question"] = questions_column.map(
            lambda item: _export_field(item, "gap_question")
        )
        export_df["Behavioral Interview Question"] = questions_column.map(
            lambda item: _export_field(item, "behavioral_question")
        )
    st.download_button(
        "⬇️ Download screening results (CSV)",
        data=export_df.to_csv(index=False).encode("utf-8-sig"),
        file_name="resume_screening_results.csv",
        mime="text/csv",
    )

    # -------- TOP --------
    st.subheader(f"🏆 Top {SHORTLIST_SIZE} Candidates")
    top_candidates = df.sort_values(by="Score", ascending=False).head(SHORTLIST_SIZE)
    if top_candidates.empty:
        st.caption("No candidates to display yet.")
    for rank, (_, candidate) in enumerate(top_candidates.iterrows(), start=1):
        with st.container(border=True):
            rank_col, name_col, score_col, skills_col, decision_col = st.columns(
                [0.45, 3.2, 1, 1.15, 1.15]
            )
            rank_col.markdown(f"### {rank}")
            name_col.markdown(f"### {candidate['Resume']}")
            name_col.caption(f"Experience: {candidate['Experience']} years")
            score_col.metric("Score", f"{candidate['Score']:.0%}")
            skills_col.metric("Skill match", f"{candidate['Skill Match %']:.0f}%")
            if candidate["Decision"] == "Shortlisted":
                decision_col.success("Shortlisted")
            else:
                decision_col.warning("Below shortlist")
            st.progress(min(max(float(candidate["Score"]), 0.0), 1.0))
            matched_col, missing_col = st.columns(2)
            matched_col.caption(f"**Matched:** {candidate['Matched Skills'] or 'None detected'}")
            missing_col.caption(f"**Missing:** {candidate['Missing Skills'] or 'None detected'}")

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
        source_label = row.get("AI Analysis Source")
        if source_label:
            st.info(source_label)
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
        question_source = row.get("Interview Questions Source")
        if question_source:
            st.caption(question_source)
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
