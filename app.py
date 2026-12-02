import os
os.environ["TRANSFORMERS_NO_TORCHVISION"] = "1"

import streamlit as st
import pandas as pd
import requests
import json

st.set_page_config(page_title="GenAI Automated Resume Screening", layout="wide")

# -------- SESSION STATE --------
if "results" not in st.session_state:
    st.session_state.results = None
if "jd_reqs" not in st.session_state:
    st.session_state.jd_reqs = None

# -------- SIDEBAR --------
st.sidebar.title("⚙️ ATS Control Panel")

page = st.sidebar.radio("Navigation", ["Dashboard", "AI Insights", "Job Requirements", "About"])

jd = st.sidebar.text_area("📄 Job Description", height=200, placeholder="Paste job description here...")
threshold = st.sidebar.slider("🎯 Shortlist Threshold", 0.0, 1.0, 0.5)
use_ai = st.sidebar.checkbox("✨ Use AI Analysis (Top-K)", value=True)
top_k = st.sidebar.slider("🏆 Top-K for AI Analysis", 1, 10, 5)

uploaded_files = st.sidebar.file_uploader(
    "📂 Upload Resumes (PDF/DOCX, max 20)",
    accept_multiple_files=True,
    type=["pdf", "docx"]
)

run = st.sidebar.button("🚀 Run Screening")

# Privacy Notice in Sidebar
st.sidebar.markdown("---")
st.sidebar.caption("🔒 **Privacy Notice:** AI output is advisory. A human should make the final decision. Resume text is sent to a third-party LLM with personal details redacted.")

# -------- API CALL --------
if run:
    if not jd or not uploaded_files:
        st.sidebar.warning("Please provide a Job Description and upload resumes.")
    else:
        files = [
            ("files", (file.name, file.getvalue(), file.type))
            for file in uploaded_files
        ]

        endpoint = "http://127.0.0.1:8000/analyze" if use_ai else "http://127.0.0.1:8000/rank"
        data = {
            "jd": jd,
            "threshold": threshold,
        }
        if use_ai:
            data["top_k"] = top_k

        try:
            with st.spinner("Processing resumes and running GenAI screening..."):
                response = requests.post(endpoint, files=files, data=data)

            if response.status_code != 200:
                err_detail = response.json().get("detail", "API Error")
                st.sidebar.error(f"API Error: {err_detail}")
                st.stop()

            res_data = response.json()
            st.session_state.results = res_data.get("results", [])
            st.session_state.jd_reqs = res_data.get("jd_requirements", None)
            st.sidebar.success("Screening completed successfully!")

        except Exception as e:
            st.sidebar.error(f"Request failed: {e}")
            st.stop()

# -------- DASHBOARD --------
if page == "Dashboard":
    st.title("📊 Automated Resume Screening Dashboard")

    if not st.session_state.results:
        st.info("👈 Upload resumes and click 'Run Screening' in the sidebar to begin.")
        st.stop()

    df = pd.DataFrame(st.session_state.results)

    # -------- KPI CARDS --------
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Candidates", len(df))
    col2.metric("Shortlisted", len(df[df["Decision"] == "Shortlisted"]))
    col3.metric("Rejected", len(df[df["Decision"] == "Rejected"]))
    col4.metric("Avg Score", round(df["Score"].mean(), 2))

    # -------- TABLE --------
    st.subheader("📋 Candidate Ranking Table")
    display_cols = [c for c in ["Resume", "Score", "Decision", "Skill Match %", "Experience", "Confidence", "Reason"] if c in df.columns]
    st.dataframe(df[display_cols], use_container_width=True)

    # -------- DOWNLOAD BUTTONS --------
    col_d1, col_d2 = st.columns(2)
    csv_data = df.to_csv(index=False).encode('utf-8')
    col_d1.download_button("📥 Download Results (CSV)", csv_data, "screening_results.csv", "text/csv")

    json_data = json.dumps(st.session_state.results, indent=2).encode('utf-8')
    col_d2.download_button("📥 Download Results (JSON)", json_data, "screening_results.json", "application/json")

    # -------- FILTER & CHARTS --------
    st.subheader("📈 Analytics & Distribution")
    col1, col2 = st.columns(2)
    filtered_df = df.copy()
    col1.bar_chart(filtered_df.set_index("Resume")["Score"])
    col2.bar_chart(filtered_df.set_index("Resume")["Skill Match %"])

# -------- AI INSIGHTS --------
elif page == "AI Insights":
    st.title("🧠 GenAI Candidate Insights")

    if not st.session_state.results:
        st.info("Please run screening first.")
        st.stop()

    df = pd.DataFrame(st.session_state.results)
    candidates = df["Resume"].tolist()
    selected_cand = st.selectbox("Select Candidate for Deep Insights", candidates)

    row = df[df["Resume"] == selected_cand].iloc[0]

    col1, col2 = st.columns([1, 2])
    with col1:
        st.metric("Overall Score", row["Score"])
        st.metric("Confidence", row["Confidence"])
        st.metric("Skill Match", f"{row['Skill Match %']}%")
        if row["Decision"] == "Shortlisted":
            st.success("✅ Shortlisted")
        else:
            st.error("❌ Rejected")

    with col2:
        st.subheader(f"📄 Profile Review: {row['Resume']}")
        st.markdown(f"**Baseline Reason:** {row.get('Reason', 'N/A')}")
        st.markdown(f"**Matched Skills:** {row.get('Matched Skills', 'None')}")
        st.markdown(f"**Missing Skills:** {row.get('Missing Skills', 'None')}")

    st.markdown("---")
    st.subheader("✨ GenAI Deep-Dive Analysis")
    ai_analysis = row.get("AI_Analysis")
    if ai_analysis:
        st.markdown(f"### 📝 Summary")
        st.write(ai_analysis.get("summary", "No summary available."))

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("### 🟢 Top Strengths")
            for s in ai_analysis.get("top_strengths", []):
                st.markdown(f"- {s}")
        with col_b:
            st.markdown("### 🔴 Identified Gaps")
            for g in ai_analysis.get("gaps", []):
                st.markdown(f"- {g}")

        st.markdown(f"**Fit Recommendation:** `{ai_analysis.get('fit_recommendation', 'Moderate')}`")

        st.markdown("### 🔍 Verified Evidence Snippets (Grounded in Resume)")
        snippets = ai_analysis.get("evidence_snippets", [])
        if snippets:
            for snip in snippets:
                st.info(f'"{snip}"')
        else:
            st.caption("No specific evidence snippets returned.")

        st.markdown("---")
        st.subheader("🎯 Tailored Interview Questions")
        q_data = row.get("Interview_Questions")
        if q_data:
            st.markdown("**Technical Questions:**")
            for q in q_data.get("technical_questions", []):
                st.markdown(f"1. {q}")
            st.markdown(f"**Gap Question:** {q_data.get('gap_question', 'N/A')}")
            st.markdown(f"**Behavioral Question:** {q_data.get('behavioral_question', 'N/A')}")
        else:
            st.caption("No interview questions generated.")
    else:
        st.info("AI analysis was not run for this candidate (either outside Top-K or AI analysis was disabled).")

# -------- JOB REQUIREMENTS --------
elif page == "Job Requirements":
    st.title("🎯 Extracted Job Requirements")
    if not st.session_state.jd_reqs:
        st.info("Run screening with AI enabled to view structured job requirements.")
        st.stop()

    reqs = st.session_state.jd_reqs
    st.subheader(f"Role: {reqs.get('role_title', 'N/A')}")
    st.markdown(f"**Minimum Experience:** {reqs.get('minimum_experience_years', 0)} years")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### 🟢 Must-Have Skills")
        for s in reqs.get("must_have_skills", []):
            st.markdown(f"- {s}")
    with col2:
        st.markdown("### 🔵 Nice-to-Have Skills")
        for s in reqs.get("nice_to_have_skills", []):
            st.markdown(f"- {s}")

    st.markdown("### 📋 Key Responsibilities")
    for r in reqs.get("key_responsibilities", []):
        st.markdown(f"- {r}")

# -------- ABOUT --------
else:
    st.title("ℹ️ About GenAI Automated Resume Screening")
    st.markdown("""
### 🚀 GenAI-Powered Screening Assistant
This system combines robust NLP and hybrid scoring with state-of-the-art GenAI insights:
- **TF-IDF & BERT Semantic Embeddings** for fast baseline ranking
- **LLM-Powered JD Understanding** & weighted skill matching
- **Evidence-Based Candidate Analysis** with strict resume grounding
- **Automated Interview Question Generation** for recruiters
- **PII Redaction & Privacy Guardrails**
- **Evaluation & Benchmarking Suite**
""")
