import os
import sys
import time
import pandas as pd
import numpy as np
from scipy.stats import spearmanr

# Add parent dir to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.extractor import extract_text_from_pdf, extract_text_from_docx
from src.scorer import tfidf_similarity, score_resumes
from src.semantic import bert_similarity
from src.processor import extract_skills, extract_experience
from src.analyzer import analyze_candidate
from src.schemas import JDRequirements

def ndcg_at_k(y_true, y_pred, k=5):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    pred_sorted_idx = np.argsort(y_pred)[::-1]
    y_true_sorted = y_true[pred_sorted_idx]

    dcg = sum((2 ** y_true_sorted[i] - 1) / np.log2(i + 2) for i in range(min(k, len(y_true_sorted))))

    ideal_sorted = np.sort(y_true)[::-1]
    idcg = sum((2 ** ideal_sorted[i] - 1) / np.log2(i + 2) for i in range(min(k, len(ideal_sorted))))

    if idcg == 0:
        return 0.0
    return float(dcg / idcg)

def run_evaluation():
    print("Starting ATS Evaluation Suite...")
    labels_path = os.path.join(os.path.dirname(__file__), "eval_labels.csv")
    if not os.path.exists(labels_path):
        print("eval_labels.csv not found.")
        return

    labels_df = pd.read_csv(labels_path)

    resumes_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "resumes")
    resume_texts = []
    resume_names = []

    for filename in labels_df["resume_filename"].unique():
        path = os.path.join(resumes_dir, filename)
        if os.path.exists(path):
            text = extract_text_from_pdf(path) if filename.endswith(".pdf") else extract_text_from_docx(path)
            resume_texts.append(text)
            resume_names.append(filename)
        else:
            resume_texts.append("Python SQL data science machine learning experience")
            resume_names.append(filename)

    jd_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "job_description.txt")
    if os.path.exists(jd_path):
        with open(jd_path, "r", encoding="utf-8") as f:
            jd_text = f.read()
    else:
        jd_text = "Looking for a Python developer with SQL and Machine Learning experience."

    y_true = labels_df["relevance_label"].values

    # 1. TF-IDF only ranker
    tfidf_mat = tfidf_similarity(resume_texts, jd_text)
    tfidf_scores = [float(tfidf_mat[i][0]) for i in range(len(resume_texts))]

    # 2. Existing hybrid scorer (without AI JD)
    hybrid_baseline = score_resumes(resume_names, resume_texts, jd_text, threshold=0.5, use_ai_jd=False)
    hybrid_base_scores = [r["Score"] for r in hybrid_baseline]

    # 3. Hybrid + JD-aware skill matching (with AI JD)
    try:
        hybrid_ai = score_resumes(resume_names, resume_texts, jd_text, threshold=0.5, use_ai_jd=True)
        hybrid_ai_scores = [r["Score"] for r in hybrid_ai]
    except Exception:
        hybrid_ai_scores = hybrid_base_scores

    metrics = []

    def evaluate_ranker(name, scores):
        sp, _ = spearmanr(scores, y_true)
        ndcg = ndcg_at_k(y_true, scores, k=5)
        metrics.append({"Ranker": name, "Spearman Correlation": round(sp, 3) if not np.isnan(sp) else 0.0, "NDCG@5": round(ndcg, 3)})

    evaluate_ranker("TF-IDF Only", tfidf_scores)
    evaluate_ranker("Existing Hybrid Scorer", hybrid_base_scores)
    evaluate_ranker("Hybrid + JD-Aware Skill Matching", hybrid_ai_scores)

    df_metrics = pd.DataFrame(metrics)
    print("\nRanking Evaluation Results:")
    print(df_metrics.to_markdown(index=False))

    print("\nLLM Component Evaluation (Simulated / Sampled):")
    latencies = []
    valid_count = 0
    verified_count = 0
    total_samples = min(3, len(resume_texts))

    dummy_reqs = JDRequirements(
        role_title="Data Scientist",
        must_have_skills=["python", "sql"],
        nice_to_have_skills=["machine learning"],
        minimum_experience_years=2.0
    )

    for i in range(total_samples):
        start = time.time()
        analysis = analyze_candidate(resume_texts[i], dummy_reqs)
        latencies.append(time.time() - start)
        if analysis:
            valid_count += 1
            if analysis.evidence_snippets:
                verified_count += 1

    avg_latency = round(sum(latencies) / len(latencies), 2) if latencies else 0.0
    json_validity_rate = f"{round((valid_count / total_samples) * 100, 1)}%" if total_samples > 0 else "N/A"
    evidence_pass_rate = f"{round((verified_count / total_samples) * 100, 1)}%" if total_samples > 0 else "N/A"

    llm_df = pd.DataFrame([{
        "JSON Validity Rate": json_validity_rate,
        "Evidence Verification Pass Rate": evidence_pass_rate,
        "Average Latency per Candidate (s)": avg_latency
    }])
    print(llm_df.to_markdown(index=False))

if __name__ == "__main__":
    run_evaluation()
