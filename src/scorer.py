from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from collections import Counter

from src.semantic import bert_similarity
from src.processor import extract_skills, extract_experience, SKILLS_DB
from src.analyzer import understand_jd


# -------- TF-IDF --------
def tfidf_similarity(resumes, jd):
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform(resumes + [jd])
    return cosine_similarity(vectors[:-1], vectors[-1])


# -------- NORMALIZATION (HYBRID) --------
def normalize(scores):
    scores = np.array(scores)

    if len(scores) == 0:
        return scores

    # Min-max
    min_s, max_s = scores.min(), scores.max()
    mm = (scores - min_s) / (max_s - min_s + 1e-6)

    # Z-score normalization
    mean = scores.mean()
    std = scores.std() + 1e-6
    z = (scores - mean) / std
    z = 1 / (1 + np.exp(-z))  # sigmoid

    return 0.6 * mm + 0.4 * z


# -------- SKILL IMPORTANCE & JD AWARENESS --------
def compute_skill_weights(jd_text, jd_skills, must_have=None, nice_to_have=None):
    words = jd_text.split()
    freq = Counter(words)

    must_have_set = set(m.lower() for m in (must_have or []))
    nice_to_have_set = set(n.lower() for n in (nice_to_have or []))

    weights = {}
    for skill in jd_skills:
        base = 1 + len(skill.split()) * 0.2
        freq_boost = 1 + (freq.get(skill.split()[0], 0) * 0.1)

        # Must-have skills get higher priority weight multiplier
        priority_multiplier = 1.0
        if skill.lower() in must_have_set:
            priority_multiplier = 2.0
        elif skill.lower() in nice_to_have_set:
            priority_multiplier = 1.2

        weights[skill] = base * freq_boost * priority_multiplier

    return weights


# -------- SECTION SIGNALS --------
def section_score(text):
    score = 0
    if "experience" in text:
        score += 0.4
    if "project" in text:
        score += 0.3
    if "education" in text:
        score += 0.2
    return min(score, 1.0)


# -------- MAIN --------
def score_resumes(names, resumes, jd, threshold=0.5, use_ai_jd=True):

    if not names:
        return []

    tfidf_scores = tfidf_similarity(resumes, jd)
    bert_scores = bert_similarity(resumes, jd)

    # JD Understanding (AI-powered or baseline fallback)
    must_have = []
    nice_to_have = []
    if use_ai_jd:
        try:
            jd_reqs = understand_jd(jd)
            must_have = jd_reqs.must_have_skills
            nice_to_have = jd_reqs.nice_to_have_skills
            jd_skills = list(set([s.lower() for s in must_have + nice_to_have] + extract_skills(jd)))
        except Exception:
            jd_skills = extract_skills(jd)
    else:
        jd_skills = extract_skills(jd)

    skill_weights = compute_skill_weights(jd, jd_skills, must_have, nice_to_have)

    raw_scores = []
    meta = []

    for i in range(len(names)):
        text = resumes[i]

        # -------- SKILLS --------
        res_skills = extract_skills(text)

        matched = list(set(res_skills) & set(jd_skills))
        missing = list(set(jd_skills) - set(res_skills))

        if jd_skills:
            weighted_match = sum(skill_weights.get(s, 1.0) for s in matched)
            total_weight = sum(skill_weights.values()) if skill_weights else 1.0
            skill_score = weighted_match / total_weight if total_weight > 0 else 0
        else:
            skill_score = 0

        # -------- CRITICAL SKILL PENALTY --------
        penalty = 0
        if len(missing) > len(jd_skills) * 0.6:
            penalty = 0.15

        # -------- EXPERIENCE --------
        exp = extract_experience(text)
        exp_score = min(np.log1p(exp) / np.log1p(10), 1.0)

        # -------- SECTION SCORE --------
        sec_score = section_score(text)

        # -------- SIMILARITY --------
        tfidf = float(tfidf_scores[i][0])
        bert = float(bert_scores[i][0])

        tfidf = min(tfidf * 2.5, 1.0)
        bert = min(bert * 1.7, 1.0)

        # -------- CONSISTENCY --------
        consistency = 1 - abs(tfidf - bert)

        # -------- FINAL RAW SCORE --------
        final_raw = (
            0.30 * (0.5 * tfidf + 0.5 * bert) +
            0.30 * skill_score +
            0.15 * exp_score +
            0.10 * sec_score +
            0.10 * consistency -
            penalty
        )

        raw_scores.append(final_raw)

        meta.append({
            "Resume": names[i],
            "tfidf": tfidf,
            "bert": bert,
            "skill_score": skill_score,
            "exp": exp,
            "matched": matched,
            "missing": missing,
            "sec": sec_score,
            "consistency": consistency
        })

    # -------- NORMALIZE --------
    norm_scores = normalize(raw_scores)

    results = []

    for i in range(len(names)):
        score = float(norm_scores[i])

        results.append({
            "Resume": names[i],
            "Score": round(score, 3),
            "Skill Match %": round(meta[i]["skill_score"] * 100, 1),
            "Experience": meta[i]["exp"],
            "Section Score": round(meta[i]["sec"], 2),
            "Consistency": round(meta[i]["consistency"], 2),
            "Matched Skills": ", ".join(meta[i]["matched"]),
            "Missing Skills": ", ".join(meta[i]["missing"]),
        })

    # -------- SORT & THRESHOLD SHORTLIST --------
    results = sorted(results, key=lambda x: x["Score"], reverse=True)

    for r in results:
        r["Decision"] = "Shortlisted" if r["Score"] >= threshold else "Rejected"

    # -------- EXPLANATION --------
    for r in results:
        reasons = []

        if r["Skill Match %"] > 70:
            reasons.append("Strong skill alignment")
        elif r["Skill Match %"] < 40:
            reasons.append("Low skill match")

        if r["Experience"] > 2:
            reasons.append("Relevant experience")

        if r["Consistency"] > 0.7:
            reasons.append("High semantic consistency")

        if r["Score"] > 0.8:
            reasons.append("Highly relevant profile")

        r["Reason"] = ", ".join(reasons) if reasons else "Moderate fit"

        r["Confidence"] = round(min(r["Score"] * 1.25, 1.0), 2)

    return results
