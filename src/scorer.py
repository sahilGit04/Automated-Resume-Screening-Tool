from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from collections import Counter

from src.semantic import bert_similarity, get_embedding_warning
from src.processor import extract_skills, extract_experience, normalize_skill
from src.schemas import JDRequirements

SHORTLIST_SIZE = 5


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


# -------- SKILL IMPORTANCE --------
def compute_skill_weights(
    jd_text,
    jd_skills,
    must_have_skills=(),
    nice_to_have_skills=(),
):
    words = jd_text.split()
    freq = Counter(words)

    weights = {}
    must_have = {normalize_skill(skill) for skill in must_have_skills}
    nice_to_have = {normalize_skill(skill) for skill in nice_to_have_skills}
    for skill in jd_skills:
        base = 1 + len(skill.split()) * 0.2
        freq_boost = 1 + (freq.get(skill.split()[0], 0) * 0.1)
        priority = 2.0 if skill in must_have else 0.75 if skill in nice_to_have else 1.0
        weights[skill] = base * freq_boost * priority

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
def score_resumes(
    names,
    resumes,
    jd,
    top_n=SHORTLIST_SIZE,
    jd_requirements: JDRequirements | None = None,
):

    if not names:
        return []

    tfidf_scores = tfidf_similarity(resumes, jd)
    bert_scores = bert_similarity(resumes, jd)
    embedding_warning = get_embedding_warning()

    must_have_skills = (
        jd_requirements.must_have_skills if jd_requirements is not None else []
    )
    nice_to_have_skills = (
        jd_requirements.nice_to_have_skills if jd_requirements is not None else []
    )
    jd_skills = set(extract_skills(jd))
    jd_skills.update(normalize_skill(skill) for skill in must_have_skills)
    jd_skills.update(normalize_skill(skill) for skill in nice_to_have_skills)
    jd_skills.discard("")
    skill_weights = compute_skill_weights(
        jd, jd_skills, must_have_skills, nice_to_have_skills
    )

    raw_scores = []
    meta = []

    for i in range(len(names)):
        text = resumes[i]

        # -------- SKILLS --------
        res_skills = extract_skills(text, jd_skills)

        matched = list(set(res_skills) & set(jd_skills))
        missing = list(set(jd_skills) - set(res_skills))

        if jd_skills:
            weighted_match = sum(skill_weights[s] for s in matched)
            total_weight = sum(skill_weights.values())
            skill_score = weighted_match / total_weight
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

        result = {
            "Resume": names[i],
            "Score": round(score, 3),
            "Skill Match %": round(meta[i]["skill_score"] * 100, 1),
            "Experience": meta[i]["exp"],
            "Section Score": round(meta[i]["sec"], 2),
            "Consistency": round(meta[i]["consistency"], 2),
            "Matched Skills": ", ".join(meta[i]["matched"]),
            "Missing Skills": ", ".join(meta[i]["missing"]),
        }
        if embedding_warning:
            result["Embedding Warning"] = embedding_warning
        results.append(result)

    # -------- SORT --------
    results = sorted(results, key=lambda x: x["Score"], reverse=True)

    # SORT
    results = sorted(results, key=lambda x: x["Score"], reverse=True)

# TOP-N SHORTLIST
    for i in range(len(results)):
     results[i]["Decision"] = "Shortlisted" if i < top_n else "Rejected"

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
