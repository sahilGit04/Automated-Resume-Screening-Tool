from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from collections import Counter

from src.config import get_setting
from src.semantic import embedding_similarity, get_embedding_warning
from src.processor import extract_skills, extract_experience, normalize_skill
from src.schemas import JDRequirements

SHORTLIST_SIZE = 5
MIN_SCORE = float(get_setting("MIN_SCORE", "0.65"))


# -------- TF-IDF --------
def tfidf_similarity(resumes, jd):
    """Compare resumes with the JD independently so scores do not depend on the batch."""
    scores = []
    for resume in resumes:
        vectors = TfidfVectorizer().fit_transform([resume, jd])
        scores.append(cosine_similarity(vectors[0], vectors[1])[0, 0])
    return np.asarray(scores).reshape(-1, 1)


# -------- SKILL IMPORTANCE --------
def compute_skill_weights(
    jd_text,
    jd_skills,
    must_have_skills=(),
    nice_to_have_skills=(),
):
    """Weight JD skills by phrase length, frequency, and stated priority."""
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
    """Score whether experience, project, and education headings appear."""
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
    """Rank resumes and shortlist only scores above the cutoff, capped at five."""
    if not names:
        return []

    tfidf_scores = tfidf_similarity(resumes, jd)
    embedding_scores = embedding_similarity(resumes, jd)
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
        embedding = float(embedding_scores[i][0])

        tfidf = min(tfidf * 2.5, 1.0)
        embedding = min(embedding * 1.7, 1.0)

        # -------- CONSISTENCY --------
        consistency = 1 - abs(tfidf - embedding)

        # -------- FINAL RAW SCORE --------
        final_raw = (
            0.30 * (0.5 * tfidf + 0.5 * embedding) +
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
            "embedding": embedding,
            "skill_score": skill_score,
            "exp": exp,
            "matched": matched,
            "missing": missing,
            "sec": sec_score,
            "consistency": consistency
        })

    results = []

    for i in range(len(names)):
        score = float(raw_scores[i])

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

    # Decide from one score order, while enforcing both the threshold and hard cap.
    results = sorted(results, key=lambda x: x["Score"], reverse=True)
    shortlist_limit = min(top_n, SHORTLIST_SIZE)
    shortlisted = 0
    for result in results:
        if result["Score"] < MIN_SCORE:
            result["Decision"] = "Below minimum score"
        elif shortlisted < shortlist_limit:
            result["Decision"] = "Shortlisted"
            shortlisted += 1
        else:
            result["Decision"] = "Rejected"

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
