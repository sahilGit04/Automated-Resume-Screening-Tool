from src.utils import SKILLS_DB

def extract_skills(text):
    text = text.lower()
    found_skills = []

    for skill in SKILLS_DB:
        if skill in text:
            found_skills.append(skill)

    return list(set(found_skills))

def skill_match(resume_skills, jd_skills):
    if len(jd_skills) == 0:
        return 0
    
    match = set(resume_skills) & set(jd_skills)
    return len(match) / len(jd_skills)