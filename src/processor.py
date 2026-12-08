import re
from collections.abc import Iterable

SKILLS_DB = [
    "python", "sql", "machine learning", "data analysis",
    "pandas", "numpy", "excel", "power bi", "tableau",
    "deep learning", "nlp", "statistics", "java", "c++"
]

def clean_text(text):
    """Lowercase text and replace punctuation with spaces."""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
    return text

def normalize_skill(skill: str) -> str:
    """Normalize a skill label for matching against resume text."""
    value = skill.lower().strip()
    if value in {"c++", "c#"}:
        return value
    return re.sub(r"[^a-z0-9]+", " ", value).strip()


def extract_skills(text: str, additional_skills: Iterable[str] = ()) -> list[str]:
    """Find built-in skills and any additional job-specific skill labels."""
    found = []
    t = text.lower()
    for skill in SKILLS_DB:
        if skill in t:
            found.append(skill)

    normalized_text = normalize_skill(text)
    for raw_skill in additional_skills:
        skill = normalize_skill(raw_skill)
        if not skill:
            continue
        if skill in {"c++", "c#"}:
            if skill in t:
                found.append(skill)
            continue
        pattern = r"(?<![a-z0-9])" + r"\s+".join(
            re.escape(part) for part in skill.split()
        ) + r"(?![a-z0-9])"
        if re.search(pattern, normalized_text):
            found.append(skill)
    return list(set(found))

def extract_experience(text):
    """Return the largest whole-year experience value mentioned in text."""
    matches = re.findall(r'(\d+)\+?\s*(years|year)', text.lower())
    if matches:
        return max(int(m[0]) for m in matches)
    return 0
