import re

SKILLS_DB = [
    "python", "sql", "machine learning", "data analysis",
    "pandas", "numpy", "excel", "power bi", "tableau",
    "deep learning", "nlp", "statistics", "java", "c++"
]

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
    return text

def extract_skills(text):
    found = []
    t = text.lower()
    for skill in SKILLS_DB:
        if skill in t:
            found.append(skill)
    return list(set(found))

def extract_experience(text):
    matches = re.findall(r'(\d+)\+?\s*(years|year)', text.lower())
    if matches:
        return max(int(m[0]) for m in matches)
    return 0