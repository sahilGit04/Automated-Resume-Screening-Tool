import os
import pandas as pd
from src.utils import load_resumes
from src.scorer import score_resumes

if __name__ == "__main__":
    jd_path = "data/job_description.txt"
    if not os.path.exists(jd_path):
        raise FileNotFoundError("Create data/job_description.txt")

    jd = open(jd_path, "r", encoding="utf-8").read().lower()

    names, resumes = load_resumes("resumes/")
    results = score_resumes(names, resumes, jd)

    df = pd.DataFrame(results)
    os.makedirs("outputs", exist_ok=True)
    df.to_csv("outputs/results.csv", index=False)

    print(df if not df.empty else "No valid resumes found.")