# Evaluation dataset

This local evaluation set contains 20 fictional resumes and three job descriptions. Eight resumes reuse the checked-in synthetic demo bundle; twelve additional profiles and two job descriptions were created for evaluation. No real candidate data is included.

`labels.csv` has one row per job-description/resume pair. Fill `relevance` with an integer from 0 to 3 using this guide:

- `0`: unrelated to the role requirements.
- `1`: limited overlap; most core requirements are not evidenced.
- `2`: partial fit with meaningful relevant skills and notable gaps.
- `3`: strong evidence for the role's must-have requirements.

Assess only resume evidence against the specific job description. These are human labels for evaluation, not model-generated scores. You can label a subset first; the runner ignores blank relevance cells.
