# Evaluation dataset

This local evaluation set contains 20 fictional resumes and three job descriptions. Eight resumes reuse the checked-in synthetic demo bundle; twelve additional profiles and two job descriptions were created for evaluation. No real candidate data is included.

`labels.csv` has one row per job-description/resume pair. At the user's request, the current values are provisional assistant-generated ratings using this guide:

- `0`: unrelated to the role requirements.
- `1`: limited overlap; most core requirements are not evidenced.
- `2`: partial fit with meaningful relevant skills and notable gaps.
- `3`: strong evidence for the role's must-have requirements.

The ratings are based on resume evidence against each specific job description. They are not independent human ground truth, so treat the reported ranking metrics as an initial consistency check. Review or replace these values before presenting them as human evaluation results. The runner ignores blank relevance cells if you later choose to rate only a subset.

`jd_requirements.json` contains the structured requirements used to run JD-aware ranking offline without LLM calls. Optional LLM evaluation can be enabled separately; none of the 15 candidate-analysis attempts in the recorded run returned valid output. A separate diagnostic call reported `provider_error`.
