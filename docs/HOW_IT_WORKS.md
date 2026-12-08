# How the resume screening project works

## Project in five sentences

This AI-powered project reads PDF or DOCX resumes and ranks them against a job description using TF-IDF, semantic embeddings, skill matching, and experience scoring. Its GenAI layer uses an LLM API to extract job requirements and, for shortlisted candidates, provide summaries and interview questions. Prompt engineering here means the system prompt plus the task prompts in `src/prompts.py`, which guide the LLM's job-understanding, candidate-analysis, and interview-question requests. Resume text is redacted before it is sent for candidate analysis, and quoted evidence is checked against the redacted text. The dashboard displays results for a recruiter to review; the score is a screening aid, not a hiring decision.

## Pipeline

1. **Upload:** The Streamlit page accepts one job description and multiple PDF/DOCX files. The API enforces the configured maximum of 20 resumes and 5 MB per file by default.
2. **Parse:** `pdfplumber` extracts text from PDFs; `python-docx` extracts paragraph text from DOCX files.
3. **Redact:** After ranking, common names, emails, phone numbers, addresses, and links are removed from a shortlisted resume before candidate text is sent to the LLM. Ranking itself uses the extracted text.
4. **Score:** The scorer calculates TF-IDF similarity, semantic similarity, weighted skill overlap, experience, section signals, and a consistency term. It combines them into a fixed score and sorts candidates from highest to lowest.
5. **Understand the job description:** When AI analysis is enabled and configured, an LLM returns Pydantic-validated job requirements: role title, must-have skills, nice-to-have skills, minimum experience, and responsibilities. Must-have and nice-to-have skills affect skill weights. If this call fails, ranking continues with skills detected directly in the job description.
6. **Select the top five:** Candidates must meet `MIN_SCORE` and rank within the top five to be shortlisted. The Streamlit app passes `SHORTLIST_SIZE = 5`; the API can request fewer, but the shortlist is capped at five.
7. **Analyze candidates:** Only shortlisted candidates receive LLM candidate summaries and interview questions. The candidate analysis contains fit, strengths, gaps, and two or three requested evidence excerpts. The interview schema requests three technical questions, one gap question, and one behavioral question.
8. **Verify and show results:** Pydantic validates the LLM response shapes. Evidence excerpts that are not exact text in the redacted resume are removed. The UI displays the ranking, insights, questions, and can export a CSV. If an LLM call fails, the baseline ranking remains available and the UI shows a warning.

## What each file does

- `app.py` — Streamlit dashboard, resume upload, candidate views, and CSV export.
- `api.py` — FastAPI health check and `/analyze` and `/rank` upload endpoints.
- `main.py` — Older folder-based command-line ranking entry point using `data/` and `resumes/`.
- `src/client.py` — Routes the UI request to the configured HTTP API or local service.
- `src/service.py` — Parses uploads, coordinates job understanding, ranking, redaction, and candidate analysis.
- `src/scorer.py` — Calculates hybrid scores, sorts candidates, and assigns shortlist decisions.
- `src/semantic.py` — Gets local or API embeddings and falls back to TF-IDF when embedding calls fail.
- `src/processor.py` — Cleans text and detects skills and years of experience.
- `src/extractor.py` — Extracts text from PDF and DOCX files.
- `src/redact.py` — Removes common personal identifiers and checks evidence excerpts.
- `src/llm.py` — Calls the configured OpenAI-compatible LLM, validates responses, retries limited failures, and caches valid outputs.
- `src/prompts.py` — Builds prompts for job requirements, candidate analysis, and interview questions.
- `src/schemas.py` — Defines Pydantic response and API request schemas.
- `src/config.py` — Reads settings from environment variables or Streamlit secrets and loads `.env` when available.
- `src/cooldown.py` — Limits how often one Streamlit session starts an AI-backed run.
- `src/utils.py` — Loads and cleans resumes for the older command-line entry point.
- `tests/test_ai_workflow.py` — Tests validation, fallback, redaction, evidence checks, and client routing with mocks and inline data.
- `requirements.txt` — Runtime Python packages; `requirements-dev.txt` adds pytest.
- `.env.example` — Names and example values for optional configuration; `.env` holds private local settings.
- `data/job_description.txt` — Job description used by the older command-line entry point.
- `resumes/` — Local resume inputs for the older command-line entry point.
- `images/` — Screenshots embedded in the README.
- `docs/HOW_IT_WORKS.md` — This beginner-friendly project explainer.

## Key ideas in simple terms

**TF-IDF:** A word-count method that gives more weight to terms that are common in one document but uncommon across the set. The app compares each resume vector with the job-description vector using cosine similarity.

**Embeddings and cosine similarity:** An embedding model turns text into a list of numbers that represents meaning. Cosine similarity compares the direction of two number lists; a higher value means the texts are more similar. The configured backend can be the local sentence-transformer model or the Gemini embedding API.

**Hybrid score:** The code first scales TF-IDF by `2.5` and embedding similarity by `1.7`, each capped at `1.0`. Similarity contributes `30%` of the score, split equally between TF-IDF and embeddings; skill match contributes `30%`, experience `15%`, section signals `10%`, and similarity consistency `10%`. A `0.15` penalty applies when more than 60% of detected job skills are missing. Must-have skills have weight multiplier `2.0`, nice-to-have skills `0.75`, and other skills `1.0`, before phrase-length and job-description-frequency boosts.

**Minimum shortlist score:** The final score is the weighted score without batch normalization, and TF-IDF is calculated per resume/JD pair, so adding other candidates does not change a resume's score. `MIN_SCORE` defaults to `0.65`; in the four retained manual test resumes, the weak profile scored `0.323` while the other three scored `0.712` or higher, so this cutoff filters that weak example and retains the stronger ones.

**Why the LLM sees only the top five:** Ranking all resumes does not require an LLM. Candidate summaries and questions need additional calls, so limiting those calls to the shortlist reduces latency and API usage. The value comes from `SHORTLIST_SIZE = 5` in `src/scorer.py` for the UI default.

**Redaction:** A small set of regexes and rules replaces common names, email addresses, phone numbers, address lines, and links with redaction markers. This reduces exposure of personal details but cannot guarantee that every identifier is found.

**Evidence verification:** The app keeps a proposed evidence excerpt only if the exact text appears in the redacted resume. This catches invented quotations; it does not establish that the model's conclusion is correct.

**Structured JSON and Pydantic:** Each LLM task has a Pydantic schema. For example, fit must be `Strong`, `Moderate`, or `Weak`; candidate evidence must contain two or three snippets; and interview questions must contain exactly three technical questions plus the gap and behavioral questions. Invalid responses are retried for correction, then treated as unavailable.

**Fallback behavior:** If embeddings fail, the semantic-similarity component uses TF-IDF and the UI displays an embedding warning. If job understanding or candidate analysis fails, baseline scores remain available; requirements fall back to skills found in the JD and unavailable candidate insights show warnings. Disabling AI skips LLM calls while retaining ranking.

## Likely interview questions

1. **What problem does this project solve?** It gives a recruiter a ranked shortlist and evidence-oriented summaries to help organize manual resume review.
2. **What happens to an uploaded PDF?** `pdfplumber` extracts its text, which is cleaned for scoring; common identifiers are redacted before shortlisted text is sent to the LLM.
3. **How does TF-IDF help?** It compares important job-description words with the words in each resume.
4. **What do embeddings add?** They can match related meaning even when a resume and JD do not use exactly the same wording.
5. **How is the final score made?** Similarity, weighted skills, experience, sections, and consistency are combined using the weights documented above, then normalized.
6. **How are must-have skills treated?** The scorer gives a detected must-have skill a `2.0` priority multiplier; a nice-to-have gets `0.75` and a regular skill gets `1.0`, with additional phrase and frequency boosts.
7. **Why only analyze five candidates with the LLM?** The UI's default shortlist is five, which limits expensive or slow candidate-analysis calls to the strongest ranked profiles.
8. **How do you reduce hallucinated evidence?** Pydantic enforces the response structure and the app removes evidence excerpts that do not exactly occur in the redacted resume.
9. **What happens when an API is unavailable?** Embeddings fall back to TF-IDF; failed LLM calls leave the numeric ranking available and produce warnings for missing AI analysis.
10. **What does the API provide?** `/health` checks service availability; `/analyze` and `/rank` accept a job description and uploaded resumes and return ranked results.
11. **What are the limitations?** Text extraction and skill matching can miss context, redaction can miss identifiers, LLM explanations may be wrong, and the score is not validated against job performance or free from bias.
12. **How would you evaluate it?** Build a representative resume/JD set, have multiple people label relevance independently, compare ranking metrics such as NDCG@5 and Spearman correlation, inspect errors and subgroup impacts, and validate AI evidence and output quality. This repository no longer includes a labeled evaluation set, so those results would need to be collected separately.
