"""Evaluate screening rankings against a user-provided relevance CSV."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from statistics import mean
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.extractor import extract_text_from_docx, extract_text_from_pdf
from src.llm import LLMClient
from src.processor import clean_text
from src.prompts import candidate_analysis_prompt, jd_requirements_prompt
from src.redact import redact_resume, verify_evidence_snippets
from src.scorer import score_resumes, tfidf_similarity
from src.schemas import CandidateAnalysis, JDRequirements


METHODS = ("TF-IDF only", "Hybrid", "Hybrid + JD-aware skills")
LABEL_COLUMNS = {"job_description_file", "resume_file", "relevance"}


@dataclass
class LLMStats:
    """Aggregate structured-output, evidence, and latency measurements."""

    attempts: int = 0
    valid_outputs: int = 0
    evidence_count: int = 0
    verified_evidence_count: int = 0
    candidate_latencies: list[float] = field(default_factory=list)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--labels",
        type=Path,
        default=REPO_ROOT / "eval" / "labels.csv",
        help="CSV with job_description_file, resume_file, relevance columns.",
    )
    parser.add_argument(
        "--requirements-json",
        type=Path,
        help="Optional JDRequirements JSON keyed by job-description path or filename.",
    )
    parser.add_argument(
        "--with-llm",
        action="store_true",
        help="Use the configured free-tier LLM for JD parsing and candidate analysis.",
    )
    args = parser.parse_args()

    if not args.labels.exists():
        print(f"Labels file not found: {args.labels}")
        print("Add your manually assigned relevance labels (0-3), then rerun this command.")
        print_report({}, {}, llm_mode=args.with_llm, no_labels=True)
        return 0

    groups = load_labelled_groups(args.labels)
    if not groups:
        print(f"No relevance values have been filled in {args.labels} yet.")
        print("Fill the relevance column with 0, 1, 2, or 3, then rerun this command.")
        print_report({}, {}, llm_mode=args.with_llm, no_labels=True)
        return 0
    requirements_map = load_requirements(args.requirements_json)
    llm_client = LLMClient() if args.with_llm else None
    llm_stats = LLMStats()
    metric_values: dict[str, dict[str, list[float]]] = {
        method: {"spearman": [], "ndcg": []} for method in METHODS
    }

    for jd_path, rows in groups.items():
        jd_text = read_text(jd_path)
        names = [f"{index}:{row['resume_file'].name}" for index, row in enumerate(rows)]
        resume_texts = [clean_text(read_text(row["resume_file"])) for row in rows]
        relevance = [row["relevance"] for row in rows]
        requirements = requirements_map.get(jd_path.relative_to(REPO_ROOT).as_posix())
        if requirements is None:
            requirements = requirements_map.get(jd_path.name)

        if llm_client is not None and requirements is None:
            started = time.perf_counter()
            llm_stats.attempts += 1
            try:
                requirements = llm_client.generate_json(
                    jd_requirements_prompt(jd_text), JDRequirements
                )
            except Exception:
                requirements = None
            if requirements is not None:
                llm_stats.valid_outputs += 1
            print(f"JD requirements: {jd_path.name} ({time.perf_counter() - started:.2f}s)")

        tfidf_scores = tfidf_similarity(resume_texts, jd_text).reshape(-1).tolist()
        hybrid = score_resumes(names, resume_texts, jd_text, top_n=len(names))
        hybrid_scores = {row["Resume"]: row["Score"] for row in hybrid}
        scores_by_method: dict[str, list[float]] = {
            "TF-IDF only": tfidf_scores,
            "Hybrid": [hybrid_scores[name] for name in names],
        }

        if requirements is not None:
            jd_aware = score_resumes(
                names,
                resume_texts,
                jd_text,
                top_n=len(names),
                jd_requirements=requirements,
            )
            aware_scores = {row["Resume"]: row["Score"] for row in jd_aware}
            scores_by_method["Hybrid + JD-aware skills"] = [
                aware_scores[name] for name in names
            ]
        elif args.requirements_json and not args.with_llm:
            print(f"JD requirements missing for {jd_path.name}; JD-aware metrics skipped.")

        for method, scores in scores_by_method.items():
            correlation = spearman_correlation(relevance, scores)
            ndcg = ndcg_at_k(relevance, scores, 5)
            if correlation is not None:
                metric_values[method]["spearman"].append(correlation)
            metric_values[method]["ndcg"].append(ndcg)

        if llm_client is not None:
            rank_scores = scores_by_method.get("Hybrid + JD-aware skills", hybrid_scores)
            top_indices = sorted(range(len(names)), key=lambda index: rank_scores[index], reverse=True)[:5]
            for index in top_indices:
                prompt = candidate_analysis_prompt(
                    jd_text,
                    redact_resume(read_text(rows[index]["resume_file"])),
                    requirements.must_have_skills if requirements else [],
                )
                started = time.perf_counter()
                llm_stats.attempts += 1
                try:
                    analysis = llm_client.generate_json(prompt, CandidateAnalysis)
                except Exception:
                    analysis = None
                elapsed = time.perf_counter() - started
                llm_stats.candidate_latencies.append(elapsed)
                if analysis is None:
                    continue
                llm_stats.valid_outputs += 1
                verified = verify_evidence_snippets(
                    analysis.evidence_snippets,
                    redact_resume(read_text(rows[index]["resume_file"])),
                )
                llm_stats.evidence_count += len(analysis.evidence_snippets)
                llm_stats.verified_evidence_count += len(verified)

    print_report(metric_values, llm_stats, llm_mode=args.with_llm)
    return 0


def load_labelled_groups(labels_path: Path) -> dict[Path, list[dict[str, Any]]]:
    """Load labels, validating paths and the 0-3 relevance scale."""
    groups: dict[Path, list[dict[str, Any]]] = defaultdict(list)
    with labels_path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        columns = set(reader.fieldnames or [])
        if not LABEL_COLUMNS.issubset(columns):
            required = ", ".join(sorted(LABEL_COLUMNS))
            raise ValueError(f"{labels_path} must contain columns: {required}")
        for line_number, row in enumerate(reader, start=2):
            jd_path = resolve_repo_path(row["job_description_file"])
            resume_path = resolve_repo_path(row["resume_file"])
            if not jd_path.is_file() or not resume_path.is_file():
                raise FileNotFoundError(f"Missing JD or resume referenced on CSV line {line_number}.")
            relevance_text = (row.get("relevance") or "").strip()
            if not relevance_text:
                continue
            try:
                relevance = int(relevance_text)
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid relevance on CSV line {line_number}.") from error
            if relevance not in range(4):
                raise ValueError(f"Relevance must be 0, 1, 2, or 3 (line {line_number}).")
            groups[jd_path].append({"resume_file": resume_path, "relevance": relevance})
    return dict(groups)


def resolve_repo_path(value: str) -> Path:
    """Resolve a dataset path relative to the repository root."""
    path = Path(value)
    return (path if path.is_absolute() else REPO_ROOT / path).resolve()


def read_text(path: Path) -> str:
    """Extract text from a PDF/DOCX or read a UTF-8 text file."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return extract_text_from_pdf(path)
    if suffix == ".docx":
        return extract_text_from_docx(path)
    if suffix in {".txt", ".md"}:
        return path.read_text(encoding="utf-8")
    raise ValueError(f"Unsupported evaluation file: {path}")


def load_requirements(path: Path | None) -> dict[str, JDRequirements]:
    """Load optional manually provided JD requirements without making API calls."""
    if path is None:
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {key: JDRequirements.model_validate(value) for key, value in raw.items()}


def spearman_correlation(relevance: list[int], predictions: list[float]) -> float | None:
    """Compute Spearman correlation using average ranks for ties."""
    if len(relevance) < 2:
        return None
    relevance_ranks = average_ranks(relevance)
    prediction_ranks = average_ranks(predictions)
    return pearson_correlation(relevance_ranks, prediction_ranks)


def average_ranks(values: list[int] | list[float]) -> list[float]:
    """Return one-based average ranks, assigning tied values their mean rank."""
    ordered = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and values[ordered[end]] == values[ordered[start]]:
            end += 1
        rank = (start + 1 + end) / 2
        for position in range(start, end):
            ranks[ordered[position]] = rank
        start = end
    return ranks


def pearson_correlation(left: list[float], right: list[float]) -> float | None:
    """Compute Pearson correlation without adding an evaluation dependency."""
    left_mean, right_mean = mean(left), mean(right)
    numerator = sum((a - left_mean) * (b - right_mean) for a, b in zip(left, right))
    left_sum = sum((value - left_mean) ** 2 for value in left)
    right_sum = sum((value - right_mean) ** 2 for value in right)
    denominator = math.sqrt(left_sum * right_sum)
    return numerator / denominator if denominator else None


def ndcg_at_k(relevance: list[int], predictions: list[float], k: int) -> float:
    """Compute NDCG@k with graded relevance gains."""
    order = sorted(range(len(predictions)), key=lambda index: predictions[index], reverse=True)[:k]
    ideal = sorted(relevance, reverse=True)[:k]
    dcg = sum((2**relevance[index] - 1) / math.log2(rank + 2) for rank, index in enumerate(order))
    ideal_dcg = sum((2**value - 1) / math.log2(rank + 2) for rank, value in enumerate(ideal))
    return dcg / ideal_dcg if ideal_dcg else 0.0


def print_report(
    metrics: dict[str, dict[str, list[float]]],
    llm_stats: LLMStats,
    *,
    llm_mode: bool,
    no_labels: bool = False,
) -> None:
    """Print the macro-averaged Markdown report for README use."""
    print("\n| System | Spearman (macro) | NDCG@5 (macro) | LLM JSON-validity | Evidence verification | Avg candidate latency |")
    print("|---|---:|---:|---:|---:|---:|")
    for method in METHODS:
        values = metrics.get(method, {})
        correlation = values.get("spearman", [])
        ndcg = values.get("ndcg", [])
        spearman_text = format_mean(correlation) if correlation else missing_metric(method, no_labels)
        ndcg_text = format_mean(ndcg) if ndcg else missing_metric(method, no_labels)
        if method == "Hybrid + JD-aware skills" and llm_mode and not no_labels:
            json_text = rate_text(llm_stats.valid_outputs, llm_stats.attempts)
            evidence_text = rate_text(llm_stats.verified_evidence_count, llm_stats.evidence_count)
            latency_text = f"{mean(llm_stats.candidate_latencies):.2f}s" if llm_stats.candidate_latencies else "Not measured"
        elif llm_mode:
            json_text = "Shared, see JD-aware row" if not no_labels else "Not measured: labels missing"
            evidence_text = "Shared, see JD-aware row" if not no_labels else "Not measured: labels missing"
            latency_text = "Shared, see JD-aware row" if not no_labels else "Not measured: labels missing"
        else:
            json_text = "Not run (--with-llm)"
            evidence_text = "Not run (--with-llm)"
            latency_text = "Not run (--with-llm)"
        print(f"| {method} | {spearman_text} | {ndcg_text} | {json_text} | {evidence_text} | {latency_text} |")


def missing_metric(method: str, no_labels: bool) -> str:
    """Explain why a ranking metric was not computed."""
    if no_labels:
        return "Not measured: labels missing"
    if method == "Hybrid + JD-aware skills":
        return "Not measured: JD requirements unavailable"
    return "Not measured: insufficient labels"


def format_mean(values: list[float]) -> str:
    """Format a macro average or identify unavailable correlations."""
    return f"{mean(values):.3f}" if values else "Not measured"


def rate_text(passed: int, total: int) -> str:
    """Format a pass rate with its numerator and denominator."""
    return f"{passed / total:.1%} ({passed}/{total})" if total else "Not measured"


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as error:
        print(f"Evaluation error: {error}", file=sys.stderr)
        raise SystemExit(2)
