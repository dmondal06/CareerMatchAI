"""Explainable resume-to-job matching using lightweight NLP."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass


SKILLS = {
    "python", "java", "javascript", "typescript", "c++", "c#", "kotlin", "sql",
    "react", "node.js", "flask", "django", "fastapi", "spring", "aws", "azure",
    "gcp", "docker", "kubernetes", "git", "firebase", "pytorch", "tensorflow",
    "scikit-learn", "machine learning", "artificial intelligence", "nlp",
    "computer vision", "data structures", "algorithms", "rest api", "agile",
    "linux", "postgresql", "mongodb", "redis", "spark", "pandas", "numpy",
}

ALIASES = {
    "nodejs": "node.js",
    "node js": "node.js",
    "restful api": "rest api",
    "rest apis": "rest api",
    "google cloud platform": "gcp",
    "natural language processing": "nlp",
    "ml": "machine learning",
    "ai": "artificial intelligence",
    "sklearn": "scikit-learn",
}

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in",
    "is", "it", "of", "on", "or", "that", "the", "to", "using", "with", "you",
    "your", "we", "will", "our", "this", "have", "has", "job", "role",
}


@dataclass(frozen=True)
class MatchResult:
    score: int
    semantic_score: int
    skill_score: int
    matched_skills: tuple[str, ...]
    missing_skills: tuple[str, ...]
    recommendations: tuple[str, ...]


def _normalize(text: str) -> str:
    normalized = text.lower()
    for alias, canonical in ALIASES.items():
        normalized = re.sub(rf"\b{re.escape(alias)}\b", canonical, normalized)
    return normalized


def _tokens(text: str) -> list[str]:
    return [
        token for token in re.findall(r"[a-z][a-z0-9+#.-]*", _normalize(text))
        if token not in STOP_WORDS and len(token) > 1
    ]


def extract_skills(text: str) -> set[str]:
    normalized = _normalize(text)
    return {
        skill for skill in SKILLS
        if re.search(rf"(?<!\w){re.escape(skill)}(?!\w)", normalized)
    }


def _cosine_similarity(left: str, right: str) -> float:
    left_counts = Counter(_tokens(left))
    right_counts = Counter(_tokens(right))
    vocabulary = set(left_counts) | set(right_counts)
    if not vocabulary:
        return 0.0

    # Two-document TF-IDF emphasizes meaningful shared terms.
    left_vector: dict[str, float] = {}
    right_vector: dict[str, float] = {}
    for term in vocabulary:
        documents_with_term = int(term in left_counts) + int(term in right_counts)
        idf = math.log((2 + 1) / (documents_with_term + 1)) + 1
        left_vector[term] = left_counts[term] * idf
        right_vector[term] = right_counts[term] * idf

    dot_product = sum(left_vector[t] * right_vector[t] for t in vocabulary)
    left_norm = math.sqrt(sum(value**2 for value in left_vector.values()))
    right_norm = math.sqrt(sum(value**2 for value in right_vector.values()))
    return dot_product / (left_norm * right_norm) if left_norm and right_norm else 0.0


def analyze_match(resume: str, job_description: str) -> MatchResult:
    if not resume.strip() or not job_description.strip():
        raise ValueError("Both a resume and job description are required.")

    resume_skills = extract_skills(resume)
    job_skills = extract_skills(job_description)
    matched = resume_skills & job_skills
    missing = job_skills - resume_skills

    semantic_score = round(_cosine_similarity(resume, job_description) * 100)
    skill_score = round(len(matched) / len(job_skills) * 100) if job_skills else semantic_score
    score = round((semantic_score * 0.45) + (skill_score * 0.55))

    recommendations: list[str] = []
    if missing:
        priority = ", ".join(sorted(missing)[:5])
        recommendations.append(f"Address these priority skills: {priority}.")
    if semantic_score < 55:
        recommendations.append(
            "Mirror relevant terminology from the job description in your experience bullets."
        )
    if len(_tokens(resume)) < 100:
        recommendations.append(
            "Add measurable accomplishments and project outcomes to strengthen your resume."
        )
    if not recommendations:
        recommendations.append(
            "Strong alignment—focus your application on measurable impact using the matched skills."
        )

    return MatchResult(
        score=max(0, min(100, score)),
        semantic_score=semantic_score,
        skill_score=skill_score,
        matched_skills=tuple(sorted(matched)),
        missing_skills=tuple(sorted(missing)),
        recommendations=tuple(recommendations),
    )
