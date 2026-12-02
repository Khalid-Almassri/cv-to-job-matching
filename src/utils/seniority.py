"""Seniority heuristics shared by resumes and job postings (used in Stage 4 error analysis).

Ordinal scale::

    0 intern | 1 entry | 2 mid | 3 senior | 4 lead/manager | 5 director | 6 executive
"""

from __future__ import annotations

import re

SENIORITY_LEVELS: dict[str, int] = {
    "intern": 0, "entry": 1, "mid": 2, "senior": 3, "lead": 4, "director": 5, "executive": 6,
}

# LinkedIn `formatted_experience_level` -> ordinal label
LINKEDIN_EXPERIENCE_MAP: dict[str, str] = {
    "Internship": "intern",
    "Entry level": "entry",
    "Associate": "mid",
    "Mid-Senior level": "senior",
    "Director": "director",
    "Executive": "executive",
}

# Checked top-down; first hit wins (most senior first so "Senior Director" -> director).
_TITLE_RULES: list[tuple[str, str]] = [
    (r"\b(chief|ceo|cfo|cto|coo|cio|cmo|chro|president|founder|partner|owner|evp|svp|vice president|vp|head of)\b", "executive"),
    (r"\b(director|dir\.)\b", "director"),
    (r"\b(manager|mgr|lead|principal|supervisor|superintendent|team lead|foreman|head)\b", "lead"),
    (r"\b(senior|sr\.?|staff|expert|iii|iv|level 3|level iii)\b", "senior"),
    (r"\b(intern|internship|co-?op|trainee|apprentice|student|extern)\b", "intern"),
    (r"\b(junior|jr\.?|entry[- ]level|graduate|new grad|assistant|associate i|level 1|\bi\b)\b", "entry"),
]
_TITLE_RX = [(re.compile(p, re.IGNORECASE), lab) for p, lab in _TITLE_RULES]
_YEAR_RX = re.compile(r"\b(19[6-9]\d|20[0-2]\d)\b")


def seniority_from_title(title: str) -> str | None:
    """Return a seniority label inferred from a job/CV title, or ``None`` if no cue."""
    if not isinstance(title, str):
        return None
    for rx, lab in _TITLE_RX:
        if rx.search(title):
            return lab
    return None


def estimate_years_experience(experience_text: str) -> float | None:
    """Rough career span (max year - min year) from an experience section, capped at 45."""
    years = [int(y) for y in _YEAR_RX.findall(experience_text or "")]
    if len(years) < 2:
        return None
    return float(min(max(years) - min(years), 45))


def seniority_from_years(years: float | None) -> str | None:
    """Map an approximate career span to a seniority label."""
    if years is None:
        return None
    # Year spans are noisy (career gaps, education years), so cap at "senior";
    # lead/director/executive are only assigned from explicit title cues.
    if years < 2:
        return "entry"
    if years < 5:
        return "mid"
    return "senior"


def combine_seniority(title_label: str | None, fallback_label: str | None) -> str:
    """Prefer an explicit title cue, then the fallback, else ``"mid"``."""
    return title_label or fallback_label or "mid"
