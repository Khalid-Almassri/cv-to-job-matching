"""Clean and structure the LiveCareer resume dataset (Stage 1 input).

Pipeline
--------
1. **Section parsing** from ``Resume_html``: LiveCareer renders every CV as
   ``<div class="section">`` blocks with a ``.sectiontitle`` heading. Headings are
   mapped onto canonical sections (summary / skills / experience / education /
   accomplishments / other). Falls back to ``Resume_str`` if the HTML is unusable.
2. **Header (label-leak) handling**: the first block of each CV is a title such as
   ``"ACCOUNTANT"`` or ``"HR MANAGER"`` that almost always contains the category
   name. It is stored in ``cv_title`` and – if ``resumes.strip_title_header`` is
   true – excluded from the modelling text, so Stage-1 classifiers cannot shortcut.
3. **Noise removal**: HTML entities, unicode/mojibake, bullets, anonymisation
   placeholders (``Company Name``, ``City , State``), URLs / e-mails / phones.
4. **Two text views**: ``text_clean`` (case-preserving, for transformers) and
   ``text_lex`` (lower-cased, technical tokens such as C++ / C# / .NET protected).
5. **Seniority + experience span** heuristics (for Stage-4 error analysis).
6. **Filtering & dedup**, then a **stratified 70/15/15 split** (seed from config).

Output: ``paths.resumes_clean`` (parquet) + ``reports/resumes_summary.json``.

Usage:
    python -m src.data_prep.clean_resumes [--config CFG] [--input CSV] [--output PARQUET]
"""

from __future__ import annotations

import argparse
import re
from typing import Any

import pandas as pd
from bs4 import BeautifulSoup
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from src.utils.common import resolve, save_df, save_json, setup
from src.utils.seniority import (
    combine_seniority,
    estimate_years_experience,
    seniority_from_title,
    seniority_from_years,
)
from src.utils.text import basic_clean, to_lexical

CANONICAL_SECTIONS: tuple[str, ...] = ("summary", "skills", "experience", "education", "accomplishments", "other")

# Heading keyword -> canonical section. Checked in order; first match wins.
SECTION_KEYWORDS: list[tuple[str, str]] = [
    (r"skill|highlight|qualification|competenc|strength|expertise|proficienc|technical|computer|software|tools", "skills"),
    (r"experience|employment|work history|career history|professional history|military", "experience"),
    (r"education|training|certific|licen|degree|academic|course", "education"),
    (r"summary|profile|objective|overview|career focus|about", "summary"),
    (r"accomplishment|achievement|award|honou?r|publication|presentation|project", "accomplishments"),
]
_SECTION_RX = [(re.compile(p, re.IGNORECASE), s) for p, s in SECTION_KEYWORDS]

# LiveCareer anonymisation placeholders and template junk.
PLACEHOLDER_PATTERNS: list[str] = [
    r"\bCompany Name\b",
    r"\bCity\s*,\s*State\b",
    r"\bCity\b\s*[－\-–—]\s*\bState\b",
    r"\bStreet Address\b",
    r"\bZip Code\b",
    r"\[[^\]]{0,40}\]",          # "[Company Name]" style brackets
    r"\s[－–—]\s",            # stray full-width / em dashes used as separators
]
_PLACEHOLDER_RX = re.compile("|".join(PLACEHOLDER_PATTERNS), re.IGNORECASE)


def canonical_section(heading: str) -> str:
    """Map a free-text section heading to one of :data:`CANONICAL_SECTIONS`."""
    for rx, name in _SECTION_RX:
        if rx.search(heading or ""):
            return name
    return "other"


def remove_placeholders(text: str) -> str:
    """Strip LiveCareer anonymisation placeholders and collapse whitespace."""
    t = _PLACEHOLDER_RX.sub(" ", text)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"(\s*,\s*){2,}", ", ", t)
    return re.sub(r"\n\s*\n+", "\n", t).strip()


def parse_resume_html(html_doc: str) -> tuple[str, dict[str, str]]:
    """Parse a LiveCareer HTML resume into ``(header_title, {section: text})``.

    The header is the text of the first ``div.section`` that has no
    ``.sectiontitle`` (LiveCareer's NAME block, which holds the CV title).
    """
    sections: dict[str, list[str]] = {s: [] for s in CANONICAL_SECTIONS}
    header = ""
    if not isinstance(html_doc, str) or "<div" not in html_doc:
        return header, {k: "" for k in sections}
    soup = BeautifulSoup(html_doc, "html.parser")
    blocks = soup.select("div.section")
    for i, block in enumerate(blocks):
        title_el = block.select_one(".sectiontitle")
        heading = title_el.get_text(" ", strip=True) if title_el else ""
        if title_el:
            title_el.decompose()
        # newline only after block-level elements; inline <span>s are joined with spaces
        for el in block.find_all(["div", "p", "li", "br", "tr", "ul"]):
            el.append("\n")
        body = re.sub(r"[ \t]*\n[ \t\n]*", "\n", block.get_text(" ")).strip()
        body = re.sub(r"\s+([,.;:])", r"\1", body)
        if not heading and i == 0:
            header = body
            continue
        sections[canonical_section(heading)].append(body)
    return header, {k: "\n".join(v) for k, v in sections.items()}


def split_header_from_plain(text: str) -> tuple[str, str]:
    """Fallback for ``Resume_str``: header is the text before the first run of 2+ spaces/newline."""
    t = (text or "").strip()
    m = re.search(r"\s{2,}|\n", t)
    return (t[: m.start()], t[m.end():]) if m else (t, "")


def clean_resume_row(row: pd.Series, cfg: dict[str, Any]) -> dict[str, Any]:
    """Clean a single resume row and return the structured record."""
    tcfg, rcfg = cfg["text"], cfg["resumes"]
    pii = bool(tcfg.get("remove_urls_emails_phones", True))
    header, secs = parse_resume_html(row.get("Resume_html", ""))
    parsed_ok = sum(len(v) for v in secs.values()) > 100

    if not parsed_ok:  # fall back to the plain-text column
        header, body = split_header_from_plain(row.get("Resume_str", ""))
        secs = {s: "" for s in CANONICAL_SECTIONS}
        secs["other"] = body

    secs = {k: remove_placeholders(basic_clean(v, remove_pii=pii)) for k, v in secs.items()}
    cv_title = remove_placeholders(basic_clean(header, remove_pii=pii)).replace("\n", " / ")

    ordered = [secs[s] for s in ("summary", "skills", "experience", "education", "accomplishments", "other") if secs[s]]
    body = "\n".join(ordered)
    text_clean = body if rcfg.get("strip_title_header", True) else f"{cv_title}\n{body}".strip()
    text_lex = to_lexical(
        text_clean,
        normalize_tech=bool(tcfg.get("normalize_tech_tokens", True)),
        acronyms=bool(tcfg.get("expand_acronyms", False)),
    )
    years = estimate_years_experience(secs["experience"])
    return {
        "cv_id": str(row["ID"]),
        "category": str(row["Category"]).strip().upper(),
        "cv_title": cv_title,
        **{f"sec_{k}": v for k, v in secs.items()},
        "text_clean": text_clean,
        "text_lex": text_lex,
        "n_chars": len(text_clean),
        "n_tokens": len(text_lex.split()),
        "parsed_from_html": parsed_ok,
        "years_experience": years,
        "seniority": combine_seniority(seniority_from_title(cv_title), seniority_from_years(years)),
    }


def stratified_split(df: pd.DataFrame, label: str, fracs: dict[str, float], seed: int) -> pd.Series:
    """Return a ``split`` column (train/val/test) stratified on ``label``."""
    assert abs(sum(fracs.values()) - 1.0) < 1e-6, "split fractions must sum to 1"
    idx_train, idx_tmp = train_test_split(
        df.index, test_size=1 - fracs["train"], stratify=df[label], random_state=seed
    )
    rel_test = fracs["test"] / (fracs["val"] + fracs["test"])
    idx_val, idx_test = train_test_split(
        idx_tmp, test_size=rel_test, stratify=df.loc[idx_tmp, label], random_state=seed
    )
    split = pd.Series("train", index=df.index)
    split.loc[idx_val] = "val"
    split.loc[idx_test] = "test"
    return split


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="Path to config.yaml")
    ap.add_argument("--input", default=None, help="Override paths.resumes_csv")
    ap.add_argument("--output", default=None, help="Override paths.resumes_clean")
    ap.add_argument("--keep-header", action="store_true", help="Keep the CV title in the modelling text (leaks label!)")
    args = ap.parse_args(argv)

    cfg, log = setup("clean_resumes", args.config)
    if args.keep_header:
        cfg["resumes"]["strip_title_header"] = False
    seed = int(cfg["project"]["seed"])
    src = resolve(args.input or cfg["paths"]["resumes_csv"])
    raw = pd.read_csv(src)
    log.info("Loaded %d raw resumes from %s", len(raw), src)

    tqdm.pandas(desc="cleaning resumes")
    df = pd.DataFrame(raw.progress_apply(lambda r: clean_resume_row(r, cfg), axis=1).tolist())

    stats: dict[str, Any] = {"raw": len(raw), "html_parse_fallbacks": int((~df.parsed_from_html).sum())}
    short = df.n_chars < int(cfg["resumes"]["min_chars"])
    stats["dropped_too_short"] = int(short.sum())
    df = df[~short]
    if cfg["resumes"].get("drop_duplicates", True):
        dup = df.duplicated("text_lex")
        stats["dropped_duplicates"] = int(dup.sum())
        df = df[~dup]
    df = df.reset_index(drop=True)

    df["split"] = stratified_split(df, "category", cfg["resumes"]["split"], seed)
    stats["final"] = len(df)
    stats["split_counts"] = df.split.value_counts().to_dict()
    stats["category_counts"] = df.category.value_counts().to_dict()
    stats["title_contains_category_rate"] = float(
        (df.apply(lambda r: r.category.replace("-", " ").lower() in r.cv_title.lower(), axis=1)).mean()
    )
    stats["median_tokens"] = float(df.n_tokens.median())
    stats["seniority_counts"] = df.seniority.value_counts().to_dict()

    save_df(df, args.output or cfg["paths"]["resumes_clean"], log)
    save_json(stats, resolve(cfg["paths"]["reports_dir"]) / "resumes_summary.json")
    log.info("Resume stats: %s", {k: v for k, v in stats.items() if not isinstance(v, dict)})
    log.info("Split counts: %s", stats["split_counts"])


if __name__ == "__main__":
    main()
