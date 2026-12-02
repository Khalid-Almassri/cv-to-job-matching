"""Clean, parse and normalise the LinkedIn Job Postings 2023-2024 dataset (Stage 2 input).

Pipeline
--------
1. **Load & join** ``postings.csv`` with:
   * ``jobs/job_industries.csv`` + ``mappings/industries.csv`` -> ``industries`` (list);
     falls back to ``companies/company_industries.csv`` when a posting has none.
   * ``jobs/job_skills.csv`` + ``mappings/skills.csv`` -> ``functions`` (LinkedIn's
     35 job-function codes, e.g. "Accounting/Auditing", "Information Technology").
2. **Title normalisation**: strip requisition codes, locations, shift/pay/contract
   noise, expand abbreviations (Sr., Mgr, Asst ...), and derive ``title_base`` with
   seniority markers removed (used for rule-based category mapping).
3. **Seniority**: explicit title cue first, else ``formatted_experience_level``.
4. **Section parsing** of the free-text description into ``intro``,
   ``responsibilities``, ``qualifications``, ``skills``, ``benefits``, ``company``
   and ``eeo`` (legal boilerplate) via header detection.
5. **Modelling text**: ``text_clean`` = title + intro + responsibilities +
   qualifications + skills (benefits / company blurb / EEO removed) and the
   lower-cased ``text_lex`` with technical tokens protected.
6. **Filtering**: missing / too-short / non-English descriptions and duplicates.

Output: ``paths.jobs_clean`` (parquet) + ``reports/jobs_summary.json``.

Usage:
    python -m src.data_prep.clean_jobs [--config CFG] [--linkedin-dir DIR] [--output PARQUET] [--limit N]
"""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from src.utils.common import resolve, save_df, save_json, setup
from src.utils.seniority import LINKEDIN_EXPERIENCE_MAP, combine_seniority, seniority_from_title
from src.utils.text import basic_clean, looks_english, to_lexical

# ---------------------------------------------------------------------------
# Title normalisation
# ---------------------------------------------------------------------------
TITLE_ABBREVIATIONS: dict[str, str] = {
    r"\bsr\b\.?": "senior", r"\bjr\b\.?": "junior", r"\bmgr\b\.?": "manager",
    r"\basst\b\.?": "assistant", r"\bassoc\b\.?": "associate", r"\badmin\b\.?": "administrator",
    r"\brep\b\.?": "representative", r"\bcoord\b\.?": "coordinator", r"\bspec\b\.?": "specialist",
    r"\bengr\b\.?": "engineer", r"\bdev\b\.?": "developer", r"\btech\b\.?": "technician",
    r"\bsvc\b\.?": "service", r"\bmgmt\b\.?": "management", r"\bdir\b\.?": "director",
    r"\bexec\b\.?": "executive", r"\bacct\b\.?": "account", r"\bops\b": "operations",
    r"\bvp\b": "vice president", r"\bavp\b": "assistant vice president",
    r"\bsvp\b": "senior vice president", r"\bevp\b": "executive vice president",
    r"\bswe\b": "software engineer", r"\bsde\b": "software development engineer",
    r"\bcsr\b": "customer service representative", r"\bcna\b": "certified nursing assistant",
    r"\blpn\b": "licensed practical nurse", r"\brn\b": "registered nurse",
    r"\bcdl\b": "commercial driver", r"\bhvac\b": "hvac", r"\bqa\b": "quality assurance",
    r"\bui\s*/\s*ux\b": "ui ux", r"\bit\b(?=\s+(?:support|specialist|manager|director|analyst|technician|administrator|project|security|help|service|operations|consultant|auditor|engineer))": "information technology",
}
_ABBR_RX = [(re.compile(p, re.IGNORECASE), r) for p, r in TITLE_ABBREVIATIONS.items()]

TITLE_NOISE_PATTERNS: list[str] = [
    r"\([^)]*\)", r"\[[^\]]*\]",                                   # parentheses / brackets
    r"#\s*\w+", r"\breq(?:uisition)?\s*(?:id|#|no\.?)?\s*[:#]?\s*\w*\d\w*",  # requisition ids
    r"\b\w*\d{4,}\w*\b",                                           # long numeric codes
    r"\$\s?\d[\d,.]*(?:\s*(?:/|per)\s*\w+)?(?:\s*-\s*\$?\s?\d[\d,.]*)?", # pay
    r"\b(?:starting at|up to|sign[- ]on bonus|bonus)\b.*$",
    r"\b(?:full[- ]?time|part[- ]?time|per diem|prn|temporary|temp|contract[- ]to[- ]hire|seasonal|"
    r"remote|hybrid|on[- ]?site|onsite|w2|1099|ft|nights?|days?|weekends?|evenings?|"
    r"\d(?:st|nd|rd|th)\s+shift|shift|immediate(?:ly)? hiring|hiring immediately|urgent(?:ly)?|now hiring|new)\b",
]
_TITLE_NOISE_RX = [re.compile(p, re.IGNORECASE) for p in TITLE_NOISE_PATTERNS]

SENIORITY_TOKENS: str = (
    r"\b(senior|junior|lead|principal|staff|chief|head|entry[- ]level|entry|mid[- ]level|"
    # NB: "associate"/"assistant" are NOT stripped: they are role words ("sales associate",
    # "medical assistant"), not just seniority markers.
    r"intern(ship)?|trainee|apprentice|graduate|i{1,3}|iv|level\s*\d|[1-5])\b"
)
_SENIORITY_RX = re.compile(SENIORITY_TOKENS, re.IGNORECASE)


def normalize_title(title: str) -> tuple[str, str]:
    """Normalise a raw LinkedIn title.

    Returns:
        ``(title_norm, title_base)`` where ``title_norm`` is the lower-cased cleaned
        title (seniority kept) and ``title_base`` additionally drops seniority words.

    Example:
        >>> normalize_title("Sr. Software Eng. (Java/Scala) - Remote #12345")
        ('senior software eng', 'software eng')
    """
    if not isinstance(title, str):
        return "", ""
    t = basic_clean(title)
    # keep only the first segment of "Title - Location | Company" style titles
    parts = [p.strip() for p in re.split(r"\s+[-–—|]\s+|\s*\|\s*|,\s+(?=[A-Z][a-z]+(?:\s[A-Z][a-z]+)*\s*(?:,|$|-))", t) if p.strip()]
    t = parts[0] if parts else t
    for rx in _TITLE_NOISE_RX:
        t = rx.sub(" ", t)
    for rx, rep in _ABBR_RX:
        t = rx.sub(rep, t)
    t = re.sub(r"[^A-Za-z0-9+#/&\s]", " ", t).lower()
    t = re.sub(r"\s*/\s*", " / ", t)
    t = re.sub(r"\s+", " ", t).strip(" /&")
    base = re.sub(r"\s+", " ", _SENIORITY_RX.sub(" ", t)).strip(" /&")
    return t, base or t


# ---------------------------------------------------------------------------
# Description section parsing
# ---------------------------------------------------------------------------
SECTION_HEADERS: dict[str, list[str]] = {
    "responsibilities": [
        "responsibilities", "key responsibilities", "primary responsibilities", "job responsibilities",
        "duties", "job duties", "essential duties", "essential functions", "essential job functions",
        "what you'?ll do", "what you will do", "what you'?ll be doing", "your role", "the role",
        "role overview", "position summary", "job summary", "job description", "a day in the life",
        "day to day", "your impact", "what the job involves", "scope of work", "in this role,? you will",
    ],
    "qualifications": [
        "qualifications", "minimum qualifications", "basic qualifications", "preferred qualifications",
        "required qualifications", "requirements", "job requirements", "minimum requirements",
        "what you'?ll bring", "what you bring", "what we'?re looking for", "who you are",
        "about you", "you have", "must haves?", "nice to haves?", "education and experience",
        "education", "experience required", "required experience", "preferred experience",
        "certifications?", "licenses?", "you might also have",
    ],
    "skills": [
        "skills", "required skills", "technical skills", "key skills", "skills and abilities",
        "knowledge,? skills,? and abilities", "ksas?", "competencies", "core competencies",
        "skills & experience", "tech stack", "technologies",
    ],
    "benefits": [
        "benefits", "what we offer", "we offer", "perks", "perks and benefits", "compensation",
        "compensation and benefits", "salary", "pay range", "pay", "why join us", "why you'?ll love",
        "total rewards", "salary range", "base pay",
    ],
    "company": [
        "about us", "about the company", "who we are", "company overview", "our company",
        "company description", "our mission", "about the team", "our story", "why work here",
    ],
    "eeo": [
        "equal opportunity employer", "equal employment opportunity", "eeo statement", "eeo",
        "diversity statement", "reasonable accommodations?", "e-?verify",
    ],
}
_ALL_HEADERS: list[tuple[str, str]] = sorted(
    ((h, sec) for sec, hs in SECTION_HEADERS.items() for h in hs), key=lambda x: -len(x[0])
)
# Header regex is only tried (anchored, via .match) at candidate boundaries — start of
# text, after a newline, after sentence punctuation, or after a run of 2+ spaces — which
# is ~100x faster than an unanchored search over a 150-way alternation.
_BOUNDARY_RX = re.compile(r"\n\s*|[.!?;:]\s*|\s{2,}")
_HEADER_RX = re.compile(
    r"(?P<h>" + "|".join(h for h, _ in _ALL_HEADERS) + r")"
    r"(?:\s+(?:include|includes|will include|are|is|&|and)\b[^\n:]{0,30})?[ \t]*(?::|\n|-\s)",
    re.IGNORECASE,
)
_HEADER_TO_SEC: list[tuple[re.Pattern[str], str]] = [(re.compile(rf"^{h}$", re.IGNORECASE), s) for h, s in _ALL_HEADERS]
_SENT_SPLIT_RX = re.compile(r"(?<=[.!?])\s+|\n+")
_EEO_KEYWORDS_RX = re.compile(
    r"equal opportunity|without regard to|race, color|sexual orientation|gender identity|"
    r"protected veteran|national origin|reasonable accommodation|e-verify",
    re.IGNORECASE,
)


# LinkedIn drops the newlines between bullet points, producing "law schoolLicensed to".
# We split such lower->Upper joins, except for genuine camel-case product/tech names.
CAMELCASE_WHITELIST: frozenset[str] = frozenset(w.lower() for w in """
JavaScript TypeScript CoffeeScript PowerPoint PowerBI PowerShell PowerApps PostgreSQL MySQL NoSQL
GraphQL GitHub GitLab BitBucket LinkedIn QuickBooks SharePoint WordPress YouTube DevOps DevSecOps
MLOps DataOps FinOps MongoDB DynamoDB CosmosDB BigQuery PayPal SalesForce HubSpot FedEx OneDrive
OneNote AutoCAD SolidWorks PyTorch TensorFlow CloudFormation ServiceNow NetSuite WorkDay SuccessFactors
OpenShift CloudWatch ElasticSearch LabVIEW MatLab InDesign FileMaker FaceBook TikTok WhatsApp McDonald
MacBook iPhone iPad iOS eBay ZipRecruiter DoorDash DoubleClick AdWords AdSense SketchUp RevIt
ArcGIS QuickBase JetBrains IntelliJ VMware SnowFlake DataBricks HackerRank LeetCode MuleSoft
""".split())
_GLUE_RX = re.compile(r"\b([A-Za-z]*[a-z]{2})([A-Z][a-z]{2,}[A-Za-z]*)\b")


def fix_glued_bullets(text: str) -> str:
    """Insert a newline where bullet items were concatenated (``"schoolLicensed"``)."""
    def _rep(m: re.Match[str]) -> str:
        word = m.group(0)
        return word if word.lower() in CAMELCASE_WHITELIST else f"{m.group(1)}\n{m.group(2)}"
    return _GLUE_RX.sub(_rep, text)


def strip_eeo(text: str) -> tuple[str, str]:
    """Split ``text`` into ``(kept, eeo)`` by moving EEO/legal boilerplate sentences out."""
    kept, eeo = [], []
    for sent in _SENT_SPLIT_RX.split(text):
        (eeo if _EEO_KEYWORDS_RX.search(sent) else kept).append(sent)
    return " ".join(kept).strip(), " ".join(eeo).strip()


def find_headers(text: str) -> list[re.Match[str]]:
    """Return header matches that start at a candidate boundary, in order, non-overlapping."""
    starts = [0] + [m.end() for m in _BOUNDARY_RX.finditer(text)]
    found: list[re.Match[str]] = []
    last_end = -1
    for pos in starts:
        if pos < last_end or pos >= len(text):
            continue
        m = _HEADER_RX.match(text, pos)
        if m:
            found.append(m)
            last_end = m.end()
    return found


def _header_section(h: str) -> str:
    for rx, sec in _HEADER_TO_SEC:
        if rx.match(h.strip()):
            return sec
    return "intro"


def parse_description(desc: str) -> dict[str, str]:
    """Split a job description into canonical sections using header detection.

    Text before the first header goes to ``intro``. Repeated headers are concatenated.
    EEO sentences are moved to ``eeo`` regardless of position.
    """
    out: dict[str, list[str]] = {k: [] for k in ("intro", *SECTION_HEADERS)}
    text = desc or ""
    matches = find_headers(text)
    if not matches:
        out["intro"].append(text)
    else:
        out["intro"].append(text[: matches[0].start()])
        for m, nxt in zip(matches, matches[1:] + [None]):
            seg = text[m.end(): nxt.start() if nxt else len(text)]
            out[_header_section(m.group("h"))].append(seg)
    sections = {k: "\n".join(s.strip() for s in v if s.strip()) for k, v in out.items()}
    for k in ("intro", "responsibilities", "qualifications", "skills", "company"):
        if _EEO_KEYWORDS_RX.search(sections[k]):
            sections[k], eeo = strip_eeo(sections[k])
            sections["eeo"] = (sections["eeo"] + " " + eeo).strip()
    return sections


# ---------------------------------------------------------------------------
# Loading / joining
# ---------------------------------------------------------------------------
def load_linkedin(linkedin_dir: Path, limit: int | None = None) -> pd.DataFrame:
    """Load postings and attach ``industries`` and ``functions`` lists."""
    usecols = [
        "job_id", "company_name", "company_id", "title", "description", "skills_desc", "location",
        "formatted_experience_level", "formatted_work_type", "remote_allowed", "listed_time",
    ]
    posts = pd.read_csv(linkedin_dir / "postings.csv", usecols=usecols, nrows=limit)

    ind_map = pd.read_csv(linkedin_dir / "mappings" / "industries.csv")
    ji = pd.read_csv(linkedin_dir / "jobs" / "job_industries.csv").merge(ind_map, on="industry_id", how="left")
    ji = ji.dropna(subset=["industry_name"]).groupby("job_id")["industry_name"].agg(lambda s: sorted(set(s)))

    sk_map = pd.read_csv(linkedin_dir / "mappings" / "skills.csv")
    js = pd.read_csv(linkedin_dir / "jobs" / "job_skills.csv").merge(sk_map, on="skill_abr", how="left")
    js = js.dropna(subset=["skill_name"]).groupby("job_id")["skill_name"].agg(lambda s: sorted(set(s)))

    ci = pd.read_csv(linkedin_dir / "companies" / "company_industries.csv")
    ci = ci.dropna().groupby("company_id")["industry"].agg(lambda s: sorted(set(s)))

    posts["industries"] = posts.job_id.map(ji)
    posts["industry_source"] = posts.industries.notna().map({True: "job", False: None})
    no_ind = posts.industries.isna()
    posts.loc[no_ind, "industries"] = posts.loc[no_ind, "company_id"].map(ci)
    posts.loc[no_ind & posts.industries.notna(), "industry_source"] = "company"
    posts["industries"] = posts.industries.apply(lambda v: v if isinstance(v, list) else [])
    posts["functions"] = posts.job_id.map(js).apply(lambda v: v if isinstance(v, list) else [])
    return posts


def clean_job_row(row: pd.Series, cfg: dict[str, Any]) -> dict[str, Any]:
    """Clean one posting and return the structured record."""
    tcfg = cfg["text"]
    desc = basic_clean(row["description"], remove_pii=bool(tcfg.get("remove_urls_emails_phones", True)))
    desc = fix_glued_bullets(desc)
    secs = parse_description(desc)
    skills_desc = basic_clean(row.get("skills_desc") if isinstance(row.get("skills_desc"), str) else "")
    title_raw = basic_clean(row["title"]) if isinstance(row["title"], str) else ""
    title_norm, title_base = normalize_title(title_raw)

    core = [secs["intro"], secs["responsibilities"], secs["qualifications"], secs["skills"], skills_desc]
    body = "\n".join(c for c in core if c)
    if len(body) < 200:  # parser removed too much -> fall back to full description minus EEO
        body = strip_eeo(desc)[0]
    text_clean = f"{title_raw}\n{body}".strip()
    exp_label = LINKEDIN_EXPERIENCE_MAP.get(row.get("formatted_experience_level"))
    return {
        "job_id": int(row["job_id"]),
        "title_raw": title_raw,
        "title_norm": title_norm,
        "title_base": title_base,
        "company_name": row.get("company_name"),
        "location": row.get("location"),
        "industries": row["industries"],
        "industry_source": row.get("industry_source"),
        "functions": row["functions"],
        "experience_level": row.get("formatted_experience_level"),
        "seniority": combine_seniority(seniority_from_title(title_raw), exp_label),
        "work_type": row.get("formatted_work_type"),
        "remote_allowed": bool(row.get("remote_allowed") == 1),
        **{f"sec_{k}": v for k, v in secs.items()},
        "skills_desc": skills_desc,
        "description_clean": desc,
        "text_clean": text_clean,
        "text_lex": to_lexical(
            text_clean,
            normalize_tech=bool(tcfg.get("normalize_tech_tokens", True)),
            acronyms=bool(tcfg.get("expand_acronyms", False)),
        ),
        "desc_hash": hashlib.md5(desc[:3000].lower().encode("utf-8")).hexdigest(),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="Path to config.yaml")
    ap.add_argument("--linkedin-dir", default=None, help="Override paths.linkedin_dir")
    ap.add_argument("--output", default=None, help="Override paths.jobs_clean")
    ap.add_argument("--limit", type=int, default=None, help="Only read the first N postings (debugging)")
    args = ap.parse_args(argv)

    cfg, log = setup("clean_jobs", args.config)
    jcfg = cfg["jobs"]
    ldir = resolve(args.linkedin_dir or cfg["paths"]["linkedin_dir"])
    posts = load_linkedin(ldir, args.limit)
    stats: dict[str, Any] = {"raw": len(posts)}
    log.info("Loaded %d postings from %s", len(posts), ldir)

    posts = posts.dropna(subset=["title", "description"])
    stats["dropped_missing_text"] = stats["raw"] - len(posts)

    tqdm.pandas(desc="cleaning jobs", mininterval=5)
    df = pd.DataFrame(posts.progress_apply(lambda r: clean_job_row(r, cfg), axis=1).tolist())

    n_chars = df.description_clean.str.len()
    bad_len = (n_chars < jcfg["min_desc_chars"]) | (n_chars > jcfg["max_desc_chars"]) | (df.title_norm == "")
    stats["dropped_length_or_empty_title"] = int(bad_len.sum())
    df = df[~bad_len]
    if jcfg.get("require_english", True):
        eng = df.description_clean.apply(looks_english)
        stats["dropped_non_english"] = int((~eng).sum())
        df = df[eng]
    if jcfg.get("drop_duplicates", True):
        dup = df.duplicated(["title_norm", "company_name", "desc_hash"]) | df.duplicated("desc_hash")
        stats["dropped_duplicates"] = int(dup.sum())
        df = df[~dup]
    df = df.drop(columns=["desc_hash"]).reset_index(drop=True)
    df["n_tokens"] = df.text_lex.str.split().str.len()

    stats["final"] = len(df)
    stats["with_industry"] = int((df.industries.str.len() > 0).sum())
    stats["with_function"] = int((df.functions.str.len() > 0).sum())
    stats["industry_source"] = df.industry_source.value_counts(dropna=False).astype(int).to_dict()
    stats["section_coverage"] = {
        c: round(float((df[c].str.len() > 0).mean()), 3) for c in df.columns if c.startswith("sec_")
    }
    stats["seniority_counts"] = df.seniority.value_counts().to_dict()
    stats["median_tokens"] = float(df.n_tokens.median())

    save_df(df, args.output or cfg["paths"]["jobs_clean"], log)
    save_json(stats, resolve(cfg["paths"]["reports_dir"]) / "jobs_summary.json")
    log.info("Job stats: %s", {k: v for k, v in stats.items() if not isinstance(v, dict)})
    log.info("Section coverage: %s", stats["section_coverage"])


if __name__ == "__main__":
    main()
