"""Text normalisation shared by resumes and job postings.

Two parallel representations are produced for every document:

* ``text_clean`` – minimally cleaned, case-preserving text (for BERT /
  Sentence-BERT / cross-encoders, which have their own tokenisers).
* ``text_lex``   – lower-cased lexical text in which technical tokens such
  as ``C++``, ``C#`` or ``.NET`` are rewritten to stable alphanumeric
  forms (``cplusplus``, ``csharp``, ``dotnet``) so that TF-IDF / BM25
  tokenisers do not destroy them.
"""

from __future__ import annotations

import html
import re
import unicodedata

try:  # optional: fixes mojibake such as "â€™"
    import ftfy

    _fix_text = ftfy.fix_text
except ImportError:  # pragma: no cover
    def _fix_text(s: str) -> str:
        return s

# ---------------------------------------------------------------------------
# Technical-token protection (applied to `text_lex`)
# Order matters: longer / more specific patterns first.
# ---------------------------------------------------------------------------
TECH_TOKEN_PATTERNS: list[tuple[str, str]] = [
    (r"(?<![\w.])asp\s?\.\s?net(?![\w])", " aspdotnet "),
    (r"(?<![\w.])ado\s?\.\s?net(?![\w])", " adodotnet "),
    (r"(?<![\w])vb\s?\.\s?net(?![\w])", " vbdotnet "),
    (r"(?<![\w])\.net(?:\s?core)?(?![\w])", " dotnet "),
    (r"(?<![\w])c\s?\+\+(?![\w+])", " cplusplus "),
    (r"(?<![\w])c\s?#(?![\w#])", " csharp "),
    (r"(?<![\w])f\s?#(?![\w#])", " fsharp "),
    (r"(?<![\w])node\s?\.?\s?js(?![\w])", " nodejs "),
    (r"(?<![\w])react\s?\.?\s?js(?![\w])", " reactjs "),
    (r"(?<![\w])vue\s?\.?\s?js(?![\w])", " vuejs "),
    (r"(?<![\w])next\s?\.?\s?js(?![\w])", " nextjs "),
    (r"(?<![\w])angular\s?\.?\s?js(?![\w])", " angularjs "),
    (r"(?<![\w])d3\.js(?![\w])", " d3js "),
    (r"(?<![\w])objective\s?-\s?c(?![\w])", " objectivec "),
    (r"(?<![\w])pl\s?/\s?sql(?![\w])", " plsql "),
    (r"(?<![\w])t\s?-\s?sql(?![\w])", " tsql "),
    (r"(?<![\w])ci\s?/\s?cd(?![\w])", " cicd "),
    (r"(?<![\w])tcp\s?/\s?ip(?![\w])", " tcpip "),
    (r"(?<![\w])a\s?/\s?r(?![\w])", " accountsreceivable "),
    (r"(?<![\w])a\s?/\s?p(?![\w])", " accountspayable "),
    (r"(?<![\w])r\s?&\s?d(?![\w])", " rnd "),
    (r"(?<![\w])p\s?&\s?l(?![\w])", " pnl "),
    (r"(?<![\w])m\s?&\s?a(?![\w])", " mna "),
    (r"(?<![\w])b2b(?![\w])", " btob "),
    (r"(?<![\w])b2c(?![\w])", " btoc "),
    (r"(?<![\w])3d(?![\w])", " threed "),
]
_TECH_RE = [(re.compile(p, flags=re.IGNORECASE), r) for p, r in TECH_TOKEN_PATTERNS]

# Optional acronym expansion (disabled by default; Stage 4 measures this gap).
ACRONYMS: dict[str, str] = {
    "ml": "machine learning", "ai": "artificial intelligence", "nlp": "natural language processing",
    "dl": "deep learning", "cv": "computer vision", "bi": "business intelligence",
    "hr": "human resources", "pr": "public relations", "seo": "search engine optimization",
    "sem": "search engine marketing", "crm": "customer relationship management",
    "erp": "enterprise resource planning", "qa": "quality assurance", "ux": "user experience",
    "ui": "user interface", "kpi": "key performance indicator", "cpa": "certified public accountant",
    "gaap": "generally accepted accounting principles", "rn": "registered nurse",
    "emr": "electronic medical records", "ehr": "electronic health records",
    "aws": "amazon web services", "gcp": "google cloud platform", "sql": "structured query language",
    "bpo": "business process outsourcing", "faa": "federal aviation administration",
    "osha": "occupational safety and health administration", "cad": "computer aided design",
}
_ACRONYM_RE = re.compile(r"\b(" + "|".join(map(re.escape, ACRONYMS)) + r")\b")

_URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d{1,2}[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}(?!\w)")
_TAG_RE = re.compile(r"<[^>]+>")
_BULLETS_RE = re.compile(r"[•●▪■‣⁃∙·➢✓✔►▶→]")
_MULTISPACE_RE = re.compile(r"[ \t ]+")
_MULTINEWLINE_RE = re.compile(r"\n\s*\n+")
_LEX_KEEP_RE = re.compile(r"[^a-z0-9\s\-/+#.]")


def basic_clean(text: str, remove_pii: bool = True) -> str:
    """Normalise unicode, strip HTML remnants, PII and layout noise (case preserved).

    Args:
        text: Raw input text.
        remove_pii: Remove URLs, e-mail addresses and phone numbers.

    Returns:
        Cleaned text with single spaces and at most one blank line between blocks.
    """
    if not isinstance(text, str) or not text:
        return ""
    t = _fix_text(text)
    t = html.unescape(t)
    t = unicodedata.normalize("NFKC", t)
    t = _TAG_RE.sub(" ", t)
    if remove_pii:
        t = _URL_RE.sub(" ", t)
        t = _EMAIL_RE.sub(" ", t)
        t = _PHONE_RE.sub(" ", t)
    t = _BULLETS_RE.sub(" ", t)
    t = t.replace("\r", "\n").replace("\t", " ")
    t = "".join(ch if (ch == "\n" or unicodedata.category(ch)[0] != "C") else " " for ch in t)
    t = _MULTISPACE_RE.sub(" ", t)
    t = _MULTINEWLINE_RE.sub("\n", t)
    return "\n".join(line.strip() for line in t.split("\n")).strip()


def protect_tech_tokens(text: str) -> str:
    """Rewrite technical tokens (C++, C#, .NET, Node.js, ...) to alphanumeric forms."""
    for rx, rep in _TECH_RE:
        text = rx.sub(rep, text)
    return text


def expand_acronyms(text: str) -> str:
    """Append full forms after known acronyms in lower-cased text ("ml" -> "ml machine learning")."""
    return _ACRONYM_RE.sub(lambda m: f"{m.group(1)} {ACRONYMS[m.group(1)]}", text)


def to_lexical(text: str, normalize_tech: bool = True, acronyms: bool = False) -> str:
    """Build the lower-cased lexical representation used by TF-IDF / BM25.

    Keeps alphanumerics plus ``- / + # .`` inside tokens; strips other punctuation.
    """
    t = text.lower()
    if normalize_tech:
        t = protect_tech_tokens(t)
    t = _LEX_KEEP_RE.sub(" ", t)
    # drop punctuation that is not inside a token
    t = re.sub(r"(?<![a-z0-9])[\-/+#.]+|[\-/+#.]+(?![a-z0-9])", " ", t)
    if acronyms:
        t = expand_acronyms(t)
    return _MULTISPACE_RE.sub(" ", t.replace("\n", " ")).strip()


_STOP_SAMPLE = {"the", "and", "to", "of", "a", "in", "for", "with", "is", "you", "are", "on", "our", "will"}


def looks_english(text: str, min_ratio: float = 0.04) -> bool:
    """Cheap English check: share of very common English stopwords among tokens."""
    toks = re.findall(r"[a-z]+", text.lower()[:3000])
    if len(toks) < 20:
        return False
    return sum(t in _STOP_SAMPLE for t in toks) / len(toks) >= min_ratio
