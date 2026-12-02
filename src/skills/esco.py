"""ESCO taxonomy loader: skills, aliases and hierarchy.

Expects the official ESCO CSV bundle (classification, English) unzipped anywhere
under ``paths.esco_dir``. Files used:

* ``skills_en.csv`` – ``conceptUri, skillType, reuseLevel, preferredLabel, altLabels, hiddenLabels``
  (multi-valued labels are newline-separated)
* ``broaderRelationsSkillPillar_en.csv`` – ``conceptUri -> broaderUri`` (skill pillar hierarchy)
* ``skillGroups_en.csv`` (optional) – labels for the broader skill groups

Provides an alias table (normalised surface form -> skill URI) and helpers to
find each skill's parents / group for "adjacent skill" reasoning.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src.utils.text import ACRONYMS, to_lexical


def _find(esco_dir: Path, pattern: str) -> Path | None:
    hits = sorted(esco_dir.rglob(pattern))
    return hits[0] if hits else None


def _split_labels(v) -> list[str]:
    if not isinstance(v, str):
        return []
    return [s.strip() for s in v.replace("|", "\n").split("\n") if s.strip()]


def normalise_alias(label: str) -> str:
    """Normalise a label exactly like document text (`text_lex`) so FlashText matches align."""
    return to_lexical(label, normalize_tech=True, acronyms=False)


@dataclass
class ESCO:
    """In-memory ESCO skills pillar."""

    skills: pd.DataFrame                       # uri, label, skill_type, reuse_level
    aliases: pd.DataFrame                      # alias, uri, label_kind (preferred/alt/hidden/acronym)
    parents: dict[str, set[str]] = field(default_factory=dict)
    group_labels: dict[str, str] = field(default_factory=dict)

    @property
    def label(self) -> dict[str, str]:
        return dict(zip(self.skills.uri, self.skills.label))

    @property
    def reuse(self) -> dict[str, str]:
        return dict(zip(self.skills.uri, self.skills.reuse_level))

    def broader(self, uri: str, levels: int = 2) -> set[str]:
        """Ancestors of ``uri`` up to ``levels`` hops (skill groups or broader skills)."""
        out, frontier = set(), {uri}
        for _ in range(levels):
            frontier = set().union(*(self.parents.get(u, set()) for u in frontier)) if frontier else set()
            out |= frontier
        return out


def load_esco(esco_dir: str | Path, log=None) -> ESCO:
    """Load the ESCO skills pillar from the CSV bundle."""
    esco_dir = Path(esco_dir)
    skills_csv = _find(esco_dir, "skills_en.csv") or _find(esco_dir, "skills_*.csv")
    if skills_csv is None:
        raise FileNotFoundError(
            f"ESCO skills CSV not found under {esco_dir}. Download the 'ESCO dataset - classification - en - csv' "
            "bundle from https://esco.ec.europa.eu/en/use-esco/download and unzip it there."
        )
    raw = pd.read_csv(skills_csv, dtype=str)
    raw = raw[raw.get("status", pd.Series("released", index=raw.index)).fillna("released") == "released"]
    skills = pd.DataFrame({
        "uri": raw.conceptUri,
        "label": raw.preferredLabel.str.strip(),
        "skill_type": raw.get("skillType", pd.Series("", index=raw.index)).fillna(""),
        "reuse_level": raw.get("reuseLevel", pd.Series("", index=raw.index)).fillna(""),
    }).reset_index(drop=True)

    recs = []
    for r in raw.itertuples(index=False):
        uri = r.conceptUri
        recs.append((r.preferredLabel, uri, "preferred"))
        recs += [(a, uri, "alt") for a in _split_labels(getattr(r, "altLabels", None))]
        recs += [(a, uri, "hidden") for a in _split_labels(getattr(r, "hiddenLabels", None))]
    aliases = pd.DataFrame(recs, columns=["raw", "uri", "label_kind"])

    # Acronym aliases ("ml" -> skills whose label is "machine learning") from src.utils.text.ACRONYMS
    by_label = {normalise_alias(l): u for l, u in zip(skills.label, skills.uri)}
    acr = [(abbr, by_label[normalise_alias(full)], "acronym") for abbr, full in ACRONYMS.items()
           if normalise_alias(full) in by_label]
    aliases = pd.concat([aliases, pd.DataFrame(acr, columns=["raw", "uri", "label_kind"])], ignore_index=True)
    aliases["alias"] = aliases.raw.map(normalise_alias)
    aliases = aliases[aliases.alias.str.len() > 0].drop_duplicates(["alias", "uri"])

    parents: dict[str, set[str]] = {}
    broader_csv = _find(esco_dir, "broaderRelationsSkillPillar_en.csv")
    if broader_csv is not None:
        br = pd.read_csv(broader_csv, dtype=str)
        for c, b in zip(br.conceptUri, br.broaderUri):
            parents.setdefault(c, set()).add(b)
    group_labels: dict[str, str] = {}
    groups_csv = _find(esco_dir, "skillGroups_en.csv")
    if groups_csv is not None:
        g = pd.read_csv(groups_csv, dtype=str)
        group_labels = dict(zip(g.conceptUri, g.preferredLabel))
    if log:
        log.info("ESCO: %d skills, %d aliases, %d hierarchy links, %d groups (from %s)", len(skills), len(aliases),
                 sum(len(v) for v in parents.values()), len(group_labels), skills_csv.parent)
    return ESCO(skills, aliases[["alias", "uri", "label_kind", "raw"]].reset_index(drop=True), parents, group_labels)
