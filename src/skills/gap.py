"""Skill-gap analysis for a (CV, job) pair.

Given the skill sets of a CV and a job (from :mod:`src.skills.extractor`):

* **Matched**      – job skills whose id also appears among the CV skills.
* **Transferable** – remaining job skills for which the CV holds an *adjacent* skill:
  same ESCO parent / group (skills-pillar hierarchy, up to 2 hops) or sentence
  embedding cosine >= ``transfer_threshold``. The best CV skill is reported.
* **Missing**      – the rest: the skill gap.

**Skill Coverage Score** (in [0, 1], interpretable as "share of the job's
requirements the CV covers")::

    coverage = Σ_j w_j · credit_j / Σ_j w_j
    credit_j = 1 (matched) | transferable_credit (adjacent, default 0.5) | 0 (missing)
    w_j      = transversal_weight (default 0.5) for ESCO transversal skills, else 1
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.skills.esco import ESCO
from src.skills.extractor import SkillEmbedder


def skill_gap(cv_skills: list[dict], job_skills: list[dict], esco: ESCO, embedder: SkillEmbedder,
              scfg: dict[str, Any]) -> dict[str, Any]:
    """Compute matched / transferable / missing skills and the coverage score.

    Coverage is computed on ESCO-normalised skills only. Unlinked NER spans (``free:``)
    are compared by exact normalised string and reported as ``other_matched`` /
    ``other_missing`` (already filtered upstream for recurrence and junk).
    """
    free_cv = {s["id"] for s in cv_skills if s["id"].startswith("free:")}
    free_job = [s for s in job_skills if s["id"].startswith("free:")]
    cv_skills = [s for s in cv_skills if not s["id"].startswith("free:")]
    job_skills = [s for s in job_skills if not s["id"].startswith("free:")]
    other = {"other_matched": [s["label"] for s in free_job if s["id"] in free_cv],
             "other_missing": [s["label"] for s in free_job if s["id"] not in free_cv]}
    reuse = esco.reuse
    cv_ids = {s["id"] for s in cv_skills}
    matched = [s for s in job_skills if s["id"] in cv_ids]
    rest = [s for s in job_skills if s["id"] not in cv_ids]

    transferable, missing = [], []
    if rest and cv_skills:
        cv_vec = np.stack([embedder.vector(s["id"], s["label"]) for s in cv_skills])
        cv_anc = [esco.broader(s["id"]) if not s["id"].startswith("free:") else set() for s in cv_skills]
        thr = float(scfg["transfer_threshold"])
        for s in rest:
            sims = cv_vec @ embedder.vector(s["id"], s["label"])
            j = int(sims.argmax())
            anc = esco.broader(s["id"]) if not s["id"].startswith("free:") else set()
            shared = [k for k, a in enumerate(cv_anc) if anc and anc & a]
            if shared:
                k = max(shared, key=lambda i: sims[i])
                transferable.append({**s, "via": cv_skills[k]["label"], "reason": "esco_hierarchy",
                                     "similarity": round(float(sims[k]), 3)})
            elif sims[j] >= thr:
                transferable.append({**s, "via": cv_skills[j]["label"], "reason": "embedding",
                                     "similarity": round(float(sims[j]), 3)})
            else:
                missing.append(s)
    else:
        missing = rest

    tw, tc = float(scfg["transversal_weight"]), float(scfg["transferable_credit"])
    w = lambda s: tw if reuse.get(s["id"]) == "transversal" else 1.0
    denom = sum(w(s) for s in job_skills)
    num = sum(w(s) for s in matched) + tc * sum(w(s) for s in transferable)
    return {
        "coverage": round(num / denom, 4) if denom else None,
        "n_job_skills": len(job_skills), "n_cv_skills": len(cv_skills),
        "matched": [s["label"] for s in matched],
        "transferable": [{"skill": s["label"], "via": s["via"], "reason": s["reason"], "similarity": s["similarity"]}
                         for s in transferable],
        "missing": [s["label"] for s in missing],
        **other,
    }
