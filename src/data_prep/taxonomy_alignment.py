"""Stage 2 – Dual-domain taxonomy alignment: LinkedIn postings -> LiveCareer CV categories.

Every cleaned LinkedIn posting receives a score for each of the 24 LiveCareer
categories by fusing five evidence sources:

======================  ===========================================================
Signal                  Source
======================  ===========================================================
``title``     (rules)   :data:`TITLE_RULES` regexes on the normalised job title
``function``  (rules)   :data:`FUNCTION_TO_CATEGORIES` on LinkedIn job-function codes
``industry``  (rules)   :data:`INDUSTRY_TO_CATEGORIES` on LinkedIn industries
``classifier``(learned) TF-IDF + Logistic Regression trained on the **CV train split**
``embedding`` (learned) cosine(job, CV-category prototype) with a sentence encoder
======================  ===========================================================

``fused[c] = Σ_s w_s · signal_s[c] / Σ_s w_s`` (weights in ``config.yaml``).

Keep / drop decision (``alignment.*`` in config)
------------------------------------------------
* Title matches :data:`OUT_OF_SCOPE_TITLE_PATTERNS` and no positive title rule -> drop.
* Title evidence for the argmax category -> keep if ``fused >= min_confidence``.
* Only function/industry evidence -> keep if ``fused >= min_confidence`` **and** the
  category is in the semantic top-k (prevents e.g. a hospital *security guard* from
  becoming HEALTHCARE purely because of the employer's industry).
* Only semantic evidence -> keep only if classifier **and** embedding both give the
  category ``>= semantic_only_min_prob``.
* Everything else -> dropped as *unrelated*.

Proxy relevance (Stage 3/4 ground truth)
----------------------------------------
For a CV of category ``k`` and a kept job aligned to category ``c``::

    rel = 2  if k == c and tier == "strong"
    rel = 1  if k == c and tier == "weak"
    rel = 1  if k == secondary_category(job)  or  k in ADJACENT_CATEGORIES[c]
    rel = 0  otherwise

Because every kept job is aligned to a category that has CVs, every kept job has
``rel >= 1`` for at least one CV. Jobs that would score 0 against **all** CVs
(unrelated domains / unmapped) are exactly the dropped jobs — they are removed
from the retrieval corpus (``jobs_aligned``) and only kept in ``jobs_aligned_all``
for auditing. This is asserted at the end of the run.

Outputs
-------
* ``paths.jobs_aligned``      – filtered retrieval corpus with alignment columns
* ``paths.jobs_aligned_all``  – every job with scores, decision and drop reason
* ``paths.category_qrels``    – ``(job_id, cv_category, rel)`` rows with ``rel > 0``
* ``reports/alignment_validation_sample.csv`` – stratified + borderline sample with
  empty ``annotator_category`` / ``is_correct`` columns for manual precision checks
* ``reports/alignment_summary.json``, ``reports/alignment_report.md``,
  ``reports/industry_mapping_table.csv``

Usage:
    python -m src.data_prep.taxonomy_alignment [--config CFG] [--no-embeddings] [--limit N]
    python -m src.data_prep.taxonomy_alignment --score-validation reports/alignment_validation_sample.csv
"""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.utils.common import load_df, resolve, save_df, save_json, setup

# =============================================================================
# 1. Target taxonomy (LiveCareer resume categories)
# =============================================================================
CV_CATEGORIES: list[str] = [
    "ACCOUNTANT", "ADVOCATE", "AGRICULTURE", "APPAREL", "ARTS", "AUTOMOBILE", "AVIATION",
    "BANKING", "BPO", "BUSINESS-DEVELOPMENT", "CHEF", "CONSTRUCTION", "CONSULTANT", "DESIGNER",
    "DIGITAL-MEDIA", "ENGINEERING", "FINANCE", "FITNESS", "HEALTHCARE", "HR",
    "INFORMATION-TECHNOLOGY", "PUBLIC-RELATIONS", "SALES", "TEACHER",
]
CAT_INDEX: dict[str, int] = {c: i for i, c in enumerate(CV_CATEGORIES)}

# Natural-language descriptions, mixed into the embedding prototypes so that small
# or noisy CV classes (BPO: 22 CVs, AUTOMOBILE: 36) still have a meaningful anchor.
CATEGORY_DESCRIPTIONS: dict[str, str] = {
    "ACCOUNTANT": "Accountant: bookkeeping, general ledger, accounts payable and receivable, audit, tax preparation, reconciliations, GAAP, CPA, month-end close.",
    "ADVOCATE": "Advocate and legal professional: attorney, lawyer, paralegal, legal assistant, litigation, case advocacy, client and patient advocacy, court filings.",
    "AGRICULTURE": "Agriculture: farming, crops, livestock, agronomy, soil science, horticulture, greenhouse, agricultural extension, food production.",
    "APPAREL": "Apparel and fashion: clothing retail, garment production, textiles, fashion design, merchandising, sewing and tailoring.",
    "ARTS": "Arts: artist, art education, music, theater, dance, museum and gallery work, performing and fine arts.",
    "AUTOMOBILE": "Automobile: automotive technician, auto mechanic, car dealership sales and service, vehicle repair and parts.",
    "AVIATION": "Aviation: aircraft maintenance, avionics, pilot, flight operations, airline and airport operations, aerospace.",
    "BANKING": "Banking: bank teller, personal banker, loan officer, mortgage, branch operations, credit and lending, commercial banking.",
    "BPO": "Business process outsourcing: call center, customer service representative, contact center operations, back office processing, workforce management.",
    "BUSINESS-DEVELOPMENT": "Business development: lead generation, partnerships, new business acquisition, client relationships, market expansion, strategic accounts.",
    "CHEF": "Chef and culinary: cook, sous chef, kitchen management, food preparation, menu planning, restaurant and catering.",
    "CONSTRUCTION": "Construction: construction worker, superintendent, foreman, carpentry, electrical and plumbing trades, site management, estimating.",
    "CONSULTANT": "Consultant: management, business, or technology consulting, advisory services, client engagements, process improvement.",
    "DESIGNER": "Designer: graphic design, UX/UI design, interior design, product and industrial design, Adobe Creative Suite, visual design.",
    "DIGITAL-MEDIA": "Digital media: digital marketing, social media, content production, video, SEO, online advertising, media buying.",
    "ENGINEERING": "Engineering: mechanical, electrical, civil, manufacturing and process engineering, CAD, design and testing of systems.",
    "FINANCE": "Finance: financial analysis, budgeting, forecasting, FP&A, investments, treasury, financial reporting and planning.",
    "FITNESS": "Fitness: personal trainer, fitness instructor, coaching, gym and recreation, wellness, exercise programs.",
    "HEALTHCARE": "Healthcare: nursing, patient care, medical assistant, clinical services, hospital, pharmacy, therapy and health administration.",
    "HR": "Human resources: recruiting, talent acquisition, onboarding, employee relations, benefits, payroll, HR policies and compliance.",
    "INFORMATION-TECHNOLOGY": "Information technology: software development, IT support, networks, systems administration, databases, cybersecurity, cloud.",
    "PUBLIC-RELATIONS": "Public relations: communications, media relations, press releases, corporate communications, events, public affairs.",
    "SALES": "Sales: sales representative, account executive, retail sales, quotas, customer acquisition, territory management.",
    "TEACHER": "Teacher: classroom teaching, lesson planning, curriculum, K-12 and higher education, tutoring, student assessment.",
}

# Adjacent categories -> rel = 1 (made symmetric below).
_ADJACENT_RAW: dict[str, list[str]] = {
    "ACCOUNTANT": ["FINANCE", "BANKING"],
    "FINANCE": ["BANKING", "CONSULTANT"],
    "INFORMATION-TECHNOLOGY": ["ENGINEERING", "CONSULTANT", "DIGITAL-MEDIA"],
    "ENGINEERING": ["CONSTRUCTION", "AUTOMOBILE", "AVIATION"],
    "AUTOMOBILE": ["AVIATION"],
    "SALES": ["BUSINESS-DEVELOPMENT", "BPO"],
    "BUSINESS-DEVELOPMENT": ["CONSULTANT", "PUBLIC-RELATIONS"],
    "PUBLIC-RELATIONS": ["DIGITAL-MEDIA"],
    "DIGITAL-MEDIA": ["DESIGNER", "ARTS"],
    "DESIGNER": ["ARTS", "APPAREL"],
    "ARTS": ["TEACHER"],
    "TEACHER": ["FITNESS"],
    "FITNESS": ["HEALTHCARE"],
    "HR": ["CONSULTANT", "BPO"],
    "BPO": [],
    "ADVOCATE": ["CONSULTANT"],
    "HEALTHCARE": [],
    "CHEF": [],
    "AGRICULTURE": [],
    "APPAREL": ["SALES"],
    "AVIATION": [],
    "BANKING": [],
    "CONSTRUCTION": [],
    "CONSULTANT": [],
}


def _symmetric(adj: dict[str, list[str]]) -> dict[str, frozenset[str]]:
    out: dict[str, set[str]] = defaultdict(set)
    for a, bs in adj.items():
        for b in bs:
            out[a].add(b)
            out[b].add(a)
    return {c: frozenset(out.get(c, set())) for c in CV_CATEGORIES}


ADJACENT_CATEGORIES: dict[str, frozenset[str]] = _symmetric(_ADJACENT_RAW)

# =============================================================================
# 2. Rule-based title mapping  (pattern, category, weight in (0, 1])
#    Applied to `title_norm` (lower-cased, abbreviations expanded).
#    1.0 = unambiguous occupation, 0.8 = strong cue, 0.5-0.6 = generic/ambiguous cue.
# =============================================================================
TITLE_RULES: list[tuple[str, str, float]] = [
    # --- ACCOUNTANT ---------------------------------------------------------
    (r"accountant|bookkeep|accounting (clerk|specialist|manager|supervisor|assistant|associate|analyst|coordinator|director|technician|lead)|"
     r"auditor|audit (senior|associate|manager|supervisor|staff|intern)|\bcpa\b|accounts? (payable|receivable)|"
     r"\btax (accountant|preparer|associate|senior|manager|specialist|analyst|director|intern|professional)|general ledger|"
     r"\bgl (accountant|analyst)|billing (specialist|clerk|coordinator|analyst)|reconciliation", "ACCOUNTANT", 1.0),
    (r"\bcontroller\b|comptroller|payroll (accountant|specialist|clerk|administrator|analyst|manager|coordinator)|\baccounting\b", "ACCOUNTANT", 0.8),
    # --- FINANCE ------------------------------------------------------------
    (r"financial analyst|finance (manager|director|analyst|associate|specialist|officer|business partner|lead|intern)|fp ?& ?a|fp and a|"
     r"chief financial officer|\bcfo\b|treasury (analyst|manager|director|associate)|investment (analyst|associate|manager)|"
     r"portfolio (manager|analyst)|financial (planner|advisor|adviser|consultant|controller|reporting)|wealth (manager|advisor|management)|"
     r"credit analyst|equity research|budget analyst|cost analyst|quantitative (analyst|researcher)|\bquant\b|director of finance|vice president,? finance", "FINANCE", 1.0),
    (r"actuar|asset management|risk analyst|pricing analyst|\bfinance\b|\bfinancial\b|valuation|capital markets", "FINANCE", 0.6),
    # --- BANKING ------------------------------------------------------------
    (r"\bbank(er|ing)?\b|\bteller\b|loan (officer|processor|underwriter|closer|specialist|servicing|originator|analyst|consultant)|"
     r"mortgage (loan|underwriter|processor|banker|consultant|closer|specialist)|credit union|personal banker|lending (officer|manager|specialist)|"
     r"commercial lending|treasury management officer|branch (operations|service)", "BANKING", 1.0),
    (r"underwriter|branch manager|relationship (manager|banker)|\bmortgage\b|\bloan\b|collector|collections? (specialist|agent|representative)", "BANKING", 0.5),
    # --- HR -------------------------------------------------------------------
    (r"human resources?|\bhr\b|recruiter|recruiting (coordinator|manager|specialist|lead|partner)|talent (acquisition|management|partner|sourcer)|"
     r"people (operations|partner|business partner)|benefits (specialist|administrator|manager|coordinator|analyst)|"
     r"compensation (analyst|manager|specialist)|employee relations|\bhris\b|sourcer|onboarding (specialist|coordinator)", "HR", 1.0),
    (r"staffing (coordinator|specialist|manager|consultant)|workforce planning|learning and development|"
     r"training (manager|coordinator|specialist)|payroll", "HR", 0.6),
    # --- INFORMATION-TECHNOLOGY -------------------------------------------------
    (r"software (engineer|developer|architect|development)|\bdeveloper\b|programmer|web developer|front[- ]?end|back[- ]?end|full[- ]?stack|"
     r"devops|devsecops|site reliability|\bsre\b|data (engineer|architect)|machine learning|\bai\b (engineer|scientist)|"
     r"network (engineer|administrator|technician|architect|analyst)|systems? (administrator|engineer|analyst|architect)|"
     r"information technology|help ?desk|service desk|desktop support|cyber ?security|information security|"
     r"security (engineer|analyst|architect|operations)|cloud (engineer|architect|administrator)|database (administrator|developer|engineer)|"
     r"\bdba\b|salesforce (developer|administrator|admin|engineer|architect)|solutions? architect|application (developer|support|analyst|engineer)|"
     r"business intelligence|\bbi (developer|analyst|engineer)|\betl\b|analytics engineer|\bios\b|android|mobile (developer|engineer)|"
     r"computer (technician|scientist|support)|technical support (engineer|specialist|analyst)|data scientist|\bit\b", "INFORMATION-TECHNOLOGY", 1.0),
    # tech-stack words make "X engineer / X architect" an IT role (beats generic ENGINEERING / DESIGNER cues)
    (r"\b(python|java|javascript|typescript|react|angular|vue|node|django|flask|ruby|rails|golang|scala|kotlin|swift|php|perl|"
     r"net|dotnet|asp|c#|c\+\+|sql|nosql|oracle|aws|azure|gcp|kubernetes|docker|linux|unix|windows|vmware|citrix|"
     r"salesforce|servicenow|pega|sharepoint|workday|tableau|power bi|snowflake|databricks|spark|hadoop|kafka|mainframe|"
     r"cobol|api|microservices|data center|infrastructure|platform|integration|cloud|cyber|identity|iam|okta|splunk)\b"
     r".*\b(engineer|architect|developer|administrator|analyst|specialist|consultant|lead|manager|programmer|tester)\b|"
     r"\b(solution|solutions|enterprise|technical|software|application|systems|network|security|data|it) architect", "INFORMATION-TECHNOLOGY", 1.0),
    (r"\bsoftware\b|technical writer|\bdata\b (analyst|specialist|manager|coordinator)", "INFORMATION-TECHNOLOGY", 0.8),
    (r"data analyst|scrum master|technical program manager|technical project manager|quality assurance (engineer|analyst|tester)|"
     r"\btest (engineer|automation|analyst)|\bsap\b|\berp\b|\bcrm\b (developer|administrator|analyst)|technology (manager|director|analyst|lead)|"
     r"technical support|\btechnolog", "INFORMATION-TECHNOLOGY", 0.6),
    # --- ENGINEERING ----------------------------------------------------------
    (r"(mechanical|electrical|civil|chemical|structural|manufacturing|process|industrial|quality|design|project|field|controls?|"
     r"automation|reliability|hardware|environmental|biomedical|geotechnical|transportation|water resources|piping|validation|"
     r"product|systems|rf|power|mechatronics|materials|packaging|facilities) engineer|"
     r"engineering (manager|technician|intern|assistant|director|lead|specialist|supervisor)|drafter|draftsman|draftsperson|"
     r"\bcad (technician|designer|operator)|\bpe\b|professional engineer|engineer in training|\beit\b", "ENGINEERING", 1.0),
    (r"\bengineer\b|\bengineering\b|technician", "ENGINEERING", 0.5),
    # --- CONSTRUCTION -----------------------------------------------------------
    (r"construction|superintendent|foreman|carpenter|plumber|pipefitter|roofer|\bmason|drywall|framer|ironworker|scaffold|"
     r"heavy equipment operator|equipment operator|concrete|general contractor|building inspector|estimator|"
     r"site (manager|supervisor)|journeyman|apprentice electrician|electrician|glazier|paver|excavat|demolition|"
     r"millwright|boilermaker|insulat(or|ion installer)", "CONSTRUCTION", 1.0),
    (r"\bhvac\b|welder|laborer|\bpainter\b|project manager|maintenance technician|facilities (manager|technician)", "CONSTRUCTION", 0.5),
    # --- AUTOMOBILE -------------------------------------------------------------
    (r"automotive|\bauto (technician|mechanic|body|parts|sales|glass|detailer|service)|car (sales|salesperson|wash|detailer)|"
     r"vehicle (technician|inspector|service)|collision|service advisor|service writer|dealership|lube technician|"
     r"tire (technician|installer)|body shop|diesel (technician|mechanic)|fleet (technician|mechanic|manager)|"
     r"auto(mobile)? (technician|mechanic)|car dealer", "AUTOMOBILE", 1.0),
    (r"\bmechanic\b|parts (advisor|counter|specialist|manager|associate)|\bdetailer\b", "AUTOMOBILE", 0.6),
    # --- AVIATION ---------------------------------------------------------------
    (r"aviation|aircraft|airframe|a ?& ?p\b|avionics|\bpilot\b|first officer|flight (attendant|instructor|dispatcher|operations|engineer|crew|test)|"
     r"airline|airport|aeronautic|air traffic|ramp (agent|service)|helicopter|\bfaa\b|line maintenance|cabin crew|"
     r"aerospace (technician|mechanic)|jet|hangar|airfield|\buas\b|drone (pilot|operator)", "AVIATION", 1.0),
    (r"aerospace|ground (handler|crew|support equipment)", "AVIATION", 0.7),
    # --- HEALTHCARE -------------------------------------------------------------
    (r"\bnurse\b|nursing|registered nurse|licensed practical nurse|certified nursing assistant|physician|\bdoctor\b|"
     r"medical (assistant|technologist|coder|biller|receptionist|records|scribe|director|technician|lab|laboratory|secretary)|"
     r"clinical|clinician|pharmacist|pharmacy|dental|dentist|hygienist|radiolog|sonograph|ultrasound|phlebotom|surgical|surgeon|"
     r"patient (care|access|services|coordinator|transporter|representative)|caregiver|home health|health ?care|hospital|"
     r"respiratory|paramedic|\bemt\b|psychiatr|behavioral health|mental health|physical therap|occupational therap|"
     r"speech (language )?patholog|optometr|optician|nurse practitioner|physician assistant|anesthes|cardio|oncolog|"
     r"\bicu\b|radiation therap|mammograph|\bmri\b|\bct (technologist|tech)|cna\b|\blpn\b|\brn\b|medical|healthcare|dietitian|"
     r"audiolog|chiropract|podiatr|midwife|doula|histotech|cytotech|polysomnograph|dialysis|telemetry|endoscopy|sterile processing|"
     r"health (coach|educator|information)|veterinar", "HEALTHCARE", 1.0),
    (r"therapist|psycholog|counselor|case manager|social worker|care (coordinator|manager)|lab(oratory)? technician", "HEALTHCARE", 0.6),
    # --- FITNESS ----------------------------------------------------------------
    (r"fitness|personal trainer|\bgym\b|yoga|pilates|group (exercise|fitness)|strength (and conditioning|coach)|"
     r"athletic (trainer|coach)|exercise physiolog|lifeguard|aquatics|swim (instructor|coach)|wellness coach|"
     r"spin instructor|crossfit|recreation (coordinator|manager|leader|specialist|assistant|aide|director)|"
     r"sports performance|massage therapist", "FITNESS", 1.0),
    (r"\bcoach\b|\btrainer\b|recreation|\bwellness\b|nutrition", "FITNESS", 0.5),
    # --- CHEF -------------------------------------------------------------------
    (r"\bchef\b|\bcook\b|sous|culinary|kitchen (manager|staff|lead|supervisor|associate|team|helper)|line cook|prep cook|"
     r"\bbaker\b|pastry|catering|banquet chef|\bbutcher\b", "CHEF", 1.0),
    (r"food (service|prep|preparation)|dishwasher|restaurant (manager|general manager|supervisor)|banquet|kitchen|\bdeli\b", "CHEF", 0.6),
    # --- AGRICULTURE ------------------------------------------------------------
    (r"agricultur|agronom|\bfarm|\branch\b|crop|livestock|horticultur|greenhouse|grower|harvest|irrigation|soil (scientist|technician)|"
     r"extension (agent|educator)|\bagri|animal (science|husbandry|caretaker)|poultry|\bgrain\b|\bseed\b|beekeep|"
     r"vineyard|viticultur|fisheries|aquaculture|forestry|forester|plant (breeder|pathologist)|agricultural", "AGRICULTURE", 1.0),
    (r"\bdairy\b|landscap|nursery|groundskeeper|arborist", "AGRICULTURE", 0.5),
    # --- APPAREL ----------------------------------------------------------------
    (r"apparel|fashion|garment|textile|clothing|seamstress|tailor|sewing|sewer|alterations|pattern ?maker|footwear|"
     r"knitwear|denim|boutique|costume", "APPAREL", 1.0),
    (r"technical designer|stylist|visual merchandis|merchandiser", "APPAREL", 0.5),
    # --- DESIGNER ---------------------------------------------------------------
    (r"graphic design|\bux\b|\bui\b|user experience|interaction design|product designer|interior design|web designer|visual designer|"
     r"industrial designer|motion designer|instructional designer|architectural designer|design (manager|lead|director)|"
     r"(project|design|licensed|staff) architect", "DESIGNER", 1.0),
    (r"\bdesigner\b", "DESIGNER", 0.8),  # generic: loses to "fashion designer" -> APPAREL
    (r"creative director|art director|illustrator|\bcad designer|architect\b(?!.*(software|solution|cloud|data|enterprise|network|security|systems|salesforce|technical|application|it))", "DESIGNER", 0.6),
    # --- DIGITAL-MEDIA ----------------------------------------------------------
    (r"digital (media|marketing|content|producer|strategist|advertising|campaign|analyst)|social media|"
     r"content (creator|producer|strategist|manager|marketing|specialist)|video (editor|producer|grapher|production)|videographer|"
     r"multimedia|media (buyer|planner|producer|specialist|coordinator|manager|strategist)|\bseo\b|\bsem\b|\bppc\b|"
     r"paid (media|search|social)|email marketing|motion graphics|animator|broadcast|podcast|web (content|producer)|"
     r"influencer|community manager|ecommerce marketing|performance marketing", "DIGITAL-MEDIA", 1.0),
    (r"marketing (coordinator|specialist|manager|associate|assistant|analyst|director)|copywriter|\beditor\b|growth marketing|"
     r"photographer|\bmarketing\b|ecommerce|e-commerce|producer", "DIGITAL-MEDIA", 0.6),
    # --- ARTS -------------------------------------------------------------------
    (r"\bartist\b|art (teacher|instructor|handler|educator|therapist)|\barts\b|museum|curator|gallery|musician|"
     r"music (teacher|director|instructor|therapist)|theat(er|re)|\bactor\b|dancer|dance (instructor|teacher)|performer|"
     r"sculpt|ceramic|choreograph|conservator|orchestra|vocal|piano|stage manager|worship leader|fine art|exhibit", "ARTS", 1.0),
    (r"illustrator|photographer|archivist|\bwriter\b|\bauthor\b|\bart\b|creative", "ARTS", 0.5),
    # --- TEACHER ----------------------------------------------------------------
    (r"teacher|teaching|educator|\btutor|professor|lecturer|faculty|paraprofessional|paraeducator|substitute|preschool|"
     r"kindergarten|early childhood|special education|\besl\b|school counselor|assistant principal|school principal|"
     r"academic (advisor|coach|tutor)|teaching assistant|instructional coach|education (coordinator|specialist|director|manager)", "TEACHER", 1.0),
    (r"instructor|curriculum|child ?care|daycare|\bschool\b|education", "TEACHER", 0.6),
    # --- ADVOCATE (legal & advocacy) ------------------------------------------------
    (r"attorney|lawyer|paralegal|legal (assistant|secretary|counsel|analyst|specialist|intern|clerk|administrator|operations)|"
     r"\bcounsel\b|law clerk|litigation|advocate|advocacy|prosecutor|public defender|\bjudge\b|magistrate|"
     r"court (clerk|reporter)|juris|docketing|\blegal\b", "ADVOCATE", 1.0),
    (r"contracts? (manager|administrator|specialist|negotiator)|compliance (officer|specialist)", "ADVOCATE", 0.4),
    # --- PUBLIC-RELATIONS ---------------------------------------------------------
    (r"public relations|\bpr (manager|specialist|coordinator|director|associate|intern|account)|communications? "
     r"(manager|specialist|director|coordinator|officer|associate|lead|strategist|advisor|intern)|media relations|\bpress\b|"
     r"publicist|spokesperson|corporate communications|community relations|public affairs|external affairs|"
     r"marketing communications|internal communications|public information officer", "PUBLIC-RELATIONS", 1.0),
    (r"government relations|investor relations|events? (coordinator|manager|planner|specialist)|outreach|brand ambassador|"
     r"\bcommunications\b", "PUBLIC-RELATIONS", 0.6),
    # --- SALES ------------------------------------------------------------------
    (r"\bsales\b|account executive|inside sales|outside sales|territory (manager|representative)|salesperson|"
     r"sales (associate|representative|consultant|manager|director|engineer|specialist)|realtor|real estate agent|"
     r"insurance (agent|sales|producer)|retail (associate|sales)", "SALES", 1.0),
    (r"account manager|cashier|store manager|assistant store manager|retail|merchandiser|key holder|keyholder", "SALES", 0.6),
    # --- BUSINESS-DEVELOPMENT -------------------------------------------------------
    (r"business development|\bbdr\b|partnerships? (manager|director|lead|specialist)|new business|market development|"
     r"client acquisition|corporate development|strategic (accounts|partnerships)|growth (manager|lead|director)|"
     r"business developer|alliances? (manager|director)", "BUSINESS-DEVELOPMENT", 1.0),
    (r"commercial (manager|director)|strategy (manager|analyst|director)|business manager|product marketing|"
     r"director of sales|sales (manager|director)|account executive|channel (manager|sales)", "BUSINESS-DEVELOPMENT", 0.5),
    # --- CONSULTANT ---------------------------------------------------------------
    (r"consultant|consulting|management analyst|advisory (associate|senior|manager|consultant|director)|"
     r"implementation (consultant|specialist|manager)|solutions consultant|business (consultant|advisor)", "CONSULTANT", 1.0),
    (r"\badvisory\b|\badvisor\b|practice (lead|manager)|engagement manager", "CONSULTANT", 0.5),
    # --- BPO ----------------------------------------------------------------------
    (r"customer service|call center|contact center|customer care|customer support|\bbpo\b|outsourc|"
     r"workforce management|\bwfm\b|telemarket|chat (agent|support)|back office|customer experience (representative|associate|specialist|agent)|"
     r"inbound|outbound|customer (representative|associate|agent)", "BPO", 1.0),
    (r"client services|data entry|claims (processor|representative|specialist)|order (entry|processor)|"
     r"reservation(s|ist)|collections|help ?desk|customer success", "BPO", 0.5),
]

# Occupations not represented by any LiveCareer category; used only when NO positive
# title rule fires (so "aviation fuel truck driver" still maps to AVIATION).
OUT_OF_SCOPE_TITLE_PATTERNS: list[str] = [
    r"\bdriver\b", r"\bcdl\b|commercial driver", r"warehouse", r"forklift", r"security (guard|officer)", r"janitor",
    r"custodian", r"housekeep", r"\bcleaner\b|cleaning", r"\bmover\b", r"delivery", r"courier", r"\bpicker\b",
    r"\bpacker\b", r"material handler", r"production (worker|operator|associate)", r"machine operator", r"assembler",
    r"\bstocker\b", r"police", r"firefighter", r"correctional", r"mail (carrier|handler)", r"dispatcher",
    r"package handler", r"loader|unloader", r"sanitation", r"\bguard\b", r"truck", r"bus operator", r"crossing guard",
]

# =============================================================================
# 3. LinkedIn job-function codes (jobs/job_skills.csv -> mappings/skills.csv)
# =============================================================================
FUNCTION_TO_CATEGORIES: dict[str, list[tuple[str, float]]] = {
    "Accounting/Auditing": [("ACCOUNTANT", 1.0), ("FINANCE", 0.4)],
    "Finance": [("FINANCE", 1.0), ("ACCOUNTANT", 0.4), ("BANKING", 0.4)],
    "Information Technology": [("INFORMATION-TECHNOLOGY", 1.0)],
    "Engineering": [("ENGINEERING", 1.0), ("INFORMATION-TECHNOLOGY", 0.3)],
    "Sales": [("SALES", 1.0), ("BUSINESS-DEVELOPMENT", 0.4)],
    "Business Development": [("BUSINESS-DEVELOPMENT", 1.0), ("SALES", 0.5)],
    "Human Resources": [("HR", 1.0)],
    "Health Care Provider": [("HEALTHCARE", 1.0)],
    "Education": [("TEACHER", 1.0)],
    "Training": [("TEACHER", 0.4), ("HR", 0.4), ("FITNESS", 0.2)],
    "Legal": [("ADVOCATE", 1.0)],
    "Public Relations": [("PUBLIC-RELATIONS", 1.0)],
    "Marketing": [("DIGITAL-MEDIA", 0.6), ("PUBLIC-RELATIONS", 0.4), ("BUSINESS-DEVELOPMENT", 0.4)],
    "Advertising": [("DIGITAL-MEDIA", 0.8), ("PUBLIC-RELATIONS", 0.4)],
    "Design": [("DESIGNER", 1.0)],
    "Art/Creative": [("ARTS", 0.7), ("DESIGNER", 0.6), ("DIGITAL-MEDIA", 0.4)],
    "Writing/Editing": [("DIGITAL-MEDIA", 0.6), ("PUBLIC-RELATIONS", 0.4)],
    "Consulting": [("CONSULTANT", 1.0)],
    "Customer Service": [("BPO", 0.8), ("SALES", 0.3)],
    "Administrative": [("BPO", 0.3)],
    "Manufacturing": [("ENGINEERING", 0.4)],
    "Production": [("ENGINEERING", 0.3)],
    "Quality Assurance": [("ENGINEERING", 0.4), ("INFORMATION-TECHNOLOGY", 0.3)],
    "Product Management": [("INFORMATION-TECHNOLOGY", 0.4), ("BUSINESS-DEVELOPMENT", 0.3)],
    "Strategy/Planning": [("CONSULTANT", 0.5), ("BUSINESS-DEVELOPMENT", 0.4)],
    "General Business": [("BUSINESS-DEVELOPMENT", 0.3), ("CONSULTANT", 0.3)],
    "Analyst": [("FINANCE", 0.3), ("INFORMATION-TECHNOLOGY", 0.3)],
    "Science": [("HEALTHCARE", 0.2)],
    # Deliberately unmapped (no category signal): Management, Project Management, Research,
    # Supply Chain, Distribution, Purchasing, Other.
}

# =============================================================================
# 4. LinkedIn industries (job_industries / company_industries) -> categories
#    Industries are company-level and therefore weaker evidence than titles; an
#    industry absent from this dict carries no signal (see industry_mapping_table.csv).
# =============================================================================
INDUSTRY_TO_CATEGORIES: dict[str, list[tuple[str, float]]] = {
    # Healthcare & wellness
    "Hospitals and Health Care": [("HEALTHCARE", 1.0)], "Hospitals": [("HEALTHCARE", 1.0)],
    "Medical Practices": [("HEALTHCARE", 1.0)], "Mental Health Care": [("HEALTHCARE", 1.0)],
    "Home Health Care Services": [("HEALTHCARE", 1.0)], "Nursing Homes and Residential Care Facilities": [("HEALTHCARE", 1.0)],
    "Physical, Occupational and Speech Therapists": [("HEALTHCARE", 1.0)], "Dentists": [("HEALTHCARE", 1.0)],
    "Alternative Medicine": [("HEALTHCARE", 0.8), ("FITNESS", 0.3)], "Medical and Diagnostic Laboratories": [("HEALTHCARE", 0.9)],
    "Public Health": [("HEALTHCARE", 0.9)], "Health and Human Services": [("HEALTHCARE", 0.7)],
    "Individual and Family Services": [("HEALTHCARE", 0.5), ("ADVOCATE", 0.3)],
    "Retail Pharmacies": [("HEALTHCARE", 0.8), ("SALES", 0.3)], "Retail Health and Personal Care Products": [("HEALTHCARE", 0.4), ("SALES", 0.5)],
    "Veterinary Services": [("HEALTHCARE", 0.6), ("AGRICULTURE", 0.3)], "Veterinary": [("HEALTHCARE", 0.6), ("AGRICULTURE", 0.3)],
    "Medical Equipment Manufacturing": [("HEALTHCARE", 0.5), ("ENGINEERING", 0.5)], "Medical Device": [("HEALTHCARE", 0.5), ("ENGINEERING", 0.5)],
    "Pharmaceutical Manufacturing": [("HEALTHCARE", 0.5), ("ENGINEERING", 0.3)],
    "Biotechnology Research": [("HEALTHCARE", 0.4), ("ENGINEERING", 0.3)], "Biotechnology": [("HEALTHCARE", 0.4), ("ENGINEERING", 0.3)],
    "Wellness and Fitness Services": [("FITNESS", 1.0)], "Health, Wellness & Fitness": [("FITNESS", 0.9), ("HEALTHCARE", 0.3)],
    "Recreational Facilities": [("FITNESS", 0.8)], "Sports and Recreation Instruction": [("FITNESS", 0.9), ("TEACHER", 0.3)],
    "Spectator Sports": [("FITNESS", 0.5)], "Sports Teams and Clubs": [("FITNESS", 0.6)], "Golf Courses and Country Clubs": [("FITNESS", 0.5), ("CHEF", 0.3)],
    "Sporting Goods Manufacturing": [("FITNESS", 0.3), ("SALES", 0.3)],
    "Personal Care Services": [("FITNESS", 0.3)],
    # IT & technology
    "IT Services and IT Consulting": [("INFORMATION-TECHNOLOGY", 1.0), ("CONSULTANT", 0.4)],
    "Information Technology & Services": [("INFORMATION-TECHNOLOGY", 1.0), ("CONSULTANT", 0.3)],
    "Software Development": [("INFORMATION-TECHNOLOGY", 1.0)], "Computer and Network Security": [("INFORMATION-TECHNOLOGY", 1.0)],
    "Technology, Information and Internet": [("INFORMATION-TECHNOLOGY", 0.9)], "Technology, Information and Media": [("INFORMATION-TECHNOLOGY", 0.7), ("DIGITAL-MEDIA", 0.4)],
    "Information Services": [("INFORMATION-TECHNOLOGY", 0.8)], "IT System Custom Software Development": [("INFORMATION-TECHNOLOGY", 1.0)],
    "IT System Data Services": [("INFORMATION-TECHNOLOGY", 1.0)], "IT System Testing and Evaluation": [("INFORMATION-TECHNOLOGY", 1.0)],
    "IT System Operations and Maintenance": [("INFORMATION-TECHNOLOGY", 1.0)], "IT System Design Services": [("INFORMATION-TECHNOLOGY", 1.0)],
    "IT System Training and Support": [("INFORMATION-TECHNOLOGY", 1.0)], "IT System Installation and Disposal": [("INFORMATION-TECHNOLOGY", 1.0)],
    "Data Infrastructure and Analytics": [("INFORMATION-TECHNOLOGY", 1.0)], "Data Security Software Products": [("INFORMATION-TECHNOLOGY", 1.0)],
    "Business Intelligence Platforms": [("INFORMATION-TECHNOLOGY", 1.0)], "Desktop Computing Software Products": [("INFORMATION-TECHNOLOGY", 1.0)],
    "Computer Networking Products": [("INFORMATION-TECHNOLOGY", 0.9)], "Computer Networking": [("INFORMATION-TECHNOLOGY", 0.9)],
    "Computer Hardware Manufacturing": [("INFORMATION-TECHNOLOGY", 0.6), ("ENGINEERING", 0.6)], "Computer Hardware": [("INFORMATION-TECHNOLOGY", 0.6), ("ENGINEERING", 0.6)],
    "Computers and Electronics Manufacturing": [("ENGINEERING", 0.6), ("INFORMATION-TECHNOLOGY", 0.5)],
    "Telecommunications": [("INFORMATION-TECHNOLOGY", 0.6), ("ENGINEERING", 0.3)], "Wireless Services": [("INFORMATION-TECHNOLOGY", 0.6)],
    "Computer Games": [("INFORMATION-TECHNOLOGY", 0.7), ("DIGITAL-MEDIA", 0.4), ("DESIGNER", 0.3)],
    "Internet Marketplace Platforms": [("INFORMATION-TECHNOLOGY", 0.6), ("SALES", 0.3)], "Social Networking Platforms": [("INFORMATION-TECHNOLOGY", 0.6), ("DIGITAL-MEDIA", 0.5)],
    "Blockchain Services": [("INFORMATION-TECHNOLOGY", 0.8), ("FINANCE", 0.3)], "Climate Data and Analytics": [("INFORMATION-TECHNOLOGY", 0.6)],
    "Digital Accessibility Services": [("INFORMATION-TECHNOLOGY", 0.6), ("DESIGNER", 0.4)],
    "Semiconductor Manufacturing": [("ENGINEERING", 0.8)], "Semiconductors": [("ENGINEERING", 0.8)],
    "Renewable Energy Semiconductor Manufacturing": [("ENGINEERING", 0.8)],
    # Finance / banking / accounting / insurance
    "Financial Services": [("FINANCE", 0.8), ("BANKING", 0.6)], "Banking": [("BANKING", 1.0), ("FINANCE", 0.5)],
    "Investment Banking": [("BANKING", 0.9), ("FINANCE", 0.8)], "Credit Intermediation": [("BANKING", 0.9)], "Loan Brokers": [("BANKING", 0.9)],
    "Investment Management": [("FINANCE", 1.0)], "Investment Advice": [("FINANCE", 1.0)], "Capital Markets": [("FINANCE", 0.9), ("BANKING", 0.5)],
    "Venture Capital and Private Equity Principals": [("FINANCE", 0.9), ("BUSINESS-DEVELOPMENT", 0.3)],
    "Securities and Commodity Exchanges": [("FINANCE", 0.9)], "Funds and Trusts": [("FINANCE", 0.8), ("BANKING", 0.4)],
    "Pension Funds": [("FINANCE", 0.8)], "Trusts and Estates": [("FINANCE", 0.5), ("ADVOCATE", 0.5)],
    "Accounting": [("ACCOUNTANT", 1.0), ("FINANCE", 0.4)],
    "Insurance": [("FINANCE", 0.6), ("SALES", 0.3)], "Insurance Carriers": [("FINANCE", 0.6)], "Insurance Agencies and Brokerages": [("SALES", 0.6), ("FINANCE", 0.4)],
    "Insurance and Employee Benefit Funds": [("FINANCE", 0.5), ("HR", 0.4)], "Claims Adjusting, Actuarial Services": [("FINANCE", 0.6), ("BPO", 0.3)],
    "Collection Agencies": [("BPO", 0.7), ("BANKING", 0.3)],
    # HR / staffing / outsourcing
    "Human Resources Services": [("HR", 1.0)], "Human Resources": [("HR", 1.0)], "Executive Search Services": [("HR", 0.9)],
    "Professional Training and Coaching": [("TEACHER", 0.5), ("HR", 0.4), ("CONSULTANT", 0.3)],
    "Outsourcing and Offshoring Consulting": [("BPO", 1.0), ("CONSULTANT", 0.4)], "Telephone Call Centers": [("BPO", 1.0)],
    "Administrative and Support Services": [("BPO", 0.6)], "Office Administration": [("BPO", 0.4)],
    # "Staffing and Recruiting" is intentionally NOT mapped: agencies post every kind of job.
    # Consulting / business services
    "Business Consulting and Services": [("CONSULTANT", 1.0), ("BUSINESS-DEVELOPMENT", 0.3)], "Operations Consulting": [("CONSULTANT", 1.0)],
    "Strategic Management Services": [("CONSULTANT", 1.0)], "Professional Services": [("CONSULTANT", 0.6)],
    "Market Research": [("CONSULTANT", 0.5), ("DIGITAL-MEDIA", 0.3)], "Think Tanks": [("CONSULTANT", 0.5)],
    "Research Services": [("CONSULTANT", 0.3)], "Business Content": [("DIGITAL-MEDIA", 0.5), ("CONSULTANT", 0.3)],
    "Environmental Services": [("ENGINEERING", 0.5), ("AGRICULTURE", 0.2)],
    # Legal
    "Law Practice": [("ADVOCATE", 1.0)], "Legal Services": [("ADVOCATE", 1.0)], "Courts of Law": [("ADVOCATE", 1.0)],
    "Alternative Dispute Resolution": [("ADVOCATE", 1.0)], "Administration of Justice": [("ADVOCATE", 0.8)],
    "Legislative Offices": [("ADVOCATE", 0.5), ("PUBLIC-RELATIONS", 0.4)],
    # Marketing / media / PR / design / arts
    "Advertising Services": [("DIGITAL-MEDIA", 0.9), ("PUBLIC-RELATIONS", 0.4), ("DESIGNER", 0.3)],
    "Marketing Services": [("DIGITAL-MEDIA", 0.9), ("PUBLIC-RELATIONS", 0.4)],
    "Public Relations and Communications Services": [("PUBLIC-RELATIONS", 1.0), ("DIGITAL-MEDIA", 0.4)],
    "Government Relations Services": [("PUBLIC-RELATIONS", 0.9), ("ADVOCATE", 0.3)], "Political Organizations": [("PUBLIC-RELATIONS", 0.6)],
    "Public Policy Offices": [("PUBLIC-RELATIONS", 0.5), ("ADVOCATE", 0.3)], "Events Services": [("PUBLIC-RELATIONS", 0.6), ("CHEF", 0.3)],
    "Fundraising": [("PUBLIC-RELATIONS", 0.6), ("BUSINESS-DEVELOPMENT", 0.4)], "Philanthropic Fundraising Services": [("PUBLIC-RELATIONS", 0.6), ("BUSINESS-DEVELOPMENT", 0.4)],
    "Online Audio and Video Media": [("DIGITAL-MEDIA", 1.0)], "Broadcast Media Production and Distribution": [("DIGITAL-MEDIA", 1.0)],
    "Media Production": [("DIGITAL-MEDIA", 1.0)], "Movies, Videos, and Sound": [("DIGITAL-MEDIA", 0.9), ("ARTS", 0.4)],
    "Animation and Post-production": [("DIGITAL-MEDIA", 0.9), ("DESIGNER", 0.5)], "Internet Publishing": [("DIGITAL-MEDIA", 0.9)],
    "Internet News": [("DIGITAL-MEDIA", 0.9)], "Online Media": [("DIGITAL-MEDIA", 1.0)], "Newspaper Publishing": [("DIGITAL-MEDIA", 0.7)],
    "Book and Periodical Publishing": [("DIGITAL-MEDIA", 0.6), ("ARTS", 0.3)], "Writing and Editing": [("DIGITAL-MEDIA", 0.6), ("ARTS", 0.4)],
    "Translation and Localization": [("DIGITAL-MEDIA", 0.3), ("BPO", 0.3)], "Printing Services": [("DESIGNER", 0.4), ("DIGITAL-MEDIA", 0.3)],
    "Entertainment Providers": [("ARTS", 0.6), ("DIGITAL-MEDIA", 0.4)], "Entertainment": [("ARTS", 0.6), ("DIGITAL-MEDIA", 0.4)],
    "Design Services": [("DESIGNER", 1.0)], "Graphic Design": [("DESIGNER", 1.0)], "Design": [("DESIGNER", 1.0)],
    "Interior Design": [("DESIGNER", 1.0)], "Architecture and Planning": [("DESIGNER", 0.7), ("CONSTRUCTION", 0.4), ("ENGINEERING", 0.3)],
    "Accessible Architecture and Design": [("DESIGNER", 0.8), ("CONSTRUCTION", 0.3)], "Photography": [("ARTS", 0.7), ("DIGITAL-MEDIA", 0.5)],
    "Performing Arts": [("ARTS", 1.0)], "Performing Arts and Spectator Sports": [("ARTS", 0.9)], "Theater Companies": [("ARTS", 1.0)],
    "Musicians": [("ARTS", 1.0)], "Artists and Writers": [("ARTS", 1.0)], "Fine Art": [("ARTS", 1.0)],
    "Museums, Historical Sites, and Zoos": [("ARTS", 0.9)], "Museums": [("ARTS", 1.0)], "Retail Art Supplies": [("ARTS", 0.5), ("SALES", 0.4)],
    "Retail Musical Instruments": [("ARTS", 0.5), ("SALES", 0.4)], "Libraries": [("TEACHER", 0.4), ("ARTS", 0.3)],
    # Education
    "Higher Education": [("TEACHER", 0.8)], "Primary and Secondary Education": [("TEACHER", 1.0)], "Education": [("TEACHER", 0.9)],
    "Education Administration Programs": [("TEACHER", 0.9)], "Education Management": [("TEACHER", 0.8)],
    "E-Learning Providers": [("TEACHER", 0.6), ("INFORMATION-TECHNOLOGY", 0.4)], "E-learning": [("TEACHER", 0.6), ("INFORMATION-TECHNOLOGY", 0.4)],
    "Technical and Vocational Training": [("TEACHER", 0.8)],
    # Construction / engineering / manufacturing
    "Construction": [("CONSTRUCTION", 1.0)], "Building Construction": [("CONSTRUCTION", 1.0)], "Residential Building Construction": [("CONSTRUCTION", 1.0)],
    "Nonresidential Building Construction": [("CONSTRUCTION", 1.0)], "Specialty Trade Contractors": [("CONSTRUCTION", 1.0)],
    "Building Equipment Contractors": [("CONSTRUCTION", 1.0)], "Utility System Construction": [("CONSTRUCTION", 1.0), ("ENGINEERING", 0.4)],
    "Civil Engineering": [("ENGINEERING", 0.9), ("CONSTRUCTION", 0.6)], "Wholesale Building Materials": [("CONSTRUCTION", 0.5), ("SALES", 0.4)],
    "Building Materials": [("CONSTRUCTION", 0.6)], "Construction Hardware Manufacturing": [("CONSTRUCTION", 0.5), ("ENGINEERING", 0.4)],
    "Glass, Ceramics and Concrete Manufacturing": [("CONSTRUCTION", 0.4), ("ENGINEERING", 0.4)], "Retail Building Materials and Garden Equipment": [("SALES", 0.5), ("CONSTRUCTION", 0.3)],
    "Architectural and Structural Metal Manufacturing": [("ENGINEERING", 0.5), ("CONSTRUCTION", 0.4)],
    "Surveying and Mapping Services": [("ENGINEERING", 0.6), ("CONSTRUCTION", 0.5)], "Engineering Services": [("ENGINEERING", 1.0)],
    "Mechanical Or Industrial Engineering": [("ENGINEERING", 1.0)], "Robotics Engineering": [("ENGINEERING", 1.0)],
    "Industrial Automation": [("ENGINEERING", 0.9)], "Automation Machinery Manufacturing": [("ENGINEERING", 0.8)],
    "Industrial Machinery Manufacturing": [("ENGINEERING", 0.7)], "Machinery Manufacturing": [("ENGINEERING", 0.7)],
    "Manufacturing": [("ENGINEERING", 0.5)], "Appliances, Electrical, and Electronics Manufacturing": [("ENGINEERING", 0.7)],
    "Electrical Equipment Manufacturing": [("ENGINEERING", 0.7)], "Chemical Manufacturing": [("ENGINEERING", 0.6)],
    "Oil and Gas": [("ENGINEERING", 0.6)], "Oil, Gas, and Mining": [("ENGINEERING", 0.6)], "Mining": [("ENGINEERING", 0.5)],
    "Utilities": [("ENGINEERING", 0.6)], "Electric Power Generation": [("ENGINEERING", 0.7)],
    "Electric Power Transmission, Control, and Distribution": [("ENGINEERING", 0.7)], "Services for Renewable Energy": [("ENGINEERING", 0.6)],
    "Renewable Energy Power Generation": [("ENGINEERING", 0.7)], "Renewable Energy Equipment Manufacturing": [("ENGINEERING", 0.7)],
    "Solar Electric Power Generation": [("ENGINEERING", 0.7)], "Wind Electric Power Generation": [("ENGINEERING", 0.7)],
    "Renewables & Environment": [("ENGINEERING", 0.6)], "Engines and Power Transmission Equipment Manufacturing": [("ENGINEERING", 0.7)],
    "HVAC and Refrigeration Equipment Manufacturing": [("ENGINEERING", 0.6), ("CONSTRUCTION", 0.3)],
    "Measuring and Control Instrument Manufacturing": [("ENGINEERING", 0.7)], "Space Research and Technology": [("ENGINEERING", 0.8), ("AVIATION", 0.5)],
    "Nanotechnology Research": [("ENGINEERING", 0.7)], "Robot Manufacturing": [("ENGINEERING", 0.9)],
    "Shipbuilding": [("ENGINEERING", 0.6)], "Railroad Equipment Manufacturing": [("ENGINEERING", 0.6)],
    "Plastics Manufacturing": [("ENGINEERING", 0.4)], "Packaging and Containers Manufacturing": [("ENGINEERING", 0.4)],
    "Fabricated Metal Products": [("ENGINEERING", 0.5)], "Primary Metal Manufacturing": [("ENGINEERING", 0.4)],
    # Automotive / aviation
    "Motor Vehicle Manufacturing": [("AUTOMOBILE", 0.8), ("ENGINEERING", 0.5)], "Motor Vehicle Parts Manufacturing": [("AUTOMOBILE", 0.8), ("ENGINEERING", 0.5)],
    "Automotive": [("AUTOMOBILE", 1.0)], "Retail Motor Vehicles": [("AUTOMOBILE", 1.0), ("SALES", 0.4)],
    "Wholesale Motor Vehicles and Parts": [("AUTOMOBILE", 0.8), ("SALES", 0.3)], "Vehicle Repair and Maintenance": [("AUTOMOBILE", 1.0)],
    "Alternative Fuel Vehicle Manufacturing": [("AUTOMOBILE", 0.8), ("ENGINEERING", 0.5)],
    "Airlines and Aviation": [("AVIATION", 1.0)], "Aviation and Aerospace Component Manufacturing": [("AVIATION", 0.9), ("ENGINEERING", 0.5)],
    "Aviation & Aerospace": [("AVIATION", 1.0), ("ENGINEERING", 0.4)], "Defense and Space Manufacturing": [("ENGINEERING", 0.6), ("AVIATION", 0.5)],
    "Defense & Space": [("ENGINEERING", 0.6), ("AVIATION", 0.5)],
    # Food / hospitality / agriculture
    "Restaurants": [("CHEF", 1.0)], "Food and Beverage Services": [("CHEF", 0.9)], "Caterers": [("CHEF", 1.0)],
    "Accommodation and Food Services": [("CHEF", 0.7)], "Hospitality": [("CHEF", 0.5)], "Hotels and Motels": [("CHEF", 0.4)],
    "Bed-and-Breakfasts, Hostels, Homestays": [("CHEF", 0.4)], "Food and Beverage Manufacturing": [("CHEF", 0.3), ("AGRICULTURE", 0.3), ("ENGINEERING", 0.3)],
    "Food & Beverages": [("CHEF", 0.5)], "Baked Goods Manufacturing": [("CHEF", 0.5)], "Food Production": [("AGRICULTURE", 0.5), ("CHEF", 0.3)],
    "Farming": [("AGRICULTURE", 1.0)], "Farming, Ranching, Forestry": [("AGRICULTURE", 1.0)], "Horticulture": [("AGRICULTURE", 1.0)],
    "Forestry and Logging": [("AGRICULTURE", 0.8)], "Fisheries": [("AGRICULTURE", 0.8)], "Dairy": [("AGRICULTURE", 0.8)],
    "Dairy Product Manufacturing": [("AGRICULTURE", 0.6)], "Agricultural Chemical Manufacturing": [("AGRICULTURE", 0.8)],
    "Agriculture, Construction, Mining Machinery Manufacturing": [("ENGINEERING", 0.5), ("AGRICULTURE", 0.4)],
    "Animal Feed Manufacturing": [("AGRICULTURE", 0.8)], "Wholesale Raw Farm Products": [("AGRICULTURE", 0.8)],
    "Landscaping Services": [("AGRICULTURE", 0.5)], "Wineries": [("AGRICULTURE", 0.6), ("CHEF", 0.3)],
    "Paper and Forest Product Manufacturing": [("AGRICULTURE", 0.3), ("ENGINEERING", 0.3)], "Conservation Programs": [("AGRICULTURE", 0.4)],
    "Zoos and Botanical Gardens": [("AGRICULTURE", 0.4), ("ARTS", 0.3)], "Retail Florists": [("AGRICULTURE", 0.4), ("SALES", 0.4)],
    # Apparel / retail / sales
    "Retail Apparel and Fashion": [("APPAREL", 1.0), ("SALES", 0.4)], "Apparel & Fashion": [("APPAREL", 1.0)],
    "Apparel Manufacturing": [("APPAREL", 1.0)], "Textile Manufacturing": [("APPAREL", 0.9)], "Fashion Accessories Manufacturing": [("APPAREL", 0.9)],
    "Footwear Manufacturing": [("APPAREL", 0.9)], "Wholesale Apparel and Sewing Supplies": [("APPAREL", 0.9)], "Wholesale Footwear": [("APPAREL", 0.8)],
    "Retail Luxury Goods and Jewelry": [("APPAREL", 0.5), ("SALES", 0.6)], "Luxury Goods & Jewelry": [("APPAREL", 0.5), ("SALES", 0.5)],
    "Wholesale Luxury Goods and Jewelry": [("APPAREL", 0.4), ("SALES", 0.5)], "Cosmetics": [("SALES", 0.4), ("APPAREL", 0.3)],
    "Retail": [("SALES", 0.6)], "Retail Groceries": [("SALES", 0.4), ("CHEF", 0.3)], "Food and Beverage Retail": [("SALES", 0.4), ("CHEF", 0.3)],
    "Retail Office Equipment": [("SALES", 0.6)], "Retail Appliances, Electrical, and Electronic Equipment": [("SALES", 0.6)],
    "Retail Furniture and Home Furnishings": [("SALES", 0.6)], "Retail Office Supplies and Gifts": [("SALES", 0.6)],
    "Retail Books and Printed News": [("SALES", 0.5)], "Online and Mail Order Retail": [("SALES", 0.5), ("DIGITAL-MEDIA", 0.3)],
    "Wholesale": [("SALES", 0.5)], "Wholesale Import and Export": [("SALES", 0.4), ("BUSINESS-DEVELOPMENT", 0.3)],
    "International Trade and Development": [("BUSINESS-DEVELOPMENT", 0.5)], "Real Estate": [("SALES", 0.5)],
    "Real Estate Agents and Brokers": [("SALES", 0.8)], "Commercial Real Estate": [("SALES", 0.5), ("BUSINESS-DEVELOPMENT", 0.3)],
    "Leasing Non-residential Real Estate": [("SALES", 0.4)], "Consumer Goods": [("SALES", 0.4)], "Consumer Electronics": [("SALES", 0.4), ("ENGINEERING", 0.3)],
    "Consumer Services": [("BPO", 0.3), ("SALES", 0.3)],
}


# =============================================================================
# Signal computation
# =============================================================================
def _compile_title_rules(rules: Iterable[tuple[str, str, float]]) -> list[tuple[re.Pattern[str], int, float]]:
    return [(re.compile(p, re.IGNORECASE), CAT_INDEX[c], w) for p, c, w in rules]


_TITLE_RX = _compile_title_rules(TITLE_RULES)
_OOS_RX = re.compile("|".join(OUT_OF_SCOPE_TITLE_PATTERNS), re.IGNORECASE)


def title_scores(title: str) -> np.ndarray:
    """Per-category title score = max weight of matching :data:`TITLE_RULES`."""
    s = np.zeros(len(CV_CATEGORIES), dtype=np.float32)
    for rx, ci, w in _TITLE_RX:
        if w > s[ci] and rx.search(title):
            s[ci] = w
    return s


def lookup_scores(keys: Iterable[str], table: dict[str, list[tuple[str, float]]]) -> np.ndarray:
    """Per-category max weight over a list of keys (industries or job functions)."""
    s = np.zeros(len(CV_CATEGORIES), dtype=np.float32)
    for k in keys:
        for cat, w in table.get(k, []):
            s[CAT_INDEX[cat]] = max(s[CAT_INDEX[cat]], w)
    return s


def classifier_scores(cvs: pd.DataFrame, job_texts: list[str], seed: int, log: Any) -> np.ndarray:
    """Train TF-IDF + LogReg on the CV *train* split and return P(category | job text)."""
    train = cvs[cvs.split == "train"]
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True, max_features=200_000)
    X = vec.fit_transform(train.text_lex)
    clf = LogisticRegression(C=5.0, max_iter=2000, class_weight="balanced", random_state=seed)
    clf.fit(X, train.category)
    val = cvs[cvs.split == "val"]
    if len(val):
        from sklearn.metrics import f1_score

        f1 = f1_score(val.category, clf.predict(vec.transform(val.text_lex)), average="macro")
        log.info("  CV classifier sanity check: val macro-F1 = %.3f", f1)
    proba = clf.predict_proba(vec.transform(job_texts))
    out = np.zeros((len(job_texts), len(CV_CATEGORIES)), dtype=np.float32)
    for j, c in enumerate(clf.classes_):
        out[:, CAT_INDEX[c]] = proba[:, j]
    return out


def embedding_scores(
    cvs: pd.DataFrame, jobs: pd.DataFrame, job_texts: list[str], acfg: dict[str, Any], cache_path: Any, log: Any
) -> np.ndarray | None:
    """Softmax over cosine(job, category prototype); prototypes = CV-train centroid ⊕ description."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        log.warning("  sentence-transformers not installed -> embedding signal disabled")
        return None
    model = SentenceTransformer(acfg["embedding_model"], device="cpu")
    model.max_seq_length = int(acfg["embedding_max_seq_length"])
    bs = int(acfg["embedding_batch_size"])

    train = cvs[cvs.split == "train"]
    cv_emb = model.encode(train.text_clean.str[:2000].tolist(), batch_size=bs, normalize_embeddings=True, show_progress_bar=True)
    desc_emb = model.encode([CATEGORY_DESCRIPTIONS[c] for c in CV_CATEGORIES], normalize_embeddings=True)
    protos = np.zeros((len(CV_CATEGORIES), cv_emb.shape[1]), dtype=np.float32)
    for c, i in CAT_INDEX.items():
        centroid = cv_emb[(train.category == c).to_numpy()].mean(axis=0)
        centroid /= np.linalg.norm(centroid) + 1e-9
        p = 0.7 * centroid + 0.3 * desc_emb[i]
        protos[i] = p / (np.linalg.norm(p) + 1e-9)

    ids = jobs.job_id.to_numpy()
    job_emb = None
    cache = resolve(cache_path)
    ids_path = cache.with_suffix(".ids.npy")
    if cache.exists() and ids_path.exists() and np.array_equal(np.load(ids_path), ids):
        log.info("  loading cached job embeddings from %s", cache)
        job_emb = np.load(cache)
    if job_emb is None:
        log.info("  encoding %d jobs with %s (cached afterwards)", len(job_texts), acfg["embedding_model"])
        job_emb = model.encode(job_texts, batch_size=bs, normalize_embeddings=True, show_progress_bar=True).astype(np.float32)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, job_emb)
        np.save(ids_path, ids)
    sims = job_emb @ protos.T
    z = sims / float(acfg["embedding_temperature"])
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)


# =============================================================================
# Fusion, decision and relevance
# =============================================================================
def relevance(cv_category: str, job_category: str, tier: str, secondary: str | None, rcfg: dict[str, int]) -> int:
    """Proxy relevance grade of a job for a CV of ``cv_category`` (see module docstring)."""
    if cv_category == job_category:
        return int(rcfg["exact_strong"] if tier == "strong" else rcfg["exact_weak"])
    if secondary and cv_category == secondary:
        return int(rcfg["secondary"])
    if cv_category in ADJACENT_CATEGORIES[job_category]:
        return int(rcfg["adjacent"])
    return 0


def decide(
    T: np.ndarray, F: np.ndarray, I: np.ndarray, C: np.ndarray | None, E: np.ndarray | None,
    oos: np.ndarray, acfg: dict[str, Any],
) -> pd.DataFrame:
    """Fuse signals and apply the keep / tier rules. Returns one row of decisions per job."""
    w = acfg["weights"]
    parts = [(w["title"], T), (w["function"], F), (w["industry"], I)]
    if C is not None:
        parts.append((w["classifier"], C))
    if E is not None:
        parts.append((w["embedding"], E))
    fused = sum(wi * M for wi, M in parts) / sum(wi for wi, _ in parts)

    sem_parts = [M for M in (C, E) if M is not None]
    sem = np.mean(sem_parts, axis=0) if sem_parts else np.zeros_like(T)
    sem_rank = (-sem).argsort(axis=1).argsort(axis=1)  # 0 = best

    order = (-fused).argsort(axis=1)
    top, second = order[:, 0], order[:, 1]
    rows = np.arange(len(fused))
    conf = fused[rows, top]
    margin = conf - fused[rows, second]

    has_title = T[rows, top] > 0
    any_title = T.max(axis=1) > 0
    has_struct = (F[rows, top] > 0) | (I[rows, top] > 0)
    in_sem_topk = sem_rank[rows, top] < int(acfg["industry_needs_semantic_topk"])
    sem_only_ok = np.ones(len(fused), dtype=bool)
    for M in sem_parts:
        sem_only_ok &= M[rows, top] >= float(acfg["semantic_only_min_prob"])
    if not sem_parts:
        sem_only_ok[:] = False

    min_c, strong_c = float(acfg["min_confidence"]), float(acfg["strong_confidence"])
    keep = np.zeros(len(fused), dtype=bool)
    reason = np.array(["unrelated_low_evidence"] * len(fused), dtype=object)
    path = np.array(["none"] * len(fused), dtype=object)

    m_oos = oos & ~any_title
    reason[m_oos] = "out_of_scope_title"
    m_title = ~m_oos & has_title & (conf >= min_c)
    m_struct = ~m_oos & ~has_title & has_struct & (conf >= min_c) & in_sem_topk
    m_sem = ~m_oos & ~has_title & ~has_struct & sem_only_ok
    keep[m_title | m_struct | m_sem] = True
    path[m_title], path[m_struct], path[m_sem] = "title", "function/industry+semantic", "semantic_only"
    reason[keep] = "kept"
    reason[~m_oos & ~keep & has_title] = "title_hit_low_confidence"
    reason[~m_oos & ~keep & ~has_title & has_struct] = "struct_hit_not_supported_by_semantics"

    strong = keep & has_title & (T[rows, top] >= 0.8) & (conf >= strong_c)
    tier = np.where(strong, "strong", np.where(keep, "weak", "dropped"))

    sec_ok = (fused[rows, second] >= float(acfg["secondary_min_score"])) & (
        (T[rows, second] > 0) | (F[rows, second] > 0) | (I[rows, second] > 0)
    )
    cats = np.array(CV_CATEGORIES, dtype=object)
    top3 = [
        "; ".join(f"{cats[j]}={fused[i, j]:.2f}" for j in order[i, :3]) for i in range(len(fused))
    ]

    def _src(i: int) -> str:
        c = top[i]
        names = [n for n, M in (("title", T), ("function", F), ("industry", I)) if M[i, c] > 0]
        if C is not None and C[i].argmax() == c:
            names.append("classifier")
        if E is not None and E[i].argmax() == c:
            names.append("embedding")
        return "+".join(names) or "none"

    return pd.DataFrame({
        "category": cats[top],
        "secondary_category": np.where(sec_ok & keep, cats[second], None),
        "alignment_confidence": conf.round(4),
        "alignment_margin": margin.round(4),
        "alignment_tier": tier,
        "keep": keep,
        "decision_path": path,
        "drop_reason": np.where(keep, None, reason),
        "title_score": T[rows, top],
        "function_score": F[rows, top],
        "industry_score": I[rows, top],
        "classifier_prob": C[rows, top].round(4) if C is not None else np.nan,
        "embedding_prob": E[rows, top].round(4) if E is not None else np.nan,
        "semantic_rank": sem_rank[rows, top],
        "top3": top3,
        "evidence": [_src(i) for i in range(len(fused))],
    })


def build_category_qrels(jobs: pd.DataFrame, rcfg: dict[str, int]) -> pd.DataFrame:
    """Expand kept jobs into ``(job_id, cv_category, rel)`` rows with ``rel > 0``."""
    recs = []
    for jid, cat, tier, sec in jobs[["job_id", "category", "alignment_tier", "secondary_category"]].itertuples(index=False):
        for k in CV_CATEGORIES:
            r = relevance(k, cat, tier, sec, rcfg)
            if r > 0:
                recs.append((jid, k, r))
    return pd.DataFrame(recs, columns=["job_id", "cv_category", "rel"])


def cap_per_category(jobs: pd.DataFrame, cap: int | None, seed: int) -> pd.DataFrame:
    """Optionally keep at most ``cap`` jobs per category (strong tier first, then by confidence)."""
    if not cap:
        return jobs
    rng = np.random.RandomState(seed)
    jobs = jobs.assign(_r=rng.rand(len(jobs)), _s=(jobs.alignment_tier == "strong").astype(int))
    jobs = jobs.sort_values(["category", "_s", "alignment_confidence", "_r"], ascending=[True, False, False, True])
    return jobs.groupby("category", group_keys=False).head(cap).drop(columns=["_r", "_s"])


def validation_sample(all_jobs: pd.DataFrame, per_cat: int, borderline: int, seed: int) -> pd.DataFrame:
    """Stratified sample of kept jobs + borderline kept/dropped jobs for manual annotation."""
    kept = all_jobs[all_jobs.keep]
    strat = kept.groupby("category", group_keys=False).apply(
        lambda g: g.sample(min(per_cat, len(g)), random_state=seed)
    ).assign(sample_type="stratified")
    rest = kept.drop(strat.index)
    low_margin = rest.nsmallest(borderline // 2, "alignment_margin").assign(sample_type="borderline_kept_low_margin")
    near_miss = (
        all_jobs[~all_jobs.keep & all_jobs.drop_reason.ne("out_of_scope_title")]
        .nlargest(borderline - borderline // 2, "alignment_confidence")
        .assign(sample_type="borderline_dropped_near_miss")
    )
    cols = [
        "sample_type", "job_id", "title_raw", "company_name", "industries", "functions", "category",
        "secondary_category", "alignment_tier", "alignment_confidence", "alignment_margin", "top3", "evidence",
        "decision_path", "drop_reason",
    ]
    out = pd.concat([strat, low_margin, near_miss])[cols].copy()
    out["industries"] = out.industries.apply(lambda v: " | ".join(v))
    out["functions"] = out.functions.apply(lambda v: " | ".join(v))
    out["annotator_category"] = ""   # fill with the correct LiveCareer category or NONE
    out["is_correct"] = ""           # 1 / 0
    return out.reset_index(drop=True)


def _is_annotated(path) -> bool:
    """True if a validation sample already holds any human annotation."""
    df = pd.read_csv(path, dtype=str)
    cols = [c for c in ("annotator_category", "is_correct") if c in df]
    return bool(cols) and bool(df[cols].apply(lambda s: s.str.strip().fillna("").ne("")).to_numpy().any())


def score_validation(path: str, log: Any) -> dict[str, Any]:
    """Compute mapping precision from an annotated validation sample."""
    df = pd.read_csv(resolve(path))
    df = df[df.annotator_category.notna() & (df.annotator_category.astype(str).str.strip() != "")]
    if df.empty:
        log.warning("No annotated rows in %s (fill `annotator_category`).", path)
        return {}
    df["annotator_category"] = df.annotator_category.str.strip().str.upper()
    kept = df[df.sample_type != "borderline_dropped_near_miss"]
    dropped = df[df.sample_type == "borderline_dropped_near_miss"]
    res: dict[str, Any] = {
        "n_annotated": len(df),
        "precision_kept": float((kept.category == kept.annotator_category).mean()) if len(kept) else None,
        "precision_kept_strong": float(
            (kept[kept.alignment_tier == "strong"].category == kept[kept.alignment_tier == "strong"].annotator_category).mean()
        ) if (kept.alignment_tier == "strong").any() else None,
        "precision_kept_weak": float(
            (kept[kept.alignment_tier == "weak"].category == kept[kept.alignment_tier == "weak"].annotator_category).mean()
        ) if (kept.alignment_tier == "weak").any() else None,
        "dropped_correctly_rate": float((dropped.annotator_category == "NONE").mean()) if len(dropped) else None,
        "per_category_precision": kept.groupby("category").apply(
            lambda g: round(float((g.category == g.annotator_category).mean()), 3)
        ).to_dict(),
    }
    log.info("Validation precision: %s", {k: v for k, v in res.items() if k != "per_category_precision"})
    return res


def write_report(all_jobs: pd.DataFrame, kept: pd.DataFrame, qrels: pd.DataFrame, cvs: pd.DataFrame,
                 industry_table: pd.DataFrame, stats: dict[str, Any], path: Any) -> None:
    """Markdown report summarising the alignment for review."""
    per_cat = (
        kept.groupby(["category", "alignment_tier"]).size().unstack(fill_value=0)
        .reindex(CV_CATEGORIES, fill_value=0)
    )
    per_cat["total"] = per_cat.sum(axis=1)
    per_cat["n_cvs"] = cvs.category.value_counts().reindex(CV_CATEGORIES).fillna(0).astype(int)
    per_cat["mean_conf"] = kept.groupby("category").alignment_confidence.mean().reindex(CV_CATEGORIES).round(3)
    lines = [
        "# Stage 2 – Taxonomy alignment report", "",
        f"* Jobs in: **{stats['jobs_in']:,}**  →  kept: **{stats['jobs_kept']:,}** "
        f"({stats['jobs_kept'] / max(stats['jobs_in'], 1):.1%}), dropped as unrelated: **{stats['jobs_dropped']:,}**",
        f"* Signals used: {', '.join(stats['signals'])}",
        f"* Qrels rows (rel>0): {len(qrels):,}  (rel=2: {(qrels.rel == 2).sum():,}, rel=1: {(qrels.rel == 1).sum():,})",
        f"* Jobs with rel=0 for every CV category after filtering: **{stats['jobs_all_zero_after_filter']}** (must be 0)",
        "", "## Drop reasons", "", pd.Series(stats["drop_reasons"]).rename("n").to_frame().to_markdown(), "",
        "## Decision paths (kept jobs)", "", pd.Series(stats["decision_paths"]).rename("n").to_frame().to_markdown(), "",
        "## Kept jobs per category", "", per_cat.to_markdown(), "",
        "## Signal agreement with the final label (kept jobs)", "",
        pd.Series(stats["signal_agreement"]).rename("agreement").to_frame().to_markdown(), "",
        "## Most frequent unmapped industries among dropped jobs", "",
        industry_table[industry_table.mapped_categories == ""].head(25).to_markdown(index=False), "",
    ]
    out = resolve(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")


# =============================================================================
# CLI
# =============================================================================
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="Path to config.yaml")
    ap.add_argument("--jobs", default=None, help="Override paths.jobs_clean")
    ap.add_argument("--resumes", default=None, help="Override paths.resumes_clean")
    ap.add_argument("--no-embeddings", action="store_true", help="Disable the sentence-embedding signal")
    ap.add_argument("--limit", type=int, default=None, help="Only align the first N jobs (debugging)")
    ap.add_argument("--score-validation", default=None, metavar="CSV", help="Score an annotated validation sample and exit")
    args = ap.parse_args(argv)

    cfg, log = setup("taxonomy_alignment", args.config)
    reports = resolve(cfg["paths"]["reports_dir"])
    if args.score_validation:
        save_json(score_validation(args.score_validation, log), reports / "alignment_validation_scores.json")
        return

    acfg, rcfg, seed = cfg["alignment"], cfg["relevance"], int(cfg["project"]["seed"])
    if args.no_embeddings:
        acfg["use_embeddings"] = False

    cvs = load_df(args.resumes or cfg["paths"]["resumes_clean"])
    jobs = load_df(args.jobs or cfg["paths"]["jobs_clean"])
    if args.limit:
        jobs = jobs.head(args.limit)
    jobs = jobs.reset_index(drop=True)
    jobs["industries"] = jobs.industries.apply(list)
    jobs["functions"] = jobs.functions.apply(list)
    missing = set(CV_CATEGORIES) - set(cvs.category)
    assert not missing, f"CV categories missing from resumes: {missing}"
    log.info("Aligning %d jobs to %d CV categories", len(jobs), len(CV_CATEGORIES))

    # --- deterministic signals ------------------------------------------------
    uniq = {t: title_scores(t) for t in jobs.title_norm.unique()}
    T = np.stack(jobs.title_norm.map(uniq).to_list())
    F = np.stack([lookup_scores(f, FUNCTION_TO_CATEGORIES) for f in jobs.functions])
    I = np.stack([lookup_scores(i, INDUSTRY_TO_CATEGORIES) for i in jobs.industries])
    oos = jobs.title_norm.str.contains(_OOS_RX).to_numpy()
    log.info("  title hit: %.1f%% | function hit: %.1f%% | industry hit: %.1f%% | out-of-scope title: %.1f%%",
             100 * (T.max(1) > 0).mean(), 100 * (F.max(1) > 0).mean(), 100 * (I.max(1) > 0).mean(), 100 * oos.mean())

    # --- learned signals ------------------------------------------------------
    n_chars = int(acfg["job_text_chars_for_semantics"])
    log.info("Training CV-category classifier (TF-IDF + LogReg) on CV train split ...")
    C = classifier_scores(cvs, jobs.text_lex.str[:n_chars].tolist(), seed, log)
    E = None
    if acfg.get("use_embeddings", True):
        log.info("Computing embedding signal ...")
        E = embedding_scores(cvs, jobs, jobs.text_clean.str[:n_chars].tolist(), acfg, cfg["paths"]["job_embeddings_cache"], log)

    # --- fusion & decision ----------------------------------------------------
    dec = decide(T, F, I, C, E, oos, acfg)
    all_jobs = pd.concat([jobs, dec], axis=1)
    kept = cap_per_category(all_jobs[all_jobs.keep].copy(), acfg.get("max_jobs_per_category"), seed)

    qrels = build_category_qrels(kept, rcfg)
    zero_jobs = set(kept.job_id) - set(qrels.job_id)
    assert not zero_jobs, f"{len(zero_jobs)} kept jobs have rel=0 for every CV category"

    # --- industry coverage table ----------------------------------------------
    ex = all_jobs[["job_id", "industries", "keep"]].explode("industries").dropna(subset=["industries"])
    industry_table = (
        ex.groupby("industries").agg(n_jobs=("job_id", "size"), kept_rate=("keep", "mean")).reset_index()
        .rename(columns={"industries": "industry"})
    )
    industry_table["mapped_categories"] = industry_table.industry.map(
        lambda k: "; ".join(f"{c}:{w}" for c, w in INDUSTRY_TO_CATEGORIES.get(k, []))
    )
    industry_table = industry_table.sort_values("n_jobs", ascending=False)
    industry_table["kept_rate"] = industry_table.kept_rate.round(3)

    signals = [s for s, on in (("title", True), ("function", True), ("industry", True), ("classifier", True), ("embedding", E is not None)) if on]
    agree = {}
    k_idx = kept.index.to_numpy()
    kc = kept.category.map(CAT_INDEX).to_numpy()
    for name, M in (("title", T), ("function", F), ("industry", I), ("classifier", C), ("embedding", E)):
        if M is None:
            continue
        sub = M[k_idx]
        has = sub.max(1) > 0
        agree[f"{name} (argmax == label, where signal present)"] = round(float((sub[has].argmax(1) == kc[has]).mean()), 3) if has.any() else None

    stats: dict[str, Any] = {
        "jobs_in": len(all_jobs),
        "jobs_kept": len(kept),
        "jobs_dropped": int((~all_jobs.keep).sum()),
        "jobs_capped_out": int(all_jobs.keep.sum() - len(kept)),
        "signals": signals,
        "drop_reasons": all_jobs.drop_reason.value_counts().to_dict(),
        "decision_paths": kept.decision_path.value_counts().to_dict(),
        "tiers": kept.alignment_tier.value_counts().to_dict(),
        "kept_per_category": kept.category.value_counts().to_dict(),
        "with_secondary_category": int(kept.secondary_category.notna().sum()),
        "jobs_all_zero_after_filter": len(zero_jobs),
        "qrels_rows": len(qrels),
        "signal_agreement": agree,
    }

    # --- outputs ----------------------------------------------------------------
    audit_cols = [c for c in all_jobs.columns if not c.startswith("sec_") and c not in ("description_clean", "text_clean", "text_lex")]
    save_df(all_jobs[audit_cols], cfg["paths"]["jobs_aligned_all"], log)
    save_df(kept, cfg["paths"]["jobs_aligned"], log)
    save_df(qrels, cfg["paths"]["category_qrels"], log)
    sample = validation_sample(all_jobs, int(acfg["validation_per_category"]), int(acfg["validation_borderline"]), seed)
    sample_path = reports / "alignment_validation_sample.csv"
    if sample_path.exists() and _is_annotated(sample_path):
        # never overwrite human annotations: write the fresh sample next to it instead
        sample_path = reports / "alignment_validation_sample_new.csv"
        log.warning("Annotated validation sample found - keeping it; new sample written to %s", sample_path.name)
    save_df(sample, sample_path, log)
    save_df(industry_table, reports / "industry_mapping_table.csv", log)
    save_json(stats, reports / "alignment_summary.json")
    write_report(all_jobs, kept, qrels, cvs, industry_table, stats, reports / "alignment_report.md")
    log.info("Kept %d / %d jobs (%s). Tiers: %s", len(kept), len(all_jobs),
             f"{len(kept) / max(len(all_jobs), 1):.1%}", stats["tiers"])
    log.info("Drop reasons: %s", stats["drop_reasons"])


if __name__ == "__main__":
    main()
