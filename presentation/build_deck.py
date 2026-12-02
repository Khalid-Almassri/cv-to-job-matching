"""Build the Skill Bridge presentation (presentation/Skill_Bridge_Presentation.pptx).

Usage:  python presentation/build_deck.py
All numbers are taken from the project's reports (reports/, models/, colab/ bundle stats).
"""

from __future__ import annotations

import copy
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.util import Emu, Inches, Pt

OUT = Path(__file__).resolve().parent / "Skill_Bridge_Presentation.pptx"

# ---------------------------------------------------------------- palette & type
INK, INK2 = "1B2A41", "2E4057"
TEAL, AMBER, RUST = "1F7A8C", "E8A33D", "C8553D"
SLATE, MIST, PALE, TINT, WHITE = "5E6B78", "8FA3B3", "B8C4CE", "EEF3F6", "FFFFFF"
HEAD, BODY = "Cambria", "Calibri"
METHOD = {"TF-IDF": PALE, "BM25": MIST, "Bi-encoder": TEAL, "Cross-enc. (off-shelf)": SLATE,
          "Cross-enc. (fine-tuned)": AMBER}
TOTAL = 19


def rgb(h: str) -> RGBColor:
    return RGBColor.from_string(h)


# ---------------------------------------------------------------- primitives
def text(slide, x, y, w, h, paras, size=14, color=INK, bold=False, font=BODY, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, margin=0.0, space_after=4, line_spacing=None, name=None):
    """paras: str | list of (str | dict(text|runs, bullet, size, color, bold, italic, level))."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.auto_size = None
    for side in ("left", "right", "top", "bottom"):
        setattr(tf, f"margin_{side}", Inches(margin))
    tf.vertical_anchor = anchor
    if isinstance(paras, str):
        paras = [paras]
    for i, p in enumerate(paras):
        p = {"text": p} if isinstance(p, str) else p
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = p.get("align", align)
        para.space_after = Pt(p.get("space_after", space_after))
        if line_spacing:
            para.line_spacing = line_spacing
        runs = p.get("runs") or [{"text": p["text"]}]
        for r in runs:
            r = {"text": r} if isinstance(r, str) else r
            run = para.add_run()
            run.text = r["text"]
            f = run.font
            f.name = r.get("font", p.get("font", font))
            f.size = Pt(r.get("size", p.get("size", size)))
            f.bold = r.get("bold", p.get("bold", bold))
            f.italic = r.get("italic", p.get("italic", False))
            f.color.rgb = rgb(r.get("color", p.get("color", color)))
        if p.get("bullet"):
            lvl = p.get("level", 0)
            pPr = para._p.get_or_add_pPr()
            pPr.set("marL", str(int(Inches(0.22 + 0.22 * lvl))))
            pPr.set("indent", str(int(-Inches(0.2))))
            bu_clr = etree.SubElement(pPr, qn("a:buClr"))
            etree.SubElement(bu_clr, qn("a:srgbClr")).set("val", p.get("bullet_color", TEAL))
            etree.SubElement(pPr, qn("a:buFont")).set("typeface", "Arial")
            etree.SubElement(pPr, qn("a:buChar")).set("char", "•")
    return tb


def box(slide, x, y, w, h, fill=TINT, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06, name=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        s.name = name
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    if line:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(1)
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    s.text_frame.text = ""
    return s


def badge(slide, x, y, d, label, fill=TEAL, color=WHITE, size=14):
    c = box(slide, x, y, d, d, fill=fill, shape=MSO_SHAPE.OVAL)
    tf = c.text_frame
    for side in ("left", "right", "top", "bottom"):
        setattr(tf, f"margin_{side}", 0)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = label
    r.font.size, r.font.bold, r.font.name = Pt(size), True, BODY
    r.font.color.rgb = rgb(color)
    return c


def arrow(slide, x1, y1, x2, y2, color=SLATE, width=1.75):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(width)
    ln = c.line._get_or_add_ln()
    tail = etree.SubElement(ln, qn("a:tailEnd"))
    tail.set("type", "triangle")
    tail.set("w", "med")
    tail.set("len", "med")
    return c


def stat(slide, x, y, w, value, label, vcolor=TEAL, vsize=36, lsize=12, lcolor=SLATE, lh=0.6):
    text(slide, x, y, w, 0.65, value, size=vsize, color=vcolor, bold=True, font=HEAD)
    text(slide, x, y + 0.68, w, lh, label, size=lsize, color=lcolor)


# ---------------------------------------------------------------- slide frames
def content_slide(prs, eyebrow, title, notes):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(WHITE)
    text(s, 0.6, 0.38, 10, 0.3, eyebrow.upper(), size=12, color=TEAL, bold=True, name="Eyebrow")
    text(s, 0.6, 0.68, 12.1, 0.8, title, size=30, color=INK, bold=True, font=HEAD, name="Title")
    n = len(prs.slides)
    text(s, 0.6, 7.02, 8, 0.3, "Skill Bridge · Semantic Resume-to-Job Matching", size=9, color=SLATE)
    text(s, 11.2, 7.02, 1.53, 0.3, f"{n} / {TOTAL}", size=9, color=SLATE, align=PP_ALIGN.RIGHT)
    s.notes_slide.notes_text_frame.text = notes
    return s


def dark_slide(prs, notes):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(INK)
    s.notes_slide.notes_text_frame.text = notes
    return s


# ---------------------------------------------------------------- charts
def style_axis_text(axis, size=11, color=SLATE):
    axis.tick_labels.font.size = Pt(size)
    axis.tick_labels.font.color.rgb = rgb(color)
    axis.tick_labels.font.name = BODY


def chart(slide, kind, x, y, w, h, categories, series, colors, fmt="0.000", title=None, legend=False,
          labels=True, label_pos=None, gap=60, overlap=None, vmax=None, vmin=None, show_val_axis=False,
          label_size=10, cat_size=11, reverse=False, label_color=INK):
    data = CategoryChartData()
    data.categories = categories
    for name, vals in series:
        data.add_series(name, vals, number_format=fmt)
    gf = slide.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), data)
    ch = gf.chart
    ch.font.name, ch.font.size = BODY, Pt(11)
    ch.font.color.rgb = rgb(SLATE)
    ch.has_title = bool(title)
    if title:
        ch.chart_title.text_frame.text = title
        tp = ch.chart_title.text_frame.paragraphs[0]
        tp.runs[0].font.size, tp.runs[0].font.bold = Pt(13), True
        tp.runs[0].font.color.rgb, tp.runs[0].font.name = rgb(INK), BODY
    ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.BOTTOM
        ch.legend.include_in_layout = False
        ch.legend.font.size, ch.legend.font.name = Pt(11), BODY
        ch.legend.font.color.rgb = rgb(SLATE)
    plot = ch.plots[0]
    if hasattr(plot, "gap_width"):
        plot.gap_width = gap
    if overlap is not None:
        plot.overlap = overlap
    for i, ser in enumerate(plot.series):
        fill = ser.format.fill
        if kind in (XL_CHART_TYPE.LINE_MARKERS, XL_CHART_TYPE.LINE):
            ser.format.line.color.rgb = rgb(colors[i])
            ser.format.line.width = Pt(2.5)
            ser.smooth = False
            ser.marker.format.fill.solid()
            ser.marker.format.fill.fore_color.rgb = rgb(colors[i])
            ser.marker.format.line.color.rgb = rgb(colors[i])
        else:
            fill.solid()
            fill.fore_color.rgb = rgb(colors[i])
    if labels:
        plot.has_data_labels = True
        dl = plot.data_labels
        dl.number_format, dl.number_format_is_linked = fmt, False
        dl.font.size, dl.font.name = Pt(label_size), BODY
        dl.font.color.rgb = rgb(label_color)
        if label_pos is not None:
            dl.position = label_pos
    try:
        va, ca = ch.value_axis, ch.category_axis
    except (ValueError, AttributeError):
        return ch
    va.has_major_gridlines = show_val_axis
    if show_val_axis:
        va.major_gridlines.format.line.color.rgb = rgb("DDE3E8")
        va.major_gridlines.format.line.width = Pt(0.75)
    va.visible = show_val_axis
    va.format.line.fill.background()
    style_axis_text(va, 10)
    if vmax is not None:
        va.maximum_scale = vmax
    if vmin is not None:
        va.minimum_scale = vmin
    ca.format.line.color.rgb = rgb("C9D2DA")
    ca.has_major_gridlines = False
    style_axis_text(ca, cat_size, INK)
    if reverse:
        ca.reverse_order = True
    return ch


def color_points(ch, colors):
    for i, pt_color in enumerate(colors):
        p = ch.plots[0].series[0].points[i]
        p.format.fill.solid()
        p.format.fill.fore_color.rgb = rgb(pt_color)


# ---------------------------------------------------------------- theme
def apply_theme(prs):
    """Write the palette and fonts into the theme so the deck restyles cleanly in PowerPoint."""
    part = prs.slide_master.part.part_related_by(RT.THEME)
    root = etree.fromstring(part.blob)
    ns = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main"}
    scheme = root.find(".//a:clrScheme", ns)
    scheme.set("name", "Skill Bridge")
    vals = {"dk1": INK, "lt1": WHITE, "dk2": INK2, "lt2": TINT, "accent1": TEAL, "accent2": AMBER,
            "accent3": SLATE, "accent4": MIST, "accent5": PALE, "accent6": RUST, "hlink": TEAL, "folHlink": SLATE}
    for tag, val in vals.items():
        el = scheme.find(f"a:{tag}", ns)
        for child in list(el):
            el.remove(child)
        etree.SubElement(el, qn("a:srgbClr")).set("val", val)
    fonts = root.find(".//a:fontScheme", ns)
    fonts.set("name", "Skill Bridge")
    fonts.find("a:majorFont/a:latin", ns).set("typeface", HEAD)
    fonts.find("a:minorFont/a:latin", ns).set("typeface", BODY)
    part._blob = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)


# =============================================================================
# Slides
# =============================================================================
def s01_title(prs):
    s = dark_slide(prs, (
        "Welcome. Our project is called Skill Bridge. The goal is to connect two worlds that describe the same work in "
        "different words: candidates' CVs and employers' job postings. We do three things. First, we categorise CVs. "
        "Second, we retrieve matching jobs for a CV and matching CVs for a job, in both directions, with a two-stage "
        "retrieval system that ends in a fine-tuned cross-encoder. Third, for every match we explain which skills "
        "are covered, which are transferable and which are missing, using the European ESCO skills taxonomy. "
        "The talk has four parts: the data pipeline, the architecture, the training process and the results."))
    text(s, 0.8, 1.2, 8, 0.35, "TEXT MINING · FINAL PROJECT", size=14, color=AMBER, bold=True)
    text(s, 0.8, 1.7, 8, 1.1, "Skill Bridge", size=60, color=WHITE, bold=True, font=HEAD)
    text(s, 0.8, 2.95, 7.4, 1.4, "Semantic resume-to-job matching and skill-gap mining via dual-domain category "
         "alignment and cross-encoder re-ranking", size=20, color=PALE, line_spacing=1.1)
    text(s, 0.8, 5.55, 7.6, 0.4, "Mohammed Ahmed G Elmejrab  ·  Hocine Ferhat  ·  Khalid Almassri",
         size=15, color=WHITE, bold=True)
    text(s, 0.8, 5.95, 7.6, 0.35, "LiveCareer CVs  ·  LinkedIn job postings  ·  ESCO skills taxonomy",
         size=13, color=MIST)
    # bridge motif: CV and JOB connected through skills
    badge(s, 8.85, 2.35, 1.7, "CV", fill=TEAL, size=26)
    badge(s, 11.15, 4.05, 1.7, "JOB", fill=AMBER, color=INK, size=24)
    for (cx, cy, d) in ((10.45, 3.75, 0.42), (10.05, 4.55, 0.3), (11.0, 3.05, 0.3)):
        badge(s, cx, cy, d, "", fill=INK2)
    arrow(s, 10.4, 3.55, 11.25, 4.25, color=PALE, width=2)
    text(s, 8.85, 5.95, 4.0, 0.35, "matched · transferable · missing skills", size=12, color=MIST,
         align=PP_ALIGN.RIGHT)


def s02_overview(prs):
    s = content_slide(prs, "Overview", "One system, two directions, explained by skills", (
        "The problem: a CV and a job posting rarely use the same words. A candidate writes 'managed accounts payable', "
        "the posting asks for an 'AP specialist'. Keyword search misses these, and plain similarity scores do not say "
        "why a match is good. We use only real data: 2,481 cleaned LiveCareer CVs in 24 categories and 66,235 LinkedIn "
        "postings that survived our relevance filter, plus 13,960 ESCO skill concepts. There are no ground-truth "
        "CV–job pairs in these datasets, and the brief forbids LLM-generated synthetic pairs, so we build proxy "
        "relevance labels by aligning the LinkedIn job taxonomy to the LiveCareer categories. Our best system reaches "
        "nDCG@10 of 0.630 when a job searches for CVs. The four parts of the talk follow the right-hand column."))
    text(s, 0.6, 1.75, 5.6, 0.4, "The problem", size=20, color=INK, bold=True, font=HEAD)
    text(s, 0.6, 2.2, 5.6, 1.6, [
        "CVs and postings describe the same work in different words, so keyword search misses good matches and "
        "similarity scores do not explain them.",
        "We match real CVs and real postings in both directions and explain each match through ESCO skills, "
        "without any synthetic training pairs."], size=15, color=INK2, space_after=8)
    for i, (v, l) in enumerate([("2,481", "real CVs, 24 categories"), ("66,235", "relevant LinkedIn postings"),
                                ("13,960", "ESCO skill concepts"), ("0.630", "best nDCG@10 (Job → CV)")]):
        cx, cy = 0.6 + (i % 2) * 2.85, 4.15 + (i // 2) * 1.35
        box(s, cx, cy, 2.65, 1.2, fill=TINT)
        stat(s, cx + 0.2, cy + 0.12, 2.3, v, l, vcolor=AMBER if i == 3 else TEAL, vsize=28, lsize=12, lh=0.35)
    rows = [("01", "Data pipeline", "Sources, cleaning, taxonomy alignment, what we removed and why"),
            ("02", "Architecture", "CV classifiers, two-stage retrieval, skill-gap engine"),
            ("03", "Training", "BERT for CV categories; cross-encoder fine-tuned on real proxy pairs"),
            ("04", "Results", "Classification, retrieval, significance, error analysis, skill gaps")]
    for i, (n, h, d) in enumerate(rows):
        y = 1.8 + i * 1.27
        box(s, 6.75, y, 5.98, 1.1, fill=TINT)
        badge(s, 6.98, y + 0.25, 0.6, n, fill=INK, size=14)
        text(s, 7.8, y + 0.15, 4.8, 0.4, h, size=18, color=INK, bold=True, font=HEAD)
        text(s, 7.8, y + 0.55, 4.8, 0.45, d, size=13, color=SLATE)


def s03_sources(prs):
    s = content_slide(prs, "01 · Data pipeline", "Three real data sources, each with one job", (
        "We chose three public sources. LiveCareer, from Kaggle, gives 2,484 real resumes, each labelled with one of "
        "24 occupational categories. Those categories become our label space: Stage 1 predicts them, and Stage 2 maps "
        "jobs onto them. LinkedIn job postings, also from Kaggle, give 123,849 real postings from 2023 and 2024 with "
        "useful metadata: title, description, LinkedIn job-function codes and company industries. This is our "
        "retrieval corpus, and the metadata gives us independent signals for the alignment. ESCO, the European skills "
        "taxonomy, version 1.2, gives 13,960 skill concepts with preferred and alternative labels; it is the shared "
        "vocabulary we use to normalise skills from both sides. Important constraint: none of these datasets contains "
        "CV–job pairs, and we were not allowed to generate synthetic pairs with an LLM. So relevance comes from "
        "aligning the two category systems, which the next slides explain."))
    cards = [
        ("LiveCareer resumes", "Kaggle · snehaanbhawal", "2,484", "CVs in 24 categories",
         ["Résumé text (HTML) and its category label", "Category list = our label space"],
         "Real CVs with expert labels: they define the targets for Stage 1 and the categories jobs are mapped to."),
        ("LinkedIn job postings", "Kaggle · arshkon · 2023–24", "123,849", "job postings",
         ["Title, description, job-function codes, company industries", "Becomes the retrieval corpus"],
         "Large, recent and real, with structured metadata we can use as independent alignment signals."),
        ("ESCO taxonomy v1.2", "European Commission", "13,960", "skill and knowledge concepts",
         ["Preferred + alternative labels, skill type, transversal flag", "Target vocabulary for skill extraction"],
         "A standard vocabulary lets us compare skills written differently on the CV and the posting."),
    ]
    for i, (name, src, num, unit, used, why) in enumerate(cards):
        x = 0.6 + i * 4.15
        box(s, x, 1.75, 3.85, 4.15, fill=TINT)
        text(s, x + 0.25, 1.92, 3.4, 0.4, name, size=18, color=INK, bold=True, font=HEAD)
        text(s, x + 0.25, 2.3, 3.4, 0.3, src, size=11, color=SLATE)
        text(s, x + 0.25, 2.65, 3.4, 0.7, num, size=38, color=[TEAL, AMBER, RUST][i], bold=True, font=HEAD)
        text(s, x + 0.25, 3.35, 3.4, 0.3, unit, size=13, color=INK2, bold=True)
        text(s, x + 0.25, 3.8, 3.4, 1.0, [{"text": u, "bullet": True} for u in used], size=13, color=INK2)
        text(s, x + 0.25, 4.85, 3.4, 1.0, why, size=12, color=SLATE, line_spacing=1.0)
    box(s, 0.6, 6.12, 12.13, 0.7, fill=INK)
    text(s, 0.85, 6.12, 11.7, 0.7, [{"runs": [
        {"text": "No synthetic pairs.  ", "bold": True, "color": AMBER},
        {"text": "None of the datasets links CVs to jobs. Relevance comes from aligning the two category systems "
                 "(slides 6–8), never from LLM-generated CV–job pairs.", "color": WHITE}]}],
         size=14, anchor=MSO_ANCHOR.MIDDLE)


def s04_cvs(prs):
    s = content_slide(prs, "01 · Data pipeline", "Cleaning the CVs and closing a label leak", (
        "CV cleaning has six steps. We parse the HTML version of each resume, falling back to plain text once. We "
        "remove URLs, e-mail addresses and phone numbers, and normalise technical tokens such as C++ to 'cplusplus' so "
        "the tokenizer does not destroy them. The most important decision is step three. Every LiveCareer resume "
        "starts with a header title, and in 63 percent of CVs that title literally contains the category name, for "
        "example 'ACCOUNTANT' or 'HR MANAGER'. If we keep it, a classifier simply reads the label and the scores are "
        "meaningless, so we move the header into a separate field and remove it from the text all models see. We "
        "drop CVs shorter than 300 characters (one CV) and exact duplicates (two CVs), leaving 2,481. We estimate a "
        "seniority level from titles and years of experience, which we use later in the error analysis. Finally we "
        "make a stratified 70/15/15 split with seed 42. Note the imbalance: BPO has only 22 CVs and AUTOMOBILE 36, "
        "while most categories have 100 to 120."))
    steps = [("Parse", "HTML résumé text to clean text (1 fallback to plain text)"),
             ("Scrub", "Remove URLs, e-mails, phones; keep C++, C#, .NET as tokens"),
             ("De-leak", "Strip the header title into its own field, out of the model input"),
             ("Filter", "Drop CVs under 300 characters (1) and exact duplicates (2)"),
             ("Enrich", "Heuristic seniority level from titles and years of experience"),
             ("Split", "Stratified 70 / 15 / 15 train / val / test, seed 42")]
    for i, (h, d) in enumerate(steps):
        y = 1.8 + i * 0.84
        badge(s, 0.6, y + 0.05, 0.55, str(i + 1), fill=AMBER if h == "De-leak" else TEAL, size=14,
              color=INK if h == "De-leak" else WHITE)
        text(s, 1.35, y, 1.2, 0.6, h, size=16, color=INK, bold=True, anchor=MSO_ANCHOR.MIDDLE)
        text(s, 2.5, y, 4.4, 0.65, d, size=14, color=INK2, anchor=MSO_ANCHOR.MIDDLE)
    box(s, 7.3, 1.8, 5.43, 2.45, fill=INK)
    text(s, 7.6, 1.95, 2.2, 0.9, "63%", size=48, color=AMBER, bold=True, font=HEAD)
    text(s, 9.55, 2.05, 3.0, 0.8, "of CV header titles contain the category name", size=14, color=WHITE, bold=True)
    text(s, 7.6, 2.95, 4.9, 1.2, "e.g. “ACCOUNTANT”, “HR MANAGER”. Left in the text, a classifier just reads the "
         "label. Removing it makes every Stage 1 score reflect the CV body only.", size=13, color=PALE)
    text(s, 7.3, 4.45, 5.4, 0.35, "2,484 → 2,481 CVs  ·  median 711 tokens", size=14, color=INK, bold=True)
    # split bar
    total, x0, wbar = 2481, 7.3, 5.43
    xs = x0
    for lab, n, col in (("train 1,736", 1736, TEAL), ("val 372", 372, MIST), ("test 373", 373, AMBER)):
        w = wbar * n / total
        box(s, xs, 4.95, w - 0.04, 0.55, fill=col, shape=MSO_SHAPE.RECTANGLE)
        text(s, xs, 4.95, w - 0.04, 0.55, lab, size=12, color=WHITE if col == TEAL else INK, bold=True,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        xs += w
    text(s, 7.3, 5.7, 5.43, 1.1, [
        {"runs": [{"text": "Imbalance: ", "bold": True}, {"text": "BPO has 22 CVs, AUTOMOBILE 36, AGRICULTURE 63; "
                  "most categories have 100–120. We use class-weighted loss and macro-F1 because of this."}]}],
        size=13, color=INK2)


def s05_jobs(prs):
    s = content_slide(prs, "01 · Data pipeline", "Cleaning 123,849 LinkedIn postings down to 103,190", (
        "The LinkedIn dump starts with 123,849 postings. By far the largest removal is duplicates, 18,916 postings: "
        "the same ad re-posted by the same company. We detect them on the normalised title, the company and a hash of "
        "the description. Keeping them would let the same job appear several times in a top-10 and inflate the "
        "metrics. Next, 1,570 postings were shorter than 300 characters, longer than 20,000, or had an empty title; "
        "stubs carry no signal and huge ones are usually several pages pasted together. 166 non-English postings "
        "were removed with a cheap ASCII and stop-word check, because all our models are English. Seven had no text "
        "at all. We also split each description into sections such as intro, responsibilities and qualifications, "
        "and attach the industry from the job, or from the company when the job has none. One deliberate choice: we "
        "did not expand acronyms during cleaning, so that Stage 4 can still measure vocabulary mismatch."))
    cats = ["Raw postings", "Duplicates", "Length / empty title", "Non-English", "Missing text", "Clean postings"]
    vals = [123849, 18916, 1570, 166, 7, 103190]
    ch = chart(s, XL_CHART_TYPE.BAR_CLUSTERED, 0.45, 1.7, 6.6, 4.9, cats, [("Postings", vals)], [TEAL],
               fmt="#,##0", gap=45, reverse=True, cat_size=12, label_size=12,
               label_pos=XL_LABEL_POSITION.OUTSIDE_END, vmax=150000)
    color_points(ch, [INK, RUST, RUST, RUST, RUST, TEAL])
    text(s, 0.6, 6.55, 6.3, 0.35, "Red bars are removals. Counts from reports/jobs_summary.json.", size=11,
         color=SLATE)
    rules = [("Duplicates", "Same normalised title, company and description hash. Re-posted ads would fill a "
              "top-10 with copies and inflate the scores."),
             ("Length 300–20,000 chars", "Stubs carry no signal; very long ones are pasted multi-page text."),
             ("English only", "A cheap ASCII + stop-word check; every model we use is English."),
             ("Sections & metadata", "Intro found in 86% of postings, responsibilities 57%, qualifications 56%. "
              "Industry taken from the job, or the company if missing."),
             ("Acronyms left as written", "We do not expand them here, so Stage 4 can measure the vocabulary gap.")]
    for i, (h, d) in enumerate(rules):
        y = 1.8 + i * 0.98
        text(s, 7.45, y, 5.3, 0.95, [{"text": h, "bold": True, "color": INK, "size": 15, "space_after": 2},
                                    {"text": d, "color": INK2, "size": 13}])


def s06_alignment(prs):
    s = content_slide(prs, "01 · Data pipeline", "Stage 2: mapping LinkedIn jobs onto CV categories", (
        "This is the core of our data pipeline. LinkedIn postings have no LiveCareer category, so we have to infer "
        "one. We use five independent signals. Each signal produces a score for every one of the 24 categories. "
        "Title rules are hand-written regular expressions per category, for example 'accountant', 'bookkeeper', "
        "'auditor' for ACCOUNTANT; they are the most precise, so they get weight 0.40. LinkedIn job-function codes "
        "and company industries are mapped to categories with weights, but industry is noisy because it describes "
        "the company, not the job; a truck driver at a hospital is not HEALTHCARE. The classifier signal is TF-IDF "
        "plus logistic regression trained on the CV training split and applied to job text, so it transfers "
        "knowledge across the two domains. The embedding signal compares each job with the centroid of each CV "
        "category using MiniLM sentence embeddings. The scores are fused with these weights, and the decision rules "
        "on the right decide whether a job is kept, whether it is strong or weak, and whether it has a secondary "
        "category. The grey bars show how often each signal on its own agrees with the final label: titles agree "
        "95 percent of the time, which supports giving them the largest weight."))
    ch = chart(s, XL_CHART_TYPE.BAR_CLUSTERED, 0.45, 1.65, 6.5, 3.25,
               ["Title rules", "Job function", "Industry", "Classifier", "Embedding"],
               [("Fusion weight", [0.40, 0.15, 0.15, 0.15, 0.15]),
                ("Agreement with final label", [0.949, 0.635, 0.546, 0.592, 0.664])],
               [AMBER, PALE], fmt="0.00", legend=True, gap=50, overlap=-10, reverse=True, vmax=1.15,
               label_pos=XL_LABEL_POSITION.OUTSIDE_END)
    sig = [("Title rules", "regex patterns per category, e.g. accountant | bookkeep | auditor"),
           ("Job function / Industry", "LinkedIn codes mapped to categories; industry is company-level, noisy"),
           ("Classifier", "TF-IDF + LogReg trained on CV train split, applied to job text"),
           ("Embedding", "cosine to each CV-category centroid (MiniLM), softmax T = 0.05")]
    text(s, 0.6, 5.0, 6.3, 1.9, [{"runs": [{"text": h + ": ", "bold": True, "color": INK},
                                            {"text": d, "color": INK2}], "space_after": 5} for h, d in sig], size=12)
    box(s, 7.3, 1.75, 5.43, 5.1, fill=TINT)
    text(s, 7.55, 1.9, 5.0, 0.4, "Decision rules", size=18, color=INK, bold=True, font=HEAD)
    rules = [("Fuse", "Weighted sum of the signals present, re-normalised; top category = label"),
             ("Keep", "Fused confidence ≥ 0.30"),
             ("Strong", "Confidence ≥ 0.55 and a title-rule hit → strong, otherwise weak"),
             ("Guard", "Industry/function-only evidence must also put the category in the semantic top-3"),
             ("Semantic-only", "Classifier and embedding must agree with p ≥ 0.60"),
             ("Secondary", "Second category with score ≥ 0.25 is kept for partial credit")]
    for i, (h, d) in enumerate(rules):
        y = 2.45 + i * 0.72
        badge(s, 7.55, y + 0.04, 0.42, str(i + 1), fill=TEAL, size=12)
        text(s, 8.15, y, 4.45, 0.7, [{"runs": [{"text": h + "  ", "bold": True, "color": INK},
                                              {"text": d, "color": INK2}]}], size=13)


def s07_removed(prs):
    s = content_slide(prs, "01 · Data pipeline", "What we removed, and why: 36,955 unrelated postings", (
        "The brief says: if a job posting is not related to any CV category, meaning it would score zero against "
        "every CV, remove it. After alignment we keep 66,235 of the 103,190 clean postings, 64 percent, and drop "
        "36,955. The chart shows why. The largest group, 27,522, are postings where only the industry or job function "
        "pointed to a category but the text itself did not support it: the classifier and the embedding did not put "
        "that category in their top three. A typical case is a non-clinical job at a hospital. 4,105 had a title "
        "match but a fused confidence under 0.30. 3,641 have titles from occupations that LiveCareer simply does not "
        "cover, such as drivers, warehouse workers and security guards. 1,687 had no strong evidence at all. The "
        "most frequent dropped industries confirm this: staffing agencies, non-profits, government and logistics. "
        "Of the kept jobs, 62,486 were decided by title rules, 3,748 by function or industry backed by semantics, "
        "and only one by semantics alone. The pipeline asserts the requirement at the end: zero kept jobs have "
        "relevance zero for every category."))
    for i, (v, l, c) in enumerate([("103,190", "clean postings", INK), ("66,235", "kept (64.2%)", TEAL),
                                   ("36,955", "removed as unrelated", RUST)]):
        stat(s, 0.6 + i * 2.25, 1.7, 2.2, v, l, vcolor=c, vsize=30, lsize=12, lh=0.35)
    ch = chart(s, XL_CHART_TYPE.BAR_CLUSTERED, 0.45, 2.75, 6.6, 2.9,
               ["Function/industry hit,\nnot supported by text", "Title hit, confidence < 0.30",
                "Out-of-scope title", "Unrelated, low evidence"],
               [("Dropped", [27522, 4105, 3641, 1687])], [RUST], fmt="#,##0", gap=45, reverse=True,
               label_pos=XL_LABEL_POSITION.OUTSIDE_END, vmax=33000, cat_size=12, label_size=12)
    text(s, 0.6, 5.75, 6.4, 1.15, [
        {"runs": [{"text": "Out-of-scope titles: ", "bold": True, "color": INK},
                  {"text": "driver, warehouse, forklift, security guard, janitor, courier… no LiveCareer category "
                           "covers them."}]},
        {"runs": [{"text": "Top dropped industries: ", "bold": True, "color": INK},
                  {"text": "Staffing & Recruiting (7,055), Non-profit (1,853), Government (1,447), Logistics (1,275)."}]}],
        size=12, color=INK2)
    box(s, 7.3, 1.75, 5.43, 2.55, fill=TINT)
    text(s, 7.55, 1.9, 5.0, 0.4, "How kept jobs were decided", size=17, color=INK, bold=True, font=HEAD)
    for i, (lab, n, frac) in enumerate([("Title rule", "62,486", 62486), ("Function/industry + semantics", "3,748",
                                                                        3748), ("Semantics only", "1", 1)]):
        y = 2.45 + i * 0.6
        text(s, 7.55, y, 2.9, 0.45, lab, size=13, color=INK2, anchor=MSO_ANCHOR.MIDDLE)
        w = max(0.05, 1.7 * frac / 62486)
        box(s, 10.4, y + 0.1, w, 0.27, fill=TEAL, shape=MSO_SHAPE.RECTANGLE)
        text(s, 10.45 + w, y, 1.0, 0.45, n, size=13, color=INK, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    box(s, 7.3, 4.5, 5.43, 2.35, fill=INK)
    text(s, 7.55, 4.62, 5.0, 0.35, "REQUIREMENT CHECK", size=12, color=AMBER, bold=True)
    text(s, 7.55, 4.95, 5.0, 0.8, "“If a posting scores 0 on all CVs, remove it.”", size=15, color=WHITE, bold=True)
    text(s, 7.55, 5.65, 5.0, 1.1, "After filtering, 0 kept jobs have rel = 0 for every category. The pipeline "
         "asserts this; dropped jobs stay in an audit file only.", size=13, color=PALE)


def s08_labels(prs):
    s = content_slide(prs, "01 · Data pipeline", "Proxy relevance labels instead of synthetic pairs", (
        "With every kept job mapped to a category, we can grade any CV–job pair. Grade 2 means the job's category is "
        "the CV's category and the alignment was strong. Grade 1 is partial credit: the same category with weak "
        "alignment, an adjacent category such as ACCOUNTANT and FINANCE, or the job's secondary category. "
        "Everything else is grade 0. That gives 43,738 grade-2 and 185,103 grade-1 category-level judgements. These "
        "labels are the ground truth for training the cross-encoder and for every retrieval metric, so they are a "
        "proxy: they say a job is in the right field, not that it is the right seniority or specialisation. We "
        "come back to that in the error analysis. The chart shows how unbalanced the corpus is. HEALTHCARE has "
        "15,662 jobs and IT 12,214, while APPAREL has 99 and AGRICULTURE 119. To measure label quality we built a "
        "300-row validation sample stratified by category, plus borderline cases, for manual annotation."))
    grades = [("2", "Exact", "Same category, strong alignment", "43,738", TEAL, WHITE),
              ("1", "Partial", "Same category with weak alignment, an adjacent category (e.g. ACCOUNTANT ↔ FINANCE "
               "↔ BANKING), or the job's secondary category", "185,103", AMBER, INK),
              ("0", "Not relevant", "Any other category", "—", PALE, INK)]
    y = 1.8
    for g, name, d, n, col, tc in grades:
        h = 1.55 if g == "1" else 1.05
        box(s, 0.6, y, 6.1, h, fill=TINT)
        badge(s, 0.82, y + 0.2, 0.65, g, fill=col, color=tc, size=20)
        text(s, 1.7, y + 0.13, 3.3, 0.35, f"rel = {g} · {name}", size=16, color=INK, bold=True)
        text(s, 1.7, y + 0.47, 3.4, h - 0.5, d, size=12, color=INK2)
        text(s, 5.05, y + 0.13, 1.5, 0.5, n, size=20, color=col if g != "0" else SLATE, bold=True, font=HEAD,
             align=PP_ALIGN.RIGHT)
        if n != "—":
            text(s, 5.05, y + 0.55, 1.5, 0.3, "job–category pairs", size=10, color=SLATE, align=PP_ALIGN.RIGHT)
        y += h + 0.2
    text(s, 0.6, 6.05, 6.1, 0.85, [
        {"runs": [{"text": "Label quality: ", "bold": True, "color": INK},
                  {"text": "a 300-row stratified sample is prepared for manual annotation to measure alignment "
                           "precision."}]}], size=12, color=INK2)
    cats = ["HEALTHCARE", "INFORMATION-TECHNOLOGY", "SALES", "ENGINEERING", "ACCOUNTANT", "CONSTRUCTION",
            "FINANCE", "DIGITAL-MEDIA", "HR", "ADVOCATE", "TEACHER", "BPO", "CONSULTANT", "DESIGNER", "CHEF",
            "BANKING", "BUSINESS-DEVELOPMENT", "AUTOMOBILE", "PUBLIC-RELATIONS", "FITNESS", "AVIATION", "ARTS",
            "AGRICULTURE", "APPAREL"]
    vals = [15662, 12214, 7787, 7458, 3483, 2208, 2187, 2072, 1792, 1785, 1294, 1283, 1213, 1169, 962, 898, 819,
            621, 488, 255, 227, 140, 119, 99]
    chart(s, XL_CHART_TYPE.BAR_CLUSTERED, 6.95, 1.6, 5.9, 5.35, cats, [("Jobs", vals)], [TEAL], fmt="#,##0",
          gap=35, reverse=True, title="Kept jobs per category", cat_size=9, label_size=9,
          label_pos=XL_LABEL_POSITION.OUTSIDE_END, vmax=19000)


def s09_architecture(prs):
    s = content_slide(prs, "02 · Architecture", "The end-to-end architecture", (
        "Here is the whole system on one slide. On the left are the three sources. The cleaning step produces clean "
        "CVs and clean postings. Two stages build on that. Stage 1 classifies CVs into the 24 categories; besides "
        "being a task of its own, its TF-IDF classifier is reused as one of the alignment signals. Stage 2 aligns jobs "
        "to categories and writes the proxy relevance labels, the qrels. Stage 3 is the matching engine: a "
        "first-stage retriever returns the top 100 candidates, a cross-encoder re-ranks the top 50, and the skill-gap "
        "engine explains the final matches with ESCO skills. Stage 4 evaluates everything with standard IR metrics, "
        "bootstrap confidence intervals and significance tests, and then labels every error automatically. On the "
        "engineering side, every script is a small Python module with its own command-line entry point; all paths, "
        "thresholds and weights are in one config.yaml; the seed is 42 everywhere; and one command, python -m "
        "src.pipeline, runs all 17 steps in order. The two GPU steps ran on Google Colab."))
    cols = [("Sources", INK, ["LiveCareer CVs (2,484)", "LinkedIn postings (123,849)", "ESCO skills (13,960)",
                              "No CV–job pairs: labels must be built"]),
            ("Cleaning", INK2, ["HTML parsing, scrubbing", "De-leaked CV text", "Dedup, length, language",
                                "Splits 70/15/15"]),
            ("Stage 1 & 2", TEAL, ["S1: CV categorisation (TF-IDF, SBERT, BERT)", "S2: 5-signal job alignment",
                                   "Proxy qrels (rel 0/1/2)", "66,235 jobs kept"]),
            ("Stage 3", AMBER, ["First stage: TF-IDF, BM25, bi-encoder → top-100",
                                "Cross-encoder re-ranks top-50", "Skill gap vs ESCO"]),
            ("Stage 4", RUST, ["nDCG, P@k, MRR + 95% CI", "Paired randomisation tests", "Automated error analysis",
                                "Per-category breakdown"])]
    w, gap = 2.21, 0.27
    for i, (h, col, items) in enumerate(cols):
        x = 0.6 + i * (w + gap)
        box(s, x, 1.8, w, 3.55, fill=TINT)
        hdr = box(s, x, 1.8, w, 0.62, fill=col)
        text(s, x, 1.8, w, 0.62, h, size=16, color=INK if col == AMBER else WHITE, bold=True,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        text(s, x + 0.15, 2.6, w - 0.3, 2.7, [{"text": t, "bullet": True, "space_after": 8} for t in items],
             size=14, color=INK2)
        if i < len(cols) - 1:
            arrow(s, x + w + 0.03, 3.65, x + w + gap - 0.03, 3.65, color=SLATE, width=2)
    box(s, 0.6, 5.6, 12.13, 1.25, fill=INK)
    eng = [("config.yaml", "all paths, thresholds, weights"), ("seed 42", "every split and model"),
           ("src.pipeline", "17 steps, one command"), ("Colab GPU", "BERT + cross-encoder training")]
    for i, (h, d) in enumerate(eng):
        x = 0.85 + i * 3.0
        text(s, x, 5.6, 2.85, 1.25, [{"text": h, "bold": True, "color": AMBER, "size": 15, "space_after": 2},
                                      {"text": d, "color": PALE, "size": 13}], anchor=MSO_ANCHOR.MIDDLE)


def s10_stage1(prs):
    s = content_slide(prs, "02 · Architecture", "Stage 1: three families of CV classifiers", (
        "Stage 1 asks: given a CV, which of the 24 categories is it? We compare three families, from cheapest to most "
        "expensive. First, sparse lexical models: TF-IDF on word unigrams and bigrams plus character 3-to-5-grams, "
        "fed to logistic regression or a linear SVM, with the regularisation C tuned on the validation set. They are "
        "fast and strong when categories have distinctive vocabulary. Second, sentence embeddings: MiniLM-L6 from "
        "Sentence-Transformers. Because CVs are long, a median of 711 tokens, we split each CV into 200-word windows "
        "with stride 150, embed each, and average them, then train logistic regression or a small MLP. Third, a "
        "fine-tuned BERT-base. BERT only reads 512 tokens, so we tested two ways of handling long CVs: head plus tail, "
        "keeping the first 128 and last 382 tokens, as recommended by Sun et al. 2019; and a sliding window of 512 "
        "tokens with stride 256, where the logits of all windows are averaged per CV. For all models the header title "
        "is removed, the model is chosen on validation macro-F1, and the test set is scored once."))
    fams = [("Sparse lexical", TEAL, "TF-IDF → LogReg / Linear SVM",
             ["Word 1–2-grams + char 3–5-grams", "Up to 200k + 300k features", "C tuned on validation",
              "Linear, interpretable n-gram weights"],
             "Fast; strong when categories have distinctive words"),
            ("Sentence embeddings", AMBER, "MiniLM-L6 → LogReg / MLP",
             ["200-word chunks, stride 150", "Chunk vectors mean-pooled per CV", "MLP: one 256-unit layer",
              "Encoder frozen, only the head trains"],
             "Captures meaning without fine-tuning"),
            ("Fine-tuned transformer", RUST, "bert-base-uncased, 512 tokens",
             ["Head + tail: first 128 + last 382 tokens", "Sliding window: stride 256, logits averaged",
              "Class-weighted loss for rare classes", "All 110M weights fine-tuned"],
             "Reads the whole CV in context")]
    for i, (h, col, model, items, why) in enumerate(fams):
        x = 0.6 + i * 4.15
        box(s, x, 1.8, 3.85, 4.0, fill=TINT)
        badge(s, x + 0.25, 2.0, 0.55, str(i + 1), fill=col, color=INK if col == AMBER else WHITE, size=15)
        text(s, x + 0.95, 2.0, 2.8, 0.55, h, size=18, color=INK, bold=True, font=HEAD, anchor=MSO_ANCHOR.MIDDLE)
        text(s, x + 0.25, 2.75, 3.4, 0.35, model, size=14, color=col if col != AMBER else "B7791F", bold=True)
        text(s, x + 0.25, 3.25, 3.4, 1.8, [{"text": t, "bullet": True, "space_after": 6} for t in items], size=14,
             color=INK2)
        box(s, x + 0.25, 5.0, 3.35, 0.6, fill=WHITE)
        text(s, x + 0.4, 5.0, 3.1, 0.6, why, size=12, color=INK2, anchor=MSO_ANCHOR.MIDDLE)
    box(s, 0.6, 6.05, 12.13, 0.8, fill=INK)
    text(s, 0.85, 6.05, 11.7, 0.8, "Shared protocol: header title removed · selection on validation macro-F1 · "
         "test split (373 CVs) scored once", size=14, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)


def s11_retrieval(prs):
    s = content_slide(prs, "02 · Architecture", "Stage 3: two-stage retrieval in both directions", (
        "Retrieval works the same way in both directions. A query, either a CV or a job, goes to a first-stage "
        "retriever that scores the whole corpus cheaply. We compare three: TF-IDF with cosine similarity, BM25 with "
        "k1 1.5 and b 0.75, and a dense bi-encoder, MiniLM-L6, where CVs and jobs are embedded separately and "
        "searched with a FAISS inner-product index. Each keeps the top 100. The bi-encoder's top 50 then go to a "
        "cross-encoder, which reads the query and the candidate together in one transformer pass and outputs a "
        "relevance score. This is much more accurate but too slow for the whole corpus, hence the two stages. We "
        "use the MS-MARCO MiniLM cross-encoder in two versions: off-the-shelf, and fine-tuned on our proxy pairs. "
        "Each side is shortened to a 1,000-character profile so both fit in 512 tokens. In the CV-to-job direction "
        "the 373 test CVs search 66,235 jobs. In the job-to-CV direction 1,008 job queries, 42 per category, search "
        "the 745 validation and test CVs. Training CVs never appear in evaluation, because they are used to "
        "fine-tune the cross-encoder."))
    badge(s, 0.6, 2.47, 1.5, "Query", fill=INK, size=16)
    text(s, 0.45, 4.07, 1.8, 0.6, "a CV or a job", size=12, color=SLATE, align=PP_ALIGN.CENTER)
    first = [("TF-IDF", "word 1–2-grams, cosine"), ("BM25", "k1 = 1.5, b = 0.75"),
             ("Bi-encoder", "MiniLM-L6 + FAISS")]
    for i, (h, d) in enumerate(first):
        y = 1.8 + i * 1.0
        box(s, 2.75, y, 2.9, 0.85, fill=TINT)
        text(s, 2.95, y + 0.08, 2.6, 0.75, [{"text": h, "bold": True, "color": INK, "size": 15, "space_after": 1},
                                           {"text": d, "color": SLATE, "size": 12}])
        arrow(s, 2.12, 3.22, 2.72, y + 0.42, color=MIST, width=1.5)
    text(s, 2.75, 4.78, 2.9, 0.35, "First stage · top-100", size=13, color=TEAL, bold=True, align=PP_ALIGN.CENTER)
    arrow(s, 5.7, 3.22, 6.55, 3.22, color=SLATE, width=2)
    text(s, 5.6, 2.75, 1.05, 0.4, "top-50", size=11, color=SLATE, align=PP_ALIGN.CENTER)
    box(s, 6.6, 1.8, 3.2, 2.85, fill=AMBER)
    text(s, 6.8, 1.92, 2.85, 2.7, [
        {"text": "Cross-encoder", "bold": True, "size": 18, "font": HEAD, "space_after": 4},
        {"text": "MS-MARCO MiniLM-L6 reads query and candidate together, [CLS] → score", "size": 13,
         "space_after": 8},
        {"text": "Off-the-shelf", "bullet": True, "size": 13, "bullet_color": INK},
        {"text": "Fine-tuned on proxy pairs", "bullet": True, "size": 13, "bold": True, "bullet_color": INK,
         "space_after": 8},
        {"text": "Too slow for the whole corpus, so it re-ranks only the top‑50", "size": 12, "italic": True}],
        color=INK)
    text(s, 6.6, 4.78, 3.2, 0.35, "Re-ranking", size=13, color="B7791F", bold=True, align=PP_ALIGN.CENTER)
    arrow(s, 9.85, 3.22, 10.6, 3.22, color=SLATE, width=2)
    box(s, 10.65, 2.27, 2.08, 1.9, fill=INK)
    text(s, 10.8, 2.27, 1.8, 1.9, [{"text": "Ranked list", "bold": True, "size": 15, "color": WHITE},
                                   {"text": "→ skill gap", "size": 13, "color": AMBER}],
         anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.CENTER)
    dirs = [("CV → Job", "373 test CVs search 66,235 aligned jobs"),
            ("Job → CV", "1,008 job queries (42 per category) search 745 val + test CVs"),
            ("No leakage", "Train CVs are reserved for cross-encoder training, never evaluated")]
    for i, (h, d) in enumerate(dirs):
        x = 0.6 + i * 4.15
        box(s, x, 5.4, 3.85, 1.3, fill=TINT)
        text(s, x + 0.25, 5.53, 3.4, 1.1, [{"text": h, "bold": True, "color": TEAL, "size": 15, "space_after": 3},
                                          {"text": d, "color": INK2, "size": 13}])


def s12_skillgap(prs):
    s = content_slide(prs, "02 · Architecture", "Stage 3: the skill-gap engine", (
        "A ranked list says that a job matches; the skill-gap engine says why, and what is missing. Extraction is "
        "hybrid, because no single method is good enough. Exact matching uses FlashText over all ESCO labels and "
        "aliases, with a blocklist of ambiguous words like 'lead' or 'design' and a rule that drops aliases found "
        "in more than 20 percent of documents. Fuzzy matching, token-sort ratio at least 90, catches small spelling "
        "differences in skill lists. Two JobBERT models trained for skill and knowledge extraction find free-text "
        "spans such as 'managed vendor relationships', and we link each span to its nearest ESCO concept when the "
        "cosine similarity is at least 0.70. For every CV–job pair, each skill the job asks for is then classified: "
        "matched if the CV has it, transferable if the CV has a similar skill with cosine at least 0.65, and missing "
        "otherwise. Coverage gives full credit to matched skills, half credit to transferable ones, and half weight "
        "to generic transversal skills such as communication. We run it on the top five jobs of each of the 373 test "
        "CVs, 1,865 pairs."))
    ext = [("Exact", "FlashText over ESCO labels + aliases; blocklist; drop aliases in > 20% of docs"),
           ("Fuzzy", "Token-sort ratio ≥ 90 on skill-list items"),
           ("Neural NER", "JobBERT skill + knowledge taggers; spans linked to ESCO if cosine ≥ 0.70")]
    text(s, 0.6, 1.72, 4.0, 0.35, "1 · Extract from CV and job", size=15, color=TEAL, bold=True)
    for i, (h, d) in enumerate(ext):
        y = 2.15 + i * 1.12
        box(s, 0.6, y, 4.0, 0.98, fill=TINT)
        text(s, 0.8, y + 0.08, 3.65, 0.85, [{"text": h, "bold": True, "color": INK, "size": 14, "space_after": 1},
                                           {"text": d, "color": INK2, "size": 12}])
        arrow(s, 4.65, y + 0.49, 5.25, 3.68, color=MIST, width=1.5)
    box(s, 5.3, 3.05, 2.1, 1.25, fill=INK)
    text(s, 5.3, 3.05, 2.1, 1.25, [{"text": "ESCO concepts", "bold": True, "size": 15, "color": WHITE},
                                   {"text": "one shared vocabulary", "size": 12, "color": PALE}],
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    arrow(s, 7.45, 3.68, 8.0, 3.68, color=SLATE, width=2)
    text(s, 8.05, 1.72, 4.7, 0.35, "2 · Compare each job skill with the CV", size=15, color=TEAL, bold=True)
    buckets = [("Matched", "the CV has the same ESCO skill", "credit 1", TEAL, WHITE),
               ("Transferable", "a CV skill within cosine ≥ 0.65", "credit 0.5", AMBER, INK),
               ("Missing", "nothing similar on the CV", "credit 0", RUST, WHITE)]
    for i, (h, d, c, col, tc) in enumerate(buckets):
        y = 2.15 + i * 1.12
        box(s, 8.05, y, 4.68, 0.98, fill=col)
        text(s, 8.25, y + 0.08, 3.1, 0.85, [{"text": h, "bold": True, "size": 15, "space_after": 1},
                                           {"text": d, "size": 12}], color=tc)
        text(s, 11.3, y, 1.3, 0.98, c, size=13, bold=True, color=tc, align=PP_ALIGN.RIGHT,
             anchor=MSO_ANCHOR.MIDDLE)
    box(s, 0.6, 5.65, 12.13, 1.2, fill=TINT)
    text(s, 0.85, 5.72, 7.5, 1.05, [
        {"text": "Coverage = (matched + 0.5 × transferable) / required", "bold": True, "color": INK, "size": 16,
         "font": HEAD, "space_after": 3},
        {"text": "Transversal skills (e.g. communication) count with weight 0.5. Applied to the top-5 jobs of each "
                 "test CV.", "color": INK2, "size": 13}])
    stat(s, 9.3, 5.7, 3.3, "1,865", "CV–job pairs analysed", vcolor=TEAL, vsize=30, lsize=12, lh=0.3)


def s13_bert(prs):
    s = content_slide(prs, "03 · Training", "Training Stage 1: fine-tuning BERT on Colab", (
        "Stage 1 training. The TF-IDF and embedding models train in seconds on a laptop, with grid search over the "
        "regularisation strength on the validation split. BERT-base was fine-tuned on a Colab GPU with the settings "
        "on the left: 5 epochs, learning rate 2e-5 with 10 percent warm-up and weight decay 0.01, batch size 16, "
        "mixed precision, and early stopping with patience 2 on validation macro-F1. Because BPO has 22 CVs and "
        "AUTOMOBILE 36, we weight the cross-entropy loss by inverse class frequency, so rare classes are not ignored. "
        "The chart shows validation macro-F1 per epoch. The sliding-window model learns much faster and ends at 0.684, "
        "against 0.532 for head plus tail. The reason is that the sliding window sees the entire CV, about 3 windows "
        "for a median CV, and every window is a training signal, while head plus tail throws away the middle of the "
        "CV, which is where the work experience usually sits. The cost is time: about 3 minutes per epoch instead of "
        "50 seconds. The best epoch on validation is kept and the test set is scored only once."))
    cfg = [("Model", "bert-base-uncased"), ("Epochs", "5, early stopping (patience 2)"),
           ("Learning rate", "2e-5, 10% warm-up, linear decay"), ("Batch size", "16 · fp16 on GPU"),
           ("Weight decay", "0.01"), ("Loss", "Class-weighted cross-entropy"),
           ("Selection", "Best validation macro-F1")]
    box(s, 0.6, 1.8, 4.9, 4.2, fill=TINT)
    text(s, 0.85, 1.92, 4.4, 0.4, "Training setup", size=17, color=INK, bold=True, font=HEAD)
    for i, (k, v) in enumerate(cfg):
        y = 2.45 + i * 0.49
        text(s, 0.85, y, 1.6, 0.45, k, size=13, color=SLATE, bold=True)
        text(s, 2.45, y, 2.95, 0.45, v, size=13, color=INK)
    chart(s, XL_CHART_TYPE.LINE_MARKERS, 5.75, 1.65, 7.1, 4.4, ["Epoch 1", "Epoch 2", "Epoch 3", "Epoch 4", "Epoch 5"],
          [("Sliding window (512, stride 256)", [0.554, 0.661, 0.683, 0.679, 0.684]),
           ("Head + tail (128 + 382)", [0.258, 0.449, 0.503, 0.529, 0.532])],
          [TEAL, AMBER], fmt="0.00", legend=True, title="Validation macro-F1 per epoch", vmin=0.2, vmax=0.8,
          label_pos=XL_LABEL_POSITION.ABOVE, show_val_axis=True)
    tiles = [("≈ 178 s", "per epoch, sliding window"), ("≈ 50 s", "per epoch, head + tail"),
             ("0.684", "best validation macro-F1")]
    for i, (v, l) in enumerate(tiles):
        x = 0.6 + i * 4.15
        box(s, x, 6.2, 3.85, 0.68, fill=INK)
        text(s, x + 0.2, 6.2, 3.5, 0.68, [{"runs": [{"text": v + "  ", "bold": True, "color": AMBER, "size": 17},
                                                   {"text": l, "color": WHITE, "size": 13}]}],
             anchor=MSO_ANCHOR.MIDDLE)


def s14_ce(prs):
    s = content_slide(prs, "03 · Training", "Training Stage 3: fine-tuning the cross-encoder on real pairs", (
        "This is the training step that matters most for the results. The off-the-shelf cross-encoder was trained on "
        "web search queries, not on CVs, so we fine-tune it on our own data. We build pairs only from real CVs and "
        "real postings, using the proxy labels as targets; nothing is generated by an LLM. For each of the 1,736 "
        "training CVs we sample four jobs of grade 2, labelled 1.0; two of grade 1, labelled 0.5; three hard "
        "negatives, which are grade-0 jobs that the bi-encoder ranks in its top 100, so they look similar but are "
        "wrong; and three random negatives. Hard negatives teach the model the difference between a near miss and "
        "a real match. We add every pair in both orders, CV-job and job-CV, so one model serves both directions. That "
        "gives 39,518 training pairs: 13,888 positives, 6,944 partial and 18,686 negatives. We train with binary "
        "cross-entropy on the graded labels for 2 epochs, learning rate 2e-5, batch 32, maximum length 512, mixed "
        "precision. The loss falls from 0.683 to 0.509, about 4.3 minutes per epoch on a Colab GPU. The model then "
        "re-scores 18,650 CV-to-job and 50,400 job-to-CV candidate pairs."))
    text(s, 0.6, 1.72, 6.0, 0.35, "Pairs sampled per training CV (1,736 CVs, train split only)", size=15,
         color=TEAL, bold=True)
    samp = [("4", "rel 2 jobs", "label 1.0", TEAL, WHITE), ("2", "rel 1 jobs", "label 0.5", AMBER, INK),
            ("3", "hard negatives", "rel 0, ranked high by bi-encoder", RUST, WHITE),
            ("3", "random negatives", "rel 0, random", PALE, INK)]
    for i, (n, h, d, col, tc) in enumerate(samp):
        x = 0.6 + i * 1.55
        box(s, x, 2.2, 1.42, 1.9, fill=col)
        text(s, x, 2.3, 1.42, 0.7, n, size=34, bold=True, font=HEAD, color=tc, align=PP_ALIGN.CENTER)
        text(s, x + 0.08, 3.0, 1.26, 1.05, [{"text": h, "bold": True, "size": 12, "space_after": 2},
                                           {"text": d, "size": 10}], color=tc, align=PP_ALIGN.CENTER)
    text(s, 0.6, 4.3, 6.1, 1.5, [
        {"runs": [{"text": "× 2 directions ", "bold": True, "color": INK},
                  {"text": "(CV, job) and (job, CV), so one model serves both."}]},
        {"runs": [{"text": "Hard negatives ", "bold": True, "color": INK},
                  {"text": "look similar but are wrong: they teach near miss vs. real match."}]},
        {"runs": [{"text": "No synthetic pairs: ", "bold": True, "color": INK},
                  {"text": "only real CVs and postings, labelled by the proxy qrels."}]}],
        size=13, color=INK2, space_after=6)
    ch = chart(s, XL_CHART_TYPE.DOUGHNUT, 6.85, 1.6, 2.75, 3.05, ["1.0", "0.5", "0.0"],
               [("Pairs", [13888, 6944, 18686])], [TEAL], fmt="#,##0", labels=False)
    for i, col in enumerate([TEAL, AMBER, RUST]):
        p = ch.plots[0].series[0].points[i]
        p.format.fill.solid()
        p.format.fill.fore_color.rgb = rgb(col)
    text(s, 7.35, 2.75, 1.75, 0.75, [{"text": "39,518", "bold": True, "size": 20, "font": HEAD, "color": INK,
                                      "space_after": 0}, {"text": "pairs", "size": 11, "color": SLATE}],
         align=PP_ALIGN.CENTER)
    text(s, 6.85, 4.65, 2.75, 1.1, [{"runs": [{"text": "■ ", "color": c}, {"text": t}]} for c, t in
                                    ((TEAL, "label 1.0 · 13,888"), (AMBER, "label 0.5 · 6,944"),
                                     (RUST, "label 0.0 · 18,686"))], size=12, color=INK2, space_after=2)
    box(s, 9.85, 1.75, 2.88, 4.05, fill=TINT)
    text(s, 10.05, 1.85, 2.55, 0.4, "Training setup", size=16, color=INK, bold=True, font=HEAD)
    hp = [("Base", "ms-marco-MiniLM-L-6-v2"), ("Loss", "BCE on graded labels"), ("Epochs", "2"),
          ("LR", "2e-5, 10% warm-up"), ("Batch", "32 · fp16 · max 512"), ("Loss curve", "0.683 → 0.509"),
          ("Time", "≈ 4.3 min / epoch")]
    for i, (k, v) in enumerate(hp):
        y = 2.35 + i * 0.48
        text(s, 10.05, y, 0.95, 0.45, k, size=12, color=SLATE, bold=True)
        text(s, 10.95, y, 1.75, 0.45, v, size=12, color=INK)
    box(s, 0.6, 6.05, 12.13, 0.8, fill=INK)
    text(s, 0.85, 6.05, 11.7, 0.8, [{"runs": [
        {"text": "Inference:  ", "bold": True, "color": AMBER},
        {"text": "the fine-tuned model re-scores 18,650 CV → Job and 50,400 Job → CV candidate pairs (bi-encoder "
                 "top-50 per query).", "color": WHITE}]}], size=14, anchor=MSO_ANCHOR.MIDDLE)


def s15_stage1_results(prs):
    s = content_slide(prs, "04 · Results", "Stage 1: sliding-window BERT classifies CVs best", (
        "Stage 1 results on the 373 held-out test CVs, with the header title removed. The sliding-window BERT is "
        "clearly best: macro-F1 0.752 and accuracy 0.775. The TF-IDF linear SVM is second at 0.631, a strong cheap "
        "baseline. The MiniLM sentence-embedding models are about the same as TF-IDF, 0.59 to 0.61. Head plus tail "
        "BERT is the worst, 0.571, which confirms the training curves: cutting out the middle of a long CV removes "
        "exactly the content that identifies the occupation. Looking per class, the sliding-window model is above "
        "0.85 for IT, aviation, construction, banking and healthcare, but weak for CONSULTANT, 0.44, and BPO, 0.40. "
        "Consultant CVs are spread across many domains, and BPO has only three test CVs. These numbers are lower than "
        "many published results on this dataset, and that is deliberate: those results usually keep the header "
        "title, which contains the label."))
    names = ["BERT sliding window", "TF-IDF + SVM", "TF-IDF + LogReg", "MiniLM + LogReg", "MiniLM + MLP",
             "BERT head + tail"]
    f1 = [0.7515, 0.6311, 0.6066, 0.6054, 0.5907, 0.5711]
    ch = chart(s, XL_CHART_TYPE.BAR_CLUSTERED, 0.45, 1.65, 7.3, 4.6, names, [("Test macro-F1", f1)], [PALE],
               fmt="0.000", gap=40, reverse=True, vmax=0.9, title="Test macro-F1 (373 CVs, title removed)",
               label_pos=XL_LABEL_POSITION.OUTSIDE_END, cat_size=12, label_size=12)
    color_points(ch, [AMBER, TEAL, PALE, PALE, PALE, PALE])
    text(s, 0.6, 6.3, 7.0, 0.55, "Model chosen on validation macro-F1; the test split is scored once.", size=11,
         color=SLATE)
    stat(s, 8.15, 1.8, 2.2, "0.752", "macro-F1, BERT sliding window", vcolor=AMBER, vsize=36, lh=0.55)
    stat(s, 10.55, 1.8, 2.2, "0.775", "accuracy on 24 classes", vcolor=TEAL, vsize=36, lh=0.55)
    box(s, 8.15, 3.2, 4.58, 3.65, fill=TINT)
    text(s, 8.4, 3.32, 4.1, 3.45, [
        {"text": "What we learn", "bold": True, "size": 16, "font": HEAD, "color": INK, "space_after": 6},
        {"text": "Reading the whole CV matters: sliding window beats head + tail by 0.18.", "bullet": True},
        {"text": "TF-IDF + SVM is a strong, cheap baseline (0.631).", "bullet": True},
        {"text": "Best classes ≥ 0.85: IT, aviation, construction, banking, healthcare.", "bullet": True},
        {"text": "Hardest: CONSULTANT 0.44 (spans many domains), BPO 0.40 (3 test CVs).", "bullet": True},
        {"text": "Scores are lower than many published ones because the label-leaking header is removed.",
         "bullet": True}],
        size=13, color=INK2, space_after=6)


def s16_retrieval_results(prs):
    s = content_slide(prs, "04 · Results", "Stage 3: the fine-tuned cross-encoder wins in both directions", (
        "The main result. nDCG@10 for the five systems, CV-to-job on the left and job-to-CV on the right. For "
        "CV-to-job the three first-stage methods are close, around 0.44, because CVs are long and full of keywords, "
        "so lexical matching works well. For job-to-CV, the bi-encoder is clearly better than BM25 and TF-IDF, 0.545 "
        "against 0.463 and 0.383: a short job query needs semantic matching. The off-the-shelf cross-encoder makes "
        "things worse than its own first stage in both directions: relevance learned from web search does not "
        "transfer to CV-job matching. After fine-tuning on our proxy pairs, the same architecture becomes the best "
        "system everywhere: 0.518 for CV-to-job and 0.630 for job-to-CV, gains of 0.069 and 0.085 over the best "
        "baseline. Mean reciprocal rank is 0.761 and 0.836, so the first relevant result is usually in position one "
        "or two. To check this is not luck, we ran paired randomisation tests with 10,000 samples against every "
        "other method on all five metrics, with Holm correction: all 40 comparisons are significant, the largest "
        "corrected p-value being 0.02. The 95 percent bootstrap intervals are 0.480 to 0.558 and 0.612 to 0.648."))
    methods = list(METHOD)
    cv2job = [0.449, 0.4381, 0.439, 0.4276, 0.5182]
    job2cv = [0.383, 0.463, 0.5448, 0.5096, 0.630]
    chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, 0.45, 1.6, 7.6, 4.75, ["CV → Job", "Job → CV"],
          [(m, [a, b]) for m, a, b in zip(methods, cv2job, job2cv)], [METHOD[m] for m in methods], fmt="0.000",
          legend=True, gap=55, overlap=-5, vmin=0, vmax=0.72, title="nDCG@10 by method (proxy qrels)",
          label_pos=XL_LABEL_POSITION.OUTSIDE_END, cat_size=13, label_size=10)
    text(s, 0.6, 6.4, 7.4, 0.45, "373 CV queries over 66,235 jobs · 1,008 job queries over 745 CVs", size=11,
         color=SLATE)
    box(s, 8.35, 1.75, 4.38, 2.75, fill=INK)
    text(s, 8.6, 1.85, 4.0, 0.35, "FINE-TUNED CROSS-ENCODER", size=12, color=AMBER, bold=True)
    for i, (d, v, ci, mrr, gain) in enumerate((("CV → Job", "0.518", "[0.480, 0.558]", "0.761", "+0.069"),
                                               ("Job → CV", "0.630", "[0.612, 0.648]", "0.836", "+0.085"))):
        x = 8.6 + i * 2.05
        text(s, x, 2.25, 1.95, 0.35, d, size=13, color=PALE, bold=True)
        text(s, x, 2.58, 1.95, 0.65, v, size=34, color=WHITE, bold=True, font=HEAD)
        text(s, x, 3.25, 1.95, 1.2, [{"text": f"95% CI {ci}", "space_after": 1},
                                     {"text": f"MRR {mrr}", "space_after": 1},
                                     {"text": f"{gain} vs best baseline", "color": AMBER, "bold": True}],
             size=11, color=PALE)
    box(s, 8.35, 4.7, 4.38, 2.15, fill=TINT)
    text(s, 8.6, 4.8, 3.95, 2.0, [
        {"text": "40 / 40 comparisons significant", "bold": True, "color": INK, "size": 15, "space_after": 3},
        {"text": "Paired randomisation test (10,000 samples), Holm-corrected; largest p = 0.020.",
         "space_after": 6},
        {"text": "Wins / ties / losses vs. bi-encoder (nDCG@10): 185 / 107 / 81 and 643 / 62 / 303 queries.",
         "space_after": 6},
        {"runs": [{"text": "Off-the-shelf cross-encoder hurts: ", "bold": True, "color": RUST},
                  {"text": "−0.011 and −0.035 vs. its own first stage."}]}], size=12, color=INK2)


def s17_errors(prs):
    s = content_slide(prs, "04 · Results", "Error analysis: what the best model still gets wrong", (
        "Stage 4 labels every one of the top-10 results automatically. The chart shows the composition for the "
        "bi-encoder and the fine-tuned cross-encoder. Fine-tuning grows the exact-match share, from 33 to 42 percent "
        "for CV-to-job and from 25 to 30 percent for job-to-CV, and shrinks the false positives. Four error types "
        "remain. First, role granularity: about a fifth of the top-10 are adjacent roles, which earn partial credit; "
        "fine-tuning barely changes this because the model learned the adjacency it was trained on. Second, lexical "
        "false friends: false positives with as much word overlap as a true match, 26 and 19 percent of false "
        "positives. The largest confusion is ADVOCATE to HEALTHCARE, because many LiveCareer 'advocates' are patient "
        "advocates. Third, the vocabulary gap: 70 percent of the cross-encoder's correct CV-to-job hits are not in "
        "BM25's top 100, yet only 4 to 8 percent show an explicit synonym such as attorney and advocate; the gap is "
        "paraphrase, which a semantic re-ranker handles but a synonym list would not. Fourth, seniority: 39 to 45 "
        "percent of relevant results differ by two or more seniority levels, which is the same as random, so no "
        "model learns seniority; our labels give it no signal. Categories also differ a lot: HR, ACCOUNTANT and IT "
        "score above 0.8 nDCG@10, while ADVOCATE, BPO and AGRICULTURE stay below 0.25."))
    cats = ["CV→Job bi-encoder", "CV→Job fine-tuned CE", "Job→CV bi-encoder", "Job→CV fine-tuned CE"]
    exact = [0.3255, 0.4164, 0.2477, 0.3037]
    weak = [0.1134, 0.0901, 0.1246, 0.1573]
    adj = [0.2174, 0.1863, 0.2307, 0.2113]
    fp = [round(1 - a - b - c, 4) for a, b, c in zip(exact, weak, adj)]
    chart(s, XL_CHART_TYPE.BAR_STACKED_100, 0.45, 1.6, 6.9, 4.1, cats,
          [("Exact (rel 2)", exact), ("Exact, weak alignment", weak), ("Adjacent role (rel 1)", adj),
           ("False positive", fp)], [TEAL, MIST, AMBER, RUST], fmt="0%", legend=True, gap=45, overlap=100,
          reverse=True, title="Composition of the top-10 results", label_pos=XL_LABEL_POSITION.CENTER,
          label_color=WHITE, cat_size=12, label_size=11)
    text(s, 0.6, 5.85, 6.7, 1.0, [
        {"runs": [{"text": "By category (nDCG@10, CV → Job): ", "bold": True, "color": INK},
                  {"text": "HR 0.91, ACCOUNTANT 0.89, IT 0.81 at the top; ADVOCATE 0.09, BPO 0.09, AGRICULTURE "
                           "0.13 at the bottom."}]}], size=12, color=INK2)
    errs = [("Role granularity", "≈ 20% of the top-10 are adjacent roles; fine-tuning barely moves this."),
            ("Lexical false friends", "26% / 19% of false positives share as many terms as a true match. "
             "Largest confusion: ADVOCATE → HEALTHCARE."),
            ("Vocabulary gap", "70% / 21% of exact hits are not in BM25's top-100; only 4–8% are plain synonyms. "
             "It is paraphrase."),
            ("Seniority", "39–45% of relevant results are ≥ 2 levels off, the same as random (43–44%).")]
    for i, (h, d) in enumerate(errs):
        y = 1.75 + i * 1.29
        box(s, 7.65, y, 5.08, 1.15, fill=TINT)
        badge(s, 7.82, y + 0.3, 0.52, str(i + 1), fill=RUST if i != 3 else INK, size=13)
        text(s, 8.5, y + 0.08, 4.1, 1.02, [{"text": h, "bold": True, "color": INK, "size": 14, "space_after": 1},
                                          {"text": d, "color": INK2, "size": 12}])


def s18_skills(prs):
    s = content_slide(prs, "04 · Results", "Skill gaps: coverage tracks relevance, and explains the match", (
        "Finally the skill-gap results, over 1,865 CV-job pairs: the top five jobs for each test CV. On average a CV "
        "has 38 extracted skills and a job asks for 18. Per pair, about 3 job skills are matched exactly, 8 are "
        "transferable and 5 are missing, so most of the overlap is similar rather than identical skills, which is "
        "why the transferable bucket matters. Mean coverage is 0.44. The chart shows that coverage rises with the "
        "relevance grade, from 0.420 for irrelevant pairs to 0.462 for exact matches. The Spearman correlation is "
        "0.12 with the proxy grade and 0.20 with the cross-encoder score: positive, but weak. That is expected and "
        "useful: coverage measures something different from category relevance, namely what a candidate would "
        "need to learn. Most extracted skills come from the JobBERT NER linked to ESCO, 32,836, against 9,659 exact "
        "matches, so the neural extractor is doing most of the work. The bottom line shows the output a user gets: "
        "for accountants, the most frequent missing skills are communication, spreadsheet software and "
        "quantitative analysis."))
    chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, 0.45, 1.6, 5.3, 4.2, ["rel 0", "rel 1", "rel 2"],
          [("Mean coverage", [0.4199, 0.4294, 0.4619])], [TEAL], fmt="0.000", gap=60, vmin=0.35, vmax=0.48,
          title="Mean skill coverage by relevance grade", label_pos=XL_LABEL_POSITION.OUTSIDE_END, cat_size=13,
          label_size=12)
    text(s, 0.6, 5.85, 5.1, 0.4, "Axis starts at 0.35 to show the differences.", size=11, color=SLATE)
    tiles = [("2.96", "matched skills per pair", TEAL), ("8.09", "transferable skills per pair", AMBER),
             ("5.18", "missing skills per pair", RUST), ("0.436", "mean coverage", INK),
             ("0.12", "Spearman with relevance grade", INK), ("0.20", "Spearman with cross-encoder score", INK)]
    for i, (v, l, c) in enumerate(tiles):
        x, y = 6.05 + (i % 3) * 2.26, 1.75 + (i // 3) * 1.55
        box(s, x, y, 2.1, 1.38, fill=TINT)
        text(s, x + 0.18, y + 0.1, 1.8, 0.6, v, size=28, bold=True, font=HEAD, color=c)
        text(s, x + 0.18, y + 0.72, 1.8, 0.6, l, size=12, color=SLATE)
    text(s, 6.05, 5.1, 6.7, 0.9, [
        {"runs": [{"text": "Extraction sources: ", "bold": True, "color": INK},
                  {"text": "NER linked to ESCO 32,836 · exact ESCO 9,659 · NER only 3,483 · fuzzy 475. "
                           "38.3 skills per CV, 18.0 per job."}]}], size=12, color=INK2)
    box(s, 0.6, 6.25, 12.13, 0.62, fill=INK)
    text(s, 0.85, 6.25, 11.7, 0.62, [{"runs": [
        {"text": "Example output · ACCOUNTANT CVs most often miss:  ", "bold": True, "color": AMBER},
        {"text": "communication · use spreadsheets software · quantitative analysis", "color": WHITE}]}],
        size=14, anchor=MSO_ANCHOR.MIDDLE)


def s19_conclusion(prs):
    s = dark_slide(prs, (
        "To conclude. One: data work drives the result. Removing the label-leaking CV header and aligning LinkedIn "
        "jobs to CV categories with five signals gave us honest labels without any synthetic pairs, and removed "
        "36,955 unrelated postings as the brief required. Two: reading the whole CV matters, as the sliding-window "
        "BERT shows. Three: an off-the-shelf cross-encoder hurts, but the same model fine-tuned on real proxy pairs "
        "with hard negatives is the best system in both directions, and all improvements are statistically "
        "significant. Four: the skill-gap engine turns a score into an explanation of matched, transferable and "
        "missing skills. The main limitations: the labels are category-level proxies, so they cannot reward "
        "seniority or specialisation, and the alignment precision still has to be measured on the annotated "
        "sample. Next steps are seniority-aware re-ranking, a small set of human-judged pairs, and closing the "
        "weakest categories. Everything is reproducible with one command. Thank you; we are happy to take "
        "questions."))
    text(s, 0.8, 0.6, 8, 0.35, "CONCLUSION", size=14, color=AMBER, bold=True)
    text(s, 0.8, 0.95, 11.5, 0.9, "What we take away", size=40, color=WHITE, bold=True, font=HEAD)
    take = [("Data work drives the result", "De-leaked CVs + 5-signal alignment gave honest proxy labels; 36,955 "
             "unrelated postings removed."),
            ("Read the whole CV", "Sliding-window BERT: 0.752 macro-F1, +0.18 over head + tail."),
            ("Fine-tune the re-ranker", "Off-the-shelf hurts; fine-tuned on real pairs: nDCG@10 0.518 / 0.630, "
             "40/40 significant."),
            ("Explain every match", "Matched, transferable and missing ESCO skills for each CV–job pair.")]
    for i, (h, d) in enumerate(take):
        x, y = 0.8 + (i % 2) * 6.0, 2.1 + (i // 2) * 1.55
        badge(s, x, y + 0.08, 0.6, str(i + 1), fill=AMBER, color=INK, size=16)
        text(s, x + 0.85, y, 4.9, 1.4, [{"text": h, "bold": True, "color": WHITE, "size": 18, "font": HEAD,
                                        "space_after": 3}, {"text": d, "color": PALE, "size": 14}])
    box(s, 0.8, 5.35, 5.75, 1.3, fill=INK2)
    text(s, 1.05, 5.45, 5.3, 1.4, [{"text": "Limitations", "bold": True, "color": AMBER, "size": 15,
                                    "space_after": 3},
                                   {"text": "Category-level proxy labels: no reward for seniority or specialisation. "
                                            "Alignment precision still to be measured on the 300-row sample.",
                                    "color": WHITE, "size": 13}])
    box(s, 6.8, 5.35, 5.73, 1.3, fill=INK2)
    text(s, 7.05, 5.45, 5.3, 1.4, [{"text": "Next steps", "bold": True, "color": AMBER, "size": 15,
                                    "space_after": 3},
                                   {"text": "Seniority-aware re-ranking · a small human-judged pair set · targeted "
                                            "data for ADVOCATE, BPO, AGRICULTURE.", "color": WHITE, "size": 13}])


def main():
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    prs.core_properties.title = "Skill Bridge – Semantic Resume-to-Job Matching"
    prs.core_properties.author = "Mohammed Ahmed G Elmejrab, Hocine Ferhat, Khalid Almassri"
    for build in (s01_title, s02_overview, s03_sources, s04_cvs, s05_jobs, s06_alignment, s07_removed, s08_labels,
                  s09_architecture, s10_stage1, s11_retrieval, s12_skillgap, s13_bert, s14_ce, s15_stage1_results,
                  s16_retrieval_results, s17_errors, s18_skills, s19_conclusion):
        build(prs)
    assert len(prs.slides) == TOTAL, len(prs.slides)
    apply_theme(prs)
    prs.save(OUT)
    print(f"wrote {OUT} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    main()
