from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Flowable, Paragraph, SimpleDocTemplate, Spacer

# =============================================================================
# WEBSITE-MATCHED 2026 CLINICAL PALETTE (Warm Alabaster + Obsidian + Teal)
# =============================================================================
C_CANVAS = colors.HexColor("#F5F1EA")
C_CARD = colors.HexColor("#FFFFFF")
C_CARD_WARM = colors.HexColor("#FAF7F2")
C_CARD_TEAL_SOFT = colors.HexColor("#F4FAF8")
C_SUBTLE = colors.HexColor("#F2EDE3")
C_TRACK = colors.HexColor("#E5DEC9")
C_BORDER = colors.HexColor("#E2DACB")

C_OBSIDIAN = colors.HexColor("#181410")
C_INK = colors.HexColor("#181410")
C_INK_SEC = colors.HexColor("#574F45")
C_INK_MUTED = colors.HexColor("#8C8275")

C_TEAL = colors.HexColor("#0F766E")
C_TEAL_BG = colors.HexColor("#E6F4F1")
C_TEAL_LIGHT = colors.HexColor("#2DD4BF")

TRIAGE_THEME = {
    "NORMAL": {
        "fg": colors.HexColor("#15803D"),
        "bg": colors.HexColor("#EAF7EE"),
        "border": colors.HexColor("#A7F3D0"),
        "label": "Normal - Routine Check Only",
    },
    "MONITOR": {
        "fg": colors.HexColor("#B45309"),
        "bg": colors.HexColor("#FDF6E2"),
        "border": colors.HexColor("#FDE68A"),
        "label": "Monitor - Follow-up Needed",
    },
    "REFER": {
        "fg": colors.HexColor("#C2410C"),
        "bg": colors.HexColor("#FDF0E6"),
        "border": colors.HexColor("#FED7AA"),
        "label": "Refer to Specialist",
    },
    "REFER_URGENT": {
        "fg": colors.HexColor("#BE123C"),
        "bg": colors.HexColor("#FCECEE"),
        "border": colors.HexColor("#FECDD3"),
        "label": "Refer Urgently to Specialist",
    },
}

PATIENT_GUIDANCE = {
    "dr": {
        "NORMAL": {
            "badge": "DOCTOR VISIT: NOT URGENT",
            "verdict": "No urgent doctor visit needed right now - schedule a routine eye check once a year.",
            "steps": [
                "Continue regular diabetes and blood pressure checkups at your nearest clinic.",
                "Keep blood sugar steady with prescribed medicines, daily walking, and balanced meals.",
                "Visit an eye doctor earlier if you ever notice sudden blurriness, dark spots, or eye pain.",
            ],
        },
        "MONITOR": {
            "badge": "DOCTOR VISIT: FOLLOW-UP (6 MOS)",
            "verdict": "Yes (Routine Follow-up) - Have a doctor re-check your eyes within 6 months.",
            "steps": [
                "Show this report at your next diabetes visit so blood sugar and BP can be tightened early.",
                "Repeat a retinal photo in 6 months to confirm these tiny early changes are not growing.",
                "Visit an Eye Specialist (Ophthalmologist) sooner if vision starts feeling cloudy or wavy.",
            ],
        },
        "REFER": {
            "badge": "CONSULT DOCTOR: YES (2-4 WEEKS)",
            "verdict": "Yes - Please visit an Eye Specialist (Ophthalmologist) within 2 to 4 weeks.",
            "steps": [
                "Carry this report to a Taluk or District Hospital eye clinic for a complete dilated eye exam.",
                "Early specialist care protects your eyesight and helps stop further blood vessel leakage.",
                "Keep taking diabetes and blood pressure medicines, and go sooner if vision suddenly drops.",
            ],
        },
        "REFER_URGENT": {
            "badge": "CONSULT DOCTOR: URGENT (1 WEEK)",
            "verdict": "Yes (Urgent) - Visit an Eye Specialist (Ophthalmologist) within 1 week.",
            "steps": [
                "Do not wait for eye pain - advanced diabetic eye changes can harm sight without early pain.",
                "Take this report straight to a District Hospital or Eye Hospital for urgent dilated exam.",
                "Early laser or medical eye treatment works best when started right away.",
            ],
        },
    },
    "skin": {
        "NORMAL": {
            "badge": "DOCTOR VISIT: NOT URGENT",
            "verdict": "No urgent doctor visit needed right now - simply watch this spot over time.",
            "steps": [
                "Check the spot monthly for changes in size, shape, uneven colour, itching, or bleeding.",
                "Protect the area from harsh midday sun using clothing, a hat, or shade.",
                "If the spot starts growing, crusting, hurting, or bleeding, have a doctor inspect it.",
            ],
        },
        "MONITOR": {
            "badge": "DOCTOR VISIT: FOLLOW-UP (4-8 WKS)",
            "verdict": "Yes (Follow-up) - Re-check this spot in 4 to 8 weeks, or see a doctor sooner if it changes.",
            "steps": [
                "Avoid scratching, picking, or applying unprescribed creams or home pastes onto the spot.",
                "Take a clear photo next month to compare whether the border or colour has changed.",
                "Consult a Skin Doctor (Dermatologist) promptly if it grows, turns scaly, or bleeds.",
            ],
        },
        "REFER": {
            "badge": "CONSULT DOCTOR: YES (2-4 WEEKS)",
            "verdict": "Yes - Please visit a Skin Specialist (Dermatologist) within 2 to 4 weeks.",
            "steps": [
                "Carry this report to a Taluk or District Hospital skin clinic for close magnified inspection.",
                "Our safety system refers early so risky spots are checked while easiest to treat.",
                "Keep the area clean, avoid scratching or home creams, and shield it from harsh sunlight.",
            ],
        },
        "REFER_URGENT": {
            "badge": "CONSULT DOCTOR: URGENT (1-2 WKS)",
            "verdict": "Yes (Urgent) - Visit a Skin Specialist (Dermatologist) within 1 to 2 weeks.",
            "steps": [
                "Take this report promptly to a District Hospital dermatologist for close exam and biopsy check.",
                "Do not cut, burn, scratch, or apply local pastes to the spot before a specialist sees it.",
                "Early medical treatment for high-risk skin spots has a very high cure rate.",
            ],
        },
    },
}

SKIN_TABLE_INFO = {
    "mel": ("Melanoma", "Serious pigment skin cancer risk", True),
    "bcc": ("Basal Cell Carcinoma", "Common slow-growing skin cancer", True),
    "scc": ("Squamous Cell Carcinoma", "Sun-related surface skin cancer", True),
    "akiec": ("Actinic Keratosis", "Pre-cancerous sun-damaged patch", True),
    "nv": ("Melanocytic Nevus", "Common harmless mole", False),
    "bkl": ("Benign Keratosis", "Harmless rough or age spot", False),
    "df": ("Dermatofibroma", "Harmless firm bump under skin", False),
    "vasc": ("Vascular Lesion", "Harmless red blood-vessel spot", False),
}

FALLBACK_DR_DETAIL = {
    0: (
        "Healthy-Looking Retina",
        "The back of the eye looks clear with no visible signs of diabetes-related blood vessel damage.",
        "Right now the tiny blood vessels feeding your eye look healthy. In diabetes, high blood sugar over years can slowly weaken these hair-thin vessels - keeping sugar and blood pressure steady protects them.",
    ),
    1: (
        "Early / Mild Eye Vessel Changes",
        "Tiny weak spots (microaneurysms) may be starting in the fine blood vessels of the eye.",
        "When blood sugar stays high for months or years, it gently weakens the thin walls of tiny blood vessels at the back of the eye. Small balloon-like bulges form first - usually with zero pain or blurriness.",
    ),
    2: (
        "Moderate Retinal Blood Vessel Damage",
        "Small blood vessels at the back of the eye may be swelling or leaking tiny drops of blood or fluid.",
        "Long-term high blood sugar and blood pressure strain the delicate eye blood vessels until they swell and leak tiny drops of blood, protein, or fluid onto the retina - appearing as small yellow or red spots.",
    ),
    3: (
        "Heavy Retinal Damage (High Vision Risk)",
        "Many tiny blood vessels inside the eye appear blocked or bleeding, reducing oxygen to the retina.",
        "Ongoing high blood sugar damages and blocks many small retinal blood vessels, starving parts of the eye of fresh blood and oxygen. The eye reacts by sending emergency signals to grow fragile new vessels.",
    ),
    4: (
        "Advanced Sight-Threatening Eye Damage",
        "Fragile abnormal blood vessels can grow and bleed inside the eye, risking sudden vision loss.",
        "Because normal eye vessels became blocked from long-standing diabetes, the eye tries to rescue itself by growing thin, weak new vessels. These easily burst, bleed inside the eye, or pull on the retina.",
    ),
}

FALLBACK_SKIN_WHY = {
    "mel": "Pigment cells (melanocytes) normally give skin its colour. Years of strong sunlight (UV rays), sunburns, or genetics can damage their DNA, causing them to grow out of control as an uneven, changing dark or multi-coloured spot.",
    "bcc": "Years of daily outdoor sunlight slowly damage the base layer of surface skin cells. Instead of renewing normally, these cells gradually build up into a shiny bump or a sore that crusts over and never fully heals.",
    "scc": "Long-term strong sun exposure - or old unhealed scars and burns - can damage the flat outer layer of skin cells. These cells multiply abnormally into a firm, rough, scaly patch or ulcer that can grow deeper if untreated.",
    "akiec": "Repeated exposure to harsh sunlight over many years damages the outer skin layer on sun-exposed areas (face, neck, forearms, hands). The skin reacts by forming dry, rough, scaly patches that can slowly turn risky.",
    "nv": "Normal pigment cells in the skin naturally gather together in a small cluster - shaped by genetics and everyday sun exposure - forming an ordinary, smooth, harmless mole.",
    "bkl": "As skin matures or reacts to past sun exposure, harmless surface skin cells sometimes build up slightly thicker in one spot, creating a rough or stuck-on age mark. It is not cancer and does not spread.",
    "df": "Often triggered by a tiny past injury - such as an insect bite, thorn prick, or scratch - the skin's repair cells over-heal slightly under the surface, leaving a small, firm, harmless bump.",
    "vasc": "Tiny surface blood vessels (capillaries) just under the skin occasionally widen or bunch together naturally with age or genetics, forming a harmless bright red or purple spot.",
}


def _paint_page_bg(canvas, doc):
    canvas.saveState()
    canvas.setFillColor(C_CANVAS)
    canvas.rect(0, 0, A4[0], A4[1], stroke=0, fill=1)
    canvas.restoreState()


def _clean_text(s: str) -> str:
    return (
        str(s or "")
        .replace("\u2265", ">=")
        .replace("\u2264", "<=")
        .replace("\u0394", "diff ")
        .replace("\u2022", "-")
        .replace("\u2192", "->")
        .replace("\u2014", " - ")
        .replace("\u2013", "-")
    )


# =============================================================================
# CUSTOM CURVY FLOWABLES (Matched to Pixel Pulse Web UI)
# =============================================================================
class HeaderCard(Flowable):
    def __init__(self, width: float, record_id: int, created_at: str):
        super().__init__()
        self.width = width
        self.height = 46
        self.record_id = record_id
        self.created_at = created_at.replace("T", "  ")

    def draw(self):
        c = self.canv
        c.saveState()
        c.setFillColor(C_OBSIDIAN)
        c.roundRect(0, 0, self.width, self.height, 12, stroke=0, fill=1)

        # Mini teal pulse-eye squircle mark
        ix, iy, isz = 12, 9, 28
        c.setFillColor(colors.HexColor("#26201A"))
        c.setStrokeColor(colors.HexColor("#3D342B"))
        c.setLineWidth(0.8)
        c.roundRect(ix, iy, isz, isz, 8, stroke=1, fill=1)

        c.setStrokeColor(C_TEAL_LIGHT)
        c.setLineWidth(1.3)
        p = c.beginPath()
        p.moveTo(ix + 5, iy + 14)
        p.curveTo(ix + 10, iy + 22, ix + 18, iy + 22, ix + 23, iy + 14)
        p.curveTo(ix + 18, iy + 6, ix + 10, iy + 6, ix + 5, iy + 14)
        c.drawPath(p, stroke=1, fill=0)

        c.setStrokeColor(colors.white)
        c.setLineWidth(1.2)
        p2 = c.beginPath()
        p2.moveTo(ix + 7, iy + 14)
        p2.lineTo(ix + 11, iy + 14)
        p2.lineTo(ix + 13, iy + 19)
        p2.lineTo(ix + 15.5, iy + 9)
        p2.lineTo(ix + 17.5, iy + 14)
        p2.lineTo(ix + 21, iy + 14)
        c.drawPath(p2, stroke=1, fill=0)

        # Brand title + pill
        c.setFillColor(colors.white)
        c.setFont("Helvetica-Bold", 12.6)
        c.drawString(48, 25, "Pixel Pulse")

        c.setFillColor(colors.HexColor("#133A36"))
        c.setStrokeColor(C_TEAL_LIGHT)
        c.setLineWidth(0.5)
        c.roundRect(120, 23.5, 92, 13, 6.5, stroke=1, fill=1)
        c.setFillColor(C_TEAL_LIGHT)
        c.setFont("Helvetica-Bold", 6.4)
        c.drawCentredString(166, 27.8, "OFFLINE AI REPORT")

        c.setFillColor(colors.HexColor("#B8AFA2"))
        c.setFont("Helvetica", 7.4)
        c.drawString(48, 11.5, "On-Device Screening Summary  |  Retina & Skin Triage Aid")

        # Right Report ID & Date
        c.setFillColor(colors.white)
        c.setFont("Helvetica-Bold", 9.0)
        c.drawRightString(self.width - 14, 25.5, f"Report PP-{self.record_id:04d}")
        c.setFillColor(colors.HexColor("#B8AFA2"))
        c.setFont("Helvetica", 7.2)
        c.drawRightString(self.width - 14, 12, self.created_at)
        c.restoreState()


class TriageHeroCard(Flowable):
    def __init__(self, width: float, triage: str, meta_line: str, doctor_badge: str):
        super().__init__()
        self.width = width
        self.height = 70
        self.triage = triage if triage in TRIAGE_THEME else "REFER"
        self.meta_line = _clean_text(meta_line)
        self.doctor_badge = doctor_badge

    def draw(self):
        c = self.canv
        th = TRIAGE_THEME[self.triage]
        c.saveState()

        # Top Hero Card (44 pt tall)
        hy, hh = 26, 44
        c.setFillColor(th["bg"])
        c.setStrokeColor(th["border"])
        c.setLineWidth(0.9)
        c.roundRect(0, hy, self.width, hh, 11, stroke=1, fill=1)

        c.saveState()
        clip = c.beginPath()
        clip.roundRect(0, hy, self.width, hh, 11)
        c.clipPath(clip, stroke=0, fill=0)
        c.setFillColor(th["fg"])
        c.rect(0, hy, 5.5, hh, stroke=0, fill=1)
        c.restoreState()

        c.setFillColor(th["fg"])
        c.setFont("Helvetica-Bold", 6.5)
        c.drawString(16, hy + 32, "RECOMMENDED CLINICAL TRIAGE")
        c.setFont("Helvetica-Bold", 12.0)
        c.drawString(16, hy + 17.5, th["label"])
        c.setFillColor(C_INK_SEC)
        c.setFont("Helvetica", 7.2)
        c.drawString(16, hy + 6.5, self.meta_line)

        # Right Doctor Consultation Pill
        bw, bh = 172, 23
        bx = self.width - bw - 12
        by = hy + (hh - bh) / 2
        c.setFillColor(th["fg"])
        c.roundRect(bx, by, bw, bh, 11.5, stroke=0, fill=1)
        c.setFillColor(colors.white)
        c.setFont("Helvetica-Bold", 7.4)
        c.drawCentredString(bx + bw / 2, by + 8.8, self.doctor_badge)

        # Bottom 4-Stage Curvy Segmented Bar (21 pt tall)
        c.setFillColor(C_SUBTLE)
        c.setStrokeColor(C_BORDER)
        c.setLineWidth(0.6)
        c.roundRect(0, 0, self.width, 21, 9, stroke=1, fill=1)

        stages = [
            ("NORMAL", "1. Normal"),
            ("MONITOR", "2. Monitor"),
            ("REFER", "3. Refer"),
            ("REFER_URGENT", "4. Refer Urgently"),
        ]
        pad, gap = 3, 4
        seg_w = (self.width - 2 * pad - 3 * gap) / 4.0
        for i, (key, label) in enumerate(stages):
            sx = pad + i * (seg_w + gap)
            if key == self.triage:
                c.setFillColor(TRIAGE_THEME[key]["fg"])
                c.roundRect(sx, pad, seg_w, 21 - 2 * pad, 6, stroke=0, fill=1)
                c.setFillColor(colors.white)
                c.setFont("Helvetica-Bold", 7.4)
            else:
                c.setFillColor(C_INK_MUTED)
                c.setFont("Helvetica", 7.2)
            c.drawCentredString(sx + seg_w / 2, 7.6, label)

        c.restoreState()


class PatientInfoStrip(Flowable):
    def __init__(self, width: float, items: list[tuple[str, str]]):
        super().__init__()
        self.width = width
        self.height = 31
        self.items = items

    def draw(self):
        c = self.canv
        c.saveState()
        c.setFillColor(C_CARD)
        c.setStrokeColor(C_BORDER)
        c.setLineWidth(0.7)
        c.roundRect(0, 0, self.width, self.height, 10, stroke=1, fill=1)

        col_w = self.width / len(self.items)
        for i, (label, val) in enumerate(self.items):
            x = i * col_w
            if i > 0:
                c.setStrokeColor(C_BORDER)
                c.setLineWidth(0.5)
                c.line(x, 6, x, self.height - 6)
            c.setFillColor(C_INK_MUTED)
            c.setFont("Helvetica-Bold", 6.2)
            c.drawString(x + 11, self.height - 11, label.upper())
            c.setFillColor(C_INK)
            c.setFont("Helvetica-Bold", 7.8)
            c.drawString(x + 11, 7.2, _clean_text(val)[:32])
        c.restoreState()


class PatientGuideCard(Flowable):
    """3-Zone Rounded Clinical Guide: What Happened + Why & How It Happens + Consult Doctor & Next Steps."""

    def __init__(
        self,
        width: float,
        triage: str,
        plain_title: str,
        sci_name: str,
        meaning: str,
        why_how: str,
        verdict: str,
        steps: list[str],
    ):
        super().__init__()
        self.width = width
        self.triage = triage if triage in TRIAGE_THEME else "REFER"
        self.plain_title = _clean_text(plain_title)
        self.sci_name = _clean_text(sci_name)

        styles = getSampleStyleSheet()
        self.s_body = ParagraphStyle(
            "PGBody", parent=styles["Normal"], fontName="Helvetica",
            fontSize=7.8, leading=10.4, textColor=C_INK_SEC,
        )
        self.s_verdict = ParagraphStyle(
            "PGVerd", parent=styles["Normal"], fontName="Helvetica-Bold",
            fontSize=8.0, leading=10.6, textColor=TRIAGE_THEME[self.triage]["fg"],
        )
        self.s_step = ParagraphStyle(
            "PGStep", parent=styles["Normal"], fontName="Helvetica",
            fontSize=7.6, leading=10.0, textColor=C_INK, leftIndent=8, firstLineIndent=-8,
        )

        self.p_meaning = Paragraph(escape(_clean_text(meaning)), self.s_body)
        self.p_why = Paragraph(escape(_clean_text(why_how)), self.s_body)
        self.p_verdict = Paragraph(escape(_clean_text(verdict)), self.s_verdict)
        self.p_steps = [Paragraph(f"-  {escape(_clean_text(st))}", self.s_step) for st in steps]

    def wrap(self, availWidth, availHeight):
        inner_w = self.width - 28
        _, self.h_meaning = self.p_meaning.wrap(inner_w, availHeight)
        _, self.h_why = self.p_why.wrap(inner_w, availHeight)
        _, self.h_verdict = self.p_verdict.wrap(inner_w, availHeight)
        self.h_steps = [p.wrap(inner_w, availHeight)[1] for p in self.p_steps]

        self.h1 = 41 + self.h_meaning
        self.h2 = 25 + self.h_why
        self.h3 = 29 + self.h_verdict + sum(self.h_steps) + 2.2 * len(self.h_steps)
        self.height = self.h1 + self.h2 + self.h3
        return self.width, self.height

    def draw(self):
        c = self.canv
        th = TRIAGE_THEME[self.triage]
        c.saveState()

        # Outer rounded card
        c.setFillColor(C_CARD)
        c.setStrokeColor(C_BORDER)
        c.setLineWidth(0.75)
        c.roundRect(0, 0, self.width, self.height, 12, stroke=1, fill=1)

        # Clipped soft tints for Zone 1 (warm) and Zone 2 (whisper teal)
        c.saveState()
        clip = c.beginPath()
        clip.roundRect(0, 0, self.width, self.height, 12)
        c.clipPath(clip, stroke=0, fill=0)
        c.setFillColor(C_CARD_WARM)
        c.rect(0, self.h3 + self.h2, self.width, self.h1, stroke=0, fill=1)
        c.setFillColor(C_CARD_TEAL_SOFT)
        c.rect(0, self.h3, self.width, self.h2, stroke=0, fill=1)
        c.restoreState()

        # Subtle dividers between the 3 zones
        c.setStrokeColor(C_BORDER)
        c.setLineWidth(0.55)
        c.line(14, self.h3 + self.h2, self.width - 14, self.h3 + self.h2)
        c.line(14, self.h3, self.width - 14, self.h3)

        # --- ZONE 1: WHAT HAS HAPPENED ---
        y1_top = self.height
        c.setFillColor(C_TEAL)
        c.setFont("Helvetica-Bold", 6.8)
        c.drawString(14, y1_top - 15, "WHAT HAS HAPPENED")

        pill_txt = f"Medical Term: {self.sci_name}"
        if len(pill_txt) > 58:
            pill_txt = pill_txt[:55] + "..."
        c.setFont("Helvetica", 6.7)
        pw = min(self.width - 135, c.stringWidth(pill_txt, "Helvetica", 6.7) + 14)
        px = self.width - 14 - pw
        c.setFillColor(C_CARD)
        c.setStrokeColor(C_BORDER)
        c.setLineWidth(0.6)
        c.roundRect(px, y1_top - 18.2, pw, 12.2, 6, stroke=1, fill=1)
        c.setFillColor(C_INK_SEC)
        c.drawCentredString(px + pw / 2, y1_top - 14.4, pill_txt)

        c.setFillColor(C_INK)
        c.setFont("Helvetica-Bold", 9.8)
        c.drawString(14, y1_top - 29, self.plain_title)
        self.p_meaning.drawOn(c, 14, y1_top - 33 - self.h_meaning)

        # --- ZONE 2: WHY & HOW THIS HAPPENS ---
        y2_top = self.h3 + self.h2
        c.setFillColor(C_TEAL)
        c.setFont("Helvetica-Bold", 6.8)
        c.drawString(14, y2_top - 14, "WHY & HOW THIS HAPPENS")
        self.p_why.drawOn(c, 14, y2_top - 18 - self.h_why)

        # --- ZONE 3: SHOULD YOU CONSULT A DOCTOR? & WHAT TO DO NEXT ---
        y3_top = self.h3
        c.setFillColor(th["fg"])
        c.setFont("Helvetica-Bold", 6.8)
        c.drawString(14, y3_top - 14, "SHOULD YOU CONSULT A DOCTOR?  &  WHAT YOU SHOULD DO NEXT")

        y_curr = y3_top - 18 - self.h_verdict
        self.p_verdict.drawOn(c, 14, y_curr)

        y_curr -= 3.5
        for p, sh in zip(self.p_steps, self.h_steps):
            y_curr -= sh
            p.drawOn(c, 14, y_curr)
            y_curr -= 2.2

        c.restoreState()


class VisualProofCard(Flowable):
    def __init__(self, width: float, orig_path: str | None, heat_path: str | None, img_size: float = 110):
        super().__init__()
        self.width = width
        self.img_size = img_size
        self.height = img_size + 38
        self.orig_path = orig_path if (orig_path and Path(orig_path).exists()) else None
        self.heat_path = heat_path if (heat_path and Path(heat_path).exists()) else None

    def draw(self):
        c = self.canv
        c.saveState()
        c.setFillColor(C_CARD)
        c.setStrokeColor(C_BORDER)
        c.setLineWidth(0.75)
        c.roundRect(0, 0, self.width, self.height, 12, stroke=1, fill=1)

        c.setFillColor(C_INK)
        c.setFont("Helvetica-Bold", 8.3)
        c.drawString(14, self.height - 15.5, "Visual Scan & AI Focus Map")
        c.setFillColor(C_INK_MUTED)
        c.setFont("Helvetica", 6.9)
        c.drawRightString(self.width - 14, self.height - 15.5, "Red / Yellow areas show what drove the AI result")

        gap = 12
        box_w = (self.width - 28 - gap) / 2.0
        box_h = self.img_size + 14
        by = 7

        panels = [
            (14, self.orig_path, "Original Photo Checked by AI"),
            (14 + box_w + gap, self.heat_path, "AI Focus Map (Grad-CAM)"),
        ]
        for bx, path, caption in panels:
            c.setFillColor(C_SUBTLE)
            c.setStrokeColor(C_BORDER)
            c.setLineWidth(0.5)
            c.roundRect(bx, by, box_w, box_h, 9, stroke=1, fill=1)

            ix = bx + (box_w - self.img_size) / 2.0
            iy = by + 11.5
            c.saveState()
            clip = c.beginPath()
            clip.roundRect(ix, iy, self.img_size, self.img_size, 7.5)
            c.clipPath(clip, stroke=0, fill=0)
            c.setFillColor(C_OBSIDIAN)
            c.rect(ix, iy, self.img_size, self.img_size, stroke=0, fill=1)
            if path:
                c.drawImage(path, ix, iy, width=self.img_size, height=self.img_size, preserveAspectRatio=True, anchor="c")
            c.restoreState()

            c.setFillColor(C_INK_SEC)
            c.setFont("Helvetica-Oblique", 6.7)
            c.drawCentredString(bx + box_w / 2.0, by + 3.0, caption)

        c.restoreState()


class DRBreakdownCard(Flowable):
    def __init__(self, width: float, result: dict):
        super().__init__()
        self.width = width
        self.height = 88
        self.result = result

    def draw(self):
        c = self.canv
        r = self.result
        c.saveState()

        c.setFillColor(C_CARD)
        c.setStrokeColor(C_BORDER)
        c.setLineWidth(0.75)
        c.roundRect(0, 0, self.width, self.height, 12, stroke=1, fill=1)

        c.setFillColor(C_INK)
        c.setFont("Helvetica-Bold", 8.3)
        c.drawString(14, self.height - 15.5, "Screening Numbers (For Doctor Reference)")
        c.setFillColor(C_INK_MUTED)
        c.setFont("Helvetica", 6.8)
        c.drawRightString(self.width - 14, self.height - 15.5, "APTOS Benchmark: QWK 0.895 | Sens 95% | Spec 90%")

        sev = float(r.get("severity_score", 0.0))
        cut = float(r.get("refer_cutoff", 1.2))
        grade = r.get("estimated_grade", 0)
        ms = r.get("model_scores", {})
        b0, b3 = ms.get("b0"), ms.get("b3")
        gap = abs(float(b0) - float(b3)) if (b0 is not None and b3 is not None) else 0.0

        cards = [
            ("SEVERITY SCORE (0-4)", f"{sev:.2f}", "Continuous eye scale"),
            ("REFERRAL CUT-OFF", f"{cut:.2f}", "Above limit" if sev >= cut else "Below limit"),
            ("ESTIMATED GRADE", f"Grade {grade}", "ICDR Retina Scale"),
            ("2-MODEL CHECK", f"Disagreed ({gap:.2f})" if r.get("models_disagreed") else f"Agreed ({gap:.2f})",
             f"B0: {b0} | B3: {b3}" if b0 is not None else "B0 + B3 Ensemble"),
        ]

        gap_x = 8
        cw = (self.width - 28 - 3 * gap_x) / 4.0
        ch, cy = 52, 10
        for i, (lbl, val, sub) in enumerate(cards):
            cx = 14 + i * (cw + gap_x)
            c.setFillColor(C_SUBTLE)
            c.setStrokeColor(C_BORDER)
            c.setLineWidth(0.5)
            c.roundRect(cx, cy, cw, ch, 9, stroke=1, fill=1)

            c.setFillColor(C_INK_MUTED)
            c.setFont("Helvetica-Bold", 6.0)
            c.drawString(cx + 9, cy + 40, lbl)
            c.setFillColor(C_INK)
            c.setFont("Helvetica-Bold", 10.8)
            c.drawString(cx + 9, cy + 23, val)
            c.setFillColor(C_INK_SEC)
            c.setFont("Helvetica", 6.6)
            c.drawString(cx + 9, cy + 8.5, sub)

        c.restoreState()


class SkinBreakdownCard(Flowable):
    def __init__(self, width: float, result: dict):
        super().__init__()
        self.width = width
        self.result = result
        probs = result.get("class_probabilities", {}) or {}
        self.rows = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
        self.row_h = 13.0
        self.height = 60 + len(self.rows) * self.row_h + 7

    def draw(self):
        c = self.canv
        r = self.result
        c.saveState()

        c.setFillColor(C_CARD)
        c.setStrokeColor(C_BORDER)
        c.setLineWidth(0.75)
        c.roundRect(0, 0, self.width, self.height, 12, stroke=1, fill=1)

        c.setFillColor(C_INK)
        c.setFont("Helvetica-Bold", 8.2)
        c.drawString(14, self.height - 15, "Skin Condition Breakdown (For Doctor Reference)")
        c.setFillColor(C_INK_MUTED)
        c.setFont("Helvetica", 6.7)
        c.drawRightString(self.width - 14, self.height - 15, "Red = Risky (Doctor Check)   |   Teal = Benign (Harmless)")

        risky_p = float(r.get("risky_probability", 0.0)) * 100
        cut_p = float(r.get("refer_cutoff", 0.04066)) * 100
        top_c = str(r.get("top_class", "nv")).lower()
        top_sci = SKIN_TABLE_INFO.get(top_c, (top_c.upper(), "", False))[0]
        top_prob = float(r.get("top_class_probability", 0.0)) * 100

        stats = [
            ("COMBINED RISK SCORE", f"{risky_p:.1f}%", "MEL + BCC + SCC + AKIEC"),
            ("SAFETY CUT-OFF", f"{cut_p:.2f}%", "Above limit" if risky_p >= cut_p else "Within safe limit"),
            ("CLOSEST VISUAL MATCH", f"{top_c.upper()} ({top_prob:.1f}%)", top_sci),
        ]
        gap_x = 8
        cw = (self.width - 28 - 2 * gap_x) / 3.0
        sy = self.height - 54
        for i, (lbl, val, sub) in enumerate(stats):
            cx = 14 + i * (cw + gap_x)
            c.setFillColor(C_SUBTLE)
            c.setStrokeColor(C_BORDER)
            c.setLineWidth(0.5)
            c.roundRect(cx, sy, cw, 33, 8, stroke=1, fill=1)

            c.setFillColor(C_INK_MUTED)
            c.setFont("Helvetica-Bold", 5.8)
            c.drawString(cx + 8, sy + 23.8, lbl)
            c.setFillColor(C_INK)
            c.setFont("Helvetica-Bold", 9.0)
            c.drawString(cx + 8, sy + 12.0, val)
            c.setFillColor(C_INK_SEC)
            c.setFont("Helvetica", 6.2)
            c.drawString(cx + 8, sy + 3.8, sub)

        y = sy - 12.5
        for idx, (code, prob) in enumerate(self.rows):
            code_l = str(code).lower()
            sci, plain, is_risky = SKIN_TABLE_INFO.get(code_l, (code.upper(), "Skin mark", False))
            pct = float(prob) * 100.0

            if idx % 2 == 0:
                c.setFillColor(C_CARD_WARM)
                c.roundRect(12, y - 2.8, self.width - 24, self.row_h - 0.8, 4.5, stroke=0, fill=1)

            pill_bg = TRIAGE_THEME["REFER_URGENT"]["bg"] if is_risky else C_TEAL_BG
            pill_fg = TRIAGE_THEME["REFER_URGENT"]["fg"] if is_risky else C_TEAL
            c.setFillColor(pill_bg)
            c.roundRect(16, y - 1.0, 36, 9.6, 4.8, stroke=0, fill=1)
            c.setFillColor(pill_fg)
            c.setFont("Helvetica-Bold", 6.2)
            c.drawCentredString(34, y + 1.6, code.upper())

            c.setFillColor(C_INK)
            c.setFont("Helvetica-Bold", 7.0)
            c.drawString(58, y + 1.3, sci)
            c.setFillColor(C_INK_SEC)
            c.setFont("Helvetica", 6.7)
            c.drawString(172, y + 1.3, plain)

            bar_x, bar_w, bar_h = 352, 122, 4.4
            c.setFillColor(C_TRACK)
            c.roundRect(bar_x, y + 1.5, bar_w, bar_h, 2.2, stroke=0, fill=1)
            fill_w = max(3.5, bar_w * min(1.0, max(0.0, float(prob)))) if pct > 0.05 else 0
            if fill_w > 0:
                c.setFillColor(pill_fg)
                c.roundRect(bar_x, y + 1.5, fill_w, bar_h, 2.2, stroke=0, fill=1)

            c.setFillColor(C_INK)
            c.setFont("Helvetica-Bold", 7.0)
            c.drawRightString(self.width - 16, y + 1.3, f"{pct:.1f}%")

            y -= self.row_h

        c.restoreState()


class NoticeCard(Flowable):
    def __init__(self, width: float, title: str, lines: list[str], bg, border, fg):
        super().__init__()
        self.width = width
        self.title = title
        self.bg = bg
        self.border = border
        self.fg = fg
        styles = getSampleStyleSheet()
        st = ParagraphStyle("NBody", parent=styles["Normal"], fontName="Helvetica", fontSize=6.9, leading=9.0, textColor=fg)
        self.paras = [Paragraph(escape(_clean_text(ln)), st) for ln in lines]

    def wrap(self, availWidth, availHeight):
        inner_w = self.width - 24
        self.ph = [p.wrap(inner_w, availHeight)[1] for p in self.paras]
        self.height = 16 + sum(self.ph) + 1.6 * len(self.ph) + 5
        return self.width, self.height

    def draw(self):
        c = self.canv
        c.saveState()
        c.setFillColor(self.bg)
        c.setStrokeColor(self.border)
        c.setLineWidth(0.75)
        c.roundRect(0, 0, self.width, self.height, 10, stroke=1, fill=1)

        c.setFillColor(self.fg)
        c.setFont("Helvetica-Bold", 6.6)
        c.drawString(12, self.height - 12, self.title)

        y = self.height - 15.5
        for p, h in zip(self.paras, self.ph):
            y -= (h + 1.5)
            p.drawOn(c, 12, y)
        c.restoreState()


# =============================================================================
# PUBLIC PDF BUILDER (Guaranteed 1 Single A4 Page — Zero Form Lines)
# =============================================================================
def build_referral_pdf(
    record_id: int,
    created_at: str,
    patient_name: str,
    patient_age,
    result: dict,
    orig_img_path: str | None,
    heatmap_img_path: str | None,
) -> bytes:
    buf = BytesIO()
    margin_x = 28
    margin_y = 20
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=margin_x,
        rightMargin=margin_x,
        topMargin=margin_y,
        bottomMargin=margin_y,
    )

    W = A4[0] - 2 * margin_x
    story = []

    scan_type = result.get("scan_type", "dr")
    triage = result.get("triage", "REFER")
    guidance = PATIENT_GUIDANCE.get(scan_type, PATIENT_GUIDANCE["dr"]).get(triage, PATIENT_GUIDANCE["dr"]["REFER"])
    sp = 6 if scan_type == "skin" else 7.5

    # 1. Rounded Obsidian Brand Header
    story.append(HeaderCard(W, record_id, created_at))
    story.append(Spacer(1, sp))

    # 2. Triage Hero + "Consult Doctor" Pill + 4-Stage Curvy Scale
    age_str = f"{patient_age} yrs" if patient_age is not None else "Age not provided"
    track_short = "Retina (DR)" if scan_type == "dr" else "Skin Lesion"
    meta_line = f"Patient: {patient_name or 'Anonymous'}  |  {age_str}  |  {track_short}  |  {result.get('inference_ms', '-')} ms offline"
    story.append(TriageHeroCard(W, triage, meta_line, guidance["badge"]))
    story.append(Spacer(1, sp))

    # 3. Clean Patient & Photo Quality Strip
    quality = result.get("_quality", {}) or {}
    qm = quality.get("metrics", {}) or {}
    q_status = "Passed" if quality.get("passed", True) else "Manual Override"
    q_val = f"{q_status} ({qm.get('width', '?')}x{qm.get('height', '?')}px)" if qm else q_status
    scan_full = "Eye Retina (DR)" if scan_type == "dr" else "Skin Lesion Check"

    story.append(PatientInfoStrip(W, [
        ("Patient Name", patient_name or "Anonymous"),
        ("Age", f"{patient_age} years" if patient_age is not None else "Not provided"),
        ("Screening Track", scan_full),
        ("Photo Quality", q_val),
    ]))
    story.append(Spacer(1, sp))

    # 4. 3-Zone Guide: What Has Happened + Why & How It Happens + Consult Doctor & Next Steps
    if scan_type == "dr":
        grade = int(result.get("estimated_grade", 0))
        fb_plain, fb_mean, fb_why = FALLBACK_DR_DETAIL.get(
            grade,
            ("Retinal Finding", "Review with an eye specialist.", "High blood sugar over time can affect delicate blood vessels at the back of the eye."),
        )
        plain_title = result.get("plain_title_en") or fb_plain
        sci_name = result.get("grade_label_en") or f"Grade {grade} DR"
        meaning = result.get("plain_meaning_en") or fb_mean
        why_how = result.get("why_how_en") or fb_why
    else:
        top_c = str(result.get("top_class", "nv")).lower()
        sci_fb, plain_fb, _ = SKIN_TABLE_INFO.get(top_c, (top_c.upper(), "Skin Lesion", False))
        plain_title = result.get("plain_title_en") or plain_fb
        sci_name = result.get("top_class_label_en") or sci_fb
        meaning = result.get("plain_meaning_en") or f"Closest visual match is {plain_title.lower()} ({sci_name})."
        why_how = result.get("why_how_en") or FALLBACK_SKIN_WHY.get(
            top_c,
            "Skin marks develop from everyday sunlight, natural pigment changes, or minor skin repair.",
        )

    story.append(PatientGuideCard(
        width=W,
        triage=triage,
        plain_title=plain_title,
        sci_name=sci_name,
        meaning=meaning,
        why_how=why_how,
        verdict=guidance["verdict"],
        steps=guidance["steps"],
    ))
    story.append(Spacer(1, sp))

    # 5. Rounded Side-by-Side Visual Scan + Grad-CAM Card
    img_sz = 90 if scan_type == "skin" else 116
    story.append(VisualProofCard(W, orig_img_path, heatmap_img_path, img_size=img_sz))
    story.append(Spacer(1, sp))

    # 6. Medical Breakdown Card (DR 4-Stat Pills OR Skin 8-Class Rounded Bars)
    if scan_type == "dr":
        story.append(DRBreakdownCard(W, result))
    else:
        story.append(SkinBreakdownCard(W, result))
    story.append(Spacer(1, sp))

    # 7. Important Capture / Retake Warnings (Only shown if present; max 2)
    raw_notes = [
        n for n in (quality.get("warnings", []) + result.get("notes", []))
        if not str(n).startswith("Trained on both dermoscope")
    ][:2]
    if raw_notes:
        story.append(NoticeCard(
            W,
            "PHOTO & CLINICAL NOTES",
            [f"-  {n}" for n in raw_notes],
            bg=TRIAGE_THEME["MONITOR"]["bg"],
            border=TRIAGE_THEME["MONITOR"]["border"],
            fg=TRIAGE_THEME["MONITOR"]["fg"],
        ))
        story.append(Spacer(1, 5.5))

    # 8. Mandatory Medical Disclaimer (Always Page 1)
    story.append(NoticeCard(
        W,
        "IMPORTANT MEDICAL NOTICE",
        [
            "Pixel Pulse is an offline AI screening aid only - it is NOT a medical diagnosis. "
            "Safety cut-offs are intentionally set to prefer referring extra cases over missing a serious condition. "
            "Always have a qualified eye or skin specialist examine and confirm positive, borderline, or symptomatic cases."
        ],
        bg=TRIAGE_THEME["REFER_URGENT"]["bg"],
        border=TRIAGE_THEME["REFER_URGENT"]["border"],
        fg=colors.HexColor("#881337"),
    ))

    doc.build(story, onFirstPage=_paint_page_bg, onLaterPages=_paint_page_bg)
    return buf.getvalue()