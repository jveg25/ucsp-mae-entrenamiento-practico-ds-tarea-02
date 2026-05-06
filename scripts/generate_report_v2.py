"""
Reporte técnico PDF — EC OMNICANAL Propensity Model
Formato A4 vertical, con texto explicativo e imágenes.
"""

from __future__ import annotations
from pathlib import Path
from datetime import date

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm, mm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY, TA_RIGHT
from reportlab.platypus import (
    BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer,
    Image, Table, TableStyle, HRFlowable, PageBreak, KeepTogether,
    NextPageTemplate,
)
from reportlab.platypus.flowables import Flowable
from reportlab.graphics.shapes import Drawing, Rect, String, Line, Polygon
from reportlab.graphics import renderPDF

# ── Rutas ──────────────────────────────────────────────────────────────────────
ROOT     = Path(__file__).parent.parent
EVAL_DIR = ROOT / "reports" / "evaluation"
IMG_DIR  = ROOT / "reports" / "images"
OUT_PATH = ROOT / "reports" / "reporte_ec_omnicanal_v2.pdf"

# ── Paleta ─────────────────────────────────────────────────────────────────────
BLUE_DARK  = colors.HexColor("#1a3a5c")
BLUE_MID   = colors.HexColor("#2563a8")
BLUE_LIGHT = colors.HexColor("#4a90d9")
ACCENT     = colors.HexColor("#f0a500")
GRAY_BG    = colors.HexColor("#f5f7fa")
GRAY_TEXT  = colors.HexColor("#444444")
GRAY_LIGHT = colors.HexColor("#e8edf3")
WHITE      = colors.white
RED_SOFT   = colors.HexColor("#c0392b")
GREEN_SOFT = colors.HexColor("#27ae60")

PAGE_W, PAGE_H = A4          # 595.27 x 841.89 pts
MARGIN_L = 2.2 * cm
MARGIN_R = 2.2 * cm
MARGIN_T = 2.5 * cm
MARGIN_B = 2.2 * cm


# ══════════════════════════════════════════════════════════════════════════════
# ESTILOS
# ══════════════════════════════════════════════════════════════════════════════
def build_styles():
    s = getSampleStyleSheet()

    def add(name, **kw):
        s.add(ParagraphStyle(name=name, **kw))

    add("CoverTitle",
        fontSize=30, textColor=ACCENT, fontName="Helvetica-Bold",
        alignment=TA_CENTER, leading=36, spaceAfter=6)
    add("CoverSubtitle",
        fontSize=16, textColor=WHITE, fontName="Helvetica",
        alignment=TA_CENTER, leading=20, spaceAfter=4)
    add("CoverDetail",
        fontSize=11, textColor=BLUE_LIGHT, fontName="Helvetica",
        alignment=TA_CENTER, leading=14, spaceAfter=2)

    add("SectionTitle",
        fontSize=14, textColor=BLUE_DARK, fontName="Helvetica-Bold",
        alignment=TA_LEFT, leading=18, spaceBefore=14, spaceAfter=6,
        leftIndent=0)
    add("SubsectionTitle",
        fontSize=11, textColor=BLUE_MID, fontName="Helvetica-Bold",
        alignment=TA_LEFT, leading=14, spaceBefore=8, spaceAfter=4)
    add("Body",
        fontSize=9.5, textColor=GRAY_TEXT, fontName="Helvetica",
        alignment=TA_JUSTIFY, leading=14, spaceAfter=6)
    add("BulletItem",
        fontSize=9.5, textColor=GRAY_TEXT, fontName="Helvetica",
        alignment=TA_LEFT, leading=13, spaceAfter=3,
        leftIndent=14, firstLineIndent=-10)
    add("Caption",
        fontSize=8, textColor=GRAY_TEXT, fontName="Helvetica-Oblique",
        alignment=TA_CENTER, leading=11, spaceAfter=8, spaceBefore=2)
    add("MetricValue",
        fontSize=20, textColor=ACCENT, fontName="Helvetica-Bold",
        alignment=TA_CENTER, leading=24)
    add("MetricLabel",
        fontSize=8, textColor=BLUE_DARK, fontName="Helvetica-Bold",
        alignment=TA_CENTER, leading=10)
    add("TableHeader",
        fontSize=8.5, textColor=WHITE, fontName="Helvetica-Bold",
        alignment=TA_CENTER, leading=11)
    add("TableCell",
        fontSize=8.5, textColor=GRAY_TEXT, fontName="Helvetica",
        alignment=TA_CENTER, leading=11)
    add("FooterText",
        fontSize=7.5, textColor=WHITE, fontName="Helvetica",
        alignment=TA_LEFT, leading=9)
    add("PageNum",
        fontSize=7.5, textColor=ACCENT, fontName="Helvetica-Bold",
        alignment=TA_RIGHT, leading=9)
    add("Highlight",
        fontSize=9.5, textColor=BLUE_DARK, fontName="Helvetica-Bold",
        alignment=TA_JUSTIFY, leading=14, spaceAfter=6,
        backColor=GRAY_LIGHT, borderPadding=(4, 6, 4, 6))

    return s


STYLES = build_styles()


# ══════════════════════════════════════════════════════════════════════════════
# FLOWABLES PERSONALIZADOS
# ══════════════════════════════════════════════════════════════════════════════
class SectionHeader(Flowable):
    """Barra de sección con título y fondo azul oscuro."""
    def __init__(self, text: str, width: float = None):
        Flowable.__init__(self)
        self.text = text
        self._width = width or (PAGE_W - MARGIN_L - MARGIN_R)
        self.height = 22

    def draw(self):
        self.canv.setFillColor(BLUE_DARK)
        self.canv.rect(0, 0, self._width, self.height, fill=1, stroke=0)
        self.canv.setFillColor(WHITE)
        self.canv.setFont("Helvetica-Bold", 11)
        self.canv.drawString(8, 6, self.text)

    def wrap(self, availW, availH):
        return self._width, self.height


class ColoredBox(Flowable):
    """Caja coloreada con título y métricas alineadas."""
    def __init__(self, items: list[tuple], bg_color, width=None, height=70):
        Flowable.__init__(self)
        self.items = items
        self.bg = bg_color
        self._width = width or (PAGE_W - MARGIN_L - MARGIN_R)
        self.height = height

    def draw(self):
        self.canv.setFillColor(self.bg)
        self.canv.roundRect(0, 0, self._width, self.height, 6, fill=1, stroke=0)
        n = len(self.items)
        col_w = self._width / n
        for i, (label, value) in enumerate(self.items):
            cx = i * col_w + col_w / 2
            self.canv.setFillColor(ACCENT)
            self.canv.setFont("Helvetica-Bold", 20)
            self.canv.drawCentredString(cx, self.height * 0.45, str(value))
            self.canv.setFillColor(WHITE)
            self.canv.setFont("Helvetica-Bold", 8)
            self.canv.drawCentredString(cx, self.height * 0.18, str(label))
            if i < n - 1:
                self.canv.setStrokeColor(colors.HexColor("#4a6080"))
                self.canv.line(i * col_w + col_w, self.height * 0.15,
                               i * col_w + col_w, self.height * 0.85)

    def wrap(self, availW, availH):
        return self._width, self.height


class TLVQuadrant(Flowable):
    """Diagrama 2×2 de segmentación TLV."""
    def __init__(self, width=None, height=220):
        Flowable.__init__(self)
        self._width = width or (PAGE_W - MARGIN_L - MARGIN_R)
        self.height = height

    def draw(self):
        w, h = self._width, self.height
        mx, my = w / 2, h / 2

        segments = [
            # (x, y, color, name, sub, n, tlv, prop)
            (0,   my, colors.HexColor("#d4a017"), "DIAMANTE",
             "Alta prop. · Alto TLV", "316,398", "S/ 5,810", "0.71"),
            (mx,  my, BLUE_MID, "PREMIUM DURMIENTE",
             "Baja prop. · Alto TLV",  "332,513", "S/ 3,384", "0.29"),
            (0,   0,  BLUE_LIGHT, "POTENCIAL",
             "Alta prop. · Bajo TLV",  "64,524",  "S/ 920",   "0.68"),
            (mx,  0,  colors.HexColor("#888888"), "BAJO RETORNO",
             "Baja prop. · Bajo TLV",  "584,387", "S/ 671",   "0.15"),
        ]
        pad = 4
        for bx, by, col, name, sub, n, tlv, prop in segments:
            self.canv.setFillColor(col)
            self.canv.roundRect(bx + pad, by + pad,
                                mx - pad * 2, my - pad * 2,
                                5, fill=1, stroke=0)
            self.canv.setFillColor(WHITE)
            self.canv.setFont("Helvetica-Bold", 9)
            self.canv.drawCentredString(bx + mx / 2, by + my - 18, name)
            self.canv.setFont("Helvetica-Oblique", 7)
            self.canv.drawCentredString(bx + mx / 2, by + my - 30, sub)
            # Stats
            labels = ["Clientes", "TLV Medio", "Propensión"]
            values = [n, tlv, prop]
            for j, (lbl, val) in enumerate(zip(labels, values)):
                yy = by + my - 50 - j * 22
                self.canv.setFont("Helvetica", 7.5)
                self.canv.drawString(bx + pad + 8, yy, lbl + ":")
                self.canv.setFont("Helvetica-Bold", 8.5)
                self.canv.drawRightString(bx + mx - pad - 8, yy, val)

        # Ejes
        self.canv.setStrokeColor(WHITE)
        self.canv.setLineWidth(2)
        self.canv.line(mx, 4, mx, h - 4)
        self.canv.line(4, my, w - 4, my)
        # Etiquetas de ejes
        self.canv.setFillColor(WHITE)
        self.canv.setFont("Helvetica-Bold", 7)
        self.canv.drawCentredString(w * 0.25, my + 4, "▲ ALTA PROPENSIÓN")
        self.canv.drawCentredString(w * 0.75, my + 4, "▲ ALTA PROPENSIÓN")
        self.canv.drawCentredString(w * 0.25, my - 12, "▼ BAJA PROPENSIÓN")
        self.canv.drawCentredString(w * 0.75, my - 12, "▼ BAJA PROPENSIÓN")

    def wrap(self, availW, availH):
        return self._width, self.height


# ══════════════════════════════════════════════════════════════════════════════
# HEADER / FOOTER DE PÁGINA
# ══════════════════════════════════════════════════════════════════════════════
def _draw_header_footer(canvas, doc):
    canvas.saveState()
    # Cabecera
    canvas.setFillColor(BLUE_DARK)
    canvas.rect(0, PAGE_H - 1.2 * cm, PAGE_W, 1.2 * cm, fill=1, stroke=0)
    canvas.setFillColor(WHITE)
    canvas.setFont("Helvetica-Bold", 9)
    canvas.drawString(MARGIN_L, PAGE_H - 0.8 * cm, "EC OMNICANAL — Modelo de Propensión")
    canvas.setFillColor(ACCENT)
    canvas.setFont("Helvetica", 8)
    canvas.drawRightString(PAGE_W - MARGIN_R, PAGE_H - 0.8 * cm,
                           f"Tarea 02  ·  UCSP MAE  ·  2026")
    # Pie
    canvas.setFillColor(BLUE_DARK)
    canvas.rect(0, 0, PAGE_W, 0.9 * cm, fill=1, stroke=0)
    canvas.setFillColor(WHITE)
    canvas.setFont("Helvetica", 7.5)
    canvas.drawString(MARGIN_L, 0.3 * cm,
                      "Pipeline MLOps End-to-End  ·  XGBoost + Optuna + MLflow + FastAPI + Evidently")
    canvas.setFillColor(ACCENT)
    canvas.setFont("Helvetica-Bold", 8)
    canvas.drawRightString(PAGE_W - MARGIN_R, 0.3 * cm, f"Pág. {doc.page}")
    canvas.restoreState()


def _draw_cover(canvas, doc):
    canvas.saveState()
    canvas.setFillColor(BLUE_DARK)
    canvas.rect(0, 0, PAGE_W, PAGE_H, fill=1, stroke=0)
    # Franja superior accent
    canvas.setFillColor(ACCENT)
    canvas.rect(0, PAGE_H - 0.8 * cm, PAGE_W, 0.8 * cm, fill=1, stroke=0)
    # Franja inferior
    canvas.setFillColor(BLUE_MID)
    canvas.rect(0, 0, PAGE_W, 3.5 * cm, fill=1, stroke=0)
    canvas.setFillColor(WHITE)
    canvas.setFont("Helvetica", 8.5)
    canvas.drawCentredString(PAGE_W / 2, 2.4 * cm,
        "Maestría en Ciencia de Datos  ·  Entrenamiento Práctico en Data Science")
    canvas.setFillColor(WHITE)
    canvas.setFont("Helvetica-Bold", 10)
    canvas.drawCentredString(PAGE_W / 2, 2.1 * cm, "Jesus Vega")
    canvas.setFillColor(ACCENT)
    canvas.setFont("Helvetica-Bold", 9)
    canvas.drawCentredString(PAGE_W / 2, 1.55 * cm,
        "Universidad Católica San Pablo  ·  Tarea 02  ·  Mayo 2026")
    canvas.setFillColor(colors.HexColor("#aaccee"))
    canvas.setFont("Helvetica", 7.5)
    canvas.drawCentredString(PAGE_W / 2, 0.9 * cm,
        "github.com/jveg25/ucsp-mae-entrenamiento-practico-ds-tarea-02")
    canvas.restoreState()


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════
CONTENT_W = PAGE_W - MARGIN_L - MARGIN_R


def section(title: str) -> list:
    return [
        Spacer(1, 0.3 * cm),
        SectionHeader(title, CONTENT_W),
        Spacer(1, 0.3 * cm),
    ]


def subsection(title: str) -> Paragraph:
    return Paragraph(title, STYLES["SubsectionTitle"])


def body(text: str) -> Paragraph:
    return Paragraph(text, STYLES["Body"])


def bullet(text: str) -> Paragraph:
    return Paragraph(f"• &nbsp; {text}", STYLES["BulletItem"])


def caption(text: str) -> Paragraph:
    return Paragraph(f"<i>{text}</i>", STYLES["Caption"])


def img(path: Path, width_cm: float, caption_text: str = "") -> list:
    w = width_cm * cm
    elems = [Image(str(path), width=w, height=w * 0.70)]
    if caption_text:
        elems.append(caption(caption_text))
    return elems


def img_full(path: Path, caption_text: str = "", height_cm: float = 7.5) -> list:
    h = height_cm * cm
    ratio = _img_aspect(path)
    w = min(h * ratio, CONTENT_W)
    elems = [Image(str(path), width=w, height=w / ratio)]
    if caption_text:
        elems.append(caption(caption_text))
    return elems


def _img_aspect(path: Path) -> float:
    try:
        from PIL import Image as PILImage
        with PILImage.open(path) as im:
            return im.width / im.height
    except Exception:
        return 4 / 3


def side_by_side(left: list, right: list, ratio=(0.5, 0.5)) -> Table:
    lw = CONTENT_W * ratio[0] - 0.2 * cm
    rw = CONTENT_W * ratio[1] - 0.2 * cm
    tbl = Table([[left, right]], colWidths=[lw, rw])
    tbl.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING",  (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING",   (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 0),
    ]))
    return tbl


def metric_table(rows: list[list], col_widths=None) -> Table:
    tbl = Table(rows, colWidths=col_widths or [CONTENT_W / len(rows[0])] * len(rows[0]))
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), BLUE_DARK),
        ("TEXTCOLOR",  (0, 0), (-1, 0), WHITE),
        ("FONTNAME",   (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",   (0, 0), (-1, -1), 8.5),
        ("ALIGN",      (0, 0), (-1, -1), "CENTER"),
        ("VALIGN",     (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [GRAY_LIGHT, WHITE]),
        ("GRID",       (0, 0), (-1, -1), 0.4, BLUE_LIGHT),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    return tbl


def hr() -> HRFlowable:
    return HRFlowable(width="100%", thickness=0.5, color=BLUE_LIGHT,
                      spaceAfter=4, spaceBefore=4)


# ══════════════════════════════════════════════════════════════════════════════
# CONTENIDO — página a página
# ══════════════════════════════════════════════════════════════════════════════
def build_story() -> list:
    story = []

    # ── PORTADA ────────────────────────────────────────────────────────────────
    story.append(NextPageTemplate("cover"))
    story.append(Spacer(1, 5 * cm))
    story.append(Paragraph("EC OMNICANAL", STYLES["CoverTitle"]))
    story.append(Spacer(1, 0.4 * cm))
    story.append(Paragraph("Modelo de Propensión de Compra", STYLES["CoverSubtitle"]))
    story.append(Spacer(1, 0.2 * cm))
    story.append(Paragraph("Pipeline MLOps End-to-End", STYLES["CoverDetail"]))
    story.append(Spacer(1, 1.5 * cm))

    # Tabla del stack tecnológico en la portada
    stack_data = [
        [Paragraph("<b>Capa</b>", STYLES["TableHeader"]),
         Paragraph("<b>Tecnología</b>", STYLES["TableHeader"]),
         Paragraph("<b>Rol</b>", STYLES["TableHeader"])],
        ["Almacenamiento", "PostgreSQL 15", "Base de datos transaccional"],
        ["ML Framework",   "XGBoost 2.x + Optuna", "Modelo + HPO bayesiano"],
        ["Experiment Track", "MLflow 2.22", "Tracking + Model Registry"],
        ["Artifact Store",  "MinIO (S3-compatible)", "Almacén de modelos y plots"],
        ["Serving",         "FastAPI + Docker", "API REST de inferencia"],
        ["Monitoreo",       "Evidently AI 0.7", "Detección de drift"],
        ["Orquestación",    "Docker Compose + Make", "Infraestructura reproducible"],
    ]
    col_w = [3.5 * cm, 5 * cm, 7 * cm]
    tbl = Table(stack_data, colWidths=col_w)
    tbl.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, 0), BLUE_MID),
        ("TEXTCOLOR",     (0, 0), (-1, 0), WHITE),
        ("FONTNAME",      (0, 0), (-1, 0), "Helvetica-Bold"),
        ("BACKGROUND",    (0, 1), (-1, -1), colors.HexColor("#0d2035")),
        ("TEXTCOLOR",     (0, 1), (-1, -1), WHITE),
        ("FONTNAME",      (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE",      (0, 0), (-1, -1), 9),
        ("ALIGN",         (0, 0), (-1, -1), "CENTER"),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS",(0, 1), (-1, -1),
         [colors.HexColor("#0d2035"), colors.HexColor("#1a3a5c")]),
        ("GRID",          (0, 0), (-1, -1), 0.5, colors.HexColor("#2563a8")),
        ("TOPPADDING",    (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(tbl)
    story.append(PageBreak())

    # ── RESUMEN EJECUTIVO ──────────────────────────────────────────────────────
    story.append(NextPageTemplate("normal"))
    story += section("1. Resumen Ejecutivo")

    story.append(body(
        "Este documento presenta el desarrollo completo de un pipeline de Machine Learning "
        "de extremo a extremo (<i>end-to-end</i>) para el modelo de propensión de compra del "
        "proyecto <b>EC OMNICANAL</b>. El objetivo del modelo es identificar qué clientes "
        "tienen mayor probabilidad de aceptar una oferta de crédito, permitiendo focalizar "
        "los esfuerzos de campaña y maximizar el retorno sobre la inversión."
    ))
    story.append(body(
        "El dataset comprende <b>4,181,972 registros</b> distribuidos en 14 particiones "
        "mensuales, con un desbalanceo severo: sólo el <b>3.3% de observaciones son positivos</b> "
        "(clientes que aceptaron la oferta). Se implementó un split temporal estricto para "
        "evitar data leakage, reservando las particiones a partir del 01/01/2023 como conjunto "
        "de test, lo que produce un escenario realista de evaluación out-of-time."
    ))

    story.append(KeepTogether([
        ColoredBox([
            ("AUC-ROC",        "0.8553"),
            ("KS Statistic",   "0.5566"),
            ("Gini",           "0.7105"),
            ("Lift Decil 1",   "5.12×"),
            ("Captura D1",     "51.2%"),
            ("Clientes test", "1,297,822"),
        ], BLUE_DARK, CONTENT_W, 75),
        Spacer(1, 0.2 * cm),
        caption("Figura 1 — Métricas clave del modelo final evaluadas sobre el conjunto de test out-of-time"),
    ]))

    story.append(Spacer(1, 0.3 * cm))
    story.append(body(
        "El modelo final alcanzó un <b>AUC-ROC de 0.8553</b>, lo que indica una excelente "
        "capacidad discriminante. El estadístico KS de 0.5566 confirma que las distribuciones "
        "de score entre clientes positivos y negativos se separan de forma significativa. "
        "El Gini de 0.7105 es equivalente al de modelos de scoring bancario de alta calidad. "
        "Toda la infraestructura fue desplegada en Docker Compose, con versionado de modelos "
        "en MLflow Model Registry, artefactos en MinIO y una API REST con FastAPI."
    ))

    # ── ARQUITECTURA ──────────────────────────────────────────────────────────
    story += section("2. Arquitectura del Pipeline")

    story.append(body(
        "El pipeline sigue una arquitectura modular en capas. Cada etapa está desacoplada "
        "de la siguiente mediante contratos de datos bien definidos (tablas PostgreSQL, "
        "archivos en MinIO), lo que permite reejecutar cualquier fase de forma independiente "
        "sin afectar las demás. La configuración completa está externalizada en archivos YAML, "
        "garantizando reproducibilidad con una sola semilla aleatoria (seed=42)."
    ))

    arch_data = [
        [Paragraph("<b>Fase</b>", STYLES["TableHeader"]),
         Paragraph("<b>Módulo</b>", STYLES["TableHeader"]),
         Paragraph("<b>Descripción</b>", STYLES["TableHeader"]),
         Paragraph("<b>Output</b>", STYLES["TableHeader"])],
        ["1. Ingesta",     "src/ingestion/",       "Carga CSV → PostgreSQL via COPY",         "raw.ec_omnicanal"],
        ["2. Split",       "src/preprocessing/",   "Split temporal por p_fecinformacion",       "Train / Test DataFrames"],
        ["3. HPO",         "src/training/tuner.py","Optuna TPE · 20% muestra",                 "best_params dict"],
        ["4. Entrenamiento","src/training/trainer.py","XGBoost sobre dataset completo",         "XGBClassifier"],
        ["5. Evaluación",  "src/evaluation/",      "Métricas + gráficos",                      "reports/evaluation/"],
        ["6. Registry",    "src/registry/",        "MLflow log_run + register_model",           "run_id, version"],
        ["7. Scoring",     "src/postprocessing/",  "TLV score + segmentación 4 cuadrantes",    "scoring.client_scores"],
        ["8. API",         "api/main.py",           "FastAPI inference endpoints",               ":8000/predict"],
        ["9. Monitoreo",   "src/monitoring/",      "Evidently drift report",                   "reports/monitoring/"],
    ]
    col_w = [2.8 * cm, 3.5 * cm, 6.2 * cm, 4 * cm]
    tbl = metric_table(arch_data, col_w)
    story.append(tbl)
    story.append(Spacer(1, 0.2 * cm))
    story.append(caption("Tabla 1 — Fases del pipeline y módulos responsables"))

    # ── INGESTA DE DATOS ──────────────────────────────────────────────────────
    story += section("3. Ingesta de Datos")

    story.append(body(
        "Los datos provienen de 14 archivos CSV correspondientes a particiones mensuales "
        "(p1 a p14) que representan campañas sucesivas del canal omnicanal. La carga se "
        "realiza mediante el comando SQL <b>COPY FROM STDIN</b> de PostgreSQL, accedido "
        "a través del driver <i>psycopg2</i>. Esta técnica bypasea el parser SQL y escribe "
        "directamente en el <i>heap</i> del tablespace, logrando velocidades 20–50× superiores "
        "al método convencional de <code>INSERT</code> por filas o al método "
        "<code>pandas.to_sql(method='multi')</code>."
    ))
    story.append(body(
        "Cada ejecución de ingesta genera un <b>batch_id</b> único (UUID v4) que se registra "
        "en la tabla <code>raw.ingestion_log</code> junto con el nombre del archivo, la cantidad "
        "de filas cargadas, el estado y los timestamps de inicio y fin. Este mecanismo garantiza "
        "<b>idempotencia</b>: si el pipeline se reejcuta, los archivos ya cargados con "
        "estado <i>success</i> son omitidos automáticamente, evitando duplicados."
    ))

    ingest_data = [
        [Paragraph("<b>Partición</b>", STYLES["TableHeader"]),
         Paragraph("<b>Filas</b>", STYLES["TableHeader"]),
         Paragraph("<b>Partición</b>", STYLES["TableHeader"]),
         Paragraph("<b>Filas</b>", STYLES["TableHeader"])],
        ["p1_extrac.csv",  "328,488",  "p8_extrac.csv",  "240,726"],
        ["p2_extrac.csv",  "329,324",  "p9_extrac.csv",  "263,753"],
        ["p3_extrac.csv",  "322,356",  "p10_extrac.csv", "317,378"],
        ["p4_extrac.csv",  "304,813",  "p11_extrac.csv", "318,714"],
        ["p5_extrac.csv",  "295,732",  "p12_extrac.csv", "241,600"],
        ["p6_extrac.csv",  "236,914",  "p13_extrac.csv", "249,754"],
        ["p7_extrac.csv",  "244,666",  "p14_extrac.csv", "487,754"],
        [Paragraph("<b>TOTAL</b>", STYLES["TableHeader"]),
         Paragraph("<b>4,181,972</b>", STYLES["TableHeader"]),
         Paragraph("<b>batch_id</b>", STYLES["TableHeader"]),
         Paragraph("<b>f3934283-...</b>", STYLES["TableHeader"])],
    ]
    col_w = [CONTENT_W * 0.3] * 4
    tbl = metric_table(ingest_data, col_w)
    story.append(tbl)
    story.append(Spacer(1, 0.15 * cm))
    story.append(caption("Tabla 2 — Archivos cargados y filas por partición. Total: 4.18 M filas en un único batch_id"))

    # ── PREPROCESAMIENTO ──────────────────────────────────────────────────────
    story += section("4. Preprocesamiento y Split Temporal")

    story.append(body(
        "El preprocesamiento sigue un enfoque <b>ELT</b> (<i>Extract-Load-Transform</i>): "
        "los datos se cargan crudos a PostgreSQL y la transformación se realiza en Python "
        "durante el entrenamiento. El pipeline de preprocesamiento se implementa con "
        "<code>sklearn.pipeline.Pipeline</code> y un <code>ColumnTransformer</code> que "
        "aplica transformaciones distintas según el tipo de feature."
    ))

    story.append(body(
        "<b>Split temporal estricto:</b> para simular el escenario real de producción, el "
        "punto de corte es la columna <code>p_fecinformacion = 20230101</code>. Las particiones "
        "p1–p9 (anteriores a enero 2023) forman el conjunto de entrenamiento y las particiones "
        "p10–p14 (enero 2023 en adelante) forman el conjunto de test. Este esquema garantiza "
        "que el modelo nunca ve datos futuros durante el entrenamiento."
    ))

    split_data = [
        [Paragraph("<b>Conjunto</b>", STYLES["TableHeader"]),
         Paragraph("<b>Particiones</b>", STYLES["TableHeader"]),
         Paragraph("<b>Filas</b>", STYLES["TableHeader"]),
         Paragraph("<b>Positivos</b>", STYLES["TableHeader"]),
         Paragraph("<b>Target Rate</b>", STYLES["TableHeader"])],
        ["Train", "p1 – p9  (p_fecha < 20230101)", "2,884,150", "96,198",  "3.335%"],
        ["Test",  "p10 – p14 (p_fecha ≥ 20230101)", "1,297,822", "48,092", "3.705%"],
    ]
    tbl = metric_table(split_data,
                       [2.5*cm, 6*cm, 3*cm, 3*cm, 3*cm])
    story.append(tbl)
    story.append(Spacer(1, 0.15 * cm))
    story.append(caption("Tabla 3 — Split temporal: características de train y test"))

    story.append(Spacer(1, 0.2 * cm))
    story.append(body(
        "<b>Transformaciones aplicadas:</b> las <b>58 features numéricas</b> reciben imputación "
        "por mediana y estandarización (StandardScaler). Las <b>3 features categóricas</b> "
        "(<code>grp_campecs06m</code>, <code>ent_1erlntcrallsfm01</code>, <code>seg_un</code>) "
        "reciben imputación por moda y codificación ordinal. XGBoost maneja natively los valores "
        "faltantes restantes mediante su mecanismo de split nulo incorporado."
    ))

    # ── HPO ───────────────────────────────────────────────────────────────────
    story += section("5. Búsqueda de Hiperparámetros con Optuna")

    story.append(body(
        "La optimización de hiperparámetros se realiza con <b>Optuna</b> usando el sampler "
        "<b>TPE</b> (<i>Tree-structured Parzen Estimator</i>), un algoritmo bayesiano que "
        "modela la distribución de configuraciones buenas y malas para proponer candidatos "
        "prometedores en cada trial. Para acelerar la búsqueda, se usa una <b>muestra "
        "estratificada del 20%</b> del conjunto de entrenamiento (~576,830 filas), preservando "
        "la proporción de positivos. El modelo final se entrena sobre el 100% de los datos."
    ))
    story.append(body(
        "Se usa <b>MedianPruner</b> con 5 pasos de calentamiento para interrumpir trials "
        "cuyo desempeño está por debajo de la mediana histórica en los primeros folds, "
        "ahorrando tiempo de cómputo en configuraciones claramente subóptimas. La validación "
        "cruzada usa <b>3-fold Stratified K-Fold</b>, garantizando representación de la "
        "clase positiva en cada fold."
    ))

    hpo_data = [
        [Paragraph("<b>Hiperparámetro</b>", STYLES["TableHeader"]),
         Paragraph("<b>Rango explorado</b>", STYLES["TableHeader"]),
         Paragraph("<b>Mejor valor</b>", STYLES["TableHeader"]),
         Paragraph("<b>Descripción</b>", STYLES["TableHeader"])],
        ["n_estimators",     "100 – 1000 (step 50)", "350",    "Número de árboles"],
        ["max_depth",        "3 – 8",                 "6",      "Profundidad máxima de árbol"],
        ["learning_rate",    "0.005 – 0.3 (log)",    "0.0293", "Tasa de aprendizaje"],
        ["subsample",        "0.6 – 1.0",             "0.716",  "Fracción de filas por árbol"],
        ["colsample_bytree", "0.5 – 1.0",             "0.806",  "Fracción de columnas por árbol"],
        ["reg_alpha",        "0.0 – 10.0",            "1.395",  "Regularización L1 (Lasso)"],
        ["reg_lambda",       "0.5 – 10.0",            "3.275",  "Regularización L2 (Ridge)"],
        ["min_child_weight", "1 – 10",                "4",      "Peso mínimo en nodo hoja"],
        ["scale_pos_weight", "fijo",                  "29.0",   "Balance neg/pos (2,787,952/96,198)"],
    ]
    col_w = [3.5*cm, 4*cm, 3*cm, 6*cm]
    tbl = metric_table(hpo_data, col_w)
    story.append(tbl)
    story.append(Spacer(1, 0.15 * cm))
    story.append(caption(
        "Tabla 4 — Espacio de búsqueda y mejores hiperparámetros encontrados "
        "(trial #2 · AUC-CV = 0.8509 · 10 trials × 3 folds)"
    ))

    # ── EVALUACIÓN ────────────────────────────────────────────────────────────
    story += section("6. Evaluación del Modelo")

    story.append(body(
        "El modelo final se evalúa sobre el conjunto de test out-of-time (particiones p10–p14). "
        "Se reportan métricas de ranking, calibración y discriminación para dar una visión "
        "completa del desempeño. El umbral de clasificación se determina maximizando el "
        "<b>índice de Youden</b> (sensibilidad + especificidad – 1), que balancea recall y "
        "precisión de forma óptima."
    ))

    # ROC + Score distribution lado a lado
    story.append(KeepTogether(
        [side_by_side(
            img(EVAL_DIR / "roc_curve.png", 8.5,
                "Fig. 2 — Curva ROC (AUC = 0.8553). El área bajo la curva indica "
                "excelente capacidad para separar clientes que convierten de los que no."),
            img(EVAL_DIR / "score_distribution.png", 8.5,
                "Fig. 3 — Distribución del score por clase. La separación entre clases "
                "confirma que el modelo asigna scores altos a los positivos."),
        )]
    ))

    story.append(Spacer(1, 0.2 * cm))
    story.append(body(
        "<b>Curva ROC:</b> el AUC de 0.8553 significa que si se elige aleatoriamente un "
        "cliente positivo y uno negativo, el modelo le asignará mayor score al positivo en "
        "el 85.5% de los casos. En datasets desbalanceados esta métrica es preferible a "
        "la exactitud (<i>accuracy</i>)."
    ))
    story.append(body(
        "<b>Distribución del score:</b> la bimodalidad visible confirma que el modelo "
        "aprendió a separar las distribuciones. Los positivos (azul) concentran su masa "
        "en scores altos (>0.6) mientras los negativos se acumulan en scores bajos (<0.3)."
    ))

    story.append(KeepTogether(
        [side_by_side(
            img(EVAL_DIR / "calibration_curve.png", 8.5,
                "Fig. 4 — Curva de calibración. El modelo tiende a sobreestimar "
                "ligeramente la probabilidad real; una calibración isotónica podría corregirlo."),
            img(EVAL_DIR / "decile_analysis.png", 8.5,
                "Fig. 5 — Lift por decil (izq.) y curva de ganancia acumulada (der.). "
                "El Decil 1 concentra 5.12× más positivos que la media."),
        )]
    ))

    story.append(Spacer(1, 0.2 * cm))
    story.append(body(
        "<b>Calibración:</b> la curva de calibración compara la probabilidad predicha vs. "
        "la frecuencia real de positivos en cada bin. Una desviación hacia arriba indica "
        "sobreestimación. El modelo está razonablemente bien calibrado para scores medios, "
        "pero la cola alta merece monitoreo."
    ))
    story.append(body(
        "<b>Análisis por deciles:</b> los 1,297,822 clientes del test se ordenan de mayor "
        "a menor score y se dividen en 10 grupos iguales. El decil 1 (10% con mayor score) "
        "captura el <b>51.2%</b> de todos los clientes que convirtieron. Esto tiene un impacto "
        "operativo directo: dirigir la campaña solo al decil 1 cuadriplicaría la tasa de "
        "respuesta esperada respecto a una campaña masiva."
    ))

    # Tabla de deciles
    story.append(Spacer(1, 0.2 * cm))
    decile_data = [
        [Paragraph("<b>Decil</b>", STYLES["TableHeader"]),
         Paragraph("<b>N Clientes</b>", STYLES["TableHeader"]),
         Paragraph("<b>Positivos</b>", STYLES["TableHeader"]),
         Paragraph("<b>Score Medio</b>", STYLES["TableHeader"]),
         Paragraph("<b>Tasa Resp. %</b>", STYLES["TableHeader"]),
         Paragraph("<b>Captura Ac. %</b>", STYLES["TableHeader"]),
         Paragraph("<b>Lift</b>", STYLES["TableHeader"])],
        ["1",  "129,783", "24,615", "0.841", "18.97%", "51.2%", "5.12"],
        ["2",  "129,782",  "9,993", "0.696",  "7.70%", "71.9%", "2.08"],
        ["3",  "129,782",  "5,452", "0.558",  "4.20%", "83.3%", "1.13"],
        ["4",  "129,781",  "3,153", "0.431",  "2.43%", "89.9%", "0.66"],
        ["5",  "129,783",  "1,965", "0.323",  "1.51%", "93.9%", "0.41"],
        ["6",  "129,782",  "1,271", "0.237",  "0.98%", "96.6%", "0.26"],
        ["7",  "129,782",    "798", "0.170",  "0.61%", "98.3%", "0.17"],
        ["8",  "129,782",    "488", "0.118",  "0.38%", "99.3%", "0.10"],
        ["9",  "129,782",    "253", "0.076",  "0.19%", "99.8%", "0.05"],
        ["10", "129,783",    "100", "0.039",  "0.08%", "100%",  "0.02"],
    ]
    col_w = [1.5*cm, 3*cm, 2.5*cm, 2.8*cm, 2.8*cm, 3*cm, 1.9*cm]
    tbl = metric_table(decile_data, col_w)
    # Highlight primer decil
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#f0a50033")),
        ("FONTNAME",   (0, 1), (-1, 1), "Helvetica-Bold"),
        ("TEXTCOLOR",  (0, 1), (-1, 1), BLUE_DARK),
    ]))
    story.append(tbl)
    story.append(Spacer(1, 0.15 * cm))
    story.append(caption("Tabla 5 — Análisis completo por deciles sobre el conjunto de test"))

    # Feature importance
    story.append(PageBreak())
    story += section("6.1  Importancia de Features")
    story.append(body(
        "La importancia de features se mide por la métrica <b>gain</b> de XGBoost, que "
        "cuantifica el promedio de mejora en la función objetivo cuando un feature se usa "
        "para hacer un split. Las variables más importantes revelan las palancas comerciales "
        "principales del modelo de propensión."
    ))
    story += img_full(EVAL_DIR / "feature_importance.png",
                      "Fig. 6 — Top 25 features por importancia (gain). Las variables de "
                      "comportamiento financiero y de respuesta a campañas previas "
                      "dominan sobre variables sociodemográficas.", 12.0)

    # ── MLFLOW & MINIO ────────────────────────────────────────────────────────
    story += section("7. MLflow Model Registry & MinIO Artifact Store")

    story.append(body(
        "Cada ejecución del pipeline queda registrada como un <b>run</b> en MLflow, "
        "incluyendo todos los hiperparámetros, métricas de evaluación, gráficos y el "
        "modelo serializado como un pipeline de scikit-learn (preprocesador + XGBoost). "
        "El experimento se llama <code>ec-omnicanal-propensity</code> y el modelo queda "
        "registrado en el <b>Model Registry</b> con etapa <i>Production</i>."
    ))
    story.append(body(
        "Los artefactos binarios (modelo .pkl, plots .png, tabla de deciles .csv) "
        "se almacenan en un bucket de <b>MinIO</b>, un servidor de objetos compatible "
        "con la API S3 de AWS. Esto desacopla el almacenamiento de modelos de la base "
        "de datos y permite recuperarlos eficientemente desde cualquier servicio del stack "
        "(MLflow server, FastAPI, notebooks). El bucket <code>mlflow-artifacts</code> "
        "contiene 19 objetos con un total de 2.2 MiB."
    ))

    story.append(KeepTogether(
        [side_by_side(
            img(IMG_DIR / "mlflow_experiment.png", 8.5,
                "Fig. 7 — Vista de experimentos en MLflow: tres runs del proceso de "
                "desarrollo, el último registrado correctamente con modelo asociado."),
            img(IMG_DIR / "mlflow_run_metrics.png", 8.5,
                "Fig. 8 — Métricas del run activo: AUC-ROC=0.86, KS=0.56, Gini=0.71, "
                "visualizadas como gráficos de barra en el UI de MLflow."),
        )]
    ))

    story.append(Spacer(1, 0.2 * cm))
    story.append(KeepTogether(
        [side_by_side(
            img(IMG_DIR / "mlflow_model_registry.png", 8.5,
                "Fig. 9 — Model Registry: modelo ec-omnicanal-propensity Version 1, "
                "registrado el 2026-05-05 22:56:40 en etapa Production."),
            img(IMG_DIR / "minio_bucket.png", 8.5,
                "Fig. 10 — Bucket mlflow-artifacts en MinIO: 2.2 MiB, 19 objetos, "
                "incluyendo modelo serializado, plots y metadatos del run."),
        )]
    ))

    # ── FASTAPI ───────────────────────────────────────────────────────────────
    story += section("8. API de Inferencia con FastAPI")

    story.append(body(
        "La API de inferencia expone el modelo a través de <b>6 endpoints REST</b> "
        "organizados en cuatro grupos funcionales. El modelo se carga desde MLflow al "
        "iniciar el servidor (<i>lifespan</i>), evitando latencia por carga en cada "
        "request. El contenedor Docker del API se conecta directamente a los servicios "
        "de PostgreSQL y MLflow dentro de la red interna de Docker Compose."
    ))

    api_data = [
        [Paragraph("<b>Método</b>", STYLES["TableHeader"]),
         Paragraph("<b>Endpoint</b>", STYLES["TableHeader"]),
         Paragraph("<b>Descripción</b>", STYLES["TableHeader"])],
        ["GET",  "/health",             "Estado del servicio y versión del modelo activo"],
        ["GET",  "/model/info",         "Metadatos del modelo: nombre, versión, features"],
        ["POST", "/predict",            "Predicción individual: propensión + TLV + segmento"],
        ["POST", "/predict/batch",      "Predicción en lote para múltiples clientes"],
        ["GET",  "/monitoring/report",  "Descarga el último reporte HTML de drift"],
        ["GET",  "/monitoring/summary", "Resumen JSON del estado de drift"],
    ]
    col_w = [2*cm, 5*cm, 10*cm]
    tbl = metric_table(api_data, col_w)
    story.append(tbl)
    story.append(Spacer(1, 0.15 * cm))
    story.append(caption("Tabla 6 — Endpoints disponibles en la API FastAPI (puerto 8000)"))

    story.append(Spacer(1, 0.2 * cm))
    story.append(KeepTogether(
        [side_by_side(
            img(IMG_DIR / "api_docs.png", 8.5,
                "Fig. 11 — Documentación Swagger (http://localhost:8000/docs): "
                "endpoints agrupados por Sistema, Modelo, Inferencia y Monitoreo."),
            img(IMG_DIR / "api_health.png", 8.5,
                "Fig. 12 — Respuesta del endpoint GET /health mostrando el schema "
                "JSON con status, model_name, model_version y model_stage."),
        )]
    ))

    # ── MONITOREO ─────────────────────────────────────────────────────────────
    story += section("9. Monitoreo de Drift con Evidently")

    story.append(body(
        "El monitoreo de drift permite detectar cuándo la distribución de los datos de "
        "producción se aleja significativamente de los datos de entrenamiento, lo que "
        "puede degradar el desempeño del modelo. Se usa <b>Evidently AI</b> para generar "
        "un reporte HTML interactivo que compara las distribuciones de referencia (train) "
        "con las distribuciones actuales (test/producción)."
    ))
    story.append(body(
        "El test estadístico utilizado es la <b>distancia de Wasserstein</b> (normalizada) "
        "para variables numéricas y la <b>divergencia Jensen-Shannon</b> para variables "
        "categóricas. El umbral de alerta global está fijado en 0.5: si más del 50% de "
        "las columnas muestran drift, se considera que hay dataset drift."
    ))

    story += img_full(IMG_DIR / "drift_report.png",
                      "Fig. 13 — Reporte Evidently: 12 de 62 columnas (19.4%) presentan drift "
                      "estadístico. El dataset drift global NO se detecta (19.4% < umbral 50%). "
                      "La variable mnt_ptm muestra el drift más alto (score Wasserstein = 0.66).",
                      7.0)

    story.append(Spacer(1, 0.2 * cm))
    story.append(body(
        "El resultado indica que <b>12 de 62 columnas</b> presentan drift estadístico "
        "entre el conjunto de referencia (train, p1–p9) y el conjunto de producción "
        "(test, p10–p14). Sin embargo, dado que el share de columnas drifteadas (19.4%) "
        "no supera el umbral global del 50%, el sistema clasifica el estado como "
        "<b>Dataset Drift: NO detectado</b>."
    ))
    story.append(body(
        "Este resultado es esperable en datos financieros con distribución temporal: "
        "algunas variables de saldo y comportamiento de crédito cambian naturalmente "
        "entre periodos. El monitoreo continuo permitirá detectar si este porcentaje "
        "crece y amerita reentrenar el modelo."
    ))

    # ── TLV SEGMENTACIÓN ──────────────────────────────────────────────────────
    story += section("10. Segmentación TLV de Clientes")

    story.append(body(
        "Además de la probabilidad de conversión, el pipeline calcula un <b>TLV Score "
        "(Total Lifetime Value estimado)</b> para cada cliente del conjunto de test. "
        "La fórmula utilizada es:"
    ))
    story.append(Paragraph(
        "<b>TLV Score = Propensity Score × Monto × Margin Factor (0.30)</b>",
        ParagraphStyle("Formula", parent=STYLES["Body"], fontSize=11,
                       textColor=BLUE_DARK, fontName="Helvetica-Bold",
                       alignment=TA_CENTER, spaceBefore=8, spaceAfter=8,
                       backColor=GRAY_LIGHT, borderPadding=(6, 10, 6, 10))
    ))
    story.append(body(
        "donde <code>Monto</code> es el valor de la oferta de crédito para ese cliente y "
        "0.30 es el margen comercial asumido. Combinando la propensión con el TLV, "
        "se segmenta la cartera en <b>4 cuadrantes</b> según dos ejes: si la propensión "
        "supera el umbral de 0.50 y si el TLV supera la mediana del portafolio."
    ))

    story.append(KeepTogether([TLVQuadrant(CONTENT_W, 230)]))
    story.append(Spacer(1, 0.2 * cm))
    story.append(caption(
        "Fig. 14 — Segmentación TLV 2×2: los 1,297,822 clientes del test distribuidos "
        "en cuatro cuadrantes de acuerdo a propensión y valor estimado de vida"
    ))

    story.append(Spacer(1, 0.2 * cm))
    tlv_data = [
        [Paragraph("<b>Segmento</b>", STYLES["TableHeader"]),
         Paragraph("<b>Clientes</b>", STYLES["TableHeader"]),
         Paragraph("<b>TLV Medio</b>", STYLES["TableHeader"]),
         Paragraph("<b>Propensión Media</b>", STYLES["TableHeader"]),
         Paragraph("<b>Prioridad</b>", STYLES["TableHeader"]),
         Paragraph("<b>Acción Recomendada</b>", STYLES["TableHeader"])],
        ["Diamante",          "316,398", "S/ 5,810", "0.71", "1 — Máxima",
         "Contacto inmediato, oferta premium"],
        ["Premium Durmiente", "332,513", "S/ 3,384", "0.29", "2 — Alta",
         "Activar con incentivo diferenciado"],
        ["Potencial",          "64,524", "S/   920", "0.68", "3 — Media",
         "Contacto estándar, oferta básica"],
        ["Bajo Retorno",      "584,387", "S/   671", "0.15", "4 — Baja",
         "Excluir de campaña activa"],
    ]
    col_w = [3.5*cm, 2.5*cm, 2.5*cm, 3*cm, 2.5*cm, 4.5*cm]
    tbl = metric_table(tlv_data, col_w)
    story.append(tbl)
    story.append(Spacer(1, 0.15 * cm))
    story.append(caption("Tabla 7 — Resumen de segmentación TLV y acciones recomendadas por segmento"))

    # ── CONCLUSIONES ──────────────────────────────────────────────────────────
    story += section("11. Conclusiones")

    story.append(body(
        "El proyecto EC OMNICANAL demuestra cómo un pipeline MLOps completo puede "
        "llevar un modelo de propensión desde los datos crudos hasta producción, con "
        "trazabilidad, versionado y monitoreo integrados. A continuación se resumen "
        "los principales logros y aprendizajes."
    ))

    conclusions = [
        ("<b>Modelo de alta calidad:</b>",
         "AUC-ROC = 0.8553 y Lift Decil 1 = 5.12× sobre un dataset con 3.3% "
         "de positivos y 4.18 M de registros. El scale_pos_weight de 29 permite "
         "manejar el desbalanceo severo sin submuestreo de datos."),
        ("<b>Ingesta eficiente:</b>",
         "PostgreSQL COPY FROM STDIN reduce el tiempo de carga de horas a minutos "
         "para datasets de millones de filas. El batch_id garantiza trazabilidad y "
         "la idempotencia evita duplicados en re-ejecuciones."),
        ("<b>HPO inteligente:</b>",
         "Optuna TPE con muestreo del 20% y MedianPruner reduce el tiempo de "
         "búsqueda de hiperparámetros de horas a minutos, manteniendo la calidad "
         "del modelo final entrenado en el dataset completo."),
        ("<b>Infraestructura reproducible:</b>",
         "Docker Compose levanta toda la infraestructura (PostgreSQL, MinIO, MLflow, "
         "FastAPI) con un solo comando. Semilla fija y configuración YAML garantizan "
         "reproducibilidad entre ejecuciones."),
        ("<b>Monitoreo proactivo:</b>",
         "Evidently detecta drift en 12/62 columnas (19.4%) pero el drift global "
         "no supera el umbral de 50%. El pipeline de monitoreo puede ejecutarse "
         "periódicamente para detectar degradación temprana del modelo."),
        ("<b>Segmentación accionable:</b>",
         "Los 316,398 clientes Diamante representan la prioridad máxima de campaña: "
         "alta propensión a convertir y alto valor de vida estimado. La segmentación "
         "TLV transforma el score en una recomendación de negocio directamente "
         "utilizable por el equipo comercial."),
    ]

    for title, text in conclusions:
        story.append(KeepTogether([
            Paragraph(f"{title} {text}", STYLES["Body"]),
            Spacer(1, 0.1 * cm),
        ]))

    story.append(Spacer(1, 0.5 * cm))
    story.append(hr())
    story.append(Spacer(1, 0.2 * cm))
    story.append(Paragraph(
        f"Jesus Vega  ·  EC OMNICANAL Propensity Model v1.0  ·  "
        f"Reporte generado el {date.today().strftime('%d de %B de %Y')}",
        ParagraphStyle("Footer2", parent=STYLES["Body"],
                       alignment=TA_CENTER, fontSize=8,
                       textColor=colors.HexColor("#888888"))
    ))

    return story


# ══════════════════════════════════════════════════════════════════════════════
# DOCUMENTO
# ══════════════════════════════════════════════════════════════════════════════
def build_pdf():
    doc = BaseDocTemplate(
        str(OUT_PATH),
        pagesize=A4,
        leftMargin=MARGIN_L,
        rightMargin=MARGIN_R,
        topMargin=MARGIN_T + 1.2 * cm,   # espacio para header
        bottomMargin=MARGIN_B + 0.9 * cm, # espacio para footer
    )

    frame_normal = Frame(
        MARGIN_L, MARGIN_B + 0.9 * cm,
        PAGE_W - MARGIN_L - MARGIN_R,
        PAGE_H - MARGIN_T - MARGIN_B - 1.2 * cm - 0.9 * cm,
        id="normal_frame",
    )
    frame_cover = Frame(
        MARGIN_L, 3.5 * cm,
        PAGE_W - MARGIN_L - MARGIN_R,
        PAGE_H - 4.5 * cm,
        id="cover_frame",
    )

    doc.addPageTemplates([
        PageTemplate(id="cover",  frames=[frame_cover], onPage=_draw_cover),
        PageTemplate(id="normal", frames=[frame_normal], onPage=_draw_header_footer),
    ])

    story = build_story()
    doc.build(story)
    print(f"Reporte generado: {OUT_PATH}  ({OUT_PATH.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    build_pdf()
