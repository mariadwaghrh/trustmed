# D:\Trustmed\src\ingestion.py
# =====================================================================
# TrustMed — Stage A: Ingestion (Section 3.4 of the proposal)
#
# الخطوات:
#   1) نقرأ النص من الـ PDF بترتيب القراءة الصحيح (عمودين)        -> extract_ordered_blocks
#   2) ننظف سطور الطباعة (Half Fold: 300 mm ...)                  -> is_artwork_line / clean_line
#   3) نلاقي عناوين الأقسام الستة، ونشيل الفهرس (In this leaflet)   -> find_section_headings
#   4) نقطع كل قسم chunks (200 توكن، تداخل 40)                      -> chunk_section_text_cleanly
#   5) نسجل لكل chunk: القسم، صفحة البداية والنهاية، تاريخ المراجعة
#   6) نطلع تقرير فحص لكل نشرة (ingestion_report.csv)
#
# التغيير عن النسخة القديمة (ليش):
#   - القديمة كانت تتلخبط بالفهرس: بنشرتين (Atorvastatin 2, Ramipril 2) كل
#     القسم 2 انحط تحت Section 6. هلأ الفهرس بينكشف وبينشال قبل التقسيم.
#   - القديمة كانت تعطي كل chunks القسم نفس رقم الصفحة (أول صفحة بالقسم).
#     هلأ كل chunk إله page و page_end الحقيقيين.
#   - تاريخ المراجعة بينقرأ من النشرة نفسها بدل ما يكون مكتوب باليد.
#   - النص اللي قبل القسم 1 (المقدمة) ما بيروح للـ index، بس بيتسجل بملف
#     (Section 3.4: "logged for manual inspection rather than discarded silently").
#
# تصليحات فحص الاستخراج (§3.4) على الـ 20 نشرة — كل وحدة لقيناها بصفحة حقيقية:
#   - الجداول بتنقرأ صف صف (Warfarin: جدول الأكل والشرب كان ينقرأ عمود عمود)
#   - العناوين العريضة بتقسم الصفحة لشرايح (Omeprazole: الـ header كان ينحشر بنص جملة)
#   - النص العمودي (أكواد المطبعة) بينشال (Paracetamol, Simvastatin)
#   - الـ header/footer المكرر بنفس المكان بكل الصفحات بينشال (جملة البروبوزل بالحرف)
#   - جدول توقيعات المطبعة بينشال (Phenoxymethylpenicillin)
#   - الكلمات القصيرة الحقيقية ("or", "it", "6)") ما عادت تنشال
#   - تعليمات استعمال البخاخ بعد القسم 6 بتاخد اسم "Instructions for use" (Salbutamol)
# =====================================================================
import sys
import os
import re
import csv
import json
import bisect
import pymupdf
from transformers import AutoTokenizer

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

try:
    from helpers.config import (
        RAW_DATA_DIR, PROCESSED_DIR, COLLECTION_NAME,
        EMBEDDING_MODEL_NAME, CHUNK_SIZE, CHUNK_OVERLAP, MAX_TOKEN_LIMIT
    )
except ImportError:
    from src.helpers.config import (
        RAW_DATA_DIR, PROCESSED_DIR, COLLECTION_NAME,
        EMBEDDING_MODEL_NAME, CHUNK_SIZE, CHUNK_OVERLAP, MAX_TOKEN_LIMIT
    )

# الـ tokenizer لازم يكون نفس تبع موديل الـ embedding (all-MiniLM-L6-v2)
# ملاحظة: شلنا تحميل موديل الـ embedding من هون، لأنه ما كان مستخدم بهاد الملف
# (الـ embedding بيصير بـ populate_postgres.py)، فكان بس بيبطّئ التشغيل.
print(f"🚀 Loading tokenizer ({EMBEDDING_MODEL_NAME})...")
tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL_NAME)


# =====================================================================
# 1) تنظيف سطور الطباعة (artwork / printer marks)
# =====================================================================
# هاي سطور بتكون بملف الطباعة مش بالنشرة نفسها، ولقيناها فعلاً بالـ chunks:
#   "Half Fold: 300 mm", "Black A/s: 130 x 600 mm", "150mm 150mm",
#   "Product Name Packaging Development ... Artist: 40397",
#   "Black Version: 08 Date & Time: 27.02.2025 ... Submission Code: N06739_u12"
# انتبهي: ما بنشيل أي "mm" — قياسات الحبة (مثلاً "9.70 mm length") معلومات حقيقية.
ARTWORK_INLINE = re.compile(
    r"half\s*fold\s*:?\s*\d+\s*mm"
    r"|black\s+a/s\s*:?\s*\d+\s*x\s*\d+\s*mm"
    r"|\b\d{2,4}\s?mm(?:\s+\d{2,4}\s?mm)+\b"
    # أكواد نسخة الطباعة اللي لقيناها جوا الجمل: "before you V040 have", "P1540397"
    r"|\bV0\d{2}\b|\bP15[0-9X]{5}\b"
    # مقاس ورقة الطباعة جوا جملة ("folded size 150 x 300 mm") — 3 خانات، فقياس الحبة ما بيتأثر
    r"|\b\d{3}\s*x\s*\d{3,4}\s*mm\b",
    re.IGNORECASE,
)
ARTWORK_LINE = re.compile(
    r"^(?:pharmacode.*|black|cyan|magenta|yellow|"
    r"\d{2,4}\s?mm|"
    r"(?:black\s+)?version\s*:.*|date\s*&\s*time.*|submission\s+code\s*:.*|"
    r"product\s+name.*|packaging\s+development.*|team\s+leader.*|dimensions\s+\d.*|"
    r"initiator.*|artist\s*:.*|additional\s+information\s*:.*|supersede\s+item\s+code.*|"
    # صندوق معلومات المطبعة (Ramipril 2): "Component", "Item Code", "No. of Colours : 01", "Sign / Date"
    r"component|item\s+code.*|no\.?\s+of\s+colou?rs.*|sign\s*/\s*date|"
    r"\d{1,2}\.\d{1,2}\.\d{4}\s*&.*|uk\s+national|reason\s+of\s+issue.*|version\s+no\.?.*|"
    r"customer\s*/\s*country.*|reviewed\s*/\s*approved.*|"
    # مقاس الورقة والوجه/الضهر ("150 x 600 mm", "Front page") وخانات فاضية بالتصميم ("XXXX")
    r"\d{2,4}\s*x\s*\d{2,4}\s*mm|front\s+page|back\s+page|x{3,}|"
    # أسفل الصفحة: "Page 1 of 6" و "Aspirin 300mg PIL UK 014"
    r"page\s+\d+\s+(?:of|/)\s+\d+|.{0,40}\bpil\s+uk\s+\d{2,4}|"
    # رقم نسخة الملف بآخر النشرة (Simvastatin: "Ref: Ver. 2.0")
    r"(?:ref\s*:\s*)?ver\.?\s*\d+(?:\.\d+)*)$",
    re.IGNORECASE,
)
# بعض الـ PDFs بتكتب "ff", "fi", "fl" كحرف واحد مدموج (ligature): "side eﬀects", "leaﬂet".
# لازم نرجعها حروف عادية، وإلا البحث والعناوين ما بيتعرفوا عليها.
LIGATURES = str.maketrans({"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi",
                           "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st"})
# سطر كله كود طباعة (حروف كبيرة وأرقام بس، 7 خانات أو أكتر): "H1K73QAJ6", "M0319LAMUKNA-P1-002"
# (case-sensitive عمداً، وبس إذا السطر كله كود — هيك "CYP2C9" و "E1521" جوا الجمل بيضلوا)
CODE_ONLY_LINE = re.compile(r"^(?=[A-Z0-9\-_]*\d)[A-Z0-9][A-Z0-9\-_]{6,}$")


# سطر قصير بينشال بس إذا ما فيه ولا حرف ولا رقم ("•", "-", "(") أو رقم لحاله ("3", "12", "3.").
# القديم كان يشيل أي سطر طوله حرفين، فكان يضيع كلمات حقيقية انكسرت لسطر لحالها:
# "or" (Omeprazole, Simvastatin)، "of"، "it" (Salbutamol)، و"6)" من "(listed in section 6)" (Warfarin).
LONE_NUMBER = re.compile(r"^\d{1,2}\.?$")


def clean_line(line: str) -> str:
    """ينظف سطر واحد: يوحّد المسافات ويشيل علامات الطباعة. بيرجع "" إذا السطر كله زبالة."""
    line = re.sub(r"\s+", " ", line.translate(LIGATURES).strip())
    line = ARTWORK_INLINE.sub(" ", line)
    line = re.sub(r"\s+", " ", line).strip()
    if (not re.search(r"[A-Za-z0-9]", line) or LONE_NUMBER.match(line)
            or ARTWORK_LINE.match(line) or CODE_ONLY_LINE.match(line)):
        return ""
    return line


# =====================================================================
# 2) استخراج النص بترتيب القراءة (نفس فكرتك القديمة — هي كانت صح)
# =====================================================================
def detect_columns(text_blocks, page_width, page_height, max_block_width=None):
    """
    بيلاقي الأعمدة من "الفراغات" بين النص:
    لكل نقطة x بنجمع طول النص اللي فوقها. الأعمدة هي المناطق اللي فيها نص كتير،
    والفراغ اللي بينهم هو الفاصل. القطع الصغيرة (متل مسطرة الألوان) ما بتأثر لأنها قصيرة.
    بيرجع [(x_start, x_end), ...] من الشمال لليمين.
    """
    width = int(page_width) + 1
    coverage = [0.0] * width
    limit = max_block_width or 0.55 * page_width   # بلوك عريض (عنوان على عرض الصفحة) ما بيحدد عمود
    for x0, y0, x1, y1, _ in text_blocks:
        if (x1 - x0) > limit:
            continue
        for x in range(max(int(x0), 0), min(int(x1), width - 1) + 1):
            coverage[x] += (y1 - y0)
    threshold = 0.08 * page_height
    columns, start = [], None
    for x, c in enumerate(coverage + [0.0]):
        if c >= threshold and start is None:
            start = x
        elif c < threshold and start is not None:
            if x - start >= 60:                 # العمود لازم يكون عريض شوي على الأقل
                columns.append((start, x))
            start = None
    return columns


def _median(values):
    values = sorted(values)
    return values[len(values) // 2] if values else 0


def layout_columns(text_blocks, page_width, page_height):
    """
    بيرجع (الأعمدة, عرض البلوك اللي منعتبره "عريض").
    حالة خاصة (Naproxen / Phenoxymethylpenicillin): ورقة فيها وجهين، كل وجه عمودين.
    سطور المقدمة والفهرس العريضة بتسكّر الفراغ بين عمودين، فبيطلعوا عمود واحد عريض.
    إذا عمود طلع أعرض بكتير من التانيين، منعيد الحساب بدون البلوكات العريضة،
    ومنقبل التقسيم الجديد بس إذا طلعت كل الأعمدة بعرض متقارب.
    """
    cols = detect_columns(text_blocks, page_width, page_height)
    default_span = 0.55 * page_width
    if len(cols) >= 2:
        widths = [c[1] - c[0] for c in cols]
        if max(widths) >= 1.7 * min(widths):
            limit = 1.5 * _median([b[2] - b[0] for b in text_blocks])
            cols2 = detect_columns(text_blocks, page_width, page_height, max_block_width=limit)
            w2 = [c[1] - c[0] for c in cols2]
            if len(cols2) > len(cols) and all(0.6 * _median(w2) <= w <= 1.6 * _median(w2) for w in w2):
                return cols2, limit
    return cols, default_span


def order_by_columns(text_blocks, columns, page_width, span_width=None):
    """البلوكات العريضة أولاً، بعدين كل عمود من فوق لتحت، والأعمدة من الشمال لليمين."""
    span = span_width or 0.55 * page_width
    spanning, per_col = [], [[] for _ in columns]
    for b in text_blocks:
        if (b[2] - b[0]) > span:
            spanning.append(b)
            continue
        center = (b[0] + b[2]) / 2
        # أقرب عمود لنص البلوك
        idx = min(range(len(columns)),
                  key=lambda i: 0 if columns[i][0] <= center <= columns[i][1]
                  else min(abs(center - columns[i][0]), abs(center - columns[i][1])))
        per_col[idx].append(b)
    ordered = sorted(spanning, key=lambda b: b[1])
    for col in per_col:
        ordered += sorted(col, key=lambda b: (b[1], b[0]))
    return ordered


LAST_LAYOUT_NOTES = []   # الصفحات اللي أعمدتها مش متساوية بآخر نشرة انقرأت (للتقرير)
LAST_TABLES = []         # الجداول اللي انقرأت صف صف بآخر نشرة: [(page, kind, rows)] (للتقرير)


# صناديق تعليمات المطبعة (برا النشرة نفسها) — بنشيل البلوك كله.
# لقيناها بـ Fluoxetine ("Front & Back Printing... 60 GSM Paper") و Gliclazide (صندوق KRKA بالسلوفيني).
ARTWORK_BLOCK = re.compile(
    r"record\s+number|front\s*&\s*back\s+printing|folded\s+size|\bgsm\s+paper|printing\s+clarity|"
    # "pharma code" بمسافة كمان (Simvastatin: "small pharma code may appear on the front / back panel")
    r"article\s+no\b|article\s+name|\bphc\b|pharma\s?code|black\s+u\b|woodfree|merilo|measure:\s*1:1|"
    r"dimenzije|izdelal|navodila|smer\s+branja|direction\s+of\s+reading|emb\.\s*mat|"
    # "148 mm ± 0,5" = مقاس ورقة KRKA (فاصلة عشرية أوروبية). قياس حبة إنجليزي "5.2 mm ± 0.2 mm" ما بيتأثر
    r"(?:prva|druga)\s+stran|smer\s+vlaken|direction\s+on\s+fibre|packaging\s+design|\d+\s*mm\s*±\s*\d+,\d",
    re.IGNORECASE,
)
# سطر بيحدد آخر وجه النشرة بملف المطبعة: "150 x 600 mm / Front page" — اللي تحته جدول المطبعة (Fluoxetine)
PANEL_LABEL = re.compile(r"\b\d{3}\s*x\s*\d{3,4}\s*mm\b[\s\S]{0,20}\b(?:front|back)\s+page\b", re.IGNORECASE)
PHARMACODE_NUMBER = re.compile(r"^\s*\d{4,8}\s*$")
# جدول التوقيعات بورقة البروفة (Phenoxymethylpenicillin): "Prepared By", "Sign.", "Date :", "Regulatory"...
# كانت هالكلمات تنحشر بين العمودين جوا الأقسام 2 و3 و4. بنشيل البلوك بس إذا *كل* سطوره من هالنوع،
# هيك "Marketing Authorisation Holder" أو جملة فيها "Date" ما بتتأثر.
APPROVAL_LINE = re.compile(
    r"^(?:sign\.?|date\s*:?|prepared\s+by|reviewed\s*(?:&|and)\s*checked\s+by|approved\s+by|"
    r"(?:pkg\.?\s+)?development|regulatory|marketing|c?qa|mah|artwork|ref\.?\s*artwork\s*:.*|"
    r"colou?r\s+scheme\s*:.*|customer\s*/\s*livery\s*:.*|code\s*:\s*[A-Z0-9_\-]+|fonts?\s*:.*|"
    r"fonts?\s+size\s*:.*|header'?s?\s+font\s+size.*|generic\s+fonts?\s+size.*|leaflet\s+size\s*:.*)$",
    re.IGNORECASE,
)


def _artwork_filter(page, blocks):
    """
    بيشيل اللي برا النشرة نفسها (§3.4 فحص القراءة لقى هدول):
      1) أي بلوك برا الـ TrimBox (حدود الورقة الحقيقية) إذا ملف المطبعة محددها (Apixaban, Gliclazide)
      2) كل اللي تحت سطر "NNN x NNN mm / Front page" (جدول المطبعة بالـ Fluoxetine)
      3) أرقام الباركود الصغيرة بأعلى/أسفل الصفحة ("8870", "955709")
    """
    W, H = page.rect.width, page.rect.height
    trim, media = page.trimbox, page.mediabox
    use_trim = any(abs(a - b) > 1 for a, b in zip(trim, media))
    panel_y = min((b["bbox"][1] for b in blocks if PANEL_LABEL.search(b["text"])), default=None)
    kept = []
    for b in blocks:
        x0, y0, x1, y1 = b["bbox"]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if use_trim and not (trim.x0 <= cx <= trim.x1 and trim.y0 <= cy <= trim.y1):
            continue
        if panel_y is not None and y0 >= panel_y - 1:
            continue
        if PHARMACODE_NUMBER.match(b["text"]) and (x1 - x0) < 45 and (y0 < 0.2 * H or y1 > 0.8 * H):
            continue
        kept.append(b)
    return kept


# ---------------------------------------------------------------------
# 2-ب) قراءة البلوكات مع سطورها
# ---------------------------------------------------------------------
# نفس تقسيم get_text("blocks") بالزبط (فحصناه على الـ 20 نشرة)، بس مع مكان كل سطر واتجاهه وإذا هو bold
TEXT_FLAGS = getattr(pymupdf, "TEXTFLAGS_BLOCKS", 0) or None


def _union(boxes):
    boxes = list(boxes)
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))


def _center(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def _read_blocks(page):
    """
    بلوكات الصفحة: [{"bbox", "text", "lines": [{"bbox", "text", "bold"}]}]
    السطور المايلة/العمودية بتنشال: بالـ 20 نشرة كل سطر عمودي كان علامة مطبعة
    ("Pharmacode", "Half Fold: 300 mm", "ZEN-A-0278325-3t-GB-EX")، ولا مرة كان نص من النشرة.
    (بالـ Paracetamol كان كود المطبعة العمودي يلزق بآخر القسم 6، وبالـ Simvastatin كلمة
    "Simvastatin" العمودية كانت تنحشر بنص القسم 2.)
    """
    blocks = []
    for b in page.get_text("dict", flags=TEXT_FLAGS)["blocks"]:
        if b.get("type") != 0:
            continue
        lines, rotated = [], False
        for l in b["lines"]:
            text = "".join(s["text"] for s in l["spans"])
            if not text.strip():
                continue
            if l["dir"][0] < 0.99:                      # مش أفقي من الشمال لليمين
                rotated = True
                continue
            spans = [s for s in l["spans"] if s["text"].strip()]
            bold = all((s["flags"] & 16) or "bold" in s["font"].lower() for s in spans)
            lines.append({"bbox": tuple(l["bbox"]), "text": text, "bold": bold})
        if lines:
            bbox = _union(l["bbox"] for l in lines) if rotated else tuple(b["bbox"])
            blocks.append({"bbox": bbox, "text": "\n".join(l["text"] for l in lines), "lines": lines})
    return blocks


def _mark_running_headers(pages_blocks):
    """
    §3.4 بالبروبوزل: "Running headers and footers are removed by discarding blocks that repeat
    at the same coordinates across pages". بلوك قصير بنفس النص (الأرقام ما بتفرق، يعني
    "Page 1 of 6" = "Page 2 of 6") وبنفس المكان على صفحتين أو أكثر = header/footer.
    """
    items = []
    for pn, blocks in enumerate(pages_blocks):
        for b in blocks:
            t = re.sub(r"\s+", " ", b["text"]).strip()
            if len(t) <= 80:
                x0, y0, x1, y1 = b["bbox"]
                items.append((pn, re.sub(r"\d+", "#", t.lower()), y0, y1, (x0 + x1) / 2, b))
    for i, a in enumerate(items):
        for c in items[i + 1:]:
            if (a[0] != c[0] and a[1] == c[1] and abs(a[2] - c[2]) <= 3
                    and abs(a[3] - c[3]) <= 3 and abs(a[4] - c[4]) <= 15):
                a[5]["running"] = c[5]["running"] = True


def prepare_document(doc):
    """معلومات على مستوى النشرة كلها (بتنحسب مرة وحدة قبل ما نرتب الصفحات)."""
    pages_blocks = [_read_blocks(doc[i]) for i in range(len(doc))]
    _mark_running_headers(pages_blocks)
    return {"blocks": pages_blocks, "table": None, "tables": []}


# ---------------------------------------------------------------------
# 2-ج) الجداول: صف صف بدل عمود عمود
# ---------------------------------------------------------------------
# البروبوزل (§3.4): "Multi-column layouts, nested warning boxes, and dosage tables can produce badly
# ordered output". بالـ Warfarin الجدول انقرأ عمود عمود: "Cranberry juice" بمكان و
# "Don't drink cranberry juice" بمكان تاني، وعمود كامل طلع بعد فقرة "Check with your doctor first".
# الحل: find_tables (نفس خوارزمية pdfplumber، اللي البروبوزل حاطه كـ fallback) ومنقرأ الجدول صف صف.
SECTION_HEADING_LINE = re.compile(r"^\s*[1-6]\s*[.)]?\s+(?:what|how|possible|contents)\b", re.IGNORECASE)


def _table_columns(t):
    """حدود كل عمود [(x0, x1)] من خلايا الجدول"""
    cols = []
    for j in range(t.col_count):
        cells = [r.cells[j] for r in t.rows if j < len(r.cells) and r.cells[j]]
        if not cells:
            return None
        cols.append((min(c[0] for c in cells), max(c[2] for c in cells)))
    return cols


def _col_index(line, cols):
    cx = _center(line["bbox"])[0]
    for j, (a, b) in enumerate(cols):
        if a <= cx <= b:
            return j
    return min(range(len(cols)), key=lambda j: min(abs(cx - cols[j][0]), abs(cx - cols[j][1])))


def _data_table_rows(lines, cols):
    """
    صفوف جدول البيانات. جدول الـ Warfarin ما فيه خطوط بين الصفوف، فمنعرف بداية كل صف
    من بداية الفقرات بالأعمدة (ما عدا آخر عمود "What to do" اللي ممكن يكون فيه أكتر من فقرة).
    """
    n = len(cols)
    heights = sorted(l["bbox"][3] - l["bbox"][1] for l in lines)
    lh = heights[len(heights) // 2] if heights else 10
    paras = []
    for j in range(n):
        cur = None
        for l in sorted((l for l in lines if _col_index(l, cols) == j), key=lambda l: (l["bbox"][1], l["bbox"][0])):
            if cur is not None and l["bbox"][1] - cur["bottom"] <= 0.6 * lh:
                cur["text"] += " " + l["text"]
                cur["bottom"] = max(cur["bottom"], l["bbox"][3])
            else:
                cur = {"col": j, "top": l["bbox"][1], "bottom": l["bbox"][3], "text": l["text"]}
                paras.append(cur)
    tops = sorted(p["top"] for p in paras if p["col"] < n - 1) or sorted(p["top"] for p in paras)
    anchors = []
    for a in tops:
        if not anchors or a - anchors[-1] > 4:
            anchors.append(a)
    rows = [[""] * n for _ in anchors]
    for p in sorted(paras, key=lambda p: (p["top"], p["col"])):
        r = max([i for i, a in enumerate(anchors) if a <= p["top"] + 3], default=0)
        rows[r][p["col"]] = (rows[r][p["col"]] + " " + p["text"]).strip()
    return rows, anchors


def _format_row(header, cells):
    """"Increases effect of Warfarin: Large amounts of alcohol | What to do: Only drink small amounts ..." """
    return " | ".join(f"{h}: {c}" for h, c in zip(header, cells) if c)


def _linearise_tables(page, page_num, blocks, state):
    """
    بيرجع (البلوكات بدون سطور الجداول, [بلوك لكل جدول بسطوره المرتبة]).
    منقبل بس 3 أنواع، والباقي (إطار البوستر كله مثلاً) ما منلمسه:
      1) جدول بيانات: أول صف عناوين قصيرة bold بكل الأعمدة -> كل صف: "عنوان: خلية | عنوان: خلية"
      2) تكملة جدول بيانات من الصفحة اللي قبل (نفس الأعمدة، بأول الصفحة) -> نفس العناوين،
         والصف اللي انقطع بين الصفحتين بيتلزق ("green leafy" + "vegetables contain large amounts of vitamin K")
      3) جدول تخطيط صغير (مربعات خطوات البخاخ بـ Salbutamol) -> خلية خلية من الشمال لليمين
    """
    try:
        found = page.find_tables().tables
    except Exception:
        return blocks, []
    W, H = page.rect.width, page.rect.height
    pseudo = []
    for t in sorted(found, key=lambda t: t.bbox[1]):
        x0, y0, x1, y1 = t.bbox
        cols = _table_columns(t)
        if cols is None or t.col_count < 2 or (x1 - x0) * (y1 - y0) > 0.5 * W * H:
            continue

        def inside(box, a=(x0, y0, x1, y1)):
            cx, cy = _center(box)
            return a[0] - 2 <= cx <= a[2] + 2 and a[1] - 2 <= cy <= a[3] + 2

        tlines = [l for b in blocks for l in b["lines"] if inside(l["bbox"])]
        if len(tlines) < 2 or any(SECTION_HEADING_LINE.match(l["text"]) for l in tlines):
            continue

        header_y = t.rows[0].bbox[3]
        head = [sorted((l for l in tlines if _center(l["bbox"])[1] <= header_y and _col_index(l, cols) == j),
                       key=lambda l: (l["bbox"][1], l["bbox"][0])) for j in range(len(cols))]
        names = [" ".join(l["text"] for l in h) for h in head]
        has_header = (t.row_count >= 2 and all(head) and all(l["bold"] for h in head for l in h)
                      and all(len(nm) <= 60 for nm in names))
        prev = state.get("table")
        continues = (not has_header and prev is not None and prev["page"] == page_num - 1
                     and len(prev["cols"]) == len(cols) and y0 <= 0.2 * H and prev["bottom"] >= 0.75 * prev["H"]
                     and all(abs(a[0] - b[0]) <= 10 and abs(a[1] - b[1]) <= 10 for a, b in zip(prev["cols"], cols)))

        out, last = [], None
        if has_header or continues:
            kind, header = "data", (names if has_header else prev["header"])
            body = [l for l in tlines if not (has_header and _center(l["bbox"])[1] <= header_y)]
            rows, anchors = _data_table_rows(body, cols)
            for k, cells in enumerate(rows):
                if (continues and k == 0 and not cells[0] and anchors and anchors[0] - y0 <= 15
                        and prev.get("last") is not None):
                    prev_lines, idx, prev_cells = prev["last"]          # الصف المقطوع: بنكمّله بمكانه
                    for j, c in enumerate(cells):
                        prev_cells[j] = (prev_cells[j] + " " + c).strip()
                    prev_lines[idx] = _format_row(header, prev_cells)
                    continue
                out.append(_format_row(header, cells))
                last = (out, len(out) - 1, cells)
        else:
            # جدول تخطيط: بس إذا صف واحد فيه خليتين أو أكتر. حدود الصفوف من find_tables مش دايماً
            # مظبوطة (جدول الدول بآخر Sertraline طلعت حدوده مزحوطة)، بس بصف واحد ما بتفرق.
            if t.row_count != 1 or sum(1 for c in t.rows[0].cells if c) < 2:
                continue
            kind = "layout"
            cells = [c for r in t.rows for c in r.cells if c]          # بالترتيب: صف صف، من الشمال لليمين
            per_cell = [[] for _ in cells]
            for l in tlines:
                cx, cy = _center(l["bbox"])
                k = next((i for i, c in enumerate(cells) if c[0] - 2 <= cx <= c[2] + 2 and c[1] - 2 <= cy <= c[3] + 2),
                         None)
                if k is None:
                    k = min(range(len(cells)), key=lambda i: abs(_center(cells[i])[0] - cx) + abs(_center(cells[i])[1] - cy))
                per_cell[k].append(l)
            for cl in per_cell:
                out += [l["text"] for l in sorted(cl, key=lambda l: (l["bbox"][1], l["bbox"][0]))]

        # سطور الجدول بتطلع من بلوكاتها الأصلية (والبلوك بيصغر عحسب اللي ضل فيه)
        ids = {id(l) for l in tlines}
        remaining = []
        for b in blocks:
            rest = [l for l in b["lines"] if id(l) not in ids]
            if len(rest) == len(b["lines"]):
                remaining.append(b)
            elif rest:
                remaining.append({"bbox": _union(l["bbox"] for l in rest), "lines": rest})
        blocks = remaining
        if out:
            pseudo.append((x0, y0, x1, y1, out))
        state.setdefault("tables", []).append((page_num + 1, kind, len(out)))
        if kind == "data":
            state["table"] = {"page": page_num, "cols": cols, "header": header, "bottom": y1, "H": H,
                              "last": last or (prev or {}).get("last")}
    return blocks, pseudo


def ordered_page_blocks(page, page_num: int = 0, state: dict = None):
    """
    بيرجع بلوكات الصفحة بالترتيب الصحيح: [(x0, y0, x1, y1, [lines]), ...]
    إذا الصفحة عمودين: كل "شريحة" بين العناوين العريضة بتنقرأ العمود الشمال بعدين اليمين.
    state = معلومات النشرة كلها (prepare_document). None = الصفحة لحالها.
    (منفصلة عن extract_ordered_blocks عشان نقدر نرسم الترتيب على الصفحة ونفحصه بالعين — §3.4)
    """
    if state is None:
        state = {"blocks": {page_num: _read_blocks(page)}, "table": None, "tables": []}
    mid_x = page.rect.width / 2.0
    kept = []
    for b in _artwork_filter(page, state["blocks"][page_num]):
        if b.get("running"):
            continue                                   # header/footer مكرر بنفس المكان بكل الصفحات
        if len(b["text"]) < 600 and ARTWORK_BLOCK.search(b["text"]):
            continue                                   # صندوق مطبعة: بنشيله كامل
        lines = [{**l, "text": clean_line(l["text"])} for l in b["lines"]]
        lines = [l for l in lines if l["text"]]
        if not lines or all(APPROVAL_LINE.match(l["text"]) for l in lines):
            continue                                   # جدول توقيعات المطبعة
        kept.append({"bbox": b["bbox"], "lines": lines})

    kept, table_blocks = _linearise_tables(page, page_num, kept, state)
    text_blocks = [(*b["bbox"], [l["text"] for l in b["lines"]]) for b in kept] + table_blocks

    left_col, right_col = [], []
    for b in text_blocks:
        in_left, in_right = b[2] <= mid_x + 25, b[0] >= mid_x - 25
        if in_left and in_right:
            # بلوك صغير قريب من النص (متل "or" بين عناوين الشركات المصنعة): بيروح للعمود الأقرب
            # لمركزه، وبينقرأ مرة وحدة بس (القديم كان يحطه بالعمودين)
            (left_col if (b[0] + b[2]) / 2 < mid_x else right_col).append(b)
        elif in_left:
            left_col.append(b)
        elif in_right:
            right_col.append(b)

    # صفحة فيها 3 أعمدة أو أكثر (متل Ibuprofen 2: ورقة كبيرة فيها 4 أعمدة)
    columns, span_width = layout_columns(text_blocks, page.rect.width, page.rect.height)
    widths = [c[1] - c[0] for c in columns]
    if len(columns) >= 3 and max(widths) >= 1.7 * min(widths):
        LAST_LAYOUT_NOTES.append(page_num + 1)   # عمود عريض مش طبيعي: ممكن عمودين لزقوا ببعض
    if len(columns) >= 3:
        return order_by_columns(text_blocks, columns, page.rect.width, span_width)
    if len(left_col) >= 2 and len(right_col) >= 2:
        # البلوك العريض (عنوان، صندوق على عرض الصفحة) بيقسم الصفحة لشرايح من فوق لتحت.
        # كل شريحة: العمود الشمال بعدين اليمين. القديم كان يحط كل العريض أول الصفحة، وكان يقرأ
        # الـ header اللي فوق العنوان بآخر العمود الشمال (Omeprazole: "PACKAGE LEAFLET: INFORMATION
        # FOR THE USER" كان ينحشر بنص جملة تحذير بالقسم 2).
        spanning = sorted((b for b in text_blocks if b not in left_col and b not in right_col), key=lambda it: it[1])
        ordered, cut = [], float("-inf")
        for s in spanning + [None]:
            nxt = s[1] if s is not None else float("inf")
            for col in (left_col, right_col):
                ordered += sorted((b for b in col if cut <= (b[1] + b[3]) / 2 < nxt), key=lambda it: it[1])
            if s is not None:
                ordered.append(s)
                cut = nxt
        return ordered
    return sorted(text_blocks, key=lambda it: (round(it[1] / 10), it[0]))


def extract_ordered_blocks(pdf_path: str):
    """بيرجع list من السطور بالترتيب الصحيح: [{"page": 1, "text": "..."}, ...]"""
    LAST_LAYOUT_NOTES.clear()
    doc = pymupdf.open(pdf_path)
    state = prepare_document(doc)
    # كل الصفحات أولاً، بعدين منجمع السطور: جدول بيكمل بالصفحة اللي بعدها بيعدّل آخر صف بالصفحة اللي قبل
    pages = [ordered_page_blocks(doc[n], n, state) for n in range(len(doc))]
    ordered = [{"page": n + 1, "text": l} for n, blocks in enumerate(pages) for *_, lines in blocks for l in lines]
    LAST_TABLES[:] = state["tables"]
    doc.close()
    return ordered


def build_document_text(lines):
    """
    بنحط كل السطور بنص واحد (مفصولة بـ \\n) ومنسجل وين بيبلش كل سطر وبأي صفحة.
    هيك لما نقطع chunk بنقدر نعرف صفحته الحقيقية من مكان أول وآخر حرف فيه.
    """
    parts, line_starts, line_pages = [], [], []
    pos = 0
    for item in lines:
        line_starts.append(pos)
        line_pages.append(item["page"])
        parts.append(item["text"])
        pos += len(item["text"]) + 1
    return "\n".join(parts), line_starts, line_pages


def page_at(char_pos: int, line_starts, line_pages) -> int:
    i = bisect.bisect_right(line_starts, char_pos) - 1
    return line_pages[max(i, 0)] if line_pages else 1


# =====================================================================
# 3) إيجاد عناوين الأقسام الستة
# =====================================================================
# عنوان القسم بالنشرات الأوروبية (EMA/MHRA) دائماً بيكون من هدول الستة.
# الفرق عن القديم: [^\n.:]{1,60}? بدل .*?  — القديم كان ممكن "يبلع" نص طويل
# بين عنوانين، فيروح عنوان القسم الحقيقي وما ينكشف.
# اسم الدواء ممكن يكون فيه نقطة عشرية ("Warfarin 0.5 mg") فمسموح "." بس بين رقمين
# ومسموح ينقسم الاسم على سطرين ("WHAT PHENOXYMETHYLPENICILLIN\nTABLET IS AND WHAT IT IS USED FOR")
_NAME = r"(?:[^\n.:]|\n|(?<=\d)\.(?=\d)){1,100}?"
SECTION_TITLES = {
    # بيقبل: "...and what it is used for" / "...and what it is taken for" (Aspirin) / "...and what are they used for"
    1: rf"what\s+{_NAME}\s+(?:is|are)\s+(?:and\s+what\s+(?:(?:it|they)\s+(?:is|are)|(?:is|are)\s+(?:it|they))\s+(?:used|taken)\s+for"
       rf"|(?:used|taken)\s+for|for)\b",
    2: r"(?:what\s+you\s+need\s+to\s+know\s+before\s+(?:you\s+)?(?:take|use|taking|using|are\s+given|give)"
       r"|before\s+(?:you\s+)?(?:take|use|taking|using)\s+(?:this|the|your)\s+medicine)\b",
    3: r"how\s+to\s+(?:take|use)\b",
    4: r"possible\s+side[\s\-]*effects\b",
    5: r"(?:how\s+to\s+store|storing\s+(?:this|the|your)\s+medicine)\b",
    6: r"(?:contents\s+of\s+the\s+pack|further\s+information)\b",
}

# إذا قبل الكلام هاي الكلمات، فهو إحالة مش عنوان: "see section 4", "told you how to take"
CROSS_REF_BEFORE = re.compile(
    # \b = لازم تكون كلمة كاملة: "listed in" إحالة، بس "Simvastatin" أو "Penicillin" لأ
    r"\b(?:see|in|under|refer\s+to|listed\s+in|section|any|other|report|get|shown|told|know|"
    r"instructions\s+on|questions\s+on|advice\s+on|remember|forget)\s*[\"“'(]?\s*$",
    re.IGNORECASE,
)

TOC_MAX_GAP = 100   # بالفهرس العناوين ورا بعض مباشرة (فرق صغير جداً بالحروف)
TOC_MIN_RUN = 3     # لازم 3 عناوين على الأقل ورا بعض حتى نعتبره فهرس


def find_heading_candidates(text: str):
    """بيرجع كل الأماكن اللي ممكن تكون عنوان قسم: [(start, end, section_num, numbered)]"""
    cands = []
    for num, title in SECTION_TITLES.items():
        # (أ) عنوان مرقم: "2. What you need to know..." — مسموح بأي مكان بالسطر
        numbered = re.compile(rf"(?<![\w/.]){num}\s?[.)]\s+(?:{title})", re.IGNORECASE)
        # (ب) عنوان بدون رقم أو "2 What..." — بس إذا كان ببداية السطر
        line_start = re.compile(rf"(?m)^[ \t]*(?:{num}[ \t]+)?(?:{title})", re.IGNORECASE)

        for pat, is_numbered in ((numbered, True), (line_start, False)):
            for m in pat.finditer(text):
                before = text[max(0, m.start() - 30):m.start()]
                if CROSS_REF_BEFORE.search(before):
                    continue
                starts_with_num = bool(re.match(rf"\s*{num}\b", m.group(0)))
                cands.append((m.start(), m.end(), num, is_numbered or starts_with_num))

    # إذا نفس المكان طلع مرتين (مرقم وبداية سطر)، منخلي واحد
    cands.sort(key=lambda c: (c[0], -c[3]))
    dedup = []
    for c in cands:
        if dedup and c[0] < dedup[-1][1]:
            continue
        dedup.append(c)
    return dedup


def mark_toc(cands):
    """
    الفهرس = 3 عناوين أو أكثر قريبين من بعض كتير (بغض النظر عن ترتيبهم،
    لأنه أحياناً الفهرس بيطلع ملخبط من العمودين).
    إذا رقم تكرر جوا نفس المجموعة، التكرار هو بداية النص الحقيقي مش الفهرس
    (متل: "...6. Contents of the pack  1. What Atorvastatin is..." ورا الفهرس مباشرة).
    """
    is_toc = [False] * len(cands)
    i = 0
    while i < len(cands):
        j, seen = i, {cands[i][2]}
        while (j + 1 < len(cands)
               and cands[j + 1][0] - cands[j][1] <= TOC_MAX_GAP
               and cands[j + 1][2] not in seen):
            j += 1
            seen.add(cands[j][2])
        if j - i + 1 >= TOC_MIN_RUN:
            for k in range(i, j + 1):
                is_toc[k] = True
        i = j + 1
    return is_toc


def pick_in_order(cands, is_toc):
    """العناوين الحقيقية لازم تمشي بالترتيب 1 -> 6 (هيك تكرار عنوان جوا النص ما بيرجعنا لورا)."""
    headings, current = [], 0
    for k, c in enumerate(cands):
        if not is_toc[k] and c[2] > current:
            headings.append((c[0], c[2]))
            current = c[2]
    return headings


def find_section_headings(text: str):
    """
    بيرجع:
      headings  : العناوين الحقيقية بالترتيب [(start, section_num)]
      toc_spans : أماكن الفهرس اللي انشال [(start, end)]
    """
    all_cands = find_heading_candidates(text)

    # إذا النشرة مرقمة (4 أقسام أو أكثر إلها رقم)، منعتمد أولاً على العناوين المرقمة بس
    numbered_secs = {c[2] for c in all_cands if c[3]}
    cands = [c for c in all_cands if c[3]] if len(numbered_secs) >= 4 else all_cands

    is_toc = mark_toc(cands)
    headings = pick_in_order(cands, is_toc)

    # إذا ضل قسم ناقص، منجرب نلاقيه كعنوان بدون رقم ببداية سطر
    missing = {n for n in range(1, 7)} - {h[1] for h in headings}
    if missing and cands is not all_cands:
        extra = [c for c in all_cands if not c[3] and c[2] in missing]
        if extra:
            cands = sorted(cands + extra, key=lambda c: c[0])
            is_toc = mark_toc(cands)
            headings = pick_in_order(cands, is_toc)

    toc_spans = []
    for k, c in enumerate(cands):
        if is_toc[k]:
            # الفهرس بينتهي بآخر السطر — أو قبل العنوان اللي بعده إذا كان على نفس السطر
            line_end = text.find("\n", c[1])
            end = line_end if line_end != -1 else len(text)
            if k + 1 < len(cands):
                end = min(end, cands[k + 1][0])
            if toc_spans and c[0] - toc_spans[-1][1] <= TOC_MAX_GAP:
                toc_spans[-1] = (toc_spans[-1][0], end)
            else:
                toc_spans.append((c[0], end))
    return headings, toc_spans


def remove_spans(text_start: int, text_end: int, spans):
    """بيرجع أجزاء النص [start, end) بعد ما نشيل منها الفهرس."""
    pieces, cur = [], text_start
    for s, e in sorted(spans):
        if e <= cur or s >= text_end:
            continue
        if s > cur:
            pieces.append((cur, s))
        cur = max(cur, e)
    if cur < text_end:
        pieces.append((cur, text_end))
    return pieces


# =====================================================================
# 4) تقطيع القسم chunks (نفس طريقتك — بس هلأ بترجع مكان الـ chunk كمان)
# =====================================================================
def chunk_section_text_cleanly(section_text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    """
    بيرجع [(chunk_text, token_count, start_char, end_char)]
    start_char/end_char = مكان الـ chunk جوا section_text (عشان نعرف الصفحة).
    """
    encoded = tokenizer(section_text, add_special_tokens=False,
                        return_offsets_mapping=True, truncation=False)
    input_ids, offsets = encoded["input_ids"], encoded["offset_mapping"]
    if not input_ids:
        return []

    stride = chunk_size - overlap
    out = []
    for i in range(0, len(input_ids), stride):
        end_idx = min(i + chunk_size, len(input_ids))
        start_char = offsets[i][0]
        end_char = offsets[end_idx - 1][1]

        # ما نقطع كلمة من النص
        while start_char > 0 and not section_text[start_char - 1].isspace():
            start_char -= 1
        while end_char < len(section_text) and not section_text[end_char].isspace():
            end_char += 1

        chunk_str = section_text[start_char:end_char].strip()
        n_tok = len(tokenizer.encode(chunk_str, add_special_tokens=False))

        # حد الموديل 256 توكن
        if n_tok > MAX_TOKEN_LIMIT:
            end_char = offsets[min(i + MAX_TOKEN_LIMIT - 2, len(offsets) - 1)][1]
            chunk_str = section_text[start_char:end_char].strip()
            n_tok = len(tokenizer.encode(chunk_str, add_special_tokens=False))

        if n_tok >= 15 or not out:
            out.append((re.sub(r"\s+", " ", chunk_str), n_tok, start_char, end_char))

        if i + chunk_size >= len(input_ids):
            break
    return out


# =====================================================================
# 5) تاريخ المراجعة من النشرة نفسها
# =====================================================================
MONTHS = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
REVISION_PATTERN = re.compile(
    # "last revised in 05/2026", "Text revised: October 2024", "last reviewed in October 2023",
    # "Date of text revision: January 2025", "prepared in 12/2021", "was updated in July 2025" (Paracetamol)
    rf"(?:last\s+revised|last\s+reviewed|text\s+revised|revised|updated|prepared|date\s+of\s+(?:text\s+)?revision)"
    rf"\s*(?:in|on)?\s*:?\s*(\d{{1,2}}\s*/\s*\d{{4}}|{MONTHS}\s+\d{{4}})",
    re.IGNORECASE,
)


def extract_revision_date(text: str) -> str:
    """بيرجع أول تاريخ مراجعة بيلاقيه (مثلاً '10/2025' أو 'March 2026')، أو 'unknown'."""
    m = REVISION_PATTERN.search(text)
    return re.sub(r"\s+", "", m.group(1)) if m and "/" in m.group(1) else (m.group(1) if m else "unknown")


def load_manifest(raw_dir: str) -> dict:
    """
    بيقرأ manifest.csv (اللي بيعمله build_corpus.py) -> {filename: row}
    منه منجيب رقم الترخيص (PL) والمادة الفعالة لكل chunk، وتاريخ المراجعة إذا ما انقرأ من النشرة.
    """
    path = os.path.join(raw_dir, "manifest.csv")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return {r["filename"]: r for r in csv.DictReader(f) if r.get("filename")}


# تعليمات استعمال الجهاز بعد القسم 6 (Salbutamol: القسم 3 بيحكي "The instructions on how to use the
# inhaler are at the end of the leaflet"). هاي مش "Contents of the pack"، فبتاخد اسمها الخاص.
IFU_HEADING = re.compile(
    r"(?im)^[ \t]*(?:how\s+to\s+use\s+(?:the\s+|your\s+)?[^\n]{0,40}?"
    r"(?:inhaler|device|pen|injector|spray|nebuli[sz]er)\b|instructions\s+for\s+use\b)"
)
IFU_SECTION = "Instructions for use"


# =====================================================================
# 6) معالجة نشرة واحدة
# =====================================================================
def chunk_document(lines, medicine_name: str, filename: str, manifest: dict = None):
    """بيرجع (chunks, report_row, unassigned_text)"""
    text, line_starts, line_pages = build_document_text(lines)
    headings, toc_spans = find_section_headings(text)
    meta = (manifest or {}).get(filename, {})

    # إذا في تعليمات استعمال بعد القسم 6، بتصير قسم لحالها (بنفس طريقة تقسيم الأقسام)
    sections = [(start, f"Section {num}") for start, num in headings]
    if headings and headings[-1][1] == 6:
        m = IFU_HEADING.search(text, headings[-1][0] + 1)
        if m:
            sections.append((m.start(), IFU_SECTION))

    revision = extract_revision_date(text)
    revision_source = "leaflet"
    if revision == "unknown" and (meta.get("revision_date") or "").strip():
        revision, revision_source = meta["revision_date"].strip(), "manifest"

    chunks = []
    bounds = [s[0] for s in sections] + [len(text)]
    for idx, (start, sec_name) in enumerate(sections):
        for piece_start, piece_end in remove_spans(start, bounds[idx + 1], toc_spans):
            sec_text = text[piece_start:piece_end]
            for chunk_text, n_tok, s, e in chunk_section_text_cleanly(sec_text):
                if not chunk_text:
                    continue
                chunks.append({
                    "medicine": medicine_name,
                    "filename": filename,
                    "section": sec_name,
                    "page": page_at(piece_start + s, line_starts, line_pages),
                    "page_end": page_at(max(piece_start + e - 1, piece_start), line_starts, line_pages),
                    "revision_date": revision,
                    "pl_number": meta.get("pl_number", ""),              # للـ citation (§3.3.2)
                    "active_substance": meta.get("active_substance", ""),
                    "token_count": n_tok,
                    "content": chunk_text,
                })

    # النص اللي قبل أول قسم (المقدمة) — ما بيروح للـ index بس بيتسجل
    first = headings[0][0] if headings else len(text)
    unassigned = " ".join(text[s:e] for s, e in remove_spans(0, first, toc_spans)).strip()
    unassigned = re.sub(r"\s+", " ", unassigned)

    # استثناء بقرار يدوي مسجّل بالـ manifest (§3.4: "logged for manual inspection"):
    # إذا المقدمة فيها معلومة مش موجودة بالفصول الستة (متل صندوق fluoxetine: "not for use under 18")
    # منحطها بالـ index تحت اسم "Front page".
    front_chunks = []
    if (meta.get("front_matter") or "").strip().lower() == "index":
        for p_start, p_end in remove_spans(0, first, toc_spans):
            for chunk_text, n_tok, s, e in chunk_section_text_cleanly(text[p_start:p_end]):
                if chunk_text:
                    front_chunks.append({
                        "medicine": medicine_name, "filename": filename, "section": "Front page",
                        "page": page_at(p_start + s, line_starts, line_pages),
                        "page_end": page_at(max(p_start + e - 1, p_start), line_starts, line_pages),
                        "revision_date": revision, "pl_number": meta.get("pl_number", ""),
                        "active_substance": meta.get("active_substance", ""),
                        "token_count": n_tok, "content": chunk_text,
                    })
        chunks = front_chunks + chunks

    found = sorted({h[1] for h in headings})
    missing = [n for n in range(1, 7) if n not in found]
    warnings = []
    if missing:
        warnings.append(f"missing sections {missing}")
    if manifest is not None and not meta:
        warnings.append("not in manifest.csv")
    if revision == "unknown":
        warnings.append("revision date not found")
    if len(unassigned) > 1500 and not front_chunks:
        warnings.append(f"large unassigned text ({len(unassigned)} chars)")

    per_sec = {f"S{n}": sum(1 for c in chunks if c["section"] == f"Section {n}") for n in range(1, 7)}
    report = {
        "filename": filename, "medicine": medicine_name, "chunks": len(chunks),
        **per_sec,
        "toc_removed": len(toc_spans) > 0,
        "unassigned_chars": len(unassigned),
        "front_page_chunks": len(front_chunks),
        "ifu_chunks": sum(1 for c in chunks if c["section"] == IFU_SECTION),
        "tables_read_by_row": len(LAST_TABLES),
        "revision_date": revision, "revision_source": revision_source,
        "warnings": "; ".join(warnings) or "OK",
    }
    return chunks, report, unassigned


def resolve_raw_data_dir():
    if os.path.exists(RAW_DATA_DIR) and any(f.lower().endswith(".pdf") for f in os.listdir(RAW_DATA_DIR)):
        return RAW_DATA_DIR
    fallback = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "raw_leaflets"))
    return fallback if os.path.exists(fallback) else RAW_DATA_DIR


def run_full_ingestion():
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    raw_dir = resolve_raw_data_dir()
    pdf_files = sorted(f for f in os.listdir(raw_dir) if f.lower().endswith(".pdf"))

    # (شلنا كود "تخطي الملفات المكررة" — build_corpus.py بيضمن إنه ما في تكرار أصلاً)
    manifest = load_manifest(raw_dir)
    print(f"\n📂 Found {len(pdf_files)} PDF files in {raw_dir}"
          f"  |  manifest: {len(manifest)} entries\n")

    all_chunks, reports, unassigned_log = [], [], []
    for idx, filename in enumerate(pdf_files, 1):
        medicine = filename.replace(".pdf", "").replace("_", " ").title()
        try:
            lines = extract_ordered_blocks(os.path.join(raw_dir, filename))
        except Exception as e:  # noqa: BLE001  (ملف خربان أو تنزيل ناقص: منكمّل بالباقي ومنحكي وين المشكلة)
            print(f"  [{idx}/{len(pdf_files)}] ❌ {filename}: could not read this PDF ({e}). "
                  f"Delete it and run build_corpus.py again.")
            reports.append({"filename": filename, "medicine": medicine, "chunks": 0,
                            "warnings": f"could not read the PDF: {e}"})
            continue
        chunks, report, unassigned = chunk_document(lines, medicine, filename, manifest)
        if LAST_LAYOUT_NOTES:
            note = f"uneven columns on page {LAST_LAYOUT_NOTES} - check reading order by hand"
            report["warnings"] = note if report["warnings"] == "OK" else report["warnings"] + "; " + note
        all_chunks.extend(chunks)
        reports.append(report)
        unassigned_log.append({"filename": filename, "unassigned_text": unassigned})
        flag = "✓" if report["warnings"] == "OK" else "⚠️"
        print(f"  [{idx}/{len(pdf_files)}] {flag} {filename}: {len(chunks)} chunks | "
              + " ".join(f"S{n}={report[f'S{n}']}" for n in range(1, 7))
              + (f" Front={report['front_page_chunks']}" if report["front_page_chunks"] else "")
              + (f" IFU={report['ifu_chunks']}" if report["ifu_chunks"] else "")
              + (f" Tables={report['tables_read_by_row']}" if report["tables_read_by_row"] else "")
              + f" | Rev {report['revision_date']} | {report['warnings']}")

    with open(os.path.join(PROCESSED_DIR, f"{COLLECTION_NAME}_chunks.json"), "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2, ensure_ascii=False)
    with open(os.path.join(PROCESSED_DIR, "unassigned_text.json"), "w", encoding="utf-8") as f:
        json.dump(unassigned_log, f, indent=2, ensure_ascii=False)
    with open(os.path.join(PROCESSED_DIR, "ingestion_report.csv"), "w", newline="", encoding="utf-8") as f:
        fields = []                       # كل الأعمدة (سطر النشرة الخربانة فيه أعمدة أقل)
        for r in reports:
            fields += [k for k in r if k not in fields]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(reports)

    n_warn = sum(r["warnings"] != "OK" for r in reports)
    print(f"\n📄 Saved {len(all_chunks)} chunks -> {COLLECTION_NAME}_chunks.json")
    print(f"📋 Report -> ingestion_report.csv  ({len(reports) - n_warn} OK, {n_warn} with warnings)")
    print("🎉 INGESTION COMPLETE!")


if __name__ == "__main__":
    run_full_ingestion()
