# D:\Trustmed\src\ingestion.py
# =====================================================================
# TrustMed — Stage A: Ingestion (Section 3.4 of the proposal)
#
# What this file does: turns each leaflet PDF into small, labelled text pieces
# ("chunks") that the search engine can find later.
#
# The pipeline, in order (function names on the right):
#   1) Read the PDF text in the correct reading order (two columns)   -> extract_ordered_blocks
#   2) Remove printer marks that are not part of the leaflet           -> clean_line, _artwork_filter
#      (e.g. "Half Fold: 300 mm", barcodes, approval boxes)
#   3) Find the six standard section headings, and drop the            -> find_section_headings
#      "What is in this leaflet" table of contents
#   4) Cut each section into chunks of 200 tokens, overlapping by 40   -> chunk_section_text_cleanly
#   5) Label every chunk: section, first and last page, revision date  -> chunk_document
#   6) Write a check report for every leaflet (ingestion_report.csv)   -> run_full_ingestion
#
# Why so many special rules: every rule below was added because the §3.4 extraction
# check found a real error in a real leaflet. The leaflet that caused each rule is named
# next to it, so the rule can be traced back to the error log
# (docs/validation/extraction_error_log.csv).
#
# Output files (data/medical/processed/):
#   trustmed_leaflets_chunks.json  the chunks (input for populate_postgres.py)
#   unassigned_text.json           text found before section 1 (kept for manual inspection)
#   ingestion_report.csv           one row per leaflet: chunks per section, warnings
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

# Token counts must use the same tokenizer as the embedding model (all-MiniLM-L6-v2),
# otherwise a "200-token" chunk could be too long for the model.
# Only the tokenizer is loaded here; the embedding itself happens in populate_postgres.py.
print(f"🚀 Loading tokenizer ({EMBEDDING_MODEL_NAME})...")
tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL_NAME)


# =====================================================================
# 1) Cleaning printer marks out of single lines
# =====================================================================
# Print-ready PDFs contain text for the printer, not for the patient. These were found inside chunks:
#   "Half Fold: 300 mm", "Black A/s: 130 x 600 mm", "150mm 150mm",
#   "Product Name Packaging Development ... Artist: 40397",
#   "Black Version: 08 Date & Time: 27.02.2025 ... Submission Code: N06739_u12"
# Careful: not every "mm" is a printer mark. Tablet sizes ("9.70 mm length") are real information.

# Printer marks that appear in the middle of a line: removed, the rest of the line is kept.
ARTWORK_INLINE = re.compile(
    r"half\s*fold\s*:?\s*\d+\s*mm"
    r"|black\s+a/s\s*:?\s*\d+\s*x\s*\d+\s*mm"
    r"|\b\d{2,4}\s?mm(?:\s+\d{2,4}\s?mm)+\b"
    # Artwork version codes found inside sentences: "before you V040 have", "P1540397"
    r"|\bV0\d{2}\b|\bP15[0-9X]{5}\b"
    # Paper size inside a sentence ("folded size 150 x 300 mm"). Needs 3 digits, so tablet sizes are safe.
    r"|\b\d{3}\s*x\s*\d{3,4}\s*mm\b",
    re.IGNORECASE,
)
# Lines that are printer information from start to end: the whole line is dropped.
ARTWORK_LINE = re.compile(
    r"^(?:pharmacode.*|black|cyan|magenta|yellow|"
    r"\d{2,4}\s?mm|"
    r"(?:black\s+)?version\s*:.*|date\s*&\s*time.*|submission\s+code\s*:.*|"
    r"product\s+name.*|packaging\s+development.*|team\s+leader.*|dimensions\s+\d.*|"
    r"initiator.*|artist\s*:.*|additional\s+information\s*:.*|supersede\s+item\s+code.*|"
    # Printer information box (old Ramipril 2): "Component", "Item Code", "No. of Colours : 01", "Sign / Date"
    r"component|item\s+code.*|no\.?\s+of\s+colou?rs.*|sign\s*/\s*date|"
    r"\d{1,2}\.\d{1,2}\.\d{4}\s*&.*|uk\s+national|reason\s+of\s+issue.*|version\s+no\.?.*|"
    r"customer\s*/\s*country.*|reviewed\s*/\s*approved.*|"
    # Paper size and side labels ("150 x 600 mm", "Front page"), and empty design boxes ("XXXX")
    r"\d{2,4}\s*x\s*\d{2,4}\s*mm|front\s+page|back\s+page|x{3,}|"
    # Page footers: "Page 1 of 6" and "Aspirin 300mg PIL UK 014"
    r"page\s+\d+\s+(?:of|/)\s+\d+|.{0,40}\bpil\s+uk\s+\d{2,4}|"
    # File version number at the end of a leaflet (Simvastatin: "Ref: Ver. 2.0")
    r"(?:ref\s*:\s*)?ver\.?\s*\d+(?:\.\d+)*)$",
    re.IGNORECASE,
)
# Some PDFs store "ff", "fi", "fl" as a single joined character (a ligature): "side eﬀects", "leaﬂet".
# They are turned back into normal letters, otherwise searches and heading detection miss them.
LIGATURES = str.maketrans({"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi",
                           "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st"})
# A line that is only a printer code (capitals and digits, 7+ characters): "H1K73QAJ6", "M0319LAMUKNA-P1-002".
# Case-sensitive on purpose, and only when the whole line is the code, so "CYP2C9" or "E1521" in a sentence stay.
CODE_ONLY_LINE = re.compile(r"^(?=[A-Z0-9\-_]*\d)[A-Z0-9][A-Z0-9\-_]{6,}$")


# A short line is dropped only if it has no letter or digit ("•", "-", "(") or is a lone number ("3", "12", "3.").
# An earlier rule dropped every 2-character line and lost real words that the PDF broke onto their own line:
# "or" (Omeprazole, Simvastatin), "of", "it" (Salbutamol), and "6)" from "(listed in section 6)" (Warfarin).
LONE_NUMBER = re.compile(r"^\d{1,2}\.?$")


def clean_line(line: str) -> str:
    """Clean one line: fix ligatures and spaces, remove printer marks. Returns "" if nothing useful is left."""
    line = re.sub(r"\s+", " ", line.translate(LIGATURES).strip())
    line = ARTWORK_INLINE.sub(" ", line)
    line = re.sub(r"\s+", " ", line).strip()
    if (not re.search(r"[A-Za-z0-9]", line) or LONE_NUMBER.match(line)
            or ARTWORK_LINE.match(line) or CODE_ONLY_LINE.match(line)):
        return ""
    return line


# =====================================================================
# 2) Reading the text in the right order
# =====================================================================
# A PDF stores text as "blocks" with x/y positions, not in reading order. Leaflets are usually
# printed in two (sometimes four) columns, so the blocks must be re-ordered: left column top to
# bottom, then right column.
def detect_columns(text_blocks, page_width, page_height, max_block_width=None):
    """
    Find the columns of a page from the empty gaps between text.
    For every x position, add up the height of the text above it. Columns are the x ranges with
    a lot of text; the gaps between them separate the columns. Small items (like a colour bar)
    do not matter because they are short.
    Returns [(x_start, x_end), ...] from left to right.
    """
    width = int(page_width) + 1
    coverage = [0.0] * width
    limit = max_block_width or 0.55 * page_width   # a very wide block (a full-width title) does not define a column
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
            if x - start >= 60:                 # a column must be at least a little wide
                columns.append((start, x))
            start = None
    return columns


def _median(values):
    values = sorted(values)
    return values[len(values) // 2] if values else 0


def layout_columns(text_blocks, page_width, page_height):
    """
    Returns (columns, width above which a block counts as "spanning").
    Special case (Naproxen, Phenoxymethylpenicillin): a sheet with two sides, each with two columns.
    Wide intro and table-of-contents lines bridge the gap between two columns, so they look like
    one wide column. If one column is much wider than the others, the columns are recomputed
    without the wide blocks, and the new split is accepted only if all columns come out about equally wide.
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
    """Spanning blocks first, then each column top to bottom, columns from left to right."""
    span = span_width or 0.55 * page_width
    spanning, per_col = [], [[] for _ in columns]
    for b in text_blocks:
        if (b[2] - b[0]) > span:
            spanning.append(b)
            continue
        center = (b[0] + b[2]) / 2
        # the column closest to the block's centre
        idx = min(range(len(columns)),
                  key=lambda i: 0 if columns[i][0] <= center <= columns[i][1]
                  else min(abs(center - columns[i][0]), abs(center - columns[i][1])))
        per_col[idx].append(b)
    ordered = sorted(spanning, key=lambda b: b[1])
    for col in per_col:
        ordered += sorted(col, key=lambda b: (b[1], b[0]))
    return ordered


LAST_LAYOUT_NOTES = []   # pages of the last leaflet read whose columns were uneven (for the report)
LAST_TABLES = []         # tables of the last leaflet read row by row: [(page, kind, rows)] (for the report)


# Printer instruction boxes (outside the leaflet itself): the whole block is dropped.
# Found in Fluoxetine ("Front & Back Printing... 60 GSM Paper") and Gliclazide (a KRKA box in Slovenian).
ARTWORK_BLOCK = re.compile(
    r"record\s+number|front\s*&\s*back\s+printing|folded\s+size|\bgsm\s+paper|printing\s+clarity|"
    # "pharma code" with a space too (Simvastatin: "small pharma code may appear on the front / back panel")
    r"article\s+no\b|article\s+name|\bphc\b|pharma\s?code|black\s+u\b|woodfree|merilo|measure:\s*1:1|"
    r"dimenzije|izdelal|navodila|smer\s+branja|direction\s+of\s+reading|emb\.\s*mat|"
    # "148 mm ± 0,5" is a KRKA paper size (European decimal comma). An English tablet size "5.2 mm ± 0.2 mm" is safe.
    r"(?:prva|druga)\s+stran|smer\s+vlaken|direction\s+on\s+fibre|packaging\s+design|\d+\s*mm\s*±\s*\d+,\d",
    re.IGNORECASE,
)
# A line marking the last side of the leaflet in a print file: "150 x 600 mm / Front page".
# Everything below it is the printer's table (Fluoxetine).
PANEL_LABEL = re.compile(r"\b\d{3}\s*x\s*\d{3,4}\s*mm\b[\s\S]{0,20}\b(?:front|back)\s+page\b", re.IGNORECASE)
PHARMACODE_NUMBER = re.compile(r"^\s*\d{4,8}\s*$")
# The sign-off table of a proof sheet (Phenoxymethylpenicillin): "Prepared By", "Sign.", "Date :", "Regulatory"...
# These words were landing between the two columns inside sections 2, 3 and 4. A block is dropped only if
# *every* line is of this kind, so "Marketing Authorisation Holder" or a sentence with "Date" is not affected.
APPROVAL_LINE = re.compile(
    r"^(?:sign\.?|date\s*:?|prepared\s+by|reviewed\s*(?:&|and)\s*checked\s+by|approved\s+by|"
    r"(?:pkg\.?\s+)?development|regulatory|marketing|c?qa|mah|artwork|ref\.?\s*artwork\s*:.*|"
    r"colou?r\s+scheme\s*:.*|customer\s*/\s*livery\s*:.*|code\s*:\s*[A-Z0-9_\-]+|fonts?\s*:.*|"
    r"fonts?\s+size\s*:.*|header'?s?\s+font\s+size.*|generic\s+fonts?\s+size.*|leaflet\s+size\s*:.*)$",
    re.IGNORECASE,
)


def _artwork_filter(page, blocks):
    """
    Drop blocks that are outside the leaflet itself (all found by the §3.4 reading check):
      1) any block outside the TrimBox (the real paper edge) when the print file defines one (Apixaban, Gliclazide)
      2) everything below a "NNN x NNN mm / Front page" line (the printer's table in Fluoxetine)
      3) small barcode numbers at the top or bottom of the page ("8870", "955709")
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
# 2b) Reading blocks together with their lines
# ---------------------------------------------------------------------
# Same block split as get_text("blocks") (checked on the original 20 leaflets), but each line also keeps
# its position, its direction and whether it is bold.
TEXT_FLAGS = getattr(pymupdf, "TEXTFLAGS_BLOCKS", 0) or None


def _union(boxes):
    boxes = list(boxes)
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))


def _center(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def _read_blocks(page):
    """
    The blocks of one page: [{"bbox", "text", "lines": [{"bbox", "text", "bold"}]}]
    Rotated or vertical lines are dropped: in the original 20 leaflets every vertical line was a printer
    mark ("Pharmacode", "Half Fold: 300 mm", "ZEN-A-0278325-3t-GB-EX"), never leaflet text.
    (In Paracetamol a vertical printer code was glued to the end of section 6; in Simvastatin the vertical
    word "Simvastatin" landed in the middle of section 2.)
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
            if l["dir"][0] < 0.99:                      # not horizontal, left to right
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
    §3.4 of the proposal: "Running headers and footers are removed by discarding blocks that repeat
    at the same coordinates across pages". A short block with the same text (digits ignored, so
    "Page 1 of 6" = "Page 2 of 6") in the same place on two or more pages is a header or footer.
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
    """Information about the whole leaflet, computed once before the pages are ordered."""
    pages_blocks = [_read_blocks(doc[i]) for i in range(len(doc))]
    _mark_running_headers(pages_blocks)
    return {"blocks": pages_blocks, "table": None, "tables": []}


# ---------------------------------------------------------------------
# 2c) Tables: read row by row instead of column by column
# ---------------------------------------------------------------------
# The proposal (§3.4): "Multi-column layouts, nested warning boxes, and dosage tables can produce badly
# ordered output". In Warfarin the food table was read column by column: "Cranberry juice" ended up in
# one place and "Don't drink cranberry juice" in another, and a whole column came after the paragraph
# "Check with your doctor first".
# The fix: find_tables (the same algorithm as pdfplumber, the proposal's fallback parser), read row by row.
SECTION_HEADING_LINE = re.compile(r"^\s*[1-6]\s*[.)]?\s+(?:what|how|possible|contents)\b", re.IGNORECASE)


def _table_columns(t):
    """The x range [(x0, x1)] of every table column, taken from its cells."""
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
    The rows of a data table. The Warfarin table has no lines between rows, so each row start is found
    from where paragraphs begin in the columns (except the last column, "What to do", which can hold
    more than one paragraph per row).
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
    Returns (the blocks without the table lines, [one block per table with its lines in order]).
    Only 3 kinds of table are accepted; anything else (for example a frame around the whole page) is left alone:
      1) a data table: the first row holds short bold headers in every column -> each row becomes
         "header: cell | header: cell"
      2) the rest of a data table from the previous page (same columns, at the top of the page) -> same headers,
         and a row split across the two pages is joined back ("green leafy" + "vegetables contain large amounts of vitamin K")
      3) a small layout table (the inhaler step boxes in Salbutamol) -> cell by cell, left to right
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
                    prev_lines, idx, prev_cells = prev["last"]          # the split row: completed in its original place
                    for j, c in enumerate(cells):
                        prev_cells[j] = (prev_cells[j] + " " + c).strip()
                    prev_lines[idx] = _format_row(header, prev_cells)
                    continue
                out.append(_format_row(header, cells))
                last = (out, len(out) - 1, cells)
        else:
            # Layout table: only a single row with two or more cells. Row edges from find_tables are not
            # always exact (the country table at the end of Sertraline came out shifted), but with one row it doesn't matter.
            if t.row_count != 1 or sum(1 for c in t.rows[0].cells if c) < 2:
                continue
            kind = "layout"
            cells = [c for r in t.rows for c in r.cells if c]          # in order: row by row, left to right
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

        # The table lines are taken out of their original blocks (a block shrinks to what is left in it)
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
    The blocks of one page in reading order: [(x0, y0, x1, y1, [lines]), ...]
    On a two-column page, each "slice" between full-width titles is read left column first, then right.
    state = information about the whole leaflet (prepare_document). None = this page on its own.
    (Kept separate from extract_ordered_blocks so the order can be drawn on the page and checked by eye, §3.4.)
    """
    if state is None:
        state = {"blocks": {page_num: _read_blocks(page)}, "table": None, "tables": []}
    mid_x = page.rect.width / 2.0
    kept = []
    for b in _artwork_filter(page, state["blocks"][page_num]):
        if b.get("running"):
            continue                                   # header/footer repeated in the same place on every page
        if len(b["text"]) < 600 and ARTWORK_BLOCK.search(b["text"]):
            continue                                   # printer box: dropped whole
        lines = [{**l, "text": clean_line(l["text"])} for l in b["lines"]]
        lines = [l for l in lines if l["text"]]
        if not lines or all(APPROVAL_LINE.match(l["text"]) for l in lines):
            continue                                   # printer sign-off table
        kept.append({"bbox": b["bbox"], "lines": lines})

    kept, table_blocks = _linearise_tables(page, page_num, kept, state)
    text_blocks = [(*b["bbox"], [l["text"] for l in b["lines"]]) for b in kept] + table_blocks

    left_col, right_col = [], []
    for b in text_blocks:
        in_left, in_right = b[2] <= mid_x + 25, b[0] >= mid_x - 25
        if in_left and in_right:
            # A small block near the middle (like "or" between manufacturer names) goes to the column nearest
            # its centre, and is read only once (an earlier version put it in both columns).
            (left_col if (b[0] + b[2]) / 2 < mid_x else right_col).append(b)
        elif in_left:
            left_col.append(b)
        elif in_right:
            right_col.append(b)

    # A page with 3 or more columns (like the old Ibuprofen 2: a large sheet with 4 columns)
    columns, span_width = layout_columns(text_blocks, page.rect.width, page.rect.height)
    widths = [c[1] - c[0] for c in columns]
    if len(columns) >= 3 and max(widths) >= 1.7 * min(widths):
        LAST_LAYOUT_NOTES.append(page_num + 1)   # an unusually wide column: two columns may have merged
    if len(columns) >= 3:
        return order_by_columns(text_blocks, columns, page.rect.width, span_width)
    if len(left_col) >= 2 and len(right_col) >= 2:
        # A full-width block (a title, a box across the page) cuts the page into slices from top to bottom.
        # Each slice: left column, then right column. An earlier version put every wide block at the top of the
        # page, and read the header above the title at the end of the left column (Omeprazole: "PACKAGE LEAFLET:
        # INFORMATION FOR THE USER" landed in the middle of a warning sentence in section 2).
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
    """All the lines of one PDF in reading order: [{"page": 1, "text": "..."}, ...]"""
    LAST_LAYOUT_NOTES.clear()
    doc = pymupdf.open(pdf_path)
    state = prepare_document(doc)
    # Order every page first, then collect the lines: a table that continues on the next page
    # may still change the last row of the previous page.
    pages = [ordered_page_blocks(doc[n], n, state) for n in range(len(doc))]
    ordered = [{"page": n + 1, "text": l} for n, blocks in enumerate(pages) for *_, lines in blocks for l in lines]
    LAST_TABLES[:] = state["tables"]
    doc.close()
    return ordered


def build_document_text(lines):
    """
    Join all lines into one text (separated by \\n) and remember where each line starts and on which page.
    This way, when a chunk is cut, its real pages can be found from the positions of its first and last characters.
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
    """The page that the character at char_pos is on."""
    i = bisect.bisect_right(line_starts, char_pos) - 1
    return line_pages[max(i, 0)] if line_pages else 1


# =====================================================================
# 3) Finding the six section headings
# =====================================================================
# UK/EU (EMA/MHRA) leaflets always use these six section titles.
# _NAME is the medicine name inside a heading. It uses [^\n.:]{1,60}? instead of .*? so that it
# cannot "swallow" a long stretch of text between two headings and hide the real heading.
# A dot is allowed only between two digits (a decimal: "Warfarin 0.5 mg"), and the name may wrap
# onto a second line ("WHAT PHENOXYMETHYLPENICILLIN\nTABLET IS AND WHAT IT IS USED FOR").
_NAME = r"(?:[^\n.:]|\n|(?<=\d)\.(?=\d)){1,100}?"
SECTION_TITLES = {
    # Accepts "...and what it is used for", "...and what it is taken for" (Aspirin), "...and what are they used for"
    1: rf"what\s+{_NAME}\s+(?:is|are)\s+(?:and\s+what\s+(?:(?:it|they)\s+(?:is|are)|(?:is|are)\s+(?:it|they))\s+(?:used|taken)\s+for"
       rf"|(?:used|taken)\s+for|for)\b",
    2: r"(?:what\s+you\s+need\s+to\s+know\s+before\s+(?:you\s+)?(?:take|use|taking|using|are\s+given|give)"
       r"|before\s+(?:you\s+)?(?:take|use|taking|using)\s+(?:this|the|your)\s+medicine)\b",
    3: r"how\s+to\s+(?:take|use)\b",
    4: r"possible\s+side[\s\-]*effects\b",
    5: r"(?:how\s+to\s+store|storing\s+(?:this|the|your)\s+medicine)\b",
    # "Contents of the pack", and also the singular "Content of the pack" (lamotrigine Mylan, emc 8564)
    6: r"(?:contents?\s+of\s+the\s+pack|further\s+information)\b",
}

# If one of these words comes just before a title, it is a cross-reference, not a heading:
# "see section 4", "told you how to take".
CROSS_REF_BEFORE = re.compile(
    # \b means a whole word: "listed in" is a cross-reference, but "Simvastatin" or "Penicillin" is not
    r"\b(?:see|in|under|refer\s+to|listed\s+in|section|any|other|report|get|shown|told|know|"
    r"instructions\s+on|questions\s+on|advice\s+on|remember|forget)\s*[\"“'(]?\s*$",
    re.IGNORECASE,
)

TOC_MAX_GAP = 100   # in a table of contents the titles follow each other closely (a small gap in characters)
TOC_MIN_RUN = 3     # at least 3 titles in a row before it counts as a table of contents


def find_heading_candidates(text: str):
    """Every place that could be a section heading: [(start, end, section_num, numbered)]"""
    cands = []
    for num, title in SECTION_TITLES.items():
        # (a) a numbered heading, "2. What you need to know...": allowed anywhere in a line
        numbered = re.compile(rf"(?<![\w/.]){num}\s?[.)]\s+(?:{title})", re.IGNORECASE)
        # (b) a heading without a number, or "2 What...": only at the start of a line
        line_start = re.compile(rf"(?m)^[ \t]*(?:{num}[ \t]+)?(?:{title})", re.IGNORECASE)

        for pat, is_numbered in ((numbered, True), (line_start, False)):
            for m in pat.finditer(text):
                before = text[max(0, m.start() - 30):m.start()]
                if CROSS_REF_BEFORE.search(before):
                    continue
                starts_with_num = bool(re.match(rf"\s*{num}\b", m.group(0)))
                cands.append((m.start(), m.end(), num, is_numbered or starts_with_num))

    # If the same place was found twice (numbered and line-start), keep one
    cands.sort(key=lambda c: (c[0], -c[3]))
    dedup = []
    for c in cands:
        if dedup and c[0] < dedup[-1][1]:
            continue
        dedup.append(c)
    return dedup


def mark_toc(cands):
    """
    A table of contents = 3 or more titles very close together (in any order, because the two columns
    sometimes scramble it).
    If a number repeats inside the same group, the repeat is the start of the real text, not the contents list
    (like "...6. Contents of the pack  1. What Atorvastatin is..." right after the contents list).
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
    """Real headings must go in order 1 -> 6, so a title repeated inside the text never takes us backwards."""
    headings, current = [], 0
    for k, c in enumerate(cands):
        if not is_toc[k] and c[2] > current:
            headings.append((c[0], c[2]))
            current = c[2]
    return headings


def find_section_headings(text: str):
    """
    Returns:
      headings  : the real headings in order [(start, section_num)]
      toc_spans : where the table of contents was, to be removed [(start, end)]
    """
    all_cands = find_heading_candidates(text)

    # If the leaflet numbers its headings (4 or more sections have a number), trust the numbered ones first
    numbered_secs = {c[2] for c in all_cands if c[3]}
    cands = [c for c in all_cands if c[3]] if len(numbered_secs) >= 4 else all_cands

    is_toc = mark_toc(cands)
    headings = pick_in_order(cands, is_toc)

    # If a section is still missing, try to find it as an unnumbered heading at the start of a line
    missing = {n for n in range(1, 7)} - {h[1] for h in headings}
    if missing and cands is not all_cands:
        # A missing heading must come after the heading of the section before it. Without this check,
        # the unnumbered "Contents of the pack" line of the contents list (before section 1) was taken
        # as section 6, which blocked sections 1-5 (lamotrigine Mylan, emc 8564; error log E27).
        found_at = {num: pos for pos, num in headings}

        def after_previous(c):
            prev = [found_at[n] for n in found_at if n < c[2]]
            return not prev or c[0] > max(prev)

        extra = [c for c in all_cands if not c[3] and c[2] in missing and after_previous(c)]
        if extra:
            cands = sorted(cands + extra, key=lambda c: c[0])
            is_toc = mark_toc(cands)
            headings = pick_in_order(cands, is_toc)

    toc_spans = []
    for k, c in enumerate(cands):
        if is_toc[k]:
            # A contents entry ends at the end of its line, or before the next title if it is on the same line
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
    """The pieces of text [start, end) that are left after removing the table of contents."""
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
# 4) Cutting a section into chunks
# =====================================================================
# Section 4: frequency headings are structural boundaries, not ordinary text.
# Keep original character offsets so PDF page citations remain correct.
SIDE_EFFECT_FREQUENCY = re.compile(
    r"(?im)^[ \t]*(very[ \t]+common|very[ \t]+rare|uncommon|common|rare|not[ \t]+known)"
    r"[ \t]*[:：][ \t]*(?:\([^\n)]{0,120}\))?"
)


def _frequency_headings(section_text):
    """Return (original start, normalized heading) for explicit frequency labels."""
    headings = []
    for match in SIDE_EFFECT_FREQUENCY.finditer(section_text):
        label = re.sub(r"\s+", " ", match.group(1)).capitalize()
        heading = section_text[match.start():match.end()].strip()
        headings.append((match.start(), label, heading))
    return headings


def _plain_chunk_section(section_text, chunk_size, overlap):
    """Original token-based chunker; offsets always refer to section_text."""
    encoded = tokenizer(section_text, add_special_tokens=False,
                        return_offsets_mapping=True, truncation=False)
    input_ids, offsets = encoded["input_ids"], encoded["offset_mapping"]
    if not input_ids:
        return []
    stride = chunk_size - overlap
    if stride <= 0:
        raise ValueError("chunk_size must be greater than overlap")
    out = []
    for i in range(0, len(input_ids), stride):
        end_idx = min(i + chunk_size, len(input_ids))
        start_char = offsets[i][0]
        end_char = offsets[end_idx - 1][1]
        while start_char > 0 and not section_text[start_char - 1].isspace():
            start_char -= 1
        while end_char < len(section_text) and not section_text[end_char].isspace():
            end_char += 1
        chunk_str = section_text[start_char:end_char].strip()
        n_tok = len(tokenizer.encode(chunk_str, add_special_tokens=False))
        if n_tok > MAX_TOKEN_LIMIT:
            # Shorten at word boundaries, not in the middle of a medical term.
            while n_tok > MAX_TOKEN_LIMIT and end_char > start_char:
                end_char -= 1
                while end_char > start_char and not section_text[end_char - 1].isspace():
                    end_char -= 1
                chunk_str = section_text[start_char:end_char].strip()
                n_tok = len(tokenizer.encode(chunk_str, add_special_tokens=False))
        if chunk_str and (n_tok >= 15 or not out):
            out.append((re.sub(r"\s+", " ", chunk_str), n_tok, start_char, end_char))
        if i + chunk_size >= len(input_ids):
            break
    return out


def chunk_section_text_cleanly(section_text: str, chunk_size: int = CHUNK_SIZE,
                               overlap: int = CHUNK_OVERLAP, preserve_frequency: bool = False):
    """Chunk text; in Section 4 keep each frequency group separate.

    Returned start/end offsets always locate ORIGINAL text, never added context.
    """
    if not preserve_frequency:
        return _plain_chunk_section(section_text, chunk_size, overlap)

    headings = _frequency_headings(section_text)
    if not headings:
        return _plain_chunk_section(section_text, chunk_size, overlap)

    # Reporting instructions are not adverse reactions and must not inherit
    # the last frequency label (often "Not known").
    reporting = re.search(r"(?i)\bReporting\s+of\s+side\s+effects\b", section_text)
    reporting_start = reporting.start() if reporting else len(section_text)
    frequency_headings = [h for h in headings if h[0] < reporting_start]
    if not frequency_headings:
        return _plain_chunk_section(section_text, chunk_size, overlap)

    boundaries = [0] + [h[0] for h in frequency_headings]
    if reporting_start < len(section_text):
        boundaries.append(reporting_start)
    boundaries.append(len(section_text))
    boundaries = sorted(set(boundaries))

    result = []
    for index in range(len(boundaries) - 1):
        segment_start, segment_end = boundaries[index], boundaries[index + 1]
        segment = section_text[segment_start:segment_end]
        if not segment.strip():
            continue

        # The final reporting segment has no frequency label.
        is_reporting = segment_start >= reporting_start
        heading = next((h[2] for h in reversed(frequency_headings)
                        if h[0] <= segment_start), None) if not is_reporting else None
        for chunk_index, (chunk, n_tok, start, end) in enumerate(
                _plain_chunk_section(segment, chunk_size, overlap)):
            if heading and chunk_index > 0:
                prefix = f"Side-effect frequency: {heading} "
                while len(tokenizer.encode(prefix + chunk, add_special_tokens=False)) > MAX_TOKEN_LIMIT:
                    cut = chunk.rfind(" ")
                    if cut < 0:
                        chunk = ""
                        break
                    chunk = chunk[:cut].rstrip()
                if not chunk:
                    continue
                chunk = prefix + chunk
                n_tok = len(tokenizer.encode(chunk, add_special_tokens=False))
            result.append((chunk, n_tok, segment_start + start, segment_start + end))
    return result


# =====================================================================
# 5) The revision date, read from the leaflet itself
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
    """The first revision date found (for example '10/2025' or 'March 2026'), or 'unknown'."""
    m = REVISION_PATTERN.search(text)
    return re.sub(r"\s+", "", m.group(1)) if m and "/" in m.group(1) else (m.group(1) if m else "unknown")


def load_manifest(raw_dir: str) -> dict:
    """
    Read manifest.csv (written by build_corpus.py) -> {filename: row}
    It gives every chunk its licence number (PL) and active substance, and the revision date
    if the leaflet's own date could not be read.
    """
    path = os.path.join(raw_dir, "manifest.csv")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return {r["filename"]: r for r in csv.DictReader(f) if r.get("filename")}


# Device instructions after section 6 (Salbutamol: section 3 says "The instructions on how to use the
# inhaler are at the end of the leaflet"). This is not "Contents of the pack", so it gets its own name.
IFU_HEADING = re.compile(
    r"(?im)^[ \t]*(?:how\s+to\s+use\s+(?:the\s+|your\s+)?[^\n]{0,40}?"
    r"(?:inhaler|device|pen|injector|spray|nebuli[sz]er)\b|instructions\s+for\s+use\b)"
)
IFU_SECTION = "Instructions for use"


# =====================================================================
# 6) Processing one leaflet
# =====================================================================
def chunk_document(lines, medicine_name: str, filename: str, manifest: dict = None):
    """Turn the ordered lines of one leaflet into chunks. Returns (chunks, report_row, unassigned_text)."""
    text, line_starts, line_pages = build_document_text(lines)
    headings, toc_spans = find_section_headings(text)
    meta = (manifest or {}).get(filename, {})

    # Device instructions after section 6 become a section of their own (split the same way as the others)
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
            for chunk_text, n_tok, s, e in chunk_section_text_cleanly(
                sec_text, preserve_frequency=(sec_name == "Section 4")
            ):
                if not chunk_text:
                    continue
                chunks.append({
                    "medicine": medicine_name,
                    "filename": filename,
                    "section": sec_name,
                    "page": page_at(piece_start + s, line_starts, line_pages),
                    "page_end": page_at(max(piece_start + e - 1, piece_start), line_starts, line_pages),
                    "revision_date": revision,
                    "pl_number": meta.get("pl_number", ""),              # for the citation (§3.3.2)
                    "active_substance": meta.get("active_substance", ""),
                    "token_count": n_tok,
                    "content": chunk_text,
                })

    # Text before the first section (the intro) is not indexed, only logged
    first = headings[0][0] if headings else len(text)
    unassigned = " ".join(text[s:e] for s, e in remove_spans(0, first, toc_spans)).strip()
    unassigned = re.sub(r"\s+", " ", unassigned)

    # Exception, decided by hand and recorded in the manifest (§3.4: "logged for manual inspection"):
    # if the intro says something that sections 1-6 do not (like the fluoxetine box: "not for use under 18"),
    # it is indexed as the section "Front page".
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

    # Checks for the report: any missing section, missing date or large intro is a warning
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
    """The folder with the leaflet PDFs (data/medical/raw, or the older data/raw_leaflets)."""
    if os.path.exists(RAW_DATA_DIR) and any(f.lower().endswith(".pdf") for f in os.listdir(RAW_DATA_DIR)):
        return RAW_DATA_DIR
    fallback = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "raw_leaflets"))
    return fallback if os.path.exists(fallback) else RAW_DATA_DIR


def run_full_ingestion():
    """Process every PDF in the raw folder and write the chunks, the intro log and the report."""
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    raw_dir = resolve_raw_data_dir()
    pdf_files = sorted(f for f in os.listdir(raw_dir) if f.lower().endswith(".pdf"))

    # No duplicate check here: build_corpus.py already guarantees one leaflet per active substance
    manifest = load_manifest(raw_dir)
    print(f"\n📂 Found {len(pdf_files)} PDF files in {raw_dir}"
          f"  |  manifest: {len(manifest)} entries\n")

    all_chunks, reports, unassigned_log = [], [], []
    for idx, filename in enumerate(pdf_files, 1):
        medicine = filename.replace(".pdf", "").replace("_", " ").title()
        try:
            lines = extract_ordered_blocks(os.path.join(raw_dir, filename))
        except Exception as e:  # noqa: BLE001  (a broken file or incomplete download: carry on with the rest, say where)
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
        fields = []                       # every column (the row of a broken PDF has fewer columns)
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
