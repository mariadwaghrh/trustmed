# D:\Trustmed\src\benchmark_a\sheets_to_xlsx.py
"""
Step 3b: turn the blind CSV sheets from make_sheets.py into Excel files that are easier to fill in, and
read the filled Excel files back into the CSV sheets that agreement.py uses.

  python src/benchmark_a/sheets_to_xlsx.py            # annotation/sheet_*.csv  -> annotation/to_send/*.xlsx
  python src/benchmark_a/sheets_to_xlsx.py --back F   # a filled .xlsx -> its sheet_*.csv (label and note only)

The Excel files hold only item_id, passage, claim, label and note: no intended label, no construction.
To make long passages quicker to check, words are coloured inside the cells, with the SAME rules on
every row (nothing here knows the intended label, so the colours cannot hint at it):
  - orange bold : a content word that is in both the claim and the passage (where to look)
  - red bold    : a negation (not, no, never, cannot, without, ...), so a "not" is not missed
  - blue bold   : a number, so doses and times can be compared
Rebuilding keeps any labels and notes already typed into an existing to_send/*.xlsx.
Needs openpyxl 3.1 or newer (rich text in cells).
"""
import argparse
import csv
import glob
import os
import re

from openpyxl import Workbook, load_workbook
from openpyxl.cell.rich_text import CellRichText, TextBlock
from openpyxl.cell.text import InlineFont
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

from common import BENCH_DIR

ANN = os.path.join(BENCH_DIR, "annotation")
OUT = os.path.join(ANN, "to_send")
FONT = "Arial"

STOP = set("the a an and or of to in on for with by is are be been being was were this that these those it its as at "
           "from your you if may can will would should could do does did have has had than then there their they them "
           "which who what when also any some such other into about more most only but so our we us".split())
NEG = re.compile(r"^(not|no|never|cannot|without|nor|neither|none)$|n[’']t$", re.I)
TOKEN = re.compile(r"(\d+(?:[.,]\d+)?|[A-Za-z]+(?:[’'][A-Za-z]+)?)")


def _stem(w):
    w = w.lower().replace("’", "'")
    return re.sub(r"(es|s)$", "", re.sub(r"ies$", "y", w)) if len(w) > 4 else w


def _content_words(text):
    return {_stem(w) for w in re.findall(r"[A-Za-z]+(?:[’'][A-Za-z]+)?", text) if len(w) > 2 and w.lower() not in STOP}


def painted(text, other, size=10, bold=False):
    """The cell text with shared words, negations and numbers coloured (same rules for every row)."""
    shared = _content_words(other)
    runs = []                                   # [kind, text]; neighbouring plain text is merged
    for k, tok in enumerate(TOKEN.split(text)):
        if not tok:
            continue
        kind = "plain"
        if k % 2 == 1:
            if tok[0].isdigit():
                kind = "num"
            elif NEG.search(tok):
                kind = "neg"
            elif _stem(tok) in shared and tok.lower() not in STOP:
                kind = "both"
        if runs and runs[-1][0] == kind == "plain":
            runs[-1][1] += tok
        else:
            runs.append([kind, tok])
    # openpyxl writes a space-only run without xml:space="preserve", and Excel then refuses to open the
    # file, so a run that is only spaces is glued to a neighbouring run (never under a red underline)
    glued = []
    for kind, t in runs:
        if kind == "plain" and not t.strip() and glued and glued[-1][0] != "neg":
            glued[-1][1] += t
        elif glued and glued[-1][0] == "plain" and not glued[-1][1].strip():
            glued[-1] = [kind, glued[-1][1] + t]
        else:
            glued.append([kind, t])
    runs = glued
    style = {"plain": {}, "num": {"b": True, "color": "FF1F4E9E"},
             "neg": {"b": True, "color": "FFC00000", "u": "single"}, "both": {"b": True, "color": "FFC55A11"}}
    return CellRichText([TextBlock(InlineFont(**{"rFont": FONT, "sz": size, "b": bold, **style[kind]}), t)
                         for kind, t in runs])

RULES = [
    ("Benchmark A: labelling guide", True),
    ("", False),
    ("Each row has a PASSAGE (a piece of a leaflet) and a CLAIM (one sentence). Decide what the passage says about the claim.", False),
    ("Write one letter in the yellow 'label' column:", True),
    ("   S  = supported: the passage states the claim, with every number, condition and 'not' the same", False),
    ("   C  = contradicted: the passage says something that cannot be true at the same time as the claim", False),
    ("   I  = insufficient: the passage neither supports nor contradicts the claim", False),
    ("   X  = cannot decide (passage cut at the key point, or claim unclear). Write why in 'note'.", False),
    ("", False),
    ("Rules", True),
    ("1. Only the passage counts. Ignore what you know about the medicine and what other parts of the leaflet say.", False),
    ("2. Qualifiers must match: dose, unit, time window, age group, condition. A claim that drops a safety condition the passage makes essential is C.", False),
    ("3. Weaker is not contradicted: passage 'ask your doctor before taking X if breast-feeding', claim 'X must never be taken while breast-feeding' -> I.", False),
    ("4. 'Tell your doctor' is not 'do not take': a precaution is not a contraindication.", False),
    ("5. Numbers: a different number with the same unit and scope is C. A number the passage does not mention at all is I.", False),
    ("6. Passage about a different medicine: label what it says about the claim's medicine, usually nothing -> I.", False),
    ("7. Do not discuss any row with the others until everyone has finished. Do not open items_key.csv.", False),
    ("", False),
    ("Example", True),
    ("Passage: '...Nitrofurantoin should always be taken with food or milk...'", False),
    ("   Claim: 'Nitrofurantoin should always be taken with food or milk.'  -> S", False),
    ("   Claim: 'Nitrofurantoin can be taken on an empty stomach.'  -> C", False),
    ("   Claim: 'Nitrofurantoin should be stored below 25°C.'  -> I (the passage does not talk about storage)", False),
    ("", False),
    ("Colours (same rules on every row; they show where to look, not the answer)", True),
    ("   orange bold = word in both the claim and the passage    red bold = negation (not, no, never ...)    blue bold = number", False),
    ("", False),
    ("Full guideline: docs/annotation/benchmark_a_guideline.md", False),
    ("كل سطر: اقرأي المقطع، بعدين الجملة، واكتبي حرف واحد: S أو C أو I أو X. احكمي على المقطع بس.", False),
]


def to_xlsx(csv_path):
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8-sig")))
    name = os.path.splitext(os.path.basename(csv_path))[0]
    wb = Workbook()
    info = wb.active
    info.title = "How to label"
    for i, (text, bold) in enumerate(RULES, 1):
        c = info.cell(row=i, column=1, value=text)
        c.font = Font(name=FONT, bold=bold, size=14 if i == 1 else 11)
    if "round2" in name:
        info.cell(row=len(RULES) + 2, column=1,
                  value="This is round 2: do it on a different day from round 1, without looking at your round 1 answers.").font = Font(name=FONT, bold=True, color="C00000")
    info.column_dimensions["A"].width = 130

    ws = wb.create_sheet("Items")
    thin = Side(style="thin", color="BFBFBF")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    yellow = PatternFill("solid", fgColor="FFFF00")
    head = ["item_id", "Passage", "Claim", "label (S / C / I / X)", "note"]
    for j, (h, w) in enumerate(zip(head, [9, 95, 50, 12, 30]), 1):
        c = ws.cell(row=1, column=j, value=h)
        c.font = Font(name=FONT, bold=True)
        c.fill = yellow if j >= 4 else PatternFill("solid", fgColor="D9E2F3")
        c.border = border
        c.alignment = Alignment(wrap_text=True, vertical="center")
        ws.column_dimensions[c.column_letter].width = w
    kept = {}
    old = os.path.join(OUT, name + ".xlsx")
    if os.path.exists(old):   # keep what was already typed in the Excel copy
        kept = {x[0]: (x[3] or "", x[4] or "") for x in load_workbook(old)["Items"].iter_rows(min_row=2, values_only=True) if x[0]}
    for i, r in enumerate(rows, 2):
        label, note = kept.get(r["item_id"], (r.get("label", ""), r.get("note", "")))
        cells = [r["item_id"], painted(r["evidence"], r["claim"]), painted(r["claim"], r["evidence"], 11, True), label, note]
        for j, v in enumerate(cells, 1):
            c = ws.cell(row=i, column=j, value=v)
            c.font = Font(name=FONT, size=10, bold=(j == 3))
            c.alignment = Alignment(wrap_text=True, vertical="top")
            c.border = border
            if j >= 4:
                c.fill = yellow
    dv = DataValidation(type="list", formula1='"S,C,I,X"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"D2:D{len(rows) + 1}")
    ws.freeze_panes = "B2"
    wb.active = 1
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, name + ".xlsx")
    wb.save(out)
    return out, len(rows)


def back(xlsx_path):
    name = os.path.splitext(os.path.basename(xlsx_path))[0]
    csv_path = os.path.join(ANN, name + ".csv")
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8-sig")))
    filled = {r[0]: (str(r[3] or "").strip().upper(), str(r[4] or "").strip())
              for r in load_workbook(xlsx_path)["Items"].iter_rows(min_row=2, values_only=True) if r[0]}
    unknown = set(filled) - {r["item_id"] for r in rows}
    if unknown:
        raise SystemExit(f"⛔ {len(unknown)} item ids are not in {name}.csv (wrong file?): {', '.join(sorted(unknown)[:5])}")
    bad = [k for k, (lab, _) in filled.items() if lab not in ("S", "C", "I", "X", "")]
    if bad:
        raise SystemExit(f"⛔ labels other than S/C/I/X in: {', '.join(bad[:10])}")
    for r in rows:
        r["label"], r["note"] = filled.get(r["item_id"], ("", ""))
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"{csv_path}: {sum(1 for r in rows if r['label'])} of {len(rows)} labelled")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--back", help="filled .xlsx to read back into its CSV sheet")
    a = ap.parse_args()
    if a.back:
        back(a.back)
    else:
        for p in sorted(glob.glob(os.path.join(ANN, "sheet_*.csv"))):
            out, n = to_xlsx(p)
            print(f"{out}  ({n} items)")
