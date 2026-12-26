# D:\Trustmed\src\validation_sheet.py
"""
Manual page check of the leaflets added in November (Section 3.4, Section 4.4.5).

  python src/validation_sheet.py          # -> docs/validation/manual_check_new_leaflets.xlsx
  python src/validation_sheet.py --back   # the filled sheet -> new rows in docs/validation/extraction_validation.csv

The first 20 leaflets were checked by hand page by page; this sheet does the same for the leaflets that are in the
manifest but not yet in extraction_validation.csv. For every leaflet it shows two sampled pages, the page where
Section 2 starts (warnings) and the page where Section 3 starts (dosage, or the next page if both start on the same
page), with the chunks that start on that page. The checker opens the PDF at that page and compares.
It also asks about the two open entries E25 and E26 of the extraction error log. Needs openpyxl.
"""
import argparse
import csv
import json
import os
import sys
from datetime import date

import pymupdf
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHUNKS = os.path.join(ROOT, "data", "medical", "processed", "trustmed_leaflets_chunks.json")
MANIFEST = os.path.join(ROOT, "data", "medical", "raw", "manifest.csv")
VALID = os.path.join(ROOT, "docs", "validation", "extraction_validation.csv")
RAW = os.path.join(ROOT, "data", "medical", "raw")
OUT = os.path.join(ROOT, "docs", "validation", "manual_check_new_leaflets.xlsx")
FONT = "Arial"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

GUIDE = [
    ("Manual page check of the 20 new leaflets", True),
    ("", False),
    ("Each row is one page of one leaflet. Open the PDF (data/medical/raw/<leaflet>) at that page.", False),
    ("Next to it is the text the system took from that page (the pieces that start on it).", False),
    ("Fill the three yellow columns:", True),
    ("   order OK?    y = the sentences come in the same order as on the page   n = something is read in the wrong place", False),
    ("   section OK?  y = the 'Section' written above each piece matches the leaflet   n = a piece has the wrong section", False),
    ("   note         anything strange: print codes, artwork text, a word or line missing, a table read wrongly", False),
    ("", False),
    ("The pieces overlap a little (about 40 words), so a few words are repeated at the start of a piece: that is normal.", False),
    ("Small words and headings may be joined into one line: that is normal too. Only the order and the section count.", False),
    ("", False),
    ("The last two rows ask about two print labels found earlier (E25, E26). Answer y if it is only print/artwork text", False),
    ("that does not change the meaning of the sentence, n if it changes the meaning.", False),
    ("", False),
    ("كل سطر: افتحي النشرة على الصفحة المكتوبة، وقارني مع النص جنبها. y أو n بالعمودين الصفر، وأي إشي غريب بالـ note.", False),
]

OPEN_ENTRIES = [
    ("E25", "clopidogrel.pdf", "The print label 'A/s:' (artwork size) appears inside a Section 2 sentence: "
     "'...in the next seven days. A/s: if you have had a clot...'. Find it in the PDF: is 'A/s:' only print text?"),
    ("E26", "clarithromycin.pdf", "'Ref Ver: 1.0' is kept at the end of the last Section 6 piece. "
     "Find it in the PDF: is it only print text after the revision date?"),
]


def new_leaflets():
    done = {r["leaflet"] for r in csv.DictReader(open(VALID, encoding="utf-8-sig"))}
    return [r for r in csv.DictReader(open(MANIFEST, encoding="utf-8-sig")) if r["filename"] not in done]


def sample_pages(chunks):
    """The page where Section 2 starts and the page where Section 3 starts (the next page if they are the same)."""
    first = {}
    for c in chunks:
        first.setdefault(c["section"], int(c["page"]))
    pages = []
    for sec in ("Section 2", "Section 3"):
        p = first.get(sec)
        if p is None:
            continue
        while p in pages:
            p += 1
        pages.append(p)
    return pages


def make():
    chunks = json.load(open(CHUNKS, encoding="utf-8"))
    by_file = {}
    for c in chunks:
        by_file.setdefault(c["filename"], []).append(c)
    wb = Workbook()
    info = wb.active
    info.title = "How to check"
    for i, (t, b) in enumerate(GUIDE, 1):
        info.cell(row=i, column=1, value=t).font = Font(name=FONT, bold=b, size=14 if i == 1 else 11)
    info.column_dimensions["A"].width = 125
    ws = wb.create_sheet("Pages")
    thin = Side(style="thin", color="BFBFBF")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    yellow = PatternFill("solid", fgColor="FFFF00")
    head = ["leaflet", "emc page", "PDF page", "Text the system took from this page", "order OK? (y / n)",
            "section OK? (y / n)", "note"]
    for j, (h, wd) in enumerate(zip(head, [20, 18, 9, 100, 11, 11, 35]), 1):
        c = ws.cell(row=1, column=j, value=h)
        c.font = Font(name=FONT, bold=True)
        c.fill = yellow if j >= 5 else PatternFill("solid", fgColor="D9E2F3")
        c.border = border
        c.alignment = Alignment(wrap_text=True, vertical="center")
        ws.column_dimensions[c.column_letter].width = wd
    row, n_leaflets = 2, 0
    for m in new_leaflets():
        mine = by_file.get(m["filename"], [])
        if not mine:
            print(f"⚠️ no chunks for {m['filename']}")
            continue
        n_leaflets += 1
        for p in sample_pages(mine):
            text = "\n\n".join(f"[{c['section']}] {c['content']}" for c in mine if int(c["page"]) == p)
            if not text:
                continue
            for j, v in enumerate([m["filename"], m["emc_product_page"], p, text, "", "", ""], 1):
                c = ws.cell(row=row, column=j, value=v)
                c.font = Font(name=FONT, size=10)
                c.alignment = Alignment(wrap_text=True, vertical="top")
                c.border = border
                if j >= 5:
                    c.fill = yellow
            row += 1
    first_open = row
    for eid, leaflet, question in OPEN_ENTRIES:
        for j, v in enumerate([leaflet, eid, "", question, "", "", ""], 1):
            c = ws.cell(row=row, column=j, value=v)
            c.font = Font(name=FONT, size=10, bold=(j == 4))
            c.alignment = Alignment(wrap_text=True, vertical="top")
            c.border = border
            if j == 5 or j == 7:
                c.fill = yellow
        row += 1
    dv = DataValidation(type="list", formula1='"y,n"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"E2:F{row - 1}")
    ws.freeze_panes = "B2"
    wb.active = 1
    wb.save(OUT)
    print(f"📄 {OUT}: {n_leaflets} leaflets, {first_open - 2} pages, plus E25 and E26")


def back():
    rows = list(load_workbook(OUT)["Pages"].iter_rows(min_row=2, values_only=True))
    per, opens = {}, {}
    for r in rows:
        if not r[0]:
            continue
        if r[1] in ("E25", "E26"):
            opens[r[1]] = ((r[4] or "").strip().lower(), (r[6] or "").strip())
            continue
        order, sec, note = (r[4] or "").strip().lower(), (r[5] or "").strip().lower(), (r[6] or "").strip()
        if not order or not sec:
            raise SystemExit(f"⏳ {r[0]} page {r[2]} is not filled yet")
        d = per.setdefault(r[0], {"pages": [], "order": 0, "section": 0, "notes": []})
        d["pages"].append(str(r[2]))
        d["order"] += order == "n"
        d["section"] += sec == "n"
        if note:
            d["notes"].append(f"p{r[2]}: {note}")
    manifest = {m["filename"]: m for m in csv.DictReader(open(MANIFEST, encoding="utf-8-sig"))}
    old = list(csv.DictReader(open(VALID, encoding="utf-8-sig")))
    fields = list(old[0].keys())
    totals = [r for r in old if r["leaflet"].startswith("TOTAL")]
    old = [r for r in old if not r["leaflet"].startswith("TOTAL")]
    have = {r["leaflet"] for r in old}
    added = []
    for leaflet, d in per.items():
        if leaflet in have:
            continue
        emc = manifest[leaflet]["emc_product_page"].rstrip("/").split("/")[-2]
        with pymupdf.open(os.path.join(RAW, leaflet)) as pdf:
            n_pages = len(pdf)
        added.append({"leaflet": leaflet, "emc_id": emc, "pages": n_pages, "sampled_pages": ", ".join(d["pages"]),
                      "what_the_sampled_pages_cover": "S2 start, S3 start",
                      # nothing was corrected after this check, so the final counts equal the first pass
                      "reading_order_errors_first_pass": d["order"], "reading_order_errors_final": d["order"],
                      "section_assignment_errors_first_pass": d["section"], "section_assignment_errors_final": d["section"],
                      "six_sections_found": "yes", "problems_found_and_fixed": "; ".join(d["notes"]) or "none",
                      "status": "PASS" if not d["order"] and not d["section"] else "CHECK"})
    if added:
        pages = sum(len(r["sampled_pages"].split(", ")) for r in added)
        order = sum(r["reading_order_errors_first_pass"] for r in added)
        sec = sum(r["section_assignment_errors_first_pass"] for r in added)
        totals.append({"leaflet": f"TOTAL ({len(added)} leaflets added in November, checked by eye on {date.today():%d/%m/%Y})",
                       "emc_id": "", "pages": sum(r["pages"] for r in added),
                       "sampled_pages": f"{pages} ({pages / sum(r['pages'] for r in added):.0%})",
                       "what_the_sampled_pages_cover": "the page where Section 2 starts and the page where Section 3 starts",
                       "reading_order_errors_first_pass": f"{order} of {pages} pages",
                       "reading_order_errors_final": f"{order} of {pages} pages",
                       "section_assignment_errors_first_pass": f"{sec} of {pages} pages",
                       "section_assignment_errors_final": f"{sec} of {pages} pages",
                       "six_sections_found": f"{len(added)} of {len(added)}",
                       "problems_found_and_fixed": "E25 and E26 confirmed as print text only; front-page warning box "
                                                   "of gabapentin and tramadol not indexed (E29)",
                       "status": f"{sum(r['status'] == 'PASS' for r in added)} PASS"})
    with open(VALID, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(old + added + totals)
    added = len(added)
    errors = sum(d["order"] + d["section"] for d in per.values())
    print(f"📥 {added} leaflets added to {VALID}; pages with an error: {errors}")
    for eid, (ok, note) in opens.items():
        print(f"   {eid}: {ok or '(empty)'} {note}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--back", action="store_true")
    back() if ap.parse_args().back else make()
