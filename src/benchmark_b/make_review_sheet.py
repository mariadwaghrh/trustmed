# D:\Trustmed\src\benchmark_b\make_review_sheet.py
"""
Team review of Benchmark B (Section 3.5.2: every gold answer, gold passage and answerability flag is
checked by two team members). One Excel sheet per person, so nobody sees the other's answer.

  python src/benchmark_b/make_review_sheet.py          # 1. makes review/review_<name>.xlsx for the three of us
  python src/benchmark_b/make_review_sheet.py --back   # 2. reads the filled sheets -> reviewer column of questions.csv

A name is written next to a question only if that person answered y on exactly the text that is in questions.csv now.
A question marked n: fix it in questions_draft.csv, run build_benchmark_b.py, then --back, then step 1 again. Step 1
then makes new sheets (review_<name>_2.xlsx) holding only the questions that still miss that person's name.
A filled sheet is never overwritten. Needs openpyxl.
"""
import argparse
import csv
import glob
import json
import os
import re
import sys

from openpyxl import Workbook, load_workbook
from openpyxl.cell.rich_text import CellRichText, TextBlock
from openpyxl.cell.text import InlineFont
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DIR = os.path.join(BASE, "data", "benchmarks", "benchmark_b")
QUESTIONS = os.path.join(DIR, "questions.csv")
REVIEW_DIR = os.path.join(DIR, "review")
CHUNKS = os.path.join(BASE, "data", "medical", "processed", "trustmed_leaflets_chunks.json")
RAW = os.path.join(BASE, "data", "medical", "raw")
FONT = "Arial"
TEAM = ["maria", "leen", "hala"]
QUOTES = str.maketrans({"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-"})
PAIRS = [("maria", "leen"), ("leen", "hala"), ("hala", "maria")]  # question i goes to PAIRS[i % 3]

HEAD = ["qid", "Medicine", "Answerable", "Question", "Gold answer", "Where (section, page)",
        "Passage from the leaflet", "Why no answer (for 'no')", "Leaflet file", "OK? (y / n)", "What is wrong"]
WIDTHS = [7, 14, 11, 40, 45, 14, 80, 35, 20, 10, 35]
OK_COL, WRONG_COL = HEAD.index("OK? (y / n)") + 1, HEAD.index("What is wrong") + 1

GUIDE = [
    ("Benchmark B: question review", True),
    ("", False),
    ("Each row is a question a patient might ask, with the correct answer written from the leaflet.", False),
    ("The questions are a draft written with AI, so please really check them. Work alone, without AI.", False),
    ("", False),
    ("Answerable = yes. Check three things:", True),
    ("   1. Does the passage really say what the gold answer says (numbers, conditions, 'not')? The key sentence is bold red.", False),
    ("   2. Does the gold answer actually answer the question?", False),
    ("   3. Is the question worded like a normal person, not copied from the leaflet?", False),
    ("Answerable = no:", True),
    ("   Open the leaflet in data/medical/raw and search it (Ctrl+F). Is it true that it does not answer the question?", False),
    ("   y = I searched and the leaflet really has no answer.   n = I found an answer (write where).", True),
    ("", False),
    ("Write in the yellow column: y = OK   |   n = something is wrong. If n, write what is wrong next to it.", False),
    ("", False),
    ("كل سطر: تأكدي إنه الجواب موجود بالمقطع وإنه بيجاوب السؤال. للأسئلة اللي ما إلها جواب: افتحي النشرة وتأكدي إنها فعلاً ما بتحكي عنها.", False),
]


def read_questions():
    with open(QUESTIONS, encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        return list(rd), rd.fieldnames


def load_chunks():
    """Same chunk_id rule as benchmark_a/common.py."""
    out, counters = {}, {}
    with open(CHUNKS, encoding="utf-8") as f:
        for c in json.load(f):
            stem = os.path.splitext(c["filename"])[0]
            n = counters.get(stem, 0)
            counters[stem] = n + 1
            out[f"{stem}-{n:03d}"] = c["content"]
    return out


def passages(row, chunks):
    ids = [i for i in row["gold_chunk_ids"].split("|") if i]
    text = "\n\n----- also in this passage -----\n\n".join(chunks[i] for i in ids)
    start = plain(row.get("list_start"))
    if start and start not in plain(text):  # the list opens in an earlier passage, so show that one too
        stem = ids[0].rsplit("-", 1)[0]
        first = next(c for i, c in chunks.items() if i.rsplit("-", 1)[0] == stem and start in plain(c))
        text = f"----- the list starts here -----\n\n{first}\n\n----- the list goes on: the gold passage -----\n\n{text}"
    return text


def shown(row, chunks):
    """What the reviewer is asked to approve, in sheet order."""
    where = f'{row["gold_section"]}, p. {row["gold_page"]}' if row["gold_chunk_ids"] else ""
    pdf = re.sub(r"\W+", "_", row["medicine"].lower()).strip("_") + ".pdf"
    pdf = pdf if os.path.exists(os.path.join(RAW, pdf)) else "no leaflet for it"
    return [row["qid"], row["medicine"], row["answerable"], row["question"], row["gold_answer"], where,
            passages(row, chunks), row["note"], pdf]


def flat(v):
    return re.sub(r"\s+", " ", str(v or "")).strip()


def plain(v):
    return flat(v).translate(QUOTES).lower()


def mark_phrase(text, *phrases):
    """The passage with the key sentences in bold red. False if one of them is not found."""
    spans, found = [], True
    for phrase in phrases:
        pattern = r"\s+".join(re.escape(w) for w in phrase.translate(QUOTES).split())
        hits = [m.span() for m in re.finditer(pattern, text.translate(QUOTES), re.I)] if pattern else []
        spans += hits
        found = found and bool(hits)
    if not spans:
        return text, False
    spans.sort()
    parts, at = [], 0
    for a, b in spans:
        if a > at:
            parts.append(TextBlock(InlineFont(rFont=FONT, sz=10), text[at:a]))
        parts.append(TextBlock(InlineFont(rFont=FONT, sz=10, b=True, color="C00000"), text[a:b]))
        at = b
    if at < len(text):
        parts.append(TextBlock(InlineFont(rFont=FONT, sz=10), text[at:]))
    return CellRichText(*parts), found


def names_in(row):
    return {n.strip().lower() for n in row["reviewer"].split(",") if n.strip()}


def answers(path):
    """{qid: (the shown cells, ok, what is wrong)} of one sheet."""
    ws = load_workbook(path)["Questions"]
    out = {}
    for r in ws.iter_rows(min_row=2, values_only=True):
        if r[0]:
            out[r[0]] = (r[:OK_COL - 1], flat(r[OK_COL - 1]).lower(), flat(r[WRONG_COL - 1]))
    return out


def sheets_of(name):
    """This person's sheets, oldest round first."""
    found = []
    for p in glob.glob(os.path.join(REVIEW_DIR, f"review_{name}*.xlsx")):
        m = re.fullmatch(rf"review_{name}(?:_(\d+))?\.xlsx", os.path.basename(p))
        if m:
            found.append((int(m.group(1) or 1), p))
        else:
            print(f"⚠️ {os.path.basename(p)} is not a name this script makes, so it is not read")
    return sorted(found)


def write_sheet(path, rows, chunks):
    wb = Workbook()
    info = wb.active
    info.title = "How to review"
    for i, (t, b) in enumerate(GUIDE, 1):
        info.cell(row=i, column=1, value=t).font = Font(name=FONT, bold=b, size=14 if i == 1 else 11)
    info.column_dimensions["A"].width = 120

    ws = wb.create_sheet("Questions")
    thin = Side(style="thin", color="BFBFBF")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    yellow = PatternFill("solid", fgColor="FFFF00")
    for j, (h, w) in enumerate(zip(HEAD, WIDTHS), 1):
        c = ws.cell(row=1, column=j, value=h)
        c.font = Font(name=FONT, bold=True)
        c.fill = yellow if j >= OK_COL else PatternFill("solid", fgColor="D9E2F3")
        c.alignment = Alignment(wrap_text=True, vertical="center")
        c.border = border
        ws.column_dimensions[c.column_letter].width = w
    not_marked = []
    for i, r in enumerate(rows, 2):
        vals = shown(r, chunks)
        if vals[6]:
            vals[6], found = mark_phrase(vals[6], *filter(None, (r["gold_phrase"], r.get("list_start"))))
            if not found:
                not_marked.append(r["qid"])
        for j, v in enumerate(vals + ["", ""], 1):
            c = ws.cell(row=i, column=j, value=v)
            c.font = Font(name=FONT, size=10, bold=(j == 4))
            c.alignment = Alignment(wrap_text=True, vertical="top")
            c.border = border
            if j >= OK_COL:
                c.fill = yellow
    dv = DataValidation(type="list", formula1='"y,n"', allow_blank=True)
    ws.add_data_validation(dv)
    letter = ws.cell(row=1, column=OK_COL).column_letter
    dv.add(f"{letter}2:{letter}{len(rows) + 1}")
    ws.freeze_panes = "E2"
    wb.active = 1
    info.sheet_view.tabSelected = False
    wb.save(path)
    return not_marked


def make():
    rows, _ = read_questions()
    chunks = load_chunks()
    os.makedirs(REVIEW_DIR, exist_ok=True)
    for name in TEAM:
        mine = [r for i, r in enumerate(rows) if name in PAIRS[i % 3] and name not in names_in(r)]
        if not mine:
            print(f"✅ {name}: nothing left to review")
            continue
        old = sheets_of(name)
        n = 1
        if old:
            n, last = old[-1]
            filled = sum(1 for _, ok, wrong in answers(last).values() if ok or wrong)
            n += 1 if filled else 0  # a sheet with answers is kept; an empty one is made again
        path = os.path.join(REVIEW_DIR, f"review_{name}{'' if n == 1 else f'_{n}'}.xlsx")
        not_marked = write_sheet(path, mine, chunks)
        no = sum(r["answerable"] == "no" for r in mine)
        print(f"📄 {os.path.basename(path)}: {len(mine)} questions ({len(mine) - no} with an answer, {no} without)")
        if not_marked:
            print(f"   key sentence not marked in: {not_marked}")


def back():
    rows, fields = read_questions()
    chunks = load_chunks()
    now = {r["qid"]: [flat(v) for v in shown(r, chunks)] for r in rows}
    ok_names = {r["qid"]: [] for r in rows}
    problems = []
    for name in TEAM:
        latest, stale = {}, set()
        for _, path in sheets_of(name):
            for qid, (cells, ok, wrong) in answers(path).items():
                if not ok and not wrong:
                    continue
                if [flat(v) for v in cells] != now.get(qid):
                    stale.add(qid)
                    continue
                latest[qid] = (ok, wrong)
        if not latest and not stale:
            print(f"⏳ {name}: no answers yet")
            continue
        n_ok = 0
        for qid, (ok, wrong) in latest.items():
            if ok == "y" and not wrong:
                ok_names[qid].append(name)
                n_ok += 1
            elif ok in ("y", "n"):
                problems.append((qid, name, f"{ok}: {wrong or '(no reason written)'}"))
            else:
                problems.append((qid, name, f"answer is '{ok}', not y or n. {wrong}".strip()))
        total = sum(name in PAIRS[i % 3] for i in range(len(rows)))
        print(f"📥 {name}: {n_ok} of {total} approved")
        stale -= set(latest)
        if stale:
            print(f"   the text changed after the review, needs a new look: {sorted(stale)}")
    for r in rows:
        r["reviewer"] = ", ".join(ok_names[r["qid"]])
    tmp = QUESTIONS + ".tmp"
    with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, QUESTIONS)
    if problems:
        print("\n🔎 To discuss and fix:")
        for qid, name, what in sorted(problems):
            print(f"   {qid} ({name}) {what}")
    done = sum(len(names_in(r)) >= 2 for r in rows)
    print(f"\n{'✅' if done == len(rows) else '⏳'} {done} of {len(rows)} questions have two reviewers")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Benchmark B review sheets")
    p.add_argument("--back", action="store_true", help="read the filled sheets into questions.csv")
    back() if p.parse_args().back else make()
