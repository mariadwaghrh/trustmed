# D:\Trustmed\src\benchmark_a\discussion_sheets.py
"""
Step 4b: the items two annotators labelled differently, as one Excel file per pair, so that the two can
discuss them (Section 3.5.4), and the decisions back into disagreement_log.csv.

  python src/benchmark_a/discussion_sheets.py          # disagreement_log.csv -> annotation/discussion/*.xlsx
  python src/benchmark_a/discussion_sheets.py --back   # the 'final' column -> resolved_label in the log

Then run agreement.py again: an item left empty here goes to the third student.
A file shows the two labels, so the third student must not open it. The intended label and how the claim was
made are not in it. Files that already have answers are not overwritten. Needs openpyxl.
"""
import argparse
import os
import sys

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

from common import BENCH_DIR, normalize_label, read_csv, write_csv
from sheets_to_xlsx import FONT, painted

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ANN = os.path.join(BENCH_DIR, "annotation")
LOG = os.path.join(ANN, "disagreement_log.csv")
OUT = os.path.join(ANN, "discussion")
SHORT = {"supported": "S", "contradicted": "C", "insufficient": "I", "exclude": "X"}
WIDTHS = [9, 85, 45, 10, 10, 30, 14, 35]
FINAL, WHY = 6, 7  # column positions from 0


def guide(a, b, third):
    return [
        (f"Discussion: {a} and {b}", True),
        ("", False),
        ("You gave these claims different labels. Read the passage again together and agree on one label.", False),
        ("Write it in the yellow 'final' column, with a few words on why.", False),
        ("If you do not agree, leave 'final' empty. The third student then decides. Do not force an agreement.", False),
        (f"{third} must not open this file, because {third} may have to decide without seeing the two labels.", True),
        ("No AI. Only the passage counts, as in the labelling guide (S, C, I, X).", False),
        ("", False),
        ("اقرأوا المقطع مع بعض واتفقوا على حرف واحد. إذا ما اتفقتوا اتركوها فاضية، والثالثة بتقرر.", False),
    ]


def pairs():
    out = {}
    for d in read_csv(LOG):
        out.setdefault((d["annotator_1"], d["annotator_2"]), []).append(d)
    return out


def path_of(pair):
    return os.path.join(OUT, f"discuss_{pair[0]}_{pair[1]}.xlsx")


def answers(path):
    """{item_id: (final, why)}"""
    ws = load_workbook(path)["Items"]
    return {r[0]: (str(r[FINAL] or "").strip(), str(r[WHY] or "").strip())
            for r in ws.iter_rows(min_row=2, values_only=True) if r[0]}


def make():
    key = {k["item_id"]: k for k in read_csv(os.path.join(ANN, "items_key.csv"))}
    os.makedirs(OUT, exist_ok=True)
    thin = Side(style="thin", color="BFBFBF")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    yellow = PatternFill("solid", fgColor="FFFF00")
    for (a, b), items in sorted(pairs().items()):
        path = path_of((a, b))
        if os.path.exists(path) and any(any(v) for v in answers(path).values()):
            print(f"⏭️ {os.path.basename(path)} already has answers, kept")
            continue
        wb = Workbook()
        info = wb.active
        info.title = "How to discuss"
        third = key[items[0]["item_id"]]["adjudicator"]
        for i, (text, bold) in enumerate(guide(a, b, third), 1):
            info.cell(row=i, column=1, value=text).font = Font(name=FONT, bold=bold, size=14 if i == 1 else 11)
        info.column_dimensions["A"].width = 120

        ws = wb.create_sheet("Items")
        head = ["item_id", "Passage", "Claim", a, b, "notes", "final (S / C / I / X)", "why"]
        for j, (h, w) in enumerate(zip(head, WIDTHS), 1):
            c = ws.cell(row=1, column=j, value=h)
            c.font = Font(name=FONT, bold=True)
            c.fill = yellow if j > FINAL else PatternFill("solid", fgColor="D9E2F3")
            c.alignment = Alignment(wrap_text=True, vertical="center")
            c.border = border
            ws.column_dimensions[c.column_letter].width = w
        for i, d in enumerate(items, 2):
            k = key[d["item_id"]]
            notes = " / ".join(f"{n}: {t}" for n, t in ((a, d["note_1"]), (b, d["note_2"])) if t)
            cells = [d["item_id"], painted(k["evidence"], k["claim"]), painted(k["claim"], k["evidence"], 11, True),
                     SHORT[d["label_1"]], SHORT[d["label_2"]], notes,
                     SHORT.get(d["resolved_label"], d["resolved_label"]), d["resolution_note"]]
            for j, v in enumerate(cells, 1):
                c = ws.cell(row=i, column=j, value=v)
                c.font = Font(name=FONT, size=12 if j in (4, 5) else 10, bold=j in (3, 4, 5))
                c.alignment = Alignment(wrap_text=True, vertical="top")
                c.border = border
                if j > FINAL:
                    c.fill = yellow
        dv = DataValidation(type="list", formula1='"S,C,I,X"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"G2:G{len(items) + 1}")
        ws.freeze_panes = "B2"
        wb.active = 1
        info.sheet_view.tabSelected = False
        wb.save(path)
        print(f"📄 {os.path.basename(path)}: {len(items)} items")


def back():
    rows = read_csv(LOG)
    by_id = {r["item_id"]: r for r in rows}
    for pair in sorted(pairs()):
        path = path_of(pair)
        if not os.path.exists(path):
            print(f"⏳ {os.path.basename(path)} is missing")
            continue
        got = answers(path)
        for item_id, (final, why) in got.items():
            r = by_id.get(item_id)
            if r is None or (r["annotator_1"], r["annotator_2"]) != pair:
                raise SystemExit(f"⛔ {item_id} in {os.path.basename(path)} is not a disagreement of this pair")
            if final and not normalize_label(final):
                raise SystemExit(f"⛔ {item_id}: '{final}' is not S, C, I or X")
            r["resolved_label"], r["resolution_note"] = normalize_label(final) or "", why
        print(f"📥 {os.path.basename(path)}: {sum(bool(f) for f, _ in got.values())} of {len(got)} agreed")
    write_csv(LOG, rows, list(rows[0].keys()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--back", action="store_true", help="read the decisions into disagreement_log.csv")
    back() if p.parse_args().back else make()
