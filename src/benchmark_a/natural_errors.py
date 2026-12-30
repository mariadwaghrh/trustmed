# D:\Trustmed\src\benchmark_a\natural_errors.py
"""
The natural errors of Benchmark A (Section 3.5.1): claims of the system's own Benchmark B answers that the students
labelled contradicted (claim_gold.csv, gold = C).

Planned: about 40. Found: only the claims labelled C, because the system rarely contradicted the leaflets
(decided on 2026-12-30 to add all of them, however few).

A Benchmark A pair is one claim with ONE passage, but the B labels were given against all the passages the
system read. So the three students say, for each claim, which passage says the opposite (or 0 if no single
passage does). The passage that at least two of them name becomes the evidence of the pair. The label itself
is not given again: it is the B label (contradicted).

  python src/benchmark_a/natural_errors.py sheets   # natural/to_send/natural_<name>.xlsx, the same rows for all three
  python src/benchmark_a/natural_errors.py back     # their answers -> new rows at the end of benchmark_a_final.csv

Run 'back' only once, before split.py.
"""
import argparse
import os
import shutil
import sys
from collections import Counter

from common import BENCH_DIR, categorize, read_csv, split_sentences, write_csv

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(SRC, "benchmark_b")]

B_DIR = os.path.join(os.path.dirname(BENCH_DIR), "benchmark_b")
B_GOLD = os.path.join(B_DIR, "labels", "claim_gold.csv")
ANSWERS = os.path.join(B_DIR, "results", "answers_unguarded.jsonl")
A_FINAL = os.path.join(BENCH_DIR, "benchmark_a_final.csv")
OUT = os.path.join(BENCH_DIR, "natural")
SEND = os.path.join(OUT, "to_send")
KEY = os.path.join(OUT, "key.csv")
CHOICES = os.path.join(OUT, "choices.csv")
TEAM = ["maria", "leen", "hala"]


def claims():
    import json
    answers = {}
    for line in open(ANSWERS, encoding="utf-8"):
        a = json.loads(line)
        answers[a["qid"]] = a
    rows = [r for r in read_csv(B_GOLD) if r["gold"].strip().upper() == "C"]
    return [(r, answers[r["qid"]]) for r in rows]


def sheets():
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.worksheet.datavalidation import DataValidation
    from claim_sheets import passages_text
    from sheets_to_xlsx import FONT, painted
    if os.path.exists(KEY):
        raise SystemExit(f"⛔ {KEY} exists: the sheets were already made.")
    rows = claims()
    os.makedirs(SEND, exist_ok=True)
    write_csv(KEY, [{"row_id": f"N{i}", "claim_id": r["claim_id"]} for i, (r, _) in enumerate(rows, 1)],
              ["row_id", "claim_id"])
    guide = [
        ("Benchmark A: the passage of each natural error", True), ("", False),
        ("These sentences come from the system's own answers. Two of you already labelled each one C (contradicted)", False),
        ("against these passages. This sheet does NOT ask for a label again.", False),
        ("It asks only: which passage says the opposite of the sentence?", True),
        ("Write its number (1 to 5). If no single passage says the opposite, write 0.", False),
        ("Work alone, without ChatGPT or any AI.", False),
    ]
    for name in TEAM:
        wb = Workbook()
        info = wb.active
        info.title = "How to fill"
        for i, (text, bold) in enumerate(guide, 1):
            info.cell(row=i, column=1, value=text).font = Font(name=FONT, bold=bold, size=14 if i == 1 else 11)
        info.column_dimensions["A"].width = 120
        ws = wb.create_sheet("Claims")
        thin = Side(style="thin", color="BFBFBF")
        border = Border(left=thin, right=thin, top=thin, bottom=thin)
        yellow = PatternFill("solid", fgColor="FFFF00")
        head = ["row", "Question", "Sentence", "Passages the system read", "Passage that says the opposite (1-5, or 0)",
                "note"]
        for j, (h, wd) in enumerate(zip(head, [8, 30, 40, 100, 16, 30]), 1):
            c = ws.cell(row=1, column=j, value=h)
            c.font = Font(name=FONT, bold=True)
            c.fill = yellow if j >= 5 else PatternFill("solid", fgColor="D9E2F3")
            c.border = border
            c.alignment = Alignment(wrap_text=True, vertical="center")
            ws.column_dimensions[c.column_letter].width = wd
        for i, (r, a) in enumerate(rows, 2):
            ptext = passages_text(a["passages"])
            cells = [f"N{i - 1}", a["question"], painted(r["claim"], ptext, 11, True), painted(ptext, r["claim"]), "", ""]
            for col, v in enumerate(cells, 1):
                c = ws.cell(row=i, column=col, value=v)
                c.font = Font(name=FONT, size=10, bold=(col == 3))
                c.alignment = Alignment(wrap_text=True, vertical="top")
                c.border = border
                if col >= 5:
                    c.fill = yellow
        dv = DataValidation(type="list", formula1='"0,1,2,3,4,5"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"E2:E{len(rows) + 1}")
        ws.freeze_panes = "B2"
        wb.active = 1
        wb.save(os.path.join(SEND, f"natural_{name}.xlsx"))
        print(f"📄 natural_{name}.xlsx: {len(rows)} sentences")


def back():
    from openpyxl import load_workbook
    final = read_csv(A_FINAL)
    if any(r["construction"].startswith("natural") for r in final):
        raise SystemExit(f"⛔ {A_FINAL} already has natural errors: 'back' was run before.")
    key = {r["row_id"]: r["claim_id"] for r in read_csv(KEY)}
    picks = {cid: {} for cid in key.values()}
    for name in TEAM:
        for r in load_workbook(os.path.join(SEND, f"natural_{name}.xlsx"))["Claims"].iter_rows(min_row=2, values_only=True):
            if not r[0]:
                continue
            v = str(r[4] if r[4] is not None else "").strip()
            if v not in {"0", "1", "2", "3", "4", "5"}:
                raise SystemExit(f"⛔ {name} {r[0]}: '{r[4]}' is not a number from 0 to 5")
            picks[key[r[0]]][name] = int(v)
    out, log = [], []
    n = len(final)
    for r, a in claims():
        votes = picks[r["claim_id"]]
        num, count = Counter(votes.values()).most_common(1)[0]
        log.append({"claim_id": r["claim_id"], **{f"pick_{k}": votes[k] for k in TEAM},
                    "chosen": num if count >= 2 else "", "kept": "yes" if count >= 2 and num else "no"})
        if count < 2 or num == 0:
            print(f"⚠️ {r['claim_id']}: no passage named by two students, not added")
            continue
        p = a["passages"][num - 1]
        # the category follows the sentence of the passage that the claim contradicts, as for the other pairs
        cat = categorize(r["claim"], p["section"]) or next(
            (c for s in split_sentences(p["content"]) if (c := categorize(s, p["section"]))), "")
        n += 1
        out.append({"item_id": f"A{n:03d}", "group_id": r["qid"], "gold_label": "contradicted",
                    "label_source": f"Benchmark B claim label ({r['how']}); passage named by {count} of 3",
                    "intended_label": "contradicted", "construction": f"natural:{r['claim_id']}", "category": cat,
                    "medicine": p["medicine"], "chunk_id": p["chunk_id"], "section": p["section"], "page": p["page"],
                    "evidence": p["content"], "claim": r["claim"]})
    write_csv(CHOICES, log, list(log[0].keys()))
    if out:
        shutil.copy(A_FINAL, os.path.join(OUT, "benchmark_a_final_before_natural.csv"))
        write_csv(A_FINAL, final + out, list(final[0].keys()))
    print(f"🧾 {len(out)} natural errors added -> {A_FINAL} ({len(final) + len(out)} pairs). Choices: {CHOICES}")
    for r in out:
        print(f"   {r['item_id']} {r['construction']} {r['chunk_id']} {r['category'] or '⚠️ no category'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["sheets", "back"])
    {"sheets": sheets, "back": back}[ap.parse_args().step]()
