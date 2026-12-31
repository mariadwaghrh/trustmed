# D:\Trustmed\src\benchmark_b\error_sheet.py
"""
Error analysis (Section 5.11, Table 5.23): every false accept and every false reject on the test data, one row each,
for a student to read and assign to the first stage that went wrong.

  Benchmark A test (fixed claim and passage): false accepts = failing pairs released, false rejects = supported
  pairs withheld. Retrieval, generation and splitting cannot be the cause here, only the NLI model.
  Benchmark B test (the system's own answers, claim-level checking): the same, per labelled claim.

Settings are the frozen ones (selection.json, guard_choice.json). The sheet shows the scores the system gave, the
student label and the passages, but suggests no stage: the student decides. No AI tools.

  python src/benchmark_b/error_sheet.py          # labels/errors/errors_to_check.xlsx
  python src/benchmark_b/error_sheet.py --back   # Table 5.23 counts -> results/error_analysis.json
  python src/benchmark_b/error_sheet.py --back --sheet errors_complete.xlsx   # read another filled copy
"""
import argparse
import collections
import csv
import json
import os
import sys

import numpy as np
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
A = os.path.join(ROOT, "data", "benchmarks", "benchmark_a")
B = os.path.join(ROOT, "data", "benchmarks", "benchmark_b")
OUT = os.path.join(B, "labels", "errors")
SHEET = os.path.join(OUT, "errors_to_check.xlsx")
RESULT = os.path.join(B, "results", "error_analysis.json")
STAGES = ["retrieval", "generation", "splitting", "nli_condition", "nli_false_contradiction", "nli_other"]
FONT = "Calibri"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

RULES = [
    ("Error analysis: guide", True), ("", False),
    ("Each row is a mistake of the system on the test data: a failing claim that was released (false accept)", False),
    ("or a supported claim that was withheld (false reject). Decide the FIRST stage that went wrong:", False),
    ("   retrieval               the passage that holds the answer was not among the passages (Benchmark B only)", False),
    ("   generation              the passage was there, but the answer changed or added something (Benchmark B only)", False),
    ("   splitting               a condition, a number or a 'not' was lost, or the claim was cut wrongly (B only)", False),
    ("   nli_condition           the claim is true only for some patients, and the model accepted it for all", False),
    ("   nli_false_contradiction a conditional sentence was read as a contradiction", False),
    ("   nli_other               rewording, medical terms or numbers were not understood", False),
    ("", False),
    ("Benchmark A rows have one fixed passage, so only the three nli_ stages are possible there.", True),
    ("Write one short sentence in 'why'. Mark up to 5 clear rows with 'x' in 'good example' for the chapter.", False),
    ("E = entailment score, C = contradiction score (after scaling). Released if C < 0.70 and E >= 0.15.", False),
    ("No AI tools.", False), ("", False),
    ("كل سطر: غلطة من النظام. اختاري أول مرحلة غلطت من القائمة، واكتبي ليش بجملة قصيرة.", False),
]


def softmax(z, t):
    z = np.asarray(z, dtype=float) / t
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def status(e, c, te, tc):
    return "contradicted" if c >= tc else "supported" if e >= te else "insufficient"


def errors():
    sel = json.load(open(os.path.join(A, "results", "selection.json")))
    t, te, tc = sel["temperature"], sel["tau_e"], sel["tau_c"]
    out = []
    sc = csv.DictReader(open(os.path.join(A, "results", "scores_cross-encoder-nli-deberta-v3-base.csv"),
                             encoding="utf-8-sig"))
    ev = {r["item_id"]: r for r in csv.DictReader(open(os.path.join(A, "benchmark_a_split.csv"), encoding="utf-8-sig"))}
    for r in sc:
        if r["split"] != "test":
            continue
        p = softmax([float(r["logit_entailment"]), float(r["logit_contradiction"]), float(r["logit_neutral"])], t)
        st = status(p[0], p[1], te, tc)
        gold = r["gold_label"]
        kind = ("false accept" if gold != "supported" and st == "supported" else
                "false reject" if gold == "supported" and st != "supported" else None)
        if kind:
            e = ev[r["item_id"]]
            out.append({"id": r["item_id"], "bench": "A", "kind": kind, "question": "(Benchmark A: no question)",
                        "claim": e["claim"], "gold": gold, "system": st, "E": p[0], "C": p[1],
                        "passages": [f"[{e['medicine']} | {e['section']} | page {e['page']}]\n{e['evidence']}"]})
    answers = {json.loads(l)["qid"]: json.loads(l) for l in open(os.path.join(B, "results", "answers_unguarded.jsonl"),
                                                                   encoding="utf-8")}
    text = {r["claim_id"]: r for r in csv.DictReader(open(os.path.join(B, "labels", "claim_gold.csv"), encoding="utf-8-sig"))}
    names = {"S": "supported", "C": "contradicted", "I": "insufficient"}
    for line in open(os.path.join(B, "results", "guard_scores.jsonl"), encoding="utf-8"):
        row = json.loads(line)
        if row["split"] != "test":
            continue
        a = answers[row["qid"]]
        for c in row["claims"]:
            gold = text[c["claim_id"]]["gold"]
            if gold not in names:      # declined (D) and undecided (X) claims are not counted, as in Section 5.7
                continue
            p = softmax(c["passage"], t)
            st = status(p[:, 0].max(), p[:, 1].max(), te, tc)
            kind = ("false accept" if gold != "S" and st == "supported" else
                    "false reject" if gold == "S" and st != "supported" else None)
            if kind:
                out.append({"id": c["claim_id"], "bench": "B", "kind": kind, "question": a["question"],
                            "claim": text[c["claim_id"]]["claim"], "gold": names[gold], "system": st,
                            "E": p[:, 0].max(), "C": p[:, 1].max(), "answer": a["answer"],
                            "passages": [f"[{q['medicine']} | {q['section']} | page {q['page']}]\n{q['content'].strip()}"
                                         for q in a["passages"]]})
    return out


def make():
    if os.path.exists(SHEET):
        raise SystemExit(f"⛔ {SHEET} exists.")
    rows = errors()
    os.makedirs(OUT, exist_ok=True)
    wb = Workbook()
    info = wb.active
    info.title = "How to check"
    for i, (txt, bold) in enumerate(RULES, 1):
        info.cell(row=i, column=1, value=txt).font = Font(name=FONT, bold=bold, size=14 if i == 1 else 11)
    info.column_dimensions["A"].width = 120
    ws = wb.create_sheet("Errors")
    thin = Side(style="thin", color="BFBFBF")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    yellow = PatternFill("solid", fgColor="FFFF00")
    head = [("id", 9), ("bench", 6), ("mistake", 12), ("Question", 28), ("Claim", 38), ("Student label", 11),
            ("System", 11), ("E", 6), ("C", 6), ("first stage that went wrong", 20), ("why", 30), ("good example", 8),
            ("Whole answer (B)", 30)] + [(f"Passage {i}", 60) for i in range(1, 6)]
    for j, (h, wd) in enumerate(head, 1):
        c = ws.cell(row=1, column=j, value=h)
        c.font = Font(name=FONT, bold=True)
        c.alignment = Alignment(wrap_text=True, vertical="center")
        c.border = border
        c.fill = yellow if 10 <= j <= 12 else PatternFill("solid", fgColor="D9E2F3")
        ws.column_dimensions[c.column_letter].width = wd
    for i, r in enumerate(rows, 2):
        vals = [r["id"], r["bench"], r["kind"], r["question"], r["claim"], r["gold"], r["system"], round(r["E"], 2),
                round(r["C"], 2), "", "", "", r.get("answer", "")] + r["passages"] + [""] * (5 - len(r["passages"]))
        for j, v in enumerate(vals, 1):
            c = ws.cell(row=i, column=j, value=v)
            c.font = Font(name=FONT, size=10, bold=(j == 5))
            c.alignment = Alignment(wrap_text=True, vertical="top")
            c.border = border
            if 10 <= j <= 12:
                c.fill = yellow
        longest = max(len(p) for p in r["passages"])
        ws.row_dimensions[i].height = min(409, 14 * (longest // 63 + 3))
    dv = DataValidation(type="list", formula1='"' + ",".join(STAGES) + '"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"J2:J{len(rows) + 1}")
    ws.freeze_panes = "F2"
    wb.active = 1
    wb.save(SHEET)
    n = collections.Counter((r["bench"], r["kind"]) for r in rows)
    print(f"📄 {len(rows)} errors {dict(n)} -> {SHEET}")


def back(sheet=SHEET):
    ws = load_workbook(sheet if os.path.isabs(sheet) else os.path.join(OUT, sheet))["Errors"]
    counts = {s: {"false accept": 0, "false reject": 0} for s in STAGES}
    empty, examples = [], []
    for r in ws.iter_rows(min_row=2, values_only=True):
        if not r[0]:
            continue
        stage = str(r[9] or "").strip()
        if stage not in STAGES:
            empty.append(r[0])
            continue
        counts[stage][r[2]] += 1
        if str(r[11] or "").strip().lower() == "x":
            examples.append({"id": r[0], "stage": stage, "why": r[10], "claim": r[4], "E": r[7], "C": r[8]})
    if empty:
        raise SystemExit(f"⛔ no stage yet for {len(empty)} rows: {empty[:8]}")
    json.dump({"sheet": os.path.basename(sheet), "counts": counts, "examples": examples},
              open(RESULT, "w", encoding="utf-8"), indent=2)
    for s, v in counts.items():
        print(f"   {s:25} false accepts {v['false accept']:3}  false rejects {v['false reject']:3}")
    print(f"📄 {RESULT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--back", action="store_true")
    ap.add_argument("--sheet", default=SHEET, help="the filled sheet to read with --back")
    x = ap.parse_args()
    back(x.sheet) if x.back else make()
