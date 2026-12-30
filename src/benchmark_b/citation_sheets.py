# D:\Trustmed\src\benchmark_b\citation_sheets.py
"""
Citation correctness (Section 5.7.1, Table 5.17): do the citations the system shows point to the right place?

The claims checked are every claim of the Benchmark B test answers that claim-level checking RELEASES, with the
citation the running system would show for it: the passage with the highest entailment score (NLIGuardrail picks
the same passage). Settings come from selection.json and guard_choice.json, as in guard_benchmark_b.py.

Two students check each claim on their own, at three levels, each stricter than the one before (Section 3.13.4):
  1. leaflet   : the cited leaflet is the leaflet of the medicine the question is about
  2. section   : the cited section of that leaflet is the section where this information belongs
  3. supports  : the cited passage itself says what the claim says
The third student decides every disagreement without seeing the two answers. No AI tools.

  python src/benchmark_b/citation_sheets.py          # labels/citations/to_send/citations_<name>.xlsx (hala, leen)
  python src/benchmark_b/citation_sheets.py --back   # agreement + decide_maria.xlsx for the disagreements
  python src/benchmark_b/citation_sheets.py --final  # Table 5.17 -> results/citations.json
"""
import argparse
import csv
import json
import os
import random
import sys

import numpy as np
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
ROOT = os.path.dirname(SRC)
BENCH = os.path.join(ROOT, "data", "benchmarks", "benchmark_b")
OUT = os.path.join(BENCH, "labels", "citations")
SEND = os.path.join(OUT, "to_send")
KEY = os.path.join(OUT, "citations.csv")
RESULT = os.path.join(BENCH, "results", "citations.json")
CHECKERS = ["hala", "leen"]
THIRD = "maria"
LEVELS = [("leaflet", "Right leaflet? (y / n)"), ("section", "Right section? (y / n)"),
          ("supports", "Passage says the claim? (y / n)")]
FONT = "Calibri"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

RULES = [
    ("Citation check: guide", True), ("", False),
    ("Each row is a claim that the system RELEASED, with the passage it cites as its source.", False),
    ("Answer three questions with y or n in the yellow columns:", True),
    ("   1. Right leaflet?  Is the cited leaflet the leaflet of the medicine the question is about?", False),
    ("   2. Right section?  Is the cited section the section of that leaflet where this information belongs?", False),
    ("      (If 1 is n, write n here too.)", False),
    ("   3. Passage says the claim?  Does the cited passage itself state what the claim says,", False),
    ("      with the same numbers, conditions and 'not'? (Same rule as S in the claim labels.)", False),
    ("", False),
    ("Do not discuss any row with the others until everyone has finished. No AI tools.", False),
    ("", False),
    ("كل سطر: جملة النظام طلّعها، والمقطع اللي استشهد فيه. جاوبي y أو n على الأسئلة التلاتة بالأعمدة الصفرا.", False),
]


def softmax(z, t):
    z = np.asarray(z, dtype=float) / t
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def released_claims():
    sel = json.load(open(os.path.join(ROOT, "data", "benchmarks", "benchmark_a", "results", "selection.json")))
    ch = json.load(open(os.path.join(BENCH, "results", "guard_choice.json")))
    assert ch["aggregation"] == "max" and ch["unit"] == "passage"
    t, te, tc = sel["temperature"], sel["tau_e"], sel["tau_c"]
    answers = {json.loads(l)["qid"]: json.loads(l) for l in open(os.path.join(BENCH, "results", "answers_unguarded.jsonl"),
                                                                   encoding="utf-8")}
    text = {r["claim_id"]: r["claim"] for r in csv.DictReader(open(os.path.join(BENCH, "labels", "claim_gold.csv"),
                                                                     encoding="utf-8-sig"))}
    out = []
    for line in open(os.path.join(BENCH, "results", "guard_scores.jsonl"), encoding="utf-8"):
        row = json.loads(line)
        if row["split"] != "test" or not row["claims"]:
            continue
        status, best = [], []
        for c in row["claims"]:
            p = softmax(c["passage"], t)            # columns: entailment, contradiction, neutral
            e, k = p[:, 0].max(), p[:, 1].max()
            status.append("C" if k >= tc else "S" if e >= te else "I")
            best.append(int(p[:, 0].argmax()))
        if all(s == "S" for s in status):           # the answer is released
            a = answers[row["qid"]]
            for c, b in zip(row["claims"], best):
                out.append({"claim_id": c["claim_id"], "qid": row["qid"], "medicine": a["medicine"],
                            "question": a["question"], "claim": text[c["claim_id"]],
                            "cited": a["passages"][b]})
    return out


def make():
    if os.path.exists(KEY):
        raise SystemExit(f"⛔ {KEY} exists: the sheets were already made.")
    rows = released_claims()
    os.makedirs(SEND, exist_ok=True)
    with open(KEY, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["claim_id", "qid", "medicine", "claim", "cited_medicine", "cited_section",
                                          "cited_page", "cited_chunk_id"])
        w.writeheader()
        for r in rows:
            p = r["cited"]
            w.writerow({"claim_id": r["claim_id"], "qid": r["qid"], "medicine": r["medicine"], "claim": r["claim"],
                        "cited_medicine": p["medicine"], "cited_section": p["section"], "cited_page": p["page"],
                        "cited_chunk_id": p.get("chunk_id", "")})
    for name in CHECKERS:
        mine = rows[:]
        random.Random(f"citations-{name}").shuffle(mine)
        write(os.path.join(SEND, f"citations_{name}.xlsx"), mine, RULES)
    print(f"📄 {len(rows)} released claims from {len({r['qid'] for r in rows})} answers, "
          f"one sheet each for {CHECKERS} -> {SEND}")


def write(path, rows, rules, need=None):
    wb = Workbook()
    info = wb.active
    info.title = "How to check"
    for i, (text, bold) in enumerate(rules, 1):
        info.cell(row=i, column=1, value=text).font = Font(name=FONT, bold=bold, size=14 if i == 1 else 11)
    info.column_dimensions["A"].width = 120
    ws = wb.create_sheet("Citations")
    thin = Side(style="thin", color="BFBFBF")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    yellow, grey = PatternFill("solid", fgColor="FFFF00"), PatternFill("solid", fgColor="D9D9D9")
    head = [("claim_id", 10), ("Question", 35), ("Claim", 40), ("Cited leaflet | section | page", 22),
            ("Cited passage", 90)] + [(h, 13) for _, h in LEVELS] + [("note", 25)]
    for j, (h, wd) in enumerate(head, 1):
        c = ws.cell(row=1, column=j, value=h)
        c.font = Font(name=FONT, bold=True)
        c.alignment = Alignment(wrap_text=True, vertical="center")
        c.border = border
        c.fill = yellow if j >= 6 else PatternFill("solid", fgColor="D9E2F3")
        ws.column_dimensions[c.column_letter].width = wd
    for i, r in enumerate(rows, 2):
        p = r["cited"]
        vals = [r["claim_id"], r["question"], r["claim"], f"{p['medicine']} | {p['section']} | page {p['page']}",
                p["content"].strip(), "", "", "", ""]
        for j, v in enumerate(vals, 1):
            c = ws.cell(row=i, column=j, value=v)
            c.font = Font(name=FONT, size=10, bold=(j == 3))
            c.alignment = Alignment(wrap_text=True, vertical="top")
            c.border = border
            if j >= 6:
                c.fill = grey if (need and j <= 8 and not need[r["claim_id"]][j - 6]) else yellow
        lines = sum(max(1, -(-len(t) // 95)) for t in p["content"].split("\n"))
        ws.row_dimensions[i].height = min(409, 14 * lines + 8)
    dv = DataValidation(type="list", formula1='"y,n"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"F2:H{max(len(rows) + 1, 2)}")
    ws.freeze_panes = "D2"
    wb.active = 1
    wb.save(path)


def read(path):
    ws = load_workbook(path)["Citations"]
    got = {}
    for r in ws.iter_rows(min_row=2, values_only=True):
        if r[0]:
            vals = [str(v or "").strip().lower() for v in r[5:8]]
            for v in vals:
                if v and v not in ("y", "n"):
                    raise SystemExit(f"⛔ {path} {r[0]}: '{v}' is not y or n")
            got[r[0]] = (vals, str(r[8] or "").strip())
    return got


def back():
    from sklearn.metrics import cohen_kappa_score
    key = list(csv.DictReader(open(KEY, encoding="utf-8-sig")))
    a, b = (read(os.path.join(SEND, f"citations_{n}.xlsx")) for n in CHECKERS)
    missing = [k["claim_id"] for k in key if not all(a.get(k["claim_id"], ([""] * 3,))[0])
               or not all(b.get(k["claim_id"], ([""] * 3,))[0])]
    if missing:
        raise SystemExit(f"⛔ {len(missing)} rows still empty, e.g. {missing[:5]}")
    for i, (lev, _) in enumerate(LEVELS):
        x = [a[k["claim_id"]][0][i] for k in key]
        y = [b[k["claim_id"]][0][i] for k in key]
        same = sum(p == q for p, q in zip(x, y))
        kap = cohen_kappa_score(x, y) if len(set(x + y)) > 1 else float("nan")
        print(f"   {lev}: agreement {same}/{len(key)}, kappa {kap:.3f}")
    need = {k["claim_id"]: [a[k["claim_id"]][0][i] != b[k["claim_id"]][0][i] for i in range(3)] for k in key}
    todo = [k for k in key if any(need[k["claim_id"]])]
    rows = {r["claim_id"]: r for r in released_claims()}
    path = os.path.join(SEND, f"decide_{THIRD}.xlsx")
    if todo and not os.path.exists(path):
        rules = [("Citation check: deciding the disagreements", True), ("", False),
                 ("The two students did not agree on these rows. Fill only the yellow cells; grey means they agreed.",
                  False), ("", False)] + RULES[3:]
        write(path, [rows[k["claim_id"]] for k in todo], rules, need)
    print(f"📄 {len(todo)} rows with a disagreement -> {path if todo else 'none'}")


def final():
    key = list(csv.DictReader(open(KEY, encoding="utf-8-sig")))
    a, b = (read(os.path.join(SEND, f"citations_{n}.xlsx")) for n in CHECKERS)
    path = os.path.join(SEND, f"decide_{THIRD}.xlsx")
    d = read(path) if os.path.exists(path) else {}
    table = {}
    for i, (lev, _) in enumerate(LEVELS):
        ok = 0
        for k in key:
            x, y = a[k["claim_id"]][0][i], b[k["claim_id"]][0][i]
            v = x if x == y else d.get(k["claim_id"], ([""] * 3, ""))[0][i]
            if not v:
                raise SystemExit(f"⛔ no decision yet for {k['claim_id']} ({lev})")
            ok += v == "y"
        table[lev] = {"checked": len(key), "correct": ok, "rate": ok / len(key)}
    json.dump({"n_claims": len(key), "levels": table}, open(RESULT, "w", encoding="utf-8"), indent=2)
    for lev, v in table.items():
        print(f"   {lev}: {v['correct']}/{v['checked']} = {v['rate']:.3f}")
    print(f"📄 {RESULT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--back", action="store_true")
    ap.add_argument("--final", action="store_true")
    x = ap.parse_args()
    back() if x.back else final() if x.final else make()
