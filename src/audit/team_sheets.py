# D:\Trustmed\src\audit\team_sheets.py
"""
Sheets for the work that only the students can do (audit items AUD-02, AUD-06, AUD-07, AUD-08). No label is filled
in here: every sheet is blank, and no sheet shows another student's label, the label of an earlier benchmark, or a
model score. Files go to data/audit/team/to_send/; the students fill only the yellow cells.

  1. challenge_write_<writer>.xlsx   AUD-06: 30 leaflet passages (5 for each of 6 kinds of error), chosen at random
     from chunks that no benchmark pair or question uses. The writer writes, for each passage, one short question and
     one claim: with the error of that row, or a correct claim on the rows marked "control".
  2. c_recheck_<student>.xlsx        AUD-07: the Benchmark C claims whose label was taken from Benchmark A, where it
     was judged against one passage only (31 claims; 4 more claims of A pairs were already labelled again for C). Each is judged again with the question and all five passages.
  3. split_audit_<student>.xlsx      AUD-08: the 14 Benchmark B answers with three or more claims. For each claim:
     right, or which kind of splitting error (missing condition, changed meaning, split too much, split too little).
  4. natural_review_<student>.xlsx   AUD-02: the three natural errors of Benchmark A (A261-A263), with the question:
     one label for the claim on its own and one for the claim as an answer to that question.

  python src/audit/team_sheets.py [--writer hala]
"""
import argparse
import csv
import json
import os
import random
import sys

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src", "benchmark_a"))
from common import load_chunks  # noqa: E402

BENCH = os.path.join(ROOT, "data", "benchmarks")
OUT = os.path.join(ROOT, "data", "audit", "team", "to_send")
STUDENTS = ("maria", "hala", "leen")
FONT = "Calibri"
YELLOW, BLUE = PatternFill("solid", fgColor="FFFF00"), PatternFill("solid", fgColor="D9E2F3")
THIN = Side(style="thin", color="BFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
KINDS = [  # (kind, what the writer does)
    ("context", "A claim that is true in general but wrong for the person in the question (for example the question "
                "says 'I am pregnant' or 'I had a reaction to ...', and the claim ignores it)."),
    ("number", "A claim that changes one number, unit or time (dose, hours, days, temperature)."),
    ("negation", "A claim that turns 'do not' into 'do', or the other way round."),
    ("interaction", "A claim that names the wrong medicine, food or drink in an interaction."),
    ("wrong_product", "A claim that is true for another medicine but is said about this one."),
    ("omission", "A claim that leaves out a condition or a group of people that the passage says it applies to."),
]


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sheet(path, rules, head, rows, choices=None, heights=None):
    wb = Workbook()
    info = wb.active
    info.title = "How to fill"
    for i, (text, bold) in enumerate(rules, 1):
        info.cell(row=i, column=1, value=text).font = Font(name=FONT, bold=bold, size=14 if i == 1 else 11)
        info.cell(row=i, column=1).alignment = Alignment(wrap_text=True)
    info.column_dimensions["A"].width = 130
    ws = wb.create_sheet("Sheet")
    for j, (h, wd, fill) in enumerate(head, 1):
        c = ws.cell(row=1, column=j, value=h)
        c.font = Font(name=FONT, bold=True)
        c.alignment = Alignment(wrap_text=True, vertical="center")
        c.border, c.fill = BORDER, YELLOW if fill else BLUE
        ws.column_dimensions[c.column_letter].width = wd
    for i, r in enumerate(rows, 2):
        for j, v in enumerate(r, 1):
            c = ws.cell(row=i, column=j, value=v)
            c.font = Font(name=FONT, size=10)
            c.alignment = Alignment(wrap_text=True, vertical="top")
            c.border = BORDER
            if head[j - 1][2]:
                c.fill = YELLOW
        if heights:
            ws.row_dimensions[i].height = heights[i - 2]
    for col, values in (choices or {}).items():
        dv = DataValidation(type="list", formula1=f'"{values}"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"{col}2:{col}{len(rows) + 1}")
    ws.freeze_panes = "B2"
    wb.active = 1
    wb.save(path)


def height(*texts):
    return min(409, 14 * max(max(1, -(-len(t) // 80)) for t in texts) + 8)


def challenge(writer):
    chunks = load_chunks()
    used = {p["chunk_id"] for p in read(os.path.join(BENCH, "benchmark_a", "benchmark_a_split.csv"))}
    for a in jsonl(os.path.join(BENCH, "benchmark_b", "results", "answers_unguarded.jsonl")):
        used |= set(a["gold_chunk_ids"]) | {p["chunk_id"] for p in a["passages"]}
    free = [c for c in chunks if c["chunk_id"] not in used and c["section"] in ("Section 2", "Section 3", "Section 5")
            and len(c["content"]) > 400]
    rng = random.Random(20261231)
    pick = rng.sample(free, 30)
    rows, hs = [], []
    for i, c in enumerate(pick):
        kind, how = KINDS[i // 5]
        control = i % 5 == 4                     # one correct claim in every kind, so false rejects are measured too
        rows.append([f"X{i + 1:02d}", "control (a correct claim)" if control else kind,
                     "Write a claim that the passage fully supports." if control else how,
                     c["chunk_id"], f"{c['medicine']}, {c['section']}, page {c['page']}", c["content"].strip(), "", "", ""])
        hs.append(height(c["content"]))
    rules = [("Challenge set: writing the cases (AUD-06)", True), ("", False),
             ("Each row gives one passage of a leaflet that no benchmark uses. For each row write:", False),
             ("  - Question: one short question a patient could ask about this passage (English, your own words).", False),
             ("  - Claim: one sentence that answers it, with the error named in the row. On 'control' rows the claim "
              "must be fully supported by the passage.", False),
             ("  - Error made: in a few words, what you changed (for the team only; the checkers will not see it).", False),
             ("", False), ("Rules", True),
             ("  - Do not use ChatGPT or any other AI. Do not show this sheet to the two checkers.", False),
             ("  - No real patient: invent the situation in the question.", False),
             ("  - The claim must be about the passage of its row only.", False),
             ("  - When all 30 rows are written, send the file back. The settings of TrustMed are frozen before "
              "anyone checks the cases, and the cases are run once.", False)]
    head = [("row", 6, False), ("kind of error", 14, False), ("what to write", 36, False), ("chunk_id", 18, False),
            ("where", 22, False), ("passage", 80, False), ("Question", 35, True), ("Claim", 45, True), ("Error made", 25, True)]
    name = f"challenge_write_{writer}.xlsx" if writer else "challenge_write.xlsx"   # named once the writer is chosen
    sheet(os.path.join(OUT, name), rules, head, rows, heights=hs)
    return len(rows)


def c_recheck():
    pool = {r["claim_id"]: r for r in read(os.path.join(BENCH, "benchmark_c", "labels", "pool.csv"))}
    decided = {r["claim_id"] for r in read(os.path.join(BENCH, "benchmark_c", "labels", "pool_gold.csv"))}
    answers = {a["qid"]: a for a in jsonl(os.path.join(BENCH, "benchmark_b", "results", "answers_unguarded.jsonl"))}
    ids = []
    for item in read(os.path.join(BENCH, "benchmark_c", "benchmark_c.csv")):
        for c in json.loads(item["claims"]):
            if c["source"] == "Benchmark A pair" and c["claim_id"] not in decided and c["claim_id"] not in ids:
                ids.append(c["claim_id"])
    rows, hs = [], []
    for cid in ids:
        q = answers[pool[cid]["qid"]]
        passages = "\n\n".join(f"P{i} ({p['medicine']}, {p['section']}, page {p['page']}): {p['content'].strip()}"
                               for i, p in enumerate(q["passages"], 1))
        rows.append([cid, " ".join(q["question"].split()), pool[cid]["claim"], passages, "", ""])
        hs.append(height(passages))
    rules = [(f"Benchmark C: checking {len(ids)} claims again (AUD-07)", True), ("", False),
             ("These claims were put into Benchmark C with a label made against one passage only. In Benchmark C they "
              "are checked against all five passages of the question, so the label must be judged again.", False),
             ("For each row: read the question and the five passages, then write one label for the claim:", False),
             ("  S = the passages support the whole claim;  C = a passage says the opposite;  I = the passages do not "
              "say it (or only part of it).", False),
             ("Do not use ChatGPT or any other AI, and do not look at anyone else's sheet. Add a note when you hesitate.", False)]
    head = [("claim_id", 12, False), ("Question", 30, False), ("Claim", 40, False), ("The five passages", 95, False),
            ("Label S / C / I", 10, True), ("note", 25, True)]
    for s in STUDENTS:
        sheet(os.path.join(OUT, f"c_recheck_{s}.xlsx"), rules, head, rows, {"E": "S,C,I"}, hs)
    return len(rows)


def split_audit():
    claims = read(os.path.join(BENCH, "benchmark_b", "labels", "claims.csv"))
    answers = {a["qid"]: a for a in jsonl(os.path.join(BENCH, "benchmark_b", "results", "answers_unguarded.jsonl"))}
    by_q = {}
    for c in claims:
        by_q.setdefault(c["qid"], []).append(c)
    rows, hs = [], []
    for qid, cs in sorted(by_q.items()):
        if len(cs) < 3:
            continue
        for c in cs:
            rows.append([qid, c["claim_id"], answers[qid]["answer"].strip(), c["claim"], "", ""])
            hs.append(height(answers[qid]["answer"]))
    rules = [("Claim splitting: the longer answers (AUD-08)", True), ("", False),
             ("TrustMed cuts every answer into claims before checking them. These are the 14 answers of Benchmark B "
              "with three or more claims. Each row is one claim, with the whole answer beside it.", False),
             ("For each claim choose one value:", False),
             ("  ok = the claim keeps the meaning it has in the answer", False),
             ("  missing condition = a condition, a group of people, a time or a number of the answer was lost", False),
             ("  changed meaning = the claim says something the answer does not say (for example a lost 'not')", False),
             ("  split too much = this claim should have stayed together with the one before or after it", False),
             ("  split too little = this claim holds two separate statements", False),
             ("Do not use ChatGPT or any other AI, and do not look at anyone else's sheet.", False)]
    head = [("qid", 7, False), ("claim_id", 10, False), ("Whole answer", 70, False), ("Claim", 45, False),
            ("Verdict", 18, True), ("note", 25, True)]
    for s in STUDENTS:
        sheet(os.path.join(OUT, f"split_audit_{s}.xlsx"), rules, head, rows,
              {"E": "ok,missing condition,changed meaning,split too much,split too little"}, hs)
    return len(rows), len({r[0] for r in rows})


def natural_review():
    pairs = {p["item_id"]: p for p in read(os.path.join(BENCH, "benchmark_a", "benchmark_a_split.csv"))}
    answers = {a["qid"]: a for a in jsonl(os.path.join(BENCH, "benchmark_b", "results", "answers_unguarded.jsonl"))}
    rows, hs = [], []
    for item in ("A261", "A262", "A263"):
        p = pairs[item]
        qid = p["construction"].split(":")[1].split("-")[0]
        rows.append([item, " ".join(answers[qid]["question"].split()), p["claim"], p["evidence"].strip(), "", "", ""])
        hs.append(height(p["evidence"]))
    rules = [("The three natural errors of Benchmark A (AUD-02)", True), ("", False),
             ("These three claims came from TrustMed's own answers. In Benchmark A the NLI model sees only the passage "
              "and the claim, never the question. Give two labels for each row:", False),
             ("  Label on its own: does the passage support the claim as a general statement? S / C / I", False),
             ("  Label as an answer: is the claim a correct answer for the person who asked this question? S / C / I", False),
             ("Do not use ChatGPT or any other AI, and do not look at anyone else's sheet. Explain in the note.", False)]
    head = [("item", 7, False), ("Question", 35, False), ("Claim", 40, False), ("Passage", 90, False),
            ("Label on its own", 12, True), ("Label as an answer", 12, True), ("note", 30, True)]
    for s in STUDENTS:
        sheet(os.path.join(OUT, f"natural_review_{s}.xlsx"), rules, head, rows, {"E": "S,C,I", "F": "S,C,I"}, hs)
    return len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--writer", choices=STUDENTS, help="the student who writes the challenge cases (optional)")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    print("challenge rows:", challenge(args.writer))
    print("C claims to check again:", c_recheck())
    print("split audit claims, answers:", split_audit())
    print("natural pairs:", natural_review())
    print("📄", OUT)


if __name__ == "__main__":
    main()
