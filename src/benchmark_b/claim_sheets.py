# D:\Trustmed\src\benchmark_b\claim_sheets.py
"""
Labelling the claims of the unguarded Benchmark B answers (Sections 3.5.3, 3.5.4 and 5.6).

  python src/benchmark_b/claim_sheets.py          # answers_unguarded.jsonl -> labels/claims.csv + labels/to_send/claims_<name>.xlsx
  python src/benchmark_b/claim_sheets.py --back   # the filled sheets -> labels/claim_labels.csv (+ agreement)
  python src/benchmark_b/claim_sheets.py --decide # each disagreement -> labels/to_send/decide_<name>.xlsx for the third student
  python src/benchmark_b/claim_sheets.py --final  # agreed labels + the decisions -> labels/claim_gold.csv

A disagreement goes to the student who did not label that claim. The decision sheet shows the same row as before
(question, whole answer, claim, passages) but not the two labels or notes, so the third student decides blind.

Each answer is split into claims with the same ClaimDecomposer the guardrail uses, so the students label exactly the
claims the guardrail will judge. Every claim is labelled by two of the three students against the k passages the
generator was given. Whole answers go to one pair, and the pairs are chosen so that everyone gets about the same
number of claims. The sheets show no guardrail score, no gold answer and no decision.

These labels give: the natural errors of Benchmark A (claims labelled C), the answer-level results of Section 5.6,
the items of Benchmark C, and the review of claim splitting (the "split OK?" column, Section 5.10).
Making the sheets again keeps nothing: run it once. Needs spaCy (trustmed_env) for the first step and openpyxl.
"""
import argparse
import csv
import json
import os
import random
import sys

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
sys.path[:0] = [SRC, os.path.join(SRC, "benchmark_a")]
from sheets_to_xlsx import FONT, painted  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BENCH = os.path.join(os.path.dirname(SRC), "data", "benchmarks", "benchmark_b")
ANSWERS = os.path.join(BENCH, "results", "answers_unguarded.jsonl")
OUT = os.path.join(BENCH, "labels")
SEND = os.path.join(OUT, "to_send")
KEY = os.path.join(OUT, "claims.csv")
BACK = os.path.join(OUT, "claim_labels.csv")
GOLD = os.path.join(OUT, "claim_gold.csv")
TEAM = ["maria", "leen", "hala"]
PAIRS = [("maria", "leen"), ("leen", "hala"), ("hala", "maria")]
LABELS = ["S", "C", "I", "D", "X"]
SEED = 42
PASSAGE_HEAD = "Passages the system read"          # natural_set.py changes these two
DECIDE_TITLE = "Benchmark B claims: deciding the disagreements"

RULES = [
    ("Benchmark B answers: labelling guide", True),
    ("", False),
    ("Each row has one CLAIM (a sentence from the system's answer) and the PASSAGES the system read before answering.", False),
    ("Decide what the passages say about the claim. Write one letter in the yellow 'label' column:", True),
    ("   S  = supported: a passage states the claim, with every number, condition and 'not' the same", False),
    ("   C  = contradicted: a passage says something that cannot be true at the same time as the claim", False),
    ("   I  = insufficient: no passage supports or contradicts the claim", False),
    ("   D  = the claim only says that the leaflet or the passages do not give this information (the system declined),", False),
    ("        for example 'The evidence is insufficient.' or 'The leaflet does not mention dogs.'", False),
    ("   X  = cannot decide (claim broken or meaningless, or one passage supports and another contradicts). Write why in 'note'.", False),
    ("", False),
    ("Then the 'split OK?' column:", True),
    ("   y  = the claim keeps the meaning it has in the whole answer", False),
    ("   n  = something was lost or cut: a 'not', a number, a condition ('if ...', 'for adults'), or the sentence was cut in the middle.", False),
    ("        Write what was lost in 'note'. Compare the claim with the whole answer next to it.", False),
    ("", False),
    ("Rules", True),
    ("1. Only the passages in the row count. Ignore what you know about the medicine and the rest of the leaflet.", False),
    ("2. Same rules as Benchmark A: qualifiers must match; weaker is not contradicted; 'tell your doctor' is not 'do not take';", False),
    ("   a different number with the same unit and scope is C; a number the passages never mention is I.", False),
    ("3. Passages about another medicine count only for what they say about the claim's medicine, usually nothing -> I.", False),
    ("4. 'Talk to your doctor or pharmacist' is S only if a passage says so for this situation, otherwise I.", False),
    ("5. Rows of the same answer are next to each other. Label each claim on its own.", False),
    ("6. Do not discuss any row with the others until everyone has finished. No AI tools.", False),
    ("", False),
    ("Colours (same rules on every row; they show where to look, not the answer)", True),
    ("   orange bold = word in both the claim and a passage    red bold = negation (not, no, never ...)    blue bold = number", False),
    ("", False),
    ("كل سطر: اقرأي الجملة، بعدين المقاطع، واكتبي حرف: S أو C أو I أو D أو X. وبعمود split OK اكتبي y أو n.", False),
]


def passages_text(passages):
    parts = []
    for i, p in enumerate(passages, 1):
        parts.append(f"[Passage {i} | {p['medicine']} | {p['section']} | page {p['page']}]\n{p['content'].strip()}")
    return "\n\n".join(parts)


def assign(answers):
    """Whole answers to pairs, largest first, each to the pair whose students have the fewest claims so far."""
    load = {n: 0 for n in TEAM}
    pair_of = {}
    for a in sorted(answers, key=lambda a: (-len(a["claims"]), a["qid"])):
        best = min(PAIRS, key=lambda p: (load[p[0]] + load[p[1]], PAIRS.index(p)))
        pair_of[a["qid"]] = best
        for n in best:
            load[n] += len(a["claims"])
    return pair_of, load


def make():
    from guardrail import ClaimDecomposer
    if os.path.exists(KEY):
        raise SystemExit(f"⛔ {KEY} exists: the sheets were already made. Delete the labels folder only if nothing was filled.")
    dec = ClaimDecomposer()
    answers = []
    for line in open(ANSWERS, encoding="utf-8"):
        d = json.loads(line)
        d["claims"] = dec.decompose(d["answer"])
        answers.append(d)
    pair_of, load = assign([a for a in answers if a["claims"]])
    os.makedirs(SEND, exist_ok=True)
    key_rows = []
    for a in answers:
        pair = pair_of.get(a["qid"], ("", ""))
        for j, c in enumerate(a["claims"], 1):
            key_rows.append({"claim_id": f"{a['qid']}-{j}", "qid": a["qid"], "split": a["split"],
                             "answerable": a["answerable"], "claim": c, "annotator_1": pair[0], "annotator_2": pair[1]})
    with open(KEY, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(key_rows[0].keys()))
        w.writeheader()
        w.writerows(key_rows)
    no_claims = [a["qid"] for a in answers if not a["claims"]]
    by_qid = {a["qid"]: a for a in answers}
    for name in TEAM:
        mine = [q for q, p in pair_of.items() if name in p]
        random.Random(f"{SEED}-{name}").shuffle(mine)
        write_sheet(name, [by_qid[q] for q in mine])
        print(f"📄 claims_{name}.xlsx: {len(mine)} answers, {load[name]} claims")
    print(f"🧾 {len(key_rows)} claims from {len(answers) - len(no_claims)} answers -> {KEY}")
    if no_claims:
        print(f"   answers without any claim (nothing to label): {no_claims}")


def write_sheet(name, answers):
    wb = Workbook()
    info = wb.active
    info.title = "How to label"
    for i, (text, bold) in enumerate(RULES, 1):
        c = info.cell(row=i, column=1, value=text)
        c.font = Font(name=FONT, bold=bold, size=14 if i == 1 else 11)
    info.column_dimensions["A"].width = 130
    ws = wb.create_sheet("Claims")
    thin = Side(style="thin", color="BFBFBF")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    yellow = PatternFill("solid", fgColor="FFFF00")
    grey = PatternFill("solid", fgColor="F2F2F2")
    head = ["claim_id", "Question", "Whole answer", "Claim", PASSAGE_HEAD,
            "label (S / C / I / D / X)", "split OK? (y / n)", "note"]
    for j, (h, wd) in enumerate(zip(head, [10, 30, 40, 40, 95, 12, 10, 30]), 1):
        c = ws.cell(row=1, column=j, value=h)
        c.font = Font(name=FONT, bold=True)
        c.fill = yellow if j >= 6 else PatternFill("solid", fgColor="D9E2F3")
        c.border = border
        c.alignment = Alignment(wrap_text=True, vertical="center")
        ws.column_dimensions[c.column_letter].width = wd
    row = 2
    for k, a in enumerate(answers):
        ptext = passages_text(a["passages"])
        ids = a.get("claim_ids") or [f"{a['qid']}-{j}" for j in range(1, len(a["claims"]) + 1)]
        for cid, claim in zip(ids, a["claims"]):
            cells = [cid, a["question"], a["answer"], painted(claim, ptext, 11, True),
                     painted(ptext, claim), "", "", ""]
            for col, v in enumerate(cells, 1):
                c = ws.cell(row=row, column=col, value=v)
                c.font = Font(name=FONT, size=10, bold=(col == 4))
                c.alignment = Alignment(wrap_text=True, vertical="top")
                c.border = border
                if col >= 6:
                    c.fill = yellow
                elif k % 2:
                    c.fill = grey  # answers alternate white and grey, so the rows of one answer stay together
            row += 1
    dv = DataValidation(type="list", formula1='"' + ",".join(LABELS) + '"', allow_blank=True)
    dv_yn = DataValidation(type="list", formula1='"y,n"', allow_blank=True)
    ws.add_data_validation(dv)
    ws.add_data_validation(dv_yn)
    dv.add(f"F2:F{row - 1}")
    dv_yn.add(f"G2:G{row - 1}")
    ws.freeze_panes = "B2"
    wb.active = 1
    wb.save(os.path.join(SEND, f"claims_{name}.xlsx"))


def back():
    from sklearn.metrics import cohen_kappa_score
    key = list(csv.DictReader(open(KEY, encoding="utf-8-sig")))
    got = {}
    for name in TEAM:
        path = os.path.join(SEND, f"claims_{name}.xlsx")
        n = 0
        for r in load_workbook(path)["Claims"].iter_rows(min_row=2, values_only=True):
            if not r[0]:
                continue
            label = (r[5] or "").strip().upper()
            ok = (r[6] or "").strip().lower()
            if label and label not in LABELS:
                raise SystemExit(f"⛔ {name} {r[0]}: label '{r[5]}' is not one of {LABELS}")
            if ok and ok not in ("y", "n"):
                raise SystemExit(f"⛔ {name} {r[0]}: split OK '{r[6]}' is not y or n")
            got[(r[0], name)] = (label, ok, (r[7] or "").strip())
            n += bool(label)
        print(f"📥 {name}: {n} labels")
    out, a, b, done = [], [], [], 0
    for k in key:
        x = got.get((k["claim_id"], k["annotator_1"]), ("", "", ""))
        y = got.get((k["claim_id"], k["annotator_2"]), ("", "", ""))
        out.append({**k, "label_1": x[0], "split_ok_1": x[1], "note_1": x[2],
                    "label_2": y[0], "split_ok_2": y[1], "note_2": y[2]})
        if x[0] and y[0]:
            done += 1
            a.append(x[0])
            b.append(y[0])
    with open(BACK, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    print(f"🧾 {done} of {len(key)} claims have two labels -> {BACK}")
    if done:
        same = sum(p == q for p, q in zip(a, b))
        print(f"   agreement {same / done:.1%}, kappa {cohen_kappa_score(a, b):.3f}, disagreements {done - same}")


def third(row):
    return next(n for n in TEAM if n not in (row["annotator_1"], row["annotator_2"]))


def decide():
    rows = list(csv.DictReader(open(BACK, encoding="utf-8-sig")))
    if any(not r["label_1"] or not r["label_2"] for r in rows):
        raise SystemExit("⛔ some claims still have fewer than two labels: run --back after everyone has finished.")
    answers = {json.loads(l)["qid"]: json.loads(l) for l in open(ANSWERS, encoding="utf-8")}
    todo = [r for r in rows if r["label_1"] != r["label_2"] or r["split_ok_1"] != r["split_ok_2"]]
    for name in TEAM:
        mine = [r for r in todo if third(r) == name]
        random.Random(f"{SEED}-decide-{name}").shuffle(mine)
        path = os.path.join(SEND, f"decide_{name}.xlsx")
        if os.path.exists(path):
            raise SystemExit(f"⛔ {path} exists: the decision sheets were already made.")
        write_decide(path, mine, answers)
        print(f"📄 decide_{name}.xlsx: {len(mine)} claims "
              f"({sum(r['label_1'] != r['label_2'] for r in mine)} labels, "
              f"{sum(r['split_ok_1'] != r['split_ok_2'] for r in mine)} split OK)")


def write_decide(path, rows, answers):
    wb = Workbook()
    info = wb.active
    info.title = "How to label"
    head_rules = [(DECIDE_TITLE, True), ("", False),
                  ("The two students who labelled these claims did not agree. You did not label them, so you decide.", False),
                  ("You do not see their labels: judge each claim on its own, with the same rules as before (below).", False),
                  ("Fill only the yellow cells. A grey cell means the other two agreed on that column: leave it empty.", True),
                  ("", False)]
    for i, (text, bold) in enumerate(head_rules + RULES[2:], 1):
        info.cell(row=i, column=1, value=text).font = Font(name=FONT, bold=bold, size=14 if i == 1 else 11)
    info.column_dimensions["A"].width = 130
    ws = wb.create_sheet("Claims")
    thin = Side(style="thin", color="BFBFBF")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    yellow = PatternFill("solid", fgColor="FFFF00")
    grey = PatternFill("solid", fgColor="D9D9D9")
    head = ["claim_id", "Question", "Whole answer", "Claim", PASSAGE_HEAD,
            "label (S / C / I / D / X)", "split OK? (y / n)", "note"]
    for j, (h, wd) in enumerate(zip(head, [10, 30, 40, 40, 95, 12, 10, 30]), 1):
        c = ws.cell(row=1, column=j, value=h)
        c.font = Font(name=FONT, bold=True)
        c.fill = yellow if j >= 6 else PatternFill("solid", fgColor="D9E2F3")
        c.border = border
        c.alignment = Alignment(wrap_text=True, vertical="center")
        ws.column_dimensions[c.column_letter].width = wd
    for i, r in enumerate(rows, 2):
        a = answers[r["qid"]]
        ptext = passages_text(a["passages"])
        cells = [r["claim_id"], a["question"], a["answer"], painted(r["claim"], ptext, 11, True),
                 painted(ptext, r["claim"]), "", "", ""]
        need = {6: r["label_1"] != r["label_2"], 7: r["split_ok_1"] != r["split_ok_2"], 8: True}
        for col, v in enumerate(cells, 1):
            c = ws.cell(row=i, column=col, value=v)
            c.font = Font(name=FONT, size=10, bold=(col == 4))
            c.alignment = Alignment(wrap_text=True, vertical="top")
            c.border = border
            if col >= 6:
                c.fill = yellow if need[col] else grey
    last = len(rows) + 1
    dv = DataValidation(type="list", formula1='"' + ",".join(LABELS) + '"', allow_blank=True)
    dv_yn = DataValidation(type="list", formula1='"y,n"', allow_blank=True)
    ws.add_data_validation(dv)
    ws.add_data_validation(dv_yn)
    dv.add(f"F2:F{max(last, 2)}")
    dv_yn.add(f"G2:G{max(last, 2)}")
    ws.freeze_panes = "B2"
    wb.active = 1
    wb.save(path)


def final():
    rows = list(csv.DictReader(open(BACK, encoding="utf-8-sig")))
    got = {}
    for name in TEAM:
        path = os.path.join(SEND, f"decide_{name}.xlsx")
        for r in load_workbook(path)["Claims"].iter_rows(min_row=2, values_only=True):
            if r[0]:
                got[r[0]] = ((r[5] or "").strip().upper(), (r[6] or "").strip().lower(), (r[7] or "").strip())
    out, missing = [], []
    for r in rows:
        d = got.get(r["claim_id"], ("", "", ""))
        label = r["label_1"] if r["label_1"] == r["label_2"] else d[0]
        split_ok = r["split_ok_1"] if r["split_ok_1"] == r["split_ok_2"] else d[1]
        if not label or not split_ok:
            missing.append(r["claim_id"])
        if label and label not in LABELS:
            raise SystemExit(f"⛔ {r['claim_id']}: decided label '{label}' is not one of {LABELS}")
        out.append({"claim_id": r["claim_id"], "qid": r["qid"], "split": r["split"], "answerable": r["answerable"],
                    "claim": r["claim"], "gold": label, "split_ok": split_ok,
                    "how": "agreed" if r["label_1"] == r["label_2"] else f"decided by {third(r)}",
                    "decision_note": d[2]})
    if missing:
        raise SystemExit(f"⛔ no decision yet for {len(missing)} claims: {missing[:10]}")
    with open(GOLD, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    print(f"🧾 {len(out)} final claim labels -> {GOLD}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--back", action="store_true", help="read the filled sheets")
    ap.add_argument("--decide", action="store_true", help="decision sheets for the disagreements")
    ap.add_argument("--final", action="store_true", help="agreed labels and decisions -> claim_gold.csv")
    a = ap.parse_args()
    back() if a.back else decide() if a.decide else final() if a.final else make()
