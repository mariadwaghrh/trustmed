# D:\Trustmed\src\benchmark_c\build_benchmark_c.py
"""
Benchmark C (Sections 3.5.3, 4.8.2 and 5.8): 50 answers of 3 to 5 claims, to compare claim-level checking with
whole-answer checking (RQ4).

  python src/benchmark_c/build_benchmark_c.py facts            # Ollama: extra supported claims for the test questions
  python src/benchmark_c/build_benchmark_c.py pool             # after the Benchmark B claim labels -> labelling sheets
  python src/benchmark_c/build_benchmark_c.py pool --back      # the filled sheets -> pool_labels.csv (+ agreement)
  python src/benchmark_c/build_benchmark_c.py decide           # each disagreement, blind, to the third student
  python src/benchmark_c/build_benchmark_c.py decide --back    # their decisions -> pool_gold.csv (then pool --back again)
  python src/benchmark_c/build_benchmark_c.py build            # the 50 items -> benchmark_c.csv (frozen)
  python src/benchmark_c/build_benchmark_c.py status

WHY THESE STEPS. Only 4 of the 40 test answers have 3 or more claims, so most items must be built (Section 3.5.3
allows controlled substitution). Every item is made of claims whose label two students gave against the same
passages, so the label of each item is known claim by claim:
  1. facts: for every answerable TEST question, Llama is asked for five separate facts from the same five passages
     the system read. This gives extra claims that are likely to be supported. (Llama, not a person, writes them,
     so the claims are worded like the system's answers.)
  2. pool: the claims of each test question are gathered: the claims of the Benchmark B answer (already labelled
     against these passages), the facts, and the Benchmark A pairs of test medicines whose chunk is among the
     passages (their A label was given against one chunk only, so they are labelled again against all five).
     Every claim without a label goes to two students, who see the question, the claim and the passages only.
  3. build: 25 fully supported answers ("base") and 25 failing ones, with the quotas of Section 3.5.3:
     8 with one contradicted claim, 8 with one insufficiently supported claim, 5 with two failing claims of the same
     kind, 4 with one of each. A failing item is either a natural Benchmark B answer of that shape, or the "twin" of
     a base answer with one or two claims replaced by failing claims of the same question. Twins keep the length of
     their base, so the lengths are balanced, and the replaced positions are varied (first, middle, last).
Only TEST questions are used, so no item comes from a development case used for tuning (Section 3.5.3), and only
Benchmark A pairs of test medicines are used.

How the items are scored later (not here): the claim-level method scores the stored claims one by one; the
whole-answer method scores the stored answer text (the claims joined) as one hypothesis. Both see the same five
passages. The column split_check says whether the guardrail's own claim splitter gives the same claims back.

Needs openpyxl (sheets) and, for facts and the split check, the project environment (Ollama, spaCy).
"""
import argparse
import csv
import datetime
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
ROOT = os.path.dirname(SRC)
sys.path[:0] = [SRC, os.path.join(SRC, "benchmark_a"), os.path.join(SRC, "benchmark_b")]

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BENCH = os.path.join(ROOT, "data", "benchmarks")
ANSWERS = os.path.join(BENCH, "benchmark_b", "results", "answers_unguarded.jsonl")
B_CLAIMS = os.path.join(BENCH, "benchmark_b", "labels", "claim_labels.csv")   # from claim_sheets.py --back
B_GOLD = os.path.join(BENCH, "benchmark_b", "labels", "claim_gold.csv")       # claim_id,gold after the discussion
A_FINAL = os.path.join(BENCH, "benchmark_a", "benchmark_a_final.csv")
OUT = os.path.join(BENCH, "benchmark_c")
FACTS = os.path.join(OUT, "facts.jsonl")
LABELS = os.path.join(OUT, "labels")              # stays out of git until the discussion is over
POOL = os.path.join(LABELS, "pool.csv")
SEND = os.path.join(LABELS, "to_send")
POOL_LABELS = os.path.join(LABELS, "pool_labels.csv")
POOL_GOLD = os.path.join(LABELS, "pool_gold.csv")  # claim_id,gold for the disagreements, after the discussion
EXTRA = os.path.join(LABELS, "extra_claims.csv")   # optional qid,claim written by a student, labelled like the rest
ITEMS = os.path.join(OUT, "benchmark_c.csv")

TEAM = ["maria", "leen", "hala"]
PAIRS = [("maria", "leen"), ("leen", "hala"), ("hala", "maria")]
SHEET_LABELS = ["S", "C", "I", "X"]
N_FACTS = 4
N_SUPPORTED = 25
FAIL_QUOTA = {"one_C": 8, "one_I": 8, "two_same": 5, "mixed": 4}   # 25 failing answers (Section 3.5.3)
LENGTHS = (3, 4, 5)
MAX_ITEMS_PER_QUESTION = 2      # at most two base answers per question (their twins come on top)
SEED = 42
B_LETTER = {"S": "S", "C": "C", "I": "I"}   # D (declined) and X are never used in Benchmark C

FACTS_PROMPT = (
    "You are given passages from UK medicine leaflets and a patient's question.\n"
    "Write {n} short sentences. Each sentence states ONE separate fact from the passages that is relevant to the "
    "question. Use only what the passages say, keep every number, condition and 'not' exactly as written, and do "
    "not repeat a fact. Write one sentence per line, numbered 1. to {n}., and nothing else.\n\n"
    "Leaflet passages:\n{context}\n\nQuestion: {question}\n\nFacts:"
)


# ---------------------------------------------------------------- helpers
def read_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def norm(text):
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def test_answers():
    """The answerable test questions with the five passages the system read."""
    out = []
    for line in open(ANSWERS, encoding="utf-8"):
        a = json.loads(line)
        if a["split"] == "test" and a["answerable"] == "yes":
            out.append(a)
    return out


def parse_facts(text):
    facts = []
    for line in text.splitlines():
        m = re.match(r"\s*\d+[.)]\s*(.+)", line)
        if m:
            s = m.group(1).strip()
            if s and not s.endswith((".", "!", "?")):
                s += "."
            facts.append(s)
    return facts


# ---------------------------------------------------------------- step 1: facts
def facts(args):
    from generate import MedicalLLM
    from helpers.config import settings
    llm = MedicalLLM()
    if not llm.is_local:
        raise SystemExit("⛔ Benchmark C uses the local Ollama only (Section 3.14). Unset TRUSTMED_OLLAMA_URL.")
    setup = {"model": settings.LLM_MODEL_NAME, "temperature": 0.0, "seed": SEED, "prompt": FACTS_PROMPT,
             "n_facts": N_FACTS, "answers_sha256": hashlib.sha256(open(ANSWERS, "rb").read()).hexdigest()}
    fingerprint = hashlib.sha256(json.dumps(setup, sort_keys=True).encode()).hexdigest()[:16]
    done = {}
    if os.path.exists(FACTS):
        for line in open(FACTS, encoding="utf-8"):
            d = json.loads(line)
            if d["fingerprint"] != fingerprint:
                raise SystemExit(f"⛔ {FACTS} was made with other settings. Rename it to keep it, then run again.")
            done[d["qid"]] = d
    todo = [a for a in test_answers() if a["qid"] not in done][:args.limit]
    print(f"📋 {len(done)} saved, {len(todo)} to do now")
    os.makedirs(OUT, exist_ok=True)
    for n, a in enumerate(todo, 1):
        prompt = FACTS_PROMPT.format(n=N_FACTS, context=llm.format_context(a["passages"]), question=a["question"])
        resp = llm.llm.invoke(prompt)
        found = parse_facts(resp.content)
        with open(FACTS, "a", encoding="utf-8") as f:
            f.write(json.dumps({"qid": a["qid"], "raw": resp.content, "facts": found, "fingerprint": fingerprint,
                                "generated_at": datetime.datetime.now().isoformat(timespec="seconds")},
                               ensure_ascii=False) + "\n")
        print(f"   {n}/{len(todo)} {a['qid']}: {len(found)} facts", flush=True)
    print(f"📄 {FACTS}")


# ---------------------------------------------------------------- step 2: pool
def b_gold():
    """Gold label of each Benchmark B claim: the agreed label, or the one decided in the discussion."""
    if not os.path.exists(B_CLAIMS):
        raise SystemExit(f"⛔ {B_CLAIMS} is missing: run claim_sheets.py --back after the Benchmark B labelling.")
    gold = {}
    for r in read_csv(B_CLAIMS):
        if r["label_1"] and r["label_1"] == r["label_2"]:
            gold[r["claim_id"]] = r["label_1"]
    if os.path.exists(B_GOLD):
        gold.update({r["claim_id"]: r["gold"].strip().upper() for r in read_csv(B_GOLD)})
    return gold


def pool(args):
    if args.back:
        return pool_back()
    if os.path.exists(POOL):
        raise SystemExit(f"⛔ {POOL} exists: the sheets were already made. Delete the labels folder only if nothing "
                         f"was filled.")
    answers = test_answers()
    test_meds = {a["medicine"] for a in answers}
    facts_of = {json.loads(l)["qid"]: json.loads(l)["facts"] for l in open(FACTS, encoding="utf-8")} \
        if os.path.exists(FACTS) else {}
    missing = [a["qid"] for a in answers if a["qid"] not in facts_of]
    if missing:
        raise SystemExit(f"⛔ no facts yet for {len(missing)} questions (first {missing[:3]}): run the facts step.")
    gold = b_gold()
    b_rows = defaultdict(list)
    for r in read_csv(B_CLAIMS):
        b_rows[r["qid"]].append(r)
    a_pairs = read_csv(A_FINAL)
    extra = read_csv(EXTRA) if os.path.exists(EXTRA) else []
    rows = []
    for a in answers:
        ids = {p["chunk_id"] for p in a["passages"]}
        seen = []

        def add(cid, text, source, label, note="", labelled=False):
            key = norm(text)
            words = set(key.split())
            # the same claim, or almost the same (Llama sometimes repeats a fact in other words), is kept once
            if not key or any(len(words & w) / len(words | w) >= 0.8 for w in seen):
                return
            seen.append(words)
            rows.append({"claim_id": cid, "qid": a["qid"], "source": source, "claim": text,
                         "gold": label, "needs_label": "no" if label or labelled else "yes", "source_note": note})

        for r in b_rows[a["qid"]]:
            g = gold.get(r["claim_id"], "")
            # B claims are labelled already. A claim still being decided gets its gold in the build step;
            # claims agreed as D or X are left out (Benchmark C uses S, C and I only)
            if g in B_LETTER or not g:
                add(r["claim_id"], r["claim"], "B answer", g, labelled=True)
        for j, fact in enumerate(facts_of[a["qid"]], 1):
            add(f"{a['qid']}-F{j}", fact, "Llama fact", "")
        for p in a_pairs:
            if p["chunk_id"] in ids and p["medicine"] in test_meds:
                # S and C against one of the passages stay S and C against all five, so those A labels are kept;
                # an I against one chunk may be S against another passage, so those are labelled again
                kept = {"supported": "S", "contradicted": "C"}.get(p["gold_label"], "")
                add(f"{a['qid']}-{p['item_id']}", p["claim"], "Benchmark A pair", kept,
                    f"A label against {p['chunk_id']}: {p['gold_label']}")
        for j, r in enumerate((r for r in extra if r["qid"] == a["qid"]), 1):
            add(f"{a['qid']}-W{j}", r["claim"].strip(), "written by a student", "")
    need = [r for r in rows if r["needs_label"] == "yes"]
    by_q = defaultdict(list)
    for r in need:
        by_q[r["qid"]].append(r)
    load = {n: 0 for n in TEAM}
    pair_of = {}
    for q in sorted(by_q, key=lambda q: (-len(by_q[q]), q)):
        best = min(PAIRS, key=lambda p: (load[p[0]] + load[p[1]], PAIRS.index(p)))
        pair_of[q] = best
        for n in best:
            load[n] += len(by_q[q])
    for r in rows:
        r["annotator_1"], r["annotator_2"] = pair_of.get(r["qid"], ("", "")) if r["needs_label"] == "yes" else ("", "")
    write_csv(POOL, rows)
    by_qid = {a["qid"]: a for a in answers}
    os.makedirs(SEND, exist_ok=True)
    for name in TEAM:
        mine = [q for q, p in pair_of.items() if name in p]
        random.Random(f"{SEED}-C-{name}").shuffle(mine)
        write_sheet(name, [(by_qid[q], by_q[q]) for q in mine])
        print(f"📄 pool_{name}.xlsx: {len(mine)} questions, {load[name]} claims")
    print(f"🧾 {len(rows)} claims in the pool ({len(need)} to label, {len(rows) - len(need)} already labelled) "
          f"-> {POOL}")


def write_sheet(name, groups, kind="pool"):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.worksheet.datavalidation import DataValidation
    from claim_sheets import RULES, passages_text
    from sheets_to_xlsx import FONT, painted
    wb = Workbook()
    info = wb.active
    info.title = "How to label"
    top = [("Benchmark C: deciding the disagreements", True), ("", False),
           ("The two students who labelled these sentences did not agree. You did not label them, so you decide.", False),
           ("You do not see their labels: judge each sentence on its own, with the same rules as before.", False)] \
        if kind == "decide" else [("Benchmark C: labelling guide", True)]
    guide = top + [("", False),
             ("Same rules as the Benchmark B claims, with four letters only: S, C, I, X (there is no D here).", True),
             ("There is no whole answer and no 'split OK?' column: each row is one sentence to judge against the passages.", False),
             ("", False)] + [r for r in RULES[3:] if not r[0].lstrip().startswith(("D  =", "for example", "Then the",
                                                                                     "y  =", "n  =", "Write what",
                                                                                     "كل سطر"))]
    guide.append(("كل سطر: اقرأي الجملة والمقاطع، واكتبي حرف: S أو C أو I أو X.", False))
    for i, (text, bold) in enumerate(guide, 1):
        info.cell(row=i, column=1, value=text).font = Font(name=FONT, bold=bold, size=14 if i == 1 else 11)
    info.column_dimensions["A"].width = 130
    ws = wb.create_sheet("Claims")
    thin = Side(style="thin", color="BFBFBF")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    yellow = PatternFill("solid", fgColor="FFFF00")
    grey = PatternFill("solid", fgColor="F2F2F2")
    head = ["claim_id", "Question", "Claim", "Passages the system read", "label (S / C / I / X)", "note"]
    for j, (h, wd) in enumerate(zip(head, [12, 30, 45, 100, 12, 30]), 1):
        c = ws.cell(row=1, column=j, value=h)
        c.font = Font(name=FONT, bold=True)
        c.fill = yellow if j >= 5 else PatternFill("solid", fgColor="D9E2F3")
        c.border = border
        c.alignment = Alignment(wrap_text=True, vertical="center")
        ws.column_dimensions[c.column_letter].width = wd
    row = 2
    for k, (a, claims) in enumerate(groups):
        ptext = passages_text(a["passages"])
        rows = list(claims)
        random.Random(f"{SEED}-{a['qid']}").shuffle(rows)   # the sources are mixed, so a row's source is not visible
        for r in rows:
            cells = [r["claim_id"].split("-")[0] + "-" + str(row - 1), a["question"],
                     painted(r["claim"], ptext, 11, True), painted(ptext, r["claim"]), "", ""]
            for col, v in enumerate(cells, 1):
                c = ws.cell(row=row, column=col, value=v)
                c.font = Font(name=FONT, size=10, bold=(col == 3))
                c.alignment = Alignment(wrap_text=True, vertical="top")
                c.border = border
                if col >= 5:
                    c.fill = yellow
                elif k % 2:
                    c.fill = grey
            r.setdefault("sheet_row", {})[name] = cells[0]
            row += 1
    dv = DataValidation(type="list", formula1='"' + ",".join(SHEET_LABELS) + '"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"E2:E{row - 1}")
    ws.freeze_panes = "B2"
    wb.active = 1
    wb.save(os.path.join(SEND, f"{kind}_{name}.xlsx"))
    # the sheet shows a neutral row id; the key from row id to claim_id stays in the labels folder
    key = os.path.join(LABELS, f"{'sheet' if kind == 'pool' else kind}_key_{name}.csv")
    write_csv(key, [{"sheet_id": r["sheet_row"][name], "claim_id": r["claim_id"]}
                    for _, claims in groups for r in claims])


def pool_back():
    from openpyxl import load_workbook
    rows = read_csv(POOL)
    got = {}
    for name in TEAM:
        path = os.path.join(SEND, f"pool_{name}.xlsx")
        if not os.path.exists(path):
            continue
        key = {r["sheet_id"]: r["claim_id"] for r in read_csv(os.path.join(LABELS, f"sheet_key_{name}.csv"))}
        n = 0
        for r in load_workbook(path)["Claims"].iter_rows(min_row=2, values_only=True):
            if not r[0]:
                continue
            label = (r[4] or "").strip().upper()
            if label and label not in SHEET_LABELS:
                raise SystemExit(f"⛔ {name} {r[0]}: label '{r[4]}' is not one of {SHEET_LABELS}")
            got[(key[r[0]], name)] = (label, (r[5] or "").strip())
            n += bool(label)
        print(f"📥 {name}: {n} labels")
    decided = {r["claim_id"]: r["gold"].strip().upper() for r in read_csv(POOL_GOLD)} \
        if os.path.exists(POOL_GOLD) else {}
    out, x, y = [], [], []
    for r in rows:
        if r["needs_label"] == "yes":
            l1, n1 = got.get((r["claim_id"], r["annotator_1"]), ("", ""))
            l2, n2 = got.get((r["claim_id"], r["annotator_2"]), ("", ""))
            gold = l1 if l1 and l1 == l2 else decided.get(r["claim_id"], "")
            if l1 and l2:
                x.append(l1)
                y.append(l2)
            r = {**r, "label_1": l1, "note_1": n1, "label_2": l2, "note_2": n2, "gold": gold}
        else:
            r = {**r, "label_1": "", "note_1": "", "label_2": "", "note_2": ""}
        out.append(r)
    write_csv(POOL_LABELS, out)
    open_ = [r["claim_id"] for r in out if r["needs_label"] == "yes" and r["label_1"] and r["label_2"]
             and r["label_1"] != r["label_2"] and not r["gold"]]
    print(f"🧾 {len(x)} claims with two labels -> {POOL_LABELS}")
    if x:
        same = sum(p == q for p, q in zip(x, y))
        print(f"   agreement {same / len(x):.1%}, kappa {kappa(x, y):.3f}, "
              f"disagreements still open {len(open_)} (write claim_id,gold in {POOL_GOLD} after the discussion)")


def third(r):
    """The student who did not label this claim."""
    return next(n for n in TEAM if n not in (r["annotator_1"], r["annotator_2"]))


def decide(args):
    """Each disagreement goes, blind, to the third student: decide_<name>.xlsx, and back to pool_gold.csv."""
    if args.back:
        return decide_back()
    rows = [r for r in read_csv(POOL_LABELS) if r["needs_label"] == "yes" and r["label_1"] and r["label_2"]
            and r["label_1"] != r["label_2"]]
    by_qid = {a["qid"]: a for a in test_answers()}
    for name in TEAM:
        path = os.path.join(SEND, f"decide_{name}.xlsx")
        if os.path.exists(path):
            raise SystemExit(f"⛔ {path} exists: the decision sheets were already made.")
    for name in TEAM:
        mine = [r for r in rows if third(r) == name]
        groups = defaultdict(list)
        for r in mine:
            groups[r["qid"]].append(r)
        write_sheet(name, [(by_qid[q], groups[q]) for q in sorted(groups)], kind="decide")
        print(f"📄 decide_{name}.xlsx: {len(mine)} claims")


def decide_back():
    from openpyxl import load_workbook
    rows = {r["claim_id"]: r for r in read_csv(POOL_LABELS)}
    out = []
    for name in TEAM:
        path = os.path.join(SEND, f"decide_{name}.xlsx")
        key = {r["sheet_id"]: r["claim_id"] for r in read_csv(os.path.join(LABELS, f"decide_key_{name}.csv"))}
        for r in load_workbook(path)["Claims"].iter_rows(min_row=2, values_only=True):
            if not r[0]:
                continue
            label = (r[4] or "").strip().upper()
            if label not in SHEET_LABELS:
                raise SystemExit(f"⛔ {name} {r[0]}: label '{r[4]}' is missing or not one of {SHEET_LABELS}")
            cid = key[r[0]]
            assert third(rows[cid]) == name, cid
            out.append({"claim_id": cid, "gold": label, "how": f"decided by {name}", "decision_note": (r[5] or "").strip()})
    write_csv(POOL_GOLD, out)
    print(f"🧾 {len(out)} decisions -> {POOL_GOLD}. Now run 'pool --back' again, then 'build'.")


def kappa(x, y):
    """Cohen's kappa (the same value as sklearn's cohen_kappa_score), so this step needs only openpyxl."""
    n = len(x)
    po = sum(a == b for a, b in zip(x, y)) / n
    cx, cy = Counter(x), Counter(y)
    pe = sum(cx[k] * cy[k] for k in set(x) | set(y)) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


# ---------------------------------------------------------------- step 3: build
def build(args):
    if os.path.exists(ITEMS) and not args.rerun_reason:
        raise SystemExit(f"⛔ {ITEMS} exists and Benchmark C is frozen (Section 3.5.3). If there is a real reason "
                         f"(a bug, not a result you dislike), add --rerun-reason \"...\".")
    if not os.path.exists(POOL_LABELS):
        raise SystemExit("⛔ no pool_labels.csv yet: run 'pool --back' after the labelling.")
    if not os.path.exists(B_GOLD):
        raise SystemExit(f"⛔ {B_GOLD} is missing: run claim_sheets.py --final after the Benchmark B decisions.")
    final_b = b_gold()
    rows = read_csv(POOL_LABELS)
    for r in rows:
        if r["source"] == "B answer":
            r["gold"] = final_b.get(r["claim_id"], "")
    rows = [r for r in rows if r["gold"] in ("S", "C", "I")]
    answers = {a["qid"]: a for a in test_answers()}
    by_q = defaultdict(lambda: {"S": [], "C": [], "I": []})
    for r in rows:
        by_q[r["qid"]][r["gold"]].append(r)
    rng = random.Random(SEED)
    items = []

    def item(qid, claims, condition, kind, construction, twin_of=""):
        text = " ".join(c["claim"] for c in claims)
        return {"qid": qid, "condition": condition, "type": kind, "n_claims": len(claims),
                "failing_positions": ",".join(str(i + 1) for i, c in enumerate(claims) if c["gold"] != "S"),
                "construction": construction, "twin_of": twin_of, "answer": text,
                "claims": json.dumps([{"claim_id": c["claim_id"], "claim": c["claim"], "gold": c["gold"],
                                       "source": c["source"]} for c in claims], ensure_ascii=False)}

    def kind_of(labels):
        f = [l for l in labels if l != "S"]
        if not f:
            return "supported"
        if len(f) == 1:
            return "one_" + f[0]
        if len(f) == 2:
            return "two_same" if f[0] == f[1] else "mixed"
        return "more"

    # natural answers: a Benchmark B answer of 3 to 5 claims whose claims all have a gold S, C or I label
    b_of = defaultdict(list)
    for r in rows:
        if r["source"] == "B answer":
            b_of[r["qid"]].append(r)
    n_b = Counter(r["qid"] for r in read_csv(B_CLAIMS))   # all claims of each answer, D and X included
    natural = defaultdict(list)
    for qid, cl in b_of.items():
        cl.sort(key=lambda r: int(r["claim_id"].split("-")[1]))
        if len(cl) == n_b[qid] and LENGTHS[0] <= len(cl) <= LENGTHS[-1]:
            natural[kind_of([c["gold"] for c in cl])].append((qid, cl))
    used_per_q = Counter()
    quota = dict(FAIL_QUOTA)
    for kind in FAIL_QUOTA:
        for qid, cl in natural.get(kind, [])[:quota[kind]]:
            items.append(item(qid, cl, "failing", kind, "natural"))
            used_per_q[qid] += 1
            quota[kind] -= 1
    bases = []
    for qid, cl in natural.get("supported", []):
        bases.append((qid, cl, "natural"))
        used_per_q[qid] += 1

    # constructed base answers: B claims first (in answer order), then the other supported claims
    for qid in sorted(by_q):
        sup = sorted(by_q[qid]["S"], key=lambda r: (r["source"] != "B answer", r["claim_id"]))
        start = 0
        while used_per_q[qid] < MAX_ITEMS_PER_QUESTION and len(sup) - start >= LENGTHS[0]:
            n = LENGTHS[len(bases) % len(LENGTHS)]
            n = min(n, len(sup) - start)
            bases.append((qid, sup[start:start + n], "constructed"))
            used_per_q[qid] += 1
            start += n
    rng.shuffle(bases)
    # natural answers first, then the bases whose question also has failing claims, so twins can be made
    bases = sorted(bases, key=lambda b: (b[2] != "natural", not (by_q[b[0]]["C"] or by_q[b[0]]["I"]))
                   )[:N_SUPPORTED]

    # twins: the failing claims replace one or two claims of a base, at varied positions
    position_cycle = ["first", "middle", "last"]
    p_i = 0
    # the kinds that need the most claims are made first; one_C and one_I alternate
    need = ["mixed"] * quota["mixed"] + ["two_same"] * quota["two_same"]
    for i in range(max(quota["one_C"], quota["one_I"])):
        need += [k for k in ("one_C", "one_I") if i < quota[k]]
    for qid, cl, how in bases:
        base_no = len(items) + 1
        items.append(item(qid, cl, "supported", "supported", how))
        base_id = base_no
        for kind in list(need):
            pools = by_q[qid]
            pick = {"one_C": ["C"], "one_I": ["I"], "mixed": ["C", "I"],
                    "two_same": ["C", "C"] if len(pools["C"]) >= 2 else ["I", "I"]}[kind]
            if any(len(pools[l]) < pick.count(l) for l in set(pick)) or len(pick) >= len(cl):
                continue
            fails = []
            for l in set(pick):
                fails += rng.sample(pools[l], pick.count(l))
            twin = list(cl)
            slots = []
            for _ in fails:
                where = position_cycle[p_i % 3]
                p_i += 1
                free = [i for i in range(len(twin)) if i not in slots]
                i = {"first": free[0], "last": free[-1]}.get(where, free[len(free) // 2])
                slots.append(i)
            for i, f in zip(slots, fails):
                twin[i] = f
            items.append(item(qid, twin, "failing", kind, "twin", f"C{base_id:02d}"))
            need.remove(kind)
            break
    for n, it in enumerate(items, 1):
        it["item_id"] = f"C{n:02d}"   # the same numbers the twin links were made with
    split_check(items)
    fields = ["item_id", "qid", "condition", "type", "n_claims", "failing_positions", "construction", "twin_of",
              "split_check", "answer", "claims"]
    write_csv(ITEMS, items, fields)
    c = Counter((it["condition"], it["type"]) for it in items)
    print(f"📄 {ITEMS}: {len(items)} items")
    print(f"   supported: {c[('supported', 'supported')]} of {N_SUPPORTED}")
    for kind, n in FAIL_QUOTA.items():
        print(f"   {kind}: {c[('failing', kind)]} of {n}")
    short = N_SUPPORTED - c[("supported", "supported")] + sum(need.count(k) for k in FAIL_QUOTA)
    if short:
        print(f"⚠️ {short} items are missing: there were not enough labelled claims of the right kind. Add claims "
              f"for the questions that lack them (more facts, or claims written by a student) and label them too.")
    if args.rerun_reason:
        with open(os.path.join(OUT, "rerun_log.txt"), "a", encoding="utf-8") as f:
            f.write(f"{datetime.datetime.now().isoformat(timespec='seconds')}  {args.rerun_reason}\n")


def split_check(items):
    """Does the guardrail's claim splitter give back the stored claims? Recorded, not enforced."""
    try:
        from guardrail import ClaimDecomposer
    except Exception as e:   # the split check needs spaCy; the items are still written without it
        print(f"   (split check skipped: {e})")
        for it in items:
            it["split_check"] = ""
        return
    dec = ClaimDecomposer()
    for it in items:
        stored = [norm(c["claim"]) for c in json.loads(it["claims"])]
        it["split_check"] = "same" if [norm(c) for c in dec.decompose(it["answer"])] == stored else "different"


def status(args):
    for path in (FACTS, POOL, POOL_LABELS, ITEMS):
        print(("✅ " if os.path.exists(path) else "⏳ ") + os.path.relpath(path, ROOT))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["facts", "pool", "decide", "build", "status"])
    ap.add_argument("--back", action="store_true", help="pool / decide: read the filled sheets")
    ap.add_argument("--limit", type=int, default=None, help="facts: only this many questions (for a quick check)")
    ap.add_argument("--rerun-reason", default="", help="build: why the frozen benchmark is built again")
    a = ap.parse_args()
    {"facts": facts, "pool": pool, "decide": decide, "build": build, "status": status}[a.step](a)
