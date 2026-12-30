# D:\Trustmed\src\benchmark_b\natural_set.py
"""
The natural-error set: more errors written by the model itself, to test the guardrail on natural errors.

Why: the Benchmark B answers gave only 3 contradicted claims (and 2 insufficient ones) out of 186, because the
generator answers from the leaflet passages. Three errors are too few to say how the guardrail handles natural
errors (Sections 5.3 and 5.6). So the same model answers the same 40 Benchmark B TEST questions once more, this
time WITHOUT the passages ("closed book"): it answers from what it learned, as a generator that ignores its context
would. Its claims are then labelled and judged against the 5 passages the system retrieved for that question in
Benchmark B, exactly as the Benchmark B claims were.

Rules, fixed on 30/12/2026 before any answer was generated (they are not changed after results are seen):
  1. Questions: the 40 Benchmark B test questions (32 answerable, 8 not), nothing else.
  2. Generator: llama3.2:3b on the local Ollama, temperature 0, seed 42, at most 256 answer tokens, an unfinished
     last sentence dropped as in the system. Prompt: the proposal's system prompt without the context rule
     (CLOSED_BOOK_PROMPT below) and only the question. One answer per question.
  3. Claims: the guardrail's ClaimDecomposer, as for Benchmark B. From each answer at most 3 claims are kept, drawn
     at random with a fixed seed (SAMPLE_SEED), so the labelling stays about 80 claims per student. The draw does
     not look at the claim text, at any score or at any label.
  4. Labels: the same guide and labels as the Benchmark B claims (S / C / I / D / X and "split OK?"), two students
     per answer, a third student decides each disagreement without seeing the two labels. No AI tools.
     Changed 30/12/2026, before any label was written: the "split OK?" column may stay empty here (splitting is
     already measured on Benchmark B, Table 5.20), so the students need only the claim and the passages.
     The sheets were made again the same day (same claims, same students, same order, still empty) with only
     the columns claim_id, Claim, passages, label and note.
     Changed again 30/12/2026 evening, still before any label was written (the team had less time): Maria labels
     all 107 claims; a random 60 of them (seed SECOND_SEED, not looking at any text, score or label) are labelled
     a second time, 30 by Hala and 30 by Leen, blind. Agreement (kappa) is measured on those 60. A disagreement
     goes to the student who did not label that claim (Leen for Maria-Hala, Hala for Maria-Leen), who decides
     without seeing the two labels. On the other 47 claims Maria's label is the gold label (single annotator,
     reported as a limitation).
     Then, the same evening and still before any label, the team chose to keep two students per claim after all:
     the key holds again the pairs of the three sheets (about 71 claims each). The sheets were made once more,
     still empty, with each passage in its own column so that its whole text fits in the cell. The assign step
     above is only a fallback, if the other two students cannot label their whole sheet.
  5. Judging: the guardrail exactly as frozen for the test runs (selection.json and guard_choice.json: base model,
     T = 3.58, tau_e = 0.15, tau_c = 0.70, max over passages, whole passages), once. Nothing is tuned on this set.
  6. Reported (Chapter 5, as a supplementary set beside the 3 Benchmark B natural errors, whatever the result):
     per gold label the number of claims, how many the guardrail withholds (status not "supported") and how many it
     calls contradicted; for the failing claims (C and I) the share released (false accepts) with a Wilson 95%
     interval; for the supported claims the share withheld (false rejects); contradiction recall on the C claims.
     D and X claims are counted but left out of these rates, as in Benchmark B.

  python src/benchmark_b/natural_set.py generate   # closed-book answers (local Ollama must be running)
  python src/benchmark_b/natural_set.py sheets     # claims + labelling sheets (labels/to_send/claims_<name>.xlsx)
  python src/benchmark_b/natural_set.py assign     # fallback only: Maria all claims, Hala 30 and Leen 30 of them
  python src/benchmark_b/natural_set.py back       # read the filled sheets (+ agreement)
  python src/benchmark_b/natural_set.py decide     # disagreements -> labels/to_send/decide_<name>.xlsx
  python src/benchmark_b/natural_set.py final      # agreed labels + decisions -> labels/claim_gold.csv
  python src/benchmark_b/natural_set.py score      # the frozen guardrail, once -> results/result.json

generate and score need trustmed_env (Ollama client, torch); sheets, back, decide and final need openpyxl
(base Python, which also has spaCy for the claim splitter).
"""
import argparse
import csv
import datetime
import hashlib
import json
import math
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
sys.path[:0] = [SRC, HERE, os.path.join(SRC, "benchmark_a")]

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = os.path.dirname(SRC)
BENCH_B = os.path.join(ROOT, "data", "benchmarks", "benchmark_b")
B_ANSWERS = os.path.join(BENCH_B, "results", "answers_unguarded.jsonl")
DIR = os.path.join(BENCH_B, "natural_set")
ANSWERS = os.path.join(DIR, "answers_closed_book.jsonl")
LABELS = os.path.join(DIR, "labels")
SEND = os.path.join(LABELS, "to_send")
KEY = os.path.join(LABELS, "claims.csv")
RESULTS = os.path.join(DIR, "results")
RESULT = os.path.join(RESULTS, "result.json")
GOLD = os.path.join(LABELS, "claim_gold.csv")
SELECTION = os.path.join(ROOT, "data", "benchmarks", "benchmark_a", "results", "selection.json")
CHOICE = os.path.join(BENCH_B, "results", "guard_choice.json")

CLOSED_BOOK_PROMPT = "You are a medication information assistant. Answer the question."
MAX_CLAIMS_PER_ANSWER = 3
SAMPLE_SEED = "natural-set-2026-12-30"
SECOND_SEED = "natural-set-second-2026-12-30"
SECOND_EACH = 30


def sheets_module():
    """claim_sheets (needs openpyxl, so base Python), pointed at the files of this set."""
    import claim_sheets as cs
    cs.ANSWERS, cs.OUT, cs.SEND, cs.KEY = ANSWERS, LABELS, SEND, KEY
    cs.BACK, cs.GOLD = os.path.join(LABELS, "claim_labels.csv"), GOLD
    cs.RULES = [("Natural-error set: labelling guide", True), ("", False),
                ("Each row has one CLAIM (a sentence the model wrote) and the leaflet PASSAGES the system found for "
                 "this question.", False),
                ("The model wrote these answers WITHOUT seeing the passages. Label them with exactly the same rules "
                 "as Benchmark B. Read only the claim and the passages.", True)] + \
               [r for r in cs.RULES[3:11] + cs.RULES[16:] if "split OK" not in r[0]] + \
               [("كل سطر: اقرأي الجملة، بعدين المقاطع، واكتبي حرف: S أو C أو I أو D أو X.", False)]
    cs.PASSAGE_HEAD = "Leaflet passages the system found for this question"
    cs.DECIDE_TITLE = "Natural-error set: deciding the disagreements"
    cs.NEED_SPLIT_OK = False
    cs.SHORT = True
    return cs


def test_questions():
    rows = [json.loads(l) for l in open(B_ANSWERS, encoding="utf-8")]
    return [r for r in rows if r["split"] == "test"]


def generate(args):
    from langchain_core.prompts import ChatPromptTemplate
    from helpers.config import settings
    from generate import MedicalLLM
    if os.path.exists(ANSWERS) and not args.force:
        raise SystemExit(f"⛔ {ANSWERS} exists: the answers are made once.")
    llm = MedicalLLM()   # same model, temperature 0, seed 42, 256 tokens, same trimming of a cut answer
    if not llm.is_local:
        raise SystemExit("⛔ the answers must come from the local Ollama (unset TRUSTMED_OLLAMA_URL).")
    llm.prompt_template = ChatPromptTemplate.from_messages([
        ("system", CLOSED_BOOK_PROMPT), ("human", "Question: {question}\n\nAnswer:")])
    qs = test_questions()
    os.makedirs(DIR, exist_ok=True)
    fp = hashlib.sha256(f"{settings.LLM_MODEL_NAME}|{CLOSED_BOOK_PROMPT}|0|42|256".encode()).hexdigest()[:12]
    tmp = ANSWERS + ".part"
    t0 = time.perf_counter()
    with open(tmp, "w", encoding="utf-8") as f:
        for i, q in enumerate(qs, 1):
            r = llm.generate_with_stats(q["question"], [])
            row = {k: q[k] for k in ("qid", "split", "medicine", "category", "answerable", "question", "passages")}
            row.update({"answer": r["answer"], "answer_tokens": r["answer_tokens"], "total_sec": r["total_sec"],
                        "hit_length_cap": r["hit_length_cap"], "dropped_text": r["dropped_text"],
                        "condition": "closed_book", "prompt": CLOSED_BOOK_PROMPT, "fingerprint": fp,
                        "generated_at": datetime.datetime.now().isoformat(timespec="seconds")})
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  {i}/{len(qs)} {q['qid']}  {r['total_sec']:.0f}s  {r['answer_tokens']} tokens"
                  f"{'  (cut)' if r['hit_length_cap'] else ''}")
    os.replace(tmp, ANSWERS)
    print(f"📄 {ANSWERS}: {len(qs)} answers in {time.perf_counter() - t0:.0f}s")


def sheets(args):
    from guardrail import ClaimDecomposer
    cs = sheets_module()
    if os.path.exists(KEY):
        raise SystemExit(f"⛔ {KEY} exists: the sheets were already made.")
    dec = ClaimDecomposer()
    answers, all_claims = [], 0
    for line in open(ANSWERS, encoding="utf-8"):
        a = json.loads(line)
        claims = dec.decompose(a["answer"])
        all_claims += len(claims)
        keep = sorted(random.Random(f"{SAMPLE_SEED}-{a['qid']}").sample(range(len(claims)),
                                                                        min(MAX_CLAIMS_PER_ANSWER, len(claims))))
        a["claims"] = [claims[j] for j in keep]
        a["claim_ids"] = [f"N{a['qid']}-{j + 1}" for j in keep]   # number of the claim in the whole answer
        a["n_claims_in_answer"] = len(claims)
        answers.append(a)
    pair_of, load = cs.assign([a for a in answers if a["claims"]])
    os.makedirs(SEND, exist_ok=True)
    key_rows = []
    for a in answers:
        pair = pair_of.get(a["qid"], ("", ""))
        for cid, c in zip(a["claim_ids"], a["claims"]):
            key_rows.append({"claim_id": cid, "qid": a["qid"], "split": a["split"], "answerable": a["answerable"],
                             "claim": c, "annotator_1": pair[0], "annotator_2": pair[1]})
    with open(KEY, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(key_rows[0].keys()))
        w.writeheader()
        w.writerows(key_rows)
    by_qid = {a["qid"]: a for a in answers}
    for name in cs.TEAM:
        mine = [q for q, p in pair_of.items() if name in p]
        random.Random(f"{cs.SEED}-natural-{name}").shuffle(mine)
        cs.write_sheet(name, [by_qid[q] for q in mine])   # uses a["claim_ids"]
        print(f"📄 claims_{name}.xlsx: {len(mine)} answers, {load[name]} claims")
    empty = [a["qid"] for a in answers if not a["claims"]]
    print(f"🧾 {len(key_rows)} claims kept of {all_claims} in {len(answers) - len(empty)} answers -> {KEY}")
    if empty:
        print(f"   answers without any claim: {empty}")


def blank_sheets_check(cs):
    from openpyxl import load_workbook
    for name in cs.TEAM:
        path = os.path.join(SEND, f"claims_{name}.xlsx")
        if os.path.exists(path) and any(lab or note for _, lab, _, note in cs.read_rows(path)):
            raise SystemExit(f"⛔ {path} already has labels or notes: the sheets are not made again.")


def assign(args):
    """Maria: every claim. Hala and Leen: 30 different claims each, drawn at random. Sheets made again, empty."""
    cs = sheets_module()
    blank_sheets_check(cs)
    key = list(csv.DictReader(open(KEY, encoding="utf-8-sig")))
    answers = {a["qid"]: a for a in map(json.loads, open(ANSWERS, encoding="utf-8"))}
    ids = [r["claim_id"] for r in key]
    second = random.Random(SECOND_SEED).sample(ids, 2 * SECOND_EACH)
    who = {c: "hala" for c in second[:SECOND_EACH]} | {c: "leen" for c in second[SECOND_EACH:]}
    for r in key:
        r["annotator_1"], r["annotator_2"] = "maria", who.get(r["claim_id"], "")
    with open(KEY, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(key[0].keys()))
        w.writeheader()
        w.writerows(key)
    for name in cs.TEAM:
        mine = [r for r in key if name in (r["annotator_1"], r["annotator_2"])]
        groups = []
        for q in dict.fromkeys(r["qid"] for r in mine):
            rs = [r for r in mine if r["qid"] == q]
            groups.append({**answers[q], "claims": [r["claim"] for r in rs], "claim_ids": [r["claim_id"] for r in rs]})
        random.Random(f"{cs.SEED}-natural-assign-{name}").shuffle(groups)
        cs.write_sheet(name, groups)
        print(f"📄 claims_{name}.xlsx: {len(mine)} claims from {len(groups)} answers")


def back(args):
    from sklearn.metrics import cohen_kappa_score
    cs = sheets_module()
    key = list(csv.DictReader(open(KEY, encoding="utf-8-sig")))
    got = {}
    for name in cs.TEAM:
        n = 0
        for cid, lab, _, note in cs.read_rows(os.path.join(SEND, f"claims_{name}.xlsx")):
            label = str(lab or "").strip().upper()
            if label and label not in cs.LABELS:
                raise SystemExit(f"⛔ {name} {cid}: label '{lab}' is not one of {cs.LABELS}")
            got[(cid, name)] = (label, str(note or "").strip())
            n += bool(label)
        print(f"📥 {name}: {n} labels")
    out, x, y = [], [], []
    for k in key:
        l1 = got.get((k["claim_id"], k["annotator_1"]), ("", ""))
        l2 = got.get((k["claim_id"], k["annotator_2"]), ("", "")) if k["annotator_2"] else ("", "")
        out.append({**k, "label_1": l1[0], "note_1": l1[1], "label_2": l2[0], "note_2": l2[1],
                    "split_ok_1": "", "split_ok_2": ""})
        if l1[0] and l2[0]:
            x.append(l1[0])
            y.append(l2[0])
    with open(cs.BACK, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    missing = sum(bool(not r["label_1"] or (r["annotator_2"] and not r["label_2"])) for r in out)
    print(f"🧾 {len(out)} claims, {missing} still missing a label -> {cs.BACK}")
    if x:
        same = sum(p == q for p, q in zip(x, y))
        print(f"   double-labelled {len(x)}: agreement {same / len(x):.1%}, kappa {cohen_kappa_score(x, y):.3f}, "
              f"disagreements {len(x) - same}")


DISCUSS = os.path.join(SEND, "discuss_maria_leen.xlsx")   # used only once Hala's pairs are dropped


def decide(args):
    cs = sheets_module()
    rows = list(csv.DictReader(open(cs.BACK, encoding="utf-8-sig")))
    if any(not r["label_1"] or (r["annotator_2"] and not r["label_2"]) for r in rows):
        raise SystemExit("⛔ some claims still miss a label: run back after everyone has finished.")
    answers = {a["qid"]: a for a in map(json.loads, open(ANSWERS, encoding="utf-8"))}
    todo = [r for r in rows if r["annotator_2"] and r["label_1"] != r["label_2"]]
    if not any(r["annotator_1"] == "hala" or r["annotator_2"] == "hala" for r in rows):
        # no third student left (Hala's pairs dropped): Maria and Leen settle each disagreement together
        if os.path.exists(DISCUSS):
            raise SystemExit(f"⛔ {DISCUSS} exists: the discussion sheet was already made.")
        cs.write_decide(DISCUSS, todo, answers)
        print(f"📄 {os.path.basename(DISCUSS)}: {len(todo)} claims, Maria and Leen decide together")
        return
    for name in cs.TEAM:
        mine = [r for r in todo if cs.third(r) == name]
        random.Random(f"{cs.SEED}-natural-decide-{name}").shuffle(mine)
        path = os.path.join(SEND, f"decide_{name}.xlsx")
        if os.path.exists(path):
            raise SystemExit(f"⛔ {path} exists: the decision sheets were already made.")
        cs.write_decide(path, mine, answers)
        print(f"📄 decide_{name}.xlsx: {len(mine)} claims")


def final(args):
    cs = sheets_module()
    rows = list(csv.DictReader(open(cs.BACK, encoding="utf-8-sig")))
    got = {}
    for name in cs.TEAM:
        path = os.path.join(SEND, f"decide_{name}.xlsx")
        if os.path.exists(path):
            for cid, lab, _, note in cs.read_rows(path):
                got[cid] = (str(lab or "").strip().upper(), str(note or "").strip())
    if os.path.exists(DISCUSS):
        for cid, lab, _, note in cs.read_rows(DISCUSS):
            got[cid] = (str(lab or "").strip().upper(), str(note or "").strip())
    out, missing = [], []
    for r in rows:
        if not r["annotator_2"]:
            label, how = r["label_1"], f"one label ({r['annotator_1']})"
        elif r["label_1"] == r["label_2"]:
            label, how = r["label_1"], "agreed"
        else:
            label = got.get(r["claim_id"], ("", ""))[0]
            how = "by discussion (maria, leen)" if os.path.exists(DISCUSS) else f"decided by {cs.third(r)}"
        if not label:
            missing.append(r["claim_id"])
        elif label not in cs.LABELS:
            raise SystemExit(f"⛔ {r['claim_id']}: label '{label}' is not one of {cs.LABELS}")
        out.append({"claim_id": r["claim_id"], "qid": r["qid"], "split": r["split"], "answerable": r["answerable"],
                    "claim": r["claim"], "gold": label, "how": how,
                    "decision_note": got.get(r["claim_id"], ("", ""))[1]})
    if missing:
        raise SystemExit(f"⛔ no label yet for {len(missing)} claims: {missing[:10]}")
    with open(GOLD, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    print(f"🧾 {len(out)} final labels -> {GOLD}")


def wilson(k, n, z=1.96):
    if not n:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def score(args):
    import guard_benchmark_b as gb
    if os.path.exists(RESULT) and not args.rerun_reason:
        raise SystemExit(f"⛔ {RESULT} exists: the set is judged once. A real reason (a bug) goes in --rerun-reason.")
    sel = json.load(open(SELECTION, encoding="utf-8"))
    ch = json.load(open(CHOICE, encoding="utf-8"))
    agg, unit, t, te, tc = ch["aggregation"], ch["unit"], sel["temperature"], sel["tau_e"], sel["tau_c"]
    gold = list(csv.DictReader(open(GOLD, encoding="utf-8-sig")))
    answers = {a["qid"]: a for a in map(json.loads, open(ANSWERS, encoding="utf-8"))}
    sc = gb.Scorer(sel["model"])
    os.makedirs(RESULTS, exist_ok=True)
    rows = []
    with open(os.path.join(RESULTS, "scores.jsonl"), "w", encoding="utf-8") as f:
        for g in gold:
            h = sc.g.decomposer.to_hypothesis(g["claim"])
            ps = answers[g["qid"]]["passages"]
            logits, tokens = [], 0
            for p in ps:
                z, n = sc.logits(sc.norm(p["content"], p.get("medicine", "")), h)
                logits.append(z)
                tokens = max(tokens, n)
            e, c = gb.scores_of({"passage": logits}, agg, unit, t)
            st = gb.status(e, c, te, tc)
            row = {**g, "hypothesis": h, "logits": logits, "max_tokens": tokens, "E": e, "C": c, "status": st}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            rows.append(row)
    by = {}
    for lab in ("S", "C", "I", "D", "X"):
        mine = [r for r in rows if r["gold"] == lab]
        by[lab] = {"n": len(mine), "withheld": sum(r["status"] != "supported" for r in mine),
                   "called_contradicted": sum(r["status"] == "contradicted" for r in mine)}
    failing = [r for r in rows if r["gold"] in ("C", "I")]
    good = [r for r in rows if r["gold"] == "S"]
    fa = sum(r["status"] == "supported" for r in failing)
    fr = sum(r["status"] != "supported" for r in good)
    cc = [r for r in rows if r["gold"] == "C"]
    out = {"made": datetime.datetime.now().isoformat(timespec="seconds"), "rerun_reason": args.rerun_reason,
           "settings": {"model": sel["model"], "temperature": t, "tau_e": te, "tau_c": tc,
                        "aggregation": agg, "unit": unit},
           "n_claims": len(rows), "by_gold": by,
           "failing": {"n": len(failing), "released": fa, "false_accept_rate": fa / len(failing) if failing else None,
                       "false_accept_ci": wilson(fa, len(failing))},
           "supported": {"n": len(good), "withheld": fr, "false_reject_rate": fr / len(good) if good else None,
                         "false_reject_ci": wilson(fr, len(good))},
           "contradiction_recall": (sum(r["status"] == "contradicted" for r in cc) / len(cc)) if cc else None,
           "contradiction_recall_ci": wilson(sum(r["status"] == "contradicted" for r in cc), len(cc)),
           "max_pair_tokens": max(r["max_tokens"] for r in rows)}
    json.dump(out, open(RESULT, "w", encoding="utf-8"), indent=2)
    print(f"📄 {RESULT}")
    for lab, v in by.items():
        print(f"   gold {lab}: {v['n']:3}  withheld {v['withheld']:3}  called contradicted {v['called_contradicted']:3}")
    print(f"   failing claims released {fa}/{len(failing)}   supported withheld {fr}/{len(good)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["generate", "sheets", "assign", "back", "decide", "final", "score"])
    ap.add_argument("--force", action="store_true", help="generate: make the answers again (after a bug only)")
    ap.add_argument("--rerun-reason", default=None, help="score: why the set is judged again")
    a = ap.parse_args()
    {"generate": generate, "sheets": sheets, "assign": assign, "back": back, "decide": decide, "final": final,
     "score": score}[a.step](a)
