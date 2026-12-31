# D:\Trustmed\src\audit\retrieval_coverage.py
"""
What the retrieval results of Section 5.4 measure, and the retrieval path of the interface (audit item AUD-10).

  1. From the saved Benchmark B runs (no new search): for the 32 answerable test questions, Hit@k (at least one gold
     passage among the first k: the figure called Recall@k in Table 5.5), All-gold@k (every gold passage among the
     first k) and the share of gold passages found, by category, and the questions that were missed.
  2. The interface path, once: the interface does not always search all leaflets. With no medicine chosen it
     searches one leaflet when the question names exactly one medicine of the corpus, asks the user when a name is
     outside the corpus, and searches all leaflets otherwise (src/ui/medicine_check.py). This part runs that check
     and the same search (k = 5) on the 40 Benchmark B test questions, in two cases: no medicine chosen, and the
     question's own medicine chosen. It also runs eight new questions about medicines that are not in the corpus
     (written for this check, not benchmark questions). Nothing is chosen from these results.

  python src/audit/retrieval_coverage.py            # both parts (part 2 needs PostgreSQL in WSL)
  python src/audit/retrieval_coverage.py --saved    # part 1 only
"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict

os.environ["HF_HUB_OFFLINE"] = "1"          # the models are read from the local cache only
os.environ["TRANSFORMERS_OFFLINE"] = "1"
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "src", "ui"))
B = os.path.join(ROOT, "data", "benchmarks", "benchmark_b")
OUT = os.path.join(ROOT, "data", "audit")
K = 5
UNKNOWN = [  # medicines outside the 40 leaflets: the interface must ask, not answer from another leaflet
    "Can I take tadalafil with my blood pressure tablets?",
    "What is the usual dose of pregabalin for nerve pain?",
    "Can I drink alcohol while taking metronidazole?",
    "Is it safe to take escitalopram during pregnancy?",
    "How should I store insulin glargine pens?",
    "Can I take co-codamol and ibuprofen together?",
    "What are the side effects of rivaroxaban?",
    "Is Zestoretic safe with naproxen?",
]


def jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def coverage(rows, ranked_key):
    out = {}
    for k in (1, 3, 5, 8):
        hit = sum(any(g in r[ranked_key][:k] for g in r["gold_chunk_ids"]) for r in rows)
        allg = sum(all(g in r[ranked_key][:k] for g in r["gold_chunk_ids"]) for r in rows)
        share = sum(sum(g in r[ranked_key][:k] for g in r["gold_chunk_ids"]) / len(r["gold_chunk_ids"]) for r in rows)
        out[f"k={k}"] = {"hit": f"{hit}/{len(rows)}", "hit_rate": round(hit / len(rows), 3),
                         "all_gold": f"{allg}/{len(rows)}", "all_gold_rate": round(allg / len(rows), 3),
                         "gold_share": round(share / len(rows), 3)}
    return out


def saved_part():
    answers = [a for a in jsonl(os.path.join(B, "results", "answers_unguarded.jsonl")) if a["split"] == "test"]
    ans = [a for a in answers if a["answerable"] == "yes"]
    by_cat = defaultdict(list)
    for a in ans:
        by_cat[a["category"]].append(a)
    missed = [{"qid": a["qid"], "category": a["category"], "gold": a["gold_chunk_ids"], "top5": a["retrieved_top8"][:K]}
              for a in ans if not any(g in a["retrieved_top8"][:K] for g in a["gold_chunk_ids"])]
    return {
        "definition": "Hit@k = share of answerable questions with at least one gold passage in the first k (the "
                      "'Recall@k' of Table 5.5). All-gold@k = share with every gold passage in the first k. Gold "
                      "passages were marked by the question writer; a question can have more than one.",
        "test_answerable": len(ans),
        "gold_passages_per_question": {str(n): sum(len(a["gold_chunk_ids"]) == n for a in ans) for n in (1, 2, 3)},
        "corpus_wide_saved_run": coverage(ans, "retrieved_top8"),
        "by_category_k5": {c: coverage(v, "retrieved_top8")["k=5"] for c, v in sorted(by_cat.items())},
        "missed_at_k5": missed,
        "missed_by_category": {c: sum(m["category"] == c for m in missed) for c in sorted({m["category"] for m in missed})},
    }


def ui_part():
    from medicine_check import MedicineCheck
    from retrieval import PostgresRetriever
    chunks = json.load(open(os.path.join(ROOT, "data", "medical", "processed", "trustmed_leaflets_chunks.json"), encoding="utf-8"))
    check = MedicineCheck(sorted({c["medicine"] for c in chunks}))
    sys.path.insert(0, os.path.join(ROOT, "src", "benchmark_a"))
    from common import load_chunks                  # the chunk ids used by every benchmark
    ids = {(c["medicine"], c["content"]): c["chunk_id"] for c in load_chunks()}
    retriever = PostgresRetriever()
    with open(os.path.join(B, "questions.csv"), encoding="utf-8-sig", newline="") as f:
        qs = [q for q in csv.DictReader(f) if q["split"] == "test"]
    gold = {a["qid"]: a["gold_chunk_ids"] for a in jsonl(os.path.join(B, "results", "answers_unguarded.jsonl"))}
    rows = []
    for q in qs:
        text = " ".join(q["question"].split())
        for case, chosen in (("no medicine chosen", None), ("its medicine chosen", q["medicine"])):
            found = check.check(text, chosen)
            row = {"qid": q["qid"], "answerable": q["answerable"], "category": q["category"], "case": case,
                   "ui_action": found["action"], "searched": "", "top5": [], "gold_chunk_ids": gold[q["qid"]]}
            if found["action"] == "search":
                row["searched"] = found["medicine"] or "all leaflets"
                row["top5"] = [ids[(c["medicine"], c["content"])] for c in
                               retriever.retrieve(text, medicine=found["medicine"], top_k=K)]
            rows.append(row)
    summary = {}
    for case in ("no medicine chosen", "its medicine chosen"):
        sel = [r for r in rows if r["case"] == case]
        ans = [r for r in sel if r["answerable"] == "yes"]
        searched = [r for r in ans if r["ui_action"] == "search"]
        summary[case] = {
            "questions": len(sel),
            "searched_one_leaflet": sum(r["searched"] not in ("", "all leaflets") for r in sel),
            "searched_all_leaflets": sum(r["searched"] == "all leaflets" for r in sel),
            "asked_the_user_first": sum(r["ui_action"] == "ask" for r in sel),
            "answerable_hit_at_5": f"{sum(any(g in r['top5'] for g in r['gold_chunk_ids']) for r in searched)}/{len(ans)}",
            "answerable_all_gold_at_5": f"{sum(all(g in r['top5'] for g in r['gold_chunk_ids']) for r in searched)}/{len(ans)}",
        }
    unknown = []
    for text in UNKNOWN:
        found = check.check(text, None)
        unknown.append({"question": text, "ui_action": found["action"], "named": found.get("named"),
                        "missing": found.get("missing"), "searched": found.get("medicine")})
    with open(os.path.join(OUT, "retrieval_ui_path.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({**r, "top5": " ".join(map(str, r["top5"])), "gold_chunk_ids": " ".join(r["gold_chunk_ids"])})
    return {"benchmark_b_test": summary, "medicines_outside_the_corpus": unknown,
            "medicines_outside_the_corpus_asked": f"{sum(u['ui_action'] == 'ask' for u in unknown)}/{len(unknown)}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saved", action="store_true", help="only the part that uses saved runs")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    out = {"saved_runs": saved_part()}
    if not args.saved:
        out["interface_path"] = ui_part()
    json.dump(out, open(os.path.join(OUT, "retrieval_coverage.json"), "w", encoding="utf-8"), indent=2)
    print(json.dumps(out, indent=1)[:5000])


if __name__ == "__main__":
    main()
