# D:\Trustmed\src\retrieval_check.py
# =====================================================================
# Pilot check of the retrieval — not Benchmark B
#
# The idea:
#   For each question we know a sentence in the leaflet that holds the answer (gold_phrases).
#   We ask the retriever and look: is this sentence in one of the first 3 chunks?
#
# The numbers it reports:
#   Hit@1  = in how many questions the right chunk came first
#   Hit@3  = in how many questions the right chunk was in the first 3   (the same idea as Recall@3 in the proposal)
#   MRR    = mean of 1/rank (1 if first, 0.5 if second, 0.33 if third, 0 if missing)
#
# We try it twice:
#   (a) with the medicine name (filter)  — the way the pipeline works now
#   (b) without the medicine name        — harder: the search has to find the right medicine by itself
#
# Usage:   python src/retrieval_check.py
# =====================================================================
import os
import re
import csv
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from retrieval import PostgresRetriever

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
QUESTIONS_CSV = os.path.join(BASE_DIR, "data", "benchmarks", "retrieval_pilot_questions.csv")
RESULTS_CSV = os.path.join(BASE_DIR, "data", "benchmarks", "retrieval_pilot_results.csv")
TOP_K = 3


def norm(text: str) -> str:
    """Lower case, no spaces, one style of quotation mark, so that "the last" and "thelast" count as the same."""
    text = text.lower().replace("’", "'").replace("‘", "'")
    return re.sub(r"\s+", "", text)


def answer_rank(results, medicine, gold_phrases):
    """Returns the rank of the first chunk that holds the answer (1, 2, 3), or 0 if there is none."""
    for rank, r in enumerate(results, 1):
        right_medicine = medicine.lower() in r["medicine"].lower()
        has_phrase = any(norm(p) in norm(r["content"]) for p in gold_phrases)
        if right_medicine and has_phrase:
            return rank
    return 0


def run(variant="original"):
    with open(QUESTIONS_CSV, encoding="utf-8") as f:
        questions = list(csv.DictReader(f))

    retriever = PostgresRetriever()
    print(f"🔎 Search variant: {variant}")
    rows = []
    for q in questions:
        gold = [p.strip() for p in q["gold_phrases"].split("|") if p.strip()]
        with_filter = retriever.retrieve(q["question"], medicine=q["medicine"], top_k=TOP_K, variant=variant)
        no_filter = retriever.retrieve(q["question"], medicine=None, top_k=TOP_K, variant=variant)
        r_f = answer_rank(with_filter, q["medicine"], gold)
        r_n = answer_rank(no_filter, q["medicine"], gold)
        rows.append({
            "qid": q["qid"],
            "medicine": q["medicine"],
            "question": q["question"],
            "rank_with_filter": r_f,
            "rank_no_filter": r_n,
            "top1_with_filter": f'{with_filter[0]["medicine"]} | {with_filter[0]["section"]} | p{with_filter[0]["page"]}' if with_filter else "",
            "top1_no_filter": f'{no_filter[0]["medicine"]} | {no_filter[0]["section"]} | p{no_filter[0]["page"]}' if no_filter else "",
            "top1_text_with_filter": with_filter[0]["content"][:200] if with_filter else "",
        })

    def mark(rank):
        return f"✅ #{rank}" if rank else "❌"

    print("\n" + "=" * 92)
    print(f"{'ID':4s} {'Medicine':13s} {'with name':10s} {'no name':10s} Question")
    print("=" * 92)
    for r in rows:
        print(f"{r['qid']:4s} {r['medicine']:13s} {mark(r['rank_with_filter']):10s} "
              f"{mark(r['rank_no_filter']):10s} {r['question'][:55]}")

    n = len(rows)
    for label, key in (("WITH medicine name", "rank_with_filter"), ("WITHOUT medicine name", "rank_no_filter")):
        hit1 = sum(r[key] == 1 for r in rows)
        hit3 = sum(r[key] >= 1 for r in rows)
        mrr = sum((1 / r[key]) if r[key] else 0 for r in rows) / n
        print(f"\n📊 {label}:  Hit@1 = {hit1}/{n}   Hit@3 = {hit3}/{n}   MRR = {mrr:.2f}")

    misses = [r for r in rows if not r["rank_with_filter"]]
    if misses:
        print("\n🔎 Missed (with medicine name) — what came first instead:")
        for r in misses:
            print(f"   {r['qid']}: {r['top1_with_filter']}\n        {r['top1_text_with_filter'][:150]}...")

    # The original variant keeps the usual file name; the titled one is saved next to it
    out_csv = RESULTS_CSV if variant == "original" else RESULTS_CSV.replace(".csv", f"_{variant}.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n💾 Saved: {out_csv}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Pilot retrieval check: Hit@1, Hit@3, MRR on 20 questions.")
    ap.add_argument("--variant", choices=["original", "titled"], default="original",
                    help="which chunk embedding to search (default: original)")
    run(ap.parse_args().variant)
